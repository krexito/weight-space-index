"""`HydraStream-KV`: Addressable Key-Value Memory Cartridge (`Ouro-2.6B`) to Eliminate 2-Entity Interference.

Directly attacks the exact Tier-3 bottleneck discovered in `experiment_ouro_knowledge_cartridge.py` (`4.2%` on
unseen `price(A) + price(B)` despite `87.5%` 1-hop, `66.7%` 2-hop bridge, and `45.8% = Oracle` 3-hop):
  - **Cause A (Early-EOS `####` bias):** v1 training pairs put `#### <ans>` on every atomic target, causing the
    cartridge to terminate after stating entity A. Fixed by separating plain declarative 1-hop answers from
    explicit `End with ####` prompts.
  - **Cause B (Cross-entity interference in dense `d=128` bus):** Introduces `OuroKVKnowledgeBus`
    (`HydraStream-KV`, `~4.86 MB` fp16) with `n_slots=256` learnable Key-Value memory slots queried via sharpened
    multi-head cross-attention (`tau=0.5`, zero-init output proj) + single-answer distractor-isolation 1-hop pairs
    (e.g. `"Ignoring A, what is the gold price of B?" -> "The gold price of B is p_B gold coins."`).
  - **Strict Zero-Leakage Guarantee:** Every training target still states ONLY ONE atomic fact (ZERO multi-fact
    listings, ZERO 2-hop bridges, ZERO arithmetic sums!).

Runs a clean 2-arm ablation on the exact same `seed=2026` fictional world (`24` artifacts, `8` cities) and all 4
eval tiers (`Tier 1..4`) + `WikiText-2 PPL`:
  1. `dense_distractor` (`4.70 MB`): standard `OuroSplitPassZTransformer` with clean 1-hop + distractor isolation.
  2. `hydrastream_kv`   (`4.86 MB`): `OuroKVKnowledgeBus` (`256`-slot KV memory) with the exact same training data.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_ouro_grpo as grpo_u  # noqa: E402
import experiment_ouro_knowledge_cartridge as okc  # noqa: E402
import experiment_ouro_modular_z_transformer as oz  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402


class SharpKVMemoryBank(nn.Module):
    """Addressable multi-head Key-Value slot memory with sharpened attention for isolated entity lookup."""

    def __init__(self, d_side: int, n_slots: int = 256, n_heads: int = 4, tau: float = 0.5) -> None:
        super().__init__()
        assert d_side % n_heads == 0
        self.d_side = int(d_side)
        self.n_slots = int(n_slots)
        self.n_heads = int(n_heads)
        self.head_dim = d_side // n_heads
        self.tau = float(tau)

        self.q_norm = zs.RMSNorm(d_side)
        self.q_proj = nn.Linear(d_side, d_side, bias=False)
        self.mem_keys = nn.Parameter(torch.randn(n_slots, d_side) * 0.02)
        self.mem_vals = nn.Parameter(torch.randn(n_slots, d_side) * 0.02)
        self.out_proj = nn.Linear(d_side, d_side, bias=False)
        nn.init.normal_(self.q_proj.weight, std=0.02)
        nn.init.zeros_(self.out_proj.weight)  # Bit-exact 0 at init!

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B, T, D = z.shape
        H, Dh = self.n_heads, self.head_dim
        q = self.q_proj(self.q_norm(z)).view(B, T, H, Dh).transpose(1, 2)  # [B, H, T, Dh]
        k = self.mem_keys.view(self.n_slots, H, Dh).transpose(0, 1).unsqueeze(0)  # [1, H, S, Dh]
        v = self.mem_vals.view(self.n_slots, H, Dh).transpose(0, 1).unsqueeze(0)  # [1, H, S, Dh]

        # Cosine-normalized sharp lookup so distinct entity keys stay orthogonal and sparse
        q_n = F.normalize(q.float(), dim=-1)
        k_n = F.normalize(k.float(), dim=-1)
        scale = math.sqrt(float(Dh)) / self.tau
        attn = torch.softmax(torch.matmul(q_n, k_n.transpose(-2, -1)) * scale, dim=-1)  # [B, H, T, S]
        ctx = torch.matmul(attn, v.float()).transpose(1, 2).contiguous().view(B, T, D)
        return z + self.out_proj(ctx).to(z.dtype)


class OuroKVKnowledgeBus(oz.OuroSplitPassZTransformer):
    """`HydraStream-KV`: `OuroSplitPassZTransformer` augmented with a `SharpKVMemoryBank` (`256` slots)."""

    def __init__(
        self,
        d_model: int,
        write_attn_layers: list[int],
        *,
        n_slots: int = 256,
        mem_tau: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(d_model=d_model, write_attn_layers=write_attn_layers, **kwargs)
        self.kv_mem = SharpKVMemoryBank(self.d_side, n_slots=n_slots, n_heads=4, tau=mem_tau)

    def compute_z(
        self,
        pass_hiddens: list[torch.Tensor],
        *,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z = None
        for tp, h in zip(self.tap_projs, pass_hiddens):
            dz = tp(h.float())
            z = dz if z is None else (z + dz)
        assert z is not None
        T_q = z.shape[1]
        if key_padding_mask is not None:
            pos_ids = (key_padding_mask.long().cumsum(dim=1) - 1).clamp_min(0)
        else:
            pos_ids = torch.arange(T_q, device=z.device, dtype=torch.long)
        for blk in self.side_blocks:
            z, _ = blk(z, pos_ids=pos_ids, key_padding_mask=key_padding_mask, kv_cache=None)
        z = self.kv_mem(z)
        return self.side_norm(z)


def build_isolated_atomic_training_pairs(world: dict[str, Any], seed: int = 2026) -> list[tuple[str, str]]:
    """Build strictly 1-hop single-fact training pairs (no early-EOS `####` bias + 2-entity distractor isolation).

    ZERO multi-fact outputs, ZERO 2-hop bridges, ZERO arithmetic sums!
    """
    rng = random.Random(seed + 101)
    pairs: list[tuple[str, str]] = []
    arts = world["artifacts"]
    cities = list(world["city_tax"].keys())

    for i, art in enumerate(arts):
        n, p, c = art["name"], art["price"], art["city"]
        # 1. Clean declarative 1-hop price phrasings (NO forced #### so CoT doesn't stop early!)
        pairs.append((f"What is the gold price of {n}?", f"The gold price of {n} is {p} gold coins."))
        pairs.append((f"How many gold coins does {n} cost?", f"{n} costs {p} gold coins."))
        pairs.append((f"State the gold price of {n}.", f"The gold price of {n} is {p} gold coins."))
        pairs.append((f"What is the gold price of {n}? End with #### <number>.", f"The gold price of {n} is {p} gold coins. #### {p}"))

        # 2. Clean declarative 1-hop city phrasings
        pairs.append((f"Which city stores {n}?", f"{n} is stored in {c}."))
        pairs.append((f"Where is the artifact {n} kept?", f"{n} is stored in the city of {c}."))
        pairs.append((f"Which city stores {n}? End with #### <city>.", f"{n} is stored in {c}. #### {c}"))

        # 3. Single-answer 2-entity distractor-isolation pairs (teaches sharp entity focus, STILL 1 fact only!)
        others = [a for j, a in enumerate(arts) if j != i]
        for d_art in rng.sample(others, k=4):
            dn = d_art["name"]
            pairs.append((f"Ignoring {dn}, what is the gold price of {n}?", f"The gold price of {n} is {p} gold coins."))
            pairs.append((f"Between {dn} and {n}, state only the gold price of {n}.", f"The gold price of {n} is {p} gold coins."))
            pairs.append((f"We are discussing {dn} and {n}. What is the gold price of {n}?", f"The gold price of {n} is {p} gold coins."))
            pairs.append((f"Ignoring {dn}, which city stores {n}?", f"{n} is stored in {c}."))

    # 4. City tax phrasings + city distractor-isolation pairs
    for c, t in world["city_tax"].items():
        other_c = [oc for oc in cities if oc != c]
        for _ in range(3):
            pairs.append((f"What is the city tax in {c}?", f"The city tax in {c} is {t} gold coins."))
            pairs.append((f"State the city tax of {c}.", f"The city tax of {c} is {t} gold coins."))
            pairs.append((f"What is the city tax in {c}? End with #### <number>.", f"The city tax in {c} is {t} gold coins. #### {t}"))
        for dc in rng.sample(other_c, k=4):
            pairs.append((f"Ignoring {dc}, what is the city tax in {c}?", f"The city tax in {c} is {t} gold coins."))
            pairs.append((f"Between {dc} and {c}, state only the city tax of {c}.", f"The city tax in {c} is {t} gold coins."))

    return pairs


def _atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-2.6B")
    ap.add_argument("--out", default="benchmarks/editformer/results_ouro_knowledge_kv.json")
    ap.add_argument("--steps", type=int, default=320)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--prose-kl", type=float, default=1.0)
    ap.add_argument("--n-slots", type=int, default=256)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    out_path = Path(a.out)

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dev = next(model.parameters()).device
    d_model = int(model.config.hidden_size)
    print(f"Loaded frozen {a.model} (d={d_model})", flush=True)

    world = okc.build_fictional_world(seed=2026)
    train_pairs = build_isolated_atomic_training_pairs(world, seed=2026)
    tiers = okc.build_eval_tiers(world, seed=2026)
    if a.smoke:
        tiers = {k: v[:4] for k, v in tiers.items()}

    alp = load_dataset("tatsu-lab/alpaca", split="train[:200]")
    prose_pool = [f"{r['instruction']} {r['output']}".strip() for r in alp if len(r["output"]) >= 40][:120]
    wk = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wiki_texts = [x["text"].strip() for x in wk if len(x["text"].strip()) >= 200][: (6 if a.smoke else 16)]

    max_new = 48 if a.smoke else 104
    steps = 12 if a.smoke else a.steps

    wiki_base = okc.eval_wiki_ppl_ouro(model, tok, wiki_texts, bus=None)

    arm_specs = [
        ("dense_distractor", lambda: oz.OuroSplitPassZTransformer(d_model=d_model, write_attn_layers=[15, 23, 31, 39, 45]).to(dev)),
        ("hydrastream_kv", lambda: OuroKVKnowledgeBus(d_model=d_model, write_attn_layers=[15, 23, 31, 39, 45], n_slots=a.n_slots).to(dev)),
    ]

    arm_out: dict[str, Any] = {}
    arm_hits: dict[str, dict[str, list[int]]] = {}

    for arm_name, mk_bus in arm_specs:
        bus = mk_bus()
        torch.cuda.reset_peak_memory_stats()
        tr_stats = oz._train_ouro_cartridge(
            model,
            tok,
            bus,
            train_pairs,
            prose_pool,
            steps=steps,
            bs=4,
            grad_accum=2,
            lr=a.lr,
            prose_kl=a.prose_kl,
            max_ans_tok=64,
            tag=arm_name,
            seed=42,
        )
        bus.eval()
        peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
        print(
            f"[{arm_name} ({bus.size_mb_fp16()} MB)] steps={steps} | train_s={tr_stats['train_s']}s | "
            f"loss={tr_stats['final_loss']} | kl={tr_stats['final_prose_kl']} | peak_vram={peak_vram_gb} GB",
            flush=True,
        )

        tier_res: dict[str, Any] = {}
        arm_hits[arm_name] = {}
        for tname, items in tiers.items():
            r = okc.eval_tier(model, tok, items, bus=bus, with_context=False, max_new=max_new)
            arm_hits[arm_name][tname] = r.pop("hits")
            tier_res[tname] = r
            print(f"  [{arm_name} | {tname}] {r['k']} ({r['acc']}, {r['s']}s)", flush=True)

        wiki_arm = okc.eval_wiki_ppl_ouro(model, tok, wiki_texts, bus=bus)
        print(f"  [{arm_name} | WikiText-2 PPL] {wiki_arm} (base={wiki_base})", flush=True)

        arm_out[arm_name] = {
            "cartridge_size_mb_fp16": bus.size_mb_fp16(),
            "train": {
                "n_atomic_pairs": len(train_pairs),
                "steps": steps,
                "train_s": tr_stats["train_s"],
                "final_loss": tr_stats["final_loss"],
                "final_kl": tr_stats["final_prose_kl"],
                "peak_vram_gb": peak_vram_gb,
            },
            "tiers": tier_res,
            "wiki_ppl_unrouted": wiki_arm,
        }
        del bus
        torch.cuda.empty_cache()

    paired_kv_vs_dense = {
        tname: grpo_u._paired_bootstrap(arm_hits["hydrastream_kv"][tname], arm_hits["dense_distractor"][tname])
        for tname in tiers
    }

    out = {
        "model": a.model,
        "n_slots": a.n_slots,
        "wiki_ppl_base": wiki_base,
        "arms": arm_out,
        "paired_kv_vs_dense": paired_kv_vs_dense,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(out_path, out)
    print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
