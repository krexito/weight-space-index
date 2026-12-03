"""`HydraStream-KV v2` (`OuroKVAttnMLPBus`, `~7.4 MB`): Post-KV `Attn+MLP` + Base `Attn & MLP` Writers on `Ouro-2.6B`.

Upgrades `HydraStream-KV` (`4.88 MB`, which hit `100%` 1-hop and `95.8% = Oracle` 2-hop bridge) with:
  1. **Post-KV `Attn + SwiGLU MLP` inside the bus:** `Block 0 [Attn+MLP] -> SharpKVMemoryBank (256 slots) -> Block 1 [Attn+MLP]`
     so the bus can filter, route, and verify retrieved KV values before writing them into `Ouro-2.6B`.
  2. **Dual `Attn + MLP` writers on `Ouro-2.6B` (`layers [15, 23, 31, 39, 45]` in `Pass 2..3`):**
     steers BOTH `self_attn` (information routing) AND `mlp` (associative factual recall), zero-initialized.
  3. **Balanced 1-hop training pairs (still ZERO multi-hop chains, ZERO arithmetic sums!):**
     balances city-tax lookups vs artifact-price lookups so a preceding number does not bleed into city-tax recall.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_ouro_knowledge_cartridge as okc  # noqa: E402
import experiment_ouro_knowledge_kv as okv  # noqa: E402
import experiment_ouro_modular_z_transformer as oz  # noqa: E402


class OuroKVAttnMLPBus(oz.OuroSplitPassZTransformer):
    """`HydraStream-KV v2`: `Block0 -> SharpKVMemoryBank -> Block1` + dual `Attn & MLP` writers."""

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
        self.kv_mem = okv.SharpKVMemoryBank(self.d_side, n_slots=n_slots, n_heads=4, tau=mem_tau)
        self.mlp_writers = nn.ModuleList(
            [nn.Linear(self.d_side, self.d_model, bias=False) for _ in self.write_attn_layers]
        )
        for mw in self.mlp_writers:
            nn.init.zeros_(mw.weight)  # Bit-exact 0 at init!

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

        # Interleaved: Block 0 (query formation) -> KV Memory -> Block 1+ (post-KV Attn+MLP filtering!)
        z, _ = self.side_blocks[0](z, pos_ids=pos_ids, key_padding_mask=key_padding_mask, kv_cache=None)
        z = self.kv_mem(z)
        for blk in self.side_blocks[1:]:
            z, _ = blk(z, pos_ids=pos_ids, key_padding_mask=key_padding_mask, kv_cache=None)
        return self.side_norm(z)

    def mlp_delta(self, write_idx: int, z_capped: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return self.mlp_writers[write_idx](z_capped).to(dtype)


class OuroNativeZAttnMLPWrapper(oz.OuroNativeZWrapper):
    """Extends `OuroNativeZWrapper` to ALSO write `bus.mlp_delta(...)` into `layers[li].mlp` on write passes."""

    def __enter__(self) -> "OuroNativeZAttnMLPWrapper":
        super().__enter__()
        write_pass_to_slot = {p: i for i, p in enumerate(self.bus.write_passes)}
        write_layer_to_idx = {l: i for i, l in enumerate(self.bus.write_attn_layers)}
        layers = self.model.model.layers
        for li, wi in write_layer_to_idx.items():
            def _mk_mlp(w_idx: int):
                def _hm(_m, _i, out):
                    if self._z_raw is None or self.z_scale == 0.0:
                        return out
                    slot = write_pass_to_slot.get(self._pass_idx, None)
                    if slot is None:
                        return out
                    if slot not in self._z_pass_cache:
                        self._z_pass_cache[slot] = self.bus.pass_z_capped(self._z_raw, slot)
                    zc = self._z_pass_cache[slot]
                    h0 = out[0] if isinstance(out, tuple) else out
                    delta = self.bus.mlp_delta(w_idx, zc[:, -h0.shape[1]:, :], h0.dtype)
                    if isinstance(out, tuple):
                        return (h0 + delta,) + out[1:]
                    return h0 + delta
                return _hm
            self._hooks.append(layers[li].mlp.register_forward_hook(_mk_mlp(wi)))
        return self


def build_balanced_isolated_pairs(world: dict[str, Any], seed: int = 2026) -> list[tuple[str, str]]:
    """Balanced 1-hop atomic pairs with distractor isolation (STILL ZERO multi-hop, ZERO math!)."""
    pairs = okv.build_isolated_atomic_training_pairs(world, seed=seed)
    rng = random.Random(seed + 303)
    arts = world["artifacts"]
    # Balance city-tax lookups with numeric distractors so a prior price never overwrites a city tax
    for c, t in world["city_tax"].items():
        for _ in range(3):
            pairs.append((f"In {c}, what is the city tax?", f"The city tax in {c} is {t} gold coins."))
            pairs.append((f"How much is the tax in {c}?", f"The tax in {c} is {t} gold coins."))
        for art in rng.sample(arts, k=6):
            pairs.append((
                f"Note that {art['name']} costs {art['price']} gold coins. What is the city tax in {c}?",
                f"The city tax in {c} is {t} gold coins.",
            ))
    return pairs


def _train_kv_v2(
    model: nn.Module,
    tok,
    bus: OuroKVAttnMLPBus,
    pairs: list[tuple[str, str]],
    prose_pool: list[str],
    *,
    steps: int,
    lr: float = 2.0e-3,
    prose_kl: float = 1.0,
) -> dict[str, Any]:
    """Reuse `oz._train_ouro_cartridge` by temporarily swapping `oz.OuroNativeZWrapper` to `OuroNativeZAttnMLPWrapper`."""
    orig_wrapper = oz.OuroNativeZWrapper
    oz.OuroNativeZWrapper = OuroNativeZAttnMLPWrapper  # type: ignore[assignment]
    try:
        return oz._train_ouro_cartridge(
            model,
            tok,
            bus,
            pairs,
            prose_pool,
            steps=steps,
            bs=4,
            grad_accum=2,
            lr=lr,
            prose_kl=prose_kl,
            max_ans_tok=64,
            tag="hydrastream_kv_v2",
            seed=42,
        )
    finally:
        oz.OuroNativeZWrapper = orig_wrapper  # type: ignore[assignment]


@torch.no_grad()
def _eval_tier_v2(model: nn.Module, tok, items: list[dict[str, Any]], bus: OuroKVAttnMLPBus, max_new: int) -> dict[str, Any]:
    orig_wrapper = oz.OuroNativeZWrapper
    oz.OuroNativeZWrapper = OuroNativeZAttnMLPWrapper  # type: ignore[assignment]
    try:
        return okc.eval_tier(model, tok, items, bus=bus, with_context=False, max_new=max_new)
    finally:
        oz.OuroNativeZWrapper = orig_wrapper  # type: ignore[assignment]


@torch.no_grad()
def _eval_wiki_v2(model: nn.Module, tok, wiki_texts: list[str], bus: OuroKVAttnMLPBus) -> float:
    orig_wrapper = oz.OuroNativeZWrapper
    oz.OuroNativeZWrapper = OuroNativeZAttnMLPWrapper  # type: ignore[assignment]
    try:
        return okc.eval_wiki_ppl_ouro(model, tok, wiki_texts, bus=bus)
    finally:
        oz.OuroNativeZWrapper = orig_wrapper  # type: ignore[assignment]


def _atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-2.6B")
    ap.add_argument("--out", default="benchmarks/editformer/results_ouro_knowledge_kv_v2.json")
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
    train_pairs = build_balanced_isolated_pairs(world, seed=2026)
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

    bus = OuroKVAttnMLPBus(d_model=d_model, write_attn_layers=[15, 23, 31, 39, 45], n_slots=a.n_slots).to(dev)
    torch.cuda.reset_peak_memory_stats()
    tr_stats = _train_kv_v2(model, tok, bus, train_pairs, prose_pool, steps=steps, lr=a.lr, prose_kl=a.prose_kl)
    bus.eval()
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    print(
        f"[hydrastream_kv_v2 ({bus.size_mb_fp16()} MB)] steps={steps} | train_s={tr_stats['train_s']}s | "
        f"loss={tr_stats['final_loss']} | kl={tr_stats['final_prose_kl']} | peak_vram={peak_vram_gb} GB",
        flush=True,
    )

    tier_res: dict[str, Any] = {}
    for tname, items in tiers.items():
        r = _eval_tier_v2(model, tok, items, bus=bus, max_new=max_new)
        r.pop("hits", None)
        tier_res[tname] = r
        print(f"  [kv_v2 | {tname}] {r['k']} ({r['acc']}, {r['s']}s)", flush=True)

    wiki_v2 = _eval_wiki_v2(model, tok, wiki_texts, bus=bus)
    print(f"  [kv_v2 | WikiText-2 PPL] {wiki_v2} (base={wiki_base})", flush=True)

    out = {
        "model": a.model,
        "cartridge_size_mb_fp16": bus.size_mb_fp16(),
        "n_slots": a.n_slots,
        "train": {
            "n_atomic_pairs": len(train_pairs),
            "steps": steps,
            "train_s": tr_stats["train_s"],
            "final_loss": tr_stats["final_loss"],
            "final_kl": tr_stats["final_prose_kl"],
            "peak_vram_gb": peak_vram_gb,
        },
        "tiers": tier_res,
        "wiki_ppl": {"base": wiki_base, "hydrastream_kv_v2_unrouted": wiki_v2},
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(out_path, out)
    print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
