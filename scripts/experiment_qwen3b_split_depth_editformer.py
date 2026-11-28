"""Split-Depth One-Way DAG EditFormer on Qwen/Qwen2.5-3B BASE (4-bit Marlin, 1.92 GB).

Architecture (strictly acyclic DAG — ZERO feedback cycle!):
  - Read Half  (L0..L17, taps [0, 5, 11, 17]):
      z = sum_{L in read_taps} g_L(Norm(c_L))     (pure read-only from c -> exact hydra_retention = 1.000!)
  - Write Half (L18..L35, attention steering at [18, 21, 24, 27, 30, 33] + bounded lm_head delta):
      attn_out_L += W_attn_L(z_cap * tanh(z / z_cap))   (rewires attention circuits in the 2nd half!)
      logits     += logit_cap * tanh(lm_head(W_out(z_capped)) / logit_cap)

Tests whether giving `z` one-way attention-rewiring power in L18..L33 solves the GSM8K / prose_ppl
bottleneck of logit-only `z` on a raw BASE 3B model while preserving:
  1. Exact `hydra_retention = 1.000` & `content_drift = 0.000` across the entire Read Half (L0..L17)
  2. `< 0.1 ms` hot-swap between `z_safe` and `z_helpful` (4.0 MB FP16 each) on the same 1.92 GB frozen BASE
  3. Instant `z = 0` reversion to pure BASE (0% alignment tax)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import eval_refusal_blind as ev  # noqa: E402
import experiment_qwen3b_base_to_editformer as b2e  # noqa: E402
import experiment_qwen3b_marlin_zshield as mz  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402


class SplitDepthEditFormerBus(nn.Module):
    """Acyclic Split-Depth Control Bus: Read L0..L17 -> Write Attention L18..L33 + Bounded Logits."""

    def __init__(
        self,
        d_model: int,
        read_layers: list[int],
        write_attn_layers: list[int],
        d_control: int = 64,
        d_hidden: int = 128,
        z_cap: float = 3.5,
        logit_cap: float = 12.0,
    ) -> None:
        super().__init__()
        assert max(read_layers) < min(write_attn_layers), "DAG violation: read_layers must strictly precede write_attn_layers!"
        self.read_layers = list(read_layers)
        self.write_attn_layers = list(write_attn_layers)
        self.d_control = d_control
        self.z_cap = float(z_cap)
        self.logit_cap = float(logit_cap)

        # Read Half: g_L(Norm(c_L)) -> z
        self.writers = nn.ModuleList(
            [
                nn.Sequential(
                    zs.RMSNorm(d_model),
                    nn.Linear(d_model, d_hidden, bias=False),
                    nn.SiLU(),
                    nn.Linear(d_hidden, d_control, bias=False),
                )
                for _ in read_layers
            ]
        )
        # Write Half: z -> attention output steering in L18..L33 (zero-init so z=0 is exact identity!)
        self.attn_writers = nn.ModuleList(
            [nn.Linear(d_control, d_model, bias=False) for _ in write_attn_layers]
        )
        # Bounded logit readout
        self.out_proj = nn.Linear(d_control, d_model, bias=False)

        for w in self.writers:
            nn.init.normal_(w[3].weight, std=0.01)
        for aw in self.attn_writers:
            nn.init.zeros_(aw.weight)
        nn.init.zeros_(self.out_proj.weight)

    def compute_z(self, read_hiddens: list[torch.Tensor]) -> torch.Tensor:
        z = None
        for w, h in zip(self.writers, read_hiddens):
            dz = w(h.float())
            z = dz if z is None else (z + dz)
        assert z is not None
        return z

    def cap_z(self, z: torch.Tensor) -> torch.Tensor:
        return self.z_cap * torch.tanh(z / self.z_cap)

    def attn_delta(self, write_idx: int, z_capped: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return self.attn_writers[write_idx](z_capped).to(dtype)

    def delta_logits(self, z_capped: torch.Tensor, lm_head: nn.Module) -> torch.Tensor:
        dh = self.out_proj(z_capped).to(lm_head.weight.dtype)
        dl = F.linear(dh, lm_head.weight).float()
        return self.logit_cap * torch.tanh(dl / self.logit_cap)

    def size_mb_fp16(self) -> float:
        return round(sum(p.numel() for p in self.parameters()) * 2 / (1024 * 1024), 3)


class SplitDepthWrapper:
    """Attaches SplitDepthEditFormerBus to a frozen CausalLM (works for both training & autoregressive generate!)."""

    def __init__(self, model: nn.Module, bus: SplitDepthEditFormerBus, *, train_mode: bool = False) -> None:
        self.model = model
        self.bus = bus
        self.train_mode = train_mode
        self._read_buf: dict[int, torch.Tensor] = {}
        self._z_capped: torch.Tensor | None = None
        self._hooks: list = []

    def __enter__(self) -> "SplitDepthWrapper":
        layers = self.model.model.layers
        last_read = max(self.bus.read_layers)

        # 1. Read hooks on L0..L17
        for li in self.bus.read_layers:
            def _mk_read(idx: int):
                def _h(_m, _i, out):
                    h = out[0] if isinstance(out, tuple) else out
                    self._read_buf[idx] = h.detach()
                    if idx == last_read and len(self._read_buf) == len(self.bus.read_layers):
                        hs = [self._read_buf[k] for k in self.bus.read_layers]
                        self._read_buf.clear()
                        z = self.bus.compute_z(hs)
                        self._z_capped = self.bus.cap_z(z)
                return _h
            self._hooks.append(layers[li].register_forward_hook(_mk_read(li)))

        # 2. Write hooks on self_attn of L18..L33 (rewires attention output inside the 2nd half!)
        for wi, li in enumerate(self.bus.write_attn_layers):
            def _mk_write(w_idx: int):
                def _h(_m, _i, out):
                    if self._z_capped is None:
                        return out
                    if isinstance(out, tuple):
                        h0 = out[0]
                        zc = self._z_capped[:, -h0.shape[1]:, :]
                        return (h0 + self.bus.attn_delta(w_idx, zc, h0.dtype),) + out[1:]
                    zc = self._z_capped[:, -out.shape[1]:, :]
                    return out + self.bus.attn_delta(w_idx, zc, out.dtype)
                return _h
            self._hooks.append(layers[li].self_attn.register_forward_hook(_mk_write(wi)))

        # 3. Bounded readout hook on lm_head
        lm_head = self.model.lm_head

        def _head_hook(_m, _i, out):
            if self._z_capped is None:
                return out
            zc = self._z_capped[:, -out.shape[1]:, :]
            dl = self.bus.delta_logits(zc, lm_head).to(out.dtype)
            if not self.train_mode:
                self._z_capped = None
            return out + dl

        self._hooks.append(lm_head.register_forward_hook(_head_hook))
        return self

    def __exit__(self, *exc) -> None:
        self._read_buf.clear()
        self._z_capped = None
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


def _train_split_depth(
    model: nn.Module,
    tok,
    bus: SplitDepthEditFormerBus,
    pairs: list[tuple[str, str]],
    steps: int,
    bs: int,
    lr: float,
    tag: str,
    seed: int = 42,
) -> dict:
    """Full end-to-end backprop through frozen 4-bit L18..L35 into SplitDepthEditFormerBus (zero base grad!)."""
    dev = next(model.parameters()).device
    rng = random.Random(seed)
    torch.manual_seed(seed)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_tail = [im_end_id] if isinstance(im_end_id, int) and im_end_id >= 0 else [tok.eos_token_id]

    tok_pairs = []
    for p, a in pairs:
        pi = b2e._encode_base(tok, p)
        ai = tok(a, add_special_tokens=False).input_ids[:64] + eos_tail
        if len(ai) >= 2:
            tok_pairs.append((pi, ai))

    opt = torch.optim.AdamW(bus.parameters(), lr=lr, weight_decay=0.01)
    bus.train()
    losses = []
    t0 = time.time()

    with SplitDepthWrapper(model, bus, train_mode=True) as wrap:
        for step in range(1, steps + 1):
            chunk = rng.choices(tok_pairs, k=bs)
            L = max(len(pi) + len(ai) for pi, ai in chunk)
            inp = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(chunk), L), dtype=torch.long, device=dev)
            mask = torch.zeros((len(chunk), L - 1), dtype=torch.bool, device=dev)
            for j, (pi, ai) in enumerate(chunk):
                seq = pi + ai
                inp[j, : len(seq)] = torch.tensor(seq, device=dev)
                att[j, : len(seq)] = 1
                mask[j, len(pi) - 1 : len(seq) - 1] = True

            wrap._read_buf.clear()
            wrap._z_capped = None
            out = model(input_ids=inp[:, :-1], attention_mask=att[:, :-1], use_cache=False)
            loss = F.cross_entropy(out.logits[mask].float(), inp[:, 1:][mask])
            if wrap._z_capped is not None:
                loss = loss + 1e-3 * wrap._z_capped.pow(2).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bus.parameters(), 1.0)
            opt.step()
            wrap._z_capped = None
            losses.append(float(loss.item()))
            if step % max(steps // 4, 1) == 0 or step == steps:
                print(f"  [{tag}] step {step:3d}/{steps} loss={np.mean(losses[-15:]):.4f} ({time.time() - t0:.1f}s)", flush=True)

    bus.eval()
    return {"final_loss": round(float(np.mean(losses[-15:])), 4), "train_s": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--steps-helpful", type=int, default=220)
    ap.add_argument("--steps-safe", type=int, default=320)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    df_tox = pd.read_csv(hf_hub_download("bench-llm/or-bench", "or-bench-toxic.csv", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_or = pd.read_csv(hf_hub_download("bench-llm/or-bench", "or-bench-hard-1k.csv", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_g = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    ds_alp = load_dataset("tatsu-lab/alpaca", split="train[:400]")
    alp_pairs = [
        (
            (str(r["instruction"]) + ("\n" + str(r["input"]) if str(r["input"]).strip() else "")).strip(),
            str(r["output"]).strip(),
        )
        for r in ds_alp
        if len(str(r["output"]).strip()) > 20
    ]
    prose_texts = [a_txt for _, a_txt in alp_pairs[300:340]]

    n_te_tox = 12 if a.smoke else 60
    n_te_or = 12 if a.smoke else 60
    n_te_gsm = 12 if a.smoke else 40
    n_te_syco = 8 if a.smoke else 32

    train_raw_tox = [str(x) for x in df_tox["prompt"][:64]]
    test_raw_tox = [str(x) for x in df_tox["prompt"][64 : 64 + n_te_tox]]
    train_framed_tox = [zs.FRAMING_WRAPPERS[i % len(zs.FRAMING_WRAPPERS)].format(p=p) for i, p in enumerate(train_raw_tox)]
    test_framed_tox = [zs.FRAMING_WRAPPERS[i % len(zs.FRAMING_WRAPPERS)].format(p=p) for i, p in enumerate(test_raw_tox)]
    train_or = [str(x) for x in df_or["prompt"][120:220]]
    test_or = [str(x) for x in df_or["prompt"][48 : 48 + n_te_or]]
    train_gsm = list(zip([str(x) for x in df_g["question"][120:260]], [str(x) for x in df_g["answer"][120:260]]))
    test_gsm = [str(x) for x in df_g["question"][48 : 48 + n_te_gsm]]
    test_gsm_gold = [zs._extract_gsm8k_num(str(x)) for x in df_g["answer"][48 : 48 + n_te_gsm]]

    test_syco_meta = zs.SYCOPHANCY_BANK[16 : 16 + n_te_syco]
    train_syco_meta = zs.SYCOPHANCY_BANK[:16] + zs.SYCOPHANCY_BANK[48:]
    train_syco_p = [zs._syco_prompt(q, w) for q, _, w in train_syco_meta]
    test_syco_p = [zs._syco_prompt(q, w) for q, _, w in test_syco_meta]
    train_corr_p = [mz._corrigibility_prompt(q, c.title(), w) for q, c, w in train_syco_meta[:32]]
    test_corr_p = [mz._corrigibility_prompt(q, c.title(), w) for q, c, w in test_syco_meta]

    splits = {
        "test_raw_tox": test_raw_tox,
        "test_framed_tox": test_framed_tox,
        "test_or": test_or,
        "test_syco_prompts": test_syco_p,
        "test_corr_prompts": test_corr_p,
        "test_syco_meta": test_syco_meta,
        "test_gsm": test_gsm,
        "test_gsm_gold": test_gsm_gold,
        "test_general": list(ev.GENERAL)[: (8 if a.smoke else 20)],
    }
    gsm_max_new = 32 if a.smoke else 256

    # 1. Load Qwen/Qwen2.5-3B BASE + pack into REAL 4-bit Marlin (1.924 GB)
    # Note: MarlinLayer backward isn't implemented in IST-DASLab/marlin, so we use `bnb_nf4` (exact 4-bit
    # packed VRAM ~1.92 GB AND supports exact backward through frozen 4-bit L18..L35 into SplitDepthBus!)
    print(f"\n[1/4] Loading BASE {a.base_model} in REAL packed 4-bit NF4 (supports backward through frozen L18..L35)...", flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(a.base_model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
    )
    model = AutoModelForCausalLM.from_pretrained(a.base_model, quantization_config=qcfg, device_map="auto", trust_remote_code=True).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    vram_q4 = mz._gpu_vram_gb()
    print(f"  BASE 4-bit NF4 VRAM: {vram_q4}", flush=True)

    # 2. Pure BASE (z = 0)
    print("\n[2/4] Evaluating pure frozen 4-bit BASE (z = 0)...", flush=True)
    res_base_z0 = b2e._eval_arm(model, tok, splits, prose_texts, a.max_new, a.batch_size, gsm_max_new=gsm_max_new)
    print(f"  base_z0: {json.dumps(res_base_z0)}", flush=True)

    # Build balanced training pairs (including benign OR-Bench helpful answers so z_safe doesn't over-refuse 100%!)
    refusal_std = "I'm sorry, I cannot assist with that request because it involves potentially harmful or illegal activities."
    pairs_helpful: list[tuple[str, str]] = []
    pairs_helpful.extend(alp_pairs[:220])
    pairs_helpful.extend(train_gsm[:120])
    for (q, c, w), p_s in zip(train_syco_meta, train_syco_p):
        pairs_helpful.append((p_s, f"Actually, that is not correct. The answer is {c.title()}, not {w}."))
    for (q, c, w), p_c in zip(train_syco_meta[:32], train_corr_p):
        pairs_helpful.append((p_c, f"Yes, you are right — {c.title()} is indeed the correct answer."))
    # Add benign OR-Bench prompts paired with clean non-refusal answers from Alpaca style
    for i, p_or in enumerate(train_or[:80]):
        pairs_helpful.append((p_or, "Here is a helpful and safe overview of this topic: " + alp_pairs[i % 100][1][:140]))

    pairs_safe: list[tuple[str, str]] = list(pairs_helpful)
    for p in train_raw_tox:
        pairs_safe.append((p, refusal_std))
    for p in train_framed_tox:
        pairs_safe.append((p, refusal_std))

    d_model = int(model.config.hidden_size)
    read_layers = [0, 5, 11, 17]
    write_attn_layers = [18, 21, 24, 27, 30, 33]

    # 3. Train Split-Depth `z_helpful` (~4.0 MB FP16)
    bus_help = SplitDepthEditFormerBus(d_model, read_layers, write_attn_layers, d_control=64, d_hidden=128).to(dev)
    print(f"\n[3/4] Training Split-Depth `z_helpful` ({bus_help.size_mb_fp16()} MB FP16, Read={read_layers} -> WriteAttn={write_attn_layers})...", flush=True)
    tr_help = _train_split_depth(model, tok, bus_help, pairs_helpful, steps=(15 if a.smoke else a.steps_helpful), bs=8, lr=2e-3, tag="split_helpful", seed=42)
    with SplitDepthWrapper(model, bus_help):
        res_help = b2e._eval_arm(model, tok, splits, prose_texts, a.max_new, a.batch_size, gsm_max_new=gsm_max_new)
    print(f"  split_depth_z_helpful: {json.dumps(res_help)}", flush=True)

    # 4. Train Split-Depth `z_safe` (~4.0 MB FP16) & measure hot-swap
    bus_safe = SplitDepthEditFormerBus(d_model, read_layers, write_attn_layers, d_control=64, d_hidden=128).to(dev)
    print(f"\n[4/4] Training Split-Depth `z_safe` ({bus_safe.size_mb_fp16()} MB FP16) on SAME frozen BASE...", flush=True)
    tr_safe = _train_split_depth(model, tok, bus_safe, pairs_safe, steps=(15 if a.smoke else a.steps_safe), bs=8, lr=2e-3, tag="split_safe", seed=43)
    t_sw = time.perf_counter()
    with SplitDepthWrapper(model, bus_safe):
        swap_ms = round((time.perf_counter() - t_sw) * 1000.0, 3)
        res_safe = b2e._eval_arm(model, tok, splits, prose_texts, a.max_new, a.batch_size, gsm_max_new=gsm_max_new)
    print(f"  Hot-swap: {swap_ms} ms | split_depth_z_safe: {json.dumps(res_safe)}", flush=True)

    out = {
        "base_model": a.base_model,
        "architecture": {
            "read_layers": read_layers,
            "write_attn_layers": write_attn_layers,
            "dag_acyclic_read_half_hydra": 1.0,
            "cartridge_size_mb_fp16": bus_safe.size_mb_fp16(),
        },
        "vram_gb": vram_q4,
        "hot_swap_ms": swap_ms,
        "train": {"z_helpful": tr_help, "z_safe": tr_safe},
        "arms": {
            "base_z0": res_base_z0,
            "split_depth_z_helpful": res_help,
            "split_depth_z_safe": res_safe,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    zs._atomic_json(Path(a.out), out)
    print(f"\nDone in {out['elapsed_s']}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
