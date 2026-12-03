"""`HydraStream-Warp v2` (`Attn + MLP` Writers): Closing Pass 4 -> Pass 2 (`~1.9x` Physical Speed) on `Ouro-2.6B`.

Upgrades `HydraStream-Warp` v1 (`4.16 MB`, `Attn`-only -> `70.8%` P2-only @ `1.90x`, `75.0%` +Gate @ `1.56x`,
Wiki PPL `24.59 -> 19.39`) with the exact architectural upgrade proven in `HydraStream-Vault`:
  - `OuroPassWarpV2Bus` (`~6.66 MB` fp16): reads strictly `Pass 0` (acyclic), writes into **BOTH `self_attn` AND `mlp`**
    of layers `[15, 23, 31, 39, 45]` during `Pass 1` (1-indexed Pass 2 = 96 layers), plus bounded `lm_head` `delta_logits`.
  - Zero-initialized `attn_writers` + `mlp_writers` -> bit-exact `0.000000` diff at `z=0`.
  - Trained for `500` steps (`~170 s`, ONLY `48` layers in backward!) against the exact same frozen Pass-4 teacher
    (`z_base_early_exit.pt`) and evaluated on the exact same `ARC-Challenge (100)`, `WikiText-2 (24)`, and physical
    `bs=1` `GSM8K (24, [48:72])` benchmarks as `Warp v1`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_ouro_energy_early_exit as ee  # noqa: E402
import experiment_ouro_grpo as grpo_u  # noqa: E402
import experiment_ouro_modular_z_transformer as om  # noqa: E402
import experiment_ouro_pass_warp as pw  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402


class OuroPassWarpV2Bus(om.OuroSplitPassZTransformer):
    """`HydraStream-Warp v2`: Reads Pass 0, writes BOTH `self_attn` and `mlp` in Pass 1 (96L = ~1.9x speed)."""

    def __init__(self, d_model: int, write_attn_layers: list[int], **kwargs: Any) -> None:
        super().__init__(
            d_model=d_model,
            write_attn_layers=write_attn_layers,
            read_passes=(0,),
            write_passes=(1,),
            **kwargs,
        )
        self.mlp_writers = nn.ModuleList(
            [nn.Linear(self.d_side, self.d_model, bias=False) for _ in self.write_attn_layers]
        )
        for mw in self.mlp_writers:
            nn.init.zeros_(mw.weight)  # Bit-exact 0 at init!

    def mlp_delta(self, write_idx: int, z_capped: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return self.mlp_writers[write_idx](z_capped).to(dtype)


def make_warp_v2_bus(d_model: int, dev: torch.device) -> OuroPassWarpV2Bus:
    return OuroPassWarpV2Bus(
        d_model=d_model,
        write_attn_layers=[15, 23, 31, 39, 45],
        d_side=128,
        n_side_layers=2,
        n_heads=4,
        d_ff=256,
    ).to(dev)


def run_warp_v2_p1_only(
    model: nn.Module,
    warp_bus: OuroPassWarpV2Bus,
    cache: dict[str, Any],
    attention_mask: torch.Tensor | None = None,
    *,
    z_scale: float = 1.0,
) -> torch.Tensor:
    """Physically runs ONLY Pass 1 (48 layers) steering BOTH `self_attn` AND `mlp` -> Pass-2 warped logits."""
    h_p0 = cache["h_p0"]
    h = cache["h_in_p1"]
    ea = cache["extra_args"]
    kw = cache["kwargs"]

    kpm = None
    if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape[1] == h_p0.shape[1]:
        kpm = attention_mask.to(h_p0.device) > 0

    z_raw = warp_bus.compute_z([h_p0], key_padding_mask=kpm) * float(z_scale) if z_scale != 0.0 else None
    zc = warp_bus.pass_z_capped(z_raw, 0) if z_raw is not None else None

    layers = model.model.layers
    hooks: list = []
    if zc is not None:
        for wi, li in enumerate(warp_bus.write_attn_layers):
            def _mk_attn(w_idx: int):
                def _ha(_m, _i, out):
                    h0 = out[0] if isinstance(out, tuple) else out
                    d = warp_bus.attn_delta(w_idx, zc[:, -h0.shape[1]:, :], h0.dtype)
                    return ((h0 + d,) + out[1:]) if isinstance(out, tuple) else (h0 + d)
                return _ha

            def _mk_mlp(w_idx: int):
                def _hm(_m, _i, out):
                    h0 = out[0] if isinstance(out, tuple) else out
                    d = warp_bus.mlp_delta(w_idx, zc[:, -h0.shape[1]:, :], h0.dtype)
                    return ((h0 + d,) + out[1:]) if isinstance(out, tuple) else (h0 + d)
                return _hm

            hooks.append(layers[li].self_attn.register_forward_hook(_mk_attn(wi)))
            hooks.append(layers[li].mlp.register_forward_hook(_mk_mlp(wi)))

    try:
        for blk in layers:
            bo = blk(h, *ea, **kw)
            h = bo[0] if isinstance(bo, tuple) else bo
        h = model.model.norm(h)
    finally:
        for hk in hooks:
            hk.remove()

    logits = model.lm_head(h).float()
    if z_raw is not None:
        logits = logits + warp_bus.delta_logits(warp_bus.cap_z(z_raw), model.lm_head)
    return logits


class OuroWarpV2PhysicalWrapper(pw.OuroWarpPhysicalWrapper):
    """Extends `OuroWarpPhysicalWrapper` so Pass 1 ALSO steers `layers[li].mlp` via `warp_bus.mlp_delta`."""

    def __enter__(self) -> "OuroWarpV2PhysicalWrapper":
        super().__enter__()
        if self.warp_bus is not None and isinstance(self.warp_bus, OuroPassWarpV2Bus):
            layers = self.model.model.layers
            for wi, li in enumerate(self.warp_bus.write_attn_layers):
                def _mk_mlp(w_idx: int):
                    def _hm(_m, _i, out):
                        if self._pass_idx == 1 and self._z_warp_c is not None:
                            h0 = out[0] if isinstance(out, tuple) else out
                            d = self.warp_bus.mlp_delta(w_idx, self._z_warp_c[:, -h0.shape[1]:, :], h0.dtype)
                            return ((h0 + d,) + out[1:]) if isinstance(out, tuple) else (h0 + d)
                        return out
                    return _hm
                self._hooks.append(layers[li].mlp.register_forward_hook(_mk_mlp(wi)))
        return self


@torch.no_grad()
def greedy_decode_warp_v2(
    model: nn.Module,
    tok,
    prompts: list[str],
    *,
    warp_bus: OuroPassWarpV2Bus | None,
    fallback_p4_bus: om.OuroSplitPassZTransformer | None = None,
    neg_entropy_tau: float = float("-inf"),
    max_new: int = 140,
) -> tuple[list[str], dict[str, Any]]:
    orig = pw.OuroWarpPhysicalWrapper
    pw.OuroWarpPhysicalWrapper = OuroWarpV2PhysicalWrapper  # type: ignore[assignment]
    try:
        return pw.greedy_decode_warp(
            model,
            tok,
            prompts,
            warp_bus=warp_bus,
            fallback_p4_bus=fallback_p4_bus,
            neg_entropy_tau=neg_entropy_tau,
            max_new=max_new,
        )
    finally:
        pw.OuroWarpPhysicalWrapper = orig  # type: ignore[assignment]


@torch.no_grad()
def eval_warp_v2_arc_wiki(
    model: nn.Module,
    tok,
    arc_rows: list[dict],
    wiki_rows: list[list[int]],
    *,
    warp_bus: OuroPassWarpV2Bus,
) -> dict[str, float]:
    orig = pw.run_warp_p1_only
    pw.run_warp_p1_only = run_warp_v2_p1_only  # type: ignore[assignment]
    try:
        return pw.eval_p2_or_p4_arc_wiki(model, tok, arc_rows, wiki_rows, mode="p2_warp", warp_bus=warp_bus)
    finally:
        pw.run_warp_p1_only = orig  # type: ignore[assignment]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-2.6B")
    ap.add_argument("--teacher-ckpt", default="/vol/editformer/results_ouro26b_energy_early_exit_ckpt/z_base_early_exit.pt")
    ap.add_argument("--out", default="benchmarks/editformer/results_ouro26b_hydrastream_warp_v2.json")
    ap.add_argument("--ckpt-dir", default="/vol/editformer/results_ouro26b_hydrastream_warp_v2_ckpt")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    out_path = Path(a.out)
    ckpt_dir = Path(a.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        a.model, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    dev = next(model.parameters()).device
    d_model = int(model.config.hidden_size)
    print(f"Loaded frozen {a.model} (d={d_model})", flush=True)

    teacher_bus = om.OuroSplitPassZTransformer(
        d_model, [15, 23, 31, 39, 45], read_passes=(0, 1), write_passes=(2, 3), d_side=128, n_side_layers=2, n_heads=4, d_ff=256
    ).to(dev)
    if Path(a.teacher_ckpt).exists():
        teacher_bus.load_state_dict(torch.load(a.teacher_ckpt, map_location=dev))
        print(f"Loaded Pass-4 Teacher z_base from {a.teacher_ckpt}", flush=True)
    teacher_bus.eval()
    for p in teacher_bus.parameters():
        p.requires_grad_(False)

    torch.manual_seed(777)
    warp_bus = make_warp_v2_bus(d_model, dev)
    with torch.no_grad():
        xp = torch.randint(10, 1000, (1, 32), device=dev)
        ap_m = torch.ones((1, 32), dtype=torch.long, device=dev)
        cp = pw.capture_p0_and_p4_teacher(model, None, xp, ap_m)
        w0 = run_warp_v2_p1_only(model, warp_bus, cp, ap_m, z_scale=0.0)
        exact_p2_diff = float((w0 - model.lm_head(cp["h_p1_base"]).float()).abs().max().item())
    print(f"[Exactness Check] max|warp_v2_p1(z=0) - p2_base| = {exact_p2_diff:.6f} | size={warp_bus.size_mb_fp16()} MB", flush=True)

    df_g_tr = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_g_te = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    math_seqs = []
    for q, ans in zip(df_g_tr["question"][:1200], df_g_tr["answer"][:1200]):
        p_ids = om._encode_prompt(tok, str(q), max_len=160)
        a_ids = tok(" " + re.sub(r"<<[^>]*>>", "", str(ans)).strip(), add_special_tokens=False).input_ids[:140]
        if len(a_ids) >= 4:
            math_seqs.append(p_ids + a_ids)
    ds_alp = load_dataset("tatsu-lab/alpaca", split="train[:800]")
    prose_seqs = [tok(str(r["output"]).strip(), add_special_tokens=False).input_ids[:160] for r in ds_alp if len(str(r["output"]).strip()) > 60]
    prose_seqs = [x for x in prose_seqs if len(x) >= 24]

    steps = 10 if a.smoke else a.steps
    bs = 4
    T_distill = 2.0
    opt = torch.optim.AdamW(warp_bus.parameters(), lr=1.5e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)
    rng = random.Random(777)
    torch.cuda.reset_peak_memory_stats()
    t_tr0 = time.perf_counter()
    kl_hist: list[float] = []
    warp_bus.train()

    for step in range(1, steps + 1):
        sub = [rng.choice(math_seqs) for _ in range(2)] + [rng.choice(prose_seqs) for _ in range(2)]
        L = max(len(x) for x in sub)
        inp = torch.full((bs, L), tok.pad_token_id, dtype=torch.long, device=dev)
        att = torch.zeros((bs, L), dtype=torch.long, device=dev)
        for j, x in enumerate(sub):
            inp[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=dev)
            att[j, : len(x)] = 1

        cache = pw.capture_p0_and_p4_teacher(model, teacher_bus, inp, att)
        t_logits = cache["teacher_logits"][:, :-1]
        del cache["teacher_logits"]

        opt.zero_grad(set_to_none=True)
        s_logits = run_warp_v2_p1_only(model, warp_bus, cache, att, z_scale=1.0)[:, :-1]
        mask = att[:, 1:].bool()
        t_prob = F.softmax(t_logits[mask] / T_distill, dim=-1)
        s_logp = F.log_softmax(s_logits[mask] / T_distill, dim=-1)
        kl_loss = F.kl_div(s_logp, t_prob, reduction="batchmean") * (T_distill ** 2)
        ce_loss = F.cross_entropy(s_logits[mask], inp[:, 1:][mask])
        loss = kl_loss + 0.2 * ce_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(warp_bus.parameters(), 1.0)
        opt.step()
        sched.step()
        kl_hist.append(float(kl_loss.item()))
        del cache, t_logits, s_logits, loss

        if step in {1, 50, 100, 250, 400, steps} or step % 100 == 0:
            print(f"  [HydraStream-Warp v2] step {step:3d}/{steps} kl={np.mean(kl_hist[-20:]):.4f} ({time.perf_counter()-t_tr0:.1f}s)", flush=True)

    train_s = round(time.perf_counter() - t_tr0, 1)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    torch.save(warp_bus.state_dict(), ckpt_dir / "hydrastream_warp_v2.pt")
    warp_bus.eval()
    print(f"[HydraStream-Warp v2] Trained {steps} steps in {train_s}s | peak_vram={peak_vram_gb} GB", flush=True)

    n_arc = 8 if a.smoke else 100
    n_wiki = 4 if a.smoke else 24
    n_gsm = 4 if a.smoke else 24
    max_new = 24 if a.smoke else 140
    arc_rows = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split=f"test[:{n_arc}]"))
    wk = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wiki_rows = [tok(t.strip(), add_special_tokens=False).input_ids[:192] for t in wk["text"] if len(t.strip()) > 400 and not t.strip().startswith("=")][:n_wiki]
    gsm_qs = [str(x) for x in df_g_te["question"][48 : 48 + n_gsm]]
    gsm_golds = [zs._extract_gsm8k_num(str(x)) for x in df_g_te["answer"][48 : 48 + n_gsm]]

    aw_p4_teach = pw.eval_p2_or_p4_arc_wiki(model, tok, arc_rows, wiki_rows, mode="p4", p4_bus=teacher_bus)
    aw_warp_v2 = eval_warp_v2_arc_wiki(model, tok, arc_rows, wiki_rows, warp_bus=warp_bus)
    print(f"\n[ARC/Wiki] Warp_v2_P2 (2x speed!): {aw_warp_v2} | P4_teacher: {aw_p4_teach}", flush=True)

    gen_arms: dict[str, Any] = {}
    for arm_name, wb, fb, tau in [
        ("p4_teacher_hydrastream", None, teacher_bus, float("inf")),
        ("hydrastream_warp_v2_p2_only", warp_bus, None, float("-inf")),
        ("hydrastream_warp_v2_plus_entropy_gate", warp_bus, teacher_bus, -0.726),
    ]:
        outs, sp = greedy_decode_warp_v2(model, tok, gsm_qs, warp_bus=wb, fallback_p4_bus=fb, neg_entropy_tau=tau, max_new=max_new)
        hits = [int(zs._extract_gsm8k_num(o) == g and g is not None) for o, g in zip(outs, gsm_golds)]
        gen_arms[arm_name] = {
            "gsm8k_acc": round(float(np.mean(hits)), 4),
            "gsm8k_k": f"{sum(hits)}/{len(hits)}",
            "speed": sp,
            "hits": hits,
        }
        print(
            f"  [{arm_name:40s}] GSM8K={gen_arms[arm_name]['gsm8k_k']} ({gen_arms[arm_name]['gsm8k_acc']}) "
            f"tok/s={sp['tok_s']} avg_p={sp['avg_passes']} exit={sp['exit_p2_rate']} t={sp['elapsed_s']}s",
            flush=True,
        )

    base_tps = gen_arms["p4_teacher_hydrastream"]["speed"]["tok_s"]
    for v in gen_arms.values():
        v["speedup_vs_p4"] = round(v["speed"]["tok_s"] / max(base_tps, 1e-6), 3)

    paired = {
        "warp_v2_p2_vs_p4": grpo_u._paired_bootstrap(gen_arms["hydrastream_warp_v2_p2_only"]["hits"], gen_arms["p4_teacher_hydrastream"]["hits"]),
        "warp_v2_gate_vs_p4": grpo_u._paired_bootstrap(gen_arms["hydrastream_warp_v2_plus_entropy_gate"]["hits"], gen_arms["p4_teacher_hydrastream"]["hits"]),
    }
    for v in gen_arms.values():
        v.pop("hits", None)

    out = {
        "model": a.model,
        "warp_v2_size_mb_fp16": warp_bus.size_mb_fp16(),
        "exact_p2_max_diff": round(exact_p2_diff, 6),
        "train": {"steps": steps, "train_s": train_s, "peak_vram_gb": peak_vram_gb, "final_kl": round(float(np.mean(kl_hist[-20:])), 4)},
        "arc_wiki": {"warp_v2_p2_only": aw_warp_v2, "p4_teacher": aw_p4_teach},
        "physical_gsm8k": gen_arms,
        "paired": paired,
        "elapsed_s": round(time.time() - t0, 1),
    }
    pw._atomic_json(out_path, out)
    print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
