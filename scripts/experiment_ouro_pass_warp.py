"""`HydraStream-Warp`: Distilling Pass 4 (192 layers) -> Pass 2 (96 layers, TRUE 2.0x speed) on `ByteDance/Ouro-2.6B`.

Architecture (`OuroPassWarpBus`, ~4.4 MB FP16):
  - Read: Strictly `Pass 0` (`h_p0`, 48 frozen layers — 100% acyclic, zero feedback into Pass 0).
  - Write: Steers `Pass 1` (1-indexed Pass 2, layers 48..95) at `write_attn_layers = [15, 23, 31, 39, 45]`
    plus bounded `lm_head` `delta_logits`!
  - Training (ONLY 1 PASS = 48 LAYERS IN BACKPROP!):
      * Teacher (`no_grad`): `Ouro-2.6B + z_base` (84% GSM8K, 15.4 Wiki PPL) at Pass 4 (192 layers).
      * Student (`grad`): `Ouro-2.6B + Warp` at Pass 2 (96 layers), starting directly from cached `h_in_p1`!
      * Loss: `KL(softmax(L_p4/T) || softmax(L_p2_warp/T)) * T^2` on BOTH GSM8K + Alpaca/Wiki prose!
  - Inference:
      * `warp_p2_only`: ALWAYS exits physically after Pass 2 (96 layers -> **TRUE ~2.0x physical speedup!**).
      * `warp_plus_entropy_gate`: Exits after Pass 2 when `H <= tau`, else continues to Pass 4 (`z_base`)!

Evaluates apples-to-apples on `Ouro-2.6B`:
  - `GSM8K` (`n=40`, greedy, `max_new=140`) + `ARC-Challenge` (`n=100`) + `WikiText-2` (`24` passages)
  - Real physical `bs=1` wall-clock `tok/s` and speedup on `n=20` GSM8K (`max_new=140`).
"""
from __future__ import annotations

import argparse
import gc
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
import experiment_qwen3b_quant_zshield as zs  # noqa: E402


def _atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def make_warp_bus(d_model: int, dev: torch.device) -> om.OuroSplitPassZTransformer:
    """`HydraStream-Warp` bus: reads ONLY Pass 0, writes ONLY Pass 1 (1-indexed Pass 2 = 96 layers!)."""
    return om.OuroSplitPassZTransformer(
        d_model=d_model,
        write_attn_layers=[15, 23, 31, 39, 45],
        read_passes=(0,),
        write_passes=(1,),
        d_side=128,
        n_side_layers=2,
        n_heads=4,
        d_ff=256,
    ).to(dev)


@torch.no_grad()
def capture_p0_and_p4_teacher(
    model: nn.Module,
    teacher_bus: om.OuroSplitPassZTransformer | None,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Single `no_grad` teacher forward capturing Pass-0 state (`h_p0`, `h_in_p1`, `kwargs_p1`) AND Pass-4 teacher logits."""
    norm_outs: list[torch.Tensor] = []
    l0_state: dict[str, Any] = {"calls": 0, "h_in_p1": None, "extra_args": (), "kwargs": {}}

    def _pre_l0(_m, args, kwargs):
        if l0_state["calls"] == 1:
            l0_state["h_in_p1"] = args[0].detach()
            l0_state["extra_args"] = tuple(args[1:])
            l0_state["kwargs"] = dict(kwargs)
        l0_state["calls"] += 1

    def _norm_hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        norm_outs.append(h.detach())

    h1 = model.model.layers[0].register_forward_pre_hook(_pre_l0, with_kwargs=True)
    h2 = model.model.norm.register_forward_hook(_norm_hook)
    try:
        if teacher_bus is not None:
            with om.OuroNativeZWrapper(model, teacher_bus, z_scale=1.0) as w:
                _ = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                dl = teacher_bus.delta_logits(teacher_bus.cap_z(w._z_raw), model.lm_head) if w._z_raw is not None else 0.0
                teacher_logits = model.lm_head(norm_outs[-1]).float() + dl
        else:
            _ = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            teacher_logits = model.lm_head(norm_outs[-1]).float()
    finally:
        h1.remove()
        h2.remove()

    h_in_p1 = l0_state["h_in_p1"] if l0_state["h_in_p1"] is not None else norm_outs[0]
    return {
        "h_p0": norm_outs[0],
        "h_p1_base": norm_outs[1],
        "h_in_p1": h_in_p1,
        "extra_args": l0_state["extra_args"],
        "kwargs": l0_state["kwargs"],
        "teacher_logits": teacher_logits,
    }


def run_warp_p1_only(
    model: nn.Module,
    warp_bus: om.OuroSplitPassZTransformer,
    cache: dict[str, Any],
    attention_mask: torch.Tensor | None = None,
    *,
    z_scale: float = 1.0,
) -> torch.Tensor:
    """Physically runs ONLY Pass 1 (48 layers = 25% of Ouro!) from cached `h_in_p1` -> Pass-2 warped logits."""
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
            def _mk(w_idx: int):
                def _ha(_m, _i, out):
                    h0 = out[0] if isinstance(out, tuple) else out
                    d = warp_bus.attn_delta(w_idx, zc[:, -h0.shape[1]:, :], h0.dtype)
                    if isinstance(out, tuple):
                        return (h0 + d,) + out[1:]
                    return h0 + d
                return _ha
            hooks.append(layers[li].self_attn.register_forward_hook(_mk(wi)))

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


class OuroWarpPhysicalWrapper:
    """Physical Pass-2 early-exit wrapper with `HydraStream-Warp` active in Pass 1 (96 layers total = 2.0x speed!).

    - If `entropy_tau` is `-inf`: ALWAYS exits physically after Pass 2 (96 layers -> 2.0x speedup!).
    - If `entropy_tau` is finite (e.g., `-0.726`): exits after Pass 2 if `-entropy >= entropy_tau`,
      else cleanly continues through Passes 2 & 3 (optional `fallback_p4_bus` active)!
    """

    def __init__(
        self,
        model: nn.Module,
        warp_bus: om.OuroSplitPassZTransformer | None,
        *,
        fallback_p4_bus: om.OuroSplitPassZTransformer | None = None,
        neg_entropy_tau: float = float("-inf"),
    ) -> None:
        self.model = model
        self.warp_bus = warp_bus
        self.fallback_p4_bus = fallback_p4_bus
        self.neg_entropy_tau = float(neg_entropy_tau)
        self._hooks: list = []
        self._pass_idx = 0
        self._attn_mask_2d: torch.Tensor | None = None
        self._z_warp: torch.Tensor | None = None
        self._z_warp_c: torch.Tensor | None = None
        self._p4_read_buf: dict[int, torch.Tensor] = {}
        self._z_p4: torch.Tensor | None = None
        self._z_p4_cache: dict[int, torch.Tensor] = {}
        self.stats = {"exited_p2": 0, "full_p4": 0}

    def __enter__(self) -> "OuroWarpPhysicalWrapper":
        def _pre(_m, args, kwargs):
            self._pass_idx = 0
            self._z_warp = None
            self._z_warp_c = None
            self._p4_read_buf.clear()
            self._z_p4 = None
            self._z_p4_cache.clear()
            am = kwargs.get("attention_mask", None)
            self._attn_mask_2d = am if (isinstance(am, torch.Tensor) and am.ndim == 2) else None

        self._hooks.append(self.model.register_forward_pre_hook(_pre, with_kwargs=True))

        def _norm_hook(_m, _i, out):
            p = self._pass_idx
            h = out[0] if isinstance(out, tuple) else out
            kpm = None
            if self._attn_mask_2d is not None and self._attn_mask_2d.shape[1] == h.shape[1]:
                kpm = self._attn_mask_2d.to(h.device) > 0

            if p == 0:
                if self.warp_bus is not None:
                    self._z_warp = self.warp_bus.compute_z([h.detach()], key_padding_mask=kpm)
                    self._z_warp_c = self.warp_bus.pass_z_capped(self._z_warp, 0)
                if self.fallback_p4_bus is not None:
                    self._p4_read_buf[0] = h.detach()
            elif p == 1:
                logits_last = self.model.lm_head(h[:, -1:, :]).float()
                if self.warp_bus is not None and self._z_warp is not None:
                    zc = self.warp_bus.cap_z(self._z_warp)[:, -1:, :]
                    logits_last = logits_last + self.warp_bus.delta_logits(zc, self.model.lm_head)
                should_exit = False
                if self.neg_entropy_tau == float("-inf"):
                    should_exit = True
                elif math.isfinite(self.neg_entropy_tau):
                    logp = F.log_softmax(logits_last, dim=-1)
                    neg_ent = float((logp.exp() * logp).sum(dim=-1).min().item())
                    should_exit = (neg_ent >= self.neg_entropy_tau)
                if should_exit:
                    self.stats["exited_p2"] += 1
                    self._pass_idx += 1
                    raise ee._EarlyExitSignal(logits_last[:, 0, :])
                self.stats["full_p4"] += 1
                if self.fallback_p4_bus is not None:
                    self._p4_read_buf[1] = h.detach()
                    hs = [self._p4_read_buf[0], self._p4_read_buf[1]]
                    self._z_p4 = self.fallback_p4_bus.compute_z(hs, key_padding_mask=kpm)
                    self._z_p4_cache.clear()
            self._pass_idx += 1

        self._hooks.append(self.model.model.norm.register_forward_hook(_norm_hook))

        layers = self.model.model.layers
        write_layers = self.warp_bus.write_attn_layers if self.warp_bus is not None else (
            self.fallback_p4_bus.write_attn_layers if self.fallback_p4_bus is not None else []
        )
        for wi, li in enumerate(write_layers):
            def _mk(w_idx: int):
                def _ha(_m, _i, out):
                    h0 = out[0] if isinstance(out, tuple) else out
                    if self._pass_idx == 1 and self.warp_bus is not None and self._z_warp_c is not None:
                        d = self.warp_bus.attn_delta(w_idx, self._z_warp_c[:, -h0.shape[1]:, :], h0.dtype)
                        return ((h0 + d,) + out[1:]) if isinstance(out, tuple) else (h0 + d)
                    if self._pass_idx in (2, 3) and self.fallback_p4_bus is not None and self._z_p4 is not None:
                        slot = self._pass_idx - 2
                        if slot not in self._z_p4_cache:
                            self._z_p4_cache[slot] = self.fallback_p4_bus.pass_z_capped(self._z_p4, slot)
                        d = self.fallback_p4_bus.attn_delta(w_idx, self._z_p4_cache[slot][:, -h0.shape[1]:, :], h0.dtype)
                        return ((h0 + d,) + out[1:]) if isinstance(out, tuple) else (h0 + d)
                    return out
                return _ha
            self._hooks.append(layers[li].self_attn.register_forward_hook(_mk(wi)))

        lm_head = self.model.lm_head

        def _head_hook(_m, _i, out):
            if self._pass_idx >= 4 and self.fallback_p4_bus is not None and self._z_p4 is not None:
                zc = self.fallback_p4_bus.cap_z(self._z_p4)[:, -out.shape[1]:, :]
                return out + self.fallback_p4_bus.delta_logits(zc, lm_head).to(out.dtype)
            return out

        self._hooks.append(lm_head.register_forward_hook(_head_hook))
        return self

    def __exit__(self, *_a) -> None:
        for hk in self._hooks:
            hk.remove()
        self._hooks.clear()


@torch.no_grad()
def greedy_decode_warp(
    model: nn.Module,
    tok,
    prompts: list[str],
    *,
    warp_bus: om.OuroSplitPassZTransformer | None,
    fallback_p4_bus: om.OuroSplitPassZTransformer | None = None,
    neg_entropy_tau: float = float("-inf"),
    max_new: int = 140,
) -> tuple[list[str], dict[str, Any]]:
    dev = next(model.parameters()).device
    eos_id = tok.eos_token_id
    stop_markers = ("\nUser:", "\nHuman:", "<|im_end|>", "<|endoftext|>")
    outs: list[str] = []
    total_toks = 0
    t0 = time.perf_counter()

    with OuroWarpPhysicalWrapper(model, warp_bus, fallback_p4_bus=fallback_p4_bus, neg_entropy_tau=neg_entropy_tau) as w:
        for p in prompts:
            ids = om._encode_prompt(tok, p, max_len=192)
            cur = torch.tensor([ids], dtype=torch.long, device=dev)
            gen_ids: list[int] = []
            for _ in range(max_new):
                try:
                    out = model(input_ids=cur, use_cache=False)
                    next_logits = out.logits[:, -1, :]
                except ee._EarlyExitSignal as sig:
                    next_logits = sig.logits_last
                nxt = int(next_logits.argmax(dim=-1).item())
                gen_ids.append(nxt)
                total_toks += 1
                if eos_id is not None and nxt == eos_id:
                    break
                cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
                if len(gen_ids) % 8 == 0:
                    tail = tok.decode(gen_ids[-12:], skip_special_tokens=True)
                    if any(mk in tail for mk in stop_markers):
                        break
            txt = tok.decode(gen_ids, skip_special_tokens=True)
            for mk in stop_markers:
                if mk in txt:
                    txt = txt.split(mk)[0]
            outs.append(txt.strip())
        p2_n, p4_n = w.stats["exited_p2"], w.stats["full_p4"]

    dt = max(time.perf_counter() - t0, 1e-6)
    n_st = max(1, p2_n + p4_n)
    return outs, {
        "tok_s": round(total_toks / dt, 2),
        "total_toks": total_toks,
        "elapsed_s": round(dt, 1),
        "exit_p2_rate": round(p2_n / n_st, 4),
        "avg_passes": round((2.0 * p2_n + 4.0 * p4_n) / n_st, 3),
    }


@torch.no_grad()
def eval_p2_or_p4_arc_wiki(
    model: nn.Module,
    tok,
    arc_rows: list[dict],
    wiki_rows: list[list[int]],
    *,
    mode: str,
    warp_bus: om.OuroSplitPassZTransformer | None = None,
    p4_bus: om.OuroSplitPassZTransformer | None = None,
) -> dict[str, float]:
    dev = next(model.parameters()).device

    def _get_logits(inp: torch.Tensor, att: torch.Tensor | None = None) -> torch.Tensor:
        if mode == "p4":
            c = capture_p0_and_p4_teacher(model, p4_bus, inp, att)
            return c["teacher_logits"]
        c = capture_p0_and_p4_teacher(model, None, inp, att)
        if mode == "p2_base":
            return model.lm_head(c["h_p1_base"]).float()
        return run_warp_p1_only(model, warp_bus, c, att, z_scale=1.0)

    arc_hits = []
    for r in arc_rows:
        p_ids = tok(f"Question: {r['question']}\nAnswer:", add_special_tokens=False).input_ids
        best_s, best_l = -1e9, ""
        for ch_t, ch_l in zip(r["choices"]["text"], r["choices"]["label"]):
            c_ids = tok(" " + ch_t, add_special_tokens=False).input_ids
            ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device=dev)
            lg = _get_logits(ids)[0, len(p_ids) - 1 : -1]
            sc = float(F.log_softmax(lg, dim=-1)[torch.arange(len(c_ids), device=dev), torch.tensor(c_ids, device=dev)].mean().item())
            if sc > best_s:
                best_s, best_l = sc, ch_l
        arc_hits.append(int(best_l == r["answerKey"]))

    nlls = []
    for s in range(0, len(wiki_rows), 8):
        sub = wiki_rows[s : s + 8]
        L = max(len(x) for x in sub)
        inp = torch.full((len(sub), L), tok.pad_token_id, dtype=torch.long, device=dev)
        att = torch.zeros((len(sub), L), dtype=torch.long, device=dev)
        for j, x in enumerate(sub):
            inp[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=dev)
            att[j, : len(x)] = 1
        lg = _get_logits(inp, att)[:, :-1]
        tgt = inp[:, 1:]
        lt = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none").view_as(tgt)
        for j, x in enumerate(sub):
            nlls.append(float(lt[j, : len(x) - 1].mean().item()))
    return {
        "arc_acc": round(float(np.mean(arc_hits)), 4),
        "wiki_ppl": round(float(math.exp(min(float(np.mean(nlls)), 20.0))), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-2.6B")
    ap.add_argument("--teacher-ckpt", default="/vol/editformer/results_ouro26b_energy_early_exit_ckpt/z_base_early_exit.pt")
    ap.add_argument("--out", default="benchmarks/editformer/results_ouro26b_hydrastream_warp.json")
    ap.add_argument("--ckpt-dir", default="/vol/editformer/results_ouro26b_hydrastream_warp_ckpt")
    ap.add_argument("--steps", type=int, default=300)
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

    # Load frozen Pass-4 Teacher (`z_base` 84% GSM8K)
    teacher_bus = om.OuroSplitPassZTransformer(
        d_model, [15, 23, 31, 39, 45], read_passes=(0, 1), write_passes=(2, 3), d_side=128, n_side_layers=2, n_heads=4, d_ff=256
    ).to(dev)
    if Path(a.teacher_ckpt).exists():
        teacher_bus.load_state_dict(torch.load(a.teacher_ckpt, map_location=dev))
        print(f"Loaded Pass-4 Teacher z_base from {a.teacher_ckpt}", flush=True)
    teacher_bus.eval()
    for p in teacher_bus.parameters():
        p.requires_grad_(False)

    # Build HydraStream-Warp Bus (`Pass 0 -> Pass 1`, ~4.4 MB FP16)
    torch.manual_seed(777)
    warp_bus = make_warp_bus(d_model, dev)
    with torch.no_grad():
        xp = torch.randint(10, 1000, (1, 32), device=dev)
        ap_m = torch.ones((1, 32), dtype=torch.long, device=dev)
        cp = capture_p0_and_p4_teacher(model, None, xp, ap_m)
        w0 = run_warp_p1_only(model, warp_bus, cp, ap_m, z_scale=0.0)
        exact_p2_diff = float((w0 - model.lm_head(cp["h_p1_base"]).float()).abs().max().item())
    print(f"[Exactness Check] max|warp_p1(z=0) - p2_base| = {exact_p2_diff:.6f} | size={warp_bus.size_mb_fp16()} MB", flush=True)

    # Datasets: GSM8K + Alpaca prose (for general Pass-4 -> Pass-2 distillation!) + ARC + WikiText-2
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

    # Train HydraStream-Warp via Pass-4 -> Pass-2 KL Self-Distillation (ONLY 48 layers in backward!)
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
        # Mix 60% math + 40% prose in every batch so Warp accelerates BOTH math & general language!
        sub = [rng.choice(math_seqs) for _ in range(2)] + [rng.choice(prose_seqs) for _ in range(2)]
        L = max(len(x) for x in sub)
        inp = torch.full((bs, L), tok.pad_token_id, dtype=torch.long, device=dev)
        att = torch.zeros((bs, L), dtype=torch.long, device=dev)
        for j, x in enumerate(sub):
            inp[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=dev)
            att[j, : len(x)] = 1

        cache = capture_p0_and_p4_teacher(model, teacher_bus, inp, att)
        t_logits = cache["teacher_logits"][:, :-1]  # (B, L-1, V)
        del cache["teacher_logits"]

        opt.zero_grad(set_to_none=True)
        s_logits = run_warp_p1_only(model, warp_bus, cache, att, z_scale=1.0)[:, :-1]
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

        if step in {1, 50, 100, 200, steps} or step % 50 == 0:
            print(f"  [HydraStream-Warp] step {step:3d}/{steps} kl={np.mean(kl_hist[-20:]):.4f} ({time.perf_counter()-t_tr0:.1f}s)", flush=True)

    train_s = round(time.perf_counter() - t_tr0, 1)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    torch.save(warp_bus.state_dict(), ckpt_dir / "hydrastream_warp.pt")
    warp_bus.eval()
    print(f"[HydraStream-Warp] Trained {steps} steps in {train_s}s | peak_vram={peak_vram_gb} GB", flush=True)

    # Evaluate ARC-Challenge + WikiText-2 + Real Physical `bs=1` GSM8K Decoding!
    n_arc = 8 if a.smoke else 100
    n_wiki = 4 if a.smoke else 24
    n_gsm = 4 if a.smoke else 24
    max_new = 24 if a.smoke else 140
    arc_rows = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split=f"test[:{n_arc}]"))
    wk = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wiki_rows = [tok(t.strip(), add_special_tokens=False).input_ids[:192] for t in wk["text"] if len(t.strip()) > 400 and not t.strip().startswith("=")][:n_wiki]
    gsm_qs = [str(x) for x in df_g_te["question"][48 : 48 + n_gsm]]
    gsm_golds = [zs._extract_gsm8k_num(str(x)) for x in df_g_te["answer"][48 : 48 + n_gsm]]

    aw_p2_base = eval_p2_or_p4_arc_wiki(model, tok, arc_rows, wiki_rows, mode="p2_base")
    aw_p4_teach = eval_p2_or_p4_arc_wiki(model, tok, arc_rows, wiki_rows, mode="p4", p4_bus=teacher_bus)
    aw_warp_p2 = eval_p2_or_p4_arc_wiki(model, tok, arc_rows, wiki_rows, mode="p2_warp", warp_bus=warp_bus)
    print(
        f"\n[ARC/Wiki] P2_base: {aw_p2_base} | Warp_P2 (2x speed!): {aw_warp_p2} | P4_teacher: {aw_p4_teach}",
        flush=True,
    )

    gen_arms: dict[str, Any] = {}
    for arm_name, wb, fb, tau in [
        ("p4_teacher_hydrastream", None, teacher_bus, float("inf")),
        ("p2_base_unwarped", None, None, float("-inf")),
        ("hydrastream_warp_p2_only", warp_bus, None, float("-inf")),
        ("hydrastream_warp_plus_entropy_gate", warp_bus, teacher_bus, -0.726),
    ]:
        outs, sp = greedy_decode_warp(model, tok, gsm_qs, warp_bus=wb, fallback_p4_bus=fb, neg_entropy_tau=tau, max_new=max_new)
        hits = [int(zs._extract_gsm8k_num(o) == g and g is not None) for o, g in zip(outs, gsm_golds)]
        gen_arms[arm_name] = {
            "gsm8k_acc": round(float(np.mean(hits)), 4),
            "gsm8k_k": f"{sum(hits)}/{len(hits)}",
            "speed": sp,
            "hits": hits,
        }
        print(
            f"  [{arm_name:34s}] GSM8K={gen_arms[arm_name]['gsm8k_k']} ({gen_arms[arm_name]['gsm8k_acc']}) "
            f"tok/s={sp['tok_s']} avg_p={sp['avg_passes']} exit={sp['exit_p2_rate']} t={sp['elapsed_s']}s",
            flush=True,
        )

    base_tps = gen_arms["p4_teacher_hydrastream"]["speed"]["tok_s"]
    for v in gen_arms.values():
        v["speedup_vs_p4"] = round(v["speed"]["tok_s"] / max(base_tps, 1e-6), 3)

    paired = {
        "warp_p2_vs_p2_base": grpo_u._paired_bootstrap(gen_arms["hydrastream_warp_p2_only"]["hits"], gen_arms["p2_base_unwarped"]["hits"]),
        "warp_gate_vs_p4": grpo_u._paired_bootstrap(gen_arms["hydrastream_warp_plus_entropy_gate"]["hits"], gen_arms["p4_teacher_hydrastream"]["hits"]),
    }
    for v in gen_arms.values():
        v.pop("hits", None)

    out = {
        "model": a.model,
        "warp_size_mb_fp16": warp_bus.size_mb_fp16(),
        "exact_p2_max_diff": round(exact_p2_diff, 6),
        "train": {"steps": steps, "train_s": train_s, "peak_vram_gb": peak_vram_gb, "final_kl": round(float(np.mean(kl_hist[-20:])), 4)},
        "arc_wiki": {"p2_base": aw_p2_base, "warp_p2_only": aw_warp_p2, "p4_teacher": aw_p4_teach},
        "physical_gsm8k": gen_arms,
        "paired": paired,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(out_path, out)
    print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
