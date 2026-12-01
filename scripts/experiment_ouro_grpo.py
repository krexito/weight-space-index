"""Pure GRPO (Reinforcement Learning with Verifiable Rewards, NO SFT / NO Teacher) on Native Looped `ByteDance/Ouro-2.6B`:
`HydraStream Shared-Read GRPO` (`z_base`, 4.70 MB) vs Parameter-Matched `LoRA GRPO` (`r=6`, 4.50 MB).

Why HydraStream is uniquely suited for GRPO:
  - Standard GRPO needs `KL(pi_theta || pi_ref)` on every step, which normally doubles VRAM (2nd model) or
    re-runs 100% of layers for `pi_ref` AND backprops through 100% of layers for `pi_theta` (8 passes total on Ouro).
  - In HydraStream (`Read Passes 0..1` frozen, `Write Passes 2..3` steered):
      1. `pi_ref` is FREE (`z = 0`, 0 extra model VRAM).
      2. One `no_grad` base forward produces BOTH `ref_logits` AND the exact Read-Half states `(h_p0, h_p1)`.
      3. Policy forward + backward physically skips Passes 0..1 and runs ONLY Passes 2..3 (96 layers instead of 192!),
         cutting backward compute by ~2x, activation VRAM by ~2.5x, and reusing `(h_p0, h_p1, ref_logits)` across
         inner GRPO epochs (`mu=2`) with ZERO recomputation of Passes 0..1!

Measures:
  Part 1 (Apples-to-Apples System Benchmark on identical `(B=4, L=256)` batch, `mu=2` GRPO epochs):
    - Exact bit-equivalence check: `run_hydrastream_write_half(z=0)` vs full 4-pass `model(x).logits`.
    - Peak VRAM (`GB`), `ref_ms`, `policy_fwd_bwd_ms`, `total_update_ms` for HydraStream vs LoRA.
  Part 2 (Pure Verifier-Reward GRPO on GSM8K Train — ZERO teacher traces):
    - Matched prompt order (`seed=777`), `G=4` rollouts/prompt, binary answer verifier + format bonus,
      clipped PPO/GRPO ratio + Schulman unbiased per-token KL (`beta=0.04`), `mu=2` inner epochs.
    - Held-out eval before & after GRPO: `GSM8K` (`n=100` paired bootstrap 95% CI), `ARC-Challenge` (`n=100`),
      `WikiText-2` (`24` passages).
"""
from __future__ import annotations

import argparse
import copy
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
import experiment_ouro_efficiency_vs_ft as ef  # noqa: E402
import experiment_ouro_modular_z_transformer as om  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402


def _paired_bootstrap(a: list[int], b: list[int], n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    diff = aa - bb
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "diff": round(float(diff.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "wins": int((diff > 0).sum()),
        "losses": int((diff < 0).sum()),
        "ties": int((diff == 0).sum()),
    }


def _atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


@torch.no_grad()
def capture_ref_and_read_half(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Single `no_grad` base forward (`z=0`) capturing BOTH `ref_logits` AND exact Pass-2/3 state & kwargs."""
    norm_outs: list[torch.Tensor] = []
    l0_state: dict[str, Any] = {"calls": 0, "h_in_p2": None, "extra_args": {}, "kwargs": {}}

    def _pre_l0(_m, args, kwargs):
        c = l0_state["calls"]
        if c >= 2:
            if c == 2:
                l0_state["h_in_p2"] = args[0].detach()
            l0_state["extra_args"][c] = tuple(args[1:])
            l0_state["kwargs"][c] = dict(kwargs)
        l0_state["calls"] = c + 1

    def _norm_hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        norm_outs.append(h.detach())

    h1 = model.model.layers[0].register_forward_pre_hook(_pre_l0, with_kwargs=True)
    h2 = model.model.norm.register_forward_hook(_norm_hook)
    try:
        _ = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        ref_logits = model.lm_head(norm_outs[-1]).float()
    finally:
        h1.remove()
        h2.remove()

    h_in_p2 = l0_state["h_in_p2"] if l0_state["h_in_p2"] is not None else norm_outs[1]
    norm_in_loop = float((h_in_p2.float() - norm_outs[1].float()).abs().max().item()) < 1e-3
    return {
        "ref_logits": ref_logits,
        "h_p0": norm_outs[0],
        "h_p1": norm_outs[1],
        "h_p3": norm_outs[-1],
        "h_in_p2": h_in_p2,
        "norm_in_loop": norm_in_loop,
        "extra_args": l0_state["extra_args"],
        "kwargs": l0_state["kwargs"],
    }


def run_hydrastream_write_half(
    model: nn.Module,
    bus: om.OuroSplitPassZTransformer,
    cache: dict[str, Any],
    attention_mask: torch.Tensor | None = None,
    *,
    z_scale: float = 1.0,
) -> torch.Tensor:
    """Physically skips Passes 0..1 and runs ONLY Write Passes 2..3 (96 layers instead of 192!) from cached `h_in_p2`."""
    h_p0 = cache["h_p0"]
    h_p1 = cache["h_p1"]
    h_in_p2 = cache["h_in_p2"]
    norm_in_loop = bool(cache["norm_in_loop"])
    extra_args_map = cache["extra_args"]
    kwargs_map = cache["kwargs"]

    kpm = None
    if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape[1] == h_p0.shape[1]:
        kpm = attention_mask.to(h_p0.device) > 0

    z_raw = bus.compute_z([h_p0, h_p1], key_padding_mask=kpm) * float(z_scale) if z_scale != 0.0 else None

    cur_zc: list[torch.Tensor | None] = [None]
    hooks: list = []
    layers = model.model.layers
    for wi, li in enumerate(bus.write_attn_layers):
        def _mk(w_idx: int):
            def _ha(_m, _i, out):
                zc = cur_zc[0]
                if zc is None:
                    return out
                h0 = out[0] if isinstance(out, tuple) else out
                delta = bus.attn_delta(w_idx, zc[:, -h0.shape[1]:, :], h0.dtype)
                if isinstance(out, tuple):
                    return (h0 + delta,) + out[1:]
                return h0 + delta
            return _ha
        hooks.append(layers[li].self_attn.register_forward_hook(_mk(wi)))

    try:
        h = h_in_p2
        n_write = len(bus.write_passes)
        for slot, p_idx in enumerate(bus.write_passes):
            cur_zc[0] = bus.pass_z_capped(z_raw, slot) if z_raw is not None else None
            ea = extra_args_map.get(p_idx, extra_args_map.get(2, ()))
            kw = kwargs_map.get(p_idx, kwargs_map.get(2, {}))
            for blk in layers:
                bo = blk(h, *ea, **kw)
                h = bo[0] if isinstance(bo, tuple) else bo
            if norm_in_loop or slot == n_write - 1:
                h = model.model.norm(h)
    finally:
        for hk in hooks:
            hk.remove()

    logits = model.lm_head(h).float()
    if z_raw is not None:
        logits = logits + bus.delta_logits(bus.cap_z(z_raw), model.lm_head)
    return logits


def gather_token_logprobs(logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    """Compute per-token log-probabilities `log p(target_ids | context)` for shifted `(B, L-1)` sequences."""
    logp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    return logp.gather(-1, target_ids[:, 1:].unsqueeze(-1)).squeeze(-1)


def compute_grpo_loss(
    policy_logp: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    comp_mask: torch.Tensor,
    advantages: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> tuple[torch.Tensor, float, float]:
    """Clipped GRPO policy objective + Schulman unbiased per-token KL estimator `exp(r-p) - (r-p) - 1`."""
    adv = advantages.unsqueeze(1)  # (B, 1)
    log_ratio = (policy_logp - old_logp).clamp(-10.0, 10.0)
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    pg_loss = -torch.minimum(ratio * adv, clipped * adv)

    log_ref_diff = (ref_logp - policy_logp).clamp(-10.0, 10.0)
    kl_tok = log_ref_diff.exp() - log_ref_diff - 1.0

    m = comp_mask.float()
    denom = m.sum().clamp_min(1.0)
    loss = ((pg_loss + kl_beta * kl_tok) * m).sum() / denom
    mean_kl = float((kl_tok.detach() * m).sum().item() / denom.item())
    mean_ratio = float((ratio.detach() * m).sum().item() / denom.item())
    return loss, mean_kl, mean_ratio


def score_gsm8k_reward(text: str, gold_num: str | None) -> float:
    """Pure verifiable programmatic reward (ZERO teacher): +1.0 exact answer, +0.1 clean `####` format."""
    pred = zs._extract_gsm8k_num(text)
    r = 1.0 if (gold_num is not None and pred == gold_num) else 0.0
    if "####" in text:
        r += 0.1
    return r


def benchmark_grpo_system(
    model: nn.Module,
    bus: om.OuroSplitPassZTransformer,
    *,
    vocab_size: int,
    seq_len: int = 256,
    bs: int = 4,
    mu_epochs: int = 2,
    n_iters: int = 4,
) -> dict[str, Any]:
    """Apples-to-apples VRAM & latency benchmark of HydraStream Shared-Read GRPO vs LoRA GRPO (`B=4, L=256, mu=2`)."""
    dev = next(model.parameters()).device
    torch.manual_seed(123)
    inp = torch.randint(10, min(vocab_size, 32000), (bs, seq_len), device=dev)
    att = torch.ones((bs, seq_len), dtype=torch.long, device=dev)
    comp_mask = torch.zeros((bs, seq_len - 1), dtype=torch.bool, device=dev)
    comp_mask[:, seq_len // 2 :] = True
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5][:bs], dtype=torch.float32, device=dev)

    # 0. Verify mathematical exactness of Shared-Read Write-Only forward (`z=0`) vs full 4-pass Pass-4 ref
    with torch.no_grad():
        c0 = capture_ref_and_read_half(model, inp[:1], att[:1])
        w0 = run_hydrastream_write_half(model, bus, c0, att[:1], z_scale=0.0)
        exact_ref_max_diff = float((w0 - c0["ref_logits"]).abs().max().item())
    print(f"[Exactness Check] max|write_half(z=0) - full_4pass_ref| = {exact_ref_max_diff:.6f} (norm_in_loop={c0['norm_in_loop']})", flush=True)

    # 1. HydraStream Shared-Read GRPO benchmark
    bus.train()
    opt_h = torch.optim.AdamW(bus.parameters(), lr=3e-4)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    ref_ms_l, pol_ms_l = [], []
    for it in range(n_iters + 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        cache = capture_ref_and_read_half(model, inp, att)
        ref_logp = gather_token_logprobs(cache["ref_logits"], inp)
        del cache["ref_logits"]
        with torch.no_grad():
            old_logits = run_hydrastream_write_half(model, bus, cache, att, z_scale=1.0)
            old_logp = gather_token_logprobs(old_logits, inp)
            del old_logits
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        for _ in range(mu_epochs):
            opt_h.zero_grad(set_to_none=True)
            pol_logits = run_hydrastream_write_half(model, bus, cache, att, z_scale=1.0)
            pol_logp = gather_token_logprobs(pol_logits, inp)
            loss, _, _ = compute_grpo_loss(pol_logp, old_logp, ref_logp, comp_mask, adv)
            loss.backward()
            opt_h.step()
            del pol_logits, pol_logp, loss
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        if it > 0:  # skip warmup
            ref_ms_l.append((t1 - t0) * 1000.0)
            pol_ms_l.append((t2 - t1) * 1000.0)
    hydra_peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    del opt_h, cache
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Parameter-matched LoRA r=6 GRPO benchmark (gracefully record OOM on 24 GB GPUs!)
    lora_mods = ef.attach_lora_q_o(model, r=6, alpha=12.0)
    lora_params = [p for m in lora_mods for p in (m.A, m.B)]
    opt_l = torch.optim.AdamW(lora_params, lr=1e-4)
    torch.cuda.reset_peak_memory_stats()
    l_ref_ms, l_pol_ms = [], []
    lora_oom = False
    lora_peak_gb = 0.0
    try:
        for it in range(n_iters + 1):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                ef.set_lora_enabled(lora_mods, False)
                ref_logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits.float()
                ref_logp = gather_token_logprobs(ref_logits, inp)
                del ref_logits
                ef.set_lora_enabled(lora_mods, True)
                old_logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits.float()
                old_logp = gather_token_logprobs(old_logits, inp)
                del old_logits
            torch.cuda.synchronize()
            t1 = time.perf_counter()

            for _ in range(mu_epochs):
                opt_l.zero_grad(set_to_none=True)
                pol_logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits.float()
                pol_logp = gather_token_logprobs(pol_logits, inp)
                loss, _, _ = compute_grpo_loss(pol_logp, old_logp, ref_logp, comp_mask, adv)
                loss.backward()
                opt_l.step()
                del pol_logits, pol_logp, loss
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            if it > 0:
                l_ref_ms.append((t1 - t0) * 1000.0)
                l_pol_ms.append((t2 - t1) * 1000.0)
        lora_peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    except torch.cuda.OutOfMemoryError:
        lora_oom = True
        lora_peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
        print(f"  [LoRA r=6] OOM at batch_shape={[bs, seq_len]} (hit {lora_peak_gb} GB) — HydraStream fit in {hydra_peak_gb} GB!", flush=True)
    finally:
        del opt_l, lora_params
        ef.detach_lora_q_o(model)
        gc.collect()
        torch.cuda.empty_cache()

    h_tot = float(np.mean(ref_ms_l) + np.mean(pol_ms_l))
    if lora_oom:
        return {
            "batch_shape": [bs, seq_len],
            "mu_epochs": mu_epochs,
            "exact_ref_max_diff": round(exact_ref_max_diff, 6),
            "hydrastream": {
                "peak_vram_gb": hydra_peak_gb,
                "ref_plus_old_ms": round(float(np.mean(ref_ms_l)), 1),
                "policy_fwd_bwd_ms": round(float(np.mean(pol_ms_l)), 1),
                "total_update_ms": round(h_tot, 1),
            },
            "lora_r6": {"oom": True, "peak_vram_gb_before_oom": lora_peak_gb},
        }
    l_tot = float(np.mean(l_ref_ms) + np.mean(l_pol_ms))
    return {
        "batch_shape": [bs, seq_len],
        "mu_epochs": mu_epochs,
        "exact_ref_max_diff": round(exact_ref_max_diff, 6),
        "hydrastream": {
            "peak_vram_gb": hydra_peak_gb,
            "ref_plus_old_ms": round(float(np.mean(ref_ms_l)), 1),
            "policy_fwd_bwd_ms": round(float(np.mean(pol_ms_l)), 1),
            "total_update_ms": round(h_tot, 1),
        },
        "lora_r6": {
            "oom": False,
            "peak_vram_gb": lora_peak_gb,
            "ref_plus_old_ms": round(float(np.mean(l_ref_ms)), 1),
            "policy_fwd_bwd_ms": round(float(np.mean(l_pol_ms)), 1),
            "total_update_ms": round(l_tot, 1),
        },
        "speedup_policy_fwd_bwd": round(float(np.mean(l_pol_ms)) / max(float(np.mean(pol_ms_l)), 1e-6), 2),
        "speedup_total_update": round(l_tot / max(h_tot, 1e-6), 2),
        "vram_reduction_x": round(lora_peak_gb / max(hydra_peak_gb, 1e-6), 2),
    }


@torch.no_grad()
def sample_rollouts_batch(
    model: nn.Module,
    tok,
    prompts: list[str],
    *,
    G: int = 4,
    max_new: int = 160,
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> tuple[list[list[int]], list[list[int]], list[str]]:
    """Sample `G` completions per prompt in one batched `model.generate(..., use_cache=False)` call."""
    dev = next(model.parameters()).device
    eos_id = tok.eos_token_id
    p_ids_each = [om._encode_prompt(tok, p, max_len=192) for p in prompts]
    rep_p_ids = [ids for ids in p_ids_each for _ in range(G)]
    L = max(len(x) for x in rep_p_ids)
    inp = torch.full((len(rep_p_ids), L), tok.pad_token_id, dtype=torch.long, device=dev)
    att = torch.zeros((len(rep_p_ids), L), dtype=torch.long, device=dev)
    for j, seq in enumerate(rep_p_ids):
        inp[j, L - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=dev)
        att[j, L - len(seq) :] = 1

    g = model.generate(
        input_ids=inp,
        attention_mask=att,
        max_new_tokens=max_new,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        use_cache=False,
        pad_token_id=tok.pad_token_id,
        eos_token_id=eos_id,
    )
    comp_ids_list: list[list[int]] = []
    texts: list[str] = []
    for row in g[:, L:]:
        toks = row.tolist()
        if eos_id is not None and eos_id in toks:
            toks = toks[: toks.index(eos_id) + 1]
        elif tok.pad_token_id in toks:
            toks = [t for t in toks if t != tok.pad_token_id]
        if not toks:
            toks = [eos_id if eos_id is not None else 0]
        comp_ids_list.append(toks)
        txt = tok.decode(toks, skip_special_tokens=True)
        for mk in ("\nUser:", "\nHuman:", "<|im_end|>", "<|endoftext|>"):
            if mk in txt:
                txt = txt.split(mk)[0]
        texts.append(txt.strip())
    return rep_p_ids, comp_ids_list, texts


def _pad_rollout_group(
    p_ids_list: list[list[int]],
    c_ids_list: list[list[int]],
    pad_id: int,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs = [p + c for p, c in zip(p_ids_list, c_ids_list)]
    L = max(len(s) for s in seqs)
    B = len(seqs)
    inp = torch.full((B, L), pad_id, dtype=torch.long, device=dev)
    att = torch.zeros((B, L), dtype=torch.long, device=dev)
    comp_mask = torch.zeros((B, L - 1), dtype=torch.bool, device=dev)
    for i, (p, c, s) in enumerate(zip(p_ids_list, c_ids_list, seqs)):
        inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        att[i, : len(s)] = 1
        st = max(0, len(p) - 1)
        en = min(L - 1, len(s) - 1)
        if en > st:
            comp_mask[i, st:en] = True
    return inp, att, comp_mask


def train_grpo_arm(
    model: nn.Module,
    tok,
    train_qs: list[str],
    train_golds: list[str | None],
    *,
    mode: str,
    bus: om.OuroSplitPassZTransformer | None = None,
    ref_bus: om.OuroSplitPassZTransformer | None = None,
    lora_mods: list[ef.LoRALinear] | None = None,
    n_batches: int = 20,
    prompts_per_batch: int = 4,
    G: int = 4,
    max_new: int = 160,
    mu_epochs: int = 2,
    lr: float = 3e-4,
    kl_beta: float = 0.04,
    seed: int = 777,
) -> dict[str, Any]:
    """Pure GRPO training loop for either `hydrastream` (Shared-Read) or `lora` (Standard)."""
    dev = next(model.parameters()).device
    rng = random.Random(seed)
    order = list(range(len(train_qs)))
    rng.shuffle(order)

    if mode == "hydrastream":
        assert bus is not None
        params = list(bus.parameters())
    else:
        assert lora_mods is not None
        params = [p for m in lora_mods for p in (m.A, m.B)]

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    rollout_s = 0.0
    update_s = 0.0
    n_active_groups = 0
    n_total_groups = 0
    reward_hist: list[float] = []
    kl_hist: list[float] = []

    for b_idx in range(n_batches):
        idxs = [order[(b_idx * prompts_per_batch + k) % len(order)] for k in range(prompts_per_batch)]
        b_qs = [train_qs[i] for i in idxs]
        b_golds = [train_golds[i] for i in idxs]

        # 1. Sample G rollouts per prompt
        tr0 = time.perf_counter()
        if mode == "hydrastream":
            bus.eval()
            with om.OuroNativeZWrapper(model, bus, z_scale=1.0):
                rep_p, comp_ids, texts = sample_rollouts_batch(model, tok, b_qs, G=G, max_new=max_new)
        else:
            ef.set_lora_enabled(lora_mods, True)
            rep_p, comp_ids, texts = sample_rollouts_batch(model, tok, b_qs, G=G, max_new=max_new)
        torch.cuda.synchronize()
        rollout_s += time.perf_counter() - tr0

        # 2. Verifier rewards & group-relative advantages
        rewards = [score_gsm8k_reward(txt, b_golds[i // G]) for i, txt in enumerate(texts)]
        reward_hist.append(float(np.mean(rewards)))

        # 3. GRPO update per group (B = G = 4)
        tu0 = time.perf_counter()
        if mode == "hydrastream":
            bus.train()
        for g_i in range(prompts_per_batch):
            n_total_groups += 1
            sl = slice(g_i * G, (g_i + 1) * G)
            g_rew = np.array(rewards[sl], dtype=np.float32)
            if float(g_rew.std()) < 1e-4:
                continue  # zero-variance group (all right or all wrong) -> zero gradient
            n_active_groups += 1
            adv = torch.tensor((g_rew - g_rew.mean()) / (g_rew.std() + 1e-4), dtype=torch.float32, device=dev)
            inp, att, comp_mask = _pad_rollout_group(rep_p[sl], comp_ids[sl], tok.pad_token_id, dev)

            if mode == "hydrastream":
                cache = capture_ref_and_read_half(model, inp, att)
                if ref_bus is not None:
                    del cache["ref_logits"]
                    with torch.no_grad():
                        ref_logits = run_hydrastream_write_half(model, ref_bus, cache, att, z_scale=1.0)
                        ref_logp = gather_token_logprobs(ref_logits, inp)
                        del ref_logits
                else:
                    ref_logp = gather_token_logprobs(cache["ref_logits"], inp)
                    del cache["ref_logits"]
                with torch.no_grad():
                    old_logits = run_hydrastream_write_half(model, bus, cache, att, z_scale=1.0)
                    old_logp = gather_token_logprobs(old_logits, inp)
                    del old_logits
                for _ in range(mu_epochs):
                    opt.zero_grad(set_to_none=True)
                    pol_logits = run_hydrastream_write_half(model, bus, cache, att, z_scale=1.0)
                    pol_logp = gather_token_logprobs(pol_logits, inp)
                    loss, kl_val, _ = compute_grpo_loss(pol_logp, old_logp, ref_logp, comp_mask, adv, kl_beta=kl_beta)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    kl_hist.append(kl_val)
                    del pol_logits, pol_logp, loss
                del cache
            else:
                with torch.no_grad():
                    ef.set_lora_enabled(lora_mods, False)
                    ref_logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits.float()
                    ref_logp = gather_token_logprobs(ref_logits, inp)
                    del ref_logits
                    ef.set_lora_enabled(lora_mods, True)
                    old_logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits.float()
                    old_logp = gather_token_logprobs(old_logits, inp)
                    del old_logits
                # Microbatch LoRA in chunks of 2 to avoid OOM on 24 GB GPUs (exact same gradient as B=4!)
                mb = 2
                for _ in range(mu_epochs):
                    opt.zero_grad(set_to_none=True)
                    n_chunks = max(1, (G + mb - 1) // mb)
                    kl_acc = 0.0
                    for s_i in range(0, G, mb):
                        e_i = min(G, s_i + mb)
                        pol_logits = model(input_ids=inp[s_i:e_i], attention_mask=att[s_i:e_i], use_cache=False).logits.float()
                        pol_logp = gather_token_logprobs(pol_logits, inp[s_i:e_i])
                        loss, kl_val, _ = compute_grpo_loss(
                            pol_logp, old_logp[s_i:e_i], ref_logp[s_i:e_i], comp_mask[s_i:e_i], adv[s_i:e_i], kl_beta=kl_beta
                        )
                        (loss / n_chunks).backward()
                        kl_acc += kl_val / n_chunks
                        del pol_logits, pol_logp, loss
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    kl_hist.append(kl_acc)
        torch.cuda.synchronize()
        update_s += time.perf_counter() - tu0

        if (b_idx + 1) in {1, 5, 10, 15, n_batches} or (b_idx + 1) % 5 == 0:
            mean_r = float(np.mean(reward_hist[-5:]))
            mean_kl = float(np.mean(kl_hist[-10:])) if kl_hist else 0.0
            print(
                f"  [{mode}_grpo] batch {b_idx+1}/{n_batches} rew={mean_r:.3f} kl={mean_kl:.4f} "
                f"active={n_active_groups}/{n_total_groups} rollout={rollout_s:.1f}s upd={update_s:.1f}s",
                flush=True,
            )

    peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    return {
        "n_batches": n_batches,
        "prompts_per_batch": prompts_per_batch,
        "G": G,
        "mu_epochs": mu_epochs,
        "active_groups": n_active_groups,
        "total_groups": n_total_groups,
        "mean_reward_first_half": round(float(np.mean(reward_hist[: max(1, len(reward_hist) // 2)])), 4),
        "mean_reward_second_half": round(float(np.mean(reward_hist[len(reward_hist) // 2 :])), 4),
        "mean_kl": round(float(np.mean(kl_hist)) if kl_hist else 0.0, 5),
        "rollout_s": round(rollout_s, 1),
        "update_s": round(update_s, 1),
        "total_train_s": round(time.perf_counter() - t0, 1),
        "peak_vram_gb": peak_gb,
    }


@torch.no_grad()
def eval_arm_full(
    model: nn.Module,
    tok,
    gsm_qs: list[str],
    gsm_golds: list[str | None],
    arc_rows: list[dict],
    wiki_rows: list[list[int]],
    *,
    max_new: int = 160,
) -> dict[str, Any]:
    outs = om._gen_ouro(model, tok, gsm_qs, max_new=max_new, bs=20)
    hits = [int(zs._extract_gsm8k_num(o) == g and g is not None) for o, g in zip(outs, gsm_golds)]
    # ARC-Challenge (Pass 4)
    dev = next(model.parameters()).device
    arc_hits = []
    for r in arc_rows:
        p_ids = tok(f"Question: {r['question']}\nAnswer:", add_special_tokens=False).input_ids
        best_s, best_l = -1e9, ""
        for ch_t, ch_l in zip(r["choices"]["text"], r["choices"]["label"]):
            c_ids = tok(" " + ch_t, add_special_tokens=False).input_ids
            ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device=dev)
            logp = F.log_softmax(model(input_ids=ids, use_cache=False).logits[0, len(p_ids) - 1 : -1].float(), dim=-1)
            score = float(logp[torch.arange(len(c_ids), device=dev), torch.tensor(c_ids, device=dev)].mean().item())
            if score > best_s:
                best_s, best_l = score, ch_l
        arc_hits.append(int(best_l == r["answerKey"]))
    # WikiText-2 PPL (Pass 4)
    nlls = []
    for s in range(0, len(wiki_rows), 8):
        sub = wiki_rows[s : s + 8]
        L = max(len(x) for x in sub)
        inp = torch.full((len(sub), L), tok.pad_token_id, dtype=torch.long, device=dev)
        att = torch.zeros((len(sub), L), dtype=torch.long, device=dev)
        for j, x in enumerate(sub):
            inp[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=dev)
            att[j, : len(x)] = 1
        logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits[:, :-1].float()
        tgt = inp[:, 1:]
        loss_tok = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").view_as(tgt)
        for j, x in enumerate(sub):
            nlls.append(float(loss_tok[j, : len(x) - 1].mean().item()))
    mean_nll = float(np.mean(nlls)) if nlls else 0.0
    return {
        "gsm8k_acc": round(float(np.mean(hits)), 4),
        "gsm8k_k": f"{sum(hits)}/{len(hits)}",
        "gsm8k_hits": hits,
        "arc_acc": round(float(np.mean(arc_hits)), 4),
        "wiki_ppl": round(float(math.exp(min(mean_nll, 20.0))), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-2.6B")
    ap.add_argument("--out", default="benchmarks/editformer/results_ouro26b_grpo.json")
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--n-batches", type=int, default=8)
    ap.add_argument("--prompts-per-batch", type=int, default=2)
    ap.add_argument("--G", type=int, default=4)
    ap.add_argument("--mu-epochs", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--sft-vs-grpo", action="store_true")
    ap.add_argument("--sft-ckpt", default="/vol/editformer/results_ouro26b_energy_early_exit_ckpt/z_base_early_exit.pt")
    ap.add_argument("--grpo-ckpt", default="/vol/editformer/results_ouro26b_grpo_ckpt/hydrastream_grpo.pt")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    out_path = Path(a.out)
    ckpt_dir = Path(a.ckpt_dir) if a.ckpt_dir else out_path.parent / (out_path.stem + "_ckpt")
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
    vocab_size = int(model.config.vocab_size)
    print(f"Loaded frozen {a.model} (d={d_model}, vocab={vocab_size})", flush=True)

    write_layers = [15, 23, 31, 39, 45]
    bus = om.OuroSplitPassZTransformer(
        d_model, write_layers, read_passes=(0, 1), write_passes=(2, 3), d_side=128, n_side_layers=2, n_heads=4, d_ff=256
    ).to(dev)

    if a.sft_vs_grpo:
        # Apples-to-apples comparison on EXACT same GSM8K n=100 (max_new=160), ARC n=100, Wiki n=24:
        #   base vs HydraStream SFT vs HydraStream GRPO (pure) vs HydraStream SFT -> GRPO (DeepSeek-R1 style)
        df_g_tr = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
        df_g_te = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
        train_qs = [str(x) for x in df_g_tr["question"]]
        train_golds = [zs._extract_gsm8k_num(str(x)) for x in df_g_tr["answer"]]

        n_gsm = 8 if a.smoke else 100
        n_arc = 8 if a.smoke else 100
        n_wiki = 4 if a.smoke else 24
        max_new = 32 if a.smoke else 160
        gsm_qs = [str(x) for x in df_g_te["question"][:n_gsm]]
        gsm_golds = [zs._extract_gsm8k_num(str(x)) for x in df_g_te["answer"][:n_gsm]]
        arc_rows = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split=f"test[:{n_arc}]"))
        wk = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        wiki_rows = [
            tok(t.strip(), add_special_tokens=False).input_ids[:192]
            for t in wk["text"]
            if len(t.strip()) > 400 and not t.strip().startswith("=")
        ][:n_wiki]

        def _cached_eval(arm_key: str, fn):
            p = ckpt_dir / f"eval_{arm_key}.json"
            if p.exists():
                d = json.loads(p.read_text(encoding="utf-8"))
                print(f"[{arm_key}] loaded cached eval: GSM8K={d['gsm8k_k']} ({d['gsm8k_acc']}) ARC={d['arc_acc']} Wiki={d['wiki_ppl']}", flush=True)
                return d
            d = fn()
            _atomic_json(p, d)
            return d

        base_eval = _cached_eval("base", lambda: eval_arm_full(model, tok, gsm_qs, gsm_golds, arc_rows, wiki_rows, max_new=max_new))
        print(f"\n[Base] GSM8K={base_eval['gsm8k_k']} ({base_eval['gsm8k_acc']}) ARC={base_eval['arc_acc']} Wiki={base_eval['wiki_ppl']}", flush=True)

        # 1. HydraStream SFT (loaded from saved 260-step SFT checkpoint)
        def _eval_sft():
            bus.load_state_dict(torch.load(a.sft_ckpt, map_location=dev))
            bus.eval()
            with om.OuroNativeZWrapper(model, bus, z_scale=1.0):
                return eval_arm_full(model, tok, gsm_qs, gsm_golds, arc_rows, wiki_rows, max_new=max_new)
        sft_eval = _cached_eval("sft", _eval_sft)
        print(f"[HydraStream SFT] GSM8K={sft_eval['gsm8k_k']} ({sft_eval['gsm8k_acc']}) ARC={sft_eval['arc_acc']} Wiki={sft_eval['wiki_ppl']}", flush=True)

        # 2. HydraStream GRPO pure (loaded from saved 8-batch pure-RL checkpoint)
        def _eval_grpo_pure():
            bus.load_state_dict(torch.load(a.grpo_ckpt, map_location=dev))
            bus.eval()
            with om.OuroNativeZWrapper(model, bus, z_scale=1.0):
                return eval_arm_full(model, tok, gsm_qs, gsm_golds, arc_rows, wiki_rows, max_new=max_new)
        grpo_pure_eval = _cached_eval("grpo_pure", _eval_grpo_pure)
        print(f"[HydraStream GRPO pure] GSM8K={grpo_pure_eval['gsm8k_k']} ({grpo_pure_eval['gsm8k_acc']}) ARC={grpo_pure_eval['arc_acc']} Wiki={grpo_pure_eval['wiki_ppl']}", flush=True)

        # 3. HydraStream SFT -> GRPO (start from SFT checkpoint, anchor KL to frozen SFT copy!)
        sft_grpo_pt = ckpt_dir / "hydrastream_sft_then_grpo.pt"
        sft_grpo_tr_p = ckpt_dir / "train_sft_then_grpo.json"
        if sft_grpo_pt.exists() and sft_grpo_tr_p.exists():
            bus.load_state_dict(torch.load(sft_grpo_pt, map_location=dev))
            sft_grpo_train = json.loads(sft_grpo_tr_p.read_text(encoding="utf-8"))
        else:
            bus.load_state_dict(torch.load(a.sft_ckpt, map_location=dev))
            ref_bus = copy.deepcopy(bus).eval()
            for p in ref_bus.parameters():
                p.requires_grad_(False)
            n_b = 2 if a.smoke else a.n_batches
            sft_grpo_train = train_grpo_arm(
                model, tok, train_qs, train_golds,
                mode="hydrastream", bus=bus, ref_bus=ref_bus, n_batches=n_b, prompts_per_batch=2, G=4,
                max_new=max_new, mu_epochs=2, lr=1e-4, kl_beta=0.04, seed=999,
            )
            torch.save(bus.state_dict(), sft_grpo_pt)
            _atomic_json(sft_grpo_tr_p, sft_grpo_train)
        def _eval_sft_grpo():
            bus.eval()
            with om.OuroNativeZWrapper(model, bus, z_scale=1.0):
                return eval_arm_full(model, tok, gsm_qs, gsm_golds, arc_rows, wiki_rows, max_new=max_new)
        sft_grpo_eval = _cached_eval("sft_then_grpo", _eval_sft_grpo)
        print(f"[HydraStream SFT->GRPO] GSM8K={sft_grpo_eval['gsm8k_k']} ({sft_grpo_eval['gsm8k_acc']}) ARC={sft_grpo_eval['arc_acc']} Wiki={sft_grpo_eval['wiki_ppl']}", flush=True)

        paired = {
            "sft_vs_base": _paired_bootstrap(sft_eval["gsm8k_hits"], base_eval["gsm8k_hits"]),
            "grpo_pure_vs_base": _paired_bootstrap(grpo_pure_eval["gsm8k_hits"], base_eval["gsm8k_hits"]),
            "sft_then_grpo_vs_base": _paired_bootstrap(sft_grpo_eval["gsm8k_hits"], base_eval["gsm8k_hits"]),
            "sft_vs_grpo_pure": _paired_bootstrap(sft_eval["gsm8k_hits"], grpo_pure_eval["gsm8k_hits"]),
            "sft_then_grpo_vs_sft": _paired_bootstrap(sft_grpo_eval["gsm8k_hits"], sft_eval["gsm8k_hits"]),
        }
        for d in (base_eval, sft_eval, grpo_pure_eval, sft_grpo_eval):
            d.pop("gsm8k_hits", None)
        out = {
            "model": a.model,
            "eval_config": {"n_gsm": n_gsm, "max_new": max_new, "n_arc": n_arc, "n_wiki": n_wiki},
            "base": base_eval,
            "hydrastream_sft": {"ckpt": a.sft_ckpt, "eval": sft_eval},
            "hydrastream_grpo_pure": {"ckpt": a.grpo_ckpt, "eval": grpo_pure_eval},
            "hydrastream_sft_then_grpo": {"train": sft_grpo_train, "eval": sft_grpo_eval},
            "paired_gsm8k": paired,
            "elapsed_s": round(time.time() - t0, 1),
        }
        _atomic_json(out_path, out)
        print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)
        return

    # Part 1: Apples-to-apples System Micro-Benchmark (VRAM + Update Latency + Exactness)
    sys_bench = benchmark_grpo_system(
        model, bus, vocab_size=vocab_size, seq_len=128 if a.smoke else 256, bs=2 if a.smoke else 4, mu_epochs=a.mu_epochs, n_iters=2 if a.smoke else 4
    )
    print(f"\n[Part 1 System Benchmark B=4]: {json.dumps(sys_bench)}", flush=True)
    sys_bench_b2 = None
    if not a.smoke and sys_bench.get("lora_r6", {}).get("oom"):
        sys_bench_b2 = benchmark_grpo_system(
            model, bus, vocab_size=vocab_size, seq_len=256, bs=2, mu_epochs=a.mu_epochs, n_iters=4
        )
        print(f"[Part 1 System Benchmark B=2 (both fit)]: {json.dumps(sys_bench_b2)}", flush=True)

    # Load GSM8K, ARC-Challenge, WikiText-2
    df_g_tr = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_g_te = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    train_qs = [str(x) for x in df_g_tr["question"]]
    train_golds = [zs._extract_gsm8k_num(str(x)) for x in df_g_tr["answer"]]

    n_gsm = 8 if a.smoke else 64
    n_arc = 8 if a.smoke else 80
    n_wiki = 4 if a.smoke else 24
    gsm_qs = [str(x) for x in df_g_te["question"][:n_gsm]]
    gsm_golds = [zs._extract_gsm8k_num(str(x)) for x in df_g_te["answer"][:n_gsm]]
    arc_rows = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split=f"test[:{n_arc}]"))
    wk = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wiki_rows = [
        tok(t.strip(), add_special_tokens=False).input_ids[:192]
        for t in wk["text"]
        if len(t.strip()) > 400 and not t.strip().startswith("=")
    ][:n_wiki]

    n_batches = 2 if a.smoke else a.n_batches
    ppb = 2 if a.smoke else a.prompts_per_batch
    G = 2 if a.smoke else a.G
    max_new = 32 if a.smoke else a.max_new

    # Eval Base
    base_eval = eval_arm_full(model, tok, gsm_qs, gsm_golds, arc_rows, wiki_rows, max_new=max_new)
    print(f"\n[Base] GSM8K={base_eval['gsm8k_k']} ({base_eval['gsm8k_acc']}) ARC={base_eval['arc_acc']} Wiki={base_eval['wiki_ppl']}", flush=True)
    _atomic_json(out_path, {
        "model": a.model, "system_benchmark": sys_bench, "system_benchmark_b2": sys_bench_b2,
        "base": {k: v for k, v in base_eval.items() if k != "gsm8k_hits"},
        "status": "base_done",
    })

    # Re-init fresh HydraStream z_base for clean RL from scratch
    torch.manual_seed(777)
    bus = om.OuroSplitPassZTransformer(
        d_model, write_layers, read_passes=(0, 1), write_passes=(2, 3), d_side=128, n_side_layers=2, n_heads=4, d_ff=256
    ).to(dev)
    hydra_train = train_grpo_arm(
        model, tok, train_qs, train_golds,
        mode="hydrastream", bus=bus, n_batches=n_batches, prompts_per_batch=ppb, G=G,
        max_new=max_new, mu_epochs=a.mu_epochs, lr=3e-4, kl_beta=0.04, seed=777,
    )
    torch.save(bus.state_dict(), ckpt_dir / "hydrastream_grpo.pt")
    bus.eval()
    with om.OuroNativeZWrapper(model, bus, z_scale=1.0):
        hydra_eval = eval_arm_full(model, tok, gsm_qs, gsm_golds, arc_rows, wiki_rows, max_new=max_new)
    print(f"[HydraStream GRPO] GSM8K={hydra_eval['gsm8k_k']} ({hydra_eval['gsm8k_acc']}) ARC={hydra_eval['arc_acc']} Wiki={hydra_eval['wiki_ppl']}", flush=True)
    _atomic_json(out_path, {
        "model": a.model, "system_benchmark": sys_bench, "system_benchmark_b2": sys_bench_b2,
        "base": {k: v for k, v in base_eval.items() if k != "gsm8k_hits"},
        "hydrastream_grpo": {"size_mb_fp16": 4.697, "train": hydra_train, "eval": {k: v for k, v in hydra_eval.items() if k != "gsm8k_hits"}},
        "status": "hydrastream_done",
    })

    # Free bus VRAM before LoRA arm
    del bus
    gc.collect()
    torch.cuda.empty_cache()

    # Parameter-matched LoRA r=6 GRPO
    torch.manual_seed(777)
    lora_mods = ef.attach_lora_q_o(model, r=6, alpha=12.0)
    lora_size_mb = round(sum(p.numel() for m in lora_mods for p in (m.A, m.B)) * 2 / (1024 * 1024), 3)
    try:
        lora_train = train_grpo_arm(
            model, tok, train_qs, train_golds,
            mode="lora", lora_mods=lora_mods, n_batches=n_batches, prompts_per_batch=ppb, G=G,
            max_new=max_new, mu_epochs=a.mu_epochs, lr=1e-4, kl_beta=0.04, seed=777,
        )
        ef.set_lora_enabled(lora_mods, True)
        lora_eval = eval_arm_full(model, tok, gsm_qs, gsm_golds, arc_rows, wiki_rows, max_new=max_new)
        print(f"[LoRA r=6 GRPO] GSM8K={lora_eval['gsm8k_k']} ({lora_eval['gsm8k_acc']}) ARC={lora_eval['arc_acc']} Wiki={lora_eval['wiki_ppl']}", flush=True)
    finally:
        ef.detach_lora_q_o(model)

    paired = {
        "hydra_vs_base": _paired_bootstrap(hydra_eval["gsm8k_hits"], base_eval["gsm8k_hits"]),
        "lora_vs_base": _paired_bootstrap(lora_eval["gsm8k_hits"], base_eval["gsm8k_hits"]),
        "hydra_vs_lora": _paired_bootstrap(hydra_eval["gsm8k_hits"], lora_eval["gsm8k_hits"]),
    }

    for d in (base_eval, hydra_eval, lora_eval):
        d.pop("gsm8k_hits", None)

    out = {
        "model": a.model,
        "system_benchmark": sys_bench,
        "system_benchmark_b2": sys_bench_b2,
        "base": base_eval,
        "hydrastream_grpo": {"size_mb_fp16": 4.697, "train": hydra_train, "eval": hydra_eval},
        "lora_r6_grpo": {"size_mb_fp16": lora_size_mb, "train": lora_train, "eval": lora_eval},
        "paired_gsm8k": paired,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(out_path, out)
    print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
