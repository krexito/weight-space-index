"""Amplifying HydraStream-2D Self-Speculative Decoding: All 3 Paths Tested Together.

Tests the 3 multiplicative amplification levers for `HydraStream-2D` Zero-Invalidation
Self-Speculative Decoding (`50% T=1` draft -> `100% T=4` verify, reusing exact Pass-1 KV cache):

  Part 1 — Real From-Scratch Training (`4L x T=4`, `42.6M` params, WikiText-103 `9.8M` tokens):
    - Arm A (`hydra2d_T4_standard`): standard 2D elastic training (`widths {100, 75, 50}` x `T=1..4`).
    - Arm B (`hydra2d_T4_kl_aligned`): identical training + **Draft-Alignment KL (`lambda_kl=0.35`)**
      distilling `100% T=4` target logits (detached) into `50% T=1` draft logits!
    - Measures Val PPL (`T=1..4`), real acceptance rate `alpha`, `tokens/verify`, and real `bs=1`
      KV-cached `tok/s` speedup (`50% T=1 -> 100% T=4`) with fused `gate_up` MLP!

  Part 2 — Real 3B-Geometry Physical Hardware Speedup (`9L x T=4 = 36` eff layers, `d_model=2048,
    d_ff=11008`, `bf16` on GPU, `bs=1` KV-cached, `prompt=256`, `new_tokens=128`):
    - Measures exact real wall-clock `tok/s` & speedup where VRAM bandwidth dominates (not Python
      launch overhead!), comparing:
        1. `AR_100_T4` (fused autoregressive baseline)
        2. `HydraStream-2D Self-Spec` (reuses Pass-1 KV -> only Pass-1 side + Passes 2..4 in verify!)
        3. `Looped MatFormer Self-Spec` (dirty Pass-1 KV -> must recompute ALL Passes 1..4 in verify!)
      evaluated at the EXACT `alpha` values measured in Part 1 (`standard` and `kl_aligned`)!
"""
from __future__ import annotations

import argparse
import json
import math
import os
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

import experiment_hydrastream_2d_selfspec as hs2d  # noqa: E402


class FusedHydraStreamSwiGLU(nn.Module):
    """HydraStream-MLP with FUSED `gate_up` projections (halves kernel launches at bs=1!)."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.d_core = d_ff // 2
        self.d_s1 = d_ff // 4
        self.d_s2 = d_ff - self.d_core - self.d_s1
        self.d_side = self.d_s1 + self.d_s2
        # Fused gate+up for core and side separately so 50% reads ONLY core weights!
        self.core_gu = nn.Linear(d_model, 2 * self.d_core, bias=False)
        self.down_core = nn.Linear(self.d_core, d_model, bias=False)
        self.side_gu = nn.Linear(d_model, 2 * self.d_side, bias=False)
        self.down_side = nn.Linear(self.d_side, d_model, bias=False)
        nn.init.zeros_(self.down_side.weight)

    def forward_side_only(self, x_norm: torch.Tensor, width_pct: int = 100) -> torch.Tensor:
        if width_pct == 100:
            g, u = self.side_gu(x_norm).chunk(2, dim=-1)
            return self.down_side(F.silu(g) * u)
        # 75% width = side1 only
        d = self.d_s1
        w = self.side_gu.weight
        g = F.linear(x_norm, w[:d])
        u = F.linear(x_norm, w[self.d_side : self.d_side + d])
        return F.linear(F.silu(g) * u, self.down_side.weight[:, :d])

    def forward(self, x: torch.Tensor, width_pct: int = 100) -> tuple[torch.Tensor, torch.Tensor | None]:
        gc, uc = self.core_gu(x).chunk(2, dim=-1)
        dh = self.down_core(F.silu(gc) * uc)
        if width_pct == 50:
            return dh, None
        dz = self.forward_side_only(x.detach(), width_pct=width_pct)
        return dh, dz


class FusedNestedSwiGLU(nn.Module):
    """MatFormer SwiGLU with fused `gate_up` for fair 3B hardware comparison."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.d_ff = d_ff
        self.d_half = d_ff // 2
        self.gu_full = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, width_pct: int = 100) -> tuple[torch.Tensor, None]:
        if width_pct == 100:
            g, u = self.gu_full(x).chunk(2, dim=-1)
            return self.down(F.silu(g) * u), None
        d = self.d_half
        w = self.gu_full.weight
        g = F.linear(x, w[:d])
        u = F.linear(x, w[self.d_ff : self.d_ff + d])
        return F.linear(F.silu(g) * u, self.down.weight[:, :d]), None


class FusedBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, mlp_kind: str) -> None:
        super().__init__()
        self.norm1 = hs2d.RMSNorm(d_model)
        self.attn = hs2d.KVCachedCausalSelfAttn(d_model, n_heads)
        self.norm2 = hs2d.RMSNorm(d_model)
        self.mlp: nn.Module = FusedHydraStreamSwiGLU(d_model, d_ff) if mlp_kind == "parallel" else FusedNestedSwiGLU(d_model, d_ff)

    def forward(
        self,
        h: torch.Tensor,
        z: torch.Tensor | None,
        *,
        width_pct: int = 100,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_xnorm: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor], torch.Tensor | None]:
        attn_out, new_kv = self.attn(self.norm1(h), kv_cache=kv_cache)
        h = h + attn_out
        x_norm = self.norm2(h)
        dh, dz = self.mlp(x_norm, width_pct=width_pct)
        h = h + dh
        if dz is not None:
            z = dz if z is None else (z + dz)
        return h, z, new_kv, (x_norm if return_xnorm else None)


class HydraStream2DMultiPassLM(nn.Module):
    """General `T`-pass (`T=4`) 2D Elastic Looped LM with fused MLP and per-pass KV caches."""

    def __init__(
        self,
        *,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_ff: int,
        max_len: int,
        mlp_kind: str = "parallel",
        max_loops: int = 4,
    ) -> None:
        super().__init__()
        self.mlp_kind = mlp_kind
        self.n_layers = n_layers
        self.max_loops = max_loops
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.step_emb = nn.Parameter(torch.zeros(max_loops, d_model))
        self.layers = nn.ModuleList([FusedBlock(d_model, n_heads, d_ff, mlp_kind) for _ in range(n_layers)])
        self.norm = hs2d.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        for blk in self.layers:
            if isinstance(blk.mlp, FusedHydraStreamSwiGLU):
                nn.init.zeros_(blk.mlp.down_side.weight)

    def forward_all_loops(self, ids: torch.Tensor, *, width_pct: int = 100, n_loops: int | None = None) -> list[torch.Tensor]:
        b, t = ids.shape
        pos = torch.arange(t, device=ids.device).unsqueeze(0)
        h = self.tok_emb(ids) + self.pos_emb(pos)
        z: torch.Tensor | None = None
        K = self.max_loops if n_loops is None else n_loops
        outs: list[torch.Tensor] = []
        for lp in range(K):
            h = h + self.step_emb[lp].view(1, 1, -1)
            for blk in self.layers:
                h, z, _, _ = blk(h, z, width_pct=width_pct)
            h_out = h if z is None else (h + z)
            outs.append(self.lm_head(self.norm(h_out)))
        return outs

    def embed(self, ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        t = ids.shape[1]
        pos = torch.arange(start_pos, start_pos + t, device=ids.device).unsqueeze(0)
        return self.tok_emb(ids) + self.pos_emb(pos)

    def logits_from_hz(self, h: torch.Tensor, z: torch.Tensor | None) -> torch.Tensor:
        return self.lm_head(self.norm(h if z is None else (h + z)))

    def run_pass(
        self,
        h: torch.Tensor,
        z: torch.Tensor | None,
        *,
        pass_idx: int,
        width_pct: int,
        pass_kv: list[tuple[torch.Tensor, torch.Tensor] | None],
        return_xnorms: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[tuple[torch.Tensor, torch.Tensor]], list[torch.Tensor] | None]:
        h = h + self.step_emb[pass_idx].view(1, 1, -1)
        new_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        xnorms: list[torch.Tensor] | None = [] if return_xnorms else None
        for li, blk in enumerate(self.layers):
            h, z, kv_l, xn = blk(h, z, width_pct=width_pct, kv_cache=pass_kv[li], return_xnorm=return_xnorms)
            new_kv.append(kv_l)
            if xnorms is not None and xn is not None:
                xnorms.append(xn)
        return h, z, new_kv, xnorms

    def compute_side_z_from_xnorms(self, xnorms: list[torch.Tensor], width_pct: int = 100) -> torch.Tensor:
        z: torch.Tensor | None = None
        for blk, xn in zip(self.layers, xnorms):
            assert isinstance(blk.mlp, FusedHydraStreamSwiGLU)
            dz = blk.mlp.forward_side_only(xn, width_pct=width_pct)
            z = dz if z is None else (z + dz)
        assert z is not None
        return z


@torch.no_grad()
def decode_ar_multipass(
    model: HydraStream2DMultiPassLM,
    prompt_ids: torch.Tensor,
    *,
    new_tokens: int,
    n_loops: int = 4,
    amp_dtype: torch.dtype | None = None,
) -> tuple[list[int], float]:
    """Standard KV-cached greedy AR decode at `100% width, T=n_loops`."""
    dev = prompt_ids.device
    use_amp = (dev.type == "cuda") and (amp_dtype is not None)
    kvs: list[list[tuple[torch.Tensor, torch.Tensor] | None]] = [[None] * model.n_layers for _ in range(n_loops)]

    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
        h = model.embed(prompt_ids, 0)
        z: torch.Tensor | None = None
        for p in range(n_loops):
            h, z, kvs[p], _ = model.run_pass(h, z, pass_idx=p, width_pct=100, pass_kv=kvs[p])
        next_tok = int(model.logits_from_hz(h[:, -1:, :], None if z is None else z[:, -1:, :]).argmax(dim=-1).item())

    out = [next_tok]
    pos = int(prompt_ids.shape[1])

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _ in range(new_tokens - 1):
        tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=dev)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            h = model.embed(tok_t, pos)
            z = None
            for p in range(n_loops):
                h, z, kvs[p], _ = model.run_pass(h, z, pass_idx=p, width_pct=100, pass_kv=kvs[p])
            next_tok = int(model.logits_from_hz(h, z).argmax(dim=-1).item())
        out.append(next_tok)
        pos += 1

    if dev.type == "cuda":
        torch.cuda.synchronize()
    return out, time.perf_counter() - t0


@torch.no_grad()
def decode_self_spec_multipass(
    model: HydraStream2DMultiPassLM,
    prompt_ids: torch.Tensor,
    *,
    new_tokens: int,
    n_loops: int = 4,
    gamma: int = 4,
    amp_dtype: torch.dtype | None = None,
) -> tuple[list[int], float, dict[str, Any]]:
    """Exact lossless self-speculative greedy decode: `50% T=1` draft -> `100% T=n_loops` verify."""
    dev = prompt_ids.device
    use_amp = (dev.type == "cuda") and (amp_dtype is not None)
    is_hydra = model.mlp_kind == "parallel"
    kvs: list[list[tuple[torch.Tensor, torch.Tensor] | None]] = [[None] * model.n_layers for _ in range(n_loops)]

    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
        h = model.embed(prompt_ids, 0)
        z: torch.Tensor | None = None
        for p in range(n_loops):
            h, z, kvs[p], _ = model.run_pass(h, z, pass_idx=p, width_pct=100, pass_kv=kvs[p])
        cur_tok = int(model.logits_from_hz(h[:, -1:, :], None if z is None else z[:, -1:, :]).argmax(dim=-1).item())

    out = [cur_tok]
    pos = int(prompt_ids.shape[1])
    total_drafted = 0
    total_accepted = 0
    n_verify_steps = 0

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    while len(out) < new_tokens:
        rem = new_tokens - len(out)
        k_draft = min(gamma, rem)

        feed_tokens = [cur_tok]
        draft_preds: list[int] = []
        kv_p0_work = kvs[0]
        h_p0_steps: list[torch.Tensor] = []
        xnorm_steps: list[list[torch.Tensor]] = []

        step_tok = cur_tok
        for si in range(k_draft):
            tok_t = torch.tensor([[step_tok]], dtype=torch.long, device=dev)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                h0 = model.embed(tok_t, pos + si)
                h1_s, _, kv_p0_work, xns = model.run_pass(
                    h0, None, pass_idx=0, width_pct=50, pass_kv=kv_p0_work, return_xnorms=is_hydra
                )
                d_tok = int(model.logits_from_hz(h1_s, None).argmax(dim=-1).item())
            draft_preds.append(d_tok)
            if is_hydra:
                h_p0_steps.append(h1_s)
                assert xns is not None
                xnorm_steps.append(xns)
            if si + 1 < k_draft:
                feed_tokens.append(d_tok)
                step_tok = d_tok

        # Batched verify for `100% T=n_loops`
        new_kvs: list[list[tuple[torch.Tensor, torch.Tensor] | None]] = [None] * n_loops  # type: ignore[list-item]
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            if is_hydra:
                h_cur = torch.cat(h_p0_steps, dim=1)
                xnorms_cat = [
                    torch.cat([xnorm_steps[s][li] for s in range(k_draft)], dim=1)
                    for li in range(model.n_layers)
                ]
                z_cur: torch.Tensor | None = model.compute_side_z_from_xnorms(xnorms_cat, width_pct=100)
                new_kvs[0] = kv_p0_work
                start_p = 1
            else:
                feed_t = torch.tensor([feed_tokens], dtype=torch.long, device=dev)
                h_cur = model.embed(feed_t, pos)
                z_cur = None
                start_p = 0

            for p in range(start_p, n_loops):
                h_cur, z_cur, new_kvs[p], _ = model.run_pass(
                    h_cur, z_cur, pass_idx=p, width_pct=100, pass_kv=kvs[p]
                )
            v_preds = model.logits_from_hz(h_cur, z_cur).argmax(dim=-1)[0].tolist()

        n_verify_steps += 1
        total_drafted += k_draft
        n_match = 0
        for d_tok, v_tok in zip(draft_preds, v_preds):
            if d_tok == v_tok:
                n_match += 1
            else:
                break

        if n_match == k_draft:
            out.extend(draft_preds)
            total_accepted += k_draft
            pos += k_draft
            kvs = new_kvs
            cur_tok = draft_preds[-1]
        else:
            emitted = draft_preds[:n_match] + [v_preds[n_match]]
            out.extend(emitted)
            total_accepted += n_match
            pos += len(emitted)
            kvs = [hs2d._truncate_kv(kv_p, pos) for kv_p in new_kvs]
            cur_tok = emitted[-1]

    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return out[:new_tokens], dt, {
        "alpha": round(total_accepted / max(1, total_drafted), 4),
        "tokens_per_verify": round((new_tokens - 1) / max(1, n_verify_steps), 3),
        "n_verify_steps": n_verify_steps,
        "total_accepted": total_accepted,
        "total_drafted": total_drafted,
    }


def _train_multipass(
    model: HydraStream2DMultiPassLM,
    train_tokens: torch.Tensor,
    *,
    steps: int,
    bs: int,
    seq_len: int,
    lr: float,
    lambda_kl: float,
    dev: str,
    seed: int,
    tag: str,
) -> dict[str, Any]:
    """Train 4-pass HydraStream-2D with optional Draft-Alignment KL (`100% T=4 -> 50% T=1`)."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    warmup = max(1, steps // 20)

    def _lr_fn(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
    max_start = len(train_tokens) - seq_len - 2
    use_amp = dev == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    widths = (100, 75, 50)

    model.train()
    losses: list[float] = []
    kl_vals: list[float] = []
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        starts = torch.randint(0, max_start, (bs,))
        batch = torch.stack([train_tokens[s : s + seq_len + 1] for s in starts]).to(dev, non_blocking=True)
        x, y = batch[:, :-1], batch[:, 1:]

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        top_idx: torch.Tensor | None = None
        top_probs: torch.Tensor | None = None

        for w in widths:
            with torch.amp.autocast(device_type=dev, dtype=amp_dtype, enabled=use_amp):
                loop_logits = model.forward_all_loops(x, width_pct=w, n_loops=model.max_loops)
                w_loss = sum(
                    F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
                    for lg in loop_logits
                ) / float(len(loop_logits) * len(widths))

                if w == 100 and lambda_kl > 0.0:
                    # Store ONLY Top-64 teacher probabilities (~1 MB vs 800 MB full vocab!)
                    with torch.no_grad():
                        tv, ti = loop_logits[-1].detach().topk(64, dim=-1)
                        top_probs = F.softmax(tv.float(), dim=-1)
                        top_idx = ti

                if w == 50 and lambda_kl > 0.0 and top_idx is not None and top_probs is not None:
                    # Top-64 KL distillation from 100% T=4 -> 50% T=1 (tiny VRAM, zero OOM!)
                    draft_top = torch.gather(loop_logits[0], dim=-1, index=top_idx).float()
                    draft_logp = F.log_softmax(draft_top, dim=-1)
                    kl = (top_probs * (top_probs.clamp_min(1e-8).log() - draft_logp)).sum(dim=-1).mean()
                    kl_vals.append(float(kl.item()))
                    w_loss = w_loss + float(lambda_kl) * kl
                    top_idx = None
                    top_probs = None

            w_loss.backward()
            step_loss += float(w_loss.item())
            del loop_logits, w_loss

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)
        if step % max(steps // 4, 1) == 0 or step == steps:
            kl_str = f" kl={np.mean(kl_vals[-30:]):.4f}" if kl_vals else ""
            print(f"  [{tag:22s}] step {step:4d}/{steps} loss={np.mean(losses[-30:]):.4f}{kl_str} ({time.perf_counter()-t0:.1f}s)", flush=True)

    model.eval()
    return {
        "final_loss": round(float(np.mean(losses[-30:])), 4),
        "final_kl": round(float(np.mean(kl_vals[-30:])), 4) if kl_vals else 0.0,
        "train_s": round(time.perf_counter() - t0, 2),
        "total_params": sum(p.numel() for p in model.parameters()),
    }


@torch.no_grad()
def _eval_val_ppl_t4(model: HydraStream2DMultiPassLM, val_chunks: torch.Tensor, dev: str) -> dict[str, dict[str, float]]:
    use_amp = dev == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    model.eval()
    out: dict[str, dict[str, float]] = {}
    K = model.max_loops
    for w in (100, 50):
        nll = {lp: 0.0 for lp in range(1, K + 1)}
        tok_cnt = 0
        for i in range(0, len(val_chunks), 16):
            batch = val_chunks[i : i + 16].to(dev)
            x, y = batch[:, :-1], batch[:, 1:]
            with torch.amp.autocast(device_type=dev, dtype=amp_dtype, enabled=use_amp):
                outs = model.forward_all_loops(x, width_pct=w, n_loops=K)
            for lp, lg in enumerate(outs, start=1):
                nll[lp] += float(F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="sum").item())
            tok_cnt += int(y.numel())
        out[str(w)] = {f"T{lp}": round(float(math.exp(min(nll[lp] / max(1, tok_cnt), 20.0))), 4) for lp in range(1, K + 1)}
    return out


@torch.no_grad()
def _bench_multipass(
    model: HydraStream2DMultiPassLM,
    prompts: torch.Tensor,
    *,
    new_tokens: int,
    n_loops: int,
    gammas: list[int],
    dev: str,
    tag: str,
) -> dict[str, Any]:
    amp_dtype = (torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16) if dev == "cuda" else None
    model.eval()
    _ = decode_ar_multipass(model, prompts[:1].to(dev), new_tokens=8, n_loops=n_loops, amp_dtype=amp_dtype)
    _ = decode_self_spec_multipass(model, prompts[:1].to(dev), new_tokens=8, n_loops=n_loops, gamma=4, amp_dtype=amp_dtype)

    ref_seqs: list[list[int]] = []
    ar_time = 0.0
    for i in range(len(prompts)):
        seq, dt = decode_ar_multipass(model, prompts[i : i + 1].to(dev), new_tokens=new_tokens, n_loops=n_loops, amp_dtype=amp_dtype)
        ref_seqs.append(seq)
        ar_time += dt
    tot_gen = len(prompts) * (new_tokens - 1)
    ar_tps = round(tot_gen / max(1e-6, ar_time), 2)
    print(f"  [{tag:22s} AR 100% T={n_loops}] {ar_tps:7.2f} tok/s ({ar_time:.2f}s)", flush=True)

    res: dict[str, Any] = {"target_ar": {"tok_s": ar_tps, "total_s": round(ar_time, 3)}, "gammas": {}}
    for g in gammas:
        sp_time = 0.0
        exact_seq = 0
        tot_tok_m = 0
        tot_acc = 0
        tot_drf = 0
        tot_vs = 0
        for i in range(len(prompts)):
            seq, dt, st = decode_self_spec_multipass(
                model, prompts[i : i + 1].to(dev), new_tokens=new_tokens, n_loops=n_loops, gamma=g, amp_dtype=amp_dtype
            )
            sp_time += dt
            if seq == ref_seqs[i]:
                exact_seq += 1
            tot_tok_m += sum(a == b for a, b in zip(seq, ref_seqs[i]))
            tot_acc += st["total_accepted"]
            tot_drf += st["total_drafted"]
            tot_vs += st["n_verify_steps"]
        sp_tps = round(tot_gen / max(1e-6, sp_time), 2)
        speedup = round(sp_tps / max(1e-6, ar_tps), 3)
        alpha = round(tot_acc / max(1, tot_drf), 4)
        tpv = round(tot_gen / max(1, tot_vs), 3)
        res["gammas"][str(g)] = {
            "tok_s": sp_tps,
            "speedup": speedup,
            "alpha": alpha,
            "tokens_per_verify": tpv,
            "exact_seq_match_rate": round(exact_seq / max(1, len(prompts)), 4),
            "exact_tok_match_rate": round(tot_tok_m / max(1, len(prompts) * new_tokens), 4),
        }
        print(
            f"  [{tag:22s} g={g:d} T={n_loops}   ] {sp_tps:7.2f} tok/s ({speedup:5.3f}x) | "
            f"alpha={alpha*100:5.1f}% tok/v={tpv:4.2f} | exact={exact_seq}/{len(prompts)}",
            flush=True,
        )
    return res


@torch.no_grad()
def bench_3b_physical_hardware(
    *,
    dev: str,
    measured_tpv_map: dict[str, dict[int, float]],
    n_loops: int = 4,
    prompt_len: int = 256,
) -> dict[str, Any]:
    """Measure REAL physical GPU wall-clock time of 1 AR step vs 1 Self-Speculative cycle at 3B geometry!

    Geometry: Qwen2.5-3B width (`d_model=2048, n_heads=16, d_ff=11008`), `9` unique layers x `T=4`
    passes = `36` effective layers (`~1.05B` unique weights = `2.1 GB` bf16, 100% memory-bandwidth bound!).
    Measures exact real GPU ms for:
      - `t_ar_ms`: 1 token of `100% T=4` AR (with KV cache of length `prompt_len`)
      - `t_draft_step_ms`: 1 token of `50% T=1` draft (with KV cache of length `prompt_len`)
      - `t_verify_hydra_ms(gamma)`: batched `gamma` tokens of Pass-1 `side` + Passes `2..4` (ZERO Pass-1 recompute!)
      - `t_verify_matformer_ms(gamma)`: batched `gamma` tokens of ALL Passes `1..4` (dirty Pass-1 KV!)
    Then computes exact physical `tok/s` and speedup using the REAL `tokens_per_verify` from Part 1!
    """
    dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    out: dict[str, Any] = {"geometry": "Qwen2.5-3B width (d=2048, d_ff=11008, 9L x T=4 = 36 eff layers, bf16)", "models": {}}

    for kind_name, mlp_kind in [("hydrastream_2d_3b", "parallel"), ("looped_matformer_3b", "nested")]:
        m = HydraStream2DMultiPassLM(
            vocab_size=32000, d_model=2048, n_layers=9, n_heads=16, d_ff=11008, max_len=512, mlp_kind=mlp_kind, max_loops=n_loops
        ).to(device=dev, dtype=dtype).eval()
        vram_gb = round(torch.cuda.memory_allocated() / (1024**3), 3) if dev == "cuda" else 0.0

        # Prefill KV caches to length `prompt_len`
        p_ids = torch.randint(0, 32000, (1, prompt_len), device=dev)
        kvs: list[list[tuple[torch.Tensor, torch.Tensor] | None]] = [[None] * m.n_layers for _ in range(n_loops)]
        h = m.embed(p_ids, 0)
        z: torch.Tensor | None = None
        for p in range(n_loops):
            h, z, kvs[p], _ = m.run_pass(h, z, pass_idx=p, width_pct=100, pass_kv=kvs[p])

        tok1 = torch.randint(0, 32000, (1, 1), device=dev)

        def _time_ms(fn, warmup: int = 5, iters: int = 20) -> float:
            for _ in range(warmup):
                fn()
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            if dev == "cuda":
                torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1000.0 / float(iters)

        # 1. Exact 1-token AR `100% T=4`
        def _ar_step():
            hc = m.embed(tok1, prompt_len)
            zc = None
            for p in range(n_loops):
                hc, zc, _, _ = m.run_pass(hc, zc, pass_idx=p, width_pct=100, pass_kv=kvs[p])
            return m.logits_from_hz(hc, zc)

        t_ar_ms = _time_ms(_ar_step)
        ar_tps = round(1000.0 / t_ar_ms, 2)

        # 2. Exact 1-token Draft `50% T=1`
        def _draft_step():
            hc = m.embed(tok1, prompt_len)
            hc, _, _, _ = m.run_pass(hc, None, pass_idx=0, width_pct=50, pass_kv=kvs[0], return_xnorms=(mlp_kind == "parallel"))
            return m.logits_from_hz(hc, None)

        t_draft_ms = _time_ms(_draft_step)

        # 3. Exact batched Verify per `gamma`
        gamma_hw: dict[str, Any] = {}
        for g in (2, 4, 6, 8):
            tok_g = torch.randint(0, 32000, (1, g), device=dev)
            h_cached = torch.randn(1, g, 2048, device=dev, dtype=dtype)
            xnorms_cached = [torch.randn(1, g, 2048, device=dev, dtype=dtype) for _ in range(m.n_layers)]

            if mlp_kind == "parallel":
                def _verify_step():
                    zc = m.compute_side_z_from_xnorms(xnorms_cached, width_pct=100)
                    hc = h_cached
                    for p in range(1, n_loops):
                        hc, zc, _, _ = m.run_pass(hc, zc, pass_idx=p, width_pct=100, pass_kv=kvs[p])
                    return m.logits_from_hz(hc, zc)
            else:
                def _verify_step():
                    hc = m.embed(tok_g, prompt_len)
                    zc = None
                    for p in range(0, n_loops):
                        hc, zc, _, _ = m.run_pass(hc, zc, pass_idx=p, width_pct=100, pass_kv=kvs[p])
                    return m.logits_from_hz(hc, zc)

            t_verify_ms = _time_ms(_verify_step)
            t_cycle_ms = g * t_draft_ms + t_verify_ms

            per_regime: dict[str, Any] = {}
            for regime_name, tpv_by_g in measured_tpv_map.items():
                tpv = tpv_by_g[g]
                eff_ms_per_tok = t_cycle_ms / tpv
                eff_tps = round(1000.0 / eff_ms_per_tok, 2)
                per_regime[regime_name] = {
                    "tokens_per_verify": tpv,
                    "tok_s": eff_tps,
                    "speedup_vs_ar": round(eff_tps / ar_tps, 3),
                }

            gamma_hw[str(g)] = {
                "verify_ms": round(t_verify_ms, 3),
                "cycle_ms": round(t_cycle_ms, 3),
                "regimes": per_regime,
            }

        out["models"][kind_name] = {
            "vram_gb": vram_gb,
            "ar_100_T4_ms_per_tok": round(t_ar_ms, 3),
            "ar_100_T4_tok_s": ar_tps,
            "draft_50_T1_ms_per_tok": round(t_draft_ms, 3),
            "draft_vs_ar_ratio": round(t_ar_ms / t_draft_ms, 2),
            "gammas": gamma_hw,
        }
        print(
            f"  [3B HW {kind_name:20s}] AR_T4={ar_tps:6.2f} tok/s ({t_ar_ms:.2f}ms) | "
            f"Draft_50_T1={t_draft_ms:.2f}ms ({t_ar_ms/t_draft_ms:.2f}x cheaper) | "
            f"g=4 verify={gamma_hw['4']['verify_ms']:.2f}ms | "
            f"aligned_speedup={gamma_hw['4']['regimes']['kl_aligned']['speedup_vs_ar']:.3f}x "
            f"({gamma_hw['4']['regimes']['kl_aligned']['tok_s']:.1f} tok/s)",
            flush=True,
        )
        del m, kvs
        if dev == "cuda":
            torch.cuda.empty_cache()

    return out


def _run_cpu_unit_test() -> None:
    torch.manual_seed(0)
    prompts = torch.randint(0, 256, (2, 16))
    for kind in ("parallel", "nested"):
        m = HydraStream2DMultiPassLM(
            vocab_size=256, d_model=64, n_layers=2, n_heads=4, d_ff=256, max_len=128, mlp_kind=kind, max_loops=4
        ).eval()
        for blk in m.layers:
            if isinstance(blk.mlp, FusedHydraStreamSwiGLU):
                nn.init.normal_(blk.mlp.down_side.weight, std=0.05)
        for i in range(len(prompts)):
            ref, _ = decode_ar_multipass(m, prompts[i : i + 1], new_tokens=20, n_loops=4, amp_dtype=None)
            for g in (2, 4, 6):
                sp, _, _ = decode_self_spec_multipass(m, prompts[i : i + 1], new_tokens=20, n_loops=4, gamma=g, amp_dtype=None)
                assert sp == ref, f"T=4 mismatch for {kind} gamma={g}"
        print(f"[CPU unit test] {kind:10s} (T=4 fused): 100.0% bit-exact lossless verified (gamma=2,4,6)!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--lambda-kl", type=float, default=0.35)
    ap.add_argument("--n-prompts", type=int, default=32)
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--ckpt-dir", default="/vol/editformer/hydrastream_2d_amplify_ckpt")
    ap.add_argument("--out", default="benchmarks/editformer/results_hydrastream_2d_amplify.json")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu-unit-test", action="store_true")
    a = ap.parse_args()

    if a.cpu_unit_test:
        _run_cpu_unit_test()
        return

    from datasets import load_dataset
    from transformers import AutoTokenizer

    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = Path(a.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    steps = 30 if a.smoke else int(a.steps)
    n_prompts = 4 if a.smoke else int(a.n_prompts)
    new_tokens = 24 if a.smoke else int(a.new_tokens)
    gammas = [2, 4, 6, 8]

    tok = AutoTokenizer.from_pretrained("gpt2")
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:12%]")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")

    tr_ids: list[int] = []
    for row in ds_tr:
        txt = row["text"].strip()
        if len(txt) > 20:
            tr_ids.extend(tok.encode(txt))
            tr_ids.append(tok.eos_token_id)
        if len(tr_ids) >= (200_000 if a.smoke else 4_500_000):
            break
    va_ids: list[int] = []
    for row in ds_va:
        txt = row["text"].strip()
        if len(txt) > 20:
            va_ids.extend(tok.encode(txt))
            va_ids.append(tok.eos_token_id)

    train_tokens = torch.tensor(tr_ids, dtype=torch.long)
    val_tokens = torch.tensor(va_ids, dtype=torch.long)
    n_val_chunks = min(64 if not a.smoke else 8, (len(val_tokens) - 1) // (a.seq_len + 1))
    val_chunks = torch.stack([val_tokens[i * (a.seq_len + 1) : (i + 1) * (a.seq_len + 1)] for i in range(n_val_chunks)])
    prompt_stride = a.prompt_len + new_tokens
    prompts = torch.stack([val_tokens[i * prompt_stride : i * prompt_stride + a.prompt_len] for i in range(n_prompts)])

    # Part 1: Train & evaluate `hydra2d_T4_standard` vs `hydra2d_T4_kl_aligned`
    part1: dict[str, Any] = {}
    measured_tpv_map: dict[str, dict[int, float]] = {}

    for arm_name, lam_kl in [("standard", 0.0), ("kl_aligned", float(a.lambda_kl))]:
        print(f"\n=== Part 1 Arm: hydra2d_T4_{arm_name} (lambda_kl={lam_kl}) ===", flush=True)
        m = HydraStream2DMultiPassLM(
            vocab_size=tok.vocab_size, d_model=512, n_layers=4, n_heads=8, d_ff=2048,
            max_len=max(a.seq_len, a.prompt_len + new_tokens + 16), mlp_kind="parallel", max_loops=4,
        ).to(dev)
        w_path = ckpt_dir / f"hydra2d_T4_{arm_name}.pt"
        if w_path.exists() and not a.smoke:
            m.load_state_dict(torch.load(w_path, map_location=dev))
            tr_info = {"loaded_from_ckpt": str(w_path), "total_params": sum(p.numel() for p in m.parameters())}
            print(f"  [hydra2d_T4_{arm_name}] loaded checkpoint {w_path}", flush=True)
        else:
            tr_info = _train_multipass(
                m, train_tokens, steps=steps, bs=a.bs, seq_len=a.seq_len, lr=a.lr,
                lambda_kl=lam_kl, dev=dev, seed=42, tag=f"hydra2d_T4_{arm_name}",
            )
            torch.save(m.state_dict(), w_path)
        val_ppl = _eval_val_ppl_t4(m, val_chunks, dev)
        print(f"  [hydra2d_T4_{arm_name}] Val PPL: {json.dumps(val_ppl)}", flush=True)
        bench = _bench_multipass(m, prompts, new_tokens=new_tokens, n_loops=4, gammas=gammas, dev=dev, tag=f"hydra2d_T4_{arm_name}")
        part1[arm_name] = {"lambda_kl": lam_kl, "train": tr_info, "val_ppl": val_ppl, "self_spec": bench}
        measured_tpv_map[arm_name] = {g: bench["gammas"][str(g)]["tokens_per_verify"] for g in gammas}
        del m
        if dev == "cuda":
            torch.cuda.empty_cache()

    # Part 2: Real 3B-geometry physical GPU hardware benchmark using the EXACT `tokens/verify` measured in Part 1!
    print("\n=== Part 2: 3B-Geometry Physical GPU Speedup (9L x T=4 = 36 eff layers, bf16, bs=1 KV-cached) ===", flush=True)
    part2 = bench_3b_physical_hardware(dev=dev, measured_tpv_map=measured_tpv_map, n_loops=4, prompt_len=256)

    out = {
        "experiment": "hydrastream_2d_amplify_all_3_paths",
        "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "steps": steps,
        "tokens_seen": steps * a.bs * a.seq_len,
        "part1_trained_T4": part1,
        "part2_3b_physical_hw": part2,
        "elapsed_s": round(time.time() - t0, 1),
    }
    hs2d._atomic_json(a.out, out)
    print(f"\nALL DONE in {out['elapsed_s']}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
