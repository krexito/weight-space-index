"""HydraStream-2D (`Looped HydraStream-MLP`) Zero-Invalidation Self-Speculative Decoding Benchmark.

Tests the unique systems advantage of `HydraStream-2D` (`50% core` in residual `h` + `50% side` in
parallel bus `z`, looped `T=2` passes) vs parameter-matched `Looped MatFormer` (`50/100%` nested MLP
in residual `h`, looped `T=2` passes):

  - Draft mode:  `50% width, T=1` (0 extra VRAM — same single model!)
  - Target mode: `100% width, T=2` (exact lossless greedy target)

Crucial architectural difference during verification of `gamma` drafted tokens:
  - In `HydraStream-2D`, `h` at `50%` width is BIT-IDENTICAL to `h` at `100%` width (`slice_max_diff == 0`).
    Therefore, Pass-1's KV cache and `h_p1` produced during drafting are 100% EXACT and REUSED directly!
    Verification only computes the batched Pass-1 `side` MLP delta (`z_p1`, zero attention) + Pass 2 (`100%`).
  - In `Looped MatFormer`, `50%` width mutates `h`, invalidating Pass-1's KV cache. Verification MUST
    discard the draft KV cache and recompute BOTH Pass 1 (`100%`) and Pass 2 (`100%`).

Measures on real held-out WikiText-103 prompts (`n=32`, `prompt_len=64`, `new_tokens=128`, `bs=1` KV-cached):
  1. Exact lossless equivalence (`100.0%` token-for-token match vs standard autoregressive `100% T=2`).
  2. Acceptance rate `alpha` and mean tokens/verify step across `gamma in {2, 4, 6, 8}`.
  3. Real wall-clock `bs=1` decode throughput (`tok/s`) and speedup vs standard `100% T=2` AR decode.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent


def _atomic_json(path: str | Path, payload: dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, p)
    return p


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class KVCachedCausalSelfAttn(nn.Module):
    """Causal self-attention supporting both full-sequence training and KV-cached incremental decode."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
        new_cache = (k, v)

        t_k = k.shape[2]
        if t == 1:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        elif kv_cache is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # Multi-token verification with existing prefix cache of length (t_k - t)
            past = t_k - t
            q_idx = torch.arange(past, t_k, device=x.device)[:, None]
            k_idx = torch.arange(t_k, device=x.device)[None, :]
            mask = k_idx <= q_idx  # [t, t_k] bool
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        return self.out(y.transpose(1, 2).contiguous().view(b, t, c)), new_cache


class NestedSwiGLU(nn.Module):
    """MatFormer nested SwiGLU sliced at 50 / 75 / 100% inside residual `h`."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.d_ff = d_ff
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, width_pct: int = 100) -> tuple[torch.Tensor, None]:
        d = self.d_ff if width_pct == 100 else ((3 * self.d_ff) // 4 if width_pct == 75 else self.d_ff // 2)
        g = F.linear(x, self.gate.weight[:d])
        u = F.linear(x, self.up.weight[:d])
        return F.linear(F.silu(g) * u, self.down.weight[:, :d]), None


class HydraStreamSwiGLU(nn.Module):
    """HydraStream-MLP: `core` (50%) writes to residual `h`; `side1` (25%) & `side2` (25%)
    read `x.detach()` and write to parallel bus `z`."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.d_core = d_ff // 2
        self.d_s1 = d_ff // 4
        self.d_s2 = d_ff - self.d_core - self.d_s1
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down_core = nn.Linear(self.d_core, d_model, bias=False)
        self.down_side = nn.Linear(self.d_s1 + self.d_s2, d_model, bias=False)
        nn.init.zeros_(self.down_side.weight)

    def forward_side_only(self, x_norm: torch.Tensor, width_pct: int = 100) -> torch.Tensor:
        """Compute ONLY the side-stream delta `dz` from cached `norm2(h)` (used for zero-invalidation verify!)."""
        d_side = self.d_s1 if width_pct == 75 else (self.d_s1 + self.d_s2)
        gs = F.linear(x_norm, self.gate.weight[self.d_core : self.d_core + d_side])
        us = F.linear(x_norm, self.up.weight[self.d_core : self.d_core + d_side])
        return F.linear(F.silu(gs) * us, self.down_side.weight[:, :d_side])

    def forward(self, x: torch.Tensor, width_pct: int = 100) -> tuple[torch.Tensor, torch.Tensor | None]:
        gc = F.linear(x, self.gate.weight[: self.d_core])
        uc = F.linear(x, self.up.weight[: self.d_core])
        dh = self.down_core(F.silu(gc) * uc)
        if width_pct == 50:
            return dh, None
        dz = self.forward_side_only(x.detach(), width_pct=width_pct)
        return dh, dz


class ElasticBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, mlp_kind: str) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = KVCachedCausalSelfAttn(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        if mlp_kind == "nested":
            self.mlp: nn.Module = NestedSwiGLU(d_model, d_ff)
        elif mlp_kind == "parallel":
            self.mlp = HydraStreamSwiGLU(d_model, d_ff)
        else:
            raise ValueError(mlp_kind)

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


class HydraStream2DLM(nn.Module):
    """2D Elastic Looped LM (`width in {50, 75, 100}` x `T in {1, 2}`) with per-pass KV caches."""

    def __init__(
        self,
        *,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_ff: int,
        max_len: int,
        mlp_kind: str,
        max_loops: int = 2,
    ) -> None:
        super().__init__()
        self.mlp_kind = mlp_kind
        self.n_layers = n_layers
        self.max_loops = max_loops
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.step_emb = nn.Parameter(torch.zeros(max_loops, d_model))
        self.layers = nn.ModuleList([ElasticBlock(d_model, n_heads, d_ff, mlp_kind) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        for blk in self.layers:
            if isinstance(blk.mlp, HydraStreamSwiGLU):
                nn.init.zeros_(blk.mlp.down_side.weight)

    def forward_all_loops(self, ids: torch.Tensor, *, width_pct: int = 100, n_loops: int | None = None) -> list[torch.Tensor]:
        """Training/eval forward returning logits after each pass `t=1..K`."""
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
        """Run a single loop pass (`pass_idx in {0, 1}`) with KV cache."""
        h = h + self.step_emb[pass_idx].view(1, 1, -1)
        new_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        xnorms: list[torch.Tensor] | None = [] if return_xnorms else None
        for li, blk in enumerate(self.layers):
            h, z, kv_l, xn = blk(h, z, width_pct=width_pct, kv_cache=pass_kv[li], return_xnorm=return_xnorms)
            new_kv.append(kv_l)
            if xnorms is not None and xn is not None:
                xnorms.append(xn)
        return h, z, new_kv, xnorms

    def embed(self, ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        t = ids.shape[1]
        pos = torch.arange(start_pos, start_pos + t, device=ids.device).unsqueeze(0)
        return self.tok_emb(ids) + self.pos_emb(pos)

    def logits_from_hz(self, h: torch.Tensor, z: torch.Tensor | None) -> torch.Tensor:
        h_out = h if z is None else (h + z)
        return self.lm_head(self.norm(h_out))

    def compute_side_z_from_xnorms(self, xnorms: list[torch.Tensor], width_pct: int = 100) -> torch.Tensor:
        """HydraStream-only: reconstruct exact Pass-1 `z` from cached `norm2(h)` without re-running Pass 1!"""
        z: torch.Tensor | None = None
        for blk, xn in zip(self.layers, xnorms):
            assert isinstance(blk.mlp, HydraStreamSwiGLU)
            dz = blk.mlp.forward_side_only(xn, width_pct=width_pct)
            z = dz if z is None else (z + dz)
        assert z is not None
        return z


def _truncate_kv(
    pass_kv: list[tuple[torch.Tensor, torch.Tensor] | None], new_len: int
) -> list[tuple[torch.Tensor, torch.Tensor] | None]:
    if new_len <= 0:
        return [None] * len(pass_kv)
    return [None if kv is None else (kv[0][:, :, :new_len, :], kv[1][:, :, :new_len, :]) for kv in pass_kv]


@torch.no_grad()
def decode_target_ar(
    model: HydraStream2DLM,
    prompt_ids: torch.Tensor,
    *,
    new_tokens: int,
    amp_dtype: torch.dtype | None = None,
) -> tuple[list[int], float]:
    """Standard KV-cached greedy autoregressive decode at `100% width, T=2` (exact target baseline)."""
    dev = prompt_ids.device
    use_amp = (dev.type == "cuda") and (amp_dtype is not None)
    kv_p1: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * model.n_layers
    kv_p2: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * model.n_layers

    # Prefill prompt [0 .. P-1]
    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
        h0 = model.embed(prompt_ids, 0)
        h1, z1, kv_p1, _ = model.run_pass(h0, None, pass_idx=0, width_pct=100, pass_kv=kv_p1)
        h2, z2, kv_p2, _ = model.run_pass(h1, z1, pass_idx=1, width_pct=100, pass_kv=kv_p2)
        next_tok = int(model.logits_from_hz(h2[:, -1:, :], None if z2 is None else z2[:, -1:, :]).argmax(dim=-1).item())

    out = [next_tok]
    pos = int(prompt_ids.shape[1])

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _ in range(new_tokens - 1):
        tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=dev)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            h0 = model.embed(tok_t, pos)
            h1, z1, kv_p1, _ = model.run_pass(h0, None, pass_idx=0, width_pct=100, pass_kv=kv_p1)
            h2, z2, kv_p2, _ = model.run_pass(h1, z1, pass_idx=1, width_pct=100, pass_kv=kv_p2)
            next_tok = int(model.logits_from_hz(h2, z2).argmax(dim=-1).item())
        out.append(next_tok)
        pos += 1

    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return out, dt


@torch.no_grad()
def decode_self_speculative(
    model: HydraStream2DLM,
    prompt_ids: torch.Tensor,
    *,
    new_tokens: int,
    gamma: int = 4,
    amp_dtype: torch.dtype | None = None,
) -> tuple[list[int], float, dict[str, Any]]:
    """Exact lossless self-speculative greedy decode: `50% T=1` draft -> `100% T=2` verify.

    - For `HydraStream-2D` (`mlp_kind == "parallel"`): Pass-1 KV cache & `h_p1` from drafting are
      BIT-EXACT for `100%` width and REUSED during verification (zero Pass-1 recomputation!).
    - For `Looped MatFormer` (`mlp_kind == "nested"`): Pass-1 `50%` KV cache is dirty, so verification
      recomputes Pass 1 (`100%`) + Pass 2 (`100%`) from `kv_p1_verified`.
    """
    dev = prompt_ids.device
    use_amp = (dev.type == "cuda") and (amp_dtype is not None)
    is_hydra = model.mlp_kind == "parallel"

    kv_p1: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * model.n_layers
    kv_p2: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * model.n_layers

    # Prefill prompt [0 .. P-1] with exact 100% T=2
    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
        h0 = model.embed(prompt_ids, 0)
        h1, z1, kv_p1, _ = model.run_pass(h0, None, pass_idx=0, width_pct=100, pass_kv=kv_p1)
        h2, z2, kv_p2, _ = model.run_pass(h1, z1, pass_idx=1, width_pct=100, pass_kv=kv_p2)
        cur_tok = int(model.logits_from_hz(h2[:, -1:, :], None if z2 is None else z2[:, -1:, :]).argmax(dim=-1).item())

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

        # 1. Draft `k_draft` tokens using `50% width, T=1`
        feed_tokens = [cur_tok]
        draft_preds: list[int] = []
        kv_p1_work = kv_p1  # HydraStream mutates/extends directly; MatFormer keeps verified prefix length `pos`
        h_p1_steps: list[torch.Tensor] = []
        xnorm_steps: list[list[torch.Tensor]] = []

        step_tok = cur_tok
        for step_i in range(k_draft):
            tok_t = torch.tensor([[step_tok]], dtype=torch.long, device=dev)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                h0 = model.embed(tok_t, pos + step_i)
                h1_s, _, kv_p1_work, xns = model.run_pass(
                    h0, None, pass_idx=0, width_pct=50, pass_kv=kv_p1_work, return_xnorms=is_hydra
                )
                d_tok = int(model.logits_from_hz(h1_s, None).argmax(dim=-1).item())
            draft_preds.append(d_tok)
            if is_hydra:
                h_p1_steps.append(h1_s)
                assert xns is not None
                xnorm_steps.append(xns)
            if step_i + 1 < k_draft:
                feed_tokens.append(d_tok)
                step_tok = d_tok

        # 2. Verify all `k_draft` positions `[pos .. pos + k_draft - 1]` in ONE batched forward!
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            if is_hydra:
                # ZERO Pass-1 recomputation! Reuse `kv_p1_work` and `h_p1_steps` directly!
                h1_cat = torch.cat(h_p1_steps, dim=1)  # [1, k_draft, d_model]
                xnorms_cat = [
                    torch.cat([xnorm_steps[s][li] for s in range(k_draft)], dim=1)
                    for li in range(model.n_layers)
                ]
                z1_cat = model.compute_side_z_from_xnorms(xnorms_cat, width_pct=100)
                h2_cat, z2_cat, kv_p2_new, _ = model.run_pass(
                    h1_cat, z1_cat, pass_idx=1, width_pct=100, pass_kv=kv_p2
                )
                kv_p1_new = kv_p1_work
            else:
                # MatFormer: `50%` draft KV cache is dirty -> must recompute BOTH Pass 1 (100%) and Pass 2 (100%)!
                feed_t = torch.tensor([feed_tokens], dtype=torch.long, device=dev)
                h0_cat = model.embed(feed_t, pos)
                h1_cat, z1_cat, kv_p1_new, _ = model.run_pass(
                    h0_cat, None, pass_idx=0, width_pct=100, pass_kv=kv_p1
                )
                h2_cat, z2_cat, kv_p2_new, _ = model.run_pass(
                    h1_cat, z1_cat, pass_idx=1, width_pct=100, pass_kv=kv_p2
                )

            v_preds = model.logits_from_hz(h2_cat, z2_cat).argmax(dim=-1)[0].tolist()

        # 3. Exact greedy verification & KV cache rollback
        n_verify_steps += 1
        total_drafted += k_draft
        n_match = 0
        for d_tok, v_tok in zip(draft_preds, v_preds):
            if d_tok == v_tok:
                n_match += 1
            else:
                break

        if n_match == k_draft:
            # All `k_draft` drafted tokens matched! Emit all `k_draft` tokens!
            out.extend(draft_preds)
            total_accepted += k_draft
            pos += k_draft
            kv_p1 = kv_p1_new
            kv_p2 = kv_p2_new
            cur_tok = draft_preds[-1]
        else:
            # `n_match` tokens matched + 1 corrected target token `v_preds[n_match]`
            emitted = draft_preds[:n_match] + [v_preds[n_match]]
            out.extend(emitted)
            total_accepted += n_match
            pos += len(emitted)
            kv_p1 = _truncate_kv(kv_p1_new, pos)
            kv_p2 = _truncate_kv(kv_p2_new, pos)
            cur_tok = emitted[-1]

    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    stats = {
        "alpha": round(total_accepted / max(1, total_drafted), 4),
        "tokens_per_verify": round((new_tokens - 1) / max(1, n_verify_steps), 3),
        "n_verify_steps": n_verify_steps,
        "total_accepted": total_accepted,
        "total_drafted": total_drafted,
    }
    return out[:new_tokens], dt, stats


def _train_model(
    model: HydraStream2DLM,
    train_tokens: torch.Tensor,
    *,
    steps: int,
    bs: int,
    seq_len: int,
    lr: float,
    dev: str,
    seed: int,
    tag: str,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    warmup = max(1, steps // 20)

    def _lr_fn(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
    n_tok = len(train_tokens)
    max_start = n_tok - seq_len - 2
    use_amp = dev == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    widths = (100, 75, 50)

    model.train()
    losses: list[float] = []
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        starts = torch.randint(0, max_start, (bs,))
        batch = torch.stack([train_tokens[s : s + seq_len + 1] for s in starts]).to(dev, non_blocking=True)
        x, y = batch[:, :-1], batch[:, 1:]

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for w in widths:
            with torch.amp.autocast(device_type=dev, dtype=amp_dtype, enabled=use_amp):
                loop_logits = model.forward_all_loops(x, width_pct=w, n_loops=model.max_loops)
                w_loss = sum(
                    F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
                    for lg in loop_logits
                ) / float(len(loop_logits) * len(widths))
            w_loss.backward()
            step_loss += float(w_loss.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)
        if step % max(steps // 5, 1) == 0 or step == steps:
            print(f"  [{tag:18s}] step {step:4d}/{steps} loss={np.mean(losses[-30:]):.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    model.eval()
    return {
        "final_loss": round(float(np.mean(losses[-30:])), 4),
        "train_s": round(time.perf_counter() - t0, 2),
        "total_params": sum(p.numel() for p in model.parameters()),
    }


@torch.no_grad()
def _eval_val_ppl(model: HydraStream2DLM, val_chunks: torch.Tensor, dev: str) -> dict[str, dict[str, float]]:
    use_amp = dev == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    model.eval()
    out: dict[str, dict[str, float]] = {}
    for w in (100, 75, 50):
        nll = {1: 0.0, 2: 0.0}
        tok_cnt = 0
        for i in range(0, len(val_chunks), 16):
            batch = val_chunks[i : i + 16].to(dev)
            x, y = batch[:, :-1], batch[:, 1:]
            with torch.amp.autocast(device_type=dev, dtype=amp_dtype, enabled=use_amp):
                outs = model.forward_all_loops(x, width_pct=w, n_loops=2)
            for lp, lg in zip((1, 2), outs):
                nll[lp] += float(F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="sum").item())
            tok_cnt += int(y.numel())
        out[str(w)] = {f"T{lp}": round(float(math.exp(min(nll[lp] / max(1, tok_cnt), 20.0))), 4) for lp in (1, 2)}
    return out


@torch.no_grad()
def _bench_self_spec(
    model: HydraStream2DLM,
    prompts: torch.Tensor,
    *,
    new_tokens: int,
    gammas: list[int],
    dev: str,
    tag: str,
) -> dict[str, Any]:
    amp_dtype = (torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16) if dev == "cuda" else None
    model.eval()

    # Warmup
    _ = decode_target_ar(model, prompts[:1].to(dev), new_tokens=16, amp_dtype=amp_dtype)
    _ = decode_self_speculative(model, prompts[:1].to(dev), new_tokens=16, gamma=4, amp_dtype=amp_dtype)

    # 1. Standard AR target baseline (`100% T=2`)
    ref_seqs: list[list[int]] = []
    ar_time = 0.0
    for i in range(len(prompts)):
        seq, dt = decode_target_ar(model, prompts[i : i + 1].to(dev), new_tokens=new_tokens, amp_dtype=amp_dtype)
        ref_seqs.append(seq)
        ar_time += dt
    total_gen_tokens = len(prompts) * (new_tokens - 1)
    ar_tps = round(total_gen_tokens / max(1e-6, ar_time), 2)
    print(f"  [{tag:18s} target_AR 100% T=2] {ar_tps:7.2f} tok/s ({ar_time:.2f}s for {len(prompts)}x{new_tokens})", flush=True)

    res: dict[str, Any] = {
        "target_ar_100_T2": {
            "tok_s": ar_tps,
            "total_s": round(ar_time, 3),
            "n_prompts": int(len(prompts)),
            "new_tokens": int(new_tokens),
        },
        "gammas": {},
    }

    # 2. Self-speculative decode across gammas
    for g in gammas:
        sp_time = 0.0
        exact_matches = 0
        tot_tok_matches = 0
        tot_acc = 0
        tot_drf = 0
        tot_vsteps = 0
        for i in range(len(prompts)):
            seq, dt, st = decode_self_speculative(
                model, prompts[i : i + 1].to(dev), new_tokens=new_tokens, gamma=g, amp_dtype=amp_dtype
            )
            sp_time += dt
            if seq == ref_seqs[i]:
                exact_matches += 1
            tot_tok_matches += sum(a == b for a, b in zip(seq, ref_seqs[i]))
            tot_acc += st["total_accepted"]
            tot_drf += st["total_drafted"]
            tot_vsteps += st["n_verify_steps"]

        sp_tps = round(total_gen_tokens / max(1e-6, sp_time), 2)
        speedup = round(sp_tps / max(1e-6, ar_tps), 3)
        alpha = round(tot_acc / max(1, tot_drf), 4)
        tpv = round(total_gen_tokens / max(1, tot_vsteps), 3)
        exact_rate = round(exact_matches / max(1, len(prompts)), 4)
        tok_match_rate = round(tot_tok_matches / max(1, len(prompts) * new_tokens), 4)
        res["gammas"][str(g)] = {
            "tok_s": sp_tps,
            "total_s": round(sp_time, 3),
            "speedup": speedup,
            "alpha": alpha,
            "tokens_per_verify": tpv,
            "exact_seq_match_rate": exact_rate,
            "exact_tok_match_rate": tok_match_rate,
        }
        print(
            f"  [{tag:18s} self_spec g={g:d}     ] {sp_tps:7.2f} tok/s ({speedup:5.3f}x) | "
            f"alpha={alpha*100:5.1f}% tok/verify={tpv:4.2f} | exact_match={exact_matches}/{len(prompts)} ({tok_match_rate*100:.2f}%)",
            flush=True,
        )
    return res


def _run_cpu_unit_test() -> None:
    """Verify bit-exact lossless equivalence on CPU for both HydraStream-2D and Looped MatFormer."""
    torch.manual_seed(42)
    prompts = torch.randint(0, 256, (3, 16))
    for kind in ("parallel", "nested"):
        m = HydraStream2DLM(
            vocab_size=256, d_model=64, n_layers=2, n_heads=4, d_ff=256, max_len=128, mlp_kind=kind, max_loops=2
        ).eval()
        # Give down_side non-zero weights so 50% and 100% actually differ!
        for blk in m.layers:
            if isinstance(blk.mlp, HydraStreamSwiGLU):
                nn.init.normal_(blk.mlp.down_side.weight, std=0.05)

        for i in range(len(prompts)):
            ref, _ = decode_target_ar(m, prompts[i : i + 1], new_tokens=24, amp_dtype=None)
            for g in (2, 4, 6):
                sp, _, st = decode_self_speculative(m, prompts[i : i + 1], new_tokens=24, gamma=g, amp_dtype=None)
                assert sp == ref, f"Mismatch for {kind} gamma={g} prompt={i}: {sp[:10]} != {ref[:10]}"
        print(f"[CPU unit test] {kind:10s}: 100.0% bit-exact lossless equivalence verified (gamma=2,4,6)!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--n-prompts", type=int, default=32)
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--ckpt-dir", default="/vol/editformer/hydrastream_2d_selfspec_ckpt")
    ap.add_argument("--out", default="benchmarks/editformer/results_hydrastream_2d_selfspec.json")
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
    steps = 40 if a.smoke else int(a.steps)
    n_prompts = 4 if a.smoke else int(a.n_prompts)
    new_tokens = 24 if a.smoke else int(a.new_tokens)
    gammas = [2, 4, 6, 8]

    print(f"Device={dev}, steps={steps}, bs={a.bs}, seq={a.seq_len}, prompts={n_prompts}x{new_tokens}", flush=True)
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

    # Disjoint held-out prompts from validation split (`prompt_len` tokens each)
    prompt_stride = a.prompt_len + new_tokens
    prompts = torch.stack(
        [val_tokens[i * prompt_stride : i * prompt_stride + a.prompt_len] for i in range(n_prompts)]
    )
    print(f"Tokenized train={len(train_tokens):,}, val_chunks={len(val_chunks)}, prompts={prompts.shape}", flush=True)

    arms_out: dict[str, Any] = {}
    for arm_name, mlp_kind in [("hydrastream_2d", "parallel"), ("looped_matformer", "nested")]:
        print(f"\n=== Arm: {arm_name} (mlp_kind={mlp_kind}) ===", flush=True)
        model = HydraStream2DLM(
            vocab_size=tok.vocab_size,
            d_model=a.d_model,
            n_layers=a.n_layers,
            n_heads=a.n_heads,
            d_ff=a.d_ff,
            max_len=max(a.seq_len, a.prompt_len + new_tokens + 16),
            mlp_kind=mlp_kind,
            max_loops=2,
        ).to(dev)

        w_path = ckpt_dir / f"{arm_name}_s{steps}.pt"
        if w_path.exists():
            model.load_state_dict(torch.load(w_path, map_location=dev))
            tr_info = {"loaded_from_ckpt": str(w_path), "total_params": sum(p.numel() for p in model.parameters())}
            print(f"  [{arm_name}] loaded checkpoint {w_path}", flush=True)
        else:
            tr_info = _train_model(
                model, train_tokens, steps=steps, bs=a.bs, seq_len=a.seq_len, lr=a.lr, dev=dev, seed=42, tag=arm_name
            )
            torch.save(model.state_dict(), w_path)

        val_ppl = _eval_val_ppl(model, val_chunks, dev)
        print(f"  [{arm_name}] Val PPL: {json.dumps(val_ppl)}", flush=True)
        spec_bench = _bench_self_spec(model, prompts, new_tokens=new_tokens, gammas=gammas, dev=dev, tag=arm_name)
        arms_out[arm_name] = {"train": tr_info, "val_ppl": val_ppl, "self_spec": spec_bench}
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()

    out = {
        "experiment": "hydrastream_2d_self_speculative_decoding",
        "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "steps": steps,
        "tokens_seen": steps * a.bs * a.seq_len,
        "n_prompts": n_prompts,
        "prompt_len": a.prompt_len,
        "new_tokens": new_tokens,
        "arms": arms_out,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(a.out, out)
    print(f"\nALL DONE in {out['elapsed_s']}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
