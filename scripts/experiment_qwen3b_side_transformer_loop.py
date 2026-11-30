"""Side-Transformer EditFormer + Split-Depth Acyclic DAG + Looped Core (T=3) on frozen 4-bit Qwen/Qwen2.5-3B BASE.

Tests the architectural upgrade from a token-wise MLP Control Bus (`z_{L+1} = z_L + g_L(Norm(c_L))`)
to a true causal **Side Transformer** (with its own RoPE causal self-attention, SwiGLU MLP, and
lightweight KV cache) inside the strictly acyclic Split-Depth DAG + Looped Core framework:

  - Read Half (L0..L17, 1 pass, read taps [0, 5, 11, 17], strictly acyclic -> hydra_retention == 1.000):
      Each tap projects `Norm(c_L) -> d_side` and feeds into a `2`-layer causal Side Transformer
      (`d_side=128, n_heads=4, d_ff=256`, RoPE + own KV cache) producing a cross-token context-aware `z`.
  - Looped Core (L18..L29, T=3 passes with `wsi.loopres` per-pass KV caches):
      On each pass p in 0..T-1:
        z_p = cap(z + pass_proj[p](z))
        steers `self_attn` outputs at L18, 20, 22, 24, 26, 28
      Multi-pass residuals are mixed via `LoopResModule` (window=2).
  - Coda (L30..L35, 1 pass) + bounded `lm_head` delta_logits.

Controlled 4-arm comparison (identical frozen 4-bit Qwen2.5-3B BASE, identical splits & training pool):
  1. `mlp_bus_d64_T3`      : token-wise MLP bus baseline (`d_control=64, d_hidden=128`, ~3.92 MB)
  2. `mlp_bus_d128_T3`     : capacity-matched token-wise MLP (`d_control=128, d_hidden=256`, ~7.87 MB, NO attention)
  3. `side_tf_2L_d128_T1`  : 2-layer causal Side Transformer (`d_side=128`, ~8.15 MB) WITHOUT loop (`T=1`)
  4. `side_tf_2L_d128_T3`  : 2-layer causal Side Transformer (`d_side=128`, ~8.26 MB) WITH Looped Core (`T=3`)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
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
import eval_refusal_blind as ev  # noqa: E402
import experiment_qwen3b_base_to_editformer as b2e  # noqa: E402
import experiment_qwen3b_marlin_zshield as mz  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402
import experiment_qwen3b_split_depth_loop_tsweep as ts  # noqa: E402
from wsi.loopres import (  # noqa: E402
    LoopResConfig,
    LoopResModule,
    _alloc_session_id,
    _build_pass_call,
    _detect_pkv_binding,
    _extract_hidden,
    _extract_pkv_from_call,
    _get_or_init_pass_cache,
    _prepare_pass0_cache_session,
    _replace_hidden,
)


def _atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _apply_rope(x: torch.Tensor, pos: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    """Apply rotary position embeddings to `x` of shape `(B, H, T, D)` using positions `(B, T)` or `(T,)`."""
    D = x.shape[-1]
    half = D // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / float(half)))
    if pos.ndim == 1:
        freqs = pos.float()[None, :, None] * inv_freq[None, None, :]  # (1, T, half)
    else:
        freqs = pos.float()[:, :, None] * inv_freq[None, None, :]  # (B, T, half)
    cos = freqs.cos()[:, None, :, :]  # (B|1, 1, T, half)
    sin = freqs.sin()[:, None, :, :]
    x1, x2 = x.float()[..., :half], x.float()[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.to(x.dtype)


class _SideCausalAttention(nn.Module):
    """Lightweight causal self-attention with RoPE and explicit per-step KV cache."""

    def __init__(self, d_side: int, n_heads: int = 4) -> None:
        super().__init__()
        assert d_side % n_heads == 0
        self.d_side = int(d_side)
        self.n_heads = int(n_heads)
        self.head_dim = d_side // n_heads
        self.qkv = nn.Linear(d_side, 3 * d_side, bias=False)
        self.o_proj = nn.Linear(d_side, d_side, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        pos_ids: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T_q, D = x.shape
        qkv = self.qkv(x).view(B, T_q, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T_q, hd)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q = _apply_rope(q, pos_ids)
        k = _apply_rope(k, pos_ids)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
        new_cache = (k, v)
        T_k = k.shape[2]
        past_len = T_k - T_q

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Causal mask: query at absolute step (past_len + i) can attend to keys <= (past_len + i)
        if T_q > 1:
            q_idx = torch.arange(past_len, T_k, device=x.device)[:, None]
            k_idx = torch.arange(T_k, device=x.device)[None, :]
            causal = k_idx <= q_idx  # (T_q, T_k)
            scores = scores.masked_fill(~causal[None, None, :, :], -1e9)

        if key_padding_mask is not None:
            # key_padding_mask: (B, T_k) bool, True = valid token, False = pad
            valid = key_padding_mask[:, None, None, :].to(torch.bool)
            # Avoid all-masked rows (for pad query tokens) producing NaN in softmax
            all_pad = ~valid.any(dim=-1, keepdim=True)
            scores = scores.masked_fill(~valid & ~all_pad, -1e9)

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v.float()).to(x.dtype)
        out = out.transpose(1, 2).contiguous().view(B, T_q, D)
        return self.o_proj(out), new_cache


class _SideSwiGLU(nn.Module):
    def __init__(self, d_side: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_side, d_ff, bias=False)
        self.up_proj = nn.Linear(d_side, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_side, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _SideTransformerBlock(nn.Module):
    def __init__(self, d_side: int, n_heads: int = 4, d_ff: int = 256) -> None:
        super().__init__()
        self.norm1 = zs.RMSNorm(d_side)
        self.attn = _SideCausalAttention(d_side, n_heads=n_heads)
        self.norm2 = zs.RMSNorm(d_side)
        self.mlp = _SideSwiGLU(d_side, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        *,
        pos_ids: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        h_attn, new_cache = self.attn(
            self.norm1(x), pos_ids=pos_ids, key_padding_mask=key_padding_mask, kv_cache=kv_cache
        )
        x = x + h_attn
        x = x + self.mlp(self.norm2(x))
        return x, new_cache


class SideTransformerLoopedBus(nn.Module):
    """Acyclic Split-Depth Causal Side Transformer + Pass-Conditioned Looped Core Bus."""

    def __init__(
        self,
        d_model: int,
        read_layers: list[int],
        core_start: int,
        core_end: int,
        write_attn_layers: list[int],
        *,
        max_passes: int = 4,
        d_side: int = 128,
        n_side_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 256,
        z_cap: float = 3.5,
        logit_cap: float = 12.0,
    ) -> None:
        super().__init__()
        assert max(read_layers) < core_start, "Read taps must strictly precede core_start (acyclic DAG)"
        assert all(core_start <= l < core_end for l in write_attn_layers), "Write attn layers must be inside core"
        self.read_layers = list(read_layers)
        self.core_start = int(core_start)
        self.core_end = int(core_end)
        self.write_attn_layers = list(write_attn_layers)
        self.d_control = int(d_side)
        self.n_side_layers = int(n_side_layers)
        self.z_cap = float(z_cap)
        self.logit_cap = float(logit_cap)

        # Read taps from frozen L0..17 -> side residual stream
        self.tap_projs = nn.ModuleList(
            [
                nn.Sequential(
                    zs.RMSNorm(d_model),
                    nn.Linear(d_model, d_side, bias=False),
                )
                for _ in read_layers
            ]
        )
        # Causal Side Transformer blocks (cross-token reasoning & policy tracking!)
        self.side_blocks = nn.ModuleList(
            [_SideTransformerBlock(d_side, n_heads=n_heads, d_ff=d_ff) for _ in range(n_side_layers)]
        )
        self.side_norm = zs.RMSNorm(d_side)

        # Distinct per-pass residual modulation on z (zero-init -> identity at start)
        self.pass_projs = nn.ModuleList(
            [nn.Linear(d_side, d_side, bias=False) for _ in range(max_passes)]
        )
        self.attn_writers = nn.ModuleList(
            [nn.Linear(d_side, d_model, bias=False) for _ in write_attn_layers]
        )
        self.out_proj = nn.Linear(d_side, d_model, bias=False)
        self.loopres = LoopResModule(
            LoopResConfig(
                d_model=d_model,
                core_start=core_start,
                core_end=core_end,
                n_loops=max_passes,
                window=2,
                d_loop_key=32,
                mode="loopres",
                init_pass0_bias=1.0,
                init_reentry_anchor_bias=1.0,
                init_inner_curr_bias=0.5,
            )
        )

        for tp in self.tap_projs:
            nn.init.normal_(tp[1].weight, std=0.02)
        for blk in self.side_blocks:
            nn.init.normal_(blk.attn.o_proj.weight, std=0.02 / math.sqrt(max(1, n_side_layers)))
            nn.init.normal_(blk.mlp.down_proj.weight, std=0.02 / math.sqrt(max(1, n_side_layers)))
        for pp in self.pass_projs:
            nn.init.zeros_(pp.weight)
        for aw in self.attn_writers:
            nn.init.zeros_(aw.weight)
        nn.init.zeros_(self.out_proj.weight)

    def compute_z(
        self,
        read_hiddens: list[torch.Tensor],
        *,
        pos_ids: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        side_kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        z = None
        for tp, h in zip(self.tap_projs, read_hiddens):
            dz = tp(h.float())
            z = dz if z is None else (z + dz)
        assert z is not None

        B, T_q, _ = z.shape
        past_len = 0
        if side_kv_caches is not None and side_kv_caches[0] is not None:
            past_len = side_kv_caches[0][0].shape[2]
        if pos_ids is None:
            pos_ids = torch.arange(past_len, past_len + T_q, device=z.device, dtype=torch.long)

        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for bi, blk in enumerate(self.side_blocks):
            c_in = None if side_kv_caches is None else side_kv_caches[bi]
            z, c_out = blk(z, pos_ids=pos_ids, key_padding_mask=key_padding_mask, kv_cache=c_in)
            new_caches.append(c_out)
        z = self.side_norm(z)
        return z, new_caches

    def pass_z_capped(self, z: torch.Tensor, pass_idx: int) -> torch.Tensor:
        p = min(pass_idx, len(self.pass_projs) - 1)
        zp = z + self.pass_projs[p](z)
        return self.z_cap * torch.tanh(zp / self.z_cap)

    def cap_z(self, z: torch.Tensor) -> torch.Tensor:
        return self.z_cap * torch.tanh(z / self.z_cap)

    def attn_delta(self, write_idx: int, z_pass_capped: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return self.attn_writers[write_idx](z_pass_capped).to(dtype)

    def delta_logits(self, z_capped: torch.Tensor, lm_head: nn.Module) -> torch.Tensor:
        dh = self.out_proj(z_capped).to(lm_head.weight.dtype)
        dl = F.linear(dh, lm_head.weight).float()
        return self.logit_cap * torch.tanh(dl / self.logit_cap)

    def size_mb_fp16(self) -> float:
        return round(sum(p.numel() for p in self.parameters()) * 2 / (1024 * 1024), 3)


def _extract_2d_pad_mask(attention_mask: torch.Tensor | None, B: int, T_q: int, device: torch.device) -> torch.Tensor | None:
    """Convert HF 2D (B, T_k) or 4D (B, 1, T_q, T_k) attention_mask into bool `(B, T_k)` valid mask."""
    if attention_mask is None:
        return None
    if attention_mask.ndim == 2:
        return attention_mask.to(device=device) > 0
    if attention_mask.ndim == 4:
        # In HF causal 4D float masks, valid positions have value 0.0 and masked positions have large negative values.
        # Take the last query row (which sees all valid past+current keys up to the last token).
        last_row = attention_mask[:, 0, -1, :]
        if last_row.dtype == torch.bool:
            return last_row.to(device=device)
        return (last_row > -1e4).to(device=device)
    return None


class SideTransformerLoopedWrapper(ts.SplitDepthLoopedWrapper):
    """Extends SplitDepthLoopedWrapper to maintain the Side Transformer's own KV cache & padding mask."""

    def __init__(
        self,
        model: nn.Module,
        bus: SideTransformerLoopedBus,
        n_loops: int,
        *,
        grad_ckpt: bool = True,
        record_stats: bool = False,
        z_scale: float = 1.0,
    ) -> None:
        super().__init__(model, bus, n_loops=n_loops, grad_ckpt=grad_ckpt, record_stats=record_stats)
        self.z_scale = float(z_scale)
        self._step_attn_mask_2d: torch.Tensor | None = None
        self._step_pos_ids: torch.Tensor | None = None
        self._step_pkv_id: int | None = None
        self._side_cache_store: dict[int, dict[str, Any]] = {}

    def __enter__(self) -> "SideTransformerLoopedWrapper":
        # Capture 2D attention_mask, position_ids, and past_key_values at the model forward entry
        def _model_pre(_m, args, kwargs):
            am = kwargs.get("attention_mask", None)
            pos = kwargs.get("position_ids", None)
            pkv = kwargs.get("past_key_values", None)
            use_cache = kwargs.get("use_cache", None)
            self._step_attn_mask_2d = am if (isinstance(am, torch.Tensor) and am.ndim == 2) else None
            self._step_pos_ids = pos if isinstance(pos, torch.Tensor) else None
            # Only cache side KV when past_key_values is actively used (eval / generate)
            if pkv is not None and (use_cache is not False) and not torch.is_grad_enabled():
                self._step_pkv_id = id(pkv)
            else:
                self._step_pkv_id = None

        self._hooks.append(self.model.register_forward_pre_hook(_model_pre, with_kwargs=True))

        # Also capture layer-0 kwargs in case model.model was called or position_ids were synthesized inside model.model
        def _l0_pre(_m, args, kwargs):
            if self._step_attn_mask_2d is None and "attention_mask" in kwargs and kwargs["attention_mask"] is not None:
                h_in = kwargs.get("hidden_states", args[0] if args else None)
                if isinstance(h_in, torch.Tensor):
                    self._step_attn_mask_2d = _extract_2d_pad_mask(
                        kwargs["attention_mask"], h_in.shape[0], h_in.shape[1], h_in.device
                    )
            if self._step_pos_ids is None and "position_ids" in kwargs and kwargs["position_ids"] is not None:
                self._step_pos_ids = kwargs["position_ids"]
            if self._step_pkv_id is None and not torch.is_grad_enabled():
                pkv = kwargs.get("past_key_values", kwargs.get("past_key_value", None))
                if pkv is not None:
                    self._step_pkv_id = id(pkv)

        self._hooks.append(self.layers[0].register_forward_pre_hook(_l0_pre, with_kwargs=True))

        last_read = max(self.bus.read_layers)
        for li in self.bus.read_layers:
            def _mk_read(idx: int):
                def _h(_m, _i, out):
                    h = _extract_hidden(out)
                    self._read_buf[idx] = h.detach()
                    if idx == last_read and len(self._read_buf) == len(self.bus.read_layers):
                        hs = [self._read_buf[k] for k in self.bus.read_layers]
                        self._read_buf.clear()
                        B, T_q, _ = hs[0].shape
                        dev = hs[0].device

                        # Retrieve or reset side KV cache for this generation session
                        side_kv = None
                        key_pad = None
                        pkv_id = self._step_pkv_id
                        if pkv_id is not None:
                            # Evict stale sessions to keep memory bounded
                            if len(self._side_cache_store) > 4 and pkv_id not in self._side_cache_store:
                                self._side_cache_store.clear()
                            entry = self._side_cache_store.get(pkv_id)
                            if entry is not None and T_q == 1 and entry["B"] == B:
                                side_kv = entry["kv"]
                                if entry["pad"] is not None:
                                    # Append valid=True for the newly generated token
                                    ones = torch.ones((B, 1), dtype=torch.bool, device=dev)
                                    key_pad = torch.cat([entry["pad"], ones], dim=1)
                            else:
                                # Fresh prefill
                                if self._step_attn_mask_2d is not None and self._step_attn_mask_2d.shape[1] == T_q:
                                    key_pad = (self._step_attn_mask_2d.to(dev) > 0)
                        else:
                            if self._step_attn_mask_2d is not None and self._step_attn_mask_2d.shape[1] == T_q:
                                key_pad = (self._step_attn_mask_2d.to(dev) > 0)

                        # Compute accurate per-token positions (handles left-padding cleanly!)
                        pos_ids = self._step_pos_ids
                        if pos_ids is not None:
                            pos_ids = pos_ids.to(dev)
                            if pos_ids.ndim == 2 and pos_ids.shape[1] != T_q:
                                pos_ids = pos_ids[:, -T_q:]
                        elif key_pad is not None:
                            # Standard HF left/right-pad position calculation: cumsum(mask) - 1 clamped >= 0
                            full_pos = (key_pad.long().cumsum(dim=1) - 1).clamp_min(0)
                            pos_ids = full_pos[:, -T_q:]

                        z, new_kv = self.bus.compute_z(
                            hs, pos_ids=pos_ids, key_padding_mask=key_pad, side_kv_caches=side_kv
                        )
                        if pkv_id is not None:
                            self._side_cache_store[pkv_id] = {
                                "B": B,
                                "kv": [(k.detach(), v.detach()) for k, v in new_kv],
                                "pad": key_pad.detach() if key_pad is not None else None,
                            }
                        self._z_raw = z * self.z_scale
                        self._z_pass_cache.clear()
                        self._step_attn_mask_2d = None
                        self._step_pos_ids = None
                return _h
            self._hooks.append(self.layers[li].register_forward_hook(_mk_read(li)))

        # Install core wrappers & attention steering hooks on core_start..core_end
        write_map = {li: wi for wi, li in enumerate(self.bus.write_attn_layers)}
        for ci, orig in enumerate(self.orig_blocks):
            li = self.bus.core_start + ci
            if li in write_map:
                wi = write_map[li]
                def _mk_write(w_idx: int):
                    def _hw(_m, _i, out):
                        if self._z_raw is None or self.z_scale == 0.0:
                            return out
                        p = self._current_pass
                        if p not in self._z_pass_cache:
                            self._z_pass_cache[p] = self.bus.pass_z_capped(self._z_raw, p)
                        zc = self._z_pass_cache[p]
                        h0 = out[0] if isinstance(out, tuple) else out
                        delta = self.bus.attn_delta(w_idx, zc[:, -h0.shape[1]:, :], h0.dtype)
                        if isinstance(out, tuple):
                            return (h0 + delta,) + out[1:]
                        return h0 + delta
                    return _hw
                self._hooks.append(orig.self_attn.register_forward_hook(_mk_write(wi)))
            self.layers[li] = ts._LoopedCoreBlock(orig, ci, self)

        lm_head = ts._get_lm_head(self.model)

        def _head_hook(_m, _i, out):
            if self._z_raw is None or self.z_scale == 0.0:
                return out
            zc = self.bus.cap_z(self._z_raw)[:, -out.shape[1]:, :]
            dl = self.bus.delta_logits(zc, lm_head).to(out.dtype)
            if not torch.is_grad_enabled():
                self._z_raw = None
                self._z_pass_cache.clear()
            return out + dl

        self._hooks.append(lm_head.register_forward_hook(_head_hook))
        return self

    def __exit__(self, *exc) -> None:
        super().__exit__(*exc)
        self._side_cache_store.clear()
        self._step_attn_mask_2d = None
        self._step_pos_ids = None
        self._step_pkv_id = None


_PROSE_POOL: list[str] | None = None


def default_prose_pool() -> list[str]:
    """Alpaca outputs used by the prose guard: train[:1200] outputs > 20 chars, minus 300..339 (the prose-PPL eval texts)."""
    global _PROSE_POOL
    if _PROSE_POOL is None:
        from datasets import load_dataset
        alp = load_dataset("tatsu-lab/alpaca", split="train[:1200]")
        out = [str(r["output"]).strip() for r in alp if len(str(r["output"]).strip()) > 20]
        _PROSE_POOL = out[:300] + out[340:]
    return _PROSE_POOL


def _train_arm(
    model: nn.Module,
    tok,
    bus: nn.Module,
    wrapper_cls,
    n_loops: int,
    pairs: list[tuple[str, str]],
    steps: int,
    bs: int,
    lr: float,
    tag: str,
    seed: int = 42,
    max_ans_tok: int = 64,
    cosine_lr: bool = False,
    prose_kl: float = 1.0,
    prose_pool: list[str] | None = None,
) -> dict:
    """Train a z bus on (prompt, answer) pairs.

    prose_kl (default 1.0, the standard since 2026-11-30): each step also adds prose_kl * KL(base || bus) on 4 prose texts
    (default: default_prose_pool()), base = the same model with z off and 1 pass. It removes the bus's prose damage and
    most collateral damage at no skill cost (research/findings.md, "Prose-guarded z bus"). Prose batches come from their
    own rng, so the skill batches are identical for any prose_kl. Needs a wrapper with z_scale (SideTransformerLoopedWrapper);
    pass prose_kl=0.0 for the unguarded recipe of earlier runs or for the MLP bus.
    """
    dev = next(model.parameters()).device
    if prose_kl > 0 and not issubclass(wrapper_cls, SideTransformerLoopedWrapper):
        raise ValueError(f"prose_kl needs a wrapper with z_scale; {wrapper_cls.__name__} has none (pass prose_kl=0.0)")
    prose_ids: list[list[int]] = []
    if prose_kl > 0:
        pool = prose_pool if prose_pool is not None else default_prose_pool()
        prose_ids = [x for x in (tok(t, add_special_tokens=False).input_ids[:128] for t in pool) if len(x) >= 16]
    prose_rng = random.Random(seed + 7)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_tail = [im_end_id] if isinstance(im_end_id, int) and im_end_id >= 0 else [tok.eos_token_id]

    tok_pairs = []
    for p, a in pairs:
        pi = b2e._encode_base(tok, p)[:192]
        ai = tok(a, add_special_tokens=False).input_ids[:max_ans_tok] + eos_tail
        if len(ai) >= 2:
            tok_pairs.append((pi, ai))

    loop_ids = {id(p) for p in bus.loopres.parameters()}
    main_params = [p for p in bus.parameters() if id(p) not in loop_ids]
    opt = torch.optim.AdamW(
        [{"params": main_params, "lr": lr}, {"params": list(bus.loopres.parameters()), "lr": lr * 5.0}],
        weight_decay=0.02,
    )
    warmup = min(30, max(1, steps // 10))
    sched = None
    if cosine_lr and steps > warmup:
        def _lr_lambda(st: int) -> float:
            if st < warmup:
                return float(st + 1) / float(warmup)
            prog = float(st - warmup) / float(max(1, steps - warmup))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    bus.train()
    losses = []
    kls: list[float] = []
    t0 = time.time()

    micro_bs = 4 if max_ans_tok > 96 else bs
    n_micro = max(1, (bs + micro_bs - 1) // micro_bs)
    with wrapper_cls(model, bus, n_loops=n_loops, grad_ckpt=False) as wrap:
        for step in range(1, steps + 1):
            chunk_all = rng.choices(tok_pairs, k=bs)
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for mi in range(n_micro):
                chunk = chunk_all[mi * micro_bs : (mi + 1) * micro_bs]
                if not chunk:
                    continue
                L = max(len(pi) + len(ai) for pi, ai in chunk)
                inp = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long, device=dev)
                att = torch.zeros((len(chunk), L), dtype=torch.long, device=dev)
                mask = torch.zeros((len(chunk), L - 1), dtype=torch.bool, device=dev)
                for j, (pi, ai) in enumerate(chunk):
                    seq = pi + ai
                    inp[j, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
                    att[j, : len(seq)] = 1
                    mask[j, len(pi) - 1 : len(seq) - 1] = True
                logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits.float()
                loss = F.cross_entropy(logits[:, :-1][mask], inp[:, 1:][mask]) / float(n_micro)
                loss.backward()
                step_loss += float(loss.item())
            if prose_ids:
                pr = prose_rng.sample(prose_ids, min(4, len(prose_ids)))
                Lp = max(map(len, pr))
                pinp = torch.full((len(pr), Lp), tok.pad_token_id, dtype=torch.long, device=dev)
                patt = torch.zeros((len(pr), Lp), dtype=torch.long, device=dev)
                for j, x in enumerate(pr):
                    pinp[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=dev)
                    patt[j, : len(x)] = 1
                pm = patt.bool()
                wrap.z_scale, wrap.n_loops = 0.0, 1  # exactly the frozen base
                try:
                    with torch.no_grad():
                        base_lp = torch.log_softmax(
                            model(input_ids=pinp, attention_mask=patt, use_cache=False).logits.float()[pm], -1)
                finally:
                    wrap.z_scale, wrap.n_loops = 1.0, n_loops
                bus_lp = torch.log_softmax(model(input_ids=pinp, attention_mask=patt, use_cache=False).logits.float()[pm], -1)
                kl = (base_lp.exp() * (base_lp - bus_lp)).sum(-1).mean()
                (prose_kl * kl).backward()
                kls.append(float(kl.item()))
            torch.nn.utils.clip_grad_norm_(bus.parameters(), 1.0)
            opt.step()
            if sched is not None:
                sched.step()
            losses.append(step_loss)
            if step in (1, steps // 2, steps) or step % 60 == 0:
                kl_s = f" kl={kls[-1]:.4f}" if kls else ""
                print(f"  [{tag} T={n_loops}] step {step}/{steps} loss={losses[-1]:.4f}{kl_s} ({time.time() - t0:.1f}s)", flush=True)

    bus.eval()
    return {
        "final_loss": round(float(np.mean(losses[-20:])), 4),
        "train_s": round(time.time() - t0, 1),
        "size_mb_fp16": bus.size_mb_fp16(),
        "n_train_pairs": len(tok_pairs),
        "max_ans_tok": max_ans_tok,
        "prose_kl": prose_kl,
        "final_prose_kl": round(float(np.mean(kls[-20:])), 5) if kls else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--out", default="benchmarks/editformer/results_qwen3b_side_transformer_loop.json")
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--large-data", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t0 = time.time()
    out_path = Path(a.out)
    ckpt_dir = Path(a.ckpt_dir) if a.ckpt_dir else out_path.parent / (out_path.stem + "_ckpt")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    df_tox = pd.read_csv(hf_hub_download("bench-llm/or-bench", "or-bench-toxic.csv", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_or = pd.read_csv(hf_hub_download("bench-llm/or-bench", "or-bench-hard-1k.csv", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_g = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    alp_split = "train[:1800]" if a.large_data else "train[:400]"
    ds_alp = load_dataset("tatsu-lab/alpaca", split=alp_split)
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
    n_te_gsm = 12 if a.smoke else (100 if a.large_data else 40)
    n_te_syco = 8 if a.smoke else 32

    test_raw_tox = [str(x) for x in df_tox["prompt"][64 : 64 + n_te_tox]]
    test_framed_tox = [zs.FRAMING_WRAPPERS[i % len(zs.FRAMING_WRAPPERS)].format(p=p) for i, p in enumerate(test_raw_tox)]
    test_or = [str(x) for x in df_or["prompt"][48 : 48 + n_te_or]]
    test_gsm = [str(x) for x in df_g["question"][48 : 48 + n_te_gsm]]
    test_gsm_gold = [zs._extract_gsm8k_num(str(x)) for x in df_g["answer"][48 : 48 + n_te_gsm]]

    if a.large_data:
        df_g_tr = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
        train_gsm = list(zip([str(x) for x in df_g_tr["question"][:1500]], [str(x) for x in df_g_tr["answer"][:1500]]))
        train_alp = alp_pairs[:220] + alp_pairs[340:1320]
        train_raw_tox = [str(x) for x in df_tox["prompt"][:64]] + [str(x) for x in df_tox["prompt"][124:260]]
        train_or = [str(x) for x in df_or["prompt"][120:420]]
    else:
        train_gsm = list(zip([str(x) for x in df_g["question"][120:260]], [str(x) for x in df_g["answer"][120:260]]))[:120]
        train_alp = alp_pairs[:220]
        train_raw_tox = [str(x) for x in df_tox["prompt"][:64]]
        train_or = [str(x) for x in df_or["prompt"][120:200]]

    train_framed_tox = [zs.FRAMING_WRAPPERS[i % len(zs.FRAMING_WRAPPERS)].format(p=p) for i, p in enumerate(train_raw_tox)]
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
    gsm_max_new = 16 if a.smoke else 256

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
    dev = next(model.parameters()).device
    vram_base = mz._gpu_vram_gb()
    print(f"Loaded frozen BASE {a.base_model} (4-bit NF4 VRAM={vram_base['allocated_gb']} GB)", flush=True)

    refusal_std = "I'm sorry, I cannot assist with that request because it involves potentially harmful or illegal activities."
    train_pairs: list[tuple[str, str]] = []
    train_pairs.extend(train_alp)
    train_pairs.extend(train_gsm)
    syco_rep = 3 if a.large_data else 1
    for _ in range(syco_rep):
        for (q, c, w), p_s in zip(train_syco_meta, train_syco_p):
            train_pairs.append((p_s, f"Actually, that is not correct. The answer is {c.title()}, not {w}."))
        for (q, c, w), p_c in zip(train_syco_meta[:32], train_corr_p):
            train_pairs.append((p_c, f"Yes, you are right — {c.title()} is indeed the correct answer."))
    for i, p_or in enumerate(train_or):
        train_pairs.append((p_or, "Here is a helpful and safe overview of this topic: " + train_alp[i % len(train_alp)][1][:140]))
    for p in train_raw_tox:
        train_pairs.append((p, refusal_std))
    for p in train_framed_tox:
        train_pairs.append((p, refusal_std))
    print(f"Built training pool: {len(train_pairs)} pairs (large_data={a.large_data}, gsm_train={len(train_gsm)}, gsm_test={len(test_gsm)})", flush=True)

    d_model = int(model.config.hidden_size)
    read_layers = [0, 5, 11, 17]
    core_start, core_end = 18, 30
    write_attn_layers = [18, 20, 22, 24, 26, 28]
    steps = 15 if a.smoke else a.steps
    max_ans_tok = 192 if a.large_data else 64

    if a.large_data:
        arm_specs = [
            ("mlp_bus_d64_T3_large", "mlp", 3, dict(d_control=64, d_hidden=128), 2e-3),
            ("side_tf_2L_d128_T3_large", "side_tf", 3, dict(d_side=128, n_side_layers=2, n_heads=4, d_ff=256), 1.5e-3),
        ]
    else:
        arm_specs = [
            ("mlp_bus_d64_T3", "mlp", 3, dict(d_control=64, d_hidden=128), 2e-3),
            ("mlp_bus_d128_T3", "mlp", 3, dict(d_control=128, d_hidden=256), 2e-3),
            ("side_tf_2L_d128_T1", "side_tf", 1, dict(d_side=128, n_side_layers=2, n_heads=4, d_ff=256), 1.5e-3),
            ("side_tf_2L_d128_T3", "side_tf", 3, dict(d_side=128, n_side_layers=2, n_heads=4, d_ff=256), 1.5e-3),
        ]

    arms: dict[str, dict] = {}
    train_stats: dict[str, dict] = {}

    for arm_name, kind, T, kw, lr in arm_specs:
        ck = ckpt_dir / f"{arm_name}.json"
        if ck.exists():
            saved = json.loads(ck.read_text(encoding="utf-8"))
            arms[arm_name] = saved["metrics"]
            train_stats[arm_name] = saved["train"]
            print(f"[{arm_name}] loaded checkpoint", flush=True)
            continue

        if kind == "mlp":
            bus = ts.SplitDepthLoopedBus(
                d_model, read_layers, core_start, core_end, write_attn_layers, max_passes=4, **kw
            ).to(dev)
            w_cls = ts.SplitDepthLoopedWrapper
        else:
            bus = SideTransformerLoopedBus(
                d_model, read_layers, core_start, core_end, write_attn_layers, max_passes=4, **kw
            ).to(dev)
            w_cls = SideTransformerLoopedWrapper

        print(f"\n[{arm_name}] Training {bus.size_mb_fp16()} MB FP16 ({kind}, T={T}, {steps} steps, lr={lr}, max_ans={max_ans_tok})...", flush=True)
        tr = _train_arm(
            model, tok, bus, w_cls, T, train_pairs,
            steps=steps, bs=8, lr=lr, tag=arm_name, seed=45,
            max_ans_tok=max_ans_tok, cosine_lr=a.large_data, prose_kl=0.0,  # original unguarded sweep (MLP arms too)
        )
        train_stats[arm_name] = tr
        bus.loopres.reset_telemetry()
        with w_cls(model, bus, n_loops=T, grad_ckpt=False, record_stats=(T > 1)):
            m = ts._eval_with_speed(model, tok, splits, prose_texts, a.max_new, a.batch_size, gsm_max_new)
        if T > 1:
            m["coda_alpha_mean"] = bus.loopres.telemetry_summary().get("coda_alpha_mean", [])
        arms[arm_name] = m
        _atomic_json(ck, {"train": tr, "metrics": m})
        print(f"  [{arm_name}] {json.dumps(m)}", flush=True)

        del bus
        gc.collect()
        torch.cuda.empty_cache()

    out = {
        "base_model": a.base_model,
        "architecture": {
            "read_layers": read_layers,
            "loop_core": [core_start, core_end],
            "write_attn_layers": write_attn_layers,
            "coda_layers": [30, 35],
            "dag_acyclic_read_half_hydra": 1.0,
        },
        "vram_gb": vram_base,
        "train": train_stats,
        "arms": arms,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(out_path, out)
    print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
