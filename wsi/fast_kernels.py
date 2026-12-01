"""Unsloth / Liger-style Fast Training Kernels for HydraStream & HydraStream-2D.

Provides:
  1. `apply_liger_kernels(model)`: patches RMSNorm and SwiGLU MLP modules in-place with
     Triton kernels from `liger-kernel` when installed (safe no-op fallback on CPU).
  2. `chunked_linear_cross_entropy(...)`: Unsloth-style chunked linear cross-entropy that
     NEVER materializes the full `(B, T, V)` float32 logits tensor in VRAM, supporting
     both standard `lm_head(h)` and HydraStream's bounded `delta_logits(z_capped)`.
  3. `chunked_linear_logprobs(...)`: Unsloth-style chunked per-token `log p(y_t | x)` for
     GRPO without materializing `(B, T, V)` float32 logits.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def try_import_liger() -> dict[str, Any]:
    """Return available Liger Triton kernel modules (empty dict if not installed)."""
    out: dict[str, Any] = {}
    try:
        from liger_kernel.transformers import LigerRMSNorm, LigerSwiGLUMLP  # type: ignore

        out["LigerRMSNorm"] = LigerRMSNorm
        out["LigerSwiGLUMLP"] = LigerSwiGLUMLP
    except Exception:
        pass
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # type: ignore

        out["LigerFusedLinearCrossEntropyLoss"] = LigerFusedLinearCrossEntropyLoss
    except Exception:
        pass
    return out


def apply_liger_kernels(model: nn.Module) -> dict[str, int]:
    """Patch compatible RMSNorm modules in-place with Liger Triton RMSNorm (safe fallback)."""
    liger = try_import_liger()
    stats = {"rmsnorm_patched": 0, "liger_available": int(bool(liger))}
    if "LigerRMSNorm" not in liger or not torch.cuda.is_available():
        return stats

    LigerRMSNorm = liger["LigerRMSNorm"]

    def _replace(parent: nn.Module) -> None:
        for name, child in list(parent.named_children()):
            cname = type(child).__name__
            if "RMSNorm" in cname and hasattr(child, "weight") and not isinstance(child, LigerRMSNorm):
                eps = float(getattr(child, "variance_epsilon", getattr(child, "eps", 1e-6)))
                w = child.weight
                new_m = LigerRMSNorm(w.shape[0], eps=eps).to(device=w.device, dtype=w.dtype)
                with torch.no_grad():
                    new_m.weight.copy_(w.data)
                new_m.weight.requires_grad_(w.requires_grad)
                setattr(parent, name, new_m)
                stats["rmsnorm_patched"] += 1
            else:
                _replace(child)

    _replace(model)
    return stats


def chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    z_out_proj: nn.Linear | None = None,
    z_capped: torch.Tensor | None = None,
    logit_cap: float = 12.0,
    ignore_index: int = -100,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Memory-efficient Unsloth-style chunked linear cross-entropy.

    Computes exact CE on `(N, D)` hidden states against `lm_head_weight (V, D)` in
    `chunk_size`-token slices, optionally adding HydraStream's bounded `delta_logits`,
    without ever allocating the full `(N, V)` float32 logits tensor.
    """
    h_flat = hidden.reshape(-1, hidden.shape[-1])
    t_flat = targets.reshape(-1)
    z_flat = z_capped.reshape(-1, z_capped.shape[-1]) if z_capped is not None else None

    valid_mask = t_flat != ignore_index
    n_valid = valid_mask.sum()
    if int(n_valid.item()) == 0:
        return hidden.sum() * 0.0

    # Keep only valid tokens before chunking -> skips all prompt/pad tokens for free!
    h_val = h_flat[valid_mask]
    t_val = t_flat[valid_mask]
    z_val = z_flat[valid_mask] if z_flat is not None else None
    n_tok = h_val.shape[0]
    w_dtype = lm_head_weight.dtype

    total_loss = torch.zeros((), dtype=torch.float32, device=hidden.device)
    for i0 in range(0, n_tok, chunk_size):
        i1 = min(i0 + chunk_size, n_tok)
        hc = h_val[i0:i1]
        tc = t_val[i0:i1]
        lg = F.linear(hc.to(w_dtype), lm_head_weight).float()
        if z_out_proj is not None and z_val is not None:
            dh = z_out_proj(z_val[i0:i1]).to(w_dtype)
            dl = F.linear(dh, lm_head_weight).float()
            lg = lg + logit_cap * torch.tanh(dl / logit_cap)
        total_loss = total_loss + F.cross_entropy(lg, tc, reduction="sum")

    return total_loss / float(n_tok)


def chunked_linear_logprobs(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    z_out_proj: nn.Linear | None = None,
    z_capped: torch.Tensor | None = None,
    logit_cap: float = 12.0,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Unsloth-style chunked per-token `log p(target_ids | context)` for GRPO.

    Inputs:
      hidden: `(B, L, D)`
      target_ids: `(B, L)` (shifted internally to predict `target_ids[:, 1:]` from `hidden[:, :-1]`)
    Returns:
      `(B, L - 1)` float32 per-token log-probabilities without allocating `(B, L-1, V)`.
    """
    B, L, D = hidden.shape
    h_shift = hidden[:, :-1, :].reshape(-1, D)
    t_shift = target_ids[:, 1:].reshape(-1)
    z_shift = z_capped[:, :-1, :].reshape(-1, z_capped.shape[-1]) if z_capped is not None else None
    n_tok = h_shift.shape[0]
    w_dtype = lm_head_weight.dtype

    out_chunks: list[torch.Tensor] = []
    for i0 in range(0, n_tok, chunk_size):
        i1 = min(i0 + chunk_size, n_tok)
        hc = h_shift[i0:i1]
        tc = t_shift[i0:i1]
        lg = F.linear(hc.to(w_dtype), lm_head_weight).float()
        if z_out_proj is not None and z_shift is not None:
            dh = z_out_proj(z_shift[i0:i1]).to(w_dtype)
            dl = F.linear(dh, lm_head_weight).float()
            lg = lg + logit_cap * torch.tanh(dl / logit_cap)
        lp = F.log_softmax(lg, dim=-1).gather(-1, tc.unsqueeze(-1)).squeeze(-1)
        out_chunks.append(lp)

    return torch.cat(out_chunks, dim=0).view(B, L - 1)
