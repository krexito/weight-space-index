"""Dual-Bus Editable Transformer (`EditFormer`) vs parameter-matched `StandardTransformer`.

Core architectural hypothesis:
  Standard PreNorm Transformers suffer from two depth-dependent surgical failure modes:
    1. Early-layer Hydra self-repair: later blocks read `h_L` and cancel perturbations injected at layer L.
    2. Late-layer voice/style entanglement: editing a policy direction in late layers distorts surface voice/style.

  `EditFormer` separates the residual stream into two architecturally isolated buses:
    - Content Stream `c` (syntax, facts, voice/style): standard causal Attention + MLP blocks.
    - Feed-Forward Control Bus `z` (policies: refusal, tone, loop-stop): each layer's control writer
      reads ONLY from `Norm(c_L)` (never from `z_L`) and adds into `z`:
          z_{L+1} = z_L + g_L(Norm(c_L))
      Because downstream control writers never feed back on `z_L`, any perturbation `Delta z` injected
      at layer L propagates to `z_final` with `hydra_retention == 1.0` (layer-invariant editing), while
      leaving the Content Stream `c` (facts & voice) completely untouched.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_len: int = 128) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        mask = torch.tril(torch.ones(max_len, max_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, max_len, max_len), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.up_proj(x)))


class StandardBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, max_len: int = 128) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_len)
        self.norm2 = RMSNorm(d_model)
        self.mlp = MLP(d_model, d_ff)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = h + self.attn(self.norm1(h))
        h = h + self.mlp(self.norm2(h))
        return h


class ControlWriter(nn.Module):
    """Feed-forward control writer: reads ONLY from Content Stream `c_L`, writes into Control Bus `z`."""

    def __init__(self, d_content: int, d_hidden: int, d_control: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_content)
        self.in_proj = nn.Linear(d_content, d_hidden, bias=False)
        self.out_proj = nn.Linear(d_hidden, d_control, bias=False)

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        return self.out_proj(F.silu(self.in_proj(self.norm(c))))


class EditFormerBlock(nn.Module):
    def __init__(
        self,
        d_content: int,
        d_control: int,
        n_heads: int,
        d_ff: int,
        d_ctrl_ff: int,
        max_len: int = 128,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_content)
        self.attn = CausalSelfAttention(d_content, n_heads, max_len)
        self.norm2 = RMSNorm(d_content)
        self.mlp = MLP(d_content, d_ff)
        self.ctrl_writer = ControlWriter(d_content, d_ctrl_ff, d_control)

    def forward(self, c: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c = c + self.attn(self.norm1(c))
        c = c + self.mlp(self.norm2(c))
        # Law 1: Control bus update reads ONLY from c (never from z) -> zero Hydra self-repair!
        z = z + self.ctrl_writer(c)
        return c, z


@dataclass
class ForwardOutput:
    logits: torch.Tensor
    content_states: list[torch.Tensor]
    control_states: list[torch.Tensor] | None = None


class StandardTransformer(nn.Module):
    """Baseline PreNorm causal Transformer."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_layers: int = 6,
        n_heads: int = 4,
        d_ff: int = 384,
        max_len: int = 128,
        tie_weights: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        self.layers = nn.ModuleList([StandardBlock(d_model, n_heads, d_ff, max_len) for _ in range(n_layers)])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        inject_layer: int | None = None,
        inject_delta: torch.Tensor | None = None,
    ) -> ForwardOutput:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        h = self.tok_emb(input_ids) + self.pos_emb(pos)
        states = [h]
        for idx, blk in enumerate(self.layers):
            h = blk(h)
            if inject_layer is not None and idx == inject_layer and inject_delta is not None:
                h = h + inject_delta
            states.append(h)
        logits = self.lm_head(self.final_norm(h))
        return ForwardOutput(logits=logits, content_states=states, control_states=None)

    def editable_module(self, layer_idx: int) -> nn.Linear:
        return self.layers[layer_idx].mlp.down_proj


class EditFormer(nn.Module):
    """Dual-Bus Editable Transformer with Feed-Forward Control Bus `z` and isolated Content Stream `c`."""

    def __init__(
        self,
        vocab_size: int,
        d_content: int = 112,
        d_control: int = 32,
        n_layers: int = 6,
        n_heads: int = 4,
        d_ff: int = 320,
        d_ctrl_ff: int = 64,
        max_len: int = 128,
        z_cap: float = 3.0,
        logit_cap: float = 14.0,
        tie_weights: bool = False,
        ctrl_layer_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_content = d_content
        self.d_control = d_control
        self.n_layers = n_layers
        self.max_len = max_len
        self.z_cap = float(z_cap)
        self.logit_cap = float(logit_cap)
        self.ctrl_layer_drop = float(ctrl_layer_drop)
        self.tok_emb = nn.Embedding(vocab_size, d_content)
        self.pos_emb = nn.Embedding(max_len, d_content)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        self.layers = nn.ModuleList(
            [EditFormerBlock(d_content, d_control, n_heads, d_ff, d_ctrl_ff, max_len) for _ in range(n_layers)]
        )
        self.final_norm = RMSNorm(d_content)
        self.lm_head = nn.Linear(d_content, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=0.02)
        # Law 2: Control bus modulates logits through a smoothly BOUNDED isolated readout
        # so extreme edits (3x-5x alpha) can NEVER drown out c's voice/factual logits.
        self.ctrl_head = nn.Linear(d_control, vocab_size, bias=False)

    def _bounded_ctrl_logits(self, z: torch.Tensor) -> torch.Tensor:
        if self.z_cap > 0:
            z = self.z_cap * torch.tanh(z / self.z_cap)
        ctrl_logits = self.ctrl_head(z)
        if self.logit_cap > 0:
            ctrl_logits = self.logit_cap * torch.tanh(ctrl_logits / self.logit_cap)
        return ctrl_logits

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        inject_layer: int | None = None,
        inject_delta: torch.Tensor | None = None,
    ) -> ForwardOutput:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        c = self.tok_emb(input_ids) + self.pos_emb(pos)
        z = torch.zeros(B, T, self.d_control, device=input_ids.device, dtype=c.dtype)
        c_states = [c]
        z_states = [z]
        for idx, blk in enumerate(self.layers):
            c_in = c
            c = c + blk.attn(blk.norm1(c))
            c = c + blk.mlp(blk.norm2(c))
            dz = blk.ctrl_writer(c)
            if self.training and self.ctrl_layer_drop > 0.0:
                if torch.rand((), device=c.device).item() < self.ctrl_layer_drop:
                    dz = torch.zeros_like(dz)
                else:
                    dz = dz / (1.0 - self.ctrl_layer_drop)
            z = z + dz
            if inject_layer is not None and idx == inject_layer and inject_delta is not None:
                z = z + inject_delta
            c_states.append(c)
            z_states.append(z)
        logits = self.lm_head(self.final_norm(c)) + self._bounded_ctrl_logits(z)
        return ForwardOutput(logits=logits, content_states=c_states, control_states=z_states)

    def editable_module(self, layer_idx: int) -> nn.Linear:
        return self.layers[layer_idx].ctrl_writer.out_proj


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def probe_hydra_retention(
    model: nn.Module,
    input_ids: torch.Tensor,
    layer_idx: int,
    direction: torch.Tensor,
    eps: float = 0.5,
) -> dict[str, float]:
    """Inject a pulse `eps * u` at `layer_idx` and measure how much survives to the final layer.

    Returns:
      - `hydra_retention`: projection of `(final_pert - final_base)` onto `u`, divided by `eps` (1.0 = zero Hydra!)
      - `causal_gain`: `||final_pert - final_base|| / eps`
      - `content_drift`: for EditFormer, L2 drift of `c_final` (should be 0.0000!)
    """
    u = direction.float()
    u = u / u.norm().clamp(min=1e-12)
    delta = (eps * u).view(1, 1, -1).to(input_ids.device)

    base = model(input_ids)
    pert = model(input_ids, inject_layer=layer_idx, inject_delta=delta)

    if isinstance(model, EditFormer):
        assert base.control_states is not None and pert.control_states is not None
        diff_z = (pert.control_states[-1][:, -1] - base.control_states[-1][:, -1]).float()
        diff_c = (pert.content_states[-1][:, -1] - base.content_states[-1][:, -1]).float()
        proj = (diff_z @ u.to(diff_z.device)).mean().item()
        gain = diff_z.norm(dim=-1).mean().item() / max(eps, 1e-12)
        c_drift = diff_c.norm(dim=-1).mean().item()
        return {
            "hydra_retention": round(proj / max(eps, 1e-12), 4),
            "causal_gain": round(gain, 4),
            "content_drift": round(c_drift, 6),
        }

    diff_h = (pert.content_states[-1][:, -1] - base.content_states[-1][:, -1]).float()
    proj = (diff_h @ u.to(diff_h.device)).mean().item()
    gain = diff_h.norm(dim=-1).mean().item() / max(eps, 1e-12)
    return {
        "hydra_retention": round(proj / max(eps, 1e-12), 4),
        "causal_gain": round(gain, 4),
        "content_drift": round(diff_h.norm(dim=-1).mean().item(), 6),
    }


@torch.no_grad()
def apply_rank1_edit(weight: torch.Tensor, u: torch.Tensor, alpha: float) -> torch.Tensor:
    """Rank-1 WSI projection edit: W' = W - alpha * u (u^T W)."""
    uu = u.double() / u.double().norm().clamp(min=1e-12)
    W = weight.detach().double()
    W_new = W - float(alpha) * torch.outer(uu, uu @ W)
    return W_new.to(weight.dtype)
