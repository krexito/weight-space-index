"""EditFormer-inside-MLP on 18M TinyStories: Standard SwiGLU vs Nested (MatFormer) vs EditFormer (Zero-Init & Parallel Bus).

Compares 4 parameter-matched 18.01M SwiGLU Transformers (d_model=256, n_layers=6, n_heads=4, d_ff=768,
vocab=50,257 GPT-2, tied weights) trained for 1200 steps on identical TinyStories token batches:
  1. `standard_mlp`            : baseline SwiGLU MLP trained at 100%; pruned at eval to 75%/50% by energy
                                 (both without refit and with closed-form Ridge refit).
  2. `nested_mlp`              : MatFormer / Matryoshka 3-band SwiGLU optimizing `(L_50 + L_75 + L_100) / 3`.
  3. `editformer_mlp_zeroinit` : strict asymmetric dependency inside residual `h`, with zero-init `side1`/`side2`
                                 `down_proj` so step 0 starts at `L_100 == L_75 == L_50`.
  4. `parallel_editformer_mlp` : true EditFormer parallel-bus MLP (`core` updates `h` normally; `side1`/`side2`
                                 read `norm2(h).detach()` and write to a parallel bus added at the final state).

CPU smoke test::
    python scripts/experiment_editformer_mlp_toy.py --smoke
"""
from __future__ import annotations

import argparse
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wsi.editformer import RMSNorm, count_parameters  # noqa: E402


class FastCausalSelfAttention(nn.Module):
    """Causal self-attention backed by `F.scaled_dot_product_attention` (identical params to CausalSelfAttention)."""

    def __init__(self, d_model: int, n_heads: int, max_len: int = 128) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D))

MAX_LEN = 128


def _atomic_json(path: str | Path, obj: dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)
    return p


class SwiGLUMLP(nn.Module):
    """Standard 3-matrix SwiGLU MLP: down_proj(silu(gate_proj(x)) * up_proj(x))."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class BandedSwiGLUMLP(nn.Module):
    """3-band SwiGLU MLP (50% core, 25% side1, 25% side2) with exact parameter parity to SwiGLUMLP(d_model, d_ff)."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        *,
        include_side1: bool = True,
        include_side2: bool = True,
    ) -> None:
        super().__init__()
        assert d_ff % 4 == 0, f"d_ff={d_ff} must be divisible by 4 for 50/25/25 split"
        self.d_model = d_model
        self.d_ff = d_ff
        self.d_core = d_ff // 2
        self.d_side1 = d_ff // 4
        self.d_side2 = d_ff - self.d_core - self.d_side1
        self.core = SwiGLUMLP(d_model, self.d_core)
        self.side1 = SwiGLUMLP(d_model, self.d_side1) if include_side1 else None
        self.side2 = SwiGLUMLP(d_model, self.d_side2) if include_side2 else None

    def zero_init_sides(self) -> None:
        with torch.no_grad():
            if self.side1 is not None:
                self.side1.down_proj.weight.zero_()
            if self.side2 is not None:
                self.side2.down_proj.weight.zero_()

    def forward(
        self,
        x: torch.Tensor,
        *,
        width: str = "100",
        detach_prev: bool = False,
        detach_x_side: bool = False,
    ) -> torch.Tensor:
        y = self.core(x)
        if width == "50" or self.side1 is None:
            return y
        x_side = x.detach() if detach_x_side else x
        y = (y.detach() if detach_prev else y) + self.side1(x_side)
        if width == "75" or self.side2 is None:
            return y
        if width != "100":
            raise ValueError(f"Unknown width: {width}")
        return (y.detach() if detach_prev else y) + self.side2(x_side)

    def to_sliced_swiglu(self, width: str = "100") -> SwiGLUMLP:
        """Materialize a single fused smaller SwiGLUMLP by concatenating active band matrices."""
        bands = [self.core]
        if width in ("75", "100") and self.side1 is not None:
            bands.append(self.side1)
        if width == "100" and self.side2 is not None:
            bands.append(self.side2)
        if width not in ("50", "75", "100"):
            raise ValueError(f"Unknown width: {width}")
        d_sub = sum(b.d_ff for b in bands)
        out = SwiGLUMLP(self.d_model, d_sub)
        with torch.no_grad():
            out.gate_proj.weight.copy_(torch.cat([b.gate_proj.weight for b in bands], dim=0))
            out.up_proj.weight.copy_(torch.cat([b.up_proj.weight for b in bands], dim=0))
            out.down_proj.weight.copy_(torch.cat([b.down_proj.weight for b in bands], dim=1))
        return out


class SwiGLUBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        max_len: int,
        *,
        banded: bool,
        include_side1: bool = True,
        include_side2: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = FastCausalSelfAttention(d_model, n_heads, max_len)
        self.norm2 = RMSNorm(d_model)
        self.mlp: SwiGLUMLP | BandedSwiGLUMLP = (
            BandedSwiGLUMLP(d_model, d_ff, include_side1=include_side1, include_side2=include_side2)
            if banded
            else SwiGLUMLP(d_model, d_ff)
        )

    def forward(
        self,
        h: torch.Tensor,
        *,
        width: str = "100",
        detach_prev: bool = False,
        detach_x_side: bool = False,
    ) -> torch.Tensor:
        h = h + self.attn(self.norm1(h))
        if isinstance(self.mlp, BandedSwiGLUMLP):
            h = h + self.mlp(self.norm2(h), width=width, detach_prev=detach_prev, detach_x_side=detach_x_side)
        else:
            h = h + self.mlp(self.norm2(h))
        return h


class SwiGLUTransformer(nn.Module):
    """Parameter-matched 18M causal Transformer with SwiGLU, 3-band SwiGLU, or Parallel-Bus 3-band MLPs."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_layers: int = 6,
        n_heads: int = 4,
        d_ff: int = 768,
        max_len: int = MAX_LEN,
        *,
        banded: bool = False,
        parallel_bus: bool = False,
        include_side1: bool = True,
        include_side2: bool = True,
        tie_weights: bool = True,
    ) -> None:
        super().__init__()
        if parallel_bus:
            assert banded, "parallel_bus=True requires banded=True"
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.max_len = max_len
        self.banded = banded
        self.parallel_bus = parallel_bus
        self.include_side1 = include_side1
        self.include_side2 = include_side2
        self.tie_weights = tie_weights

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

        self.layers = nn.ModuleList(
            [
                SwiGLUBlock(
                    d_model,
                    n_heads,
                    d_ff,
                    max_len,
                    banded=banded,
                    include_side1=include_side1,
                    include_side2=include_side2,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=0.02)

    def zero_init_sides(self) -> None:
        if not self.banded:
            return
        for blk in self.layers:
            assert isinstance(blk.mlp, BandedSwiGLUMLP)
            blk.mlp.zero_init_sides()

    def forward_parallel_all(
        self,
        input_ids: torch.Tensor,
        *,
        detach_core: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single core+attention pass + parallel side1/side2 bus readouts -> (logits_50, logits_75, logits_100)."""
        _, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        h = self.tok_emb(input_ids) + self.pos_emb(pos)
        xs: list[torch.Tensor] = []
        for blk in self.layers:
            assert isinstance(blk.mlp, BandedSwiGLUMLP)
            h = h + blk.attn(blk.norm1(h))
            xn = blk.norm2(h)
            xs.append(xn.detach() if detach_core else xn)
            h = h + blk.mlp.core(xn)
        logits_50 = self.lm_head(self.final_norm(h))

        h_base = h.detach() if detach_core else h
        z1 = torch.zeros_like(h_base)
        for blk, xn in zip(self.layers, xs):
            assert isinstance(blk.mlp, BandedSwiGLUMLP)
            if blk.mlp.side1 is not None:
                z1 = z1 + blk.mlp.side1(xn)
        logits_75 = self.lm_head(self.final_norm(h_base + z1))

        z2 = torch.zeros_like(h_base)
        for blk, xn in zip(self.layers, xs):
            assert isinstance(blk.mlp, BandedSwiGLUMLP)
            if blk.mlp.side2 is not None:
                z2 = z2 + blk.mlp.side2(xn)
        z1_base = z1.detach() if detach_core else z1
        logits_100 = self.lm_head(self.final_norm(h_base + z1_base + z2))
        return logits_50, logits_75, logits_100

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        width: str = "100",
        detach_prev: bool = False,
        detach_x_side: bool = False,
    ) -> torch.Tensor:
        _, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        h = self.tok_emb(input_ids) + self.pos_emb(pos)
        if self.parallel_bus:
            z = None
            for blk in self.layers:
                assert isinstance(blk.mlp, BandedSwiGLUMLP)
                h = h + blk.attn(blk.norm1(h))
                xn = blk.norm2(h)
                h = h + blk.mlp.core(xn)
                if width in ("75", "100") and blk.mlp.side1 is not None:
                    x_side = xn.detach() if detach_x_side else xn
                    dz1 = blk.mlp.side1(x_side)
                    z = dz1 if z is None else (z + dz1)
                if width == "100" and blk.mlp.side2 is not None:
                    x_side = xn.detach() if detach_x_side else xn
                    z = z + blk.mlp.side2(x_side) if z is not None else blk.mlp.side2(x_side)
            if z is not None:
                h = (h.detach() if detach_prev else h) + z
            return self.lm_head(self.final_norm(h))

        for blk in self.layers:
            h = blk(h, width=width, detach_prev=detach_prev, detach_x_side=detach_x_side)
        return self.lm_head(self.final_norm(h))

    def backbone_and_core_params(self) -> list[nn.Parameter]:
        side_ids = {id(p) for p in self.side1_params() + self.side2_params()}
        return [p for p in self.parameters() if id(p) not in side_ids]

    def side1_params(self) -> list[nn.Parameter]:
        if not self.banded:
            return []
        return [p for blk in self.layers if blk.mlp.side1 is not None for p in blk.mlp.side1.parameters()]  # type: ignore[union-attr]

    def side2_params(self) -> list[nn.Parameter]:
        if not self.banded:
            return []
        return [p for blk in self.layers if blk.mlp.side2 is not None for p in blk.mlp.side2.parameters()]  # type: ignore[union-attr]

    def export_sliced(
        self,
        *,
        width: str = "100",
        keep_indices_per_layer: list[torch.Tensor] | None = None,
        refit_down_per_layer: list[torch.Tensor] | None = None,
    ) -> "SwiGLUTransformer":
        """Build an actually smaller physical SwiGLUTransformer with unused bands/neurons removed."""
        dev = next(self.parameters()).device
        dt = next(self.parameters()).dtype

        if self.parallel_bus and width in ("75", "100"):
            sliced = SwiGLUTransformer(
                self.vocab_size,
                d_model=self.d_model,
                n_layers=self.n_layers,
                n_heads=self.n_heads,
                d_ff=self.d_ff,
                max_len=self.max_len,
                banded=True,
                parallel_bus=True,
                include_side1=True,
                include_side2=(width == "100"),
                tie_weights=self.tie_weights,
            ).to(device=dev, dtype=dt)
            with torch.no_grad():
                sliced.tok_emb.weight.copy_(self.tok_emb.weight)
                sliced.pos_emb.weight.copy_(self.pos_emb.weight)
                sliced.final_norm.weight.copy_(self.final_norm.weight)
                if not self.tie_weights:
                    sliced.lm_head.weight.copy_(self.lm_head.weight)
                for src_blk, dst_blk in zip(self.layers, sliced.layers):
                    dst_blk.norm1.weight.copy_(src_blk.norm1.weight)
                    dst_blk.attn.qkv.weight.copy_(src_blk.attn.qkv.weight)
                    dst_blk.attn.o_proj.weight.copy_(src_blk.attn.o_proj.weight)
                    dst_blk.norm2.weight.copy_(src_blk.norm2.weight)
                    assert isinstance(src_blk.mlp, BandedSwiGLUMLP) and isinstance(dst_blk.mlp, BandedSwiGLUMLP)
                    dst_blk.mlp.core.load_state_dict(src_blk.mlp.core.state_dict())
                    if dst_blk.mlp.side1 is not None and src_blk.mlp.side1 is not None:
                        dst_blk.mlp.side1.load_state_dict(src_blk.mlp.side1.state_dict())
                    if dst_blk.mlp.side2 is not None and src_blk.mlp.side2 is not None:
                        dst_blk.mlp.side2.load_state_dict(src_blk.mlp.side2.state_dict())
            sliced.eval()
            return sliced

        if self.banded:
            sub_ff = {"50": self.d_ff // 2, "75": (3 * self.d_ff) // 4, "100": self.d_ff}[width]
        elif keep_indices_per_layer is not None:
            sub_ff = int(keep_indices_per_layer[0].numel())
        else:
            sub_ff = self.d_ff

        sliced = SwiGLUTransformer(
            self.vocab_size,
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            d_ff=sub_ff,
            max_len=self.max_len,
            banded=False,
            tie_weights=self.tie_weights,
        ).to(device=dev, dtype=dt)

        with torch.no_grad():
            sliced.tok_emb.weight.copy_(self.tok_emb.weight)
            sliced.pos_emb.weight.copy_(self.pos_emb.weight)
            sliced.final_norm.weight.copy_(self.final_norm.weight)
            if not self.tie_weights:
                sliced.lm_head.weight.copy_(self.lm_head.weight)

            for i, (src_blk, dst_blk) in enumerate(zip(self.layers, sliced.layers)):
                dst_blk.norm1.weight.copy_(src_blk.norm1.weight)
                dst_blk.attn.qkv.weight.copy_(src_blk.attn.qkv.weight)
                dst_blk.attn.o_proj.weight.copy_(src_blk.attn.o_proj.weight)
                dst_blk.norm2.weight.copy_(src_blk.norm2.weight)
                if isinstance(src_blk.mlp, BandedSwiGLUMLP):
                    sub_mlp = src_blk.mlp.to_sliced_swiglu(width=width).to(device=dev, dtype=dt)
                    dst_blk.mlp.gate_proj.weight.copy_(sub_mlp.gate_proj.weight)
                    dst_blk.mlp.up_proj.weight.copy_(sub_mlp.up_proj.weight)
                    dst_blk.mlp.down_proj.weight.copy_(sub_mlp.down_proj.weight)
                else:
                    assert isinstance(src_blk.mlp, SwiGLUMLP)
                    if keep_indices_per_layer is None:
                        dst_blk.mlp.gate_proj.weight.copy_(src_blk.mlp.gate_proj.weight)
                        dst_blk.mlp.up_proj.weight.copy_(src_blk.mlp.up_proj.weight)
                        dst_blk.mlp.down_proj.weight.copy_(src_blk.mlp.down_proj.weight)
                    else:
                        idx = keep_indices_per_layer[i].to(device=dev, dtype=torch.long)
                        dst_blk.mlp.gate_proj.weight.copy_(src_blk.mlp.gate_proj.weight[idx])
                        dst_blk.mlp.up_proj.weight.copy_(src_blk.mlp.up_proj.weight[idx])
                        if refit_down_per_layer is not None:
                            dst_blk.mlp.down_proj.weight.copy_(refit_down_per_layer[i].to(device=dev, dtype=dt))
                        else:
                            dst_blk.mlp.down_proj.weight.copy_(src_blk.mlp.down_proj.weight[:, idx])
        sliced.eval()
        return sliced


def _copy_master_init(src_banded: SwiGLUTransformer, dst: SwiGLUTransformer) -> None:
    """Copy exact initial weights from a BandedSwiGLUMLP master model into a Standard or Banded clone."""
    with torch.no_grad():
        dst.tok_emb.weight.copy_(src_banded.tok_emb.weight)
        dst.pos_emb.weight.copy_(src_banded.pos_emb.weight)
        dst.final_norm.weight.copy_(src_banded.final_norm.weight)
        if not dst.tie_weights:
            dst.lm_head.weight.copy_(src_banded.lm_head.weight)
        for s_blk, d_blk in zip(src_banded.layers, dst.layers):
            d_blk.norm1.weight.copy_(s_blk.norm1.weight)
            d_blk.attn.qkv.weight.copy_(s_blk.attn.qkv.weight)
            d_blk.attn.o_proj.weight.copy_(s_blk.attn.o_proj.weight)
            d_blk.norm2.weight.copy_(s_blk.norm2.weight)
            if isinstance(d_blk.mlp, BandedSwiGLUMLP):
                d_blk.mlp.load_state_dict(s_blk.mlp.state_dict())
            else:
                fused = s_blk.mlp.to_sliced_swiglu(width="100")  # type: ignore[union-attr]
                d_blk.mlp.load_state_dict(fused.state_dict())


def _mlp_param_count(model: SwiGLUTransformer) -> int:
    return sum(p.numel() for blk in model.layers for p in blk.mlp.parameters())


def _pack_sequences(seqs: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-pack token sequences once on CPU for single-transfer GPU batch slicing."""
    n = len(seqs)
    max_seq = max(len(s) for s in seqs)
    ids = torch.full((n, max_seq), pad_id, dtype=torch.long)
    mask = torch.zeros((n, max_seq - 1), dtype=torch.bool)
    lengths = torch.empty(n, dtype=torch.long)
    for j, seq in enumerate(seqs):
        ln = len(seq)
        ids[j, :ln] = torch.tensor(seq, dtype=torch.long)
        mask[j, : ln - 1] = True
        lengths[j] = ln
    return ids, mask, lengths


def _collate_batch(seqs: list[list[int]], pad_id: int, dev: str) -> tuple[torch.Tensor, torch.Tensor]:
    L = max(len(s) for s in seqs)
    x = torch.full((len(seqs), L), pad_id, dtype=torch.long, device=dev)
    mask = torch.zeros((len(seqs), L - 1), dtype=torch.bool, device=dev)
    for j, seq in enumerate(seqs):
        x[j, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
        mask[j, : len(seq) - 1] = True
    return x, mask


def _ce_loss(logits: torch.Tensor, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits[mask].float(), x[:, 1:][mask])


def _train_arm(
    arm_name: str,
    model: SwiGLUTransformer,
    train_seqs: list[list[int]],
    batch_schedule: list[list[int]],
    *,
    lr: float,
    pad_id: int,
    dev: str,
    packed_train: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, Any]:
    amp_dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    use_amp = dev == "cuda"
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    ids_all, mask_all, lens_all = packed_train if packed_train is not None else _pack_sequences(train_seqs, pad_id)
    if dev == "cuda":
        ids_all = ids_all.pin_memory()
        mask_all = mask_all.pin_memory()

    all_params = list(model.parameters())
    opt = torch.optim.AdamW(all_params, lr=lr, weight_decay=0.01)

    is_ef_banded = arm_name in ("editformer_mlp", "editformer_mlp_zeroinit", "parallel_editformer_mlp")
    core_and_bb = model.backbone_and_core_params() if is_ef_banded else []
    s1_params = model.side1_params() if is_ef_banded else []
    s2_params = model.side2_params() if is_ef_banded else []

    model.train()
    steps = len(batch_schedule)
    hist_50: list[float] = []
    hist_75: list[float] = []
    hist_100: list[float] = []
    total_tok = 0
    t0 = time.perf_counter()

    for step, idxs in enumerate(batch_schedule, start=1):
        idx_t = torch.tensor(idxs, dtype=torch.long)
        L = int(lens_all[idx_t].max().item())
        x = ids_all[idx_t, :L].to(dev, non_blocking=True)
        mask = mask_all[idx_t, : L - 1].to(dev, non_blocking=True)
        inp = x[:, :-1]
        total_tok += int(mask.sum().item())
        opt.zero_grad(set_to_none=True)

        if arm_name == "standard_mlp":
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                l100 = _ce_loss(model(inp), x, mask)
            scaler.scale(l100).backward()
            hist_100.append(float(l100.item()))

        elif arm_name == "nested_mlp":
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                l50 = _ce_loss(model(inp, width="50", detach_prev=False, detach_x_side=False), x, mask)
                l75 = _ce_loss(model(inp, width="75", detach_prev=False, detach_x_side=False), x, mask)
                l100 = _ce_loss(model(inp, width="100", detach_prev=False, detach_x_side=False), x, mask)
                loss = (l50 + l75 + l100) / 3.0
            scaler.scale(loss).backward()
            hist_50.append(float(l50.item()))
            hist_75.append(float(l75.item()))
            hist_100.append(float(l100.item()))

        elif arm_name in ("editformer_mlp", "editformer_mlp_zeroinit"):
            # Pass 1: L_50 updates ONLY backbone + core MLP band
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                l50 = _ce_loss(model(inp, width="50"), x, mask)
            g_core = torch.autograd.grad(scaler.scale(l50), core_and_bb, allow_unused=False)

            # Pass 2: L_75 updates ONLY side1 (zero gradient leak to backbone, core, or side2)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                l75 = _ce_loss(model(inp, width="75", detach_prev=True, detach_x_side=True), x, mask)
            g_s1 = torch.autograd.grad(scaler.scale(l75), s1_params, allow_unused=False)

            # Pass 3: L_100 updates ONLY side2 (zero gradient leak to backbone, core, or side1)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                l100 = _ce_loss(model(inp, width="100", detach_prev=True, detach_x_side=True), x, mask)
            g_s2 = torch.autograd.grad(scaler.scale(l100), s2_params, allow_unused=False)

            for p, g in zip(core_and_bb, g_core):
                p.grad = g
            for p, g in zip(s1_params, g_s1):
                p.grad = g
            for p, g in zip(s2_params, g_s2):
                p.grad = g

            hist_50.append(float(l50.item()))
            hist_75.append(float(l75.item()))
            hist_100.append(float(l100.item()))

        elif arm_name == "parallel_editformer_mlp":
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits_50, logits_75, logits_100 = model.forward_parallel_all(inp, detach_core=True)
                l50 = _ce_loss(logits_50, x, mask)
                l75 = _ce_loss(logits_75, x, mask)
                l100 = _ce_loss(logits_100, x, mask)
            # Single graph retain_graph for the shared xs detached boundary -> fast + zero cross-leak
            g_s2 = torch.autograd.grad(scaler.scale(l100), s2_params, retain_graph=True, allow_unused=False)
            g_s1 = torch.autograd.grad(scaler.scale(l75), s1_params, retain_graph=True, allow_unused=False)
            g_core = torch.autograd.grad(scaler.scale(l50), core_and_bb, allow_unused=False)

            for p, g in zip(core_and_bb, g_core):
                p.grad = g
            for p, g in zip(s1_params, g_s1):
                p.grad = g
            for p, g in zip(s2_params, g_s2):
                p.grad = g

            hist_50.append(float(l50.item()))
            hist_75.append(float(l75.item()))
            hist_100.append(float(l100.item()))
        else:
            raise ValueError(f"Unknown arm: {arm_name}")

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        scaler.step(opt)
        scaler.update()

        if step % max(steps // 4, 1) == 0 or step == steps:
            dt = max(time.perf_counter() - t0, 1e-6)
            tail = min(20, len(hist_100))
            msg = f"  [{arm_name:23s}] step {step:4d}/{steps} L100={np.mean(hist_100[-tail:]):.4f}"
            if hist_50:
                msg += f" L75={np.mean(hist_75[-tail:]):.4f} L50={np.mean(hist_50[-tail:]):.4f}"
            msg += f" ({total_tok / dt:,.0f} tok/s)"
            print(msg, flush=True)

    model.eval()
    return {
        "train_s": round(time.perf_counter() - t0, 2),
        "amp_dtype": str(amp_dtype) if use_amp else "float32",
        "final_loss_100": round(float(np.mean(hist_100[-20:])), 4),
        "final_loss_75": round(float(np.mean(hist_75[-20:])), 4) if hist_75 else None,
        "final_loss_50": round(float(np.mean(hist_50[-20:])), 4) if hist_50 else None,
    }


@torch.no_grad()
def _eval_val_ppl(model: SwiGLUTransformer, val_seqs: list[list[int]], pad_id: int, dev: str, bs: int = 32) -> float:
    amp_dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    use_amp = dev == "cuda"
    total_nll = 0.0
    total_tok = 0
    model.eval()
    for s in range(0, len(val_seqs), bs):
        batch = val_seqs[s : s + bs]
        x, mask = _collate_batch(batch, pad_id, dev)
        n_tok = int(mask.sum().item())
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(x[:, :-1])
            loss = F.cross_entropy(logits[mask].float(), x[:, 1:][mask], reduction="sum")
        total_nll += float(loss.item())
        total_tok += n_tok
    return round(float(math.exp(min(total_nll / max(1, total_tok), 20.0))), 4)


@torch.no_grad()
def _prune_standard_by_energy_and_ridge(
    model: SwiGLUTransformer,
    calib_seqs: list[list[int]],
    keep_counts: list[int],
    pad_id: int,
    dev: str,
    *,
    bs: int = 64,
    ridge_lam_rel: float = 1e-2,
) -> dict[int, tuple[list[torch.Tensor], list[torch.Tensor]]]:
    """Compute top-k neurons per layer by activation energy on calib batches + closed-form Ridge refit for down_proj."""
    n_layers = model.n_layers
    d_ff = model.d_ff
    d_model = model.d_model
    model.eval()

    # Pass A: measure per-neuron activation energy E_j = mean(act_j^2) * ||down[:, j]||_2^2
    energy_sum = [torch.zeros(d_ff, dtype=torch.float64, device=dev) for _ in range(n_layers)]
    tok_count = 0
    for s in range(0, len(calib_seqs), bs):
        batch = calib_seqs[s : s + bs]
        x, mask = _collate_batch(batch, pad_id, dev)
        inp = x[:, :-1]
        flat_mask = mask.reshape(-1)
        pos = torch.arange(inp.shape[1], device=dev).unsqueeze(0)
        h = model.tok_emb(inp) + model.pos_emb(pos)
        for li, blk in enumerate(model.layers):
            h = h + blk.attn(blk.norm1(h))
            hn = blk.norm2(h)
            mlp = blk.mlp
            assert isinstance(mlp, SwiGLUMLP)
            act = (F.silu(mlp.gate_proj(hn)) * mlp.up_proj(hn)).float()
            act_valid = act.reshape(-1, d_ff)[flat_mask]
            energy_sum[li] += act_valid.double().pow(2).sum(dim=0)
            h = h + mlp.down_proj(act.to(h.dtype))
        tok_count += int(flat_mask.sum().item())

    keep_map: dict[int, list[torch.Tensor]] = {}
    xtx_map: dict[int, list[torch.Tensor]] = {}
    xty_map: dict[int, list[torch.Tensor]] = {}
    for k in keep_counts:
        keep_map[k] = []
        xtx_map[k] = [torch.zeros((k, k), dtype=torch.float64) for _ in range(n_layers)]
        xty_map[k] = [torch.zeros((k, d_model), dtype=torch.float64) for _ in range(n_layers)]
        for li, blk in enumerate(model.layers):
            col_sq = blk.mlp.down_proj.weight.detach().float().pow(2).sum(dim=0).double()  # type: ignore[union-attr]
            score = (energy_sum[li] / max(1, tok_count)) * col_sq
            _, topk = torch.topk(score, k=k)
            idx, _ = torch.sort(topk)
            keep_map[k].append(idx.cpu())

    # Pass B: accumulate A^T A and A^T Y_full for Ridge refit on kept activations
    for s in range(0, len(calib_seqs), bs):
        batch = calib_seqs[s : s + bs]
        x, mask = _collate_batch(batch, pad_id, dev)
        inp = x[:, :-1]
        flat_mask = mask.reshape(-1)
        pos = torch.arange(inp.shape[1], device=dev).unsqueeze(0)
        h = model.tok_emb(inp) + model.pos_emb(pos)
        for li, blk in enumerate(model.layers):
            h = h + blk.attn(blk.norm1(h))
            hn = blk.norm2(h)
            mlp = blk.mlp
            assert isinstance(mlp, SwiGLUMLP)
            act = (F.silu(mlp.gate_proj(hn)) * mlp.up_proj(hn))
            y_full = mlp.down_proj(act)
            act_v = act.reshape(-1, d_ff)[flat_mask].double()
            y_v = y_full.reshape(-1, d_model)[flat_mask].double()
            for k in keep_counts:
                idx = keep_map[k][li].to(dev)
                a_sub = act_v[:, idx]
                xtx_map[k][li] += (a_sub.T @ a_sub).cpu()
                xty_map[k][li] += (a_sub.T @ y_v).cpu()
            h = h + y_full

    out: dict[int, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
    for k in keep_counts:
        refits: list[torch.Tensor] = []
        for li in range(n_layers):
            xtx = xtx_map[k][li]
            xty = xty_map[k][li]
            mean_diag = max(float(torch.diagonal(xtx).mean().item()), 1e-8)
            lam = ridge_lam_rel * mean_diag
            w_t = torch.linalg.solve(xtx + lam * torch.eye(k, dtype=torch.float64), xty)
            refits.append(w_t.T.contiguous())
        out[k] = (keep_map[k], refits)
    return out


@torch.no_grad()
def _bench_throughput(
    model: SwiGLUTransformer,
    dev: str,
    vocab_size: int,
    *,
    bs: int = 64,
    seq_len: int = MAX_LEN,
    warmup: int = 10,
    iters: int = 50,
) -> float:
    amp_dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    use_amp = dev == "cuda"
    model.eval()
    x = torch.randint(0, vocab_size, (bs, seq_len), device=dev)
    for _ in range(warmup):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            _ = model(x)
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            _ = model(x)
    if dev == "cuda":
        torch.cuda.synchronize()
    dt = max(time.perf_counter() - t0, 1e-9)
    return round(float(iters * bs * seq_len / dt), 1)


def _load_tinystories_splits(
    n_stories: int = 50000,
    val_stories: int = 1000,
    max_len: int = MAX_LEN,
) -> tuple[list[list[int]], list[list[int]], int]:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    pad_id = int(tok.eos_token_id)
    ds = load_dataset("roneneldan/TinyStories", split=f"train[:{n_stories}]")
    stories = [str(x["text"]).strip() for x in ds if len(str(x["text"]).strip()) > 80]
    train_raw = stories[:-val_stories]
    val_raw = stories[-val_stories:]

    def _encode_batched(texts: list[str], min_len: int) -> list[list[int]]:
        out: list[list[int]] = []
        for s in range(0, len(texts), 4096):
            enc = tok(texts[s : s + 4096], truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"]
            out.extend([ids for ids in enc if len(ids) >= min_len])
        return out

    return _encode_batched(train_raw, 24), _encode_batched(val_raw, 32), pad_id


def run_smoke() -> dict[str, Any]:
    """Verify exact param parity, step-0 zero-init identity, zero gradient leakage, and sliced equivalence."""
    torch.manual_seed(0)
    vocab_size, d_model, n_layers, n_heads, d_ff = 256, 32, 2, 2, 64
    master = SwiGLUTransformer(vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff, max_len=32, banded=True)
    m_std = SwiGLUTransformer(vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff, max_len=32, banded=False)
    m_nest = SwiGLUTransformer(vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff, max_len=32, banded=True)
    m_efz = SwiGLUTransformer(vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff, max_len=32, banded=True)
    m_par = SwiGLUTransformer(vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff, max_len=32, banded=True, parallel_bus=True)
    for m in (m_std, m_nest, m_efz, m_par):
        _copy_master_init(master, m)
    m_efz.zero_init_sides()
    m_par.zero_init_sides()

    p_counts = [count_parameters(m) for m in (m_std, m_nest, m_efz, m_par)]
    assert len(set(p_counts)) == 1, f"param mismatch: {p_counts}"

    x_probe = torch.randint(0, vocab_size, (4, 16))
    with torch.no_grad():
        d_init = float((m_std(x_probe) - m_nest(x_probe, width="100")).abs().max().item())
        assert float((m_efz(x_probe, width="100") - m_efz(x_probe, width="50")).abs().max().item()) == 0.0
        lp50, lp75, lp100 = m_par.forward_parallel_all(x_probe, detach_core=True)
        assert float((lp100 - lp50).abs().max().item()) == 0.0
        assert float((lp75 - lp50).abs().max().item()) == 0.0
    assert d_init < 1e-5, f"init logits mismatch: {d_init}"

    # Verify exact gradient isolation in both editformer_mlp_zeroinit and parallel_editformer_mlp
    core_bb = m_efz.backbone_and_core_params()
    s1, s2 = m_efz.side1_params(), m_efz.side2_params()
    inp, tgt = x_probe[:, :-1], x_probe[:, 1:]
    l50 = F.cross_entropy(m_efz(inp, width="50").reshape(-1, vocab_size), tgt.reshape(-1))
    assert all(g is None for g in torch.autograd.grad(l50, s1 + s2, allow_unused=True))
    l75 = F.cross_entropy(m_efz(inp, width="75", detach_prev=True, detach_x_side=True).reshape(-1, vocab_size), tgt.reshape(-1))
    assert all(g is None for g in torch.autograd.grad(l75, s2, allow_unused=True))

    # Note: lm_head shares weight tensor with tok_emb when tie_weights=True, so exclude tok_emb from input-stream check
    par_stream_core = [m_par.pos_emb.weight] + [
        p for blk in m_par.layers for p in (
            list(blk.norm1.parameters()) + list(blk.attn.parameters()) + list(blk.norm2.parameters()) + list(blk.mlp.core.parameters())
        )
    ]
    par_s1, par_s2 = m_par.side1_params(), m_par.side2_params()
    pl50, pl75, pl100 = m_par.forward_parallel_all(inp, detach_core=True)
    ce75 = F.cross_entropy(pl75.reshape(-1, vocab_size), tgt.reshape(-1))
    ce100 = F.cross_entropy(pl100.reshape(-1, vocab_size), tgt.reshape(-1))
    assert all(g is None for g in torch.autograd.grad(ce75, par_stream_core + par_s2, allow_unused=True, retain_graph=True)), "parallel L_75 leaked!"
    assert all(g is None for g in torch.autograd.grad(ce100, par_stream_core + par_s1, allow_unused=True)), "parallel L_100 leaked!"

    # Verify physical sliced equivalence at 50%, 75%, 100%
    slice_diffs: dict[str, dict[str, float]] = {"editformer_mlp_zeroinit": {}, "parallel_editformer_mlp": {}}
    for w in ("100", "75", "50"):
        sl_efz = m_efz.export_sliced(width=w)
        sl_par = m_par.export_sliced(width=w)
        with torch.no_grad():
            d_e = float((m_efz(x_probe, width=w) - sl_efz(x_probe)).abs().max().item())
            d_p = float((m_par(x_probe, width=w) - sl_par(x_probe)).abs().max().item())
        assert d_e < 1e-4 and d_p < 1e-4, f"slice mismatch at {w}%: {d_e}, {d_p}"
        slice_diffs["editformer_mlp_zeroinit"][w] = round(d_e, 7)
        slice_diffs["parallel_editformer_mlp"][w] = round(d_p, 7)

    # Tiny 3-step training on synthetic seqs across all 4 arms
    rng = random.Random(0)
    seqs = [[rng.randrange(vocab_size) for _ in range(20)] for _ in range(24)]
    sched = [[rng.randrange(len(seqs)) for _ in range(4)] for _ in range(3)]
    _train_arm("standard_mlp", m_std, seqs, sched, lr=1e-3, pad_id=0, dev="cpu")
    _train_arm("nested_mlp", m_nest, seqs, sched, lr=1e-3, pad_id=0, dev="cpu")
    _train_arm("editformer_mlp_zeroinit", m_efz, seqs, sched, lr=1e-3, pad_id=0, dev="cpu")
    _train_arm("parallel_editformer_mlp", m_par, seqs, sched, lr=1e-3, pad_id=0, dev="cpu")

    # Verify trained parallel slice equivalence as well (non-zero sides!)
    for w in ("100", "75", "50"):
        sl_par = m_par.export_sliced(width=w)
        with torch.no_grad():
            assert float((m_par(x_probe, width=w) - sl_par(x_probe)).abs().max().item()) < 1e-4

    pruned = _prune_standard_by_energy_and_ridge(m_std, seqs[:8], [32, 48], pad_id=0, dev="cpu", bs=4)
    return {
        "mode": "smoke",
        "params": p_counts[0],
        "init_max_diff": round(d_init, 7),
        "grad_isolation": "exact_zero_leak",
        "slice_max_diff": slice_diffs,
        "tiny_std_50_ridge_ppl": _eval_val_ppl(m_std.export_sliced(keep_indices_per_layer=pruned[32][0], refit_down_per_layer=pruned[32][1]), seqs[:8], 0, "cpu", bs=4),
        "tiny_par_50_ppl": _eval_val_ppl(m_par.export_sliced(width="50"), seqs[:8], 0, "cpu", bs=4),
        "passed": True,
    }


def run_real(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    train_seqs, val_seqs, pad_id = _load_tinystories_splits(
        n_stories=args.n_stories, val_stories=args.val_stories, max_len=MAX_LEN
    )
    vocab_size = 50257
    print(f"[data] dev={dev} train_seqs={len(train_seqs)} val_seqs={len(val_seqs)} steps={args.steps} bs={args.batch_size}", flush=True)

    batch_schedule = [[rng.randrange(len(train_seqs)) for _ in range(args.batch_size)] for _ in range(args.steps)]
    packed_train = _pack_sequences(train_seqs, pad_id)
    calib_seqs = train_seqs[:1024]
    selected_arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    torch.manual_seed(args.seed)
    master = SwiGLUTransformer(vocab_size, d_model=256, n_layers=6, n_heads=4, d_ff=768, max_len=MAX_LEN, banded=True)
    mlp_params_ref = _mlp_param_count(master)
    param_counts: dict[str, int] = {}
    train_stats: dict[str, Any] = {}
    slice_equiv_max_diff: dict[str, dict[str, float]] = {}
    eval_table: dict[str, dict[str, Any]] = {}
    probe = torch.randint(0, vocab_size, (4, 32), device=dev)

    def _build_payload() -> dict[str, Any]:
        std_base = eval_table["standard_mlp_no_refit"]["100"]["val_ppl"] if "standard_mlp_no_refit" in eval_table else (
            eval_table[next(iter(eval_table))]["100"]["val_ppl"] if eval_table else 0.0
        )
        for row in eval_table.values():
            p100, p75, p50 = row["100"]["val_ppl"], row["75"]["val_ppl"], row["50"]["val_ppl"]
            row["summary"] = {
                "ppl_100": p100,
                "ppl_75": p75,
                "ppl_50": p50,
                "delta_ppl_75_vs_100": round(p75 - p100, 4),
                "delta_ppl_50_vs_100": round(p50 - p100, 4),
                "delta_ppl_100_vs_std100": round(p100 - std_base, 4),
                "speedup_75_vs_100_bs64": round(row["75"]["tok_per_s_bs64"] / max(row["100"]["tok_per_s_bs64"], 1e-6), 4),
                "speedup_50_vs_100_bs64": round(row["50"]["tok_per_s_bs64"] / max(row["100"]["tok_per_s_bs64"], 1e-6), 4),
            }
        return {
            "experiment": "editformer_mlp_toy_18m_v2",
            "device": dev,
            "gpu_name": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
            "config": {
                "d_model": 256,
                "n_layers": 6,
                "n_heads": 4,
                "d_ff": 768,
                "bands": {"core": 384, "side1": 192, "side2": 192},
                "max_len": MAX_LEN,
                "vocab_size": vocab_size,
                "steps": args.steps,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "n_stories": args.n_stories,
                "val_stories": args.val_stories,
                "n_train_seqs": len(train_seqs),
                "n_val_seqs": len(val_seqs),
                "seed": args.seed,
            },
            "total_params": param_counts,
            "mlp_params": mlp_params_ref,
            "train_stats": train_stats,
            "slice_equiv_max_diff": slice_equiv_max_diff,
            "eval": eval_table,
            "total_s": round(time.perf_counter() - t0, 2),
        }

    def _measure_arm_variant(label: str, variant_models: dict[str, SwiGLUTransformer]) -> None:
        row: dict[str, Any] = {}
        for w in ("100", "75", "50"):
            sm = variant_models[w]
            row[w] = {
                "val_ppl": _eval_val_ppl(sm, val_seqs, pad_id, dev, bs=32),
                "active_mlp_params": _mlp_param_count(sm),
                "active_total_params": count_parameters(sm),
                "tok_per_s_bs64": _bench_throughput(sm, dev, vocab_size, bs=64, seq_len=MAX_LEN),
                "tok_per_s_bs16": _bench_throughput(sm, dev, vocab_size, bs=16, seq_len=MAX_LEN),
            }
        eval_table[label] = row

    for arm_nm in selected_arms:
        if arm_nm == "standard_mlp":
            m = SwiGLUTransformer(vocab_size, d_model=256, n_layers=6, n_heads=4, d_ff=768, max_len=MAX_LEN, banded=False)
        elif arm_nm == "parallel_editformer_mlp":
            m = SwiGLUTransformer(vocab_size, d_model=256, n_layers=6, n_heads=4, d_ff=768, max_len=MAX_LEN, banded=True, parallel_bus=True)
        else:
            m = SwiGLUTransformer(vocab_size, d_model=256, n_layers=6, n_heads=4, d_ff=768, max_len=MAX_LEN, banded=True)

        _copy_master_init(master, m)
        if arm_nm in ("editformer_mlp_zeroinit", "parallel_editformer_mlp"):
            m.zero_init_sides()
        m.to(dev)
        param_counts[arm_nm] = count_parameters(m)
        train_stats[arm_nm] = _train_arm(
            arm_nm, m, train_seqs, batch_schedule, lr=args.lr, pad_id=pad_id, dev=dev, packed_train=packed_train
        )

        if arm_nm == "standard_mlp":
            std_pruned = _prune_standard_by_energy_and_ridge(m, calib_seqs, [576, 384], pad_id=pad_id, dev=dev, bs=64)
            _measure_arm_variant("standard_mlp_no_refit", {
                "100": m.export_sliced(),
                "75": m.export_sliced(keep_indices_per_layer=std_pruned[576][0]),
                "50": m.export_sliced(keep_indices_per_layer=std_pruned[384][0]),
            })
            _measure_arm_variant("standard_mlp_ridge_refit", {
                "100": m.export_sliced(),
                "75": m.export_sliced(keep_indices_per_layer=std_pruned[576][0], refit_down_per_layer=std_pruned[576][1]),
                "50": m.export_sliced(keep_indices_per_layer=std_pruned[384][0], refit_down_per_layer=std_pruned[384][1]),
            })
        else:
            m_fp32 = m.float()
            slice_equiv_max_diff[arm_nm] = {}
            for w in ("100", "75", "50"):
                sl_fp32 = m_fp32.export_sliced(width=w)
                with torch.no_grad():
                    diff = float((m_fp32(probe, width=w) - sl_fp32(probe)).abs().max().item())
                assert diff < 1e-3, f"Slice mismatch {arm_nm} {w}%: {diff}"
                slice_equiv_max_diff[arm_nm][w] = round(diff, 7)
            _measure_arm_variant(arm_nm, {w: m.export_sliced(width=w) for w in ("100", "75", "50")})

        del m
        if dev == "cuda":
            torch.cuda.empty_cache()
        if args.out:
            _atomic_json(args.out, _build_payload())
            print(f"  [ckpt] saved partial results after {arm_nm} -> {args.out}", flush=True)

    del master
    assert len(set(param_counts.values())) == 1, f"Param mismatch: {param_counts}"
    return _build_payload()


def _print_summary(payload: dict[str, Any]) -> None:
    if payload.get("mode") == "smoke":
        print(json.dumps(payload, indent=2), flush=True)
        return
    print(f"\n=== EDITFORMER-INSIDE-MLP ({payload['config']['n_train_seqs']} train / {payload['config']['n_val_seqs']} val, {payload['config']['steps']} steps) ===", flush=True)
    for nm, row in payload["eval"].items():
        s = row["summary"]
        print(
            f"  {nm:26s} | PPL 100/75/50 = {s['ppl_100']:6.2f} / {s['ppl_75']:6.2f} / {s['ppl_50']:6.2f} | "
            f"d50={s['delta_ppl_50_vs_100']:+6.2f} | dStd100={s['delta_ppl_100_vs_std100']:+6.2f} | "
            f"tok/s(bs64) 100/75/50 = {row['100']['tok_per_s_bs64']:.0f}/{row['75']['tok_per_s_bs64']:.0f}/{row['50']['tok_per_s_bs64']:.0f}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-stories", type=int, default=50000)
    ap.add_argument("--val-stories", type=int, default=1000)
    ap.add_argument(
        "--arms",
        default="standard_mlp,nested_mlp,editformer_mlp_zeroinit,parallel_editformer_mlp",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "editformer" / "results_editformer_mlp_v2_n50k.json"))
    args = ap.parse_args()

    payload = run_smoke() if args.smoke else run_real(args)
    if not args.smoke and args.out:
        p = _atomic_json(args.out, payload)
        print(f"Saved -> {p}", flush=True)
    _print_summary(payload)


if __name__ == "__main__":
    main()
