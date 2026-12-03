"""Standalone zero-dependency PyTorch loader & hot-swap wrapper for `TTT-HydraStream-RSI` cartridges.

Supports both:
  - Native Looped Transformers (`ByteDance/Ouro-2.6B`, 48L x 4 passes; reads Passes 0..1, writes Passes 2..3)
  - Dense Transformers (`unsloth/Llama-3.2-3B-Instruct`, `Qwen/Qwen2.5-3B`; reads L0..mid, writes Lmid..end)

Base model weights remain 100% frozen; exiting the context manager restores base outputs bit-exact (< 1 ms).

Example:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from hydrastream_cartridge import load_cartridge, attach_cartridge

    model = AutoModelForCausalLM.from_pretrained("ByteDance/Ouro-2.6B", trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda")
    cart, meta = load_cartridge("cartridges/ouro26b_mbpp_ttt_rsi_fp16.pt", device="cuda")

    with attach_cartridge(model, cart, meta):
        # Generate with cartridge active
        ...
    # Outside `with`: base model is 100% untouched!
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class _CausalAttn(nn.Module):
    def __init__(self, d: int, n_heads: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        if key_padding_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            causal = torch.tril(torch.ones((t, t), dtype=torch.bool, device=x.device))
            allow = causal[None, None, :, :] & key_padding_mask[:, None, None, :].to(torch.bool)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
        return self.o_proj(y.transpose(1, 2).contiguous().view(b, t, d))


class _SwiGLU(nn.Module):
    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, d_ff, bias=False)
        self.up_proj = nn.Linear(d, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _SideBlock(nn.Module):
    def __init__(self, d: int, n_heads: int = 4, d_ff: int = 256) -> None:
        super().__init__()
        self.norm1 = _RMSNorm(d)
        self.attn = _CausalAttn(d, n_heads=n_heads)
        self.norm2 = _RMSNorm(d)
        self.mlp = _SwiGLU(d, d_ff)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), key_padding_mask=key_padding_mask)
        return x + self.mlp(self.norm2(x))


class HydraStreamCartridge(nn.Module):
    """Compact `~4.7–8.0 MB` FP16 Split-Pass / Split-Layer `z-Transformer` Cartridge."""

    def __init__(
        self,
        *,
        d_model: int,
        n_read_taps: int,
        n_write_passes: int,
        write_attn_layers: list[int],
        d_side: int = 128,
        n_side_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 256,
        z_cap: float = 3.5,
        logit_cap: float = 12.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_side = int(d_side)
        self.write_attn_layers = list(int(l) for l in write_attn_layers)
        self.z_cap = float(z_cap)
        self.logit_cap = float(logit_cap)

        self.tap_projs = nn.ModuleList(
            [nn.Sequential(_RMSNorm(d_model), nn.Linear(d_model, d_side, bias=False)) for _ in range(n_read_taps)]
        )
        self.side_blocks = nn.ModuleList([_SideBlock(d_side, n_heads=n_heads, d_ff=d_ff) for _ in range(n_side_layers)])
        self.side_norm = _RMSNorm(d_side)
        self.pass_projs = nn.ModuleList([nn.Linear(d_side, d_side, bias=False) for _ in range(n_write_passes)])
        self.attn_writers = nn.ModuleList([nn.Linear(d_side, d_model, bias=False) for _ in self.write_attn_layers])
        self.out_proj = nn.Linear(d_side, d_model, bias=False)

    def compute_z(self, tap_hiddens: list[torch.Tensor], key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        z = sum(proj(h.to(proj[0].weight.dtype)) for proj, h in zip(self.tap_projs, tap_hiddens))
        for blk in self.side_blocks:
            z = blk(z, key_padding_mask=key_padding_mask)
        return self.side_norm(z)

    def cap_z(self, z: torch.Tensor) -> torch.Tensor:
        return self.z_cap * torch.tanh(z / self.z_cap)

    def pass_z_capped(self, z: torch.Tensor, slot: int) -> torch.Tensor:
        return self.cap_z(self.pass_projs[slot](z))

    def attn_delta(self, write_idx: int, z_capped: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        return self.attn_writers[write_idx](z_capped.to(self.attn_writers[write_idx].weight.dtype)).to(target_dtype)

    def delta_logits(self, z_capped: torch.Tensor, lm_head: nn.Linear) -> torch.Tensor:
        dh = self.out_proj(z_capped.to(self.out_proj.weight.dtype)).to(lm_head.weight.dtype)
        dl = F.linear(dh, lm_head.weight).float()
        return self.logit_cap * torch.tanh(dl / self.logit_cap)

    def size_mb_fp16(self) -> float:
        return round(sum(p.numel() for p in self.parameters()) * 2 / (1024 ** 2), 3)


class attach_cartridge:
    """Context manager that attaches a `HydraStreamCartridge` to a frozen HF CausalLM and cleanly detaches on exit."""

    def __init__(self, model: nn.Module, cartridge: HydraStreamCartridge, meta: dict[str, Any], *, z_scale: float = 1.0) -> None:
        self.model = model
        self.cart = cartridge.eval()
        self.meta = meta
        self.z_scale = float(z_scale)
        self._hooks: list = []
        self._read_buf: list[torch.Tensor] = []
        self._z_raw: torch.Tensor | None = None
        self._pass_count = 0

    def __enter__(self) -> "attach_cartridge":
        mode = self.meta["mode"]
        layers = self.model.model.layers
        lm_head = self.model.lm_head

        if mode == "ouro_looped":
            read_passes = set(self.meta["read_passes"])
            write_passes = list(self.meta["write_passes"])

            def _pre_l0(_m, _args):
                if self._pass_count >= len(read_passes) + len(write_passes):
                    self._pass_count = 0
                    self._read_buf.clear()
                    self._z_raw = None

            def _norm_hook(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                p = self._pass_count
                self._pass_count += 1
                if p in read_passes:
                    self._read_buf.append(h.detach())
                    if len(self._read_buf) == len(read_passes):
                        self._z_raw = self.cart.compute_z(self._read_buf) * self.z_scale

            self._hooks.append(layers[0].register_forward_pre_hook(_pre_l0))
            self._hooks.append(self.model.model.norm.register_forward_hook(_norm_hook))

            for wi, li in enumerate(self.cart.write_attn_layers):
                def _mk_ouro(w_idx: int):
                    def _ha(_m, _i, out):
                        p = self._pass_count
                        if self._z_raw is None or p not in write_passes:
                            return out
                        slot = write_passes.index(p)
                        zc = self.cart.pass_z_capped(self._z_raw, slot)
                        h0 = out[0] if isinstance(out, tuple) else out
                        delta = self.cart.attn_delta(w_idx, zc[:, -h0.shape[1]:, :], h0.dtype)
                        return ((h0 + delta,) + out[1:]) if isinstance(out, tuple) else (h0 + delta)
                    return _ha
                self._hooks.append(layers[li].self_attn.register_forward_hook(_mk_ouro(wi)))
        else:
            # Dense split-layer mode (Llama-3.2-3B / Qwen2.5-3B)
            read_layers = list(self.meta["read_layers"])
            read_map: dict[int, torch.Tensor] = {}

            for li in read_layers:
                def _mk_rd(layer_i: int):
                    def _hr(_m, _i, out):
                        h = out[0] if isinstance(out, tuple) else out
                        read_map[layer_i] = h.detach()
                        if len(read_map) == len(read_layers):
                            taps = [read_map[k] for k in read_layers]
                            self._z_raw = self.cart.compute_z(taps) * self.z_scale
                            read_map.clear()
                    return _hr
                self._hooks.append(layers[li].register_forward_hook(_mk_rd(li)))

            for wi, li in enumerate(self.cart.write_attn_layers):
                def _mk_dense(w_idx: int):
                    def _ha(_m, _i, out):
                        if self._z_raw is None:
                            return out
                        zc = self.cart.pass_z_capped(self._z_raw, 0)
                        h0 = out[0] if isinstance(out, tuple) else out
                        delta = self.cart.attn_delta(w_idx, zc[:, -h0.shape[1]:, :], h0.dtype)
                        return ((h0 + delta,) + out[1:]) if isinstance(out, tuple) else (h0 + delta)
                    return _ha
                self._hooks.append(layers[li].self_attn.register_forward_hook(_mk_dense(wi)))

        def _head_hook(_m, _i, out):
            if self._z_raw is None:
                return out
            zc = self.cart.cap_z(self._z_raw)[:, -out.shape[1]:, :]
            dl = self.cart.delta_logits(zc, lm_head).to(out.dtype)
            return out + dl

        self._hooks.append(lm_head.register_forward_hook(_head_hook))
        return self

    def __exit__(self, *exc) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._read_buf.clear()
        self._z_raw = None
        self._pass_count = 0


def pack_fp16_cartridge(raw_pt: str | Path, out_pt: str | Path, meta: dict[str, Any]) -> dict[str, Any]:
    """Convert raw training state_dict to compact FP16 cartridge with embedded metadata."""
    sd = torch.load(raw_pt, map_location="cpu")
    clean = {k: v.half().contiguous() for k, v in sd.items() if not k.startswith("loopres.")}
    out_p = Path(out_pt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": meta, "state_dict": clean}, out_p)
    mb = out_p.stat().st_size / (1024 ** 2)
    return {"path": str(out_p), "size_mb": round(mb, 3), "n_tensors": len(clean)}


def load_cartridge(path: str | Path, device: str | torch.device = "cpu") -> tuple[HydraStreamCartridge, dict[str, Any]]:
    """Load a packed FP16 `HydraStreamCartridge` and verify exact `strict=True` key match."""
    blob = torch.load(path, map_location="cpu")
    meta = dict(blob["meta"])
    sd = blob["state_dict"]
    cart = HydraStreamCartridge(
        d_model=meta["d_model"],
        n_read_taps=meta["n_read_taps"],
        n_write_passes=meta["n_write_passes"],
        write_attn_layers=meta["write_attn_layers"],
        d_side=meta.get("d_side", 128),
        n_side_layers=meta.get("n_side_layers", 2),
        n_heads=meta.get("n_heads", 4),
        d_ff=meta.get("d_ff", 256),
    )
    cart.load_state_dict(sd, strict=True)
    cart.to(device=device, dtype=torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32).eval()
    return cart, meta
