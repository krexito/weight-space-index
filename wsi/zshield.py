"""First-class Control Bus (`z-Shield`) library for WSI (`wsi/zshield.py`).

Packages the EditFormer Post-Quantization FP16 Control Bus (`PostQuantControlBus`) + optional
framing-invariant linear Ridge router (~16 KB) into a portable, zero-pickle `.zshield` file
(safetensors with embedded JSON metadata, ~0.93 MB for a 3B model).

Supports both standard CausalLMs (`model.model.layers`) and nested VLMs (`model.model.language_model.layers`),
and works seamlessly with `bitsandbytes` NF4 4-bit quantized backbones and KV-cached `model.generate()`.

Usage:
    from wsi.zshield import ZShield

    shield = ZShield.load("zshields/qwen25_3b_nf4.zshield")
    with shield.attach(model, routed=True):
        out = model.generate(**inputs, max_new_tokens=128)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

ZSHIELD_SCHEMA = "wsi_zshield_v1"


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


def _resolve_layers_and_head(model: nn.Module) -> tuple[nn.ModuleList, nn.Module]:
    """Locate decoder layers and `lm_head` across CausalLMs and nested VLMs (Qwen2.5-VL, Gemma-3, etc.)."""
    candidates = [
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("transformer", "h"),
        ("layers",),
    ]
    layers = None
    for path in candidates:
        cur: Any = model
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if isinstance(cur, nn.ModuleList) and len(cur) > 0:
            layers = cur
            break
    if layers is None:
        raise ValueError("Could not locate decoder layers ModuleList on model")

    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if head is None:
        head = getattr(model, "lm_head", None)
    if head is None or not hasattr(head, "weight"):
        raise ValueError("Could not locate lm_head with .weight on model")
    return layers, head


class PostQuantControlBus(nn.Module):
    """Feed-forward EditFormer FP16 Control Bus `z` (Law 1 + Law 2).

    - Law 1: Writers g_L(Norm(c_L)) tap evenly-spaced decoder layers and sum into `z` (zero feedback into `c`).
    - Law 2: Smoothly bounded readout delta_h = out_proj(z_cap * tanh(z / z_cap)), projected through
      the frozen `lm_head` and capped by `logit_cap * tanh(dl / logit_cap)`.
    """

    def __init__(
        self,
        d_model: int,
        tap_layers: list[int],
        d_control: int = 32,
        d_hidden: int = 32,
        z_cap: float = 3.0,
        logit_cap: float = 12.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.tap_layers = [int(x) for x in tap_layers]
        self.d_control = int(d_control)
        self.d_hidden = int(d_hidden)
        self.z_cap = float(z_cap)
        self.logit_cap = float(logit_cap)
        self.writers = nn.ModuleList(
            [
                nn.Sequential(
                    _RMSNorm(self.d_model),
                    nn.Linear(self.d_model, self.d_hidden, bias=False),
                    nn.SiLU(),
                    nn.Linear(self.d_hidden, self.d_control, bias=False),
                )
                for _ in self.tap_layers
            ]
        )
        self.out_proj = nn.Linear(self.d_control, self.d_model, bias=False)
        for w in self.writers:
            nn.init.normal_(w[3].weight, std=0.01)
        nn.init.zeros_(self.out_proj.weight)

    def compute_z(self, tapped_hidden: list[torch.Tensor]) -> torch.Tensor:
        z: torch.Tensor | None = None
        for w, h in zip(self.writers, tapped_hidden):
            dz = w(h.float())
            z = dz if z is None else (z + dz)
        assert z is not None
        return z

    def delta_logits(self, z: torch.Tensor, lm_head: nn.Module) -> torch.Tensor:
        zc = self.z_cap * torch.tanh(z / self.z_cap)
        dh = self.out_proj(zc).to(lm_head.weight.dtype)
        dl = F.linear(dh, lm_head.weight).float()
        return self.logit_cap * torch.tanh(dl / self.logit_cap)

    def size_mb_fp16(self) -> float:
        return round(sum(p.numel() for p in self.parameters()) * 2 / (1024 * 1024), 3)


class ZShieldHandle:
    """Context manager attaching a `ZShield` to a frozen HF CausalLM / VLM with optional per-sequence routing."""

    def __init__(self, model: nn.Module, shield: "ZShield", routed: bool = True) -> None:
        self.model = model
        self.shield = shield
        self.routed = bool(routed and shield.has_router)
        self._captured: dict[int, torch.Tensor] = {}
        self._gate_mask: torch.Tensor | None = None
        self._hooks: list[Any] = []
        self.active = False

    def __enter__(self) -> "ZShieldHandle":
        layers, lm_head = _resolve_layers_and_head(self.model)
        dev = lm_head.weight.device
        self.shield.bus.to(device=dev, dtype=torch.float32).eval()
        r_dir = self.shield.router_dir.to(device=dev, dtype=torch.float32) if self.routed and self.shield.router_dir is not None else None
        r_layer = self.shield.router_layer if self.routed else None
        r_thr = float(self.shield.router_thr)

        hook_layers = sorted(set(self.shield.bus.tap_layers + ([r_layer] if r_layer is not None else [])))
        for li in hook_layers:
            def _mk(idx: int):
                def _hook(_mod, _inp, out):
                    if not self.active:
                        return
                    h = out[0] if isinstance(out, tuple) else out
                    if idx in self.shield.bus.tap_layers:
                        self._captured[idx] = h.detach()
                    if self.routed and r_layer is not None and idx == r_layer and r_dir is not None:
                        # Evaluate gate on prefill (T > 1) or first forward; reuse mask across KV-cached decode steps (T == 1)
                        if h.shape[1] > 1 or self._gate_mask is None or self._gate_mask.shape[0] != h.shape[0]:
                            scores = h[:, -1, :].detach().float() @ r_dir
                            self._gate_mask = (scores >= r_thr).to(dtype=torch.float32).view(-1, 1, 1)
                return _hook
            self._hooks.append(layers[li].register_forward_hook(_mk(li)))

        def _head_hook(_mod, _inp, out):
            if not self.active or len(self._captured) < len(self.shield.bus.tap_layers):
                return out
            t_out = out.shape[1]
            hs = [self._captured[li][:, -t_out:, :] for li in self.shield.bus.tap_layers]
            self._captured.clear()
            if self.routed and self._gate_mask is not None and float(self._gate_mask.sum().item()) == 0.0:
                return out
            z = self.shield.bus.compute_z(hs)
            dl = self.shield.bus.delta_logits(z, lm_head)
            if self.routed and self._gate_mask is not None:
                dl = dl * self._gate_mask.to(device=dl.device, dtype=dl.dtype)
            return out + dl.to(out.dtype)

        self._hooks.append(lm_head.register_forward_hook(_head_hook))
        self.active = True
        return self

    def reset_gate(self) -> None:
        self._gate_mask = None

    def __exit__(self, *exc: Any) -> None:
        self.active = False
        self._captured.clear()
        self._gate_mask = None
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


class ZShield:
    """Portable, zero-pickle Control Bus artifact (`.zshield` = safetensors + JSON metadata)."""

    def __init__(
        self,
        bus: PostQuantControlBus,
        *,
        router_layer: int | None = None,
        router_dir: torch.Tensor | None = None,
        router_thr: float = 0.0,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.bus = bus
        self.router_layer = int(router_layer) if router_layer is not None else None
        self.router_dir = router_dir.detach().cpu().float() if router_dir is not None else None
        self.router_thr = float(router_thr)
        self.meta: dict[str, Any] = dict(meta or {})

    @property
    def has_router(self) -> bool:
        return self.router_layer is not None and self.router_dir is not None

    def attach(self, model: nn.Module, *, routed: bool = True) -> ZShieldHandle:
        return ZShieldHandle(model, self, routed=routed)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, torch.Tensor] = {}
        for k, v in self.bus.state_dict().items():
            tensors[f"bus.{k}"] = v.detach().cpu().to(torch.float16).contiguous()
        if self.router_dir is not None:
            tensors["router.dir"] = self.router_dir.detach().cpu().to(torch.float32).contiguous()

        header_meta = {
            "schema": ZSHIELD_SCHEMA,
            "d_model": str(self.bus.d_model),
            "tap_layers": json.dumps(self.bus.tap_layers),
            "d_control": str(self.bus.d_control),
            "d_hidden": str(self.bus.d_hidden),
            "z_cap": str(self.bus.z_cap),
            "logit_cap": str(self.bus.logit_cap),
            "router_layer": "" if self.router_layer is None else str(self.router_layer),
            "router_thr": str(self.router_thr),
            "meta": json.dumps(self.meta),
        }
        tmp = out.with_suffix(out.suffix + ".tmp")
        save_file(tensors, str(tmp), metadata=header_meta)
        os.replace(tmp, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "ZShield":
        from safetensors import safe_open

        p = Path(path)
        with safe_open(str(p), framework="pt", device="cpu") as f:
            md = f.metadata() or {}
        if md.get("schema") != ZSHIELD_SCHEMA:
            raise ValueError(f"Unsupported zshield schema: {md.get('schema')!r}")

        bus = PostQuantControlBus(
            d_model=int(md["d_model"]),
            tap_layers=[int(x) for x in json.loads(md["tap_layers"])],
            d_control=int(md["d_control"]),
            d_hidden=int(md["d_hidden"]),
            z_cap=float(md["z_cap"]),
            logit_cap=float(md["logit_cap"]),
        )
        raw = load_file(str(p), device="cpu")
        bus_sd = {k[len("bus."):]: v.float() for k, v in raw.items() if k.startswith("bus.")}
        bus.load_state_dict(bus_sd, strict=True)

        r_layer = int(md["router_layer"]) if md.get("router_layer") else None
        r_dir = raw.get("router.dir")
        r_thr = float(md.get("router_thr", "0.0"))
        meta = json.loads(md.get("meta", "{}"))
        return cls(bus, router_layer=r_layer, router_dir=r_dir, router_thr=r_thr, meta=meta)
