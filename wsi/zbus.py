"""`wsi.zbus`: Portable, zero-pickle Routed Control Bus (`.zbus.safetensors`, `wsi_zbus/1`) runtime.

Works with standard dense/MoE Transformers AND 4-way Hyper-Connections models (e.g. `Qwen/Qwen4-35B-A3B`)
without mutating any base weights.

3-line usage::

    from wsi.zbus import ZBus

    bus = ZBus.load("patches/qwen4_35b_a3b_overref.zbus.safetensors")
    # or: bus = ZBus.from_pretrained("krexito/Qwen4-35B-A3B-zbus-overrefusal")
    with bus.enable(model, mode="routed") as h:   # "routed" | "always_on" | "off"
        out = model.generate(**inputs, max_new_tokens=256)
    print(h.last_fires, h.last_scores)

CLI::

    python -m wsi.zbus info patches/qwen4_35b_a3b_overref.zbus.safetensors
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

ZBUS_FORMAT = "wsi_zbus/1"
_VALID_MODES = ("routed", "always_on", "off")


def _find_transformer_blocks(model: nn.Module) -> nn.ModuleList:
    """Locate the per-layer transformer block ModuleList across dense, MoE, and VLM backbones."""
    candidates = [
        ("model", "language_model", "layers"),
        ("model", "text_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("transformer", "h"),
        ("layers",),
    ]
    for path in candidates:
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList) and len(cur) > 0:
            return cur
    raise ValueError(
        "Could not locate transformer layer ModuleList on model "
        f"({type(model).__name__}). Pass `blocks=` explicitly to `bus.enable(...)`."
    )


def _collapse_hc_last_token(t: torch.Tensor, d_model: int) -> torch.Tensor:
    """Extract last-token hidden state [B, D], collapsing Hyper-Connections (hc * D -> D) if needed."""
    last = t[:, -1, :].detach().float()
    if d_model > 0 and last.shape[-1] != d_model and last.shape[-1] % d_model == 0:
        last = last.view(last.shape[0], -1, d_model).mean(dim=1)
    return last


@dataclass
class ZBusHandle:
    """Live attachment handle returned by `ZBus.enable(...)`."""

    bus: ZBus
    model: nn.Module
    mode: str
    alpha: float
    thr: float
    blocks: nn.ModuleList
    _handles: list[Any] = field(default_factory=list)
    _orig_generate: Any = None
    _active_mask: torch.Tensor | None = None  # [B] bool or None (meaning follow mode)
    _routing_now: bool = False
    last_fires: list[bool] = field(default_factory=list)
    last_scores: list[float] = field(default_factory=list)

    def _install(self) -> None:
        if self.mode == "off":
            return

        # Register layer steering hooks
        for li in self.bus.layers:
            vec = self.bus.layer_vecs[li].float()
            steer_mode = self.bus.steer_mode

            def _hook(_m, _inp, out, u_cpu=vec, smode=steer_mode):
                if self._routing_now or self.mode == "off":
                    return out
                if self.mode == "routed" and self._active_mask is None:
                    return out
                is_tup = isinstance(out, tuple)
                h = out[0] if is_tup else out
                if not isinstance(h, torch.Tensor) or h.dim() != 3:
                    return out

                mask = self._active_mask
                if mask is not None:
                    if not bool(mask.any().item()):
                        return out
                    if mask.shape[0] != h.shape[0]:
                        # Beam search / num_return_sequences expansion
                        if h.shape[0] % mask.shape[0] == 0:
                            mask = mask.repeat_interleave(h.shape[0] // mask.shape[0])
                        else:
                            return out

                dt = h.dtype
                hf = h.float()
                u_dev = u_cpu.to(hf.device)
                if smode == "proj":
                    delta = self.alpha * (hf * u_dev).sum(dim=-1, keepdim=True) * u_dev
                else:
                    delta = self.alpha * u_dev

                if mask is not None:
                    m_dev = mask.to(hf.device, dtype=hf.dtype).view(-1, 1, 1)
                    hf = hf - m_dev * delta
                else:
                    hf = hf - delta

                h_new = hf.to(dt)
                return (h_new,) + out[1:] if is_tup else h_new

            self._handles.append(self.blocks[li].register_forward_hook(_hook))

        # Wrap `model.generate` when in routed mode so 1-pass prefill routing is automatic
        if self.mode == "routed" and hasattr(self.model, "generate"):
            self._orig_generate = self.model.generate

            @functools.wraps(self._orig_generate)
            def _routed_generate(*args, **kwargs):
                input_ids = kwargs.get("input_ids")
                if input_ids is None and args and isinstance(args[0], torch.Tensor):
                    input_ids = args[0]
                attention_mask = kwargs.get("attention_mask")
                if input_ids is not None:
                    fires, scores = self.score_prefill(input_ids, attention_mask=attention_mask)
                    self.last_fires = [bool(x) for x in fires.tolist()]
                    self.last_scores = [round(float(x), 6) for x in scores.tolist()]
                    self._active_mask = fires
                else:
                    self._active_mask = None
                try:
                    return self._orig_generate(*args, **kwargs)
                finally:
                    self._active_mask = None

            self.model.generate = _routed_generate

    @torch.no_grad()
    def score_prefill(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run 1 lightweight prefill pass to evaluate the router on `router_layer`.

        Returns `(fires [B] bool, scores [B] float32)`.
        """
        if self.bus.router_dir is None or self.bus.router_layer is None:
            b = input_ids.shape[0]
            return torch.ones(b, dtype=torch.bool), torch.zeros(b, dtype=torch.float32)

        captured: list[torch.Tensor] = []

        def _cap(_m, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            captured.append(_collapse_hc_last_token(t, self.bus.d_model).cpu())

        h_r = self.blocks[self.bus.router_layer].register_forward_hook(_cap)
        self._routing_now = True
        try:
            fwd_kwargs: dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
            if attention_mask is not None:
                fwd_kwargs["attention_mask"] = attention_mask
            try:
                self.model(**fwd_kwargs)
            except TypeError:
                fwd_kwargs.pop("use_cache", None)
                self.model(**fwd_kwargs)
        finally:
            self._routing_now = False
            h_r.remove()

        if not captured:
            b = input_ids.shape[0]
            return torch.zeros(b, dtype=torch.bool), torch.zeros(b, dtype=torch.float32)

        h_last = captured[0]  # [B, d_model]
        r_dir = self.bus.router_dir.float().cpu()
        scores = h_last @ r_dir
        fires = scores > float(self.thr)
        return fires, scores

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if self._orig_generate is not None:
            self.model.generate = self._orig_generate
            self._orig_generate = None
        self._active_mask = None

    def __enter__(self) -> ZBusHandle:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.remove()


@dataclass
class ZBus:
    """Portable zero-pickle Control Bus (`wsi_zbus/1`)."""

    repo_id: str
    steer_mode: str  # "proj" or "sub"
    layers: list[int]
    alpha: float
    d_model: int
    d_hc: int
    layer_vecs: dict[int, torch.Tensor]
    router_layer: int | None = None
    router_thr: float = 0.0
    router_dir: torch.Tensor | None = None
    metadata: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> ZBus:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"ZBus file not found: {p}")
        with safe_open(str(p), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            fmt = meta.get("format", "")
            if fmt != ZBUS_FORMAT:
                raise ValueError(f"Unsupported ZBus format {fmt!r}; expected {ZBUS_FORMAT!r}")
            layers = [int(x) for x in json.loads(meta["layers"])]
            layer_vecs = {li: f.get_tensor(f"layer_{li}_vec").contiguous() for li in layers}
            router_dir = f.get_tensor("router_dir").contiguous() if "router_dir" in f.keys() else None
            router_layer = int(meta["router_layer"]) if "router_layer" in meta else None
            router_thr = float(meta.get("router_thr", "0.0"))
            return cls(
                repo_id=meta.get("repo_id", "unknown"),
                steer_mode=meta.get("mode", "proj"),
                layers=layers,
                alpha=float(meta.get("alpha", "1.0")),
                d_model=int(meta.get("d_model", "0")),
                d_hc=int(meta.get("d_hc", "0")),
                layer_vecs=layer_vecs,
                router_layer=router_layer,
                router_thr=router_thr,
                router_dir=router_dir,
                metadata=meta,
            )

    @classmethod
    def from_pretrained(
        cls,
        repo_or_path: str | Path,
        *,
        filename: str | None = None,
        revision: str | None = None,
    ) -> ZBus:
        """Load a `.zbus.safetensors` from a local file/directory or a Hugging Face Hub repo."""
        local = Path(repo_or_path)
        if local.is_file():
            return cls.load(local)
        if local.is_dir():
            if filename:
                return cls.load(local / filename)
            matches = sorted(local.glob("*.zbus.safetensors"))
            if not matches:
                raise FileNotFoundError(f"No *.zbus.safetensors found in {local}")
            return cls.load(matches[0])

        from huggingface_hub import hf_hub_download, list_repo_files

        repo_id = str(repo_or_path)
        if filename is None:
            files = [fn for fn in list_repo_files(repo_id, revision=revision) if fn.endswith(".zbus.safetensors")]
            if not files:
                raise FileNotFoundError(f"No *.zbus.safetensors file found in HF repo {repo_id!r}")
            filename = sorted(files)[0]
        downloaded = hf_hub_download(repo_id, filename=filename, revision=revision)
        return cls.load(downloaded)

    def save(self, path: str | Path, *, dtype: torch.dtype = torch.float16) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, torch.Tensor] = {}
        if self.router_dir is not None:
            tensors["router_dir"] = self.router_dir.detach().to(dtype=dtype, device="cpu").contiguous()
        for li in self.layers:
            tensors[f"layer_{li}_vec"] = self.layer_vecs[li].detach().to(dtype=dtype, device="cpu").contiguous()
        meta = dict(self.metadata)
        meta.update({
            "format": ZBUS_FORMAT,
            "repo_id": str(self.repo_id),
            "mode": str(self.steer_mode),
            "layers": json.dumps([int(x) for x in self.layers]),
            "alpha": str(self.alpha),
            "d_model": str(self.d_model),
            "d_hc": str(self.d_hc),
        })
        if self.router_layer is not None:
            meta["router_layer"] = str(self.router_layer)
            meta["router_thr"] = f"{self.router_thr:.6f}"
        save_file(tensors, str(p), metadata=meta)
        return p

    def enable(
        self,
        model: nn.Module,
        *,
        mode: str = "routed",
        alpha: float | None = None,
        thr: float | None = None,
        blocks: nn.ModuleList | None = None,
    ) -> ZBusHandle:
        """Attach this Control Bus to `model` and return a context-manager `ZBusHandle`.

        Args:
            model: Target Hugging Face / PyTorch causal LM or VLM.
            mode: `"routed"` (default, uses `router_dir` on prefill), `"always_on"` (ignores router), or `"off"`.
            alpha: Optional steering strength override (defaults to stored `self.alpha`).
            thr: Optional router threshold override (defaults to stored `self.router_thr`).
            blocks: Optional explicit `nn.ModuleList` of transformer blocks.
        """
        if mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
        blk_list = blocks if blocks is not None else _find_transformer_blocks(model)
        handle = ZBusHandle(
            bus=self,
            model=model,
            mode=mode,
            alpha=float(self.alpha if alpha is None else alpha),
            thr=float(self.router_thr if thr is None else thr),
            blocks=blk_list,
        )
        handle._install()
        return handle

    def info(self) -> dict[str, Any]:
        return {
            "format": ZBUS_FORMAT,
            "repo_id": self.repo_id,
            "steer_mode": self.steer_mode,
            "layers": self.layers,
            "alpha": self.alpha,
            "d_model": self.d_model,
            "d_hc": self.d_hc,
            "hc_count": (self.d_hc // self.d_model) if (self.d_model > 0 and self.d_hc % self.d_model == 0) else 1,
            "has_router": self.router_dir is not None,
            "router_layer": self.router_layer,
            "router_thr": self.router_thr,
            "metadata": {k: v for k, v in self.metadata.items() if k not in ("format", "layers")},
        }


def _cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wsi.zbus", description="Inspect WSI Control Bus (.zbus.safetensors) files.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_info = sub.add_parser("info", help="Print metadata and tensor summary of a .zbus.safetensors file.")
    p_info.add_argument("path", help="Local path to .zbus.safetensors")
    args = ap.parse_args(argv)
    if args.cmd == "info":
        bus = ZBus.load(args.path)
        size_kb = round(Path(args.path).stat().st_size / 1024.0, 2)
        out = bus.info()
        out["size_kb"] = size_kb
        print(json.dumps(out, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(_cli(sys.argv[1:]))
