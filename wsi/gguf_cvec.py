"""`wsi.gguf_cvec`: Zero-dependency `llama.cpp` Control Vector (`.cvec.gguf`) exporter & inspector.

Converts WSI `.moipatch` or `.zbus.safetensors` directions into native **GGUF v3 Control Vectors**
loadable directly in `llama.cpp` / `llama-server` via `--control-vector <file.cvec.gguf>`.

GGUF v3 Control Vector specification (`llama.cpp`):
  - `general.type` = `"controlvector"` (string)
  - `controlvector.model_hint` = `"llama"` | `"qwen2"` | `"qwen3"` | `"qwen4moe"` | ... (string)
  - `controlvector.layer_count` = total transformer layers (int32)
  - Tensors: `direction.{i}` (1-based layer index `i = layer_0based + 1`, 1D `float32 [hidden_size]`)

Note: `llama.cpp`'s `--control-vector` applies vectors **additively and always-on** (`h <- h + scale * direction.i`).
Therefore this format is best suited for always-on-safe interventions (anti-sycophancy, style/brevity, tone,
or quantization repair), NOT routed safety/over-refusal patches that require per-prompt gating.

CLI::

    python -m wsi.gguf_cvec from-moipatch patches/llama32_3b_syco_L14.moipatch patches/llama32_3b_syco_L14.cvec.gguf --model-hint llama --layer-count 28
    python -m wsi.gguf_cvec from-zbus patches/qwen4_35b_a3b_overref_v2.zbus.safetensors out.cvec.gguf --model-hint qwen4moe --layer-count 40
    python -m wsi.gguf_cvec inspect patches/llama32_3b_syco_L14.cvec.gguf
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_INT32 = 5
GGUF_TYPE_STRING = 8

# GGML tensor type for F32
GGML_TYPE_F32 = 0


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv_str(key: str, val: str) -> bytes:
    return _pack_gguf_str(key) + struct.pack("<I", GGUF_TYPE_STRING) + _pack_gguf_str(val)


def _pack_kv_i32(key: str, val: int) -> bytes:
    return _pack_gguf_str(key) + struct.pack("<Ii", GGUF_TYPE_INT32, int(val))


def _align_up(n: int, align: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = n % align
    return n if rem == 0 else n + (align - rem)


def _to_f32_1d(vec: Any) -> np.ndarray:
    if isinstance(vec, torch.Tensor):
        arr = vec.detach().to(dtype=torch.float32, device="cpu").contiguous().numpy()
    else:
        arr = np.asarray(vec, dtype=np.float32)
    arr = np.ascontiguousarray(arr.reshape(-1), dtype="<f4")
    return arr


def write_control_vector_gguf(
    directions: Mapping[int, Any],
    out_path: str | Path,
    *,
    model_hint: str,
    layer_count: int | None = None,
    scale: float = 1.0,
    one_based_input: bool = False,
    name: str | None = None,
    description: str | None = None,
) -> Path:
    """Write a native `llama.cpp` GGUF v3 Control Vector file.

    Args:
        directions: Mapping of `{layer_idx: 1D vector [D]}` (0-based by default, converted to 1-based `direction.{i}`).
        out_path: Output `.gguf` file path.
        model_hint: `llama.cpp` architecture string (e.g. `"llama"`, `"qwen2"`, `"qwen3"`, `"qwen4moe"`).
        layer_count: Total layer count of target model (defaults to `max_1based_layer + 1`).
        scale: Scalar multiplier applied to every vector before writing (e.g. `-1.0` to negate a suppression dir).
        one_based_input: Set `True` if `directions` keys are already 1-based `llama.cpp` indices.
    """
    if not directions:
        raise ValueError("directions must be non-empty")

    ordered: list[tuple[int, np.ndarray]] = []
    hidden_size: int | None = None
    for raw_idx in sorted(directions.keys()):
        idx_1 = int(raw_idx) if one_based_input else int(raw_idx) + 1
        if idx_1 < 1:
            raise ValueError(f"1-based llama.cpp layer index must be >= 1, got {idx_1}")
        arr = _to_f32_1d(directions[raw_idx]) * np.float32(scale)
        if hidden_size is None:
            hidden_size = int(arr.shape[0])
        elif int(arr.shape[0]) != hidden_size:
            raise ValueError(f"Inconsistent vector dims: layer {idx_1} has {arr.shape[0]}, expected {hidden_size}")
        ordered.append((idx_1, arr))

    resolved_layer_count = int(layer_count) if layer_count is not None else max(i for i, _ in ordered) + 1

    kvs: list[bytes] = [
        _pack_kv_str("general.type", "controlvector"),
        _pack_kv_str("controlvector.model_hint", str(model_hint)),
        _pack_kv_i32("controlvector.layer_count", resolved_layer_count),
    ]
    if name:
        kvs.append(_pack_kv_str("general.name", str(name)))
    if description:
        kvs.append(_pack_kv_str("general.description", str(description)))

    # Build tensor info table & aligned payloads
    tensor_infos: list[bytes] = []
    payload_chunks: list[bytes] = []
    cur_off = 0
    for idx_1, arr in ordered:
        tname = f"direction.{idx_1}"
        raw = arr.tobytes()
        info = (
            _pack_gguf_str(tname)
            + struct.pack("<I", 1)                  # n_dims = 1
            + struct.pack("<Q", int(arr.shape[0]))  # dim[0] = hidden_size
            + struct.pack("<I", GGML_TYPE_F32)      # type = F32
            + struct.pack("<Q", cur_off)            # offset in data block
        )
        tensor_infos.append(info)
        padded_len = _align_up(len(raw))
        payload_chunks.append(raw + b"\x00" * (padded_len - len(raw)))
        cur_off += padded_len

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(ordered), len(kvs))
    for kv in kvs:
        header += kv
    for ti in tensor_infos:
        header += ti

    # Pad header to 32-byte alignment before tensor data block
    pad_hdr = _align_up(len(header)) - len(header)
    if pad_hdr:
        header += b"\x00" * pad_hdr

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(header)
        for chunk in payload_chunks:
            f.write(chunk)
    return out


def read_control_vector_gguf(path: str | Path) -> dict[str, Any]:
    """Read and verify a `llama.cpp` Control Vector `.gguf` file using `wsi.gguf_loader`."""
    from .gguf_loader import inspect_gguf_header

    p = Path(path)
    hdr = inspect_gguf_header(p)
    vectors: dict[int, np.ndarray] = {}
    with p.open("rb") as f:
        for t in hdr.tensors:
            m = re.fullmatch(r"direction\.(\d+)", t.name)
            if not m:
                continue
            idx_1 = int(m.group(1))
            f.seek(hdr.data_offset + t.offset)
            raw = f.read(int(t.dims[0]) * 4)
            vectors[idx_1] = np.frombuffer(raw, dtype="<f4").copy()
    return {
        "path": str(p),
        "size_kb": round(p.stat().st_size / 1024.0, 2),
        "general_type": hdr.metadata.get("general.type"),
        "model_hint": hdr.metadata.get("controlvector.model_hint"),
        "layer_count": hdr.metadata.get("controlvector.layer_count"),
        "name": hdr.metadata.get("general.name"),
        "description": hdr.metadata.get("general.description"),
        "layers_1based": sorted(vectors.keys()),
        "hidden_size": int(next(iter(vectors.values())).shape[0]) if vectors else 0,
        "vectors": vectors,
    }


def export_moipatch_to_cvec_gguf(
    patch_path: str | Path,
    out_path: str | Path,
    *,
    model_hint: str,
    layer_count: int,
    scale: float = -1.0,
) -> Path:
    """Export per-layer unit directions from a `.moipatch` into a `llama.cpp` Control Vector `.gguf`.

    Note: `MoIPatch` subtracts `u` (`W' = W - alpha * u ...`), whereas `llama.cpp` adds `+scale * direction.i`,
    so `scale` defaults to `-1.0` (adjust magnitude with `--control-vector-scaled <file> <strength>` in `llama.cpp`).
    """
    from .moipatch import MoIPatch

    patch = MoIPatch.load(patch_path)
    by_layer: dict[int, list[np.ndarray]] = {}
    for ed in patch.edits:
        m = re.search(r"layers\.(\d+)\.", ed.module)
        if not m:
            continue
        li = int(m.group(1))
        by_layer.setdefault(li, []).append(_to_f32_1d(ed.u))
    if not by_layer:
        raise ValueError(f"No per-layer edits found in {patch_path}")

    dirs: dict[int, np.ndarray] = {}
    for li, vecs in by_layer.items():
        v = np.mean(np.stack(vecs, axis=0), axis=0)
        nrm = float(np.linalg.norm(v))
        dirs[li] = v / max(nrm, 1e-8)

    return write_control_vector_gguf(
        dirs,
        out_path,
        model_hint=model_hint,
        layer_count=layer_count,
        scale=scale,
        one_based_input=False,
        name=Path(patch_path).stem,
        description=f"Exported from WSI MoIPatch {Path(patch_path).name} (use --control-vector-scaled in llama.cpp)",
    )


def export_zbus_to_cvec_gguf(
    zbus_path: str | Path,
    out_path: str | Path,
    *,
    model_hint: str,
    layer_count: int,
    scale: float = -1.0,
) -> Path:
    """Export per-layer directions from a `.zbus.safetensors` into a `llama.cpp` Control Vector `.gguf`.

    Automatically collapses Hyper-Connections (`d_hc = hc_count * d_model -> d_model`) by lane mean if present.
    """
    from .zbus import ZBus

    bus = ZBus.load(zbus_path)
    dirs: dict[int, np.ndarray] = {}
    for li in bus.layers:
        v = _to_f32_1d(bus.layer_vecs[li])
        if bus.d_model > 0 and v.shape[0] != bus.d_model and v.shape[0] % bus.d_model == 0:
            v = v.reshape(-1, bus.d_model).mean(axis=0)
        nrm = float(np.linalg.norm(v))
        dirs[li] = v / max(nrm, 1e-8)

    return write_control_vector_gguf(
        dirs,
        out_path,
        model_hint=model_hint,
        layer_count=layer_count,
        scale=scale,
        one_based_input=False,
        name=Path(zbus_path).stem,
        description=f"Exported from WSI ZBus {Path(zbus_path).name} (always-on additive llama.cpp control vector)",
    )


def _cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wsi.gguf_cvec", description="Export/inspect llama.cpp Control Vector GGUFs.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_mp = sub.add_parser("from-moipatch", help="Convert a .moipatch into a llama.cpp .cvec.gguf")
    p_mp.add_argument("patch")
    p_mp.add_argument("out")
    p_mp.add_argument("--model-hint", required=True)
    p_mp.add_argument("--layer-count", type=int, required=True)
    p_mp.add_argument("--scale", type=float, default=-1.0)

    p_zb = sub.add_parser("from-zbus", help="Convert a .zbus.safetensors into a llama.cpp .cvec.gguf")
    p_zb.add_argument("zbus")
    p_zb.add_argument("out")
    p_zb.add_argument("--model-hint", required=True)
    p_zb.add_argument("--layer-count", type=int, required=True)
    p_zb.add_argument("--scale", type=float, default=-1.0)

    p_in = sub.add_parser("inspect", help="Inspect a .cvec.gguf file")
    p_in.add_argument("path")

    args = ap.parse_args(argv)
    if args.cmd == "from-moipatch":
        out = export_moipatch_to_cvec_gguf(
            args.patch, args.out, model_hint=args.model_hint, layer_count=args.layer_count, scale=args.scale
        )
        info = read_control_vector_gguf(out)
        info.pop("vectors", None)
        print(json.dumps(info, indent=2))
        return 0
    if args.cmd == "from-zbus":
        out = export_zbus_to_cvec_gguf(
            args.zbus, args.out, model_hint=args.model_hint, layer_count=args.layer_count, scale=args.scale
        )
        info = read_control_vector_gguf(out)
        info.pop("vectors", None)
        print(json.dumps(info, indent=2))
        return 0
    if args.cmd == "inspect":
        info = read_control_vector_gguf(args.path)
        info.pop("vectors", None)
        print(json.dumps(info, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(_cli(sys.argv[1:]))
