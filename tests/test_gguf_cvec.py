"""CPU round-trip tests for `wsi.gguf_cvec` (`llama.cpp` Control Vector GGUF v3 exporter)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from wsi.gguf_cvec import (
    export_moipatch_to_cvec_gguf,
    export_zbus_to_cvec_gguf,
    read_control_vector_gguf,
    write_control_vector_gguf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LLAMA_SYCO_PATCH = REPO_ROOT / "patches" / "llama32_3b_syco_L14.moipatch"
QWEN4_ZBUS_V2 = REPO_ROOT / "patches" / "qwen4_35b_a3b_overref_v2.zbus.safetensors"


def test_write_and_read_roundtrip(tmp_path: Path):
    rng = np.random.default_rng(0)
    v3 = rng.standard_normal(64).astype(np.float32)
    v7 = rng.standard_normal(64).astype(np.float32)
    out = write_control_vector_gguf(
        {3: v3, 7: v7},
        tmp_path / "toy.cvec.gguf",
        model_hint="llama",
        layer_count=16,
        scale=-2.0,
        name="toy_cvec",
    )
    info = read_control_vector_gguf(out)
    assert info["general_type"] == "controlvector"
    assert info["model_hint"] == "llama"
    assert info["layer_count"] == 16
    assert info["layers_1based"] == [4, 8]  # 0-based 3,7 -> 1-based 4,8
    assert info["hidden_size"] == 64
    assert np.allclose(info["vectors"][4], -2.0 * v3, atol=1e-6)
    assert np.allclose(info["vectors"][8], -2.0 * v7, atol=1e-6)


def test_export_real_llama32_sycophancy_moipatch(tmp_path: Path):
    assert LLAMA_SYCO_PATCH.is_file()
    out = export_moipatch_to_cvec_gguf(
        LLAMA_SYCO_PATCH,
        tmp_path / "llama32_3b_syco_L14.cvec.gguf",
        model_hint="llama",
        layer_count=28,
    )
    info = read_control_vector_gguf(out)
    assert info["general_type"] == "controlvector"
    assert info["model_hint"] == "llama"
    assert info["layer_count"] == 28
    assert info["layers_1based"] == [15]  # L14 (0-based) -> direction.15 (1-based)
    assert info["hidden_size"] == 3072
    assert abs(float(np.linalg.norm(info["vectors"][15])) - 1.0) < 1e-5


def test_export_real_qwen4_zbus_collapses_4way_hc(tmp_path: Path):
    assert QWEN4_ZBUS_V2.is_file()
    out = export_zbus_to_cvec_gguf(
        QWEN4_ZBUS_V2,
        tmp_path / "qwen4_v2.cvec.gguf",
        model_hint="qwen4moe",
        layer_count=40,
    )
    info = read_control_vector_gguf(out)
    assert info["general_type"] == "controlvector"
    assert info["model_hint"] == "qwen4moe"
    assert info["layer_count"] == 40
    assert info["layers_1based"] == list(range(15, 27))  # L14..L25 -> direction.15..26
    assert info["hidden_size"] == 2048  # collapsed from 8192 (4-way HC) -> 2048
