"""CPU unit tests for `HydraStream-KV v2` (`OuroKVAttnMLPBus` zero-init & interleaved KV+Block1)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_ouro_knowledge_cartridge as okc  # noqa: E402
import experiment_ouro_knowledge_kv_v2 as okv2  # noqa: E402


def test_ouro_kv_attn_mlp_bus_zero_init_deltas() -> None:
    bus = okv2.OuroKVAttnMLPBus(d_model=64, write_attn_layers=[0, 1], d_side=32, n_heads=4, d_ff=64, n_slots=16)
    h0 = torch.randn(2, 6, 64)
    h1 = torch.randn(2, 6, 64)
    z = bus.compute_z([h0, h1])
    zc = bus.pass_z_capped(z, 0)
    assert torch.allclose(bus.attn_delta(0, zc, torch.float32), torch.zeros_like(h0), atol=1e-6)
    assert torch.allclose(bus.mlp_delta(0, zc, torch.float32), torch.zeros_like(h0), atol=1e-6)


def test_balanced_pairs_zero_multihop() -> None:
    world = okc.build_fictional_world(seed=2026)
    pairs = okv2.build_balanced_isolated_pairs(world, seed=2026)
    assert len(pairs) > 700
    for p, a in pairs:
        assert "add" not in p.lower()
        assert "total cost" not in p.lower()
        assert "+" not in a
