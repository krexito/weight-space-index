"""CPU unit test for `HydraStream-Warp v2` (`OuroPassWarpV2Bus` zero-init Attn+MLP writers)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_ouro_pass_warp_v2 as pw2  # noqa: E402


def test_warp_v2_bus_zero_init_deltas() -> None:
    bus = pw2.OuroPassWarpV2Bus(d_model=64, write_attn_layers=[0, 1], d_side=32, n_heads=4, d_ff=64)
    h0 = torch.randn(2, 8, 64)
    z = bus.compute_z([h0])
    zc = bus.pass_z_capped(z, 0)
    assert torch.allclose(bus.attn_delta(0, zc, torch.float32), torch.zeros_like(h0), atol=1e-6)
    assert torch.allclose(bus.mlp_delta(0, zc, torch.float32), torch.zeros_like(h0), atol=1e-6)
