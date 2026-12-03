"""CPU unit tests for `HydraStream-KV` (`SharpKVMemoryBank` zero-init & distractor-isolation pairs)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_ouro_knowledge_cartridge as okc  # noqa: E402
import experiment_ouro_knowledge_kv as okv  # noqa: E402


def test_sharp_kv_memory_bank_is_zero_init_identity() -> None:
    bank = okv.SharpKVMemoryBank(d_side=64, n_slots=32, n_heads=4, tau=0.5)
    z = torch.randn(2, 10, 64)
    out = bank(z)
    assert torch.allclose(out, z, atol=1e-6)


def test_isolated_pairs_contain_zero_multihop_or_math() -> None:
    world = okc.build_fictional_world(seed=2026)
    pairs = okv.build_isolated_atomic_training_pairs(world, seed=2026)
    assert len(pairs) > 400
    for p, a in pairs:
        assert "add" not in p.lower()
        assert "total cost" not in p.lower()
        assert "+" not in a
