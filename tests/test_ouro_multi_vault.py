"""CPU unit tests for `Multi-Vault Composition` (disjoint split + TokenVaultGate shapes)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_ouro_knowledge_cartridge as okc  # noqa: E402
import experiment_ouro_multi_vault as mv  # noqa: E402


def test_disjoint_vault_pairs_have_zero_cross_leakage() -> None:
    world = okc.build_fictional_world(seed=2026)
    price_pairs, tax_pairs = mv.build_disjoint_vault_pairs(world, seed=2026)
    assert len(price_pairs) > 200
    assert len(tax_pairs) > 200
    for p, a in price_pairs:
        assert "tax" not in p.lower() and "city" not in p.lower()
        assert "tax" not in a.lower() and "city" not in a.lower()
    for p, a in tax_pairs:
        assert "price" not in p.lower() and "cost" not in p.lower()
        assert "price" not in a.lower() and "cost" not in a.lower()


def test_token_vault_gate_outputs_unit_interval() -> None:
    gate = mv.TokenVaultGate(d_model=64, n_vaults=2)
    h = torch.randn(2, 10, 64)
    w = gate(h)
    assert w.shape == (2, 10, 2)
    assert torch.allclose(w, torch.full_like(w, 0.5), atol=1e-6)
