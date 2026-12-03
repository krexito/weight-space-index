"""CPU unit tests for `Multi-Vault Composition` (disjoint split + 3-class Hard Top-1 TokenVaultGate)."""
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


def test_token_vault_gate_hard_top1_is_exclusive() -> None:
    gate = mv.TokenVaultGate(d_model=64, n_vaults=2, hard_top1=True)
    # Force distinct class winners across tokens
    with torch.no_grad():
        gate.proj.weight.zero_()
        gate.proj.bias.copy_(torch.tensor([0.0, 2.0, -1.0]))
    h = torch.randn(2, 10, 64)
    w_hard = gate(h, hard_top1=True)
    assert w_hard.shape == (2, 10, 2)
    assert torch.all(w_hard[..., 0] == 1.0)
    assert torch.all(w_hard[..., 1] == 0.0)
    # Soft mode sums <= 1
    w_soft = gate(h, hard_top1=False)
    assert torch.all(w_soft.sum(dim=-1) <= 1.0 + 1e-5)
