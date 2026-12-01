"""CPU unit tests for OuroEnergyEarlyExitWrapper (physical Pass-2 skip verification)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_ouro_modular_z_transformer import _ToyOuroLM

from scripts.experiment_ouro_energy_early_exit import (
    OuroEnergyEarlyExitWrapper,
    _EarlyExitSignal,
    compute_energy_signals,
)
from scripts.experiment_ouro_modular_z_transformer import OuroSplitPassZTransformer


def test_physical_early_exit_skips_passes_2_and_3() -> None:
    torch.manual_seed(0)
    m = _ToyOuroLM(vocab=32, d=16, n_layers=6, total_ut_steps=4).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    bus = OuroSplitPassZTransformer(
        d_model=16, write_attn_layers=[1, 3, 5], d_side=16, n_side_layers=2, n_heads=4, d_ff=32
    ).eval()
    x = torch.randint(0, 32, (1, 5))

    # Count how many times layer 0 actually runs
    calls = {"n": 0}
    h = m.model.layers[0].register_forward_hook(lambda _m, _i, _o: calls.__setitem__("n", calls["n"] + 1))
    try:
        # 1. tau = 0.0 -> MUST physically exit after Pass 2 (only 2 calls to layer 0, not 4!)
        calls["n"] = 0
        with OuroEnergyEarlyExitWrapper(m, bus, margin_tau=0.0) as w:
            exited = False
            try:
                _ = m(x)
            except _EarlyExitSignal as sig:
                exited = True
                assert sig.logits_last.shape == (1, 32)
        assert exited is True
        assert calls["n"] == 2, f"Expected 2 passes, ran {calls['n']}"
        assert w.stats["exited_p2"] == 1 and w.stats["full_p4"] == 0

        # 2. tau = inf -> MUST run all 4 passes (4 calls to layer 0)
        calls["n"] = 0
        with OuroEnergyEarlyExitWrapper(m, bus, margin_tau=float("inf")) as w:
            out = m(x)
            assert out.logits.shape == (1, 5, 32)
        assert calls["n"] == 4
        assert w.stats["exited_p2"] == 0 and w.stats["full_p4"] == 1
        # 3. signal="neg_entropy" with tau=-10.0 -> MUST physically exit after Pass 2
        calls["n"] = 0
        with OuroEnergyEarlyExitWrapper(m, bus, margin_tau=-10.0, signal="neg_entropy") as w:
            exited = False
            try:
                _ = m(x)
            except _EarlyExitSignal as sig:
                exited = True
                assert sig.logits_last.shape == (1, 32)
        assert exited is True
        assert calls["n"] == 2
        assert w.stats["exited_p2"] == 1 and w.stats["full_p4"] == 0

        # 4. signal="neg_entropy" with tau=0.0 -> MUST run all 4 passes (entropy > 0 => -entropy < 0)
        calls["n"] = 0
        with OuroEnergyEarlyExitWrapper(m, bus, margin_tau=0.0, signal="neg_entropy") as w:
            out = m(x)
            assert out.logits.shape == (1, 5, 32)
        assert calls["n"] == 4
        assert w.stats["exited_p2"] == 0 and w.stats["full_p4"] == 1
    finally:
        h.remove()


def test_compute_energy_signals_ordering() -> None:
    sharp = torch.tensor([[10.0, 0.0, 0.0, 0.0]])
    flat = torch.tensor([[1.0, 0.9, 0.8, 0.7]])
    s_sharp = compute_energy_signals(sharp)
    s_flat = compute_energy_signals(flat)
    assert s_sharp["margin"].item() > s_flat["margin"].item()
    assert s_sharp["entropy"].item() < s_flat["entropy"].item()
    assert s_sharp["max_prob"].item() > s_flat["max_prob"].item()
