"""CPU unit tests for wsi/editformer.py (Dual-Bus Editable Transformer)."""
from __future__ import annotations

import torch

from wsi.editformer import EditFormer, StandardTransformer, apply_rank1_edit, count_parameters, probe_hydra_retention


def test_editformer_zero_hydra_and_zero_content_drift_every_layer() -> None:
    torch.manual_seed(0)
    ef = EditFormer(vocab_size=64, d_content=64, d_control=16, n_layers=4, n_heads=4, d_ff=128, d_ctrl_ff=32, max_len=16)
    ef.eval()
    x = torch.randint(0, 64, (8, 10))
    u = torch.randn(16)
    u = u / u.norm()
    for L in range(4):
        probe = probe_hydra_retention(ef, x, L, u, eps=0.5)
        # Law 1 + Law 2 mathematical invariant: exact 1.0 retention and 0.0 content drift at EVERY layer!
        assert abs(probe["hydra_retention"] - 1.0) < 1e-3, f"L{L} hydra={probe}"
        assert probe["content_drift"] == 0.0, f"L{L} content_drift={probe}"


def test_standard_transformer_and_rank1_edit_shapes() -> None:
    torch.manual_seed(0)
    std = StandardTransformer(vocab_size=64, d_model=64, n_layers=4, n_heads=4, d_ff=128, max_len=16)
    std.eval()
    assert count_parameters(std) > 0
    x = torch.randint(0, 64, (4, 8))
    out = std(x)
    assert out.logits.shape == (4, 8, 64)
    w = std.editable_module(2).weight
    u = torch.randn(w.shape[0])
    w2 = apply_rank1_edit(w, u, alpha=1.0)
    assert w2.shape == w.shape
    # Projection onto u should be ~0 after alpha=1.0 rank-1 projection out
    uu = u.double() / u.double().norm()
    assert float((uu @ w2.double()).norm()) < 1e-5
