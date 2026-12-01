"""CPU unit tests for OuroZMaxIterativeBus + OuroZMaxWrapper + paired_bootstrap_ci."""
from __future__ import annotations

import torch

from scripts.experiment_ouro_zmax_paired import (
    OuroZMaxIterativeBus,
    OuroZMaxWrapper,
    paired_bootstrap_ci,
)
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_ouro_modular_z_transformer import _ToyOuroLM


def test_ouro_zmax_acyclic_iterative_reread_and_grads() -> None:
    torch.manual_seed(0)
    m = _ToyOuroLM(vocab=32, d=16, n_layers=6, total_ut_steps=4).eval()
    for p in m.parameters():
        p.requires_grad_(False)

    bus = OuroZMaxIterativeBus(
        d_model=16,
        write_layers=[1, 3, 5],
        d_side=16,
        n_side_layers=2,
        n_heads=4,
        d_ff=32,
    )
    x = torch.randint(0, 32, (2, 6))
    att = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)

    # 1. Exact z=0 reversion
    with torch.no_grad():
        base_out = m(x, attention_mask=att).logits
        with OuroZMaxWrapper(m, bus, z_scale=0.0, record_pass_norms=True) as w0:
            z0_out = m(x, attention_mask=att).logits
            p0_base = [h.clone() for h in w0.pass_norm_outs]
    assert float((base_out - z0_out).abs().max().item()) == 0.0

    # 2. Non-zero writers -> passes 0 & 1 MUST stay bit-identical; passes 2 & 3 change!
    with torch.no_grad():
        bus.attn_writers[0].weight.fill_(0.05)
        bus.mlp_writers[0].weight.fill_(0.05)
        bus.out_proj.weight.fill_(0.05)
        with OuroZMaxWrapper(m, bus, z_scale=1.0, record_pass_norms=True) as w1:
            z1_out = m(x, attention_mask=att).logits
            p1_bus = [h.clone() for h in w1.pass_norm_outs]
    assert float((p0_base[0] - p1_bus[0]).abs().max().item()) == 0.0
    assert float((p0_base[1] - p1_bus[1]).abs().max().item()) == 0.0
    assert float((p0_base[2] - p1_bus[2]).abs().max().item()) > 0.0
    assert float((p0_base[3] - p1_bus[3]).abs().max().item()) > 0.0
    assert float((base_out - z1_out).abs().max().item()) > 0.0

    # 3. Full gradient flow through Stage 1, Stage 2 iterative re-read, Attn+MLP writers, and lm_head
    bus.zero_grad(set_to_none=True)
    with OuroZMaxWrapper(m, bus):
        loss = m(x, attention_mask=att).logits.pow(2).mean()
        loss.backward()
    assert bus.tap_projs[0][1].weight.grad is not None
    assert bus.side_blocks[0].attn.qkv.weight.grad is not None
    assert bus.reread_proj[1].weight.grad is not None
    assert bus.refine_block.attn.qkv.weight.grad is not None
    assert bus.attn_writers[0].weight.grad is not None
    assert bus.mlp_writers[0].weight.grad is not None
    assert bus.pass_projs[0].weight.grad is not None
    assert bus.pass_projs[1].weight.grad is not None
    assert bus.out_proj.weight.grad is not None


def test_paired_bootstrap_ci_sanity() -> None:
    a = [1] * 80 + [0] * 20
    b = [1] * 60 + [0] * 40
    res = paired_bootstrap_ci(a, b, n_boot=500, seed=0)
    assert res["delta_pts"] == 20.0
    assert res["wins"] == 20 and res["losses"] == 0
    assert res["ci95_pts"][0] > 10.0
