"""CPU unit tests for `HydraStream-Warp` (Pass 4 -> Pass 2 distillation, physical 2-pass skip, bit-exactness)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_ouro_modular_z_transformer import _ToyOuroLM

from scripts.experiment_ouro_modular_z_transformer import OuroSplitPassZTransformer
from scripts.experiment_ouro_pass_warp import (
    OuroWarpPhysicalWrapper,
    capture_p0_and_p4_teacher,
    ee,
    run_warp_p1_only,
)


def test_warp_p1_bit_exact_and_physical_2pass_execution() -> None:
    torch.manual_seed(0)
    m = _ToyOuroLM(vocab=32, d=16, n_layers=6, total_ut_steps=4).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    warp = OuroSplitPassZTransformer(
        d_model=16, write_attn_layers=[1, 3, 5], read_passes=(0,), write_passes=(1,),
        d_side=16, n_side_layers=2, n_heads=4, d_ff=32,
    )
    with torch.no_grad():
        warp.attn_writers[0].weight.fill_(0.05)
        warp.out_proj.weight.fill_(0.05)

    x = torch.randint(0, 32, (1, 6))
    att = torch.ones((1, 6), dtype=torch.long)

    # 1. Exact z=0 equivalence to Pass 2
    cache = capture_p0_and_p4_teacher(m, None, x, att)
    with torch.no_grad():
        w0 = run_warp_p1_only(m, warp, cache, att, z_scale=0.0)
        p2_ref = m.lm_head(cache["h_p1_base"]).float()
    assert float((w0 - p2_ref).abs().max().item()) < 1e-5

    # 2. Training forward runs ONLY 1 pass (layers[0] called ONCE!) and produces grads on warp
    calls = {"n": 0}
    hk = m.model.layers[0].register_forward_hook(lambda _m, _i, _o: calls.__setitem__("n", calls["n"] + 1))
    try:
        warp.zero_grad()
        w1 = run_warp_p1_only(m, warp, cache, att, z_scale=1.0)
        assert calls["n"] == 1
        w1.sum().backward()
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in warp.parameters())

        # 3. Physical inference wrapper with neg_entropy_tau=-inf runs EXACTLY 2 passes and matches w1[:, -1, :]!
        calls["n"] = 0
        with torch.no_grad():
            with OuroWarpPhysicalWrapper(m, warp, neg_entropy_tau=float("-inf")) as wrap:
                exited = False
                try:
                    _ = m(x, attention_mask=att)
                except ee._EarlyExitSignal as sig:
                    exited = True
                    assert float((sig.logits_last - w1[:, -1, :].detach()).abs().max().item()) < 1e-5
        assert exited is True and calls["n"] == 2
        assert wrap.stats["exited_p2"] == 1 and wrap.stats["full_p4"] == 0
    finally:
        hk.remove()
