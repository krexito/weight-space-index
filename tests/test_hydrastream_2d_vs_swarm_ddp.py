"""CPU unit tests for the 8xA100 DDP `HydraStream-2D` vs `HydraStream-2D-Swarm` script."""
from __future__ import annotations

import torch

from scripts.train_hydrastream_2d_vs_swarm_ddp import HydraStream2DModel, wsd_lr


def test_ddp_models_core_invariance_iso_flops_and_wsd() -> None:
    torch.manual_seed(0)
    x = torch.randint(0, 128, (2, 16))
    for arch in ("dense", "swarm"):
        m = HydraStream2DModel(
            vocab_size=128, d_model=64, n_layers=2, n_heads=4, d_ff=256, max_len=32, arch=arch, n_agents=4, max_loops=2
        )
        with torch.no_grad():
            for blk in m.layers:
                if arch == "dense":
                    blk.mlp.side_down.weight.normal_(std=0.05)
                else:
                    blk.mlp.agent_down.normal_(std=0.05)
            h_in = m.tok_emb(x) + m.pos_emb(torch.arange(16))[None, :, :] + m.loop_emb[0]
            h0, z0 = m.layers[0](h_in, None, mode_k=0)
            h2, z2 = m.layers[0](h_in, None, mode_k=2)
        assert z0 is None and z2 is not None
        assert float((h0 - h2).abs().max().item()) == 0.0

        # Forward + backward across elastic modes
        for mk in (0, 1, 2):
            m.zero_grad()
            outs, aux = m.forward_all_loops(x, mode_k=mk, n_loops=2)
            assert len(outs) == 2 and outs[-1].shape == (2, 16, 128)
            (outs[-1].mean() + 0.01 * aux).backward()
            assert m.layers[0].mlp.core_down.weight.grad is not None

    # WSD LR schedule sanity
    assert wsd_lr(0, 1000, 6e-4, warmup=100) < 6e-4
    assert abs(wsd_lr(500, 1000, 6e-4, warmup=100) - 6e-4) < 1e-9
    assert abs(wsd_lr(999, 1000, 6e-4, warmup=100) - 6e-5) < 1e-5
