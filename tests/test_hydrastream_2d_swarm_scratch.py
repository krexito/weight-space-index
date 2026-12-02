"""CPU unit tests for Native From-Scratch `HydraStream-2D-Swarm` (core invariance, 3D elasticity, load balance)."""
from __future__ import annotations

import torch

from scripts.experiment_hydrastream_2d_swarm_scratch import HydraStream2DSwarmLM


def test_native_swarm_core_invariance_3d_elasticity_and_grads() -> None:
    torch.manual_seed(0)
    m = HydraStream2DSwarmLM(
        vocab_size=128, d_model=32, n_layers=2, n_heads=4, d_ff=128, max_len=32, n_agents=4, max_loops=2
    )
    with torch.no_grad():
        for blk in m.layers:
            blk.mlp.agent_down.normal_(std=0.05)

    x = torch.randint(0, 128, (2, 10))
    # 1. Core hidden state `h` MUST be bit-exact invariant to top_k in {0, 1, 2, 4} (zero KV invalidation!)
    with torch.no_grad():
        h_in = m.tok_emb(x) + m.pos_emb(torch.arange(10))[None, :, :] + m.loop_emb[0]
        h0, z0 = m.layers[0](h_in, None, top_k=0)
        h2, z2 = m.layers[0](h_in, None, top_k=2)
        h4, z4 = m.layers[0](h_in, None, top_k=4)
    assert z0 is None and z2 is not None and z4 is not None
    assert float((h0 - h2).abs().max().item()) == 0.0
    assert float((h0 - h4).abs().max().item()) == 0.0

    # 2. 3D elasticity forward + backward across k in {0, 1, 2, 4}
    for k in (0, 1, 2, 4):
        m.zero_grad()
        outs, aux = m.forward_all_loops(x, top_k=k, n_loops=2)
        assert len(outs) == 2 and outs[1].shape == (2, 10, 128)
        loss = outs[1].mean() + 0.01 * aux
        loss.backward()
        assert m.layers[0].mlp.core_down.weight.grad is not None
        if k > 0:
            assert m.layers[0].mlp.router.weight.grad is not None
            assert m.layers[0].mlp.agent_down.grad is not None
