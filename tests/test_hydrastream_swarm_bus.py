"""CPU unit tests for HydraStream Bus Swarm (SwarmBusMixer + SwarmWrapper + Hybrid Math-in-Python verifier)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_hydrastream_continual_rsi import _ToyQwenLM

from scripts.experiment_hydrastream_continual_rsi import capture_qwen_read_half
from scripts.experiment_hydrastream_swarm_bus import (
    SwarmBusMixer,
    SwarmWrapper,
    check_math_python_solution,
    run_swarm_write_half,
)
from scripts.experiment_qwen3b_side_transformer_loop import SideTransformerLoopedBus


def test_swarm_wrapper_matches_write_half_and_grads_flow_only_to_mixer() -> None:
    torch.manual_seed(0)
    m = _ToyQwenLM(vocab=32, d=16, n_layers=8).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    b1 = SideTransformerLoopedBus(
        d_model=16, read_layers=[0, 2, 3], write_attn_layers=[4, 6],
        core_start=4, core_end=7, d_side=16, n_side_layers=2, n_heads=4, d_ff=32, max_passes=1,
    ).eval()
    b2 = SideTransformerLoopedBus(
        d_model=16, read_layers=[0, 2, 3], write_attn_layers=[4, 6],
        core_start=4, core_end=7, d_side=16, n_side_layers=2, n_heads=4, d_ff=32, max_passes=1,
    ).eval()
    with torch.no_grad():
        b1.attn_writers[0].weight.fill_(0.05)
        b1.out_proj.weight.fill_(0.05)
        b2.attn_writers[0].weight.fill_(-0.03)
        b2.out_proj.weight.fill_(0.04)
    for b in (b1, b2):
        for p in b.parameters():
            p.requires_grad_(False)

    mixer = SwarmBusMixer(d_side=16, n_buses=2, hidden=16, init_w=0.5)
    x = torch.randint(0, 32, (2, 6))
    att = torch.ones((2, 6), dtype=torch.long)

    cache = capture_qwen_read_half(m, x, att, read_layers=[0, 2, 3], split_layer=4)
    w_logits, w_tok = run_swarm_write_half(m, [b1, b2], mixer, cache, att, split_layer=4)
    assert w_tok.shape == (2, 6, 2)
    w_logits.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in mixer.parameters())
    assert all(p.grad is None for p in b1.parameters())

    with torch.no_grad():
        with SwarmWrapper(m, [b1, b2], mixer=mixer):
            full_logits = m(x, attention_mask=att).logits.float()
    assert float((w_logits.detach() - full_logits).abs().max().item()) < 1e-5


def test_hybrid_math_python_verifier() -> None:
    ok, ran = check_math_python_solution("```python\ndef solve():\n    return 6 * 7\n```", "42")
    assert ok is True and ran is True
    ok2, ran2 = check_math_python_solution("```python\ndef solve():\n    return 41\n```", "42")
    assert ok2 is False and ran2 is True
    ok3, ran3 = check_math_python_solution("not python", "42")
    assert ok3 is False and ran3 is False
