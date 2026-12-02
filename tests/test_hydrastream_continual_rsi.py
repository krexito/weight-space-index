"""CPU unit tests for Continual RSI on standard non-looped Transformer (`L0..17 -> L18..35` Shared-Read GRPO)."""
from __future__ import annotations

import torch
import torch.nn as nn

from scripts.experiment_hydrastream_continual_rsi import (
    capture_qwen_read_half,
    fit_dynamic_l17_router,
    run_qwen_write_half,
    score_code_reward,
)
from scripts.experiment_qwen3b_side_transformer_loop import (
    SideTransformerLoopedBus,
    SideTransformerLoopedWrapper,
)


class _ToyAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _ToyLayer(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.self_attn = _ToyAttn(d)
        self.mlp = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.self_attn(x)
        return h + self.mlp(h)


class _ToyQwenLM(nn.Module):
    def __init__(self, vocab: int = 32, d: int = 16, n_layers: int = 8) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d)
        self.model.layers = nn.ModuleList([_ToyLayer(d) for _ in range(n_layers)])
        self.model.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        h = self.model.embed_tokens(input_ids)
        for blk in self.model.layers:
            h = blk(h)
        h = self.model.norm(h)
        return type("Out", (), {"logits": self.lm_head(h)})()


def test_qwen_shared_read_write_half_bit_exact_and_skips_first_half() -> None:
    torch.manual_seed(0)
    m = _ToyQwenLM(vocab=32, d=16, n_layers=8).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    bus = SideTransformerLoopedBus(
        d_model=16, read_layers=[0, 2, 3], write_attn_layers=[4, 6],
        core_start=4, core_end=7, d_side=16, n_side_layers=2, n_heads=4, d_ff=32, max_passes=1,
    )
    with torch.no_grad():
        bus.attn_writers[0].weight.fill_(0.05)
        bus.out_proj.weight.fill_(0.05)

    x = torch.randint(0, 32, (2, 6))
    att = torch.ones((2, 6), dtype=torch.long)

    cache = capture_qwen_read_half(m, x, att, read_layers=[0, 2, 3], split_layer=4)

    # Verify layer 0 is NOT called during run_qwen_write_half!
    l0_calls = {"n": 0}
    l4_calls = {"n": 0}
    h0 = m.model.layers[0].register_forward_hook(lambda _m, _i, _o: l0_calls.__setitem__("n", l0_calls["n"] + 1))
    h4 = m.model.layers[4].register_forward_hook(lambda _m, _i, _o: l4_calls.__setitem__("n", l4_calls["n"] + 1))
    try:
        with torch.no_grad():
            w0 = run_qwen_write_half(m, bus, cache, att, split_layer=4, z_scale=0.0)
        assert l0_calls["n"] == 0 and l4_calls["n"] == 1
        assert float((w0 - cache["ref_logits"]).abs().max().item()) < 1e-5

        # z=1 forward + backward matches SideTransformerLoopedWrapper bit-exact!
        l0_calls["n"] = 0
        l4_calls["n"] = 0
        bus.zero_grad()
        w1 = run_qwen_write_half(m, bus, cache, att, split_layer=4, z_scale=1.0)
        assert l0_calls["n"] == 0 and l4_calls["n"] == 1
        w1.sum().backward()
        g_fast = [p.grad.clone() for p in bus.parameters() if p.grad is not None]

        bus.zero_grad()
        with SideTransformerLoopedWrapper(m, bus, n_loops=1, grad_ckpt=False, z_scale=1.0):
            full1 = m(x, attention_mask=att).logits.float()
        full1.sum().backward()
        g_full = [p.grad.clone() for p in bus.parameters() if p.grad is not None]

        assert float((w1.detach() - full1.detach()).abs().max().item()) < 1e-5
        assert len(g_fast) == len(g_full) and len(g_fast) > 0
        for gf, gfu in zip(g_fast, g_full):
            assert float((gf - gfu).abs().max().item()) < 1e-4
    finally:
        h0.remove()
        h4.remove()


def test_dynamic_router_and_code_verifier() -> None:
    torch.manual_seed(0)
    f0 = torch.randn(16, 16) + torch.tensor([3.0] + [0.0] * 15)
    f1 = torch.randn(16, 16) + torch.tensor([0.0, 3.0] + [0.0] * 14)
    f2 = torch.randn(16, 16) + torch.tensor([0.0, 0.0, 3.0] + [0.0] * 13)
    r3 = fit_dynamic_l17_router([f0, f1, f2], steps=200)
    assert r3(f0).argmax(-1).eq(0).float().mean().item() > 0.9
    assert r3(f1).argmax(-1).eq(1).float().mean().item() > 0.9
    assert r3(f2).argmax(-1).eq(2).float().mean().item() > 0.9

    r_ok = score_code_reward("```python\ndef add(a, b):\n    return a + b\n```", ["assert add(2, 3) == 5"])
    r_bad = score_code_reward("```python\ndef add(a, b):\n    return a - b\n```", ["assert add(2, 3) == 5"])
    assert r_ok == 1.1 and r_bad == 0.1
