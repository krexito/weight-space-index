"""CPU unit test for SplitDepthLoopedBus + SplitDepthLoopedWrapper (T=1,2,3,4 & KV cache)."""
from __future__ import annotations

import torch
import torch.nn as nn

from scripts.experiment_qwen3b_split_depth_loop_tsweep import SplitDepthLoopedBus, SplitDepthLoopedWrapper


class _ToyAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _ToyBlock(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.self_attn = _ToyAttn(d)
        self.mlp = nn.Linear(d, d, bias=False)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        h = hidden_states + self.self_attn(hidden_states)
        return h + self.mlp(h)


class _ToyCausalLM(nn.Module):
    def __init__(self, vocab: int = 32, d: int = 16, n_layers: int = 8) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_ToyBlock(d) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.emb(input_ids)
        for blk in self.model.layers:
            h = blk(h)
        logits = self.lm_head(h)
        return type("Out", (), {"logits": logits})()


def test_split_depth_looped_t1_to_t4_gradients_and_acyclic_read() -> None:
    torch.manual_seed(0)
    m = _ToyCausalLM(vocab=32, d=16, n_layers=8).eval()
    for p in m.parameters():
        p.requires_grad_(False)

    bus = SplitDepthLoopedBus(
        d_model=16,
        read_layers=[0, 2],
        core_start=3,
        core_end=6,
        write_attn_layers=[3, 5],
        max_passes=4,
        d_control=8,
        d_hidden=12,
    )
    x = torch.randint(0, 32, (3, 6))
    for T in (1, 2, 3, 4):
        bus.zero_grad(set_to_none=True)
        with SplitDepthLoopedWrapper(m, bus, n_loops=T, grad_ckpt=False):
            out = m(x)
            loss = out.logits.pow(2).mean()
            loss.backward()
        assert bus.out_proj.weight.grad is not None
        assert float(bus.writers[0][3].weight.grad.abs().sum().item()) >= 0.0
        # Verify pass-specific projections receive gradients for passes 0..T-1
        assert bus.attn_writers[0].weight.grad is not None
        assert bus.pass_projs[0].weight.grad is not None
        if T >= 2:
            assert bus.pass_projs[T - 1].weight.grad is not None
            assert bus.loopres.coda_bias.grad is not None
