"""CPU unit tests for OuroSplitPassZTransformer + OuroNativeZWrapper (native 4-pass looped model)."""
from __future__ import annotations

import torch
import torch.nn as nn

from scripts.experiment_ouro_modular_z_transformer import (
    OuroNativeZWrapper,
    OuroSplitPassZTransformer,
    _fit_router,
)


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.self_attn(x)
        return h + self.mlp(h)


class _ToyOuroLM(nn.Module):
    """Minimal mock of ByteDance/Ouro-2.6B: runs `layers` `total_ut_steps` times, calling `norm` each pass."""

    def __init__(self, vocab: int = 32, d: int = 16, n_layers: int = 6, total_ut_steps: int = 4) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.total_ut_steps = total_ut_steps
        self.model.embed_tokens = nn.Embedding(vocab, d)
        self.model.layers = nn.ModuleList([_ToyBlock(d) for _ in range(n_layers)])
        self.model.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        h = self.model.embed_tokens(input_ids)
        for _ in range(self.model.total_ut_steps):
            for blk in self.model.layers:
                h = blk(h)
            h = self.model.norm(h)
        logits = self.lm_head(h)
        return type("Out", (), {"logits": logits})()


def test_ouro_pass_split_acyclic_zero_reversion_and_grads() -> None:
    torch.manual_seed(0)
    m = _ToyOuroLM(vocab=32, d=16, n_layers=6, total_ut_steps=4).eval()
    for p in m.parameters():
        p.requires_grad_(False)

    bus = OuroSplitPassZTransformer(
        d_model=16,
        write_attn_layers=[1, 3, 5],
        read_passes=(0, 1),
        write_passes=(2, 3),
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
        with OuroNativeZWrapper(m, bus, z_scale=0.0, record_pass_norms=True) as w0:
            z0_out = m(x, attention_mask=att).logits
            p0_base = [h.clone() for h in w0.pass_norm_outs]
    assert float((base_out - z0_out).abs().max().item()) == 0.0

    # 2. Perturb bus weights non-zero -> passes 0 and 1 MUST stay bit-identical (acyclic hydra == 1.0!)
    with torch.no_grad():
        bus.attn_writers[0].weight.fill_(0.05)
        bus.out_proj.weight.fill_(0.05)
        with OuroNativeZWrapper(m, bus, z_scale=1.0, record_pass_norms=True) as w1:
            z1_out = m(x, attention_mask=att).logits
            p1_bus = [h.clone() for h in w1.pass_norm_outs]
    assert float((p0_base[0] - p1_bus[0]).abs().max().item()) == 0.0
    assert float((p0_base[1] - p1_bus[1]).abs().max().item()) == 0.0
    assert float((p0_base[2] - p1_bus[2]).abs().max().item()) > 0.0
    assert float((base_out - z1_out).abs().max().item()) > 0.0

    # 3. Full gradient flow through passes 2..3 and lm_head
    bus.zero_grad(set_to_none=True)
    with OuroNativeZWrapper(m, bus):
        loss = m(x, attention_mask=att).logits.pow(2).mean()
        loss.backward()
    assert bus.tap_projs[0][1].weight.grad is not None
    assert bus.tap_projs[1][1].weight.grad is not None
    assert bus.side_blocks[0].attn.qkv.weight.grad is not None
    assert bus.pass_projs[0].weight.grad is not None
    assert bus.pass_projs[1].weight.grad is not None
    assert bus.attn_writers[0].weight.grad is not None
    assert bus.out_proj.weight.grad is not None


def test_pass1_router_separates_skills() -> None:
    torch.manual_seed(1)
    X = torch.cat([torch.randn(20, 16) + 2.0, torch.randn(20, 16) - 2.0], dim=0)
    y = torch.tensor([0] * 20 + [1] * 20, dtype=torch.long)
    r = _fit_router(X, y, steps=150)
    assert (r(X).argmax(dim=-1) == y).float().mean().item() >= 0.95
