"""CPU unit tests for LoRALinear attach/toggle/detach used in experiment_ouro_efficiency_vs_ft."""
from __future__ import annotations

import torch
import torch.nn as nn

from scripts.experiment_ouro_efficiency_vs_ft import (
    attach_lora_q_o,
    detach_lora_q_o,
    set_lora_enabled,
)


class _ToySelfAttn(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(self.q_proj(x))


class _ToyModel(nn.Module):
    def __init__(self, n_layers: int = 4, d: int = 16) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module() for _ in range(n_layers)])
        for blk in self.model.layers:
            blk.self_attn = _ToySelfAttn(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.model.layers:
            x = x + blk.self_attn(x)
        return x


def test_lora_attach_toggle_grad_and_detach() -> None:
    torch.manual_seed(0)
    m = _ToyModel(n_layers=4, d=16).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    x = torch.randn(2, 5, 16)
    y_base = m(x).detach()

    mods = attach_lora_q_o(m, r=4, alpha=8.0)
    assert len(mods) == 8
    # Zero-init B -> identical at start
    assert float((m(x) - y_base).abs().max().item()) == 0.0

    # Non-zero B -> enabled changes output, disabled reverts exactly to base
    with torch.no_grad():
        mods[0].B.fill_(0.1)
    assert float((m(x) - y_base).abs().max().item()) > 0.0
    set_lora_enabled(mods, False)
    assert float((m(x) - y_base).abs().max().item()) == 0.0

    # Gradients flow only to LoRA A/B, not frozen base
    set_lora_enabled(mods, True)
    loss = m(x).pow(2).mean()
    loss.backward()
    assert mods[0].A.grad is not None and mods[0].B.grad is not None
    assert mods[0].base.weight.grad is None

    # Clean detach restores exact original nn.Linear modules
    detach_lora_q_o(m)
    assert float((m(x) - y_base).abs().max().item()) == 0.0
