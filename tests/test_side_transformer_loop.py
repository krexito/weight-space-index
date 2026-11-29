"""CPU unit tests for SideTransformerLoopedBus + SideTransformerLoopedWrapper.

Verifies:
  1. Exact causal KV-cache equivalence (prefill + token-by-token decode == full forward) WITH left-padding.
  2. Full gradient flow through tap_projs, side attention/MLP, pass_projs, attn_writers, loopres, out_proj.
  3. Exact zero-drift reversion when `z_scale=0.0` (0.0000 max diff vs unpatched model).
"""
from __future__ import annotations

import torch
import torch.nn as nn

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

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values=None,
        use_cache: bool = False,
    ):
        h = self.emb(input_ids)
        for blk in self.model.layers:
            h = blk(
                h,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
            )
        logits = self.lm_head(h)
        return type("Out", (), {"logits": logits})()


def test_side_transformer_kv_cache_matches_full_forward_with_left_padding() -> None:
    torch.manual_seed(7)
    bus = SideTransformerLoopedBus(
        d_model=16,
        read_layers=[0, 2],
        core_start=3,
        core_end=6,
        write_attn_layers=[3, 5],
        max_passes=4,
        d_side=16,
        n_side_layers=2,
        n_heads=4,
        d_ff=32,
    ).eval()

    B, T_full = 2, 7
    # Row 0 has 2 left-pad tokens; Row 1 has 0 pad tokens
    pad_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    pos_full = (pad_mask.long().cumsum(dim=1) - 1).clamp_min(0)
    hs_full = [torch.randn(B, T_full, 16), torch.randn(B, T_full, 16)]

    with torch.no_grad():
        z_full, _ = bus.compute_z(hs_full, pos_ids=pos_full, key_padding_mask=pad_mask, side_kv_caches=None)

        # Prefill first 4 tokens, then decode tokens 4, 5, 6 one by one
        z_pref, kv = bus.compute_z(
            [h[:, :4] for h in hs_full],
            pos_ids=pos_full[:, :4],
            key_padding_mask=pad_mask[:, :4],
            side_kv_caches=None,
        )
        outs = [z_pref]
        for step in range(4, T_full):
            z_step, kv = bus.compute_z(
                [h[:, step : step + 1] for h in hs_full],
                pos_ids=pos_full[:, step : step + 1],
                key_padding_mask=pad_mask[:, : step + 1],
                side_kv_caches=kv,
            )
            outs.append(z_step)
        z_inc = torch.cat(outs, dim=1)

    # Compare on all valid (non-pad) positions
    diff = (z_full[pad_mask] - z_inc[pad_mask]).abs().max().item()
    assert diff < 1e-5, f"KV cache mismatch vs full forward: max_diff={diff}"


def test_side_transformer_looped_gradients_and_zero_reversion() -> None:
    torch.manual_seed(0)
    m = _ToyCausalLM(vocab=32, d=16, n_layers=8).eval()
    for p in m.parameters():
        p.requires_grad_(False)

    bus = SideTransformerLoopedBus(
        d_model=16,
        read_layers=[0, 2],
        core_start=3,
        core_end=6,
        write_attn_layers=[3, 5],
        max_passes=4,
        d_side=16,
        n_side_layers=2,
        n_heads=4,
        d_ff=32,
    )
    x = torch.randint(0, 32, (2, 6))
    att = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)

    # 1. Exact zero reversion when z_scale=0.0
    with torch.no_grad():
        base_logits = m(x, attention_mask=att).logits
        with SideTransformerLoopedWrapper(m, bus, n_loops=1, grad_ckpt=False, z_scale=0.0):
            z0_logits = m(x, attention_mask=att).logits
    assert float((base_logits - z0_logits).abs().max().item()) == 0.0

    # 2. Gradients at T=1 and T=3
    for T in (1, 3):
        bus.zero_grad(set_to_none=True)
        with SideTransformerLoopedWrapper(m, bus, n_loops=T, grad_ckpt=False):
            out = m(x, attention_mask=att)
            loss = out.logits.pow(2).mean()
            loss.backward()
        assert bus.out_proj.weight.grad is not None
        assert bus.attn_writers[0].weight.grad is not None
        assert bus.side_blocks[0].attn.qkv.weight.grad is not None
        assert bus.side_blocks[1].mlp.down_proj.weight.grad is not None
        assert bus.tap_projs[0][1].weight.grad is not None
        if T == 3:
            assert bus.pass_projs[2].weight.grad is not None
            assert bus.loopres.coda_bias.grad is not None
