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


class _ToyTok:
    """Char-level toy tokenizer with the interface _train_arm uses."""

    pad_token_id = 0
    eos_token_id = 1

    def convert_tokens_to_ids(self, t: str) -> int:
        return 1

    def __call__(self, text: str, add_special_tokens: bool = False):
        return type("Enc", (), {"input_ids": [2 + (ord(c) % 30) for c in text]})()


def _toy_bus() -> SideTransformerLoopedBus:
    return SideTransformerLoopedBus(d_model=16, read_layers=[0, 2], core_start=3, core_end=6, write_attn_layers=[3, 5],
                                    max_passes=4, d_side=16, n_side_layers=2, n_heads=4, d_ff=32)


def test_train_arm_prose_guard_default_and_batches_unchanged() -> None:
    """prose_kl=1 is the default and logs a prose KL; prose_kl=0 logs none; the MLP-bus wrapper is refused."""
    import scripts.experiment_qwen3b_side_transformer_loop as st
    from scripts.experiment_qwen3b_split_depth_loop_tsweep import SplitDepthLoopedWrapper

    torch.manual_seed(0)
    m = _ToyCausalLM(vocab=32, d=16, n_layers=8).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    tok = _ToyTok()
    pairs = [(f"question {i} abc", f"answer {i} xyz") for i in range(12)]
    prose = [f"some ordinary prose text number {i} with words" for i in range(10)]

    res = {}
    for lam in (0.0, 1.0):
        torch.manual_seed(1)
        bus = _toy_bus()
        tr = st._train_arm(m, tok, bus, st.SideTransformerLoopedWrapper, 2, pairs, steps=4, bs=4, lr=1e-3, tag=f"t{lam}",
                           seed=5, max_ans_tok=16, prose_kl=lam, prose_pool=prose)
        res[lam] = tr
    assert res[0.0]["final_prose_kl"] is None and res[0.0]["prose_kl"] == 0.0
    assert res[1.0]["final_prose_kl"] is not None and res[1.0]["final_prose_kl"] >= 0.0
    import inspect
    assert inspect.signature(st._train_arm).parameters["prose_kl"].default == 1.0

    # the guard needs the side-transformer wrapper
    try:
        st._train_arm(m, tok, _toy_bus(), SplitDepthLoopedWrapper, 1, pairs, steps=1, bs=2, lr=1e-3, tag="x",
                      prose_pool=prose)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_prose_guard_base_pass_is_exact() -> None:
    """z_scale=0 + n_loops=1 inside a T=2 wrapper (the guard's base pass) gives exactly the unpatched model."""
    import scripts.experiment_qwen3b_side_transformer_loop as st

    torch.manual_seed(0)
    m = _ToyCausalLM(vocab=32, d=16, n_layers=8).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    tok = _ToyTok()
    prose = [f"plain prose sentence {i} goes here" for i in range(6)]
    bus = _toy_bus()
    x = torch.tensor([tok(prose[0]).input_ids])
    with torch.no_grad():
        base = m(x).logits
        with st.SideTransformerLoopedWrapper(m, bus, n_loops=2, grad_ckpt=False) as w:
            w.z_scale, w.n_loops = 0.0, 1
            ref = m(x).logits
            w.z_scale, w.n_loops = 1.0, 2
    assert float((base - ref).abs().max()) == 0.0
