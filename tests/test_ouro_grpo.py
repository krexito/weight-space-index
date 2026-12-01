"""CPU unit tests for HydraStream Shared-Read GRPO (bit-exactness, 2-pass skip, and GRPO loss)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_ouro_modular_z_transformer import _ToyOuroLM

from scripts.experiment_ouro_grpo import (
    capture_ref_and_read_half,
    compute_grpo_loss,
    gather_token_logprobs,
    run_hydrastream_write_half,
    score_gsm8k_reward,
)
from scripts.experiment_ouro_modular_z_transformer import (
    OuroNativeZWrapper,
    OuroSplitPassZTransformer,
)


def test_shared_read_write_half_bit_exact_and_skips_passes_0_1() -> None:
    torch.manual_seed(0)
    m = _ToyOuroLM(vocab=32, d=16, n_layers=6, total_ut_steps=4).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    bus = OuroSplitPassZTransformer(
        d_model=16, write_attn_layers=[1, 3, 5], read_passes=(0, 1), write_passes=(2, 3),
        d_side=16, n_side_layers=2, n_heads=4, d_ff=32,
    )
    # Give bus non-zero write weights so steering is active
    with torch.no_grad():
        bus.attn_writers[0].weight.fill_(0.05)
        bus.out_proj.weight.fill_(0.05)

    x = torch.randint(0, 32, (2, 8))
    att = torch.ones((2, 8), dtype=torch.long)

    # 1. Capture ref & read half
    cache = capture_ref_and_read_half(m, x, att)

    # Count actual calls to layer 0 during run_hydrastream_write_half
    calls = {"n": 0}
    hk = m.model.layers[0].register_forward_hook(lambda _m, _i, _o: calls.__setitem__("n", calls["n"] + 1))
    try:
        # 2. z=0 write half MUST match full 4-pass ref_logits bit-exact AND run only 2 passes!
        with torch.no_grad():
            w0 = run_hydrastream_write_half(m, bus, cache, att, z_scale=0.0)
        assert calls["n"] == 2, f"Expected 2 write passes, got {calls['n']}"
        assert float((w0 - cache["ref_logits"]).abs().max().item()) < 1e-5

        # 3. z=1 write half MUST match full 4-pass OuroNativeZWrapper bit-exact AND produce exact gradients!
        calls["n"] = 0
        bus.zero_grad()
        w1 = run_hydrastream_write_half(m, bus, cache, att, z_scale=1.0)
        assert calls["n"] == 2
        w1.sum().backward()
        grads_fast = [p.grad.clone() for p in bus.parameters() if p.grad is not None]

        calls["n"] = 0
        bus.zero_grad()
        with OuroNativeZWrapper(m, bus, z_scale=1.0):
            full1 = m(x, attention_mask=att).logits.float()
        assert calls["n"] == 4
        full1.sum().backward()
        grads_full = [p.grad.clone() for p in bus.parameters() if p.grad is not None]

        assert float((w1.detach() - full1.detach()).abs().max().item()) < 1e-5
        assert len(grads_fast) == len(grads_full) and len(grads_fast) > 0
        for gf, gfull in zip(grads_fast, grads_full):
            assert float((gf - gfull).abs().max().item()) < 1e-4
    finally:
        hk.remove()


def test_grpo_loss_and_reward() -> None:
    torch.manual_seed(1)
    logits_ref = torch.randn(4, 10, 32)
    logits_pol = logits_ref.clone().requires_grad_(True)
    ids = torch.randint(0, 32, (4, 10))
    mask = torch.zeros(4, 9, dtype=torch.bool)
    mask[:, 4:] = True
    adv = torch.tensor([1.0, -1.0, 1.0, -1.0])

    ref_lp = gather_token_logprobs(logits_ref, ids).detach()
    old_lp = ref_lp.clone()
    pol_lp = gather_token_logprobs(logits_pol, ids)
    loss, mean_kl, mean_ratio = compute_grpo_loss(pol_lp, old_lp, ref_lp, mask, adv, kl_beta=0.04)
    assert abs(mean_kl) < 1e-6
    assert abs(mean_ratio - 1.0) < 1e-6
    loss.backward()
    assert logits_pol.grad is not None and torch.isfinite(logits_pol.grad).all()

    assert score_gsm8k_reward("Therefore #### 42", "42") == 1.1
    assert score_gsm8k_reward("The answer is 42.", "42") == 1.0
    assert score_gsm8k_reward("#### 99", "42") == 0.1
    assert score_gsm8k_reward("no idea", "42") == 0.0
