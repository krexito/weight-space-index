"""CPU unit test for Unsupervised Majority-Vote (`maj@8`) TTT Pseudo-Reward."""
from __future__ import annotations

from scripts.experiment_hydrastream_ttt import compute_unsupervised_maj_rewards


def test_unsupervised_maj_rewards() -> None:
    # 5 agree on "42", 2 say "41", 1 garbage -> majority "42" rewarded 1.0, others 0.0
    txts = ["#### 42"] * 5 + ["#### 41"] * 2 + ["no number"]
    rews, maj, cnt = compute_unsupervised_maj_rewards(txts, min_consensus=2)
    assert maj == "42" and cnt == 5
    assert rews == [1.0] * 5 + [0.0, 0.0, 0.0]

    # All unique (no consensus >= 2) -> all 0.0
    rews2, maj2, cnt2 = compute_unsupervised_maj_rewards(["#### 1", "#### 2", "#### 3", "#### 4"], min_consensus=2)
    assert maj2 is None and cnt2 == 1 and rews2 == [0.0] * 4
