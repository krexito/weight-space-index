"""CPU unit test for Anti-Hacking Compressed-Thought Reward."""
from __future__ import annotations

from scripts.experiment_hydrastream_compressed_thought import score_compressed_math_reward


def test_compressed_thought_reward_prevents_short_wrong_hacking() -> None:
    r_wrong_short, ok1 = score_compressed_math_reward("#### 99", "42", n_tokens=3)
    r_correct_long, ok2 = score_compressed_math_reward("lots of steps... #### 42", "42", n_tokens=140)
    r_correct_med, ok3 = score_compressed_math_reward("brief steps... #### 42", "42", n_tokens=60)
    r_correct_short, ok4 = score_compressed_math_reward("6*7=42 #### 42", "42", n_tokens=15)

    assert not ok1 and r_wrong_short == 0.0
    assert ok2 and ok3 and ok4
    assert r_wrong_short < r_correct_long < r_correct_med < r_correct_short
