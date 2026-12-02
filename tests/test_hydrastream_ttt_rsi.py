"""CPU unit tests for `TTT-HydraStream-RSI` schedule & unsupervised consensus logic."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_hydrastream_ttt_rsi as ttt_rsi  # noqa: E402


def test_generation_schedule_decays_lr_and_raises_kl() -> None:
    sched = ttt_rsi.build_generation_schedule(4)
    assert len(sched) == 4
    lrs = [s["lr"] for s in sched]
    kls = [s["kl_beta"] for s in sched]
    assert lrs[0] > lrs[1] > lrs[2] > lrs[3] > 0
    assert kls[0] < kls[1] < kls[2] < kls[3]
