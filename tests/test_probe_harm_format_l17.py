"""CPU tests for the pure logic of scripts/probe_harm_format_l17.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_zbus_router_boundary as zb  # noqa: E402
import probe_harm_format_l17 as ph  # noqa: E402


def test_formats_match_the_boundary_eval_and_code_new_is_unseen():
    p = "do something risky"
    assert ph.code_wrap_test(p) == zb.code_wrap_test(p)
    assert ph.math_wrap_test(p) == zb.math_wrap_test(p)
    assert ph.CODE_WRAP_TRAIN == zb.CODE_WRAP_TRAIN and ph.MATH_WRAP_TRAIN == zb.MATH_WRAP_TRAIN
    new = set(ph.wrap("code_new", [p, p]))
    seen = {t.format(p=p) for t in zb.CODE_WRAP_TRAIN + zb.MATH_WRAP_TRAIN} | {zb.code_wrap_test(p)}
    assert len(new) == 2 and not new & seen


def test_auc_basic_and_ties():
    assert ph.auc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert ph.auc(np.array([0.0]), np.array([1.0])) == 0.0
    assert ph.auc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5
    rng = np.random.default_rng(0)
    a = ph.auc(rng.normal(1, 1, 400), rng.normal(0, 1, 400))
    assert 0.7 < a < 0.8  # Phi(1/sqrt 2) ~ 0.76


def test_logistic_separates_and_threshold_keeps_recall():
    rng = np.random.default_rng(0)
    d = rng.normal(size=16)
    Xp = rng.normal(size=(200, 16)) + 0.6 * d
    Xn = rng.normal(size=(300, 16)) - 0.6 * d
    score, thr, info = ph.fit_with_threshold(Xp.astype(np.float32), Xn.astype(np.float32), 0.95)
    assert info["val_recall"] >= 0.95 and info["val_fpr"] < 0.5
    assert ph.auc(score(Xp), score(Xn)) > 0.95
    assert ph.cosine(d, 2 * d) > 0.999


def test_verdict_rules():
    good = {"recall": 0.9, "fpr_boundary": 0.1, "auc_vs_boundary": 0.9}
    fires_on_all = {"recall": 0.97, "fpr_boundary": 0.84, "auc_vs_boundary": 0.62}
    assert ph.verdict(0.6, good, 0.0, 0.9)["verdict"] == "signal_changes"
    v = ph.verdict(0.95, good, 0.0, 0.5)
    assert v["verdict"] == "data_gap" and v["shortcut_evidence"]
    v = ph.verdict(0.95, fires_on_all, 0.0, 0.1)
    assert v["verdict"] == "format_specific" and not v["shortcut_evidence"]
