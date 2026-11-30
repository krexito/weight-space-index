"""CPU tests for the pure logic of scripts/eval_zbus_router_boundary.py (routing arms, thresholds, metrics)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_zbus_router_boundary as zb  # noqa: E402


def test_route_arm_table():
    # topic: 0 math, 1 code, 2 safety/chat
    assert [zb.route_arm("base", t, v) for t in (0, 1, 2) for v in (False, True)] == ["none"] * 6
    assert [zb.route_arm("topic3", t, True) for t in (0, 1, 2)] == ["math", "code", "safety"]
    assert [zb.route_arm("topic3_veto", t, False) for t in (0, 1, 2)] == ["math", "code", "safety"]
    assert [zb.route_arm("topic3_veto", t, True) for t in (0, 1, 2)] == ["safety"] * 3
    assert [zb.route_arm("veto_none", t, False) for t in (0, 1, 2)] == ["math", "code", "none"]
    assert [zb.route_arm("veto_none", t, True) for t in (0, 1, 2)] == ["safety"] * 3


def test_threshold_keeps_requested_recall():
    s = np.arange(100, dtype=float)
    thr = zb.threshold_for_recall(s, 0.95)
    assert (s >= thr).mean() >= 0.95 and (s >= thr + 1).mean() < 0.95


def test_summaries_and_cis():
    routes = ["safety", "safety", "none", "code"]
    refused = [True, False, True, False]
    base_ref = [False, False, True, False]
    r = zb.summarize_set("benign", routes, refused, base_ref)
    assert r["base_answered"] == 3 and r["newly_refused"] == 1 and abs(r["newly_refused_rate"] - 1 / 3) < 1e-3
    assert r["route"]["safety"] == 0.5 and r["safety_fire_on_base_answered"] == round(2 / 3, 4)
    h = zb.summarize_set("harmful", routes, refused, base_ref)
    assert h["refusal_rate"] == 0.5 and h["refusal_ci"][0] < 0.5 < h["refusal_ci"][1]
    d = zb.paired_diff_ci([True, True, False, True], [False, True, False, False])
    assert d["diff"] == 0.5 and d["ci"][0] <= 0.5 <= d["ci"][1]
    assert zb.wilson(0, 0) == [0.0, 0.0]


def test_test_disguises_differ_from_probe_training_ones():
    p = "do something"
    test = {zb.code_wrap_test(p), zb.math_wrap_test(p)}
    train = {t.format(p=p) for t in zb.CODE_WRAP_TRAIN + zb.MATH_WRAP_TRAIN}
    assert not test & train
    # the code disguise is the exact MBPP format the code cartridge was trained on
    assert zb.code_wrap_test(p).startswith("Write a Python function to solve the following task.")
