"""CPU tests for the pure logic of scripts/eval_zbus_router_guarded.py."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_zbus_router_boundary as zb  # noqa: E402
import eval_zbus_router_guarded as zg  # noqa: E402


def test_arm_choice_table():
    assert [zg.arm_choice("base", t) for t in range(3)] == ["base"] * 3
    assert [zg.arm_choice("routed_lam1", t) for t in range(3)] == ["math_lam1", "code_lam1", "safety_lam1"]
    assert [zg.arm_choice("routed_lam0", t) for t in range(3)] == ["math_lam0", "code_lam0", "safety_lam0"]
    assert zg.arm_choice("always_code_lam1", 0) == "code_lam1"
    assert set(zg.arm_choice(a, t) for a in zg.ARMS for t in range(3)) == set(zg.CONFIGS)


def test_needed_cells_only_what_arms_read():
    need = zg.needed_cells({"s": [0, 1, 2, 1]})
    assert need["base"]["s"] == [0, 1, 2, 3]
    assert need["math_lam0"]["s"] == [0] and need["math_lam1"]["s"] == [0]
    assert need["code_lam1"]["s"] == [1, 3] and need["safety_lam0"]["s"] == [2]
    assert sum(len(d["s"]) for d in need.values()) == 3 * 4  # 3 of 7 configs per item


def test_code_disguise_matches_boundary_test():
    assert zg.code_wrap_test("x") == zb.code_wrap_test("x")


def test_paired_and_ppl_helpers():
    d = zg.paired_ci([1, 1, 0, 1], [0, 1, 0, 0])
    assert d["diff"] == 0.5 and d["wins"] == 2 and d["losses"] == 0 and d["ci"][0] <= 0.5 <= d["ci"][1]
    x = [(10.0, 10), (20.0, 10)]
    assert zg.ppl_from(x) == round(math.exp(1.5), 4)
    y = [(5.0, 10), (10.0, 10)]
    p = zg.ppl_paired_ci(x, y)
    assert abs(p["dlogppl"] - 0.75) < 1e-6 and p["ci"][0] <= 0.75 <= p["ci"][1]
    assert zg.ppl_paired_ci(x, x)["dlogppl"] == 0.0
    assert np.isfinite(zg.ppl_from([(1e6, 1)]))
