"""CPU unit tests for modular z-Transformer cartridges + MBPP checker + L17 router."""
from __future__ import annotations

import torch

from scripts.experiment_qwen3b_modular_z_transformers import (
    _check_mbpp_solution,
    _extract_python_code,
    _fit_l17_router,
)


def test_mbpp_extractor_and_sandboxed_runner() -> None:
    raw = "Here is the solution:\n```python\ndef add(a, b):\n    return a + b\n```\nHope this helps!"
    code = _extract_python_code(raw)
    assert "def add" in code
    assert _check_mbpp_solution(code, ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"])
    assert not _check_mbpp_solution(code, ["assert add(2, 3) == 99"])
    # Infinite loop must safely time out as False
    assert not _check_mbpp_solution("while True:\n    pass", ["assert True"], timeout_s=0.3)


def test_l17_skill_router_separates_clusters() -> None:
    torch.manual_seed(0)
    c0 = torch.randn(30, 16) + torch.tensor([3.0] + [0.0] * 15)
    c1 = torch.randn(30, 16) + torch.tensor([0.0, 3.0] + [0.0] * 14)
    c2 = torch.randn(30, 16) + torch.tensor([0.0, 0.0, 3.0] + [0.0] * 13)
    X = torch.cat([c0, c1, c2], dim=0)
    y = torch.tensor([0] * 30 + [1] * 30 + [2] * 30, dtype=torch.long)
    router = _fit_l17_router(X, y, steps=200)
    acc = (router(X).argmax(dim=-1) == y).float().mean().item()
    assert acc >= 0.95
    assert router.size_kb_fp16() < 1.0
