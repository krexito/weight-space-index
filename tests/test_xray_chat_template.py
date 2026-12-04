"""CPU unit test for Python-rendered `apply_chat_template` (Qwen4Tokenizer) & numpy `u_ref_by_layer` in `_scan_bus_entanglement`."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from wsi.xray import _discover_xray_structure, _format_chat, _has_chat_template, _scan_bus_entanglement


class _DummyQwen4Tok:
    chat_template = None
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        out = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            out += "<|im_start|>assistant\n"
        return out


class _DummyBaseTok:
    chat_template = None

    def apply_chat_template(self, messages, **kwargs):
        raise ValueError("Cannot use apply_chat_template because tokenizer.chat_template is not set")


class _TinyBlock(nn.Module):
    def __init__(self, d: int = 16):
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(self, x):
        return self.lin(x)


class _TinyModel(nn.Module):
    def __init__(self, vocab: int = 32, d: int = 16, n_layers: int = 4):
        super().__init__()
        self.config = type("Cfg", (), {"model_type": "llama", "hidden_size": d, "num_hidden_layers": n_layers})()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_TinyBlock(d) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = self.embed(input_ids)
        for blk in self.layers:
            h = blk(h)
        return type("Out", (), {"logits": self.lm_head(h)})()


def test_python_chat_template_detection():
    q4 = _DummyQwen4Tok()
    base = _DummyBaseTok()
    assert _has_chat_template(q4) is True
    assert _has_chat_template(base) is False
    rendered = _format_chat(q4, [{"role": "user", "content": "Hello"}])
    assert "<|im_start|>user\nHello<|im_end|>" in rendered
    assert rendered.endswith("<|im_start|>assistant\n")


def test_bus_entanglement_accepts_numpy_u_ref():
    torch.manual_seed(0)
    m = _TinyModel().eval()
    tok = _DummyQwen4Tok()
    struct = _discover_xray_structure(m, tok, repo_id="tiny/qwen4-mock")
    assert struct.identity["has_chat_template"] is True
    cal_seqs = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10] for _ in range(4)]
    u_ref = {i: np.ones(16, dtype=np.float32) for i in range(4)}
    res = _scan_bus_entanglement(m, struct, tok, cal_seqs, u_ref, torch.device("cpu"), content_rank=4)
    assert res["bus_separation_score"] is not None
    assert 0.0 <= res["bus_separation_score"] <= 1.0
    assert all(v is not None for v in res["control_in_content_energy_8"])


def test_bus_entanglement_handles_hyper_connections_4x_width():
    """Block output of width 4*D (Qwen4 4-way HC) with D-dim u_ref must collapse cleanly."""
    torch.manual_seed(1)

    class _HCBlock(nn.Module):
        def __init__(self, d: int = 16, hc: int = 4):
            super().__init__()
            self.lin = nn.Linear(d * hc, d * hc)

        def forward(self, x):
            return self.lin(x)

    class _HCModel(nn.Module):
        def __init__(self, vocab: int = 32, d: int = 16, hc: int = 4, n_layers: int = 4):
            super().__init__()
            self.d, self.hc = d, hc
            self.config = type("Cfg", (), {"model_type": "qwen4_moe_text", "hidden_size": d, "num_hidden_layers": n_layers})()
            self.embed = nn.Embedding(vocab, d)
            self.layers = nn.ModuleList([_HCBlock(d, hc) for _ in range(n_layers)])
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            h = self.embed(input_ids).repeat(1, 1, self.hc)
            for blk in self.layers:
                h = blk(h)
            h_col = h.view(h.shape[0], h.shape[1], self.hc, self.d).mean(dim=2)
            return type("Out", (), {"logits": self.lm_head(h_col)})()

    m = _HCModel().eval()
    tok = _DummyQwen4Tok()
    struct = _discover_xray_structure(m, tok, repo_id="tiny/qwen4-hc")
    cal_seqs = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10] for _ in range(4)]
    u_ref = {i: np.ones(16, dtype=np.float32) for i in range(4)}
    res = _scan_bus_entanglement(m, struct, tok, cal_seqs, u_ref, torch.device("cpu"), content_rank=4)
    assert res["bus_separation_score"] is not None
    assert 0.0 <= res["bus_separation_score"] <= 1.0
