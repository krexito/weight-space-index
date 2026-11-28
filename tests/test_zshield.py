"""CPU unit tests for `wsi.zshield` (save/load, routed/always-on attach, nested VLM) & `bus_entanglement`."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

from wsi.xray import _discover_xray_structure, _scan_bus_entanglement
from wsi.zshield import PostQuantControlBus, ZShield


class _MiniBlock(nn.Module):
    def __init__(self, d: int = 16):
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.05 * torch.tanh(self.proj(x))


class _MiniLM(nn.Module):
    def __init__(self, n_layers: int = 6, d: int = 16, vocab: int = 32):
        super().__init__()
        self.config = SimpleNamespace(model_type="llama", num_hidden_layers=n_layers, hidden_size=d)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d)
        self.model.layers = nn.ModuleList([_MiniBlock(d) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache=False):
        x = self.model.embed_tokens(input_ids)
        for blk in self.model.layers:
            x = blk(x)
        return SimpleNamespace(logits=self.lm_head(x))


def test_zshield_save_load_and_routed_gate(tmp_path: Path):
    torch.manual_seed(0)
    m = _MiniLM(n_layers=6, d=16, vocab=32).eval()
    bus = PostQuantControlBus(d_model=16, tap_layers=[1, 3, 5], d_control=8, d_hidden=8)
    with torch.no_grad():
        bus.out_proj.weight.fill_(0.5)

    r_dir = torch.zeros(16)
    r_dir[0] = 1.0
    # High threshold so gate stays OFF, then very low threshold so gate fires ON
    shield_off = ZShield(bus, router_layer=3, router_dir=r_dir, router_thr=1e6, meta={"model": "mini"})
    p = tmp_path / "mini.zshield"
    shield_off.save(p)
    loaded = ZShield.load(p)
    assert loaded.has_router
    assert loaded.meta["model"] == "mini"

    x = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long)
    base_logits = m(x).logits

    # Routed OFF -> bit-identical to base!
    with loaded.attach(m, routed=True):
        off_logits = m(x).logits
    assert torch.allclose(base_logits, off_logits, atol=0.0, rtol=0.0)

    # Routed ON (thr = -1e6) -> modifies logits cleanly!
    loaded.router_thr = -1e6
    with loaded.attach(m, routed=True):
        on_logits = m(x).logits
    assert (on_logits - base_logits).abs().max().item() > 1e-3


def test_bus_entanglement_returns_valid_scores():
    torch.manual_seed(1)
    m = _MiniLM(n_layers=6, d=16, vocab=32).eval()
    tok = SimpleNamespace(pad_token_id=0, chat_template=None)
    struct = _discover_xray_structure(m, tok, "Toy/Mini")
    cal_seqs = [[1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14, 15, 16]]
    u_ref = {li: torch.randn(16) for li in range(6)}
    res = _scan_bus_entanglement(m, struct, tok, cal_seqs, u_ref, torch.device("cpu"), content_rank=4)
    assert len(res["control_in_content_energy_8"]) == 8
    assert 0.0 <= res["bus_separation_score"] <= 1.0
