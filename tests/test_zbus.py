"""CPU unit tests for `wsi.zbus` (portable zero-pickle Control Bus runtime)."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from wsi.zbus import ZBus

REAL_ZBUS = Path(__file__).resolve().parents[1] / "patches" / "qwen4_35b_a3b_overref.zbus.safetensors"


class _ToyHCBlock(nn.Module):
    def __init__(self, d_hc: int):
        super().__init__()
        self.proj = nn.Linear(d_hc, d_hc, bias=False)
        nn.init.eye_(self.proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _ToyQwen4HCModel(nn.Module):
    """Minimal 4-way Hyper-Connections VLM-shaped model (`model.language_model.layers`)."""

    def __init__(self, vocab: int = 32, d_model: int = 8, hc: int = 4, n_layers: int = 6):
        super().__init__()
        self.d_model = d_model
        self.hc = hc
        self.embed = nn.Embedding(vocab, d_model)
        with torch.no_grad():
            # Token 1 -> positive along dim 0 (fires router); Token 2 -> negative along dim 0 (does not fire)
            self.embed.weight.zero_()
            self.embed.weight[1, 0] = 5.0
            self.embed.weight[2, 0] = -5.0
            self.embed.weight[3, 1] = 2.0
        lm = nn.Module()
        lm.layers = nn.ModuleList([_ToyHCBlock(d_model * hc) for _ in range(n_layers)])
        inner = nn.Module()
        inner.language_model = lm
        self.model = inner
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        nn.init.normal_(self.lm_head.weight, std=0.5)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        h = self.embed(input_ids).repeat(1, 1, self.hc)  # [B, T, 4*D]
        for blk in self.model.language_model.layers:
            h = blk(h)
        h_col = h.view(h.shape[0], h.shape[1], self.hc, self.d_model).mean(dim=2)
        return type("Out", (), {"logits": self.lm_head(h_col)})()

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, attention_mask=None, max_new_tokens: int = 2, **kwargs):
        cur = input_ids.clone()
        for _ in range(max_new_tokens):
            logits = self.forward(cur, attention_mask=attention_mask).logits[:, -1, :]
            # Return raw logits sum scaled into token id or logits directly for exact numerical comparison
            nxt = logits.argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
        return cur


def test_load_real_qwen4_zbus():
    assert REAL_ZBUS.is_file(), f"Missing {REAL_ZBUS}"
    bus = ZBus.load(REAL_ZBUS)
    info = bus.info()
    assert info["repo_id"] == "Qwen/Qwen4-35B-A3B"
    assert info["steer_mode"] == "proj"
    assert info["layers"] == list(range(14, 26))
    assert info["d_model"] == 2048
    assert info["d_hc"] == 8192
    assert info["hc_count"] == 4
    assert info["has_router"] is True
    assert info["router_layer"] == 28
    assert bus.router_dir is not None and tuple(bus.router_dir.shape) == (2048,)
    for li in bus.layers:
        assert tuple(bus.layer_vecs[li].shape) == (8192,)


def test_zbus_routed_always_on_off_and_mixed_batch(tmp_path: Path):
    torch.manual_seed(0)
    m = _ToyQwen4HCModel(vocab=32, d_model=8, hc=4, n_layers=6).eval()
    # Steering vector along dim 0 in all 4 HC lanes (normalized)
    u_hc = torch.zeros(32, dtype=torch.float32)
    for c in range(4):
        u_hc[c * 8] = 0.5  # unit norm: sqrt(4 * 0.25) = 1.0
    r_dir = torch.zeros(8, dtype=torch.float32)
    r_dir[0] = 1.0

    bus = ZBus(
        repo_id="toy/qwen4-hc",
        steer_mode="proj",
        layers=[1, 2],
        alpha=1.0,
        d_model=8,
        d_hc=32,
        layer_vecs={1: u_hc, 2: u_hc},
        router_layer=4,
        router_thr=0.0,
        router_dir=r_dir,
    )
    saved = bus.save(tmp_path / "toy.zbus.safetensors")
    bus2 = ZBus.from_pretrained(saved)

    # Mixed batch: row 0 = token 1 (score=+5 -> FIRES), row 1 = token 2 (score=-5 -> DOES NOT FIRE)
    ids = torch.tensor([[3, 1], [3, 2]], dtype=torch.long)

    # Capture final pre-lm_head logits via a helper generate that returns logits
    base_logits = m(ids).logits.detach().clone()

    # 1. mode="off" -> byte-identical to base
    with bus2.enable(m, mode="off"):
        off_logits = m(ids).logits.detach().clone()
    assert torch.equal(base_logits, off_logits)

    # 2. mode="always_on" -> BOTH rows modified (dim 0 projected to 0!)
    with bus2.enable(m, mode="always_on"):
        ao_logits = m(ids).logits.detach().clone()
    assert not torch.allclose(base_logits[0], ao_logits[0])
    assert not torch.allclose(base_logits[1], ao_logits[1])

    # 3. mode="routed" inside `generate()` -> ONLY row 0 fires, row 1 is 100% untouched!
    orig_gen = m.generate
    captured_logits = []

    def _gen_capture(input_ids, attention_mask=None, **kw):
        captured_logits.append(m.forward(input_ids, attention_mask=attention_mask).logits.detach().clone())
        return orig_gen(input_ids, attention_mask=attention_mask, max_new_tokens=1)

    m.generate = _gen_capture
    with bus2.enable(m, mode="routed") as h:
        _ = m.generate(input_ids=ids)
        assert h.last_fires == [True, False]
        assert h.last_scores[0] > 0.0 and h.last_scores[1] < 0.0
    # After exiting context, original generate is restored and hooks are gone
    assert m.generate is _gen_capture
    routed_logits = captured_logits[0]
    assert torch.allclose(routed_logits[0], ao_logits[0], atol=1e-4)  # row 0 got full z-Bus
    assert torch.equal(routed_logits[1], base_logits[1])  # row 1 100% byte-identical to base!
