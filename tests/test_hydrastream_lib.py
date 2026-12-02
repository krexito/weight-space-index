"""CPU unit & toy-model tests for the 3-stream HydraStream-2D library bus (`z_lib`)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from wsi.hydrastream_lib import HydraStream3StreamLM, LibraryCartridge  # noqa: E402


def _make_toy_lm(vocab_size: int = 32, d_model: int = 16, n_layers: int = 2) -> HydraStream3StreamLM:
    torch.manual_seed(0)
    return HydraStream3StreamLM(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=4,
        d_ff=32,
        max_len=32,
        max_loops=2,
        lib_top_k=2,
        lib_min_score=0.0,
    )


def test_z_lib_bit_exact_when_disabled_or_untrained() -> None:
    lm = _make_toy_lm().eval()
    ids = torch.randint(0, 32, (2, 10))

    base_outs = lm.forward_all_loops(ids, width_pct=100, use_library=False)

    # Untrained books are zero-initialized at down_projs -> exact 0.0 diff even when active
    lm.library.add_book(LibraryCartridge("book_a", d_model=16, n_layers=2, d_ff=16))
    lm.library.add_book(LibraryCartridge("book_b", d_model=16, n_layers=2, d_ff=16))
    lib_outs = lm.forward_all_loops(ids, width_pct=100, use_library=True)

    for b_o, l_o in zip(base_outs, lib_outs):
        assert (b_o - l_o).abs().max().item() == 0.0

    # Abstention below min_score also yields exact 0.0 diff even with non-zero weights
    with torch.no_grad():
        lm.library.books[0].down_projs[0].weight.fill_(0.25)
    lm.library.router.min_score = 2.0  # cosine <= 1.0, so router always abstains
    abstain_outs = lm.forward_all_loops(ids, width_pct=100, use_library=True)
    for b_o, a_o in zip(base_outs, abstain_outs):
        assert (b_o - a_o).abs().max().item() == 0.0


def test_kv_cache_equivalence_with_3_streams() -> None:
    lm = _make_toy_lm().eval()
    b0 = LibraryCartridge("book_a", d_model=16, n_layers=2, d_ff=16)
    with torch.no_grad():
        b0.down_projs[0].weight.normal_(std=0.1)
    lm.library.add_book(b0)

    ids = torch.randint(0, 32, (1, 8))
    full_outs = lm.forward_all_loops(ids, width_pct=100, n_loops=2, force_book="book_a")

    # Incremental prefill (6 tokens) + decode (2 tokens) with force_book
    prefill, dec1, dec2 = ids[:, :6], ids[:, 6:7], ids[:, 7:8]
    kv_p0: list = [None, None]
    kv_p1: list = [None, None]

    # Prefill Pass 0 & Pass 1
    h0 = lm.tok_emb(prefill) + lm.pos_emb(torch.arange(6).unsqueeze(0))
    h0, zb0, zl0, kv_p0 = lm.run_pass(h0, None, pass_idx=0, width_pct=100, pass_kv=kv_p0, force_book="book_a")
    logits_p0 = lm.logits_from_streams(h0, zb0, zl0)

    h1, zb1, zl1, kv_p1 = lm.run_pass(h0, zb0, pass_idx=1, width_pct=100, pass_kv=kv_p1, force_book="book_a")
    logits_p1 = lm.logits_from_streams(h1, zb1, zl1)

    assert (logits_p0 - full_outs[0][:, :6]).abs().max().item() < 1e-5
    assert (logits_p1 - full_outs[1][:, :6]).abs().max().item() < 1e-5

    # Decode step at pos 6
    h_d1 = lm.tok_emb(dec1) + lm.pos_emb(torch.tensor([[6]]))
    h_d1, zb_d1, zl_d1, kv_p0 = lm.run_pass(h_d1, None, pass_idx=0, width_pct=100, pass_kv=kv_p0, force_book="book_a")
    h_d1_2, zb_d1_2, zl_d1_2, kv_p1 = lm.run_pass(
        h_d1, zb_d1, pass_idx=1, width_pct=100, pass_kv=kv_p1, force_book="book_a"
    )
    logits_d1 = lm.logits_from_streams(h_d1_2, zb_d1_2, zl_d1_2)
    assert (logits_d1 - full_outs[1][:, 6:7]).abs().max().item() < 1e-5


def test_isolated_book_training_and_multi_book_library_on_cpu() -> None:
    """Train 2 separate books on distinct toy rules with `h` + `z_base` frozen; verify routing & zero drift."""
    lm = _make_toy_lm(vocab_size=24, d_model=16, n_layers=2)
    # Book A rule: token 1 -> target 10; Book B rule: token 2 -> target 20
    book_a = LibraryCartridge("book_a", d_model=16, n_layers=2, d_ff=24)
    book_b = LibraryCartridge("book_b", d_model=16, n_layers=2, d_ff=24)
    lm.library.add_book(book_a)
    lm.library.add_book(book_b)
    lm.freeze_base()

    # Align book keys to the frozen hidden states of their domain triggers
    x_a = torch.tensor([[1, 3, 4, 5]])
    x_b = torch.tensor([[2, 6, 7, 8]])
    with torch.no_grad():
        lm.eval()
        # Capture frozen final layer_state for each domain
        def _route_vec(x: torch.Tensor) -> torch.Tensor:
            pos = torch.arange(x.shape[1]).unsqueeze(0)
            h = lm.tok_emb(x) + lm.pos_emb(pos) + lm.step_emb[0].view(1, 1, -1)
            zb = None
            for blk in lm.layers:
                h, zb, _ = blk(h, zb, width_pct=100)
            return (h + zb).mean(dim=1).squeeze(0)

        book_a.key.copy_(F.normalize(_route_vec(x_a), dim=-1))
        book_b.key.copy_(F.normalize(_route_vec(x_b), dim=-1))

    lm.train()
    # Train Book A alone
    opt_a = torch.optim.Adam(book_a.parameters(), lr=0.05)
    for _ in range(40):
        opt_a.zero_grad()
        outs = lm.forward_all_loops(x_a, n_loops=1, force_book="book_a")
        loss = F.cross_entropy(outs[-1][:, -1], torch.tensor([10]))
        loss.backward()
        # Base params must have no gradients
        for name, p in lm.named_parameters():
            if not name.startswith("library."):
                assert p.grad is None
        assert all(p.grad is None for p in book_b.parameters())
        opt_a.step()

    # Train Book B alone
    lm.zero_grad(set_to_none=True)
    opt_b = torch.optim.Adam(book_b.parameters(), lr=0.05)
    for _ in range(40):
        opt_b.zero_grad()
        outs = lm.forward_all_loops(x_b, n_loops=1, force_book="book_b")
        loss = F.cross_entropy(outs[-1][:, -1], torch.tensor([20]))
        loss.backward()
        assert all(p.grad is None for p in book_a.parameters())
        opt_b.step()

    # Evaluate routed library on both domains + base fallback
    lm.eval()
    with torch.no_grad():
        outs_a, meta_a = lm.forward_all_loops(x_a, n_loops=1, use_library=True, return_meta=True)
        outs_b, meta_b = lm.forward_all_loops(x_b, n_loops=1, use_library=True, return_meta=True)
        base_a = lm.forward_all_loops(x_a, n_loops=1, use_library=False)
        base_b = lm.forward_all_loops(x_b, n_loops=1, use_library=False)

    assert outs_a[-1][:, -1].argmax(dim=-1).item() == 10
    assert outs_b[-1][:, -1].argmax(dim=-1).item() == 20
    assert meta_a["weights"][0, 0] > meta_a["weights"][0, 1]
    assert meta_b["weights"][0, 1] > meta_b["weights"][0, 0]
    assert F.cross_entropy(outs_a[-1][:, -1], torch.tensor([10])) < F.cross_entropy(base_a[-1][:, -1], torch.tensor([10]))
    assert F.cross_entropy(outs_b[-1][:, -1], torch.tensor([20])) < F.cross_entropy(base_b[-1][:, -1], torch.tensor([20]))
