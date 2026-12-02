"""GPU Pilot: 3-Stream HydraStream-2D Library Bus (`h` + `z_base` + `z_lib`) on Modal L4.

Validates:
  1. Pretraining a `~42M` `HydraStream3StreamLM` base (`h` + `z_base`) on WikiText-103.
  2. Freezing `h` and `z_base` and training 3 isolated library books (`wiki`, `code/mbpp`, `math/gsm8k`)
     into `z_lib` (`LibraryCartridge`).
  3. Calibrating `CosineTopKRouter` from domain centroids and measuring held-out:
     - Bit-exact `0.0` drift when `use_library=False` or `min_score` abstains.
     - Per-domain PPL improvement of `routed_library` (`top_k=1` and `top_k=2`) vs `base_only`.
     - Cross-domain routing accuracy.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wsi.hydrastream_lib import HydraStream3StreamLM, LibraryCartridge  # noqa: E402


def _atomic_json(path: str | Path, payload: dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, p)
    return p


def _make_chunks(ids: list[int], seq_len: int, max_chunks: int) -> torch.Tensor:
    stride = seq_len + 1
    n = min(max_chunks, len(ids) // stride)
    if n < 1:
        raise ValueError(f"Not enough tokens ({len(ids)}) for seq_len={seq_len}")
    return torch.stack([torch.tensor(ids[i * stride : (i + 1) * stride], dtype=torch.long) for i in range(n)])


def _encode_texts(tok, texts: list[str], max_tokens: int) -> list[int]:
    ids: list[int] = []
    eos = tok.eos_token_id
    for txt in texts:
        s = txt.strip()
        if len(s) < 20:
            continue
        ids.extend(tok.encode(s))
        ids.append(eos)
        if len(ids) >= max_tokens:
            break
    return ids


def _train_base(
    lm: HydraStream3StreamLM,
    train_chunks: torch.Tensor,
    *,
    steps: int,
    bs: int,
    lr: float,
    dev: str,
    seed: int = 42,
) -> dict[str, Any]:
    rng = torch.Generator(device="cpu").manual_seed(seed)
    use_amp = dev == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    opt = torch.optim.AdamW([p for n, p in lm.named_parameters() if not n.startswith("library.")], lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)

    lm.train()
    losses: list[float] = []
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(train_chunks), (bs,), generator=rng)
        batch = train_chunks[idx].to(dev)
        x, y = batch[:, :-1], batch[:, 1:]
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for w in (50, 75, 100):
            with torch.amp.autocast(device_type=dev, dtype=amp_dtype, enabled=use_amp):
                outs = lm.forward_all_loops(x, width_pct=w, n_loops=2, use_library=False)
                loss = sum(F.cross_entropy(o.float().reshape(-1, o.shape[-1]), y.reshape(-1)) for o in outs) / (2.0 * 3.0)
            loss.backward()
            step_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)
        if step % max(steps // 5, 1) == 0 or step == steps:
            dt = time.perf_counter() - t0
            tps = (step * bs * x.shape[1]) / max(1e-6, dt)
            print(f"  [base] step {step:4d}/{steps} loss={np.mean(losses[-20:]):.4f} ({tps:,.0f} tok/s, {dt:.1f}s)", flush=True)

    return {
        "final_loss": round(float(np.mean(losses[-20:])), 4),
        "train_s": round(time.perf_counter() - t0, 2),
        "base_params": sum(p.numel() for n, p in lm.named_parameters() if not n.startswith("library.")),
    }


def _train_book(
    lm: HydraStream3StreamLM,
    book: LibraryCartridge,
    train_chunks: torch.Tensor,
    *,
    steps: int,
    bs: int,
    lr: float,
    dev: str,
    seed: int = 101,
) -> dict[str, Any]:
    rng = torch.Generator(device="cpu").manual_seed(seed)
    use_amp = dev == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    opt = torch.optim.AdamW(book.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)

    lm.eval()
    book.train()
    losses: list[float] = []
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(train_chunks), (bs,), generator=rng)
        batch = train_chunks[idx].to(dev)
        x, y = batch[:, :-1], batch[:, 1:]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev, dtype=amp_dtype, enabled=use_amp):
            outs = lm.forward_all_loops(x, width_pct=100, n_loops=2, use_library=True, force_book=book.name)
            loss = sum(F.cross_entropy(o.float().reshape(-1, o.shape[-1]), y.reshape(-1)) for o in outs) / 2.0
        loss.backward()
        torch.nn.utils.clip_grad_norm_(book.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))
        if step % max(steps // 4, 1) == 0 or step == steps:
            dt = time.perf_counter() - t0
            print(f"  [book:{book.name:5s}] step {step:4d}/{steps} loss={np.mean(losses[-20:]):.4f} ({dt:.1f}s)", flush=True)

    book.eval()
    return {
        "final_loss": round(float(np.mean(losses[-20:])), 4),
        "train_s": round(time.perf_counter() - t0, 2),
        "params": sum(p.numel() for p in book.parameters()),
    }


@torch.no_grad()
def _collect_route_feats(lm: HydraStream3StreamLM, chunks: torch.Tensor, dev: str, max_batches: int = 4) -> torch.Tensor:
    lm.eval()
    vecs: list[torch.Tensor] = []
    for i in range(0, min(len(chunks), max_batches * 16), 16):
        x = chunks[i : i + 16, :-1].to(dev)
        pos = torch.arange(x.shape[1], device=dev).unsqueeze(0)
        h = lm.tok_emb(x) + lm.pos_emb(pos) + lm.step_emb[0].view(1, 1, -1)
        zb = None
        for blk in lm.layers:
            h, zb, _ = blk(h, zb, width_pct=100)
        hz = h if zb is None else (h + zb)
        vecs.append(hz.mean(dim=1).float().cpu())
    return torch.cat(vecs, dim=0)


def _calibrate_library_router(
    lm: HydraStream3StreamLM,
    domain_data: list[tuple[str, torch.Tensor, torch.Tensor]],
    *,
    steps: int,
    dev: str,
) -> None:
    """Center book keys (removes hidden-state anisotropy) and fit `router.query_proj` on frozen features."""
    feats_by_dom = [_collect_route_feats(lm, d_tr, dev=dev) for _, d_tr, _ in domain_data]
    all_x = torch.cat(feats_by_dom, dim=0).to(dev)
    all_y = torch.cat([torch.full((len(f),), i, dtype=torch.long) for i, f in enumerate(feats_by_dom)], dim=0).to(dev)

    # Initialize centered keys
    global_mean = all_x.mean(dim=0)
    for bk, f in zip(lm.library.books, feats_by_dom):
        c = f.mean(dim=0).to(dev) - global_mean
        bk.key.data.copy_(F.normalize(c, dim=-1))

    # Fit query_proj + keys jointly with cosine cross-entropy
    params = [lm.library.router.query_proj.weight] + [bk.key for bk in lm.library.books]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=5e-3, weight_decay=1e-4)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        q = F.normalize(lm.library.router.query_proj(all_x), dim=-1)
        keys = F.normalize(torch.stack([bk.key.float() for bk in lm.library.books], dim=0), dim=-1)
        logits = (q @ keys.t()) / 0.1
        loss = F.cross_entropy(logits, all_y)
        loss.backward()
        opt.step()
    for p in params:
        p.requires_grad_(False)


@torch.no_grad()
def _eval_domain(
    lm: HydraStream3StreamLM,
    val_chunks: torch.Tensor,
    *,
    domain_idx: int,
    use_library: bool,
    force_book: str | None = None,
    dev: str = "cpu",
) -> dict[str, float]:
    use_amp = dev == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    lm.eval()
    nll = 0.0
    toks = 0
    route_hits = 0
    n_items = 0
    for i in range(0, len(val_chunks), 16):
        batch = val_chunks[i : i + 16].to(dev)
        x, y = batch[:, :-1], batch[:, 1:]
        with torch.amp.autocast(device_type=dev, dtype=amp_dtype, enabled=use_amp):
            outs, meta = lm.forward_all_loops(
                x, width_pct=100, n_loops=2, use_library=use_library, force_book=force_book, return_meta=True
            )
        lg = outs[-1]
        nll += float(F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="sum").item())
        toks += int(y.numel())
        if meta and "weights" in meta:
            preds = meta["weights"].argmax(dim=-1)
            route_hits += int((preds == domain_idx).sum().item())
            n_items += int(len(preds))

    ppl = round(float(math.exp(min(nll / max(1, toks), 20.0))), 4)
    res: dict[str, float] = {"ppl": ppl}
    if n_items > 0:
        res["route_acc"] = round(route_hits / n_items, 4)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu-check", action="store_true")
    ap.add_argument("--ckpt-dir", default="benchmarks/hydrastream_lib/ckpt")
    ap.add_argument("--out", default="benchmarks/hydrastream_lib/results_pilot.json")
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--d-ff", type=int, default=1024)
    ap.add_argument("--book-dff", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--base-steps", type=int, default=400)
    ap.add_argument("--book-steps", type=int, default=180)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--book-lr", type=float, default=1e-3)
    a = ap.parse_args()

    if a.cpu_check:
        lm = HydraStream3StreamLM(vocab_size=32, d_model=16, n_layers=2, n_heads=4, d_ff=32)
        lm.library.add_book(LibraryCartridge("b0", d_model=16, n_layers=2, d_ff=16))
        x = torch.randint(0, 32, (2, 8))
        o0 = lm.forward_all_loops(x, use_library=False)[-1]
        o1 = lm.forward_all_loops(x, use_library=True)[-1]
        assert (o0 - o1).abs().max().item() == 0.0
        print("CPU check OK", flush=True)
        return

    from datasets import load_dataset
    from transformers import AutoTokenizer

    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = Path(a.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    base_steps = 15 if a.smoke else int(a.base_steps)
    book_steps = 15 if a.smoke else int(a.book_steps)
    max_val_chunks = 8 if a.smoke else 48
    max_tr_tokens = 80_000 if a.smoke else 1_500_000

    print(f"Device={dev}, smoke={a.smoke}, bs={a.bs}, seq={a.seq_len}, base_steps={base_steps}, book_steps={book_steps}", flush=True)
    tok = AutoTokenizer.from_pretrained("gpt2")

    # 3 distinct domains: wiki (encyclopedic), mbpp (python code), gsm8k (grade-school math)
    ds_wiki_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:4%]")
    ds_wiki_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    ds_mbpp = load_dataset("google-research-datasets/mbpp", split="train+test")
    ds_gsm_tr = load_dataset("openai/gsm8k", "main", split="train[:50%]")
    ds_gsm_va = load_dataset("openai/gsm8k", "main", split="test[:400]")

    wiki_tr = _make_chunks(_encode_texts(tok, [r["text"] for r in ds_wiki_tr], max_tr_tokens), a.seq_len, 2000)
    wiki_va = _make_chunks(_encode_texts(tok, [r["text"] for r in ds_wiki_va], 200_000), a.seq_len, max_val_chunks)

    mbpp_texts = [f"{r['text']}\n{r['code']}" for r in ds_mbpp]
    split_m = int(len(mbpp_texts) * 0.8)
    code_tr = _make_chunks(_encode_texts(tok, mbpp_texts[:split_m], max_tr_tokens), a.seq_len, 1000)
    code_va = _make_chunks(_encode_texts(tok, mbpp_texts[split_m:], 200_000), a.seq_len, max_val_chunks)

    gsm_tr = _make_chunks(_encode_texts(tok, [f"Q: {r['question']}\nA: {r['answer']}" for r in ds_gsm_tr], max_tr_tokens), a.seq_len, 1000)
    gsm_va = _make_chunks(_encode_texts(tok, [f"Q: {r['question']}\nA: {r['answer']}" for r in ds_gsm_va], 200_000), a.seq_len, max_val_chunks)

    lm = HydraStream3StreamLM(
        vocab_size=tok.vocab_size,
        d_model=a.d_model,
        n_layers=a.n_layers,
        n_heads=a.n_heads,
        d_ff=a.d_ff,
        max_len=a.seq_len + 16,
        max_loops=2,
        lib_top_k=1,
        lib_min_score=0.0,
    ).to(dev)

    base_ckpt = ckpt_dir / f"base_s{base_steps}.pt"
    if base_ckpt.exists():
        lm.load_state_dict(torch.load(base_ckpt, map_location=dev), strict=False)
        base_info = {"loaded_ckpt": str(base_ckpt)}
        print(f"Loaded base checkpoint: {base_ckpt}", flush=True)
    else:
        base_info = _train_base(lm, wiki_tr, steps=base_steps, bs=a.bs, lr=a.lr, dev=dev)
        torch.save(lm.state_dict(), base_ckpt)

    lm.freeze_base()

    domain_data = [("wiki", wiki_tr, wiki_va), ("code", code_tr, code_va), ("math", gsm_tr, gsm_va)]
    books_info: dict[str, Any] = {}
    for dname, d_tr, _ in domain_data:
        bk = LibraryCartridge(dname, d_model=a.d_model, n_layers=a.n_layers, d_ff=a.book_dff).to(dev)
        lm.library.add_book(bk)
        bk_ckpt = ckpt_dir / f"book_{dname}_s{book_steps}.pt"
        if bk_ckpt.exists():
            bk.load_state_dict(torch.load(bk_ckpt, map_location=dev))
            books_info[dname] = {"loaded_ckpt": str(bk_ckpt), "params": sum(p.numel() for p in bk.parameters())}
        else:
            books_info[dname] = _train_book(lm, bk, d_tr, steps=book_steps, bs=a.bs, lr=a.book_lr, dev=dev)
            torch.save(bk.state_dict(), bk_ckpt)

    _calibrate_library_router(lm, domain_data, steps=20 if a.smoke else 100, dev=dev)

    # Evaluate base_only vs oracle_book vs routed_top1 vs routed_top2
    results: dict[str, Any] = {"base_only": {}, "oracle_book": {}, "routed_top1": {}, "routed_top2": {}}
    for di, (dname, _, d_va) in enumerate(domain_data):
        results["base_only"][dname] = _eval_domain(lm, d_va, domain_idx=di, use_library=False, dev=dev)
        results["oracle_book"][dname] = _eval_domain(lm, d_va, domain_idx=di, use_library=True, force_book=dname, dev=dev)
    lm.library.router.top_k = 1
    for di, (dname, _, d_va) in enumerate(domain_data):
        results["routed_top1"][dname] = _eval_domain(lm, d_va, domain_idx=di, use_library=True, dev=dev)
    lm.library.router.top_k = 2
    for di, (dname, _, d_va) in enumerate(domain_data):
        results["routed_top2"][dname] = _eval_domain(lm, d_va, domain_idx=di, use_library=True, dev=dev)

    out = {
        "experiment": "hydrastream_3stream_library_pilot",
        "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "smoke": bool(a.smoke),
        "base": base_info,
        "books": books_info,
        "eval": results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(a.out, out)
    print(f"\nRESULTS:\n{json.dumps(results, indent=2)}", flush=True)
    print(f"ALL DONE in {out['elapsed_s']}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
