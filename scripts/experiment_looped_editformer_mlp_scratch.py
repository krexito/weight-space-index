"""From-Scratch 2D Elastic Transformer: Looped EditFormer-in-MLP vs Looped MatFormer vs Fixed 12L.

Trains 3 models from scratch on real encyclopedic English (`Salesforce/wikitext`, `wikitext-103-raw-v1`,
GPT-2 BPE, 2,000 steps x bs=32 x seq=256 = 16.4M tokens) on Modal A100-40GB:
  1. `standard_fixed_12L`: 12 unique SwiGLU layers, fixed 100% MLP (66.6M params) — depth ceiling reference.
  2. `looped_matformer`: 4 unique layers looped T=1,2,3 times (39.4M unique params, -41% VRAM vs 12L),
     with nested MatFormer MLP (50/75/100% in residual `h`), trained jointly across all 9 cells of the
     2D grid `(width in {100,75,50}) x (T in {1,2,3})` in every step.
  3. `looped_editformer_mlp`: identical 4 unique layers x T=1,2,3 (39.4M unique params),
     `50% core` in residual `h` + `25% side1 + 25% side2` reading `norm2(h).detach()` into parallel bus `z`
     accumulated across passes `t=1..T` and added before `final_norm` (exact `slice_max_diff = 0.0` on `h`).

Evaluates the full 3x3 grid `(50/75/100% width) x (T=1/2/3 passes)` on held-out WikiText-103 Val PPL
and real physical throughput (`tok/s` at `bs=16, seq=256`), with `--smoke` CPU test included.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent


def _atomic_json(path: str | Path, payload: dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, p)
    return p


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class CausalSelfAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).contiguous().view(b, t, c))


class StandardSwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, width_pct: int = 100) -> tuple[torch.Tensor, None]:
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u), None


class NestedSwiGLU(nn.Module):
    """MatFormer nested SwiGLU sliced at 50 / 75 / 100% inside residual `h`."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.d_ff = d_ff
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, width_pct: int = 100) -> tuple[torch.Tensor, None]:
        d = self.d_ff if width_pct == 100 else ((3 * self.d_ff) // 4 if width_pct == 75 else self.d_ff // 2)
        g = F.linear(x, self.gate.weight[:d])
        u = F.linear(x, self.up.weight[:d])
        return F.linear(F.silu(g) * u, self.down.weight[:, :d]), None


class ParallelEditFormerSwiGLU(nn.Module):
    """EditFormer-in-MLP: `core` (50%) writes to residual `h`; `side1` (25%) & `side2` (25%)
    read `x.detach()` and write to parallel bus `z`."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.d_core = d_ff // 2
        self.d_s1 = d_ff // 4
        self.d_s2 = d_ff - self.d_core - self.d_s1
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down_core = nn.Linear(self.d_core, d_model, bias=False)
        self.down_side = nn.Linear(self.d_s1 + self.d_s2, d_model, bias=False)
        nn.init.zeros_(self.down_side.weight)

    def forward(self, x: torch.Tensor, width_pct: int = 100) -> tuple[torch.Tensor, torch.Tensor | None]:
        gc = F.linear(x, self.gate.weight[: self.d_core])
        uc = F.linear(x, self.up.weight[: self.d_core])
        dh = self.down_core(F.silu(gc) * uc)
        if width_pct == 50:
            return dh, None
        d_side = self.d_s1 if width_pct == 75 else (self.d_s1 + self.d_s2)
        xd = x.detach()
        gs = F.linear(xd, self.gate.weight[self.d_core : self.d_core + d_side])
        us = F.linear(xd, self.up.weight[self.d_core : self.d_core + d_side])
        dz = F.linear(F.silu(gs) * us, self.down_side.weight[:, :d_side])
        return dh, dz


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, mlp_kind: str) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttn(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        if mlp_kind == "standard":
            self.mlp: nn.Module = StandardSwiGLU(d_model, d_ff)
        elif mlp_kind == "nested":
            self.mlp = NestedSwiGLU(d_model, d_ff)
        elif mlp_kind == "parallel":
            self.mlp = ParallelEditFormerSwiGLU(d_model, d_ff)
        else:
            raise ValueError(mlp_kind)

    def forward(self, h: torch.Tensor, z: torch.Tensor | None, width_pct: int = 100) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = h + self.attn(self.norm1(h))
        dh, dz = self.mlp(self.norm2(h), width_pct=width_pct)
        h = h + dh
        if dz is not None:
            z = dz if z is None else (z + dz)
        return h, z


class ElasticLoopedLM(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_ff: int,
        max_len: int,
        mlp_kind: str,
        max_loops: int = 3,
    ) -> None:
        super().__init__()
        self.mlp_kind = mlp_kind
        self.max_loops = max_loops
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.step_emb = nn.Parameter(torch.zeros(max_loops, d_model)) if max_loops > 1 else None
        self.layers = nn.ModuleList([Block(d_model, n_heads, d_ff, mlp_kind) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # tied embeddings
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
        for blk in self.layers:
            if isinstance(blk.mlp, ParallelEditFormerSwiGLU):
                nn.init.zeros_(blk.mlp.down_side.weight)

    def forward_all_loops(self, ids: torch.Tensor, *, width_pct: int = 100, n_loops: int | None = None) -> list[torch.Tensor]:
        """Returns logits after each loop pass `t = 1..n_loops` from a single rollout."""
        b, t = ids.shape
        pos = torch.arange(t, device=ids.device).unsqueeze(0)
        h = self.tok_emb(ids) + self.pos_emb(pos)
        z: torch.Tensor | None = None
        K = self.max_loops if n_loops is None else n_loops
        outs: list[torch.Tensor] = []
        for lp in range(K):
            if self.step_emb is not None:
                h = h + self.step_emb[lp].view(1, 1, -1)
            for blk in self.layers:
                h, z = blk(h, z, width_pct=width_pct)
            h_out = h if z is None else (h + z)
            outs.append(self.lm_head(self.norm(h_out)))
        return outs

    def forward(self, ids: torch.Tensor, *, width_pct: int = 100, n_loops: int | None = None) -> torch.Tensor:
        return self.forward_all_loops(ids, width_pct=width_pct, n_loops=n_loops)[-1]


def _train_arm(
    model: ElasticLoopedLM,
    train_tokens: torch.Tensor,
    *,
    steps: int,
    bs: int,
    seq_len: int,
    lr: float,
    dev: str,
    seed: int,
    tag: str,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    warmup = max(1, steps // 20)

    def _lr_fn(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
    n_tok = len(train_tokens)
    max_start = n_tok - seq_len - 2
    use_amp = dev == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    widths = (100,) if model.mlp_kind == "standard" else (100, 75, 50)

    model.train()
    losses: list[float] = []
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        starts = torch.randint(0, max_start, (bs,))
        batch = torch.stack([train_tokens[s : s + seq_len + 1] for s in starts]).to(dev, non_blocking=True)
        x, y = batch[:, :-1], batch[:, 1:]

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for w in widths:
            with torch.amp.autocast(device_type=dev, dtype=amp_dtype, enabled=use_amp):
                loop_logits = model.forward_all_loops(x, width_pct=w, n_loops=model.max_loops)
                # Train ALL loop depths (T=1..max_loops) simultaneously from a single rollout!
                w_loss = sum(
                    F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
                    for lg in loop_logits
                ) / float(len(loop_logits) * len(widths))
            w_loss.backward()
            step_loss += float(w_loss.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)
        if step % max(steps // 5, 1) == 0 or step == steps:
            print(f"  [{tag:22s}] step {step:4d}/{steps} loss={np.mean(losses[-30:]):.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    model.eval()
    return {
        "final_loss": round(float(np.mean(losses[-30:])), 4),
        "train_s": round(time.perf_counter() - t0, 2),
        "total_params": sum(p.numel() for p in model.parameters()),
    }


@torch.no_grad()
def _eval_grid(
    model: ElasticLoopedLM,
    val_chunks: torch.Tensor,
    *,
    dev: str,
    tag: str,
) -> dict[str, Any]:
    use_amp = dev == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    widths = (100,) if model.mlp_kind == "standard" else (100, 75, 50)
    loops = (1,) if model.max_loops == 1 else tuple(range(1, model.max_loops + 1))

    model.eval()
    grid: dict[str, Any] = {}
    for w in widths:
        grid[str(w)] = {}
        # Compute Val PPL for all T=1..max_loops in a single pass per batch!
        nll = {lp: 0.0 for lp in loops}
        tok_cnt = 0
        for i in range(0, len(val_chunks), 16):
            batch = val_chunks[i : i + 16].to(dev)
            x, y = batch[:, :-1], batch[:, 1:]
            with torch.amp.autocast(device_type=dev, dtype=amp_dtype, enabled=use_amp):
                outs = model.forward_all_loops(x, width_pct=w, n_loops=model.max_loops)
            for lp, lg in zip(loops, outs):
                nll[lp] += float(F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="sum").item())
            tok_cnt += int(y.numel())

        # Speed benchmark (`bs=16, seq=256`) per (w, T)
        x_sp = val_chunks[: min(16, len(val_chunks)), :-1].to(dev)
        for lp in loops:
            for _ in range(3):
                with torch.amp.autocast(device_type=dev, dtype=amp_dtype, enabled=use_amp):
                    _ = model(x_sp, width_pct=w, n_loops=lp)
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            iters = 12
            for _ in range(iters):
                with torch.amp.autocast(device_type=dev, dtype=amp_dtype, enabled=use_amp):
                    _ = model(x_sp, width_pct=w, n_loops=lp)
            if dev == "cuda":
                torch.cuda.synchronize()
            tps = round((x_sp.shape[0] * x_sp.shape[1] * iters) / (time.perf_counter() - t0), 1)
            ppl = round(float(math.exp(min(nll[lp] / max(1, tok_cnt), 20.0))), 4)
            grid[str(w)][f"T{lp}"] = {"val_ppl": ppl, "tok_s_bs16": tps}
            print(f"  [{tag:22s} w={w:3d}% T={lp}] val_ppl={ppl:7.3f} tok/s={tps}", flush=True)
    return grid


def run_smoke() -> dict[str, Any]:
    torch.manual_seed(0)
    toks = torch.randint(0, 128, (2048,), dtype=torch.long)
    val = torch.randint(0, 128, (8, 33), dtype=torch.long)
    res: dict[str, Any] = {}
    for name, kind, nl, ml in [
        ("standard_fixed_12L", "standard", 3, 1),
        ("looped_matformer", "nested", 1, 3),
        ("looped_editformer_mlp", "parallel", 1, 3),
    ]:
        m = ElasticLoopedLM(vocab_size=128, d_model=32, n_layers=nl, n_heads=4, d_ff=64, max_len=32, mlp_kind=kind, max_loops=ml)
        tr = _train_arm(m, toks, steps=2, bs=2, seq_len=32, lr=1e-3, dev="cpu", seed=0, tag=name)
        ev = _eval_grid(m, val, dev="cpu", tag=name)
        res[name] = {"params": tr["total_params"], "eval": ev}
    assert res["looped_matformer"]["params"] == res["looped_editformer_mlp"]["params"]
    return {"mode": "smoke", "looped_params_matched": res["looped_matformer"]["params"], "passed": True}


def run_real(steps: int = 2000, bs: int = 32, seq_len: int = 256, lr: float = 6e-4, seed: int = 42) -> dict[str, Any]:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    dev = "cuda"
    print("[data] loading WikiText-103 + GPT-2 tokenizer...", flush=True)
    tok = AutoTokenizer.from_pretrained("gpt2")
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")

    # Tokenize first ~22M tokens of WikiText-103 train (fast, real complex English)
    tr_ids: list[int] = []
    eos = int(tok.eos_token_id)
    target_tr_tok = max(steps * bs * seq_len + 200_000, 18_000_000)
    for row in ds_tr:
        txt = row["text"].strip()
        if len(txt) < 40 or txt.startswith("="):
            continue
        tr_ids.extend(tok.encode(txt, add_special_tokens=False))
        tr_ids.append(eos)
        if len(tr_ids) >= target_tr_tok:
            break
    train_tokens = torch.tensor(tr_ids, dtype=torch.long)

    va_ids: list[int] = []
    for row in ds_va:
        txt = row["text"].strip()
        if len(txt) < 40 or txt.startswith("="):
            continue
        va_ids.extend(tok.encode(txt, add_special_tokens=False))
        va_ids.append(eos)
    n_va_chunks = min(256, (len(va_ids) - 1) // (seq_len + 1))
    val_chunks = torch.tensor(va_ids[: n_va_chunks * (seq_len + 1)], dtype=torch.long).view(n_va_chunks, seq_len + 1)
    print(f"[data] train_tokens={len(train_tokens):,} val_chunks={len(val_chunks)} ({len(val_chunks)*seq_len:,} val tok)", flush=True)

    vocab_size = 50257
    d_model, n_heads, d_ff = 512, 8, 1536
    arms_spec = [
        ("standard_fixed_12L", "standard", 12, 1),
        ("looped_matformer", "nested", 4, 3),
        ("looped_editformer_mlp", "parallel", 4, 3),
    ]

    train_stats: dict[str, Any] = {}
    eval_grids: dict[str, Any] = {}
    for name, kind, nl, ml in arms_spec:
        print(f"\n=== Training {name} (layers={nl}, max_loops={ml}, kind={kind}) ===", flush=True)
        torch.manual_seed(seed)
        m = ElasticLoopedLM(
            vocab_size=vocab_size, d_model=d_model, n_layers=nl, n_heads=n_heads, d_ff=d_ff,
            max_len=seq_len, mlp_kind=kind, max_loops=ml,
        ).to(dev)
        train_stats[name] = _train_arm(m, train_tokens, steps=steps, bs=bs, seq_len=seq_len, lr=lr, dev=dev, seed=seed, tag=name)
        eval_grids[name] = _eval_grid(m, val_chunks, dev=dev, tag=name)
        del m
        torch.cuda.empty_cache()

    return {
        "experiment": "looped_editformer_mlp_scratch_wt103",
        "dataset": "Salesforce/wikitext (wikitext-103-raw-v1)",
        "gpu_name": torch.cuda.get_device_name(0),
        "config": {
            "d_model": d_model,
            "n_heads": n_heads,
            "d_ff": d_ff,
            "looped_layers": 4,
            "max_loops": 3,
            "fixed_layers": 12,
            "steps": steps,
            "bs": bs,
            "seq_len": seq_len,
            "tokens_seen": steps * bs * seq_len,
            "lr": lr,
            "seed": seed,
        },
        "train_stats": train_stats,
        "eval": eval_grids,
        "total_s": round(time.perf_counter() - t0, 2),
    }


try:
    import modal

    vol = modal.Volume.from_name("wsi-runs", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch", "transformers", "datasets", "numpy")
        .env({"HF_HOME": "/vol/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    )
    app = modal.App("wsi-looped-editformer-mlp-scratch", image=image)

    @app.function(gpu="A100-40GB", volumes={"/vol": vol}, timeout=2400)
    def run_modal_a100(steps: int = 2000) -> dict[str, Any]:
        res = run_real(steps=steps)
        _atomic_json("/vol/editformer/results_looped_editformer_mlp_scratch.json", res)
        vol.commit()
        return res

    @app.local_entrypoint()
    def modal_main(steps: int = 2000) -> None:
        res = run_modal_a100.remote(steps=steps)
        out = _atomic_json(ROOT / "benchmarks" / "editformer" / "results_looped_editformer_mlp_scratch.json", res)
        print(f"Saved -> {out}", flush=True)
        print(json.dumps(res["eval"], indent=2), flush=True)
except Exception:
    pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "editformer" / "results_looped_editformer_mlp_scratch.json"))
    args = ap.parse_args()
    res = run_smoke() if args.smoke else run_real(steps=args.steps)
    if not args.smoke and args.out:
        _atomic_json(args.out, res)
    print(json.dumps(res, indent=2), flush=True)
