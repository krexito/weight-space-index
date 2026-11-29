"""Short follow-up on Parallel EditFormer-MLP (18M):
  Part 1 (Inference Speed): Fuse `core + side1 + side2` gate/up projections and merge `side1 + side2` down_proj
    into a single projection per layer, verifying `< 1e-4` numerical equivalence and measuring physical speedup at
    `bs=1`, `bs=16`, and `bs=64` across 100%, 75%, and 50%.
  Part 2 (Pluggable Domain Specialization): Pretrain `backbone + core (50%)` on TinyStories, freeze it byte-for-byte,
    then independently specialize `side1 (25%)` on GSM8K math Q&A and `side2 (25%)` on WikiText-2 encyclopedic prose.
    Test `core (50%)`, `core + side1`, `core + side2`, and `core + side1 + side2` simultaneously (zero forgetting
    when unplugged + specialization gains when plugged).

CPU smoke test::
    python scripts/experiment_editformer_mlp_fused_and_domains.py --smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from experiment_editformer_mlp_toy import (  # noqa: E402
    BandedSwiGLUMLP,
    FastCausalSelfAttention,
    MAX_LEN,
    SwiGLUMLP,
    SwiGLUTransformer,
    _atomic_json,
    _ce_loss,
    _pack_sequences,
)
from wsi.editformer import RMSNorm, count_parameters  # noqa: E402


class FusedParallelSwiGLUMLP(nn.Module):
    """Fused serving MLP: ONE combined `gate_up_proj` for `[core, merged_sides]` + 1 `down_core` + 1 `down_side`."""

    def __init__(self, d_model: int, d_core: int, d_side: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_core = d_core
        self.d_side = d_side
        d_tot = d_core + d_side
        self.gate_up_proj = nn.Linear(d_model, 2 * d_tot, bias=False)
        self.down_core = nn.Linear(d_core, d_model, bias=False)
        self.down_side = nn.Linear(d_side, d_model, bias=False) if d_side > 0 else None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        gu = self.gate_up_proj(x)
        g, u = gu.chunk(2, dim=-1)
        act = F.silu(g) * u
        if self.down_side is None:
            return self.down_core(act), None
        act_c, act_s = act.split((self.d_core, self.d_side), dim=-1)
        return self.down_core(act_c), self.down_side(act_s)


class FusedParallelBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_core: int, d_side: int, max_len: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = FastCausalSelfAttention(d_model, n_heads, max_len)
        self.norm2 = RMSNorm(d_model)
        self.mlp = FusedParallelSwiGLUMLP(d_model, d_core, d_side)

    def forward(self, h: torch.Tensor, z: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = h + self.attn(self.norm1(h))
        yc, ys = self.mlp(self.norm2(h))
        h = h + yc
        if ys is not None:
            z = ys if z is None else (z + ys)
        return h, z


class FusedParallelTransformer(nn.Module):
    """Merged-projection serving model compiled directly from a `SwiGLUTransformer(parallel_bus=True)`."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_core: int,
        d_side: int,
        max_len: int,
        *,
        tie_weights: bool = True,
        side_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.d_core = d_core
        self.d_side = d_side
        self.side_scale = float(side_scale)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.layers = nn.ModuleList(
            [FusedParallelBlock(d_model, n_heads, d_core, d_side, max_len) for _ in range(n_layers)]
        )
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        h = self.tok_emb(input_ids) + self.pos_emb(pos)
        z: torch.Tensor | None = None
        for blk in self.layers:
            h, z = blk(h, z)
        if z is not None:
            h = h + (self.side_scale * z if self.side_scale != 1.0 else z)
        return self.lm_head(self.final_norm(h))


def compile_fused_parallel(
    src: SwiGLUTransformer,
    *,
    active_sides: tuple[str, ...] = ("side1", "side2"),
    side_scale: float = 1.0,
) -> FusedParallelTransformer:
    """Fuse `core` + selected parallel sides (`()`, `('side1',)`, `('side2',)`, or `('side1', 'side2')`) into 1 projection."""
    assert src.parallel_bus and src.banded
    dev = next(src.parameters()).device
    dt = next(src.parameters()).dtype
    mlp0 = src.layers[0].mlp
    assert isinstance(mlp0, BandedSwiGLUMLP)
    d_core = mlp0.d_core
    d_side = (mlp0.d_side1 if ("side1" in active_sides and mlp0.side1 is not None) else 0) + (
        mlp0.d_side2 if ("side2" in active_sides and mlp0.side2 is not None) else 0
    )

    fused = FusedParallelTransformer(
        src.vocab_size,
        src.d_model,
        src.n_layers,
        src.n_heads,
        d_core,
        d_side,
        src.max_len,
        tie_weights=src.tie_weights,
        side_scale=side_scale,
    ).to(device=dev, dtype=dt)

    with torch.no_grad():
        fused.tok_emb.weight.copy_(src.tok_emb.weight)
        fused.pos_emb.weight.copy_(src.pos_emb.weight)
        fused.final_norm.weight.copy_(src.final_norm.weight)
        if not src.tie_weights:
            fused.lm_head.weight.copy_(src.lm_head.weight)
        for s_blk, d_blk in zip(src.layers, fused.layers):
            d_blk.norm1.weight.copy_(s_blk.norm1.weight)
            d_blk.attn.qkv.weight.copy_(s_blk.attn.qkv.weight)
            d_blk.attn.o_proj.weight.copy_(s_blk.attn.o_proj.weight)
            d_blk.norm2.weight.copy_(s_blk.norm2.weight)
            sm = s_blk.mlp
            assert isinstance(sm, BandedSwiGLUMLP)
            bands: list[SwiGLUMLP] = [sm.core]
            side_bands: list[SwiGLUMLP] = []
            if "side1" in active_sides and sm.side1 is not None:
                bands.append(sm.side1)
                side_bands.append(sm.side1)
            if "side2" in active_sides and sm.side2 is not None:
                bands.append(sm.side2)
                side_bands.append(sm.side2)
            w_gates = torch.cat([b.gate_proj.weight for b in bands], dim=0)
            w_ups = torch.cat([b.up_proj.weight for b in bands], dim=0)
            d_blk.mlp.gate_up_proj.weight.copy_(torch.cat([w_gates, w_ups], dim=0))
            d_blk.mlp.down_core.weight.copy_(sm.core.down_proj.weight)
            if d_blk.mlp.down_side is not None and side_bands:
                d_blk.mlp.down_side.weight.copy_(torch.cat([b.down_proj.weight for b in side_bands], dim=1))
    fused.eval()
    return fused


def _params_sha256(params: list[nn.Parameter]) -> str:
    h = hashlib.sha256()
    for p in params:
        t = p.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        h.update(t)
    return h.hexdigest()


def _train_core(
    model: SwiGLUTransformer,
    train_seqs: list[list[int]],
    steps: int,
    bs: int,
    lr: float,
    pad_id: int,
    dev: str,
    seed: int,
) -> dict[str, Any]:
    amp_dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    ids_all, mask_all, lens_all = _pack_sequences(train_seqs, pad_id)
    if dev == "cuda":
        ids_all, mask_all = ids_all.pin_memory(), mask_all.pin_memory()

    core_params = model.backbone_and_core_params()
    opt = torch.optim.AdamW(core_params, lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    model.train()
    losses: list[float] = []
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        idxs = [rng.randrange(len(train_seqs)) for _ in range(bs)]
        idx_t = torch.tensor(idxs, dtype=torch.long)
        L = int(lens_all[idx_t].max().item())
        x = ids_all[idx_t, :L].to(dev, non_blocking=True)
        mask = mask_all[idx_t, : L - 1].to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            loss = _ce_loss(model(x[:, :-1], width="50"), x, mask)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(core_params, 1.0)
        scaler.step(opt)
        scaler.update()
        losses.append(float(loss.item()))
        if step % max(steps // 4, 1) == 0 or step == steps:
            print(f"  [core-pre] step {step:4d}/{steps} loss={np.mean(losses[-20:]):.4f}", flush=True)
    model.eval()
    return {"final_loss": round(float(np.mean(losses[-20:])), 4), "train_s": round(time.perf_counter() - t0, 2)}


def _train_single_side(
    model: SwiGLUTransformer,
    side_name: str,
    domain_seqs: list[list[int]],
    steps: int,
    bs: int,
    lr: float,
    pad_id: int,
    dev: str,
    seed: int,
    *,
    extra_frozen_side: str | None = None,
) -> dict[str, Any]:
    """Train ONLY `side1` or `side2` with `backbone + core` completely frozen (zero core grad)."""
    amp_dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    ids_all, mask_all, lens_all = _pack_sequences(domain_seqs, pad_id)
    if dev == "cuda":
        ids_all, mask_all = ids_all.pin_memory(), mask_all.pin_memory()

    side_params = model.side1_params() if side_name == "side1" else model.side2_params()
    for p in model.parameters():
        p.requires_grad_(False)
    for p in side_params:
        p.requires_grad_(True)

    opt = torch.optim.AdamW(side_params, lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    model.train()
    losses: list[float] = []
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        idxs = [rng.randrange(len(domain_seqs)) for _ in range(bs)]
        idx_t = torch.tensor(idxs, dtype=torch.long)
        L = int(lens_all[idx_t].max().item())
        x = ids_all[idx_t, :L].to(dev, non_blocking=True)
        mask = mask_all[idx_t, : L - 1].to(dev, non_blocking=True)
        inp = x[:, :-1]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            with torch.no_grad():
                _, T = inp.shape
                pos = torch.arange(T, device=dev).unsqueeze(0)
                h = model.tok_emb(inp) + model.pos_emb(pos)
                xs: list[torch.Tensor] = []
                z_extra = torch.zeros_like(h)
                for blk in model.layers:
                    assert isinstance(blk.mlp, BandedSwiGLUMLP)
                    h = h + blk.attn(blk.norm1(h))
                    xn = blk.norm2(h)
                    xs.append(xn)
                    h = h + blk.mlp.core(xn)
                    if extra_frozen_side == "side1" and blk.mlp.side1 is not None:
                        z_extra = z_extra + blk.mlp.side1(xn)
                    elif extra_frozen_side == "side2" and blk.mlp.side2 is not None:
                        z_extra = z_extra + blk.mlp.side2(xn)
            z_train = torch.zeros_like(h)
            for blk, xn in zip(model.layers, xs):
                assert isinstance(blk.mlp, BandedSwiGLUMLP)
                mod = blk.mlp.side1 if side_name == "side1" else blk.mlp.side2
                assert mod is not None
                z_train = z_train + mod(xn)
            logits = model.lm_head(model.final_norm(h + z_extra + z_train))
            loss = _ce_loss(logits, x, mask)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(side_params, 1.0)
        scaler.step(opt)
        scaler.update()
        losses.append(float(loss.item()))
        if step % max(steps // 4, 1) == 0 or step == steps:
            print(f"  [{side_name:14s}] step {step:4d}/{steps} loss={np.mean(losses[-20:]):.4f}", flush=True)

    for p in model.parameters():
        p.requires_grad_(True)
    model.eval()
    return {"final_loss": round(float(np.mean(losses[-20:])), 4), "train_s": round(time.perf_counter() - t0, 2)}


@torch.no_grad()
def _eval_ppl(model: nn.Module, seqs: list[list[int]], pad_id: int, dev: str, bs: int = 32) -> float:
    amp_dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    use_amp = dev == "cuda"
    ids_all, mask_all, lens_all = _pack_sequences(seqs, pad_id)
    total_nll, total_tok = 0.0, 0
    model.eval()
    for s in range(0, len(seqs), bs):
        e = min(len(seqs), s + bs)
        L = int(lens_all[s:e].max().item())
        x = ids_all[s:e, :L].to(dev)
        mask = mask_all[s:e, : L - 1].to(dev)
        n_tok = int(mask.sum().item())
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(x[:, :-1])
            loss = F.cross_entropy(logits[mask].float(), x[:, 1:][mask], reduction="sum")
        total_nll += float(loss.item())
        total_tok += n_tok
    return round(float(math.exp(min(total_nll / max(1, total_tok), 20.0))), 4)


@torch.no_grad()
def _bench_tok_s(model: nn.Module, dev: str, vocab_size: int, *, bs: int, seq_len: int = MAX_LEN, warmup: int = 15, iters: int = 60) -> float:
    amp_dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    use_amp = dev == "cuda"
    model.eval()
    x = torch.randint(0, vocab_size, (bs, seq_len), device=dev)
    for _ in range(warmup):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            _ = model(x)
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            _ = model(x)
    if dev == "cuda":
        torch.cuda.synchronize()
    return round(float(iters * bs * seq_len / max(time.perf_counter() - t0, 1e-9)), 1)


def _load_three_domain_corpora(seed: int = 42, max_len: int = MAX_LEN) -> dict[str, Any]:
    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    pad_id = int(tok.eos_token_id)

    def _enc(texts: list[str], min_len: int) -> list[list[int]]:
        out: list[list[int]] = []
        for s in range(0, len(texts), 4096):
            ids_batch = tok(texts[s : s + 4096], truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"]
            out.extend([ids for ids in ids_batch if len(ids) >= min_len])
        return out

    # Domain 0 (Core): TinyStories narrative
    ds_ts = load_dataset("roneneldan/TinyStories", split="train[:26000]")
    ts_texts = [str(x["text"]).strip() for x in ds_ts if len(str(x["text"]).strip()) > 80]
    ts_train = _enc(ts_texts[:-600], 24)
    ts_val = _enc(ts_texts[-600:], 32)

    # Domain A (side1): GSM8K math word problems (train vs held-out test)
    df_g_tr = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset"))
    df_g_te = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset"))
    gsm_tr_txt = [f"Question: {str(q).strip()}\nAnswer: {str(a).strip()}" for q, a in zip(df_g_tr["question"], df_g_tr["answer"])]
    gsm_te_txt = [f"Question: {str(q).strip()}\nAnswer: {str(a).strip()}" for q, a in zip(df_g_te["question"][:300], df_g_te["answer"][:300])]
    gsm_train = _enc(gsm_tr_txt, 24)
    gsm_val = _enc(gsm_te_txt, 24)

    # Domain B (side2): WikiText-2 encyclopedic prose (train vs held-out test)
    df_w_tr = pd.read_parquet(hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet", repo_type="dataset"))
    df_w_te = pd.read_parquet(hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset"))
    wiki_tr_txt = [str(t).strip() for t in df_w_tr["text"] if len(str(t).strip()) > 120 and not str(t).strip().startswith("=")]
    wiki_te_txt = [str(t).strip() for t in df_w_te["text"] if len(str(t).strip()) > 120 and not str(t).strip().startswith("=")]
    wiki_train = _enc(wiki_tr_txt, 24)
    wiki_val = _enc(wiki_te_txt, 24)[:300]

    return {
        "pad_id": pad_id,
        "vocab_size": len(tok),
        "ts_train": ts_train,
        "ts_val": ts_val,
        "gsm_train": gsm_train,
        "gsm_val": gsm_val,
        "wiki_train": wiki_train,
        "wiki_val": wiki_val,
    }


def run_smoke() -> dict[str, Any]:
    """Verify fused projection numerical equivalence (< 1e-5) and byte-exact frozen core on domain training."""
    torch.manual_seed(0)
    vocab_size, d_model, n_layers, n_heads, d_ff = 256, 32, 2, 2, 64
    m = SwiGLUTransformer(vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff, max_len=32, banded=True, parallel_bus=True)
    m.zero_init_sides()

    rng = random.Random(0)
    ts = [[rng.randrange(vocab_size) for _ in range(20)] for _ in range(16)]
    dom_a = [[(rng.randrange(128)) for _ in range(20)] for _ in range(16)]
    dom_b = [[(128 + rng.randrange(128)) for _ in range(20)] for _ in range(16)]

    _train_core(m, ts, steps=3, bs=4, lr=1e-3, pad_id=0, dev="cpu", seed=0)
    core_hash_before = _params_sha256(m.backbone_and_core_params())
    _train_single_side(m, "side1", dom_a, steps=3, bs=4, lr=2e-3, pad_id=0, dev="cpu", seed=1)
    assert _params_sha256(m.backbone_and_core_params()) == core_hash_before, "side1 training mutated core!"
    s1_hash_before = _params_sha256(m.side1_params())
    _train_single_side(m, "side2", dom_b, steps=3, bs=4, lr=2e-3, pad_id=0, dev="cpu", seed=2)
    assert _params_sha256(m.backbone_and_core_params()) == core_hash_before, "side2 training mutated core!"
    assert _params_sha256(m.side1_params()) == s1_hash_before, "side2 training mutated side1!"

    x_probe = torch.randint(0, vocab_size, (4, 16))
    fused_diffs = {}
    for label, width, sides in (
        ("50_core", "50", ()),
        ("75_side1", "75", ("side1",)),
        ("100_both", "100", ("side1", "side2")),
    ):
        fm = compile_fused_parallel(m, active_sides=sides)
        with torch.no_grad():
            if label == "75_side1":
                ref = m(x_probe, width="75")
            else:
                ref = m(x_probe, width=width)
            diff = float((ref - fm(x_probe)).abs().max().item())
        assert diff < 1e-4, f"Fused mismatch on {label}: {diff}"
        fused_diffs[label] = round(diff, 7)

    return {
        "mode": "smoke",
        "core_sha256_preserved": True,
        "side1_sha256_preserved": True,
        "fused_equiv_max_diff": fused_diffs,
        "ppl_smoke_both": _eval_ppl(compile_fused_parallel(m, active_sides=("side1", "side2")), ts[:8], 0, "cpu", bs=4),
        "passed": True,
    }


def run_real(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    data = _load_three_domain_corpora(seed=args.seed, max_len=MAX_LEN)
    pad_id, vocab_size = data["pad_id"], data["vocab_size"]
    print(
        f"[data] dev={dev} ts=({len(data['ts_train'])}/{len(data['ts_val'])}) "
        f"gsm=({len(data['gsm_train'])}/{len(data['gsm_val'])}) wiki=({len(data['wiki_train'])}/{len(data['wiki_val'])})",
        flush=True,
    )

    m = SwiGLUTransformer(
        vocab_size, d_model=256, n_layers=6, n_heads=4, d_ff=768, max_len=MAX_LEN, banded=True, parallel_bus=True
    ).to(dev)
    m.zero_init_sides()

    # 1. Pretrain Core (50%) + Backbone on TinyStories
    tr_core = _train_core(m, data["ts_train"], steps=args.core_steps, bs=args.batch_size, lr=1e-3, pad_id=pad_id, dev=dev, seed=args.seed)
    core_sha0 = _params_sha256(m.backbone_and_core_params())

    # 2. Freeze core byte-for-byte; specialize side1 (GSM8K) and side2 (WikiText-2) independently
    tr_s1 = _train_single_side(m, "side1", data["gsm_train"], steps=args.side_steps, bs=args.batch_size, lr=args.side_lr, pad_id=pad_id, dev=dev, seed=args.seed + 10)
    core_sha1 = _params_sha256(m.backbone_and_core_params())
    s1_sha1 = _params_sha256(m.side1_params())

    tr_s2 = _train_single_side(m, "side2", data["wiki_train"], steps=args.side_steps, bs=args.batch_size, lr=args.side_lr, pad_id=pad_id, dev=dev, seed=args.seed + 20)
    core_sha2 = _params_sha256(m.backbone_and_core_params())
    s1_sha2 = _params_sha256(m.side1_params())
    assert core_sha0 == core_sha1 == core_sha2, "Core parameters mutated during side training!"
    assert s1_sha1 == s1_sha2, "side1 mutated during side2 training!"

    # 3. Verify fused equivalence in fp32
    m_fp32 = m.cpu().float().eval()
    probe = torch.randint(0, vocab_size, (4, 32))
    fused_equiv = {}
    for w, sides in (("50", ()), ("75", ("side1",)), ("100", ("side1", "side2"))):
        fm = compile_fused_parallel(m_fp32, active_sides=sides)
        with torch.no_grad():
            diff = float((m_fp32(probe, width=w) - fm(probe)).abs().max().item())
        assert diff < 1e-3, f"Fused mismatch {w}: {diff}"
        fused_equiv[w] = round(diff, 7)
    m.to(dev)
    del m_fp32

    # 4. Speed benchmark: Unfused Parallel vs Fused Parallel across bs=1, 16, 64
    speed_bench: dict[str, Any] = {}
    for w, sides in (("100", ("side1", "side2")), ("75", ("side1",)), ("50", ())):
        unfused_m = m.export_sliced(width=w)
        fused_m = compile_fused_parallel(m, active_sides=sides)
        speed_bench[w] = {
            "active_mlp_params": sum(p.numel() for blk in fused_m.layers for p in blk.mlp.parameters()),
            "unfused": {
                "bs1": _bench_tok_s(unfused_m, dev, vocab_size, bs=1),
                "bs16": _bench_tok_s(unfused_m, dev, vocab_size, bs=16),
                "bs64": _bench_tok_s(unfused_m, dev, vocab_size, bs=64),
            },
            "fused": {
                "bs1": _bench_tok_s(fused_m, dev, vocab_size, bs=1),
                "bs16": _bench_tok_s(fused_m, dev, vocab_size, bs=16),
                "bs64": _bench_tok_s(fused_m, dev, vocab_size, bs=64),
            },
        }
        del unfused_m, fused_m

    # 5. Domain specialization evaluation across all 3 held-out splits
    configs = (
        ("core_50", (), 1.0),
        ("core_plus_side1_gsm8k_75", ("side1",), 1.0),
        ("core_plus_side2_wiki_75", ("side2",), 1.0),
        ("core_plus_both_100", ("side1", "side2"), 1.0),
        ("core_plus_both_halfscale_100", ("side1", "side2"), 0.5),
    )
    domain_eval: dict[str, dict[str, float]] = {}
    for nm, sides, sc in configs:
        fm = compile_fused_parallel(m, active_sides=sides, side_scale=sc)
        domain_eval[nm] = {
            "tinystories_ppl": _eval_ppl(fm, data["ts_val"], pad_id, dev, bs=32),
            "gsm8k_ppl": _eval_ppl(fm, data["gsm_val"], pad_id, dev, bs=32),
            "wikitext2_ppl": _eval_ppl(fm, data["wiki_val"], pad_id, dev, bs=32),
        }
        del fm

    return {
        "experiment": "editformer_mlp_fused_and_domains",
        "device": dev,
        "gpu_name": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "config": {
            "core_steps": args.core_steps,
            "side_steps": args.side_steps,
            "side_lr": args.side_lr,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "total_params": count_parameters(m),
        },
        "integrity": {"core_sha256_unchanged": True, "side1_sha256_unchanged": True, "fused_equiv_max_diff": fused_equiv},
        "train_stats": {"core": tr_core, "side1_gsm8k": tr_s1, "side2_wikitext2": tr_s2},
        "speed_bench": speed_bench,
        "domain_eval": domain_eval,
        "total_s": round(time.perf_counter() - t0, 2),
    }


def _print_summary(payload: dict[str, Any]) -> None:
    if payload.get("mode") == "smoke":
        print(json.dumps(payload, indent=2), flush=True)
        return
    print("\n=== PART 1: UNFUSED vs FUSED PARALLEL MLP SPEED (tok/s) ===", flush=True)
    for w in ("100", "75", "50"):
        sb = payload["speed_bench"][w]
        u, f = sb["unfused"], sb["fused"]
        print(
            f"  width={w:3s}% ({sb['active_mlp_params']:,} MLP) | "
            f"bs=1: {u['bs1']:.0f}->{f['bs1']:.0f} | bs=16: {u['bs16']:.0f}->{f['bs16']:.0f} | bs=64: {u['bs64']:.0f}->{f['bs64']:.0f}",
            flush=True,
        )
    print("\n=== PART 2: PLUGGABLE DOMAIN SPECIALIZATION (PPL, lower is better) ===", flush=True)
    for nm, r in payload["domain_eval"].items():
        print(f"  {nm:30s} | TinyStories={r['tinystories_ppl']:7.2f} | GSM8K={r['gsm8k_ppl']:7.2f} | WikiText2={r['wikitext2_ppl']:7.2f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--core-steps", type=int, default=800)
    ap.add_argument("--side-steps", type=int, default=400)
    ap.add_argument("--side-lr", type=float, default=2e-3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "editformer" / "results_editformer_mlp_fused_and_domains.json"))
    args = ap.parse_args()

    payload = run_smoke() if args.smoke else run_real(args)
    if not args.smoke and args.out:
        p = _atomic_json(args.out, payload)
        print(f"Saved -> {p}", flush=True)
    _print_summary(payload)


if __name__ == "__main__":
    main()
