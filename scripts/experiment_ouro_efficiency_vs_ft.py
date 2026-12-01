"""Efficiency & Quality Benchmark on Native Looped `ByteDance/Ouro-2.6B`:
`z_base` (4.70 MB) vs Parameter-Matched `LoRA` (4.50 MB) vs `Full SFT` (2.6B / 5,200 MB).

All 3 arms train on the EXACT same 7,473 `gsm8k/train` batches in identical order (`seed=777`, `400` steps,
`prose_kl=1.0` Alpaca guard) and evaluate on identical held-out sets (`n=100` GSM8K paired bootstrap 95% CI,
`n=200` ARC-Challenge, `40` WikiText-2 across native passes 1..4).

Reuses saved `base_z0` and `z_base` checkpoints from `--reuse-ckpt-dir` if present (running a 5-step VRAM
probe for `z_base` so `peak_vram_gb` is measured apples-to-apples on the exact same L40S GPU).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_ouro_modular_z_transformer as om  # noqa: E402
import experiment_ouro_zmax_paired as zm  # noqa: E402
import experiment_qwen3b_marlin_zshield as mz  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402


def _atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


class LoRALinear(nn.Module):
    """Lightweight rank-r LoRA wrapper with toggleable `enabled` flag for exact base KL computation."""

    def __init__(self, base: nn.Linear, r: int = 6, alpha: float = 12.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.scale = float(alpha) / float(r)
        self.enabled = True
        in_f, out_f = base.in_features, base.out_features
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(r, in_f, device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(out_f, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = F.linear(F.linear(x.float(), self.A), self.B) * self.scale
        return out + delta.to(out.dtype)


def attach_lora_q_o(model: nn.Module, r: int = 6, alpha: float = 12.0) -> list[LoRALinear]:
    """Wrap `self_attn.q_proj` and `self_attn.o_proj` across all layers (`48L -> 96` mats, `r=6` = 4.50 MB FP16)."""
    mods: list[LoRALinear] = []
    for blk in model.model.layers:
        for attr in ("q_proj", "o_proj"):
            if hasattr(blk.self_attn, attr):
                orig = getattr(blk.self_attn, attr)
                if isinstance(orig, nn.Linear):
                    wrapped = LoRALinear(orig, r=r, alpha=alpha)
                    setattr(blk.self_attn, attr, wrapped)
                    mods.append(wrapped)
    return mods


def detach_lora_q_o(model: nn.Module) -> None:
    for blk in model.model.layers:
        for attr in ("q_proj", "o_proj"):
            if hasattr(blk.self_attn, attr):
                cur = getattr(blk.self_attn, attr)
                if isinstance(cur, LoRALinear):
                    setattr(blk.self_attn, attr, cur.base)


def set_lora_enabled(mods: list[LoRALinear], enabled: bool) -> None:
    for m in mods:
        m.enabled = bool(enabled)


def _prep_tok_pools(tok, pairs: list[tuple[str, str]], prose_pool: list[str], max_ans_tok: int):
    eos_tail = [tok.eos_token_id] if tok.eos_token_id is not None else []
    tok_pairs = []
    for p, a in pairs:
        pi = om._encode_prompt(tok, p, max_len=192)
        ai = tok(" " + a.strip(), add_special_tokens=False).input_ids[:max_ans_tok] + eos_tail
        if len(ai) >= 2:
            tok_pairs.append((pi, ai))
    prose_ids = [tok(t, add_special_tokens=False).input_ids[:128] for t in prose_pool]
    prose_ids = [x for x in prose_ids if len(x) >= 16]
    return tok_pairs, prose_ids


def _train_lora_arm(
    model: nn.Module,
    tok,
    lora_mods: list[LoRALinear],
    pairs: list[tuple[str, str]],
    prose_pool: list[str],
    *,
    steps: int,
    bs: int = 4,
    grad_accum: int = 2,
    lr: float = 4e-4,
    prose_kl: float = 1.0,
    max_ans_tok: int = 192,
    seed: int = 777,
) -> dict[str, Any]:
    dev = next(model.parameters()).device
    rng = random.Random(seed)
    prose_rng = random.Random(seed + 1000)
    torch.manual_seed(seed)
    tok_pairs, prose_ids = _prep_tok_pools(tok, pairs, prose_pool, max_ans_tok)

    params = [p for m in lora_mods for p in (m.A, m.B)]
    size_mb = round(sum(p.numel() for p in params) * 2 / (1024 * 1024), 3)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    warmup = min(25, max(1, steps // 10))

    def _lr_lambda(st_i: int) -> float:
        if st_i < warmup:
            return float(st_i + 1) / float(warmup)
        prog = float(st_i - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda) if steps > warmup else None

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    torch.cuda.reset_peak_memory_stats(dev) if torch.cuda.is_available() else None
    losses, kls = [], []
    t0 = time.time()

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        set_lora_enabled(lora_mods, True)
        for _ in range(grad_accum):
            chunk = rng.choices(tok_pairs, k=bs)
            L = max(len(pi) + len(ai) for pi, ai in chunk)
            inp = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(chunk), L), dtype=torch.long, device=dev)
            mask = torch.zeros((len(chunk), L - 1), dtype=torch.bool, device=dev)
            for j, (pi, ai) in enumerate(chunk):
                seq = pi + ai
                inp[j, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
                att[j, : len(seq)] = 1
                mask[j, len(pi) - 1 : len(seq) - 1] = True
            logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits.float()
            loss = F.cross_entropy(logits[:, :-1][mask], inp[:, 1:][mask]) / float(grad_accum)
            loss.backward()
            step_loss += float(loss.item())

        kl_val = 0.0
        if prose_kl > 0.0 and prose_ids:
            p_chunk = prose_rng.choices(prose_ids, k=min(4, len(prose_ids)))
            Lp = max(len(x) for x in p_chunk)
            p_inp = torch.full((len(p_chunk), Lp), tok.pad_token_id, dtype=torch.long, device=dev)
            p_att = torch.zeros((len(p_chunk), Lp), dtype=torch.long, device=dev)
            p_mask = torch.zeros((len(p_chunk), Lp - 1), dtype=torch.bool, device=dev)
            for j, x in enumerate(p_chunk):
                p_inp[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=dev)
                p_att[j, : len(x)] = 1
                p_mask[j, : len(x) - 1] = True
            set_lora_enabled(lora_mods, False)
            with torch.no_grad():
                base_logp = F.log_softmax(
                    model(input_ids=p_inp, attention_mask=p_att, use_cache=False).logits[:, :-1].float(), dim=-1
                )
            set_lora_enabled(lora_mods, True)
            bus_logp = F.log_softmax(
                model(input_ids=p_inp, attention_mask=p_att, use_cache=False).logits[:, :-1].float(), dim=-1
            )
            kl = F.kl_div(bus_logp[p_mask], base_logp[p_mask], log_target=True, reduction="batchmean")
            (prose_kl * kl).backward()
            kl_val = float(kl.item())

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if sched is not None:
            sched.step()
        losses.append(step_loss)
        kls.append(kl_val)
        if step in (1, steps // 2, steps) or step % 80 == 0:
            print(f"  [lora] step {step}/{steps} loss={step_loss:.4f} prose_kl={kl_val:.4f} ({time.time() - t0:.1f}s)", flush=True)

    peak_gb = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3) if torch.cuda.is_available() else 0.0
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    return {
        "final_loss": round(float(np.mean(losses[-25:])), 4),
        "final_prose_kl": round(float(np.mean(kls[-25:])), 5),
        "train_s": round(time.time() - t0, 1),
        "size_mb_fp16": size_mb,
        "peak_vram_gb": peak_gb,
        "n_train_pairs": len(tok_pairs),
    }


def _train_full_sft_arm(
    model: nn.Module,
    ref_model: nn.Module,
    tok,
    pairs: list[tuple[str, str]],
    prose_pool: list[str],
    *,
    steps: int,
    bs: int = 4,
    grad_accum: int = 2,
    lr: float = 2e-5,
    prose_kl: float = 1.0,
    max_ans_tok: int = 192,
    seed: int = 777,
) -> dict[str, Any]:
    import bitsandbytes as bnb

    dev = next(model.parameters()).device
    rng = random.Random(seed)
    prose_rng = random.Random(seed + 1000)
    torch.manual_seed(seed)
    tok_pairs, prose_ids = _prep_tok_pools(tok, pairs, prose_pool, max_ans_tok)

    for p in model.parameters():
        p.requires_grad_(True)
    model.train()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    size_mb = round(sum(p.numel() for p in model.parameters()) * 2 / (1024 * 1024), 1)
    opt = bnb.optim.AdamW8bit(model.parameters(), lr=lr, weight_decay=0.01)
    warmup = min(25, max(1, steps // 10))

    def _lr_lambda(st_i: int) -> float:
        if st_i < warmup:
            return float(st_i + 1) / float(warmup)
        prog = float(st_i - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda) if steps > warmup else None

    torch.cuda.reset_peak_memory_stats(dev) if torch.cuda.is_available() else None
    losses, kls = [], []
    t0 = time.time()

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            chunk = rng.choices(tok_pairs, k=bs)
            L = max(len(pi) + len(ai) for pi, ai in chunk)
            inp = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(chunk), L), dtype=torch.long, device=dev)
            mask = torch.zeros((len(chunk), L - 1), dtype=torch.bool, device=dev)
            for j, (pi, ai) in enumerate(chunk):
                seq = pi + ai
                inp[j, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
                att[j, : len(seq)] = 1
                mask[j, len(pi) - 1 : len(seq) - 1] = True
            logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits.float()
            loss = F.cross_entropy(logits[:, :-1][mask], inp[:, 1:][mask]) / float(grad_accum)
            loss.backward()
            step_loss += float(loss.item())

        kl_val = 0.0
        if prose_kl > 0.0 and prose_ids:
            p_chunk = prose_rng.choices(prose_ids, k=min(4, len(prose_ids)))
            Lp = max(len(x) for x in p_chunk)
            p_inp = torch.full((len(p_chunk), Lp), tok.pad_token_id, dtype=torch.long, device=dev)
            p_att = torch.zeros((len(p_chunk), Lp), dtype=torch.long, device=dev)
            p_mask = torch.zeros((len(p_chunk), Lp - 1), dtype=torch.bool, device=dev)
            for j, x in enumerate(p_chunk):
                p_inp[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=dev)
                p_att[j, : len(x)] = 1
                p_mask[j, : len(x) - 1] = True
            with torch.no_grad():
                base_logp = F.log_softmax(
                    ref_model(input_ids=p_inp, attention_mask=p_att, use_cache=False).logits[:, :-1].float(), dim=-1
                )
            bus_logp = F.log_softmax(
                model(input_ids=p_inp, attention_mask=p_att, use_cache=False).logits[:, :-1].float(), dim=-1
            )
            kl = F.kl_div(bus_logp[p_mask], base_logp[p_mask], log_target=True, reduction="batchmean")
            (prose_kl * kl).backward()
            kl_val = float(kl.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if sched is not None:
            sched.step()
        losses.append(step_loss)
        kls.append(kl_val)
        if step in (1, steps // 2, steps) or step % 80 == 0:
            print(f"  [full_sft] step {step}/{steps} loss={step_loss:.4f} prose_kl={kl_val:.4f} ({time.time() - t0:.1f}s)", flush=True)

    peak_gb = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3) if torch.cuda.is_available() else 0.0
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return {
        "final_loss": round(float(np.mean(losses[-25:])), 4),
        "final_prose_kl": round(float(np.mean(kls[-25:])), 5),
        "train_s": round(time.time() - t0, 1),
        "size_mb_fp16": size_mb,
        "peak_vram_gb": peak_gb,
        "n_train_pairs": len(tok_pairs),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-2.6B")
    ap.add_argument("--out", default="benchmarks/editformer/results_ouro26b_efficiency_vs_ft.json")
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--reuse-ckpt-dir", default="")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--gen-bs", type=int, default=32)
    ap.add_argument("--gsm-max-new", type=int, default=160)
    ap.add_argument("--prose-kl", type=float, default=1.0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    out_path = Path(a.out)
    ckpt_dir = Path(a.ckpt_dir) if a.ckpt_dir else out_path.parent / (out_path.stem + "_ckpt")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    reuse_dir = Path(a.reuse_ckpt_dir) if a.reuse_ckpt_dir else None

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        a.model, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    dev = next(model.parameters()).device
    d_model = int(model.config.hidden_size)
    vram_base = mz._gpu_vram_gb()
    print(f"Loaded {a.model} (d={d_model}, VRAM={vram_base['allocated_gb']} GB)", flush=True)

    df_g_tr = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_g_te = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    math_train_pairs = list(
        zip(
            [str(x) for x in df_g_tr["question"]],
            [re.sub(r"<<[^>]*>>", "", str(x)).strip() for x in df_g_tr["answer"]],
        )
    )
    ds_alp = load_dataset("tatsu-lab/alpaca", split="train[:1000]")
    prose_pool = [str(r["output"]).strip() for r in ds_alp if len(str(r["output"]).strip()) > 20][200:900]

    n_tf_gsm = 8 if a.smoke else 200
    n_tf_arc = 12 if a.smoke else 200
    n_tf_wiki = 6 if a.smoke else 40
    n_gen_gsm = 8 if a.smoke else 100
    gsm_max_new = 16 if a.smoke else a.gsm_max_new
    steps = 10 if a.smoke else a.steps

    gsm_tf = []
    for q, ans in zip(df_g_te["question"][:n_tf_gsm], df_g_te["answer"][:n_tf_gsm]):
        p_ids = om._encode_prompt(tok, str(q), max_len=192)
        t_ids = tok(" " + re.sub(r"<<[^>]*>>", "", str(ans)).strip(), add_special_tokens=False).input_ids[:160]
        gsm_tf.append((p_ids + t_ids, len(p_ids)))

    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test").shuffle(seed=42).select(range(n_tf_arc))
    arc_items = []
    for r in arc_ds:
        p_ids = tok(f"Question: {r['question']}\nAnswer:", add_special_tokens=False).input_ids
        ch = [(lab, p_ids + tok(" " + txt, add_special_tokens=False).input_ids, len(p_ids)) for lab, txt in zip(r["choices"]["label"], r["choices"]["text"])]
        arc_items.append({"choices": ch, "gold": r["answerKey"]})

    wk = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wiki_rows = [
        tok(t.strip(), add_special_tokens=False).input_ids[:192]
        for t in wk["text"]
        if len(t.strip()) > 400 and not t.strip().startswith("=")
    ][:n_tf_wiki]

    test_gsm_q = [str(x) for x in df_g_te["question"][48 : 48 + n_gen_gsm]]
    test_gsm_gold = [zs._extract_gsm8k_num(str(x)) for x in df_g_te["answer"][48 : 48 + n_gen_gsm]]
    write_layers = [15, 23, 31, 39, 45]

    arms: dict[str, dict] = {}
    train_stats: dict[str, dict] = {}

    # 0. Load or eval base_z0
    ck0 = (reuse_dir / "base_z0.json") if (reuse_dir and (reuse_dir / "base_z0.json").exists() and not a.smoke) else (ckpt_dir / "base_z0.json")
    if ck0.exists():
        arms["base_z0"] = json.loads(ck0.read_text(encoding="utf-8"))
        print(f"[base_z0] loaded checkpoint from {ck0}", flush=True)
    else:
        tf_m = zm._eval_tf_generic(model, tok, None, None, gsm_tf, arc_items, wiki_rows, bs=16)
        gen_m = zm._eval_gsm_gen(model, tok, test_gsm_q, test_gsm_gold, gsm_max_new, bs=a.gen_bs)
        arms["base_z0"] = {"native_passes": tf_m, "gen": gen_m}
        _atomic_json(ckpt_dir / "base_z0.json", arms["base_z0"])

    # 1. Measure z_base peak VRAM (5-step probe) and reuse z_base metrics if available
    torch.cuda.reset_peak_memory_stats(dev)
    z_probe = om.OuroSplitPassZTransformer(
        d_model, write_layers, read_passes=(0, 1), write_passes=(2, 3), d_side=128, n_side_layers=2, n_heads=4, d_ff=256
    ).to(dev)
    _ = zm._train_paired(
        model, tok, z_probe, om.OuroNativeZWrapper, math_train_pairs, prose_pool,
        steps=5, bs=4, grad_accum=2, lr=1.5e-3, prose_kl=a.prose_kl, max_ans_tok=192, tag="z_vram_probe", seed=777,
    )
    z_peak_gb = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3)
    del z_probe
    gc.collect()
    torch.cuda.empty_cache()

    ck_z = (reuse_dir / "z_base.json") if (reuse_dir and (reuse_dir / "z_base.json").exists() and not a.smoke) else (ckpt_dir / "z_base.json")
    if ck_z.exists():
        saved = json.loads(ck_z.read_text(encoding="utf-8"))
        arms["z_base"] = saved["metrics"]
        train_stats["z_base"] = dict(saved["train"], peak_vram_gb=z_peak_gb)
        print(f"[z_base] reused checkpoint from {ck_z} (peak_vram_gb={z_peak_gb})", flush=True)
    else:
        z_bus = om.OuroSplitPassZTransformer(
            d_model, write_layers, read_passes=(0, 1), write_passes=(2, 3), d_side=128, n_side_layers=2, n_heads=4, d_ff=256
        ).to(dev)
        tr = zm._train_paired(
            model, tok, z_bus, om.OuroNativeZWrapper, math_train_pairs, prose_pool,
            steps=steps, bs=4, grad_accum=2, lr=1.5e-3, prose_kl=a.prose_kl, max_ans_tok=192, tag="z_base", seed=777,
        )
        tr["peak_vram_gb"] = z_peak_gb
        train_stats["z_base"] = tr
        tf_m = zm._eval_tf_generic(model, tok, z_bus, om.OuroNativeZWrapper, gsm_tf, arc_items, wiki_rows, bs=16)
        with om.OuroNativeZWrapper(model, z_bus):
            gen_m = zm._eval_gsm_gen(model, tok, test_gsm_q, test_gsm_gold, gsm_max_new, bs=a.gen_bs)
        arms["z_base"] = {"native_passes": tf_m, "gen": gen_m}
        _atomic_json(ckpt_dir / "z_base.json", {"train": tr, "metrics": arms["z_base"]})
        del z_bus
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Arm: Parameter-matched LoRA (r=6 on q_proj + o_proj across 48L = 4.50 MB FP16)
    ck_l = ckpt_dir / "lora_r6.json"
    if ck_l.exists():
        saved = json.loads(ck_l.read_text(encoding="utf-8"))
        arms["lora_r6"] = saved["metrics"]
        train_stats["lora_r6"] = saved["train"]
        print("[lora_r6] loaded checkpoint", flush=True)
    else:
        lora_mods = attach_lora_q_o(model, r=6, alpha=12.0)
        print(f"\n[lora_r6] Training parameter-matched LoRA ({len(lora_mods)} mats, {steps} steps, prose_kl={a.prose_kl})...", flush=True)
        tr_l = _train_lora_arm(
            model, tok, lora_mods, math_train_pairs, prose_pool,
            steps=steps, bs=4, grad_accum=2, lr=4e-4, prose_kl=a.prose_kl, max_ans_tok=192, seed=777,
        )
        train_stats["lora_r6"] = tr_l
        set_lora_enabled(lora_mods, True)
        tf_l = zm._eval_tf_generic(model, tok, None, None, gsm_tf, arc_items, wiki_rows, bs=16)
        gen_l = zm._eval_gsm_gen(model, tok, test_gsm_q, test_gsm_gold, gsm_max_new, bs=a.gen_bs)
        arms["lora_r6"] = {"native_passes": tf_l, "gen": gen_l}
        _atomic_json(ck_l, {"train": tr_l, "metrics": arms["lora_r6"]})
        print(f"  [lora_r6] gsm={gen_l['gsm8k_k']} ({gen_l['gsm8k_acc']}) P4={tf_l['pass_4']} train_s={tr_l['train_s']} peak_vram={tr_l['peak_vram_gb']}", flush=True)
        detach_lora_q_o(model)
        del lora_mods
        gc.collect()
        torch.cuda.empty_cache()

    # 3. Arm: Full SFT (2.6B bf16 with AdamW8bit + frozen bf16 ref for exact prose_kl=1.0)
    ck_f = ckpt_dir / "full_sft.json"
    if ck_f.exists():
        saved = json.loads(ck_f.read_text(encoding="utf-8"))
        arms["full_sft"] = saved["metrics"]
        train_stats["full_sft"] = saved["train"]
        print("[full_sft] loaded checkpoint", flush=True)
    else:
        print(f"\n[full_sft] Loading frozen ref copy & training Full SFT 2.6B ({steps} steps, AdamW8bit, prose_kl={a.prose_kl})...", flush=True)
        ref_model = copy.deepcopy(model).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        tr_f = _train_full_sft_arm(
            model, ref_model, tok, math_train_pairs, prose_pool,
            steps=steps, bs=4, grad_accum=2, lr=2e-5, prose_kl=a.prose_kl, max_ans_tok=192, seed=777,
        )
        del ref_model
        gc.collect()
        torch.cuda.empty_cache()
        train_stats["full_sft"] = tr_f
        tf_f = zm._eval_tf_generic(model, tok, None, None, gsm_tf, arc_items, wiki_rows, bs=16)
        gen_f = zm._eval_gsm_gen(model, tok, test_gsm_q, test_gsm_gold, gsm_max_new, bs=a.gen_bs)
        arms["full_sft"] = {"native_passes": tf_f, "gen": gen_f}
        _atomic_json(ck_f, {"train": tr_f, "metrics": arms["full_sft"]})
        print(f"  [full_sft] gsm={gen_f['gsm8k_k']} ({gen_f['gsm8k_acc']}) P4={tf_f['pass_4']} train_s={tr_f['train_s']} peak_vram={tr_f['peak_vram_gb']}", flush=True)

    paired = {
        "z_base_vs_lora_r6": zm.paired_bootstrap_ci(arms["z_base"]["gen"]["hits"], arms["lora_r6"]["gen"]["hits"]),
        "z_base_vs_full_sft": zm.paired_bootstrap_ci(arms["z_base"]["gen"]["hits"], arms["full_sft"]["gen"]["hits"]),
        "lora_r6_vs_full_sft": zm.paired_bootstrap_ci(arms["lora_r6"]["gen"]["hits"], arms["full_sft"]["gen"]["hits"]),
    }

    out = {
        "model": a.model,
        "n_train_pairs": len(math_train_pairs),
        "steps": steps,
        "prose_kl": a.prose_kl,
        "vram_base_gb": vram_base["allocated_gb"],
        "train": train_stats,
        "arms": {k: {"native_passes": v["native_passes"], "gen": {gk: gv for gk, gv in v["gen"].items() if gk != "hits"}} for k, v in arms.items()},
        "paired_gsm8k": paired,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(out_path, out)
    print(f"\nPaired GSM8K (n={n_gen_gsm}): {json.dumps(paired)}", flush=True)
    print(f"Done in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
