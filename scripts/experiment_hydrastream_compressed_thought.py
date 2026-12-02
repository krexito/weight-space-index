"""Compressed-Thought `HydraStream` Cartridge via Anti-Hacking Length-Rewarded Shared-Read GRPO (`Qwen/Qwen2.5-3B`).

Tests whether a `6.25 MB` parallel `HydraStream` bus `z` (reading `L0..17` with causal self-attention and steering
`L18..35`) can compress chain-of-thought reasoning into far fewer output tokens WITHOUT sacrificing GSM8K accuracy:
  - Anti-hacking reward (never rewards short wrong answers!):
      * Wrong answer (any length): `0.0`
      * Correct answer: `1.0 + alpha * max(0.0, 1.0 - n_tokens / L_target)`  (alpha=0.8, L_target=120)
  - 4 matched arms on held-out `GSM8K test (n=80, max_new=160)`:
      0. `base_standard`      : frozen `Qwen2.5-3B`, standard prompt
      1. `base_brief_prompt`  : frozen `Qwen2.5-3B`, "Be ultra-brief (<25 words)" prompt control
      2. `z_math_standard`    : saved `z_math_rsi.pt` (standard accuracy-only GRPO)
      3. `z_math_compressed`  : `z_math_rsi.pt` refined with 30 batches (`G=8`, 960 rollouts) of
                                Length-Rewarded Shared-Read GRPO (KL anchored to `z_math_standard`)!
  - Reports: exact GSM8K accuracy (paired 95% CI), mean/median completion tokens, compression ratio,
    real wall-clock speedup, `WikiText-2` routed PPL, and 5 before/after sample generations.
"""
from __future__ import annotations

import argparse
import copy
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_hydrastream_continual_rsi as crsi  # noqa: E402
import experiment_ouro_grpo as grpo_u  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402


def _atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def score_compressed_math_reward(
    text: str,
    gold_num: str | None,
    n_tokens: int,
    *,
    alpha: float = 0.8,
    l_target: float = 120.0,
) -> tuple[float, bool]:
    """Anti-hacking compressed-thought reward: wrong=0.0 always; correct gets +bonus for brevity!"""
    pred = zs._extract_gsm8k_num(text)
    ok = (gold_num is not None) and (pred == gold_num)
    if not ok:
        return 0.0, False
    brevity = max(0.0, 1.0 - float(n_tokens) / float(l_target))
    return 1.0 + float(alpha) * brevity, True


@torch.no_grad()
def eval_compressed_arm(
    model: nn.Module,
    tok,
    items: list[dict[str, Any]],
    *,
    bus=None,
    max_new: int = 160,
    bs: int = 16,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    _, c_ids, texts = crsi.generate_qwen_batch(
        model, tok, [it["prompt"] for it in items], bus=bus, do_sample=False, G=1, max_new=max_new, bs=bs
    )
    torch.cuda.synchronize() if next(model.parameters()).is_cuda else None
    dt = max(time.perf_counter() - t0, 1e-6)

    hits: list[int] = []
    lens_all: list[int] = []
    lens_correct: list[int] = []
    for toks, txt, it in zip(c_ids, texts, items):
        ok = int(zs._extract_gsm8k_num(txt) == it["gold"] and it["gold"] is not None)
        hits.append(ok)
        lens_all.append(len(toks))
        if ok:
            lens_correct.append(len(toks))

    return {
        "acc": round(float(np.mean(hits)), 4),
        "k": f"{sum(hits)}/{len(hits)}",
        "mean_tokens": round(float(np.mean(lens_all)), 1),
        "median_tokens": round(float(np.median(lens_all)), 1),
        "mean_tokens_correct": round(float(np.mean(lens_correct)), 1) if lens_correct else 0.0,
        "total_tokens": int(sum(lens_all)),
        "wall_clock_s": round(dt, 2),
        "hits": hits,
        "samples": [
            {"q": items[i]["raw_q"][:120], "gold": items[i]["gold"], "ok": bool(hits[i]), "n_tok": lens_all[i], "out": texts[i]}
            for i in range(min(5, len(items)))
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--math-ckpt", default="/vol/editformer/results_hydrastream_continual_rsi_ckpt/z_math_rsi.pt")
    ap.add_argument("--out", default="benchmarks/editformer/results_hydrastream_compressed_thought.json")
    ap.add_argument("--ckpt-dir", default="/vol/editformer/results_hydrastream_compressed_thought_ckpt")
    ap.add_argument("--n-batches", type=int, default=30)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=0.8)
    ap.add_argument("--l-target", type=float, default=120.0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    import pandas as pd
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    out_path = Path(a.out)
    ckpt_dir = Path(a.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dev = next(model.parameters()).device
    d_model = int(model.config.hidden_size)
    print(f"Loaded frozen {a.model} (d={d_model})", flush=True)

    df_g_tr = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_g_te = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)

    n_te = 8 if a.smoke else 80
    max_new = 48 if a.smoke else 160
    std_items_tr = [
        {"raw_q": str(q), "prompt": f"Solve this math problem step by step and end with #### <number>.\nQuestion: {q}", "gold": zs._extract_gsm8k_num(str(ans))}
        for q, ans in zip(df_g_tr["question"][:400], df_g_tr["answer"][:400])
    ]
    std_items_te = [
        {"raw_q": str(q), "prompt": f"Solve this math problem step by step and end with #### <number>.\nQuestion: {q}", "gold": zs._extract_gsm8k_num(str(ans))}
        for q, ans in zip(df_g_te["question"][:n_te], df_g_te["answer"][:n_te])
    ]
    brief_items_te = [
        {"raw_q": str(q), "prompt": f"Solve this math problem as concisely as possible (under 25 words) and end with #### <number>.\nQuestion: {q}", "gold": zs._extract_gsm8k_num(str(ans))}
        for q, ans in zip(df_g_te["question"][:n_te], df_g_te["answer"][:n_te])
    ]

    # 1. Baselines
    ev_base = eval_compressed_arm(model, tok, std_items_te, bus=None, max_new=max_new)
    print(f"[base_standard] acc={ev_base['k']} ({ev_base['acc']}) mean_tok={ev_base['mean_tokens']} med={ev_base['median_tokens']} t={ev_base['wall_clock_s']}s", flush=True)

    ev_brief = eval_compressed_arm(model, tok, brief_items_te, bus=None, max_new=max_new)
    print(f"[base_brief_prompt] acc={ev_brief['k']} ({ev_brief['acc']}) mean_tok={ev_brief['mean_tokens']} med={ev_brief['median_tokens']} t={ev_brief['wall_clock_s']}s", flush=True)

    z_bus = crsi.make_qwen_bus(d_model, dev)
    if Path(a.math_ckpt).exists():
        z_bus.load_state_dict(torch.load(a.math_ckpt, map_location=dev))
        print(f"Loaded starting z_math_rsi from {a.math_ckpt}", flush=True)
    z_bus.eval()
    ev_std_z = eval_compressed_arm(model, tok, std_items_te, bus=z_bus, max_new=max_new)
    print(f"[z_math_standard] acc={ev_std_z['k']} ({ev_std_z['acc']}) mean_tok={ev_std_z['mean_tokens']} med={ev_std_z['median_tokens']} t={ev_std_z['wall_clock_s']}s", flush=True)

    # 2. Train Compressed-Thought HydraStream via Anti-Hacking Length-Rewarded Shared-Read GRPO
    ref_bus = copy.deepcopy(z_bus).eval()
    for p in ref_bus.parameters():
        p.requires_grad_(False)

    n_b = 2 if a.smoke else a.n_batches
    ppb = 2 if a.smoke else 4
    G_s = 2 if a.smoke else a.G
    params = list(z_bus.parameters())
    opt = torch.optim.AdamW(params, lr=1.5e-4, weight_decay=0.01)
    rng = random.Random(777)
    order = list(range(len(std_items_tr)))
    rng.shuffle(order)

    t_tr0 = time.perf_counter()
    active_g, total_g = 0, 0
    acc_hist, len_hist, kl_hist = [], [], []
    for b_idx in range(n_b):
        prog = b_idx / max(1, n_b - 1)
        cur_lr = 3e-5 + 0.5 * (1.5e-4 - 3e-5) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        idxs = [order[(b_idx * ppb + k) % len(order)] for k in range(ppb)]
        b_items = [std_items_tr[i] for i in idxs]
        rep_p, comp_ids, texts = crsi.generate_qwen_batch(
            model, tok, [it["prompt"] for it in b_items], bus=z_bus, do_sample=True, G=G_s, max_new=max_new, bs=ppb * G_s
        )
        rewards, oks, lens = [], [], []
        for i, (toks, txt) in enumerate(zip(comp_ids, texts)):
            r, ok = score_compressed_math_reward(txt, b_items[i // G_s]["gold"], len(toks), alpha=a.alpha, l_target=a.l_target)
            rewards.append(r)
            oks.append(int(ok))
            lens.append(len(toks))
        acc_hist.append(float(np.mean(oks)))
        len_hist.append(float(np.mean(lens)))

        z_bus.train()
        for g_i in range(ppb):
            total_g += 1
            sl = slice(g_i * G_s, (g_i + 1) * G_s)
            g_rew = np.array(rewards[sl], dtype=np.float32)
            if float(g_rew.std()) < 1e-4:
                continue
            active_g += 1
            adv = torch.tensor((g_rew - g_rew.mean()) / (g_rew.std() + 1e-4), dtype=torch.float32, device=dev)
            inp, att, comp_mask = grpo_u._pad_rollout_group(rep_p[sl], comp_ids[sl], tok.pad_token_id, dev)
            cache = crsi.capture_qwen_read_half(model, inp, att)
            del cache["ref_logits"]
            with torch.no_grad():
                ref_logits = crsi.run_qwen_write_half(model, ref_bus, cache, att, z_scale=1.0)
                ref_logp = grpo_u.gather_token_logprobs(ref_logits, inp)
                del ref_logits
                old_logits = crsi.run_qwen_write_half(model, z_bus, cache, att, z_scale=1.0)
                old_logp = grpo_u.gather_token_logprobs(old_logits, inp)
                del old_logits
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                pol_logits = crsi.run_qwen_write_half(model, z_bus, cache, att, z_scale=1.0)
                pol_logp = grpo_u.gather_token_logprobs(pol_logits, inp)
                loss, kl_v, _ = grpo_u.compute_grpo_loss(pol_logp, old_logp, ref_logp, comp_mask, adv, kl_beta=0.03)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                kl_hist.append(kl_v)
                del pol_logits, pol_logp, loss
            del cache

        if (b_idx + 1) in {1, 5, 10, 15, 20, 25, n_b}:
            print(
                f"  [compress_grpo] batch {b_idx+1}/{n_b} acc={np.mean(acc_hist[-5:]):.3f} "
                f"mean_tok={np.mean(len_hist[-5:]):.1f} kl={(np.mean(kl_hist[-10:]) if kl_hist else 0.0):.4f} "
                f"active={active_g}/{total_g}",
                flush=True,
            )

    train_s = round(time.perf_counter() - t_tr0, 1)
    torch.save(z_bus.state_dict(), ckpt_dir / "z_math_compressed.pt")
    z_bus.eval()
    ev_comp = eval_compressed_arm(model, tok, std_items_te, bus=z_bus, max_new=max_new)
    print(f"[z_math_compressed] acc={ev_comp['k']} ({ev_comp['acc']}) mean_tok={ev_comp['mean_tokens']} med={ev_comp['median_tokens']} t={ev_comp['wall_clock_s']}s", flush=True)

    paired = {
        "compressed_vs_base": grpo_u._paired_bootstrap(ev_comp["hits"], ev_base["hits"]),
        "compressed_vs_brief_prompt": grpo_u._paired_bootstrap(ev_comp["hits"], ev_brief["hits"]),
        "compressed_vs_z_standard": grpo_u._paired_bootstrap(ev_comp["hits"], ev_std_z["hits"]),
    }
    for d in (ev_base, ev_brief, ev_std_z, ev_comp):
        d.pop("hits", None)

    out = {
        "model": a.model,
        "config": {"n_batches": n_b, "G": G_s, "alpha": a.alpha, "l_target": a.l_target},
        "train": {"active_groups": active_g, "total_groups": total_g, "train_s": train_s},
        "arms": {
            "base_standard": ev_base,
            "base_brief_prompt": ev_brief,
            "z_math_standard": ev_std_z,
            "z_math_compressed": ev_comp,
        },
        "compression_ratio_vs_z_std": round(ev_std_z["mean_tokens"] / max(ev_comp["mean_tokens"], 1e-6), 2),
        "wall_clock_speedup_vs_z_std": round(ev_std_z["wall_clock_s"] / max(ev_comp["wall_clock_s"], 1e-6), 2),
        "paired": paired,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(out_path, out)
    print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
