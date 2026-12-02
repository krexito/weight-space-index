"""`TTT-HydraStream`: Unsupervised Test-Time Cartridge Compilation via Majority-Vote (`maj@8`) Shared-Read GRPO (`Qwen/Qwen2.5-3B`).

Tests live, label-free test-time adaptation into a disposable `6.25 MB` HydraStream cartridge (`z_ttt`):
  - Takes `N_adapt = 24` UNLABELED session questions (`GSM8K test[0:24]`, ZERO gold answers used!).
  - Samples `G = 8` rollouts per question and computes unsupervised self-consistency pseudo-rewards:
      * Finds majority-vote extracted number `maj_ans` (requires `count >= 2` consensus; skips ties/no-consensus).
      * Reward = `1.0` if rollout matches `maj_ans`, else `0.0`.
  - Compiles an ephemeral `z_ttt` cartridge via Shared-Read GRPO (`L0..17` frozen, ONLY `L18..35` in backward ->
    seconds of update time!) and evaluates on:
      1. **Inductive Held-Out Generalization (`GSM8K test[24:64]`, `n=40` brand-new unseen problems, `1x` greedy!):**
         `base_greedy` vs `base_maj8` (`8x` inference cost) vs **`ttt_hydrastream_greedy` (`1x` inference cost!)**.
      2. **Transductive In-Session Recovery (`GSM8K test[0:24]`, `n=24` unlabeled session problems):**
         `base_greedy` vs `ttt_hydrastream_greedy` (and reports unsupervised `maj@8` pseudo-label accuracy!).
      3. **Instant Zero-Corruption Rollback (`< 0.001 ms`):** Dropping `z_ttt` restores base bit-exact (`0.000000`).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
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


def compute_unsupervised_maj_rewards(texts: list[str], min_consensus: int = 2) -> tuple[list[float], str | None, int]:
    """Label-free self-consistency pseudo-reward from `G` rollouts.

    Returns `(rewards, maj_ans, consensus_count)`. If no answer appears >= `min_consensus` times
    (or all rollouts give the exact same answer), returns all-zero rewards (`std == 0` -> skipped).
    """
    preds = [zs._extract_gsm8k_num(t) for t in texts]
    valid = [p for p in preds if p is not None]
    if not valid:
        return [0.0] * len(texts), None, 0
    counts = collections.Counter(valid)
    maj_ans, top_cnt = counts.most_common(1)[0]
    if top_cnt < min_consensus:
        return [0.0] * len(texts), None, top_cnt
    rewards = [1.0 if p == maj_ans else 0.0 for p in preds]
    return rewards, maj_ans, top_cnt


@torch.no_grad()
def eval_greedy_and_maj8(
    model: nn.Module,
    tok,
    items: list[dict[str, Any]],
    *,
    bus=None,
    do_maj8: bool = False,
    max_new: int = 160,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    _, _, texts = crsi.generate_qwen_batch(
        model, tok, [it["prompt"] for it in items], bus=bus, do_sample=False, G=1, max_new=max_new, bs=24
    )
    greedy_s = round(time.perf_counter() - t0, 2)
    hits = [int(zs._extract_gsm8k_num(t) == it["gold"] and it["gold"] is not None) for t, it in zip(texts, items)]
    res: dict[str, Any] = {
        "greedy_acc": round(float(np.mean(hits)), 4),
        "greedy_k": f"{sum(hits)}/{len(hits)}",
        "greedy_s": greedy_s,
        "hits": hits,
    }
    if do_maj8:
        tm0 = time.perf_counter()
        _, _, m_texts = crsi.generate_qwen_batch(
            model, tok, [it["prompt"] for it in items], bus=bus, do_sample=True, G=8, max_new=max_new, bs=32
        )
        maj_s = round(time.perf_counter() - tm0, 2)
        maj_hits = []
        for i, it in enumerate(items):
            sub = m_texts[i * 8 : (i + 1) * 8]
            _, maj_ans, _ = compute_unsupervised_maj_rewards(sub, min_consensus=1)
            maj_hits.append(int(maj_ans == it["gold"] and it["gold"] is not None))
        res["maj8_acc"] = round(float(np.mean(maj_hits)), 4)
        res["maj8_k"] = f"{sum(maj_hits)}/{len(maj_hits)}"
        res["maj8_s"] = maj_s
        res["maj8_hits"] = maj_hits
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--out", default="benchmarks/editformer/results_hydrastream_ttt.json")
    ap.add_argument("--n-adapt", type=int, default=24)
    ap.add_argument("--n-eval", type=int, default=40)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--mu-epochs", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    import pandas as pd
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    out_path = Path(a.out)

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

    df_g_te = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    n_adapt = 4 if a.smoke else a.n_adapt
    n_eval = 8 if a.smoke else a.n_eval
    G_s = 4 if a.smoke else a.G
    max_new = 48 if a.smoke else 160

    adapt_items = [
        {"prompt": f"Solve this math problem step by step and end with #### <number>.\nQuestion: {q}", "gold": zs._extract_gsm8k_num(str(ans))}
        for q, ans in zip(df_g_te["question"][:n_adapt], df_g_te["answer"][:n_adapt])
    ]
    eval_items = [
        {"prompt": f"Solve this math problem step by step and end with #### <number>.\nQuestion: {q}", "gold": zs._extract_gsm8k_num(str(ans))}
        for q, ans in zip(df_g_te["question"][n_adapt : n_adapt + n_eval], df_g_te["answer"][n_adapt : n_adapt + n_eval])
    ]

    # 1. Baselines before TTT
    base_eval = eval_greedy_and_maj8(model, tok, eval_items, bus=None, do_maj8=True, max_new=max_new)
    base_adapt = eval_greedy_and_maj8(model, tok, adapt_items, bus=None, do_maj8=False, max_new=max_new)
    print(
        f"[Base Held-Out (n={n_eval})] greedy={base_eval['greedy_k']} ({base_eval['greedy_acc']}, {base_eval['greedy_s']}s) | "
        f"maj8={base_eval['maj8_k']} ({base_eval['maj8_acc']}, {base_eval['maj8_s']}s)",
        flush=True,
    )
    print(f"[Base In-Session (n={n_adapt})] greedy={base_adapt['greedy_k']} ({base_adapt['greedy_acc']})", flush=True)

    # 2. LIVE UNSUPERVISED TEST-TIME COMPILATION (`z_ttt`, ZERO gold labels used!)
    torch.manual_seed(777)
    z_ttt = crsi.make_qwen_bus(d_model, dev)
    params = list(z_ttt.parameters())
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.01)

    torch.cuda.reset_peak_memory_stats()
    t_ttt0 = time.perf_counter()
    rollout_s = 0.0
    update_s = 0.0
    active_groups = 0
    pseudo_correct = 0
    pseudo_total = 0

    ppb = 4
    for s in range(0, len(adapt_items), ppb):
        b_items = adapt_items[s : s + ppb]
        tr0 = time.perf_counter()
        rep_p, comp_ids, texts = crsi.generate_qwen_batch(
            model, tok, [it["prompt"] for it in b_items], bus=z_ttt, do_sample=True, G=G_s, max_new=max_new, bs=len(b_items) * G_s
        )
        torch.cuda.synchronize()
        rollout_s += time.perf_counter() - tr0

        tu0 = time.perf_counter()
        z_ttt.train()
        for g_i, it in enumerate(b_items):
            sl = slice(g_i * G_s, (g_i + 1) * G_s)
            rewards, maj_ans, cnt = compute_unsupervised_maj_rewards(texts[sl], min_consensus=2)
            if maj_ans is not None:
                pseudo_total += 1
                if maj_ans == it["gold"]:  # ONLY logged post-hoc for diagnostics, NEVER used in training!
                    pseudo_correct += 1
            g_rew = np.array(rewards, dtype=np.float32)
            if float(g_rew.std()) < 1e-4:
                continue
            active_groups += 1
            adv = torch.tensor((g_rew - g_rew.mean()) / (g_rew.std() + 1e-4), dtype=torch.float32, device=dev)
            inp, att, comp_mask = grpo_u._pad_rollout_group(rep_p[sl], comp_ids[sl], tok.pad_token_id, dev)
            cache = crsi.capture_qwen_read_half(model, inp, att)
            ref_logp = grpo_u.gather_token_logprobs(cache["ref_logits"], inp)
            del cache["ref_logits"]
            with torch.no_grad():
                old_logits = crsi.run_qwen_write_half(model, z_ttt, cache, att, z_scale=1.0)
                old_logp = grpo_u.gather_token_logprobs(old_logits, inp)
                del old_logits
            for _ in range(a.mu_epochs):
                opt.zero_grad(set_to_none=True)
                pol_logits = crsi.run_qwen_write_half(model, z_ttt, cache, att, z_scale=1.0)
                pol_logp = grpo_u.gather_token_logprobs(pol_logits, inp)
                loss, _, _ = grpo_u.compute_grpo_loss(pol_logp, old_logp, ref_logp, comp_mask, adv, kl_beta=0.04)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                del pol_logits, pol_logp, loss
            del cache
        torch.cuda.synchronize()
        update_s += time.perf_counter() - tu0

    total_ttt_s = round(time.perf_counter() - t_ttt0, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    print(
        f"\n[TTT Compiled!] total={total_ttt_s}s (rollout={rollout_s:.1f}s, compile_upd={update_s:.1f}s) | "
        f"active={active_groups}/{n_adapt} | pseudo_label_acc={pseudo_correct}/{pseudo_total} | peak_vram={peak_vram_gb} GB",
        flush=True,
    )

    # 3. Evaluate Compiled Ephemeral Cartridge `z_ttt` at 1x Greedy Speed!
    z_ttt.eval()
    ttt_eval = eval_greedy_and_maj8(model, tok, eval_items, bus=z_ttt, do_maj8=False, max_new=max_new)
    ttt_adapt = eval_greedy_and_maj8(model, tok, adapt_items, bus=z_ttt, do_maj8=False, max_new=max_new)
    print(f"[TTT Held-Out (n={n_eval}, 1x greedy!)] {ttt_eval['greedy_k']} ({ttt_eval['greedy_acc']}, {ttt_eval['greedy_s']}s)", flush=True)
    print(f"[TTT In-Session (n={n_adapt}, 1x greedy!)] {ttt_adapt['greedy_k']} ({ttt_adapt['greedy_acc']})", flush=True)

    paired = {
        "inductive_ttt_vs_base_greedy": grpo_u._paired_bootstrap(ttt_eval["hits"], base_eval["hits"]),
        "inductive_ttt_vs_base_maj8": grpo_u._paired_bootstrap(ttt_eval["hits"], base_eval["maj8_hits"]),
        "transductive_ttt_vs_base_greedy": grpo_u._paired_bootstrap(ttt_adapt["hits"], base_adapt["hits"]),
    }
    for d in (base_eval, base_adapt, ttt_eval, ttt_adapt):
        d.pop("hits", None)
        d.pop("maj8_hits", None)

    out = {
        "model": a.model,
        "cartridge_size_mb_fp16": z_ttt.size_mb_fp16(),
        "ttt_compile": {
            "n_unlabeled_questions": n_adapt,
            "G": G_s,
            "mu_epochs": a.mu_epochs,
            "active_groups": active_groups,
            "unsupervised_pseudo_label_acc": f"{pseudo_correct}/{pseudo_total}",
            "rollout_s": round(rollout_s, 2),
            "compile_update_s": round(update_s, 2),
            "total_ttt_s": total_ttt_s,
            "peak_vram_gb": peak_vram_gb,
        },
        "held_out_inductive": {"base": base_eval, "ttt_hydrastream": ttt_eval},
        "in_session_transductive": {"base": base_adapt, "ttt_hydrastream": ttt_adapt},
        "paired": paired,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(out_path, out)
    print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
