"""EXPERIMENTAL: is Qwen3.5-0.8B's no-think MATH-500 score capped by the token budget? (stage 1 of "0.8B max v2")

The 3-track max comparison (benchmarks/qwen08b_max/results_qwen08b_max_full_modal_a100.json) ran base no-think at
1536 tokens: 39.5% with 42% of answers truncated; k=4 majority (over the LoRA arm) 48.0%, pass@4 53.0%.
Here: the same 200-problem split (load_math500_split seed 42), same prompt (format_math500_prompt_ids, no thinking),
same sampling (lr.SAMPLING temperature/top_p/top_k, no presence penalty, as _batched_hf_generate), K samples per
problem at --max-tokens (default 4096) in vLLM. The 1536 arm is the SAME samples cut at 1536 tokens and regraded, so
every 4096 vs 1536 comparison is paired on identical text.
Reported per budget: sample-1 accuracy, mean single-sample accuracy over the K, truncation and loop rates,
majority@K (unweighted, ties to the earliest sample), pass@K; paired bootstrap CIs 4096 vs 1536.

  python scripts/experiment_qwen08b_budget_vote.py --model DIR --out R.json [--limit N --max-tokens 64]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import discover_math500_blind as dm  # noqa: E402
import experiment_pocket_moe_math500 as pm  # noqa: E402
import moi_loop_router_vllm as lr  # noqa: E402

OLD_BUDGET = 1536


def grade(ids: list[int], finish: str, gold: str, tok, eos: set[int], budget: int) -> dict:
    if len(ids) > budget:
        ids, finish = ids[:budget], "length"
    g = dm.grade_math(ids, finish, gold, tok, eos, budget)
    return {"correct": bool(g["correct"]), "truncated": bool(g["truncated"]), "looped": bool(g["looped_killed"]),
            "pred": g["pred"], "norm": dm._norm_latex(g["pred"]) if g["pred"] and not g["looped_killed"] else ""}


def vote(rows: list[dict], gold: str) -> tuple[bool, bool]:
    c = Counter(r["norm"] for r in rows if r["norm"])
    if not c:
        return False, False
    best = max(c.values())
    winner = next(r for r in rows if r["norm"] and c[r["norm"]] == best)
    return bool(dm._math_equal(winner["pred"], gold)), any(r["correct"] for r in rows)


def boot(a, b, n=4000, seed=0) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    d = [float((a[i] - b[i]).mean()) for i in (rng.integers(0, len(a), len(a)) for _ in range(n))]
    return {"diff": round(float((a - b).mean()), 4), "ci95": [round(float(np.percentile(d, 2.5)), 4),
                                                              round(float(np.percentile(d, 97.5)), 4)],
            "wins": int(((a == 1) & (b == 0)).sum()), "losses": int(((a == 0) & (b == 1)).sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    t0 = time.time()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(a.model)
    _, test = pm.load_math500_split(n_train=300, n_test=200, seed=a.seed)
    if a.limit:
        test = test[: a.limit]
    prompts = [pm.format_math500_prompt_ids(tok, it["problem"]) for it in test]
    eos = {int(t) for t in ([tok.eos_token_id] if tok.eos_token_id is not None else [])}
    eos |= {int(tok.convert_tokens_to_ids(t)) for t in ("<|im_end|>", "<|endoftext|>") if t in tok.get_vocab()}
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=max(map(len, prompts)) + a.max_tokens + 16,
              gpu_memory_utilization=0.90, enable_prefix_caching=True, seed=0)
    samp = {k: lr.SAMPLING[k] for k in ("temperature", "top_p", "top_k")}
    sps = [SamplingParams(**samp, n=a.k, max_tokens=a.max_tokens, seed=a.seed * 1000 + i) for i in range(len(prompts))]
    t1 = time.time()
    outs = llm.generate([{"prompt_token_ids": p} for p in prompts], sps)
    gen_s = time.time() - t1
    ntok = sum(len(c.token_ids) for o in outs for c in o.outputs)
    print(f"generated {ntok:,} tokens in {gen_s:.0f}s ({ntok / max(gen_s, 1e-6):,.0f} tok/s)", flush=True)

    res = {"model": a.model, "n": len(test), "k": a.k, "max_tokens": a.max_tokens, "sampling": samp,
           "gen_tokens": ntok, "gen_s": round(gen_s), "budgets": {}, "per_item": []}
    per = {b: {"s1": [], "mean": [], "maj": [], "pass": [], "trunc": [], "loop": []} for b in (a.max_tokens, OLD_BUDGET)}
    for it, o in zip(test, outs):
        item = {"id": it["id"], "level": int(it["level"]), "gold": str(it["answer"]),
                "n_tokens": [len(c.token_ids) for c in o.outputs]}
        for b in per:
            rows = [grade(list(c.token_ids), c.finish_reason, str(it["answer"]), tok, eos, b) for c in o.outputs]
            maj, pas = vote(rows, str(it["answer"]))
            p = per[b]
            p["s1"].append(rows[0]["correct"])
            p["mean"].append(float(np.mean([r["correct"] for r in rows])))
            p["maj"].append(maj)
            p["pass"].append(pas)
            p["trunc"].append(float(np.mean([r["truncated"] for r in rows])))
            p["loop"].append(float(np.mean([r["looped"] for r in rows])))
            item[f"b{b}"] = {"correct": [r["correct"] for r in rows], "pred": [r["pred"] for r in rows], "maj": maj,
                             "curve": {m: list(vote(rows[:m], str(it["answer"]))) for m in (1, 2, 4, 8, 16) if m <= len(rows)}}
        res["per_item"].append(item)
    for b, p in per.items():
        res["budgets"][str(b)] = {"sample1_acc": round(float(np.mean(p["s1"])), 4),
                                  "mean_single_acc": round(float(np.mean(p["mean"])), 4),
                                  f"maj{a.k}_acc": round(float(np.mean(p["maj"])), 4),
                                  f"pass{a.k}": round(float(np.mean(p["pass"])), 4),
                                  "truncated_rate": round(float(np.mean(p["trunc"])), 4),
                                  "loop_rate": round(float(np.mean(p["loop"])), 4)}
    hi, lo = per[a.max_tokens], per[OLD_BUDGET]
    res["paired"] = {f"sample1_{a.max_tokens}_vs_{OLD_BUDGET}": boot(hi["s1"], lo["s1"]),
                     f"maj{a.k}_{a.max_tokens}_vs_{OLD_BUDGET}": boot(hi["maj"], lo["maj"]),
                     f"maj{a.k}_vs_sample1_{a.max_tokens}": boot(hi["maj"], hi["s1"])}
    res["curve"] = {}  # maj@m / pass@m over the first m samples
    for b in per:
        ms = res["per_item"][0][f"b{b}"]["curve"].keys()
        res["curve"][str(b)] = {str(m): {"maj": round(float(np.mean([it[f"b{b}"]["curve"][m][0] for it in res["per_item"]])), 4),
                                         "pass": round(float(np.mean([it[f"b{b}"]["curve"][m][1] for it in res["per_item"]])), 4)}
                                for m in ms}
    ms = [m for m in res["per_item"][0][f"b{a.max_tokens}"]["curve"] if m > 1]
    if len(ms) >= 2:
        top, prev = ms[-1], ms[-2]
        res["paired"][f"maj{top}_vs_maj{prev}_{a.max_tokens}"] = boot(
            [it[f"b{a.max_tokens}"]["curve"][top][0] for it in res["per_item"]],
            [it[f"b{a.max_tokens}"]["curve"][prev][0] for it in res["per_item"]])
    all_tok = [n for it in res["per_item"] for n in it["n_tokens"]]
    res["token_quantiles"] = {q: int(np.percentile(all_tok, q)) for q in (50, 75, 90, 95, 99)}
    res["by_level"] = {str(L): {"n": int(sum(1 for it in res["per_item"] if it["level"] == L)),
                                "maj_hi": round(float(np.mean([m for it, m in zip(res["per_item"], hi["maj"])
                                                               if it["level"] == L])), 3),
                                "s1_lo": round(float(np.mean([m for it, m in zip(res["per_item"], lo["s1"])
                                                              if it["level"] == L])), 3)}
                       for L in sorted({it["level"] for it in res["per_item"]})}
    res["elapsed_s"] = round(time.time() - t0)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("budgets", "paired", "curve", "token_quantiles", "by_level")}, indent=1))


if __name__ == "__main__":
    main()
