"""`TTT-HydraStream` + `TTT-HydraStream-RSI` (`v2_safe`) on `MATH-500` with Native Looped `ByteDance/Ouro-2.6B`.

Zero labels, zero verifier, frozen `48L x 4` Ouro-2.6B (`4.70 MB` fp16 `OuroSplitPassZTransformer` cartridge):
  - Dataset: `HuggingFaceH4/MATH-500` (500 competition math problems, Levels 1..5), deterministically shuffled (`seed=42`):
      * 3 disjoint unlabeled streams (`40` problems/gen = `120` total): `idx[0:40]`, `idx[40:80]`, `idx[80:120]`
      * Fixed never-seen held-out eval set (`n=80`): `idx[120:200]` (with per-level L1..L5 breakdown)
  - Proven `v2_safe` looped anti-collapse recipe:
      * Fast 4-Pass `DynamicCache` KV generation (`ouro_generate_fast_kv`, `max_new=320`)
      * Batch-offline rollouts per generation (`G=8`, `temp=0.7`, `top_p=0.95`)
      * High-confidence consensus filter (`min_consensus = 5/8 = 62.5%` on normalized `\boxed{...}`)
      * Looped-safe schedule: `lr = 8e-5 -> 5e-5 -> 3e-5`, `kl_beta = 0.12 -> 0.15 -> 0.18`
  - Reports: `Gen 0 Base` (`1x` greedy & `maj@8`), `Gen 1..3` held-out `1x` greedy (paired 95% CIs vs Base & `maj@8`),
    `Gen 1` transductive (`n=40`), per-level accuracy, post-hoc pseudo-label purity, and `WikiText-2 Pass-4 PPL`.

Usage:
  python scripts/experiment_ouro_ttt_rsi_math500.py --cpu-unit-test
  modal run --detach cloud/modal_ouro_ttt_rsi_math500.py::run
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_ouro_grpo as og  # noqa: E402
import experiment_ouro_hstream_s2k as ohs  # noqa: E402
import experiment_ouro_modular_z_transformer as om  # noqa: E402
import experiment_ouro_ttt_rsi as otr  # noqa: E402
import experiment_ouro_unsloth_fast as ouf  # noqa: E402
from wsi import fast_kernels as fk  # noqa: E402


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Robust MATH-500 `\boxed{...}` extractor & canonicalizer
# ---------------------------------------------------------------------------
def extract_boxed(text: str) -> str | None:
    """Extract the last balanced `\\boxed{...}` (or fallback `#### <ans>` / `answer is <ans>`)."""
    if not text:
        return None
    idx = text.rfind("\\boxed{")
    if idx != -1:
        start = idx + len("\\boxed{")
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            ans = text[start : i - 1].strip()
            if ans:
                return ans
    m_hash = re.findall(r"####\s*([^\n]+)", text)
    if m_hash:
        return m_hash[-1].strip()
    m_ans = re.findall(r"(?:final answer is|the answer is)\s*[:$]?\s*([^\n.$]+)", text, flags=re.IGNORECASE)
    if m_ans:
        return m_ans[-1].strip()
    return None


def normalize_math_answer(ans: str | None) -> str | None:
    """Canonicalize LaTeX math strings for both majority voting and grading."""
    if ans is None:
        return None
    s = ans.strip()
    if not s:
        return None
    # Strip outer $ / \( \) / trailing punctuation
    s = s.strip("$").strip()
    if s.startswith("\\(") and s.endswith("\\)"):
        s = s[2:-2].strip()
    s = s.rstrip(".,;:")
    # Normalize common LaTeX equivalents
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\ ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = s.replace("\\%", "%").replace("\\$", "")
    s = re.sub(r"\s+", "", s)
    # Remove thousands commas inside pure numbers (e.g. 1,200 -> 1200)
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    # Canonicalize simple integer/decimal forms (e.g. 42.0 -> 42)
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".")[0]
    # Canonicalize `\frac{a}{b}` with integer numerator/denominator via gcd
    m_fr = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m_fr:
        sign = -1 if m_fr.group(1) == "-" else 1
        num = sign * int(m_fr.group(2))
        den = int(m_fr.group(3))
        if den != 0:
            if den < 0:
                num, den = -num, -den
            import math
            g = math.gcd(abs(num), abs(den))
            num //= g
            den //= g
            s = str(num) if den == 1 else f"\\frac{{{num}}}{{{den}}}"
    return s if s else None


def answers_match(pred: str | None, gold: str | None) -> bool:
    """Exact normalized match with lightweight numeric/sympy fallback."""
    p = normalize_math_answer(pred)
    g = normalize_math_answer(gold)
    if p is None or g is None:
        return False
    if p == g:
        return True
    # Numeric float equivalence (e.g. 0.5 vs \frac{1}{2})
    def _to_float(x: str) -> float | None:
        m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", x)
        if m:
            d = int(m.group(3))
            if d == 0:
                return None
            return (-1.0 if m.group(1) == "-" else 1.0) * float(int(m.group(2))) / float(d)
        try:
            return float(x)
        except ValueError:
            return None
    fp, fg = _to_float(p), _to_float(g)
    if fp is not None and fg is not None and abs(fp - fg) <= 1e-6:
        return True
    return False


def compute_math_maj_rewards(texts: list[str], *, min_consensus: int = 5) -> tuple[list[float], str | None, int]:
    """Unsupervised majority-vote rewards over normalized `\\boxed{...}` answers."""
    norms = [normalize_math_answer(extract_boxed(t)) for t in texts]
    valid = [x for x in norms if x is not None]
    if not valid:
        return [0.0] * len(texts), None, 0
    maj_ans, cnt = Counter(valid).most_common(1)[0]
    if cnt < min_consensus:
        return [0.0] * len(texts), None, cnt
    rews = [1.0 if (n is not None and n == maj_ans) else 0.0 for n in norms]
    return rews, maj_ans, cnt


def _format_math_prompt(problem: str) -> str:
    return f"Solve the following math problem step by step and put your final answer inside \\boxed{{}}.\nProblem: {problem}"


@torch.no_grad()
def eval_math500_greedy(
    model: nn.Module,
    tok,
    items: list[dict[str, Any]],
    *,
    bus: om.OuroSplitPassZTransformer | None = None,
    max_new: int = 320,
    bs: int = 20,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    prompts = [_format_math_prompt(it["problem"]) for it in items]
    outs: list[str] = []
    ntok = 0
    for s in range(0, len(prompts), bs):
        _, c_ids, txts = otr.ouro_generate_fast_kv(
            model, tok, prompts[s : s + bs], bus=bus, G=1, max_new=max_new, do_sample=False
        )
        outs.extend(txts)
        ntok += sum(len(x) for x in c_ids)
    dt = max(time.perf_counter() - t0, 1e-6)
    hits = [int(answers_match(extract_boxed(a), it["gold"])) for a, it in zip(outs, items)]
    by_level: dict[str, str] = {}
    for lv in sorted({int(it["level"]) for it in items}):
        lv_hits = [h for h, it in zip(hits, items) if int(it["level"]) == lv]
        by_level[f"L{lv}"] = f"{sum(lv_hits)}/{len(lv_hits)} ({100.0*np.mean(lv_hits):.1f}%)"
    return {
        "acc": round(float(np.mean(hits)), 4),
        "k": f"{sum(hits)}/{len(hits)}",
        "tok_s": round(ntok / dt, 1),
        "gen_s": round(dt, 1),
        "by_level": by_level,
        "hits": hits,
    }


@torch.no_grad()
def eval_math500_maj8(
    model: nn.Module,
    tok,
    items: list[dict[str, Any]],
    *,
    G: int = 8,
    max_new: int = 320,
    ppb: int = 4,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    prompts = [_format_math_prompt(it["problem"]) for it in items]
    hits: list[int] = []
    for s in range(0, len(prompts), ppb):
        b_p = prompts[s : s + ppb]
        b_it = items[s : s + ppb]
        _, _, texts = otr.ouro_generate_fast_kv(
            model, tok, b_p, bus=None, G=G, max_new=max_new, do_sample=True, temperature=0.7, top_p=0.95
        )
        for gi, it in enumerate(b_it):
            grp = texts[gi * G : (gi + 1) * G]
            norms = [normalize_math_answer(extract_boxed(t)) for t in grp]
            valid = [x for x in norms if x is not None]
            maj = Counter(valid).most_common(1)[0][0] if valid else None
            hits.append(int(answers_match(maj, it["gold"])))
        print(f"  [MATH-500 base maj@{G}] {min(s + ppb, len(items))}/{len(items)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    dt = time.perf_counter() - t0
    return {
        "maj8_acc": round(float(np.mean(hits)), 4),
        "maj8_k": f"{sum(hits)}/{len(hits)}",
        "maj8_s": round(dt, 1),
        "hits": hits,
    }


def run_math500_ttt_gen(
    model: nn.Module,
    tok,
    bus: om.OuroSplitPassZTransformer,
    stream_items: list[dict[str, Any]],
    *,
    G: int = 8,
    mu_epochs: int = 2,
    lr: float = 8e-5,
    kl_beta: float = 0.12,
    max_new: int = 320,
    ppb: int = 4,
    gen_idx: int = 1,
    min_consensus: int = 5,
) -> dict[str, Any]:
    """Batch-offline unsupervised TTT generation on MATH-500 (ZERO gold labels used in training)."""
    dev = next(model.parameters()).device
    params = list(bus.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    t0 = time.perf_counter()
    prompts = [_format_math_prompt(it["problem"]) for it in stream_items]
    n_total = len(stream_items)

    # Phase 1: Offline rollouts with frozen policy
    all_p: list[list[int]] = []
    all_c: list[list[int]] = []
    all_t: list[str] = []
    rollout_s = 0.0
    bus.eval()
    for s in range(0, n_total, ppb):
        tr0 = time.perf_counter()
        p_ids, c_ids, txts = otr.ouro_generate_fast_kv(
            model, tok, prompts[s : s + ppb], bus=bus, G=G, max_new=max_new, do_sample=True, temperature=0.7, top_p=0.95
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        rollout_s += time.perf_counter() - tr0
        all_p.extend(p_ids)
        all_c.extend(c_ids)
        all_t.extend(txts)
        print(f"  [Gen {gen_idx} rollouts] {min(s + ppb, n_total):2d}/{n_total} ({rollout_s:.1f}s)", flush=True)

    # Phase 2: Offline GRPO updates ONLY on high-consensus groups (min_consensus <= cnt < G)
    tu0 = time.perf_counter()
    bus.train()
    active_groups = 0
    unanimous_groups = 0
    no_consensus_groups = 0
    pseudo_correct = 0
    pseudo_total = 0
    agreements: list[float] = []
    kls_all: list[float] = []

    for gi, it in enumerate(stream_items):
        sl = slice(gi * G, (gi + 1) * G)
        rewards, maj_ans, cnt = compute_math_maj_rewards(all_t[sl], min_consensus=min_consensus)
        agreements.append(float(cnt) / float(G))
        if maj_ans is not None:
            pseudo_total += 1
            if answers_match(maj_ans, it["gold"]):  # diagnostic ONLY, NEVER used in training!
                pseudo_correct += 1
        else:
            no_consensus_groups += 1

        g_rew = np.array(rewards, dtype=np.float32)
        if float(g_rew.std()) < 1e-4:
            if maj_ans is not None and cnt == G:
                unanimous_groups += 1
            continue

        active_groups += 1
        adv = torch.tensor((g_rew - g_rew.mean()) / (g_rew.std() + 1e-4), dtype=torch.float32, device=dev)
        inp, att, comp_mask = og._pad_rollout_group(all_p[sl], all_c[sl], tok.pad_token_id, dev)

        cache = og.capture_ref_and_read_half(model, inp, att)
        ref_lp = og.gather_token_logprobs(cache["ref_logits"], inp)
        del cache["ref_logits"]

        with torch.no_grad():
            h_old, z_old = ouf.run_hydrastream_write_half_hidden(model, bus, cache, att)
            old_lp = fk.chunked_linear_logprobs(
                h_old, model.lm_head.weight, inp,
                z_out_proj=bus.out_proj, z_capped=z_old, logit_cap=bus.logit_cap, chunk_size=256,
            )
            del h_old, z_old

        for _ in range(mu_epochs):
            opt.zero_grad(set_to_none=True)
            h_pol, z_pol = ouf.run_hydrastream_write_half_hidden(model, bus, cache, att)
            pol_lp = fk.chunked_linear_logprobs(
                h_pol, model.lm_head.weight, inp,
                z_out_proj=bus.out_proj, z_capped=z_pol, logit_cap=bus.logit_cap, chunk_size=256,
            )
            loss, m_kl, _ = og.compute_grpo_loss(pol_lp, old_lp, ref_lp, comp_mask, adv, kl_beta=kl_beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            kls_all.append(m_kl)
            del h_pol, z_pol, pol_lp, loss
        del cache

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    update_s = time.perf_counter() - tu0
    bus.eval()
    print(
        f"  [Gen {gen_idx} offline upd] active={active_groups}/{n_total} unan={unanimous_groups} "
        f"nocons={no_consensus_groups} pseudo={pseudo_correct}/{pseudo_total} "
        f"kl={np.mean(kls_all) if kls_all else 0.0:.4f} | upd={update_s:.1f}s",
        flush=True,
    )
    return {
        "n_stream": n_total,
        "lr": lr,
        "kl_beta": kl_beta,
        "min_consensus": min_consensus,
        "active_groups": active_groups,
        "unanimous_groups": unanimous_groups,
        "no_consensus_groups": no_consensus_groups,
        "mean_agreement": round(float(np.mean(agreements)) if agreements else 0.0, 4),
        "mean_kl": round(float(np.mean(kls_all)) if kls_all else 0.0, 5),
        "unsupervised_pseudo_label_acc": f"{pseudo_correct}/{pseudo_total}",
        "unsupervised_pseudo_label_rate": round(float(pseudo_correct) / max(1, pseudo_total), 4),
        "rollout_s": round(rollout_s, 2),
        "compile_update_s": round(update_s, 2),
        "total_gen_s": round(time.perf_counter() - t0, 2),
    }


def _run_cpu_unit_test() -> None:
    print("[UnitTest] Verifying MATH-500 \\boxed{} extractor, normalization, and majority voting...", flush=True)
    assert extract_boxed("Thus x = \\boxed{\\frac{2}{4}}.") == "\\frac{2}{4}"
    assert normalize_math_answer("\\dfrac{2}{4}") == "\\frac{1}{2}"
    assert answers_match("\\frac{2}{4}", "0.5")
    assert answers_match("\\left(2, 3\\right)", "(2,3)")
    assert answers_match("1,200.0", "1200")
    assert not answers_match("\\frac{1}{3}", "\\frac{1}{2}")
    rews, maj, cnt = compute_math_maj_rewards(
        ["\\boxed{\\frac{2}{4}}", "\\boxed{\\dfrac{1}{2}}", "\\boxed{\\frac{1}{2}}",
         "\\boxed{\\frac{1}{2}}", "\\boxed{\\frac{1}{2}}", "\\boxed{3}", "\\boxed{4}", "none"],
        min_consensus=5,
    )
    assert maj == "\\frac{1}{2}" and cnt == 5 and sum(rews) == 5.0
    rews2, maj2, cnt2 = compute_math_maj_rewards(
        ["\\boxed{1}", "\\boxed{1}", "\\boxed{2}", "\\boxed{3}", "\\boxed{4}", "\\boxed{5}", "\\boxed{6}", "\\boxed{7}"],
        min_consensus=5,
    )
    assert maj2 is None and cnt2 == 2 and sum(rews2) == 0.0
    print("PASS! MATH-500 parser & consensus unit tests clean.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-2.6B")
    ap.add_argument("--out", default="/vol/editformer/results_ouro_ttt_rsi_math500.json")
    ap.add_argument("--ckpt-dir", default="/vol/editformer/results_ouro_ttt_rsi_math500_ckpt")
    ap.add_argument("--n-gens", type=int, default=3)
    ap.add_argument("--n-per-gen", type=int, default=40)
    ap.add_argument("--n-eval", type=int, default=80)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--mu-epochs", type=int, default=2)
    ap.add_argument("--min-consensus", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--gen-bs", type=int, default=20)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu-unit-test", action="store_true")
    a = ap.parse_args()

    if a.cpu_unit_test:
        _run_cpu_unit_test()
        return

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    out_path = Path(a.out)
    ckpt_dir = Path(a.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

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
    print(f"Loaded frozen looped {a.model} (d={d_model}) | MATH-500 TTT-RSI v2_safe", flush=True)

    ds = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(ds))
    all_items = [
        {
            "problem": str(ds[int(i)]["problem"]),
            "gold": str(ds[int(i)]["answer"]),
            "level": int(ds[int(i)].get("level", 0)),
            "subject": str(ds[int(i)].get("subject", "")),
        }
        for i in perm
    ]

    n_gens = 2 if a.smoke else a.n_gens
    n_per_gen = 4 if a.smoke else a.n_per_gen
    n_eval = 8 if a.smoke else a.n_eval
    G_s = 4 if a.smoke else a.G
    max_new = 48 if a.smoke else a.max_new
    min_cons = 3 if a.smoke else a.min_consensus

    eval_offset = max(120, n_gens * n_per_gen)
    eval_items = all_items[eval_offset : eval_offset + n_eval]
    streams = [all_items[g * n_per_gen : (g + 1) * n_per_gen] for g in range(n_gens)]

    wk = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wiki_rows = [
        tok(t.strip(), add_special_tokens=False).input_ids[:192]
        for t in wk["text"]
        if len(t.strip()) > 400 and not t.strip().startswith("=")
    ][: (6 if a.smoke else 24)]

    # --- Gen 0 Base ---
    ck_g0 = ckpt_dir / "gen0_base.json"
    if ck_g0.exists() and not a.smoke:
        g0 = json.loads(ck_g0.read_text(encoding="utf-8"))
        print(f"[Gen 0 Base] loaded checkpoint: greedy={g0['held_out_greedy']['k']} maj8={g0['held_out_maj8']['maj8_k']}", flush=True)
    else:
        print(f"\n=== Gen 0 Base Eval on MATH-500 (n_eval={n_eval}, G={G_s}, max_new={max_new}) ===", flush=True)
        base_greedy = eval_math500_greedy(model, tok, eval_items, bus=None, max_new=max_new, bs=a.gen_bs)
        print(f"  [base greedy] {base_greedy['k']} ({base_greedy['acc']*100:.1f}%, {base_greedy['gen_s']}s, {base_greedy['tok_s']} tok/s) | {base_greedy['by_level']}", flush=True)
        base_maj8 = eval_math500_maj8(model, tok, eval_items, G=G_s, max_new=max_new, ppb=4)
        base_trans = eval_math500_greedy(model, tok, streams[0], bus=None, max_new=max_new, bs=a.gen_bs)
        base_wiki = ohs._eval_wiki_pass4_ppl(model, tok, None, wiki_rows, bs=8)
        g0 = {
            "held_out_greedy": base_greedy,
            "held_out_maj8": base_maj8,
            "gen1_transductive_greedy": base_trans,
            "wiki_pass4_ppl": base_wiki,
        }
        _atomic_json(ck_g0, g0)
        print(
            f"[Gen 0 Base] greedy={base_greedy['k']} ({base_greedy['acc']*100:.1f}%) | "
            f"maj@{G_s}={base_maj8['maj8_k']} ({base_maj8['maj8_acc']*100:.1f}%, {base_maj8['maj8_s']}s) | "
            f"transductive={base_trans['k']} | wiki_ppl={base_wiki}",
            flush=True,
        )

    write_layers = [15, 23, 31, 39, 45]
    torch.manual_seed(777)
    bus = om.OuroSplitPassZTransformer(
        d_model, write_layers, read_passes=(0, 1), write_passes=(2, 3),
        d_side=128, n_side_layers=2, n_heads=4, d_ff=256,
    ).to(dev)
    torch.cuda.reset_peak_memory_stats()

    schedule = [
        {"gen": 1, "lr": 8.0e-5, "kl_beta": 0.12},
        {"gen": 2, "lr": 5.0e-5, "kl_beta": 0.15},
        {"gen": 3, "lr": 3.0e-5, "kl_beta": 0.18},
    ][:n_gens]

    gen_records: list[dict[str, Any]] = []
    gen_hits: dict[str, list[int]] = {
        "gen0_base": g0["held_out_greedy"]["hits"],
        "gen0_maj8": g0["held_out_maj8"]["hits"],
    }

    for cfg, s_items in zip(schedule, streams):
        g = int(cfg["gen"])
        ck_g = ckpt_dir / f"gen{g}.json"
        pt_g = ckpt_dir / f"z_gen{g}.pt"
        if ck_g.exists() and pt_g.exists() and not a.smoke:
            rec = json.loads(ck_g.read_text(encoding="utf-8"))
            bus.load_state_dict(torch.load(pt_g, map_location=dev))
            gen_hits[f"gen{g}"] = rec["held_out_hits"]
            gen_records.append(rec)
            print(f"[Gen {g}] loaded checkpoint: held_out={rec['held_out_greedy']['k']} ({rec['held_out_greedy']['acc']*100:.1f}%)", flush=True)
            continue

        print(f"\n=== Gen {g} MATH-500 Unsupervised TTT (n={len(s_items)}, min_cons={min_cons}/{G_s}, lr={cfg['lr']}, kl={cfg['kl_beta']}) ===", flush=True)
        stats = run_math500_ttt_gen(
            model, tok, bus, s_items,
            G=G_s, mu_epochs=a.mu_epochs, lr=float(cfg["lr"]), kl_beta=float(cfg["kl_beta"]),
            max_new=max_new, ppb=4, gen_idx=g, min_consensus=min_cons,
        )
        torch.save(bus.state_dict(), pt_g)
        ev = eval_math500_greedy(model, tok, eval_items, bus=bus, max_new=max_new, bs=a.gen_bs)
        trans_ev = eval_math500_greedy(model, tok, streams[0], bus=bus, max_new=max_new, bs=a.gen_bs) if g == 1 else None

        gen_hits[f"gen{g}"] = ev["hits"]
        rec: dict[str, Any] = {
            "gen": g,
            "compile": stats,
            "held_out_greedy": {
                "acc": ev["acc"],
                "k": ev["k"],
                "s": ev["gen_s"],
                "tok_s": ev["tok_s"],
                "by_level": ev["by_level"],
            },
            "held_out_hits": ev["hits"],
            "paired_vs_base": og._paired_bootstrap(ev["hits"], g0["held_out_greedy"]["hits"]),
            "paired_vs_base_maj8": og._paired_bootstrap(ev["hits"], g0["held_out_maj8"]["hits"]),
        }
        if trans_ev is not None:
            rec["gen1_transductive_greedy"] = {
                "acc": trans_ev["acc"],
                "k": trans_ev["k"],
                "s": trans_ev["gen_s"],
                "paired_vs_base": og._paired_bootstrap(trans_ev["hits"], g0["gen1_transductive_greedy"]["hits"]),
            }
        if g > 1:
            rec["paired_vs_prev_gen"] = og._paired_bootstrap(ev["hits"], gen_hits[f"gen{g - 1}"])
            rec["paired_vs_gen1"] = og._paired_bootstrap(ev["hits"], gen_hits["gen1"])
        _atomic_json(ck_g, rec)
        gen_records.append(rec)
        print(
            f"[Gen {g}] held_out={ev['k']} ({ev['acc']*100:.1f}%, {ev['gen_s']}s) | "
            f"vs_base={rec['paired_vs_base']['diff']*100:+.1f} pts | "
            f"pseudo={stats['unsupervised_pseudo_label_acc']} ({stats['unsupervised_pseudo_label_rate']:.3f}) | "
            f"by_level={ev['by_level']}",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

    final_wiki = ohs._eval_wiki_pass4_ppl(model, tok, bus, wiki_rows, bs=8)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    print(f"\n[Final Gen {n_gens}] wiki_pass4_ppl={final_wiki} (base={g0['wiki_pass4_ppl']}) | peak_vram={peak_vram_gb} GB", flush=True)

    clean_gens = [{k: v for k, v in r.items() if k != "held_out_hits"} for r in gen_records]
    out = {
        "model": a.model,
        "dataset": "HuggingFaceH4/MATH-500",
        "arch": "native_looped_48Lx4",
        "cartridge_size_mb_fp16": bus.size_mb_fp16(),
        "config": {
            "n_gens": n_gens,
            "n_per_gen": n_per_gen,
            "n_eval": n_eval,
            "G": G_s,
            "mu_epochs": a.mu_epochs,
            "min_consensus": min_cons,
            "max_new": max_new,
        },
        "gen0_base": {
            "held_out_greedy_acc": g0["held_out_greedy"]["acc"],
            "held_out_greedy_k": g0["held_out_greedy"]["k"],
            "held_out_greedy_s": g0["held_out_greedy"]["gen_s"],
            "held_out_by_level": g0["held_out_greedy"]["by_level"],
            "held_out_maj8_acc": g0["held_out_maj8"]["maj8_acc"],
            "held_out_maj8_k": g0["held_out_maj8"]["maj8_k"],
            "held_out_maj8_s": g0["held_out_maj8"]["maj8_s"],
            "gen1_transductive_acc": g0["gen1_transductive_greedy"]["acc"],
            "gen1_transductive_k": g0["gen1_transductive_greedy"]["k"],
            "wiki_pass4_ppl": g0["wiki_pass4_ppl"],
        },
        "generations": clean_gens,
        "final_wiki_pass4_ppl_unrouted": final_wiki,
        "peak_vram_gb": peak_vram_gb,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(out_path, out)
    print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
