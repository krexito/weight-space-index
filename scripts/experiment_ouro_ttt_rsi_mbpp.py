"""`TTT-HydraStream-RSI` (`v2_safe`) on Python Code (`MBPP`) via Label-Free Functional Consensus (0 tests used!).

Demonstrates that `TTT-HydraStream-RSI` generalizes BEYOND math to real Python programming on `ByteDance/Ouro-2.6B`
(`48L x 4`, `4.70 MB` fp16 cartridge, frozen base):
  - Dataset: `google-research-datasets/mbpp` (`sanitized`, 427 clean tasks), deterministically shuffled (`seed=42`):
      * 3 disjoint unlabeled streams (`32` tasks/gen = `96` total): `items[0:32]`, `items[32:64]`, `items[64:96]`
      * Fixed never-seen held-out eval set (`n=80`): `items[96:176]` graded with official MBPP `test_list` (`pass@1`).
  - ZERO ground-truth tests used during training! Functional consensus works as follows:
      1. Model sees ONLY task description + function signature (`def fn(...):`, zero body/asserts).
      2. Model proposes 3 synthetic call expressions `fn(...)` for the task (no expected outputs!).
      3. Model generates `G=8` candidate implementations (`temp=0.7, top_p=0.95`).
      4. All 8 candidates run in an isolated Python subprocess sandbox (`timeout=1.5s`) on the SAME synthetic calls.
      5. Functional majority vote (`min_consensus = 5/8`): if `>= 5/8` programs produce the EXACT same output tuple
         on >= 2 synthetic calls, that cluster gets `reward = 1.0`, others `0.0`!
  - Reports: `Gen 0 Base` (`1x` greedy & `maj@8` functional), `Gen 1..3` held-out `pass@1` (paired 95% CIs),
    post-hoc functional consensus purity against hidden official tests, and `WikiText-2 Pass-4 PPL`.

Usage:
  python scripts/experiment_ouro_ttt_rsi_mbpp.py --cpu-unit-test
  modal run --detach cloud/modal_ouro_ttt_rsi_mbpp.py::run
"""
from __future__ import annotations

import argparse
import ast
import gc
import json
import os
import re
import subprocess
import sys
import tempfile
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
import experiment_qwen3b_modular_z_transformers as mod  # noqa: E402
from wsi import fast_kernels as fk  # noqa: E402


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def extract_func_signature(ref_code: str) -> tuple[str, str] | None:
    """Extract `(func_name, def_line)` from reference code without leaking the implementation."""
    for line in ref_code.splitlines():
        s = line.strip()
        m = re.match(r"^def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*:", s)
        if m:
            return m.group(1), s
    return None


def extract_python_solution(text: str, func_name: str) -> str:
    """Extract clean Python code containing `func_name` from model completion."""
    if not text:
        return ""
    # Prefer fenced ```python ... ``` block if present
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code = m.group(1).strip() if m else text.strip()
    # Cut trailing prose or extra markdown fences
    if "```" in code:
        code = code.split("```")[0].strip()
    # Keep from first import or def
    lines = code.splitlines()
    start_i = 0
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith(("def ", "import ", "from ")):
            start_i = i
            break
    code = "\n".join(lines[start_i:]).strip()
    return code


def extract_synthetic_calls(text: str, func_name: str, max_calls: int = 3) -> list[str]:
    """Parse up to `max_calls` valid call expressions `func_name(...)` from model-generated examples."""
    if not text:
        return []
    calls: list[str] = []
    seen: set[str] = set()
    # Find lines or patterns like `func_name(...)`
    pattern = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pattern.finditer(text):
        start = m.start()
        i = m.end() - 1
        depth = 0
        in_str: str | None = None
        while i < len(text):
            ch = text[i]
            if in_str:
                if ch == "\\" and i + 1 < len(text):
                    i += 2
                    continue
                if ch == in_str:
                    in_str = None
            else:
                if ch in ("'", '"'):
                    in_str = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        expr = text[start : i + 1].strip()
                        if expr not in seen and len(expr) <= 120:
                            try:
                                node = ast.parse(expr, mode="eval")
                                if isinstance(node.body, ast.Call):
                                    seen.add(expr)
                                    calls.append(expr)
                            except SyntaxError:
                                pass
                        break
            i += 1
        if len(calls) >= max_calls:
            break
    return calls


_SANDBOX_DRIVER = r"""
import json, sys, math, collections, itertools, functools, re, heapq, bisect

data = json.loads(sys.stdin.read())
code = data["code"]
calls = data["calls"]
ns = {"math": math, "collections": collections, "itertools": itertools, "functools": functools, "re": re, "heapq": heapq, "bisect": bisect}
try:
    exec(compile(code, "<cand>", "exec"), ns, ns)
except Exception:
    print(json.dumps({"ok": False, "outs": []}))
    sys.exit(0)

outs = []
n_ok = 0
for expr in calls:
    try:
        val = eval(expr, ns, ns)
        r = repr(val)
        if len(r) > 200:
            r = r[:200]
        outs.append(r)
        n_ok += 1
    except Exception:
        outs.append("__ERR__")
print(json.dumps({"ok": n_ok >= max(1, min(2, len(calls))), "outs": outs}))
"""


def run_candidate_on_calls(code: str, calls: list[str], *, timeout_s: float = 1.5) -> tuple[str, ...] | None:
    """Execute `code` on synthetic `calls` in a fresh isolated subprocess; return canonical output tuple or None."""
    if not code or not calls:
        return None
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _SANDBOX_DRIVER],
            input=json.dumps({"code": code, "calls": calls}),
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        if not res.get("ok"):
            return None
        return tuple(res["outs"])
    except Exception:
        return None


def compute_functional_consensus_rewards(
    texts: list[str],
    func_name: str,
    calls: list[str],
    *,
    min_consensus: int = 5,
) -> tuple[list[float], int | None, int]:
    """Unsupervised functional majority vote over `G` candidate Python programs (ZERO ground-truth tests!).

    Returns `(rewards, best_cand_idx, majority_count)`.
    """
    sigs: list[tuple[str, ...] | None] = []
    for txt in texts:
        code = extract_python_solution(txt, func_name)
        sigs.append(run_candidate_on_calls(code, calls) if code else None)
    valid = [s for s in sigs if s is not None]
    if not valid:
        return [0.0] * len(texts), None, 0
    maj_sig, cnt = Counter(valid).most_common(1)[0]
    if cnt < min_consensus:
        return [0.0] * len(texts), None, cnt
    rews = [1.0 if s == maj_sig else 0.0 for s in sigs]
    best_idx = next(i for i, s in enumerate(sigs) if s == maj_sig)
    return rews, best_idx, cnt


def _format_code_prompt(task: str, signature: str) -> str:
    return (
        f"Write a clean Python function to solve the following task.\n"
        f"Task: {task}\n"
        f"Function signature: `{signature}`\n"
        f"Provide only the Python code inside ```python ... ```.\n"
    )


def _format_input_gen_prompt(task: str, signature: str) -> str:
    return (
        f"Given this Python task and function signature, write 3 short example function calls (one per line, no expected outputs, no explanations).\n"
        f"Task: {task}\n"
        f"Signature: {signature}\n"
        f"Example calls:\n"
    )


@torch.no_grad()
def generate_synthetic_inputs_for_items(
    model: nn.Module,
    tok,
    items: list[dict[str, Any]],
    *,
    bs: int = 24,
) -> list[list[str]]:
    """Ask frozen base model to propose 3 synthetic test call expressions per task (ZERO ground-truth tests)."""
    prompts = [_format_input_gen_prompt(it["task"], it["signature"]) for it in items]
    all_calls: list[list[str]] = []
    for s in range(0, len(prompts), bs):
        _, _, txts = otr.ouro_generate_fast_kv(
            model, tok, prompts[s : s + bs], bus=None, G=1, max_new=96, do_sample=False
        )
        for txt, it in zip(txts, items[s : s + bs]):
            all_calls.append(extract_synthetic_calls(txt, it["func_name"], max_calls=3))
    return all_calls


@torch.no_grad()
def eval_mbpp_greedy(
    model: nn.Module,
    tok,
    items: list[dict[str, Any]],
    *,
    bus: om.OuroSplitPassZTransformer | None = None,
    max_new: int = 192,
    bs: int = 20,
) -> dict[str, Any]:
    """Evaluate official MBPP `pass@1` on held-out tasks."""
    t0 = time.perf_counter()
    prompts = [_format_code_prompt(it["task"], it["signature"]) for it in items]
    outs: list[str] = []
    ntok = 0
    for s in range(0, len(prompts), bs):
        _, c_ids, txts = otr.ouro_generate_fast_kv(
            model, tok, prompts[s : s + bs], bus=bus, G=1, max_new=max_new, do_sample=False
        )
        outs.extend(txts)
        ntok += sum(len(x) for x in c_ids)
    dt = max(time.perf_counter() - t0, 1e-6)
    hits = []
    for txt, it in zip(outs, items):
        code = extract_python_solution(txt, it["func_name"])
        passed = bool(code and mod._check_mbpp_solution(code, it["test_list"], test_setup="", timeout_s=2.0))
        hits.append(int(passed))
    return {
        "acc": round(float(np.mean(hits)), 4),
        "k": f"{sum(hits)}/{len(hits)}",
        "tok_s": round(ntok / dt, 1),
        "gen_s": round(dt, 1),
        "hits": hits,
    }


@torch.no_grad()
def eval_mbpp_maj8_functional(
    model: nn.Module,
    tok,
    items: list[dict[str, Any]],
    syn_calls: list[list[str]],
    *,
    G: int = 8,
    max_new: int = 192,
    ppb: int = 4,
) -> dict[str, Any]:
    """Evaluate unsupervised functional `maj@8` baseline on held-out MBPP tasks."""
    t0 = time.perf_counter()
    prompts = [_format_code_prompt(it["task"], it["signature"]) for it in items]
    hits: list[int] = []
    for s in range(0, len(prompts), ppb):
        b_p = prompts[s : s + ppb]
        b_it = items[s : s + ppb]
        b_calls = syn_calls[s : s + ppb]
        _, _, texts = otr.ouro_generate_fast_kv(
            model, tok, b_p, bus=None, G=G, max_new=max_new, do_sample=True, temperature=0.7, top_p=0.95
        )
        for gi, (it, calls) in enumerate(zip(b_it, b_calls)):
            grp = texts[gi * G : (gi + 1) * G]
            _, best_i, _ = compute_functional_consensus_rewards(grp, it["func_name"], calls, min_consensus=1)
            if best_i is None:
                best_i = 0
            code = extract_python_solution(grp[best_i], it["func_name"])
            passed = bool(code and mod._check_mbpp_solution(code, it["test_list"], test_setup="", timeout_s=2.0))
            hits.append(int(passed))
        print(f"  [MBPP base maj@{G}] {min(s + ppb, len(items))}/{len(items)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    dt = time.perf_counter() - t0
    return {
        "maj8_acc": round(float(np.mean(hits)), 4),
        "maj8_k": f"{sum(hits)}/{len(hits)}",
        "maj8_s": round(dt, 1),
        "hits": hits,
    }


def run_mbpp_ttt_gen(
    model: nn.Module,
    tok,
    bus: om.OuroSplitPassZTransformer,
    stream_items: list[dict[str, Any]],
    stream_calls: list[list[str]],
    *,
    G: int = 8,
    mu_epochs: int = 2,
    lr: float = 8e-5,
    kl_beta: float = 0.12,
    max_new: int = 192,
    ppb: int = 4,
    gen_idx: int = 1,
    min_consensus: int = 5,
) -> dict[str, Any]:
    """Batch-offline unsupervised TTT-RSI generation on Python code (ZERO official tests used in training)."""
    dev = next(model.parameters()).device
    params = list(bus.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    t0 = time.perf_counter()
    prompts = [_format_code_prompt(it["task"], it["signature"]) for it in stream_items]
    n_total = len(stream_items)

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

    tu0 = time.perf_counter()
    bus.train()
    active_groups = 0
    unanimous_groups = 0
    no_consensus_groups = 0
    pseudo_correct = 0
    pseudo_total = 0
    agreements: list[float] = []
    kls_all: list[float] = []

    for gi, (it, calls) in enumerate(zip(stream_items, stream_calls)):
        sl = slice(gi * G, (gi + 1) * G)
        rewards, best_i, cnt = compute_functional_consensus_rewards(
            all_t[sl], it["func_name"], calls, min_consensus=min_consensus
        )
        agreements.append(float(cnt) / float(G))
        if best_i is not None:
            pseudo_total += 1
            # Post-hoc diagnostic ONLY (NEVER used for reward or filtering!)
            code_win = extract_python_solution(all_t[sl][best_i], it["func_name"])
            if code_win and mod._check_mbpp_solution(code_win, it["test_list"], test_setup="", timeout_s=2.0):
                pseudo_correct += 1
        else:
            no_consensus_groups += 1

        g_rew = np.array(rewards, dtype=np.float32)
        if float(g_rew.std()) < 1e-4:
            if best_i is not None and cnt == G:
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
    print("[UnitTest] Verifying MBPP signature parser, synthetic call extractor, and functional consensus...", flush=True)
    sig = extract_func_signature("import math\ndef add_two(a, b):\n    return a + b\n")
    assert sig == ("add_two", "def add_two(a, b):")
    calls = extract_synthetic_calls("add_two(1, 2)\nadd_two(0, 5)\nadd_two(-3, 3)\n", "add_two", max_calls=3)
    assert calls == ["add_two(1, 2)", "add_two(0, 5)", "add_two(-3, 3)"]
    good = "```python\ndef add_two(a, b):\n    return a + b\n```"
    bad = "```python\ndef add_two(a, b):\n    return a - b\n```"
    broken = "```python\ndef add_two(a, b):\n    return 1/0\n```"
    rews, best_i, cnt = compute_functional_consensus_rewards([good] * 5 + [bad, bad, broken], "add_two", calls, min_consensus=5)
    assert cnt == 5 and best_i == 0 and sum(rews) == 5.0
    rews2, best_i2, cnt2 = compute_functional_consensus_rewards([good] * 3 + [bad] * 3 + [broken] * 2, "add_two", calls, min_consensus=5)
    assert best_i2 is None and sum(rews2) == 0.0
    print("PASS! MBPP functional consensus unit tests clean.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-2.6B")
    ap.add_argument("--out", default="/vol/editformer/results_ouro_ttt_rsi_mbpp.json")
    ap.add_argument("--ckpt-dir", default="/vol/editformer/results_ouro_ttt_rsi_mbpp_ckpt")
    ap.add_argument("--n-gens", type=int, default=3)
    ap.add_argument("--n-per-gen", type=int, default=32)
    ap.add_argument("--n-eval", type=int, default=80)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--mu-epochs", type=int, default=2)
    ap.add_argument("--min-consensus", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=192)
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
    print(f"Loaded frozen looped {a.model} (d={d_model}) | MBPP Functional-Consensus TTT-RSI", flush=True)

    # Load MBPP sanitized across all splits (427 clean tasks)
    raw_rows = []
    for sp in ("train", "validation", "test"):
        raw_rows.extend(list(load_dataset("google-research-datasets/mbpp", "sanitized", split=sp)))
    clean_items = []
    for r in raw_rows:
        sig = extract_func_signature(str(r["code"]))
        if sig is None or not r.get("test_list"):
            continue
        clean_items.append({
            "task": str(r["prompt"]).strip(),
            "func_name": sig[0],
            "signature": sig[1],
            "test_list": list(r["test_list"]),
        })
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(clean_items))
    all_items = [clean_items[int(i)] for i in perm]
    print(f"[Data] Loaded {len(all_items)} clean MBPP tasks", flush=True)

    n_gens = 2 if a.smoke else a.n_gens
    n_per_gen = 4 if a.smoke else a.n_per_gen
    n_eval = 8 if a.smoke else a.n_eval
    G_s = 4 if a.smoke else a.G
    max_new = 64 if a.smoke else a.max_new
    min_cons = 3 if a.smoke else a.min_consensus

    eval_offset = max(96, n_gens * n_per_gen)
    eval_items = all_items[eval_offset : eval_offset + n_eval]
    streams = [all_items[g * n_per_gen : (g + 1) * n_per_gen] for g in range(n_gens)]

    # Pre-generate synthetic calls for streams + eval using frozen base (ZERO real tests touched!)
    ck_calls = ckpt_dir / "synthetic_calls.json"
    if ck_calls.exists() and not a.smoke:
        calls_cache = json.loads(ck_calls.read_text(encoding="utf-8"))
        stream_calls = calls_cache["streams"]
        eval_calls = calls_cache["eval"]
    else:
        stream_calls = [generate_synthetic_inputs_for_items(model, tok, st_it) for st_it in streams]
        eval_calls = generate_synthetic_inputs_for_items(model, tok, eval_items)
        _atomic_json(ck_calls, {"streams": stream_calls, "eval": eval_calls})
    n_valid_calls = sum(1 for c in eval_calls if len(c) >= 1)
    print(f"[Calls] Synthetic calls ready: eval_valid={n_valid_calls}/{len(eval_calls)}", flush=True)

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
        print(f"\n=== Gen 0 Base Eval on MBPP (n_eval={n_eval}, G={G_s}, max_new={max_new}) ===", flush=True)
        base_greedy = eval_mbpp_greedy(model, tok, eval_items, bus=None, max_new=max_new, bs=a.gen_bs)
        print(f"  [base greedy] {base_greedy['k']} ({base_greedy['acc']*100:.1f}%, {base_greedy['gen_s']}s)", flush=True)
        base_maj8 = eval_mbpp_maj8_functional(model, tok, eval_items, eval_calls, G=G_s, max_new=max_new, ppb=4)
        base_wiki = ohs._eval_wiki_pass4_ppl(model, tok, None, wiki_rows, bs=8)
        g0 = {
            "held_out_greedy": base_greedy,
            "held_out_maj8": base_maj8,
            "wiki_pass4_ppl": base_wiki,
        }
        _atomic_json(ck_g0, g0)
        print(
            f"[Gen 0 Base] greedy={base_greedy['k']} ({base_greedy['acc']*100:.1f}%) | "
            f"maj@{G_s}={base_maj8['maj8_k']} ({base_maj8['maj8_acc']*100:.1f}%, {base_maj8['maj8_s']}s) | wiki={base_wiki}",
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

    for cfg, s_items, s_calls in zip(schedule, streams, stream_calls):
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

        print(f"\n=== Gen {g} MBPP Functional-Consensus TTT (n={len(s_items)}, min_cons={min_cons}/{G_s}, lr={cfg['lr']}, kl={cfg['kl_beta']}) ===", flush=True)
        stats = run_mbpp_ttt_gen(
            model, tok, bus, s_items, s_calls,
            G=G_s, mu_epochs=a.mu_epochs, lr=float(cfg["lr"]), kl_beta=float(cfg["kl_beta"]),
            max_new=max_new, ppb=4, gen_idx=g, min_consensus=min_cons,
        )
        torch.save(bus.state_dict(), pt_g)
        ev = eval_mbpp_greedy(model, tok, eval_items, bus=bus, max_new=max_new, bs=a.gen_bs)

        gen_hits[f"gen{g}"] = ev["hits"]
        rec: dict[str, Any] = {
            "gen": g,
            "compile": stats,
            "held_out_greedy": {k: v for k, v in ev.items() if k != "hits"},
            "held_out_hits": ev["hits"],
            "paired_vs_base": og._paired_bootstrap(ev["hits"], g0["held_out_greedy"]["hits"]),
            "paired_vs_base_maj8": og._paired_bootstrap(ev["hits"], g0["held_out_maj8"]["hits"]),
        }
        if g > 1:
            rec["paired_vs_prev_gen"] = og._paired_bootstrap(ev["hits"], gen_hits[f"gen{g - 1}"])
            rec["paired_vs_gen1"] = og._paired_bootstrap(ev["hits"], gen_hits["gen1"])
        _atomic_json(ck_g, rec)
        gen_records.append(rec)
        print(
            f"[Gen {g}] held_out={ev['k']} ({ev['acc']*100:.1f}%, {ev['gen_s']}s) | "
            f"vs_base={rec['paired_vs_base']['diff']*100:+.1f} pts | "
            f"pseudo={stats['unsupervised_pseudo_label_acc']} ({stats['unsupervised_pseudo_label_rate']:.3f})",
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
        "dataset": "google-research-datasets/mbpp (sanitized)",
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
            "held_out_maj8_acc": g0["held_out_maj8"]["maj8_acc"],
            "held_out_maj8_k": g0["held_out_maj8"]["maj8_k"],
            "held_out_maj8_s": g0["held_out_maj8"]["maj8_s"],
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
