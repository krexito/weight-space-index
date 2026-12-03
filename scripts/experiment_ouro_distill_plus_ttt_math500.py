"""A/B Experiment on `MATH-500` (`n=80` fixed held-out):
  Arm 0: `Ouro-2.6B` Base (`8.75%`, reused from saved `gen0_base.json`)
  Arm 1: `Ouro-2.6B` + `TTT-RSI` alone (`31.25%`, reused from saved `results_ouro_ttt_rsi_math500.json`)
  Arm 2: `z_math` Distilled from `Qwen/Qwen2.5-Math-7B-Instruct` (0 labels, `>=3/4` consensus on `perm[200:400]`)
  Arm 3: `z_math` Distilled + 2 Generations of `TTT-HydraStream-RSI` (`v2_safe`, `perm[0:80]`, KL anchored to `z_math`)

Directly answers: does `Teacher-to-Cartridge Distillation` break Ouro-2.6B's `33.8%` `maj@8` ceiling on `MATH-500`,
and does adding `TTT-RSI` on top of the distilled cartridge push accuracy even higher (or does SFT alone suffice)?

Usage:
  python scripts/experiment_ouro_distill_plus_ttt_math500.py --cpu-unit-test
  modal run --detach cloud/modal_ouro_distill_plus_ttt_math500.py::run
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_ouro_grpo as og  # noqa: E402
import experiment_ouro_hstream_s2k as ohs  # noqa: E402
import experiment_ouro_modular_z_transformer as om  # noqa: E402
import experiment_ouro_ttt_rsi as otr  # noqa: E402
import experiment_ouro_ttt_rsi_math500 as om5  # noqa: E402
import experiment_ouro_unsloth_fast as ouf  # noqa: E402
from wsi import fast_kernels as fk  # noqa: E402


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


@torch.no_grad()
def generate_teacher_consensus_traces(
    teacher_name: str,
    items: list[dict[str, Any]],
    *,
    G: int = 4,
    min_consensus: int = 3,
    max_new: int = 384,
    ppb: int = 8,
) -> dict[str, Any]:
    """Generate label-free consensus traces (`>= min_consensus / G`) from a strong open-weights teacher."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(teacher_name)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        teacher_name, torch_dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    dev = next(model.parameters()).device
    print(f"[Teacher] Loaded {teacher_name} on {dev} ({time.perf_counter()-t0:.1f}s)", flush=True)

    traces: list[dict[str, Any]] = []
    n_cons = 0
    n_correct = 0

    for s in range(0, len(items), ppb):
        b_it = items[s : s + ppb]
        prompts_chat = []
        for it in b_it:
            msgs = [
                {"role": "system", "content": "Solve the math problem concisely step by step and put your final answer inside \\boxed{}."},
                {"role": "user", "content": it["problem"]},
            ]
            prompts_chat.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        rep_prompts = [p for p in prompts_chat for _ in range(G)]
        enc = tok(rep_prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(dev)
        L_in = enc.input_ids.shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_new,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        texts = tok.batch_decode(out[:, L_in:], skip_special_tokens=True)

        for gi, it in enumerate(b_it):
            grp = [t.strip() for t in texts[gi * G : (gi + 1) * G]]
            norms = [om5.normalize_math_answer(om5.extract_boxed(t)) for t in grp]
            valid = [x for x in norms if x is not None]
            if not valid:
                continue
            maj, cnt = Counter(valid).most_common(1)[0]
            if cnt < min_consensus:
                continue
            n_cons += 1
            is_ok = om5.answers_match(maj, it["gold"])  # diagnostic ONLY, NEVER used to filter!
            if is_ok:
                n_correct += 1
            # Pick shortest clean consensus solution so it fits comfortably in Ouro's 320-tok window
            cands = [t for t, n in zip(grp, norms) if n == maj]
            best_sol = min(cands, key=len)
            traces.append({
                "problem": it["problem"],
                "solution": best_sol,
                "maj_ans": maj,
                "cnt": cnt,
                "level": it["level"],
            })

        done_n = min(s + ppb, len(items))
        if done_n % max(ppb * 3, 16) == 0 or done_n == len(items):
            print(
                f"  [Teacher] {done_n:3d}/{len(items)} | consensus={n_cons} | diag_purity={n_correct}/{max(1, n_cons)} "
                f"({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "teacher": teacher_name,
        "n_input": len(items),
        "G": G,
        "min_consensus": min_consensus,
        "n_traces": len(traces),
        "diag_purity": f"{n_correct}/{n_cons}",
        "diag_purity_rate": round(float(n_correct) / max(1, n_cons), 4),
        "gen_s": round(time.perf_counter() - t0, 1),
        "traces": traces,
    }


def train_ouro_cartridge_sft_shared_read(
    model: nn.Module,
    tok,
    bus: om.OuroSplitPassZTransformer,
    traces: list[dict[str, Any]],
    prose_rows: list[list[int]],
    *,
    steps: int = 180,
    bs: int = 4,
    grad_accum: int = 2,
    lr: float = 8e-4,
    prose_kl: float = 1.0,
    max_ans_tok: int = 320,
    seed: int = 777,
) -> dict[str, Any]:
    """Train `OuroSplitPassZTransformer` (4.70 MB) on teacher consensus traces using Shared-Read + prose_kl=1.0."""
    dev = next(model.parameters()).device
    rng = random.Random(seed)
    prose_rng = random.Random(seed + 1000)
    torch.manual_seed(seed)
    eos_tail = [tok.eos_token_id] if tok.eos_token_id is not None else []

    tok_pairs: list[tuple[list[int], list[int]]] = []
    for tr in traces:
        pi = om._encode_prompt(tok, om5._format_math_prompt(tr["problem"]), max_len=224)
        ai = tok(" " + tr["solution"].strip(), add_special_tokens=False).input_ids[:max_ans_tok] + eos_tail
        if len(ai) >= 4:
            tok_pairs.append((pi, ai))
    assert tok_pairs, "No valid teacher traces for SFT!"

    opt = torch.optim.AdamW(bus.parameters(), lr=lr, weight_decay=0.02)
    warmup = min(20, max(1, steps // 10))

    def _lr_l(st_i: int) -> float:
        if st_i < warmup:
            return float(st_i + 1) / float(warmup)
        prog = float(st_i - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_l)
    t0 = time.perf_counter()
    losses: list[float] = []
    kls: list[float] = []
    bus.train()

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        st_loss = 0.0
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

            cache = og.capture_ref_and_read_half(model, inp, att)
            del cache["ref_logits"]
            h_pol, z_pol = ouf.run_hydrastream_write_half_hidden(model, bus, cache, att)
            pol_lp = fk.chunked_linear_logprobs(
                h_pol, model.lm_head.weight, inp,
                z_out_proj=bus.out_proj, z_capped=z_pol, logit_cap=bus.logit_cap, chunk_size=256,
            )
            m_f = mask.float()
            ce = (-pol_lp * m_f).sum() / m_f.sum().clamp_min(1.0)
            (ce / float(grad_accum)).backward()
            st_loss += float(ce.item()) / float(grad_accum)
            del cache, h_pol, z_pol, pol_lp, ce

        # Prose-preserving KL guard on WikiText passages (AGENTS.md rule: prose_kl=1.0)
        kl_val = 0.0
        if prose_kl > 0.0 and prose_rows:
            p_chunk = prose_rng.choices(prose_rows, k=min(4, len(prose_rows)))
            Lp = max(len(x) for x in p_chunk)
            p_inp = torch.full((len(p_chunk), Lp), tok.pad_token_id, dtype=torch.long, device=dev)
            p_att = torch.zeros((len(p_chunk), Lp), dtype=torch.long, device=dev)
            for j, x in enumerate(p_chunk):
                p_inp[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=dev)
                p_att[j, : len(x)] = 1
            pcache = og.capture_ref_and_read_half(model, p_inp, p_att)
            ref_lg = pcache["ref_logits"]
            del pcache["ref_logits"]
            with torch.no_grad():
                tv, ti = ref_lg.topk(64, dim=-1)
                tp = F.softmax(tv.float(), dim=-1)
            h_p, z_p = ouf.run_hydrastream_write_half_hidden(model, bus, pcache, p_att)
            # Compute top-64 student logits cleanly without full vocab backward peak
            w_lm = model.lm_head.weight
            # Full logits on short prose (4 x 128) is small (~250 MB)
            stu_lg = F.linear(h_p, w_lm).float()
            if z_p is not None:
                stu_lg = stu_lg + bus.delta_logits(z_p, model.lm_head).float()
            s_top = torch.gather(stu_lg, dim=-1, index=ti)
            kl = (tp * (tp.clamp_min(1e-8).log() - F.log_softmax(s_top, dim=-1))).sum(dim=-1).mean()
            (prose_kl * kl).backward()
            kl_val = float(kl.item())
            del pcache, ref_lg, h_p, z_p, stu_lg, kl

        torch.nn.utils.clip_grad_norm_(bus.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(st_loss)
        kls.append(kl_val)
        if step in (1, steps // 2, steps) or step % 60 == 0:
            print(f"  [SFT z_distill] step {step:3d}/{steps} ce={st_loss:.4f} prose_kl={kl_val:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    bus.eval()
    return {
        "n_pairs": len(tok_pairs),
        "steps": steps,
        "final_ce": round(float(np.mean(losses[-20:])), 4),
        "final_prose_kl": round(float(np.mean(kls[-20:])), 5),
        "train_s": round(time.perf_counter() - t0, 1),
    }


def run_math500_ttt_gen_anchored(
    model: nn.Module,
    tok,
    bus: om.OuroSplitPassZTransformer,
    ref_bus: om.OuroSplitPassZTransformer,
    stream_items: list[dict[str, Any]],
    *,
    G: int = 8,
    mu_epochs: int = 2,
    lr: float = 5e-5,
    kl_beta: float = 0.12,
    max_new: int = 320,
    ppb: int = 4,
    gen_idx: int = 1,
    min_consensus: int = 5,
) -> dict[str, Any]:
    """Batch-offline unsupervised TTT-RSI generation with KL anchored to `ref_bus` (`z_distill`)."""
    dev = next(model.parameters()).device
    params = list(bus.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    t0 = time.perf_counter()
    prompts = [om5._format_math_prompt(it["problem"]) for it in stream_items]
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
        print(f"  [TTT-on-Distill Gen {gen_idx} rollouts] {min(s + ppb, n_total):2d}/{n_total} ({rollout_s:.1f}s)", flush=True)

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
        rewards, maj_ans, cnt = om5.compute_math_maj_rewards(all_t[sl], min_consensus=min_consensus)
        agreements.append(float(cnt) / float(G))
        if maj_ans is not None:
            pseudo_total += 1
            if om5.answers_match(maj_ans, it["gold"]):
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
        del cache["ref_logits"]

        # KL anchored to frozen `ref_bus` (`z_distill`) so TTT-RSI refines without forgetting teacher knowledge!
        with torch.no_grad():
            h_ref, z_ref = ouf.run_hydrastream_write_half_hidden(model, ref_bus, cache, att)
            ref_lp = fk.chunked_linear_logprobs(
                h_ref, model.lm_head.weight, inp,
                z_out_proj=ref_bus.out_proj, z_capped=z_ref, logit_cap=ref_bus.logit_cap, chunk_size=256,
            )
            del h_ref, z_ref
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
        f"  [TTT-on-Distill Gen {gen_idx} upd] active={active_groups}/{n_total} unan={unanimous_groups} "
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
    print("[UnitTest] Verifying Teacher->Cartridge + TTT-RSI imports and helpers...", flush=True)
    assert om5.answers_match("\\frac{3}{6}", "0.5")
    rews, maj, cnt = om5.compute_math_maj_rewards(["\\boxed{7}"] * 5 + ["\\boxed{8}"] * 3, min_consensus=5)
    assert maj == "7" and cnt == 5 and sum(rews) == 5.0
    print("PASS! Distill + TTT-RSI unit test clean.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-Math-7B-Instruct")
    ap.add_argument("--student", default="ByteDance/Ouro-2.6B")
    ap.add_argument("--out", default="/vol/editformer/results_ouro_distill_plus_ttt_math500.json")
    ap.add_argument("--ckpt-dir", default="/vol/editformer/results_ouro_distill_plus_ttt_math500_ckpt")
    ap.add_argument("--reuse-gen0", default="/vol/editformer/results_ouro_ttt_rsi_math500_ckpt/gen0_base.json")
    ap.add_argument("--reuse-ttt-only", default="/vol/editformer/results_ouro_ttt_rsi_math500_ckpt/gen3.json")
    ap.add_argument("--n-teacher-probs", type=int, default=200)
    ap.add_argument("--sft-steps", type=int, default=180)
    ap.add_argument("--n-ttt-gens", type=int, default=2)
    ap.add_argument("--n-per-gen", type=int, default=40)
    ap.add_argument("--n-eval", type=int, default=80)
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

    # Exact same deterministic permutation as experiment_ouro_ttt_rsi_math500.py!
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

    n_t = 8 if a.smoke else a.n_teacher_probs
    n_gens = 1 if a.smoke else a.n_ttt_gens
    n_per_gen = 4 if a.smoke else a.n_per_gen
    n_eval = 8 if a.smoke else a.n_eval
    max_new = 48 if a.smoke else a.max_new
    sft_steps = 8 if a.smoke else a.sft_steps

    # 100% disjoint splits:
    #   TTT-RSI streams: [0:40], [40:80]
    #   Held-out eval:   [120:200] (EXACT same n=80 as Base 8.75% & TTT-RSI alone 31.25%!)
    #   Teacher pool:    [200:400] (200 brand-new unlabeled problems!)
    ttt_streams = [all_items[g * n_per_gen : (g + 1) * n_per_gen] for g in range(n_gens)]
    eval_items = all_items[120 : 120 + n_eval]
    teacher_items = all_items[200 : 200 + n_t]

    # --- Stage 1: Teacher consensus traces (0 labels) ---
    ck_t = ckpt_dir / "teacher_traces.json"
    if ck_t.exists() and not a.smoke:
        t_data = json.loads(ck_t.read_text(encoding="utf-8"))
        print(f"[Teacher] Loaded cached {t_data['n_traces']} traces (purity {t_data['diag_purity']})", flush=True)
    else:
        print(f"\n=== Stage 1: Teacher Label-Free Consensus ({a.teacher}, n={len(teacher_items)}) ===", flush=True)
        t_data = generate_teacher_consensus_traces(
            a.teacher, teacher_items, G=4, min_consensus=3, max_new=(64 if a.smoke else 384), ppb=8
        )
        _atomic_json(ck_t, t_data)
        print(f"[Teacher] Saved {t_data['n_traces']}/{t_data['n_input']} traces (purity {t_data['diag_purity']}) in {t_data['gen_s']}s", flush=True)

    # --- Load Student: frozen looped Ouro-2.6B ---
    tok = AutoTokenizer.from_pretrained(a.student, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        a.student, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    dev = next(model.parameters()).device
    d_model = int(model.config.hidden_size)
    print(f"\nLoaded frozen student {a.student} (d={d_model})", flush=True)

    wk = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wiki_rows = [
        tok(t.strip(), add_special_tokens=False).input_ids[:192]
        for t in wk["text"]
        if len(t.strip()) > 400 and not t.strip().startswith("=")
    ][: (6 if a.smoke else 24)]
    prose_train_rows = [
        tok(t.strip(), add_special_tokens=False).input_ids[:128]
        for t in wk["text"]
        if len(t.strip()) > 300 and not t.strip().startswith("=")
    ][24:124]

    # Load exact Gen 0 Base & TTT-RSI-only references on `eval_items`
    g0_ref = json.loads(Path(a.reuse_gen0).read_text(encoding="utf-8")) if (Path(a.reuse_gen0).exists() and not a.smoke) else None
    ttt_ref = json.loads(Path(a.reuse_ttt_only).read_text(encoding="utf-8")) if (Path(a.reuse_ttt_only).exists() and not a.smoke) else None
    if g0_ref is None:
        ev0 = om5.eval_math500_greedy(model, tok, eval_items, bus=None, max_new=max_new, bs=a.gen_bs)
        g0_ref = {"held_out_greedy": ev0, "wiki_pass4_ppl": ohs._eval_wiki_pass4_ppl(model, tok, None, wiki_rows, bs=8)}
    base_hits = g0_ref["held_out_greedy"]["hits"]
    ttt_only_hits = ttt_ref["held_out_hits"] if ttt_ref is not None else None
    print(
        f"[Refs] Base={g0_ref['held_out_greedy']['k']} ({g0_ref['held_out_greedy']['acc']*100:.1f}%)"
        + (f" | TTT-RSI-only={ttt_ref['held_out_greedy']['k']} ({ttt_ref['held_out_greedy']['acc']*100:.1f}%)" if ttt_ref else ""),
        flush=True,
    )

    write_layers = [15, 23, 31, 39, 45]
    torch.manual_seed(777)
    bus = om.OuroSplitPassZTransformer(
        d_model, write_layers, read_passes=(0, 1), write_passes=(2, 3),
        d_side=128, n_side_layers=2, n_heads=4, d_ff=256,
    ).to(dev)
    torch.cuda.reset_peak_memory_stats()

    # --- Stage 2: Arm 2 — Distilled `z_math` cartridge ONLY ---
    ck_d = ckpt_dir / "arm2_distill_only.json"
    pt_d = ckpt_dir / "z_distill_only.pt"
    if ck_d.exists() and pt_d.exists() and not a.smoke:
        arm2 = json.loads(ck_d.read_text(encoding="utf-8"))
        bus.load_state_dict(torch.load(pt_d, map_location=dev))
        print(f"[Arm 2 Distill-Only] Loaded checkpoint: {arm2['held_out_greedy']['k']} ({arm2['held_out_greedy']['acc']*100:.1f}%)", flush=True)
    else:
        print(f"\n=== Stage 2 (Arm 2): SFT Distill Cartridge (`z_math`, 4.7 MB, {sft_steps} steps, prose_kl=1.0) ===", flush=True)
        sft_stats = train_ouro_cartridge_sft_shared_read(
            model, tok, bus, t_data["traces"], prose_train_rows,
            steps=sft_steps, bs=4, grad_accum=2, lr=8e-4, prose_kl=1.0, max_ans_tok=max_new, seed=777,
        )
        torch.save(bus.state_dict(), pt_d)
        ev_d = om5.eval_math500_greedy(model, tok, eval_items, bus=bus, max_new=max_new, bs=a.gen_bs)
        wiki_d = ohs._eval_wiki_pass4_ppl(model, tok, bus, wiki_rows, bs=8)
        arm2 = {
            "train": sft_stats,
            "held_out_greedy": {k: v for k, v in ev_d.items() if k != "hits"},
            "held_out_hits": ev_d["hits"],
            "wiki_pass4_ppl": wiki_d,
            "paired_vs_base": og._paired_bootstrap(ev_d["hits"], base_hits),
        }
        if ttt_only_hits is not None:
            arm2["paired_vs_ttt_only"] = og._paired_bootstrap(ev_d["hits"], ttt_only_hits)
        _atomic_json(ck_d, arm2)
        print(
            f"[Arm 2 Distill-Only] held_out={ev_d['k']} ({ev_d['acc']*100:.1f}%) | vs_base={arm2['paired_vs_base']['diff']*100:+.1f} pts | "
            f"wiki={wiki_d} | by_level={ev_d['by_level']}",
            flush=True,
        )

    distill_hits = arm2["held_out_hits"]
    ref_bus = copy.deepcopy(bus).eval()
    for p in ref_bus.parameters():
        p.requires_grad_(False)

    # --- Stage 3: Arm 3 — `z_distill` + 2 Gens of `TTT-RSI` (KL anchored to `z_distill`) ---
    ttt_sched = [
        {"gen": 1, "lr": 5.0e-5, "kl_beta": 0.12},
        {"gen": 2, "lr": 3.0e-5, "kl_beta": 0.15},
    ][:n_gens]
    arm3_gens: list[dict[str, Any]] = []
    for cfg, s_items in zip(ttt_sched, ttt_streams):
        g = int(cfg["gen"])
        ck_g = ckpt_dir / f"arm3_gen{g}.json"
        pt_g = ckpt_dir / f"z_distill_ttt_gen{g}.pt"
        if ck_g.exists() and pt_g.exists() and not a.smoke:
            rec = json.loads(ck_g.read_text(encoding="utf-8"))
            bus.load_state_dict(torch.load(pt_g, map_location=dev))
            arm3_gens.append(rec)
            print(f"[Arm 3 Gen {g}] Loaded checkpoint: {rec['held_out_greedy']['k']} ({rec['held_out_greedy']['acc']*100:.1f}%)", flush=True)
            continue

        print(f"\n=== Stage 3 (Arm 3 Gen {g}): TTT-RSI on top of `z_distill` (n={len(s_items)}, lr={cfg['lr']}, kl={cfg['kl_beta']}) ===", flush=True)
        stats = run_math500_ttt_gen_anchored(
            model, tok, bus, ref_bus, s_items,
            G=(4 if a.smoke else 8), mu_epochs=2, lr=float(cfg["lr"]), kl_beta=float(cfg["kl_beta"]),
            max_new=max_new, ppb=4, gen_idx=g, min_consensus=(3 if a.smoke else 5),
        )
        torch.save(bus.state_dict(), pt_g)
        ev_g = om5.eval_math500_greedy(model, tok, eval_items, bus=bus, max_new=max_new, bs=a.gen_bs)
        wiki_g = ohs._eval_wiki_pass4_ppl(model, tok, bus, wiki_rows, bs=8)
        rec = {
            "gen": g,
            "compile": stats,
            "held_out_greedy": {k: v for k, v in ev_g.items() if k != "hits"},
            "held_out_hits": ev_g["hits"],
            "wiki_pass4_ppl": wiki_g,
            "paired_vs_base": og._paired_bootstrap(ev_g["hits"], base_hits),
            "paired_vs_distill_only": og._paired_bootstrap(ev_g["hits"], distill_hits),
        }
        if ttt_only_hits is not None:
            rec["paired_vs_ttt_only"] = og._paired_bootstrap(ev_g["hits"], ttt_only_hits)
        _atomic_json(ck_g, rec)
        arm3_gens.append(rec)
        print(
            f"[Arm 3 Gen {g}] held_out={ev_g['k']} ({ev_g['acc']*100:.1f}%) | vs_distill={rec['paired_vs_distill_only']['diff']*100:+.1f} pts | "
            f"vs_base={rec['paired_vs_base']['diff']*100:+.1f} pts | wiki={wiki_g} | by_level={ev_g['by_level']}",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    out = {
        "teacher": a.teacher,
        "student": a.student,
        "dataset": "HuggingFaceH4/MATH-500",
        "cartridge_size_mb_fp16": bus.size_mb_fp16(),
        "teacher_consensus": {k: v for k, v in t_data.items() if k != "traces"},
        "arm0_base": {
            "acc": g0_ref["held_out_greedy"]["acc"],
            "k": g0_ref["held_out_greedy"]["k"],
            "wiki_pass4_ppl": g0_ref["wiki_pass4_ppl"],
        },
        "arm1_ttt_rsi_only": (
            {"acc": ttt_ref["held_out_greedy"]["acc"], "k": ttt_ref["held_out_greedy"]["k"]}
            if ttt_ref else None
        ),
        "arm2_distill_only": {k: v for k, v in arm2.items() if k != "held_out_hits"},
        "arm3_distill_plus_ttt_rsi": [{k: v for k, v in r.items() if k != "held_out_hits"} for r in arm3_gens],
        "peak_vram_gb": peak_vram_gb,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(out_path, out)
    print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
