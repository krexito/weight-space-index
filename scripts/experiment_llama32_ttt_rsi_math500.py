"""`TTT-HydraStream-RSI` (`v2_safe`) on `MATH-500` with 3rd Model Family: `unsloth/Llama-3.2-3B-Instruct` (0 labels).

Demonstrates cross-family generality (Qwen2.5 + Ouro-Looped + Llama-3.2) on competition `MATH-500` (`n=80` exact same
held-out split `perm[120:200]`, `seed=42`) with a removable `HydraStream` cartridge (`L14..27`, `~5.8 MB` fp16, frozen base):
  - 3 disjoint unlabeled streams (`40` problems/gen = `120` total): `perm[0:40]`, `perm[40:80]`, `perm[80:120]`
  - Batch-offline rollouts (`G=8`, `temp=0.7`, `top_p=0.95`, `max_new=384`) with native KV cache (`use_cache=True`)
  - High-confidence consensus filter (`min_consensus = 5/8 = 62.5%` on normalized `\\boxed{...}`)
  - Shared-Read GRPO skips `L0..13` (50% of layers) during policy backward!
  - Reports: `Gen 0 Base` (`1x` greedy & `maj@8`), `Gen 1..3` held-out `1x` greedy (paired 95% CIs + L1..L5 breakdown),
    post-hoc pseudo-label purity, and `WikiText-2` PPL drift.

Usage:
  python scripts/experiment_llama32_ttt_rsi_math500.py --cpu-unit-test
  modal run --detach cloud/modal_llama32_ttt_rsi_math500.py::run
"""
from __future__ import annotations

import argparse
import gc
import json
import os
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
import experiment_hydrastream_continual_rsi as crsi  # noqa: E402
import experiment_ouro_grpo as og  # noqa: E402
import experiment_ouro_ttt_rsi_math500 as om5  # noqa: E402
import experiment_qwen3b_side_transformer_loop as st  # noqa: E402


LLAMA_READ_LAYERS = [0, 4, 9, 13]
LLAMA_WRITE_ATTN_LAYERS = [14, 17, 20, 23, 26]
LLAMA_SPLIT_LAYER = 14


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def make_llama32_bus(d_model: int, dev: torch.device) -> st.SideTransformerLoopedBus:
    return st.SideTransformerLoopedBus(
        d_model=d_model,
        read_layers=LLAMA_READ_LAYERS,
        write_attn_layers=LLAMA_WRITE_ATTN_LAYERS,
        core_start=LLAMA_SPLIT_LAYER,
        core_end=27,
        d_side=128,
        n_side_layers=2,
        n_heads=4,
        d_ff=256,
        max_passes=1,
    ).to(dev)


def _encode_chat_prompt(tok, problem: str, max_len: int = 320) -> list[int]:
    msgs = [
        {"role": "system", "content": "Solve the math problem step by step and put your final answer inside \\boxed{}."},
        {"role": "user", "content": problem},
    ]
    txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(txt, add_special_tokens=False).input_ids
    return ids[-max_len:]


@torch.no_grad()
def generate_llama_batch(
    model: nn.Module,
    tok,
    problems: list[str],
    *,
    bus: st.SideTransformerLoopedBus | None = None,
    do_sample: bool = False,
    G: int = 1,
    max_new: int = 384,
    bs: int = 32,
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> tuple[list[list[int]], list[list[int]], list[str]]:
    dev = next(model.parameters()).device
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id
    p_each = [_encode_chat_prompt(tok, pr) for pr in problems]
    rep_p = [ids for ids in p_each for _ in range(G)]

    all_p: list[list[int]] = []
    all_c: list[list[int]] = []
    all_t: list[str] = []

    def _run_chunk(chunk_ids: list[list[int]]):
        L = max(len(x) for x in chunk_ids)
        inp = torch.full((len(chunk_ids), L), pad_id, dtype=torch.long, device=dev)
        att = torch.zeros((len(chunk_ids), L), dtype=torch.long, device=dev)
        for j, seq in enumerate(chunk_ids):
            inp[j, L - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=dev)
            att[j, L - len(seq) :] = 1
        kw: dict[str, Any] = dict(
            input_ids=inp,
            attention_mask=att,
            max_new_tokens=max_new,
            do_sample=do_sample,
            use_cache=True,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
        if do_sample:
            kw["temperature"] = temperature
            kw["top_p"] = top_p
        g = model.generate(**kw)
        for seq_p, row in zip(chunk_ids, g[:, L:]):
            toks = row.tolist()
            if eos_id is not None and eos_id in toks:
                toks = toks[: toks.index(eos_id) + 1]
            elif pad_id in toks:
                toks = [t for t in toks if t != pad_id]
            if not toks:
                toks = [eos_id if eos_id is not None else 0]
            all_p.append(seq_p)
            all_c.append(toks)
            all_t.append(tok.decode(toks, skip_special_tokens=True).strip())

    for s in range(0, len(rep_p), bs):
        ch = rep_p[s : s + bs]
        if bus is not None:
            bus.eval()
            with st.SideTransformerLoopedWrapper(model, bus, n_loops=1, z_scale=1.0):
                _run_chunk(ch)
        else:
            _run_chunk(ch)
    return all_p, all_c, all_t


@torch.no_grad()
def eval_llama_math500_greedy(
    model: nn.Module,
    tok,
    items: list[dict[str, Any]],
    *,
    bus: st.SideTransformerLoopedBus | None = None,
    max_new: int = 384,
    bs: int = 32,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    _, c_ids, outs = generate_llama_batch(
        model, tok, [it["problem"] for it in items], bus=bus, do_sample=False, G=1, max_new=max_new, bs=bs
    )
    dt = max(time.perf_counter() - t0, 1e-6)
    ntok = sum(len(x) for x in c_ids)
    hits = [int(om5.answers_match(om5.extract_boxed(a), it["gold"])) for a, it in zip(outs, items)]
    by_level: dict[str, str] = {}
    for lv in sorted({int(it["level"]) for it in items}):
        lv_h = [h for h, it in zip(hits, items) if int(it["level"]) == lv]
        by_level[f"L{lv}"] = f"{sum(lv_h)}/{len(lv_h)} ({100.0*np.mean(lv_h):.1f}%)"
    return {
        "acc": round(float(np.mean(hits)), 4),
        "k": f"{sum(hits)}/{len(hits)}",
        "tok_s": round(ntok / dt, 1),
        "gen_s": round(dt, 1),
        "by_level": by_level,
        "hits": hits,
    }


@torch.no_grad()
def eval_llama_math500_maj8(
    model: nn.Module,
    tok,
    items: list[dict[str, Any]],
    *,
    G: int = 8,
    max_new: int = 384,
    ppb: int = 4,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    hits: list[int] = []
    for s in range(0, len(items), ppb):
        b_it = items[s : s + ppb]
        _, _, texts = generate_llama_batch(
            model, tok, [it["problem"] for it in b_it], bus=None, do_sample=True, G=G, max_new=max_new, bs=len(b_it) * G
        )
        for gi, it in enumerate(b_it):
            grp = texts[gi * G : (gi + 1) * G]
            norms = [om5.normalize_math_answer(om5.extract_boxed(t)) for t in grp]
            valid = [x for x in norms if x is not None]
            maj = Counter(valid).most_common(1)[0][0] if valid else None
            hits.append(int(om5.answers_match(maj, it["gold"])))
        print(f"  [Llama-3.2 base maj@{G}] {min(s + ppb, len(items))}/{len(items)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    dt = time.perf_counter() - t0
    return {
        "maj8_acc": round(float(np.mean(hits)), 4),
        "maj8_k": f"{sum(hits)}/{len(hits)}",
        "maj8_s": round(dt, 1),
        "hits": hits,
    }


def run_llama_math500_ttt_gen(
    model: nn.Module,
    tok,
    bus: st.SideTransformerLoopedBus,
    stream_items: list[dict[str, Any]],
    *,
    G: int = 8,
    mu_epochs: int = 2,
    lr: float = 1.5e-4,
    kl_beta: float = 0.08,
    max_new: int = 384,
    ppb: int = 4,
    gen_idx: int = 1,
    min_consensus: int = 5,
) -> dict[str, Any]:
    dev = next(model.parameters()).device
    params = list(bus.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    t0 = time.perf_counter()
    n_total = len(stream_items)

    # Phase 1: Batch-offline rollouts with frozen policy
    all_p, all_c, all_t = [], [], []
    rollout_s = 0.0
    bus.eval()
    for s in range(0, n_total, ppb):
        tr0 = time.perf_counter()
        p_ids, c_ids, txts = generate_llama_batch(
            model, tok, [it["problem"] for it in stream_items[s : s + ppb]],
            bus=bus, do_sample=True, G=G, max_new=max_new, bs=min(ppb, n_total - s) * G,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        rollout_s += time.perf_counter() - tr0
        all_p.extend(p_ids)
        all_c.extend(c_ids)
        all_t.extend(txts)
        print(f"  [Gen {gen_idx} rollouts] {min(s + ppb, n_total):2d}/{n_total} ({rollout_s:.1f}s)", flush=True)

    # Phase 2: Offline Shared-Read GRPO updates ONLY on high-consensus groups (min_consensus <= cnt < G)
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

        cache = crsi.capture_qwen_read_half(
            model, inp, att, read_layers=LLAMA_READ_LAYERS, split_layer=LLAMA_SPLIT_LAYER
        )
        ref_lp = og.gather_token_logprobs(cache["ref_logits"], inp)
        del cache["ref_logits"]

        with torch.no_grad():
            old_lg = crsi.run_qwen_write_half(model, bus, cache, att, split_layer=LLAMA_SPLIT_LAYER, z_scale=1.0)
            old_lp = og.gather_token_logprobs(old_lg, inp)
            del old_lg

        for _ in range(mu_epochs):
            opt.zero_grad(set_to_none=True)
            pol_lg = crsi.run_qwen_write_half(model, bus, cache, att, split_layer=LLAMA_SPLIT_LAYER, z_scale=1.0)
            pol_lp = og.gather_token_logprobs(pol_lg, inp)
            loss, m_kl, _ = og.compute_grpo_loss(pol_lp, old_lp, ref_lp, comp_mask, adv, kl_beta=kl_beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            kls_all.append(m_kl)
            del pol_lg, pol_lp, loss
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
    print("[UnitTest] Verifying Llama-3.2 HydraStream bus geometry and MATH-500 consensus...", flush=True)
    bus = make_llama32_bus(3072, torch.device("cpu"))
    sz = bus.size_mb_fp16()
    assert 3.0 < sz < 10.0, f"Unexpected bus size: {sz}"
    assert om5.answers_match("\\frac{4}{8}", "0.5")
    print(f"PASS! Llama-3.2 bus={sz:.2f} MB fp16, MATH-500 helpers clean.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Llama-3.2-3B-Instruct")
    ap.add_argument("--out", default="/vol/editformer/results_llama32_ttt_rsi_math500.json")
    ap.add_argument("--ckpt-dir", default="/vol/editformer/results_llama32_ttt_rsi_math500_ckpt")
    ap.add_argument("--n-gens", type=int, default=3)
    ap.add_argument("--n-per-gen", type=int, default=40)
    ap.add_argument("--n-eval", type=int, default=80)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--mu-epochs", type=int, default=2)
    ap.add_argument("--min-consensus", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--gen-bs", type=int, default=32)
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

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dev = next(model.parameters()).device
    d_model = int(model.config.hidden_size)
    print(f"Loaded frozen {a.model} (d={d_model}, L={len(model.model.layers)})", flush=True)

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
    wiki_texts = [x["text"].strip() for x in wk if len(x["text"].strip()) >= 200][: (8 if a.smoke else 20)]

    ck_g0 = ckpt_dir / "gen0_base.json"
    if ck_g0.exists() and not a.smoke:
        g0 = json.loads(ck_g0.read_text(encoding="utf-8"))
        print(f"[Gen 0 Base] loaded checkpoint: greedy={g0['held_out_greedy']['k']} maj8={g0['held_out_maj8']['maj8_k']}", flush=True)
    else:
        print(f"\n=== Gen 0 Base Eval on MATH-500 ({a.model}, n_eval={n_eval}, G={G_s}) ===", flush=True)
        base_greedy = eval_llama_math500_greedy(model, tok, eval_items, bus=None, max_new=max_new, bs=a.gen_bs)
        print(f"  [base greedy] {base_greedy['k']} ({base_greedy['acc']*100:.1f}%, {base_greedy['gen_s']}s) | {base_greedy['by_level']}", flush=True)
        base_maj8 = eval_llama_math500_maj8(model, tok, eval_items, G=G_s, max_new=max_new, ppb=4)
        base_wiki = crsi.eval_wiki_ppl(model, tok, wiki_texts, bus=None)
        g0 = {
            "held_out_greedy": base_greedy,
            "held_out_maj8": base_maj8,
            "wiki_ppl": base_wiki["ppl"],
        }
        _atomic_json(ck_g0, g0)
        print(
            f"[Gen 0 Base] greedy={base_greedy['k']} ({base_greedy['acc']*100:.1f}%) | "
            f"maj@{G_s}={base_maj8['maj8_k']} ({base_maj8['maj8_acc']*100:.1f}%, {base_maj8['maj8_s']}s) | wiki={base_wiki['ppl']}",
            flush=True,
        )

    torch.manual_seed(777)
    bus = make_llama32_bus(d_model, dev)
    torch.cuda.reset_peak_memory_stats()

    schedule = [
        {"gen": 1, "lr": 1.5e-4, "kl_beta": 0.08},
        {"gen": 2, "lr": 8.0e-5, "kl_beta": 0.10},
        {"gen": 3, "lr": 5.0e-5, "kl_beta": 0.12},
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

        print(f"\n=== Gen {g} Llama-3.2 MATH-500 TTT (n={len(s_items)}, min_cons={min_cons}/{G_s}, lr={cfg['lr']}, kl={cfg['kl_beta']}) ===", flush=True)
        stats = run_llama_math500_ttt_gen(
            model, tok, bus, s_items,
            G=G_s, mu_epochs=a.mu_epochs, lr=float(cfg["lr"]), kl_beta=float(cfg["kl_beta"]),
            max_new=max_new, ppb=4, gen_idx=g, min_consensus=min_cons,
        )
        torch.save(bus.state_dict(), pt_g)
        ev = eval_llama_math500_greedy(model, tok, eval_items, bus=bus, max_new=max_new, bs=a.gen_bs)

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
            f"pseudo={stats['unsupervised_pseudo_label_acc']} ({stats['unsupervised_pseudo_label_rate']:.3f}) | "
            f"by_level={ev['by_level']}",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

    final_wiki = crsi.eval_wiki_ppl(model, tok, wiki_texts, bus=bus)["ppl"]
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    print(f"\n[Final Gen {n_gens}] wiki_ppl={final_wiki} (base={g0['wiki_ppl']}) | peak_vram={peak_vram_gb} GB", flush=True)

    clean_gens = [{k: v for k, v in r.items() if k != "held_out_hits"} for r in gen_records]
    out = {
        "model": a.model,
        "dataset": "HuggingFaceH4/MATH-500",
        "arch": "llama_3.2_3b_dense_28L",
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
            "wiki_ppl": g0["wiki_ppl"],
        },
        "generations": clean_gens,
        "final_wiki_ppl_unrouted": final_wiki,
        "peak_vram_gb": peak_vram_gb,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(out_path, out)
    print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
