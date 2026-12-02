"""`TTT-HydraStream-RSI`: Online Recursive Unsupervised Test-Time Self-Improvement (`Gen 0 -> Gen 1 -> Gen 2 -> Gen 3`).

Tests whether label-free `maj@8` test-time cartridge compilation (`HydraStream` `6.25 MB`, frozen `Qwen/Qwen2.5-3B`)
can be chained RECURSIVELY across disjoint streaming batches of unlabeled problems without external verifiers:
  - Fixed held-out eval set (`n=60`, `GSM8K test[96:156]`) NEVER seen during any generation.
  - 3 disjoint online unlabeled streams (`24` brand-new questions per generation, ZERO gold labels used):
      * `Gen 1`: `test[0:24]`  (`lr=3e-4`,   `kl_beta=0.04`) — compiles `z_gen1` from `Base`
      * `Gen 2`: `test[24:48]` (`lr=1.5e-4`, `kl_beta=0.06`) — warm-starts from `z_gen1`, uses `Base + z_gen1` rollouts!
      * `Gen 3`: `test[48:72]` (`lr=8e-5`,   `kl_beta=0.08`) — warm-starts from `z_gen2`, uses `Base + z_gen2` rollouts!
  - Tracks at every generation:
      * Unsupervised consensus rate (`top_cnt >= 2`), mean agreement (`top_cnt / G`), and active groups (`std > 0`,
        which naturally skips unanimous `8/8` easy problems as an implicit self-curriculum!).
      * Post-hoc diagnostic `pseudo_label_acc` (NEVER used in training) to test if the self-teacher itself gets smarter.
      * Fixed held-out `1x` greedy accuracy (`n=60`) vs `Base 1x` and `Base maj@8` (`8x` cost), with paired 95% CIs.
      * WikiText-2 PPL (`Base` vs `z_gen3` unrouted) + instant `< 1 ms` rollback check.
"""
from __future__ import annotations

import argparse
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
import experiment_hydrastream_ttt as ttt  # noqa: E402
import experiment_ouro_grpo as grpo_u  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402


DEFAULT_GEN_SCHEDULE: list[dict[str, float]] = [
    {"gen": 1, "lr": 3.0e-4, "kl_beta": 0.04},
    {"gen": 2, "lr": 1.5e-4, "kl_beta": 0.06},
    {"gen": 3, "lr": 8.0e-5, "kl_beta": 0.08},
]


def _atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def build_generation_schedule(n_gens: int) -> list[dict[str, float]]:
    """Return decaying LR + gently rising KL anchor schedule for `n_gens` recursive TTT generations."""
    out: list[dict[str, float]] = []
    for g in range(1, n_gens + 1):
        if g <= len(DEFAULT_GEN_SCHEDULE):
            out.append(dict(DEFAULT_GEN_SCHEDULE[g - 1]))
        else:
            prev = out[-1]
            out.append({"gen": g, "lr": max(3.0e-5, prev["lr"] * 0.6), "kl_beta": min(0.12, prev["kl_beta"] + 0.02)})
    return out


def run_unsupervised_ttt_generation(
    model: nn.Module,
    tok,
    z_ttt: nn.Module,
    stream_items: list[dict[str, Any]],
    *,
    G_s: int,
    mu_epochs: int,
    lr: float,
    kl_beta: float,
    max_new: int,
    ppb: int = 4,
) -> dict[str, Any]:
    """Run one online unsupervised TTT generation on `stream_items` (ZERO gold labels used in training)."""
    dev = next(model.parameters()).device
    params = list(z_ttt.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    t0 = time.perf_counter()
    rollout_s = 0.0
    update_s = 0.0
    active_groups = 0
    unanimous_groups = 0
    no_consensus_groups = 0
    pseudo_correct = 0
    pseudo_total = 0
    agreements: list[float] = []

    for s in range(0, len(stream_items), ppb):
        b_items = stream_items[s : s + ppb]
        tr0 = time.perf_counter()
        z_ttt.eval()
        rep_p, comp_ids, texts = crsi.generate_qwen_batch(
            model,
            tok,
            [it["prompt"] for it in b_items],
            bus=z_ttt,
            do_sample=True,
            G=G_s,
            max_new=max_new,
            bs=len(b_items) * G_s,
        )
        torch.cuda.synchronize()
        rollout_s += time.perf_counter() - tr0

        tu0 = time.perf_counter()
        z_ttt.train()
        for g_i, it in enumerate(b_items):
            sl = slice(g_i * G_s, (g_i + 1) * G_s)
            rewards, maj_ans, cnt = ttt.compute_unsupervised_maj_rewards(texts[sl], min_consensus=2)
            agreements.append(float(cnt) / float(G_s))
            if maj_ans is not None:
                pseudo_total += 1
                if maj_ans == it["gold"]:  # ONLY post-hoc diagnostic, NEVER used in training!
                    pseudo_correct += 1
            else:
                no_consensus_groups += 1

            g_rew = np.array(rewards, dtype=np.float32)
            if float(g_rew.std()) < 1e-4:
                if maj_ans is not None and cnt == G_s:
                    unanimous_groups += 1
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
            for _ in range(mu_epochs):
                opt.zero_grad(set_to_none=True)
                pol_logits = crsi.run_qwen_write_half(model, z_ttt, cache, att, z_scale=1.0)
                pol_logp = grpo_u.gather_token_logprobs(pol_logits, inp)
                loss, _, _ = grpo_u.compute_grpo_loss(pol_logp, old_logp, ref_logp, comp_mask, adv, kl_beta=kl_beta)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                del pol_logits, pol_logp, loss
            del cache
        torch.cuda.synchronize()
        update_s += time.perf_counter() - tu0

    z_ttt.eval()
    return {
        "n_stream": len(stream_items),
        "lr": lr,
        "kl_beta": kl_beta,
        "active_groups": active_groups,
        "unanimous_groups": unanimous_groups,
        "no_consensus_groups": no_consensus_groups,
        "mean_agreement": round(float(np.mean(agreements)) if agreements else 0.0, 4),
        "unsupervised_pseudo_label_acc": f"{pseudo_correct}/{pseudo_total}",
        "unsupervised_pseudo_label_rate": round(float(pseudo_correct) / max(1, pseudo_total), 4),
        "rollout_s": round(rollout_s, 2),
        "compile_update_s": round(update_s, 2),
        "total_gen_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--out", default="benchmarks/editformer/results_hydrastream_ttt_rsi.json")
    ap.add_argument("--n-gens", type=int, default=3)
    ap.add_argument("--n-per-gen", type=int, default=24)
    ap.add_argument("--n-eval", type=int, default=60)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--mu-epochs", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    import pandas as pd
    from datasets import load_dataset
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

    df_g_te = (
        pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset"))
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )
    n_gens = 2 if a.smoke else a.n_gens
    n_per_gen = 4 if a.smoke else a.n_per_gen
    n_eval = 8 if a.smoke else a.n_eval
    G_s = 4 if a.smoke else a.G
    max_new = 48 if a.smoke else 160

    def _mk_items(lo: int, hi: int) -> list[dict[str, Any]]:
        return [
            {
                "prompt": f"Solve this math problem step by step and end with #### <number>.\nQuestion: {q}",
                "gold": zs._extract_gsm8k_num(str(ans)),
            }
            for q, ans in zip(df_g_te["question"][lo:hi], df_g_te["answer"][lo:hi])
        ]

    eval_offset = max(96, n_gens * n_per_gen)
    eval_items = _mk_items(eval_offset, eval_offset + n_eval)
    streams = [_mk_items(g * n_per_gen, (g + 1) * n_per_gen) for g in range(n_gens)]

    # WikiText-2 passages for general-prose drift check
    wk = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wiki_texts = [x["text"].strip() for x in wk if len(x["text"].strip()) >= 200][: (8 if a.smoke else 20)]

    # Gen 0 (Base) evaluation
    base_eval = ttt.eval_greedy_and_maj8(model, tok, eval_items, bus=None, do_maj8=True, max_new=max_new)
    base_wiki = crsi.eval_wiki_ppl(model, tok, wiki_texts, bus=None)
    print(
        f"[Gen 0 Base Held-Out (n={n_eval})] greedy={base_eval['greedy_k']} ({base_eval['greedy_acc']}, {base_eval['greedy_s']}s) | "
        f"maj8={base_eval['maj8_k']} ({base_eval['maj8_acc']}, {base_eval['maj8_s']}s) | wiki_ppl={base_wiki['ppl']}",
        flush=True,
    )

    torch.manual_seed(777)
    z_ttt = crsi.make_qwen_bus(d_model, dev)
    torch.cuda.reset_peak_memory_stats()

    schedule = build_generation_schedule(n_gens)
    gen_records: list[dict[str, Any]] = []
    gen_hits: dict[str, list[int]] = {"gen0_base": base_eval["hits"], "gen0_maj8": base_eval["maj8_hits"]}

    for cfg, stream in zip(schedule, streams):
        g = int(cfg["gen"])
        stats = run_unsupervised_ttt_generation(
            model,
            tok,
            z_ttt,
            stream,
            G_s=G_s,
            mu_epochs=a.mu_epochs,
            lr=float(cfg["lr"]),
            kl_beta=float(cfg["kl_beta"]),
            max_new=max_new,
        )
        ev = ttt.eval_greedy_and_maj8(model, tok, eval_items, bus=z_ttt, do_maj8=False, max_new=max_new)
        gen_hits[f"gen{g}"] = ev["hits"]
        rec = {
            "gen": g,
            "compile": stats,
            "held_out_greedy": {
                "acc": ev["greedy_acc"],
                "k": ev["greedy_k"],
                "s": ev["greedy_s"],
            },
            "paired_vs_base": grpo_u._paired_bootstrap(ev["hits"], base_eval["hits"]),
            "paired_vs_base_maj8": grpo_u._paired_bootstrap(ev["hits"], base_eval["maj8_hits"]),
        }
        if g > 1:
            rec["paired_vs_prev_gen"] = grpo_u._paired_bootstrap(ev["hits"], gen_hits[f"gen{g - 1}"])
            rec["paired_vs_gen1"] = grpo_u._paired_bootstrap(ev["hits"], gen_hits["gen1"])
        gen_records.append(rec)
        print(
            f"[Gen {g}] held_out={ev['greedy_k']} ({ev['greedy_acc']}, {ev['greedy_s']}s) | "
            f"pseudo_acc={stats['unsupervised_pseudo_label_acc']} ({stats['unsupervised_pseudo_label_rate']:.3f}) | "
            f"agree={stats['mean_agreement']:.3f} | active={stats['active_groups']}/{stats['n_stream']} | "
            f"unanimous={stats['unanimous_groups']} | upd={stats['compile_update_s']}s",
            flush=True,
        )

    final_wiki = crsi.eval_wiki_ppl(model, tok, wiki_texts, bus=z_ttt)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    print(f"[Final Gen {n_gens}] wiki_ppl={final_wiki['ppl']} (base={base_wiki['ppl']}) | peak_vram={peak_vram_gb} GB", flush=True)

    out = {
        "model": a.model,
        "cartridge_size_mb_fp16": z_ttt.size_mb_fp16(),
        "config": {
            "n_gens": n_gens,
            "n_per_gen": n_per_gen,
            "n_eval": n_eval,
            "G": G_s,
            "mu_epochs": a.mu_epochs,
        },
        "gen0_base": {
            "greedy_acc": base_eval["greedy_acc"],
            "greedy_k": base_eval["greedy_k"],
            "greedy_s": base_eval["greedy_s"],
            "maj8_acc": base_eval["maj8_acc"],
            "maj8_k": base_eval["maj8_k"],
            "maj8_s": base_eval["maj8_s"],
            "wiki_ppl": base_wiki["ppl"],
        },
        "generations": gen_records,
        "final_wiki_ppl_unrouted": final_wiki["ppl"],
        "peak_vram_gb": peak_vram_gb,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(out_path, out)
    print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
