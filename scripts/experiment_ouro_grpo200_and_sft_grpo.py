"""Scaled Pure GRPO (200 rollouts, ZERO teacher) vs SFT (7.5k) vs SFT + GRPO (200 rollouts) on `ByteDance/Ouro-2.6B`.

Direct apples-to-apples comparison on the EXACT same GSM8K-100 (`df_g_te[48:148]`) + WikiText-2 Pass-4 PPL split:
  0. `base_z0`            : unpatched frozen Ouro-2.6B (loaded from saved `eval_base_z0.json`: 41.0%)
  1. `sft_7500_fp16`      : 7.5k-example SFT `z_base` (loaded from saved `ouro_zbase_fp16.pt`: 83.0%)
  2. `pure_grpo_200`      : 200 rollouts (25 batches x 2 prompts x G=4), ZERO teacher, Shared-Read + Liger + Chunked LogProbs
  3. `sft_plus_grpo_200`  : warm-started from `ouro_zbase_fp16.pt` (83.0%), +200 GRPO rollouts with KL anchored to SFT (`lr=1e-4, beta=0.04`)

Usage:
  python scripts/experiment_ouro_grpo200_and_sft_grpo.py --cpu-unit-test
  modal run --detach cloud/modal_ouro_grpo200_and_sft_grpo.py::run
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_ouro_grpo as og  # noqa: E402
import experiment_ouro_hstream_s2k as ohs  # noqa: E402
import experiment_ouro_modular_z_transformer as om  # noqa: E402
import experiment_ouro_unsloth_fast as ouf  # noqa: E402
import experiment_ouro_zmax_paired as oz  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402
from wsi import fast_kernels as fk  # noqa: E402


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def train_hydrastream_grpo_fast(
    model: nn.Module,
    tok,
    bus: om.OuroSplitPassZTransformer,
    train_qs: list[str],
    train_golds: list[str | None],
    *,
    ref_bus: om.OuroSplitPassZTransformer | None = None,
    n_batches: int = 25,
    prompts_per_batch: int = 2,
    G: int = 4,
    max_new: int = 160,
    mu_epochs: int = 2,
    lr: float = 3e-4,
    kl_beta: float = 0.04,
    seed: int = 777,
    tag: str = "grpo",
) -> dict[str, Any]:
    """Shared-Read GRPO with Liger Triton + Unsloth Chunked LogProbs (zero full-vocab logits!)."""
    dev = next(model.parameters()).device
    rng = random.Random(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(bus.parameters(), lr=lr, weight_decay=0.01)

    idx_pool = list(range(len(train_qs)))
    rng.shuffle(idx_pool)
    cursor = 0

    rollout_s = 0.0
    update_s = 0.0
    active_groups = 0
    total_groups = 0
    rewards_all: list[float] = []
    kls_all: list[float] = []
    t_start = time.perf_counter()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for b_idx in range(1, n_batches + 1):
        batch_idx = []
        for _ in range(prompts_per_batch):
            if cursor >= len(idx_pool):
                rng.shuffle(idx_pool)
                cursor = 0
            batch_idx.append(idx_pool[cursor])
            cursor += 1

        b_qs = [train_qs[i] for i in batch_idx]
        b_golds = [train_golds[i] for i in batch_idx]

        # 1. Sample G rollouts per prompt under current policy
        bus.eval()
        t_r = time.perf_counter()
        with om.OuroNativeZWrapper(model, bus):
            p_ids_list, c_ids_list, texts = og.sample_rollouts_batch(
                model, tok, b_qs, G=G, max_new=max_new, temperature=0.7, top_p=0.95
            )
        rollout_s += time.perf_counter() - t_r

        # 2. Compute verifiable programmatic rewards & group-relative advantages
        flat_golds = [g for g in b_golds for _ in range(G)]
        rews = [og.score_gsm8k_reward(txt, g) for txt, g in zip(texts, flat_golds)]
        rewards_all.extend(rews)

        advs: list[float] = []
        keep_mask: list[bool] = []
        for gi in range(prompts_per_batch):
            grp = rews[gi * G : (gi + 1) * G]
            total_groups += 1
            mu = float(np.mean(grp))
            sd = float(np.std(grp))
            if sd > 1e-6:
                active_groups += 1
                advs.extend([(r - mu) / (sd + 1e-8) for r in grp])
                keep_mask.extend([True] * G)
            else:
                advs.extend([0.0] * G)
                keep_mask.extend([False] * G)

        if any(keep_mask):
            t_u = time.perf_counter()
            act_p = [p for p, k in zip(p_ids_list, keep_mask) if k]
            act_c = [c for c, k in zip(c_ids_list, keep_mask) if k]
            act_adv = torch.tensor([a for a, k in zip(advs, keep_mask) if k], dtype=torch.float32, device=dev)
            inp, att, comp_mask = og._pad_rollout_group(act_p, act_c, tok.pad_token_id, dev)

            # Shared-Read: 1 no_grad forward captures Passes 0..1 + base ref_logits
            cache = og.capture_ref_and_read_half(model, inp, att)
            if ref_bus is not None:
                with torch.no_grad():
                    h_ref, z_ref = ouf.run_hydrastream_write_half_hidden(model, ref_bus, cache, att)
                    ref_lp = fk.chunked_linear_logprobs(
                        h_ref, model.lm_head.weight, inp,
                        z_out_proj=ref_bus.out_proj, z_capped=z_ref, logit_cap=ref_bus.logit_cap, chunk_size=256,
                    )
            else:
                ref_lp = og.gather_token_logprobs(cache["ref_logits"], inp)

            with torch.no_grad():
                h_old, z_old = ouf.run_hydrastream_write_half_hidden(model, bus, cache, att)
                old_lp = fk.chunked_linear_logprobs(
                    h_old, model.lm_head.weight, inp,
                    z_out_proj=bus.out_proj, z_capped=z_old, logit_cap=bus.logit_cap, chunk_size=256,
                )

            bus.train()
            for _ep in range(mu_epochs):
                opt.zero_grad(set_to_none=True)
                h_pol, z_pol = ouf.run_hydrastream_write_half_hidden(model, bus, cache, att)
                pol_lp = fk.chunked_linear_logprobs(
                    h_pol, model.lm_head.weight, inp,
                    z_out_proj=bus.out_proj, z_capped=z_pol, logit_cap=bus.logit_cap, chunk_size=256,
                )
                loss, m_kl, _ = og.compute_grpo_loss(pol_lp, old_lp, ref_lp, comp_mask, act_adv, kl_beta=kl_beta)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(bus.parameters(), 1.0)
                opt.step()
                kls_all.append(m_kl)
            update_s += time.perf_counter() - t_u

        if b_idx % max(1, n_batches // 5) == 0 or b_idx == n_batches:
            print(
                f"  [{tag:18s}] batch {b_idx:2d}/{n_batches} (rollouts={b_idx*prompts_per_batch*G:3d}) | "
                f"active_grp={active_groups}/{total_groups} | rew={np.mean(rewards_all[-prompts_per_batch*G*3:]):.3f} | "
                f"kl={np.mean(kls_all[-6:]) if kls_all else 0.0:.4f} | roll={rollout_s:.1f}s upd={update_s:.1f}s",
                flush=True,
            )

    bus.eval()
    half = max(1, len(rewards_all) // 2)
    return {
        "n_batches": n_batches,
        "total_rollouts": n_batches * prompts_per_batch * G,
        "active_groups": active_groups,
        "total_groups": total_groups,
        "mean_reward_first_half": round(float(np.mean(rewards_all[:half])), 4),
        "mean_reward_second_half": round(float(np.mean(rewards_all[half:])), 4),
        "mean_kl": round(float(np.mean(kls_all)), 5) if kls_all else 0.0,
        "rollout_s": round(rollout_s, 1),
        "update_s": round(update_s, 1),
        "total_train_s": round(time.perf_counter() - t_start, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2) if torch.cuda.is_available() else 0.0,
    }


def _run_cpu_unit_test() -> None:
    print("Running CPU unit test for GRPO-200 + SFT+GRPO helper...", flush=True)
    assert og.score_gsm8k_reward("Step 1... #### 42", "42") == 1.1
    assert og.score_gsm8k_reward("Step 1... #### 41", "42") == 0.1
    assert og.score_gsm8k_reward("nothing", "42") == 0.0
    print("PASS! Verifiable reward and imports clean.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-2.6B")
    ap.add_argument("--sft-ckpt", default="/vol/editformer/results_ouro_hstream_s2k_ckpt/ouro_zbase_fp16.pt")
    ap.add_argument("--sft-ref-dir", default="/vol/editformer/results_ouro_hstream_s2k_ckpt")
    ap.add_argument("--ckpt-dir", default="/vol/editformer/results_ouro_grpo200_sft_ckpt")
    ap.add_argument("--out", default="benchmarks/editformer/results_ouro_grpo200_sft.json")
    ap.add_argument("--n-batches", type=int, default=25)
    ap.add_argument("--gen-bs", type=int, default=32)
    ap.add_argument("--gsm-max-new", type=int, default=160)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu-unit-test", action="store_true")
    a = ap.parse_args()

    if a.cpu_unit_test:
        _run_cpu_unit_test()
        return

    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    ckpt_dir = Path(a.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = Path(a.sft_ref_dir)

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
    liger_stats = {"rmsnorm_patched": 0, "note": "kept native Ouro RMSNorm for exact bf16 stability"}
    dev = next(model.parameters()).device
    d_model = int(model.config.hidden_size)
    print(f"Loaded {a.model} (d={d_model}) | Liger={liger_stats}", flush=True)

    # Exact same train/test splits as experiment_ouro_hstream_s2k.py!
    df_g_tr = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_g_te = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)

    train_qs = [str(x) for x in df_g_tr["question"]]
    train_golds = [zs._extract_gsm8k_num(str(x)) for x in df_g_tr["answer"]]

    n_gen_gsm = 8 if a.smoke else 100
    n_wiki = 6 if a.smoke else 40
    n_batches = 2 if a.smoke else a.n_batches
    gsm_max_new = 16 if a.smoke else a.gsm_max_new

    test_gsm_q = [str(x) for x in df_g_te["question"][48 : 48 + n_gen_gsm]]
    test_gsm_gold = [zs._extract_gsm8k_num(str(x)) for x in df_g_te["answer"][48 : 48 + n_gen_gsm]]

    wk = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wiki_rows = [
        tok(t.strip(), add_special_tokens=False).input_ids[:192]
        for t in wk["text"]
        if len(t.strip()) > 400 and not t.strip().startswith("=")
    ][:n_wiki]

    write_layers = [15, 23, 31, 39, 45]
    arms: dict[str, Any] = {}

    # 0 & 1: Load exact reference metrics for base_z0 (41%) & sft_7500_fp16 (83%) from /vol
    for r_key, r_file in [("base_z0", "eval_base_z0.json"), ("sft_7500_fp16", "eval_z_base_fp16.json")]:
        rp = ref_dir / r_file
        if rp.exists() and not a.smoke:
            arms[r_key] = json.loads(rp.read_text(encoding="utf-8"))
            print(f"[{r_key}] loaded exact GSM8K-100 reference: {arms[r_key]['gsm8k']['gsm8k_k']} ({arms[r_key]['gsm8k']['gsm8k_acc']*100:.1f}%)", flush=True)

    # Load saved SFT bus for Arm 3 warm-start & KL reference
    sft_bus = om.OuroSplitPassZTransformer(
        d_model, write_layers, read_passes=(0, 1), write_passes=(2, 3),
        d_side=128, n_side_layers=2, n_heads=4, d_ff=256,
    ).to(dev)
    assert Path(a.sft_ckpt).exists(), f"Missing SFT checkpoint: {a.sft_ckpt}"
    sft_bus.load_state_dict(torch.load(a.sft_ckpt, map_location=dev))
    sft_bus.eval()
    for p in sft_bus.parameters():
        p.requires_grad_(False)

    # 2. Pure GRPO (200 rollouts, ZERO teacher)
    ck_pure = ckpt_dir / "pure_grpo_200.json"
    if ck_pure.exists() and not a.smoke:
        arms["pure_grpo_200"] = json.loads(ck_pure.read_text(encoding="utf-8"))
        print("[pure_grpo_200] loaded checkpoint", flush=True)
    else:
        print(f"\n=== Arm 2: pure_grpo_200 ({n_batches*8} rollouts, ZERO teacher, lr=3e-4) ===", flush=True)
        bus_pure = om.OuroSplitPassZTransformer(
            d_model, write_layers, read_passes=(0, 1), write_passes=(2, 3),
            d_side=128, n_side_layers=2, n_heads=4, d_ff=256,
        ).to(dev)
        tr_pure = train_hydrastream_grpo_fast(
            model, tok, bus_pure, train_qs, train_golds,
            ref_bus=None, n_batches=n_batches, prompts_per_batch=2, G=4,
            max_new=gsm_max_new, mu_epochs=2, lr=3e-4, kl_beta=0.04, seed=777, tag="pure_grpo_200",
        )
        torch.save(bus_pure.state_dict(), ckpt_dir / "pure_grpo_200.pt")
        wiki_ppl = ohs._eval_wiki_pass4_ppl(model, tok, bus_pure, wiki_rows, bs=8)
        with om.OuroNativeZWrapper(model, bus_pure):
            gsm_m = oz._eval_gsm_gen(model, tok, test_gsm_q, test_gsm_gold, gsm_max_new, bs=a.gen_bs)
        arms["pure_grpo_200"] = {"train": tr_pure, "gsm8k": gsm_m, "wiki_pass4_ppl": wiki_ppl}
        _atomic_json(ck_pure, arms["pure_grpo_200"])
        print(f"  [pure_grpo_200] GSM8K={gsm_m['gsm8k_k']} ({gsm_m['gsm8k_acc']*100:.1f}%) | WikiPPL={wiki_ppl}", flush=True)
        del bus_pure
        gc.collect()
        torch.cuda.empty_cache()

    # 3. SFT + GRPO (200 rollouts from 83% SFT checkpoint, KL anchored to SFT)
    ck_sft_grpo = ckpt_dir / "sft_plus_grpo_200.json"
    if ck_sft_grpo.exists() and not a.smoke:
        arms["sft_plus_grpo_200"] = json.loads(ck_sft_grpo.read_text(encoding="utf-8"))
        print("[sft_plus_grpo_200] loaded checkpoint", flush=True)
    else:
        print(f"\n=== Arm 3: sft_plus_grpo_200 ({n_batches*8} rollouts from 83% SFT, lr=1e-4, KL->SFT) ===", flush=True)
        bus_sg = copy.deepcopy(sft_bus).to(dev)
        for p in bus_sg.parameters():
            p.requires_grad_(True)
        tr_sg = train_hydrastream_grpo_fast(
            model, tok, bus_sg, train_qs, train_golds,
            ref_bus=sft_bus, n_batches=n_batches, prompts_per_batch=2, G=4,
            max_new=gsm_max_new, mu_epochs=2, lr=1e-4, kl_beta=0.04, seed=888, tag="sft_plus_grpo_200",
        )
        torch.save(bus_sg.state_dict(), ckpt_dir / "sft_plus_grpo_200.pt")
        wiki_ppl = ohs._eval_wiki_pass4_ppl(model, tok, bus_sg, wiki_rows, bs=8)
        with om.OuroNativeZWrapper(model, bus_sg):
            gsm_m = oz._eval_gsm_gen(model, tok, test_gsm_q, test_gsm_gold, gsm_max_new, bs=a.gen_bs)
        arms["sft_plus_grpo_200"] = {"train": tr_sg, "gsm8k": gsm_m, "wiki_pass4_ppl": wiki_ppl}
        _atomic_json(ck_sft_grpo, arms["sft_plus_grpo_200"])
        print(f"  [sft_plus_grpo_200] GSM8K={gsm_m['gsm8k_k']} ({gsm_m['gsm8k_acc']*100:.1f}%) | WikiPPL={wiki_ppl}", flush=True)
        del bus_sg
        gc.collect()
        torch.cuda.empty_cache()

    paired: dict[str, Any] = {}
    if "base_z0" in arms and "sft_7500_fp16" in arms:
        h_base = arms["base_z0"]["gsm8k"]["hits"]
        h_sft = arms["sft_7500_fp16"]["gsm8k"]["hits"]
        h_pure = arms["pure_grpo_200"]["gsm8k"]["hits"]
        h_sg = arms["sft_plus_grpo_200"]["gsm8k"]["hits"]
        paired = {
            "pure_grpo_200_vs_base": oz.paired_bootstrap_ci(h_pure, h_base),
            "pure_grpo_200_vs_sft": oz.paired_bootstrap_ci(h_pure, h_sft),
            "sft_plus_grpo_200_vs_sft": oz.paired_bootstrap_ci(h_sg, h_sft),
        }

    out_obj = {
        "meta": {
            "model": a.model,
            "device": torch.cuda.get_device_name(0),
            "n_gsm8k": n_gen_gsm,
            "n_rollouts_per_arm": n_batches * 8,
            "liger": liger_stats,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "arms": arms,
        "paired_comparisons": paired,
    }
    _atomic_json(Path(a.out), out_obj)
    print(f"\nSaved GRPO-200 + SFT+GRPO results to {a.out} (elapsed={out_obj['meta']['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
