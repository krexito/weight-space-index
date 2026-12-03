"""`TTT-HydraStream` + `TTT-HydraStream-RSI` on Native Looped `ByteDance/Ouro-2.6B` (0 labels, 0 verifier).

Uses custom 4-Pass `DynamicCache` KV generation (`ouro_generate_fast_kv`) with native `OuroSplitPassZTransformer`
bus steering (~6-10x faster than `use_cache=False` while remaining mathematically exact!).

Tests label-free test-time cartridge compilation (`4.70 MB` fp16, frozen 48L x 4 Ouro-2.6B) both as:
  - Single-generation `TTT-HydraStream` (`Gen 1`, inductive `n=60` + transductive `n=24`)
  - Online recursive self-improvement `TTT-HydraStream-RSI` (`Gen 1 -> Gen 2 -> Gen 3`)
  - Fixed held-out eval (`n=60`, `GSM8K test[96:156]`) vs `Base 1x` and `Base maj@8` + WikiText-2 Pass-4 PPL.

Usage:
  python scripts/experiment_ouro_ttt_rsi.py --cpu-unit-test
  modal run --detach cloud/modal_ouro_ttt_rsi.py::run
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_hydrastream_ttt as ttt  # noqa: E402
import experiment_hydrastream_ttt_rsi as ttt_rsi  # noqa: E402
import experiment_ouro_grpo as og  # noqa: E402
import experiment_ouro_hstream_s2k as ohs  # noqa: E402
import experiment_ouro_modular_z_transformer as om  # noqa: E402
import experiment_ouro_unsloth_fast as ouf  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402
from wsi import fast_kernels as fk  # noqa: E402


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _sample_from_logits(
    logits: torch.Tensor,
    *,
    do_sample: bool,
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> torch.Tensor:
    """Return `(B, 1)` sampled or greedy next token ids."""
    if not do_sample or temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    probs = F.softmax(logits.float() / float(temperature), dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_p, sorted_i = torch.sort(probs, descending=True, dim=-1)
        cum_p = torch.cumsum(sorted_p, dim=-1)
        remove = (cum_p - sorted_p) > top_p
        sorted_p = sorted_p.masked_fill(remove, 0.0)
        sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        pick = torch.multinomial(sorted_p, 1)
        return sorted_i.gather(-1, pick)
    return torch.multinomial(probs, 1)


@torch.no_grad()
def ouro_generate_fast_kv(
    model: nn.Module,
    tok,
    prompts: list[str],
    *,
    bus: om.OuroSplitPassZTransformer | None = None,
    G: int = 1,
    max_new: int = 160,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.95,
    n_passes: int = 4,
) -> tuple[list[list[int]], list[list[int]], list[str]]:
    """Fast 4-Pass `DynamicCache` generation for `Ouro-2.6B` with optional `OuroSplitPassZTransformer` bus.

    ~6-10x faster than `model.generate(use_cache=False)` with exact Pass-0..3 KV caching and early EOS stop.
    """
    from transformers.cache_utils import DynamicCache

    dev = next(model.parameters()).device
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id

    p_ids_each = [om._encode_prompt(tok, p, max_len=192) for p in prompts]
    rep_p_ids = [ids for ids in p_ids_each for _ in range(G)]
    B = len(rep_p_ids)
    L0 = max(len(x) for x in rep_p_ids)
    input_ids = torch.full((B, L0), pad_id, dtype=torch.long, device=dev)
    attention_mask = torch.zeros((B, L0), dtype=torch.long, device=dev)
    for j, seq in enumerate(rep_p_ids):
        input_ids[j, L0 - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=dev)
        attention_mask[j, L0 - len(seq) :] = 1

    layers = model.model.layers
    norm = model.model.norm
    lm_head = model.lm_head
    embed = model.model.embed_tokens
    rotary = getattr(model.model, "rotary_emb", None)
    pass_caches = [DynamicCache() for _ in range(n_passes)]

    # Track full-sequence Pass 0 & Pass 1 post-norm states only when bus is active (tiny: B x L x d_model)
    h_p0_hist: torch.Tensor | None = None
    h_p1_hist: torch.Tensor | None = None
    cur_zc: list[torch.Tensor | None] = [None]
    hooks: list = []

    if bus is not None:
        bus.eval()
        for wi, li in enumerate(bus.write_attn_layers):
            def _mk(w_idx: int):
                def _ha(_m, _i, out):
                    zc = cur_zc[0]
                    if zc is None:
                        return out
                    h0 = out[0] if isinstance(out, tuple) else out
                    delta = bus.attn_delta(w_idx, zc[:, -h0.shape[1] :, :], h0.dtype)
                    if isinstance(out, tuple):
                        return (h0 + delta,) + out[1:]
                    return h0 + delta
                return _ha
            hooks.append(layers[li].self_attn.register_forward_hook(_mk(wi)))

    def _step(tok_ids: torch.Tensor, pos_ids: torch.Tensor, mask_2d: torch.Tensor) -> torch.Tensor:
        nonlocal h_p0_hist, h_p1_hist
        h = embed(tok_ids)
        B_cur, T_q, _ = h.shape
        T_k = mask_2d.shape[1]
        pos_emb = rotary(h, pos_ids) if rotary is not None else None

        valid_k = mask_2d[:, None, None, :].to(torch.bool)
        if T_q > 1:
            past_len = T_k - T_q
            q_i = torch.arange(past_len, T_k, device=dev)[:, None]
            k_i = torch.arange(T_k, device=dev)[None, :]
            allow = valid_k & (k_i <= q_i)[None, None, :, :]
        else:
            allow = valid_k
        causal_mask = torch.zeros((B_cur, 1, T_q, T_k), dtype=h.dtype, device=dev)
        causal_mask.masked_fill_(~allow, torch.finfo(h.dtype).min)

        z_raw: torch.Tensor | None = None
        for p in range(n_passes):
            if bus is not None and p in bus.write_passes:
                slot = bus.write_passes.index(p)
                cur_zc[0] = bus.pass_z_capped(z_raw, slot) if z_raw is not None else None
            else:
                cur_zc[0] = None

            cp = pass_caches[p]
            for blk in layers:
                kw: dict[str, Any] = {
                    "attention_mask": causal_mask,
                    "position_ids": pos_ids,
                    "past_key_value": cp,
                    "use_cache": True,
                }
                if pos_emb is not None:
                    kw["position_embeddings"] = pos_emb
                bo = blk(h, **kw)
                h = bo[0] if isinstance(bo, tuple) else bo
            h = norm(h)

            if bus is not None:
                if p == 0:
                    h_p0_hist = h if h_p0_hist is None else torch.cat([h_p0_hist, h], dim=1)
                elif p == 1:
                    h_p1_hist = h if h_p1_hist is None else torch.cat([h_p1_hist, h], dim=1)
                    kpm = mask_2d > 0
                    z_raw = bus.compute_z([h_p0_hist, h_p1_hist], key_padding_mask=kpm)

        cur_zc[0] = None
        logits_last = lm_head(h[:, -1:, :]).float()
        if bus is not None and z_raw is not None:
            logits_last = logits_last + bus.delta_logits(bus.cap_z(z_raw[:, -1:, :]), lm_head)
        return logits_last[:, 0, :]

    try:
        pos0 = (attention_mask.long().cumsum(dim=1) - 1).clamp_min(0)
        logits = _step(input_ids, pos0, attention_mask)
        next_tok = _sample_from_logits(logits, do_sample=do_sample, temperature=temperature, top_p=top_p)
        finished = (next_tok[:, 0] == eos_id) if eos_id is not None else torch.zeros(B, dtype=torch.bool, device=dev)
        gen_cols = [next_tok]
        cur_mask = torch.cat([attention_mask, torch.ones((B, 1), dtype=attention_mask.dtype, device=dev)], dim=1)
        cur_pos = pos0[:, -1:] + 1

        for _ in range(1, max_new):
            if bool(finished.all()):
                break
            logits = _step(next_tok, cur_pos, cur_mask)
            next_tok = _sample_from_logits(logits, do_sample=do_sample, temperature=temperature, top_p=top_p)
            if eos_id is not None:
                next_tok = torch.where(finished[:, None], torch.full_like(next_tok, eos_id), next_tok)
                finished = finished | (next_tok[:, 0] == eos_id)
            gen_cols.append(next_tok)
            cur_mask = torch.cat([cur_mask, torch.ones((B, 1), dtype=attention_mask.dtype, device=dev)], dim=1)
            cur_pos = cur_pos + 1
    finally:
        for hk in hooks:
            hk.remove()

    gen_ids = torch.cat(gen_cols, dim=1)
    comp_ids_list: list[list[int]] = []
    texts: list[str] = []
    for row in gen_ids:
        toks = row.tolist()
        if eos_id is not None and eos_id in toks:
            toks = toks[: toks.index(eos_id) + 1]
        elif pad_id in toks:
            toks = [t for t in toks if t != pad_id]
        if not toks:
            toks = [eos_id if eos_id is not None else 0]
        comp_ids_list.append(toks)
        txt = tok.decode(toks, skip_special_tokens=True)
        for mk in ("\nUser:", "\nHuman:", "<|im_end|>", "<|endoftext|>"):
            if mk in txt:
                txt = txt.split(mk)[0]
        texts.append(txt.strip())
    return rep_p_ids, comp_ids_list, texts


@torch.no_grad()
def eval_ouro_greedy_fast(
    model: nn.Module,
    tok,
    qs: list[str],
    golds: list[str | None],
    *,
    bus: om.OuroSplitPassZTransformer | None = None,
    max_new: int = 160,
    bs: int = 32,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    outs: list[str] = []
    ntok = 0
    for s in range(0, len(qs), bs):
        _, c_ids, txts = ouro_generate_fast_kv(model, tok, qs[s : s + bs], bus=bus, G=1, max_new=max_new, do_sample=False)
        outs.extend(txts)
        ntok += sum(len(x) for x in c_ids)
    dt = max(time.perf_counter() - t0, 1e-6)
    hits = [int(zs._extract_gsm8k_num(a) == g and g is not None) for a, g in zip(outs, golds)]
    return {
        "gsm8k_acc": round(float(np.mean(hits)), 4),
        "gsm8k_k": f"{sum(hits)}/{len(hits)}",
        "gsm8k_tok_s": round(ntok / dt, 1),
        "gen_s": round(dt, 1),
        "hits": hits,
    }


@torch.no_grad()
def eval_ouro_maj8_fast(
    model: nn.Module,
    tok,
    qs: list[str],
    golds: list[str | None],
    *,
    G: int = 8,
    max_new: int = 160,
    ppb: int = 4,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    hits: list[int] = []
    for s in range(0, len(qs), ppb):
        b_qs = qs[s : s + ppb]
        b_gs = golds[s : s + ppb]
        _, _, texts = ouro_generate_fast_kv(
            model, tok, b_qs, bus=None, G=G, max_new=max_new, do_sample=True, temperature=0.7, top_p=0.95
        )
        for gi, g_ans in enumerate(b_gs):
            grp = texts[gi * G : (gi + 1) * G]
            preds = [zs._extract_gsm8k_num(t) for t in grp]
            valid = [p for p in preds if p is not None]
            maj = Counter(valid).most_common(1)[0][0] if valid else None
            hits.append(int(maj is not None and g_ans is not None and maj == g_ans))
        print(f"  [base maj@{G} KV] {min(s + ppb, len(qs))}/{len(qs)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    dt = time.perf_counter() - t0
    return {
        "maj8_acc": round(float(np.mean(hits)), 4),
        "maj8_k": f"{sum(hits)}/{len(hits)}",
        "maj8_s": round(dt, 1),
        "hits": hits,
    }


def run_ouro_unsupervised_ttt_gen(
    model: nn.Module,
    tok,
    bus: om.OuroSplitPassZTransformer,
    stream_qs: list[str],
    stream_golds: list[str | None],
    *,
    G: int = 8,
    mu_epochs: int = 2,
    lr: float = 3e-4,
    kl_beta: float = 0.04,
    max_new: int = 160,
    ppb: int = 4,
    gen_idx: int = 1,
    min_consensus: int = 2,
    offline_gen: bool = False,
) -> dict[str, Any]:
    """Run one online or batch-offline unsupervised TTT generation on `Ouro-2.6B` (ZERO gold labels used)."""
    dev = next(model.parameters()).device
    params = list(bus.parameters())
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
    kls_all: list[float] = []

    n_total = len(stream_qs)

    def _update_group(p_sl: list[list[int]], c_sl: list[list[int]], txt_sl: list[str], g_gold: str | None) -> None:
        nonlocal active_groups, unanimous_groups, no_consensus_groups, pseudo_correct, pseudo_total
        rewards, maj_ans, cnt = ttt.compute_unsupervised_maj_rewards(txt_sl, min_consensus=min_consensus)
        agreements.append(float(cnt) / float(G))
        if maj_ans is not None:
            pseudo_total += 1
            if g_gold is not None and maj_ans == g_gold:  # diagnostic ONLY, NEVER used in training!
                pseudo_correct += 1
        else:
            no_consensus_groups += 1

        g_rew = np.array(rewards, dtype=np.float32)
        if float(g_rew.std()) < 1e-4:
            if maj_ans is not None and cnt == G:
                unanimous_groups += 1
            return

        active_groups += 1
        adv = torch.tensor((g_rew - g_rew.mean()) / (g_rew.std() + 1e-4), dtype=torch.float32, device=dev)
        inp, att, comp_mask = og._pad_rollout_group(p_sl, c_sl, tok.pad_token_id, dev)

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

    if offline_gen:
        # Phase 1: Generate ALL rollouts for this generation with frozen policy (prevents mid-batch contamination)
        all_p: list[list[int]] = []
        all_c: list[list[int]] = []
        all_t: list[str] = []
        bus.eval()
        for s in range(0, n_total, ppb):
            b_qs = stream_qs[s : s + ppb]
            tr0 = time.perf_counter()
            p_ids_list, c_ids_list, texts = ouro_generate_fast_kv(
                model, tok, b_qs, bus=bus, G=G, max_new=max_new, do_sample=True, temperature=0.7, top_p=0.95
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            rollout_s += time.perf_counter() - tr0
            all_p.extend(p_ids_list)
            all_c.extend(c_ids_list)
            all_t.extend(texts)
            print(f"  [Gen {gen_idx} rollouts] {min(s + ppb, n_total):2d}/{n_total} ({rollout_s:.1f}s)", flush=True)

        # Phase 2: Offline GRPO updates ONLY on high-consensus groups (min_consensus <= cnt < G)
        tu0 = time.perf_counter()
        bus.train()
        for gi, g_gold in enumerate(stream_golds):
            sl = slice(gi * G, (gi + 1) * G)
            _update_group(all_p[sl], all_c[sl], all_t[sl], g_gold)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        update_s = time.perf_counter() - tu0
        print(
            f"  [Gen {gen_idx} offline upd] active={active_groups}/{n_total} unan={unanimous_groups} "
            f"nocons={no_consensus_groups} agree={np.mean(agreements):.2f} | upd={update_s:.1f}s",
            flush=True,
        )
    else:
        for s in range(0, n_total, ppb):
            b_qs = stream_qs[s : s + ppb]
            b_gs = stream_golds[s : s + ppb]

            tr0 = time.perf_counter()
            bus.eval()
            p_ids_list, c_ids_list, texts = ouro_generate_fast_kv(
                model, tok, b_qs, bus=bus, G=G, max_new=max_new, do_sample=True, temperature=0.7, top_p=0.95
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            rollout_s += time.perf_counter() - tr0

            tu0 = time.perf_counter()
            bus.train()
            for gi, g_gold in enumerate(b_gs):
                sl = slice(gi * G, (gi + 1) * G)
                _update_group(p_ids_list[sl], c_ids_list[sl], texts[sl], g_gold)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            update_s += time.perf_counter() - tu0

            done_n = min(s + ppb, n_total)
            print(
                f"  [Gen {gen_idx}] {done_n:2d}/{n_total} | active={active_groups} unan={unanimous_groups} "
                f"agree={np.mean(agreements):.2f} | roll={rollout_s:.1f}s upd={update_s:.1f}s",
                flush=True,
            )

    bus.eval()
    return {
        "n_stream": n_total,
        "lr": lr,
        "kl_beta": kl_beta,
        "min_consensus": min_consensus,
        "offline_gen": offline_gen,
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
    print("[UnitTest] Verifying Ouro TTT + RSI schedule, sampling, majority rewards, and imports...", flush=True)
    sched = ttt_rsi.build_generation_schedule(3)
    assert len(sched) == 3 and sched[0]["lr"] == 3e-4 and sched[2]["kl_beta"] == 0.08
    rews, maj, cnt = ttt.compute_unsupervised_maj_rewards(
        ["#### 42", "#### 42", "#### 42", "#### 99", "bad", "#### 42", "#### 10", "#### 42"],
        min_consensus=2,
    )
    assert maj == "42" and cnt == 5 and sum(rews) == 5.0
    lg = torch.randn(4, 32)
    t_g = _sample_from_logits(lg, do_sample=False)
    t_s = _sample_from_logits(lg, do_sample=True, temperature=0.7, top_p=0.95)
    assert t_g.shape == (4, 1) and t_s.shape == (4, 1)
    bus = om.OuroSplitPassZTransformer(64, [1, 2], read_passes=(0, 1), write_passes=(2, 3), d_side=16, n_side_layers=1, n_heads=2, d_ff=32)
    assert bus.size_mb_fp16() > 0.0
    print("PASS! Ouro TTT + RSI KV unit test clean.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-2.6B")
    ap.add_argument("--out", default="/vol/editformer/results_ouro_ttt_rsi.json")
    ap.add_argument("--ckpt-dir", default="/vol/editformer/results_ouro_ttt_rsi_ckpt")
    ap.add_argument("--n-gens", type=int, default=3)
    ap.add_argument("--n-per-gen", type=int, default=24)
    ap.add_argument("--n-eval", type=int, default=60)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--mu-epochs", type=int, default=2)
    ap.add_argument("--gen-bs", type=int, default=32)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--min-consensus", type=int, default=2)
    ap.add_argument("--offline-gen", action="store_true")
    ap.add_argument("--looped-safe", action="store_true")
    ap.add_argument("--reuse-gen0", type=str, default="")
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
    print(f"Loaded frozen looped {a.model} (d={d_model}) | Fast 4-Pass KV enabled", flush=True)

    df_g_te = (
        pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset"))
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )
    n_gens = 2 if a.smoke else a.n_gens
    n_per_gen = 4 if a.smoke else a.n_per_gen
    n_eval = 8 if a.smoke else a.n_eval
    G_s = 4 if a.smoke else a.G
    max_new = 32 if a.smoke else a.max_new

    eval_offset = max(96, n_gens * n_per_gen)
    eval_qs = [str(x) for x in df_g_te["question"][eval_offset : eval_offset + n_eval]]
    eval_golds = [zs._extract_gsm8k_num(str(x)) for x in df_g_te["answer"][eval_offset : eval_offset + n_eval]]

    streams = [
        (
            [str(x) for x in df_g_te["question"][g * n_per_gen : (g + 1) * n_per_gen]],
            [zs._extract_gsm8k_num(str(x)) for x in df_g_te["answer"][g * n_per_gen : (g + 1) * n_per_gen]],
        )
        for g in range(n_gens)
    ]

    wk = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wiki_rows = [
        tok(t.strip(), add_special_tokens=False).input_ids[:192]
        for t in wk["text"]
        if len(t.strip()) > 400 and not t.strip().startswith("=")
    ][: (6 if a.smoke else 24)]

    # --- Gen 0 (Base) evaluation ---
    ck_g0 = ckpt_dir / "gen0_base.json"
    reuse_p = Path(a.reuse_gen0) if a.reuse_gen0 else None
    if ck_g0.exists() and not a.smoke:
        g0 = json.loads(ck_g0.read_text(encoding="utf-8"))
        print(f"[Gen 0 Base] loaded checkpoint: greedy={g0['held_out_greedy']['gsm8k_k']} maj8={g0['held_out_maj8']['maj8_k']}", flush=True)
    elif reuse_p is not None and reuse_p.exists() and not a.smoke:
        g0 = json.loads(reuse_p.read_text(encoding="utf-8"))
        if len(g0["gen1_transductive_greedy"]["hits"]) != len(streams[0][0]):
            g0["gen1_transductive_greedy"] = eval_ouro_greedy_fast(
                model, tok, streams[0][0], streams[0][1], bus=None, max_new=max_new, bs=a.gen_bs
            )
        _atomic_json(ck_g0, g0)
        print(
            f"[Gen 0 Base] reused exact held-out from {reuse_p}: greedy={g0['held_out_greedy']['gsm8k_k']} "
            f"maj8={g0['held_out_maj8']['maj8_k']} | transductive={g0['gen1_transductive_greedy']['gsm8k_k']}",
            flush=True,
        )
    else:
        print(f"\n=== Gen 0 Base Eval (n_eval={n_eval}, G={G_s}, 4-Pass KV) ===", flush=True)
        base_greedy = eval_ouro_greedy_fast(model, tok, eval_qs, eval_golds, bus=None, max_new=max_new, bs=a.gen_bs)
        print(f"  [base greedy] {base_greedy['gsm8k_k']} ({base_greedy['gsm8k_acc']*100:.1f}%, {base_greedy['gen_s']}s, {base_greedy['gsm8k_tok_s']} tok/s)", flush=True)
        base_maj8 = eval_ouro_maj8_fast(model, tok, eval_qs, eval_golds, G=G_s, max_new=max_new, ppb=4)
        base_trans = eval_ouro_greedy_fast(model, tok, streams[0][0], streams[0][1], bus=None, max_new=max_new, bs=a.gen_bs)
        base_wiki = ohs._eval_wiki_pass4_ppl(model, tok, None, wiki_rows, bs=8)
        g0 = {
            "held_out_greedy": base_greedy,
            "held_out_maj8": base_maj8,
            "gen1_transductive_greedy": base_trans,
            "wiki_pass4_ppl": base_wiki,
        }
        _atomic_json(ck_g0, g0)
        print(
            f"[Gen 0 Base] held_out greedy={base_greedy['gsm8k_k']} ({base_greedy['gsm8k_acc']*100:.1f}%, {base_greedy['gen_s']}s) | "
            f"maj@{G_s}={base_maj8['maj8_k']} ({base_maj8['maj8_acc']*100:.1f}%, {base_maj8['maj8_s']}s) | "
            f"transductive={base_trans['gsm8k_k']} | wiki_ppl={base_wiki}",
            flush=True,
        )

    write_layers = [15, 23, 31, 39, 45]
    torch.manual_seed(777)
    bus = om.OuroSplitPassZTransformer(
        d_model, write_layers, read_passes=(0, 1), write_passes=(2, 3),
        d_side=128, n_side_layers=2, n_heads=4, d_ff=256,
    ).to(dev)
    torch.cuda.reset_peak_memory_stats()

    if a.looped_safe:
        base_sched = [
            {"gen": 1, "lr": 8.0e-5, "kl_beta": 0.12},
            {"gen": 2, "lr": 5.0e-5, "kl_beta": 0.15},
            {"gen": 3, "lr": 3.0e-5, "kl_beta": 0.18},
        ]
        schedule = base_sched[:n_gens]
    else:
        schedule = ttt_rsi.build_generation_schedule(n_gens)
    gen_records: list[dict[str, Any]] = []
    gen_hits: dict[str, list[int]] = {
        "gen0_base": g0["held_out_greedy"]["hits"],
        "gen0_maj8": g0["held_out_maj8"]["hits"],
    }

    for cfg, (s_qs, s_gs) in zip(schedule, streams):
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

        print(f"\n=== Gen {g} Unsupervised TTT (n={len(s_qs)}, lr={cfg['lr']}, kl_beta={cfg['kl_beta']}) ===", flush=True)
        stats = run_ouro_unsupervised_ttt_gen(
            model, tok, bus, s_qs, s_gs,
            G=G_s, mu_epochs=a.mu_epochs, lr=float(cfg["lr"]), kl_beta=float(cfg["kl_beta"]),
            max_new=max_new, ppb=4, gen_idx=g,
            min_consensus=a.min_consensus, offline_gen=a.offline_gen,
        )
        torch.save(bus.state_dict(), pt_g)
        ev = eval_ouro_greedy_fast(model, tok, eval_qs, eval_golds, bus=bus, max_new=max_new, bs=a.gen_bs)
        trans_ev = eval_ouro_greedy_fast(model, tok, streams[0][0], streams[0][1], bus=bus, max_new=max_new, bs=a.gen_bs) if g == 1 else None

        gen_hits[f"gen{g}"] = ev["hits"]
        rec: dict[str, Any] = {
            "gen": g,
            "compile": stats,
            "held_out_greedy": {
                "acc": ev["gsm8k_acc"],
                "k": ev["gsm8k_k"],
                "s": ev["gen_s"],
                "tok_s": ev["gsm8k_tok_s"],
            },
            "held_out_hits": ev["hits"],
            "paired_vs_base": og._paired_bootstrap(ev["hits"], g0["held_out_greedy"]["hits"]),
            "paired_vs_base_maj8": og._paired_bootstrap(ev["hits"], g0["held_out_maj8"]["hits"]),
        }
        if trans_ev is not None:
            rec["gen1_transductive_greedy"] = {
                "acc": trans_ev["gsm8k_acc"],
                "k": trans_ev["gsm8k_k"],
                "s": trans_ev["gen_s"],
                "paired_vs_base": og._paired_bootstrap(trans_ev["hits"], g0["gen1_transductive_greedy"]["hits"]),
            }
        if g > 1:
            rec["paired_vs_prev_gen"] = og._paired_bootstrap(ev["hits"], gen_hits[f"gen{g - 1}"])
            rec["paired_vs_gen1"] = og._paired_bootstrap(ev["hits"], gen_hits["gen1"])
        _atomic_json(ck_g, rec)
        gen_records.append(rec)
        print(
            f"[Gen {g}] held_out={ev['gsm8k_k']} ({ev['gsm8k_acc']*100:.1f}%, {ev['gen_s']}s) | "
            f"vs_base={rec['paired_vs_base']['diff']*100:+.1f} pts | "
            f"pseudo_acc={stats['unsupervised_pseudo_label_acc']} ({stats['unsupervised_pseudo_label_rate']:.3f}) | "
            f"agree={stats['mean_agreement']:.3f} | active={stats['active_groups']}/{stats['n_stream']} | "
            f"unanimous={stats['unanimous_groups']} | upd={stats['compile_update_s']}s",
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
        "arch": "native_looped_48Lx4",
        "cartridge_size_mb_fp16": bus.size_mb_fp16(),
        "config": {
            "n_gens": n_gens,
            "n_per_gen": n_per_gen,
            "n_eval": n_eval,
            "G": G_s,
            "mu_epochs": a.mu_epochs,
            "max_new": max_new,
        },
        "gen0_base": {
            "held_out_greedy_acc": g0["held_out_greedy"]["gsm8k_acc"],
            "held_out_greedy_k": g0["held_out_greedy"]["gsm8k_k"],
            "held_out_greedy_s": g0["held_out_greedy"]["gen_s"],
            "held_out_maj8_acc": g0["held_out_maj8"]["maj8_acc"],
            "held_out_maj8_k": g0["held_out_maj8"]["maj8_k"],
            "held_out_maj8_s": g0["held_out_maj8"]["maj8_s"],
            "gen1_transductive_acc": g0["gen1_transductive_greedy"]["gsm8k_acc"],
            "gen1_transductive_k": g0["gen1_transductive_greedy"]["gsm8k_k"],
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
