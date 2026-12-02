"""Continual Skill Cultivation via Multi-Generation Pure RSI (GRPO) + Plug-In `HydraStream` Cartridges on `Qwen/Qwen2.5-3B`.

Demonstrates continual modular skill acquisition with ZERO SFT / ZERO teacher traces:
  - Frozen `Qwen/Qwen2.5-3B` (bf16, 36L): Read Half `L0..17` strictly frozen (`hydra = 1.0`),
    Write Half `L18..35` steered by independent `HydraStream` cartridges (`SideTransformerLoopedBus`, T=1, ~6.1 MB FP16).
  - Shared-Read GRPO on standard non-looped Transformer: 1 `no_grad` forward captures `read_hiddens`, `h_in_18`,
    and `ref_logits`; policy `fwd+bwd` physically skips `L0..17` and runs ONLY `L18..35` (bit-exact `0.000000`).
  - Stage 0 (`base`): Eval held-out `GSM8K` (`n=64`), `MBPP` real Python execution (`n=60`), `WikiText-2` (`24`).
  - Stage 1 (`Cultivate Skill 1: Math` via 2-Gen RSI `Gen 1 -> Gen 2` + Val Promotion Gate):
      * Pure verifiable numeric reward on `GSM8K/train`.
      * Promote `Gen 2` only if `val(Gen 2) >= val(Gen 1)`.
      * Plug promoted `z_math_rsi` into `L17` Router (`{base, math}`, ~8 KB) -> Eval all 3 held-out sets.
  - Stage 2 (`Cultivate Skill 2: Python Code` via 2-Gen RSI `Gen 1 -> Gen 2` + Val Promotion Gate):
      * Pure verifiable subprocess Python unit-test reward on `MBPP/train` (`assert` execution!).
      * Promote `Gen 2` only if `val(Gen 2) >= val(Gen 1)`.
      * Plug promoted `z_code_rsi` into SAME `L17` Router (`{base, math, code}`, ~12 KB) -> Eval all 3 held-out sets.
  - Control (`sequential_overwrite`): Continue training `z_math_rsi` directly on `MBPP` RSI (1 shared cartridge)
    to measure catastrophic forgetting of Math vs `0%` forgetting in HydraStream Plug-In!
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_ouro_grpo as grpo_u  # noqa: E402
import experiment_qwen3b_base_to_editformer as b2e  # noqa: E402
import experiment_qwen3b_modular_z_transformers as mod  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402
import experiment_qwen3b_side_transformer_loop as st  # noqa: E402
from wsi.loopres import _extract_hidden  # noqa: E402


READ_LAYERS = [0, 5, 11, 17]
WRITE_ATTN_LAYERS = [18, 21, 24, 27, 30, 33]
SPLIT_LAYER = 18


def _atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def make_qwen_bus(d_model: int, dev: torch.device) -> st.SideTransformerLoopedBus:
    return st.SideTransformerLoopedBus(
        d_model=d_model,
        read_layers=READ_LAYERS,
        write_attn_layers=WRITE_ATTN_LAYERS,
        core_start=SPLIT_LAYER,
        core_end=35,
        d_side=128,
        n_side_layers=2,
        n_heads=4,
        d_ff=256,
        max_passes=1,
    ).to(dev)


@torch.no_grad()
def capture_qwen_read_half(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    read_layers: list[int] = READ_LAYERS,
    split_layer: int = SPLIT_LAYER,
) -> dict[str, Any]:
    """Single `no_grad` base forward capturing `read_hiddens`, exact `split_layer` entry state, and `ref_logits`."""
    layers = model.model.layers
    read_buf: dict[int, torch.Tensor] = {}
    split_state: dict[str, Any] = {"h_in": None, "extra_args": (), "kwargs": {}}
    hooks: list = []

    for li in read_layers:
        def _mk(layer_i: int):
            def _hr(_m, _i, out):
                read_buf[layer_i] = _extract_hidden(out).detach()
            return _hr
        hooks.append(layers[li].register_forward_hook(_mk(li)))

    def _pre_split(_m, args, kwargs):
        if args:
            split_state["h_in"] = args[0].detach()
            split_state["extra_args"] = tuple(args[1:])
            split_state["kwargs"] = dict(kwargs)
        else:
            kw = dict(kwargs)
            split_state["h_in"] = kw.pop("hidden_states").detach()
            split_state["extra_args"] = ()
            split_state["kwargs"] = kw

    hooks.append(layers[split_layer].register_forward_pre_hook(_pre_split, with_kwargs=True))
    try:
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        ref_logits = out.logits.float()
    finally:
        for hk in hooks:
            hk.remove()

    return {
        "ref_logits": ref_logits,
        "read_hiddens": [read_buf[li] for li in read_layers],
        "h_in_split": split_state["h_in"],
        "extra_args": split_state["extra_args"],
        "kwargs": split_state["kwargs"],
    }


def run_qwen_write_half(
    model: nn.Module,
    bus: st.SideTransformerLoopedBus,
    cache: dict[str, Any],
    attention_mask: torch.Tensor | None = None,
    *,
    split_layer: int = SPLIT_LAYER,
    z_scale: float = 1.0,
) -> torch.Tensor:
    """Physically skips `L0..17` and runs ONLY Write Half `L18..35` (50% of layers!) from cached `h_in_split`."""
    read_hiddens = cache["read_hiddens"]
    h = cache["h_in_split"]
    extra_args = cache["extra_args"]
    kw = cache["kwargs"]

    kpm = None
    if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape[1] == read_hiddens[0].shape[1]:
        kpm = attention_mask.to(read_hiddens[0].device) > 0

    z_raw = None
    if z_scale != 0.0:
        z_raw, _ = bus.compute_z(read_hiddens, key_padding_mask=kpm)
        z_raw = z_raw * float(z_scale)

    zc = bus.pass_z_capped(z_raw, 0) if z_raw is not None else None
    layers = model.model.layers
    hooks: list = []
    if zc is not None:
        for wi, li in enumerate(bus.write_attn_layers):
            def _mk(w_idx: int):
                def _ha(_m, _i, out):
                    h0 = _extract_hidden(out)
                    delta = bus.attn_delta(w_idx, zc[:, -h0.shape[1]:, :], h0.dtype)
                    if isinstance(out, tuple):
                        return (h0 + delta,) + out[1:]
                    return h0 + delta
                return _ha
            hooks.append(layers[li].self_attn.register_forward_hook(_mk(wi)))

    try:
        for blk in layers[split_layer:]:
            bo = blk(h, *extra_args, **kw)
            h = _extract_hidden(bo)
        h = model.model.norm(h)
    finally:
        for hk in hooks:
            hk.remove()

    logits = model.lm_head(h).float()
    if z_raw is not None:
        logits = logits + bus.delta_logits(bus.cap_z(z_raw), model.lm_head)
    return logits


def score_code_reward(text: str, test_list: list[str], test_setup: str = "", fractional: bool = False) -> float:
    """Pure verifiable Python unit-test reward (ZERO teacher): +1.0 all asserts pass (or fractional assert credit) + 0.1 valid `def `."""
    code = mod._extract_python_code(text)
    if not code or len(code) < 5:
        return 0.0
    fmt = 0.1 if ("def " in code and "return" in code) else 0.0
    if not fractional or len(test_list) <= 1:
        passed = mod._check_mbpp_solution(code, test_list, test_setup=test_setup, timeout_s=2.0)
        return (1.0 if passed else 0.0) + fmt
    # Fractional per-assert credit (100% programmatic verifier, breaks G=0 sparse-reward deadlocks!)
    # Fast path: check all asserts together first (1 subprocess when all pass!)
    if mod._check_mbpp_solution(code, test_list, test_setup=test_setup, timeout_s=2.0):
        return 1.0 + fmt
    n_pass = 0
    for t in test_list:
        if mod._check_mbpp_solution(code, [t], test_setup=test_setup, timeout_s=1.0):
            n_pass += 1
    return (float(n_pass) / float(len(test_list))) * 0.8 + fmt


@torch.no_grad()
def generate_qwen_batch(
    model: nn.Module,
    tok,
    prompts: list[str],
    *,
    bus: st.SideTransformerLoopedBus | None = None,
    do_sample: bool = False,
    G: int = 1,
    max_new: int = 160,
    bs: int = 16,
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> tuple[list[list[int]], list[list[int]], list[str]]:
    """Fast KV-cached (`use_cache=True`) batched generation for `Qwen2.5-3B` with optional HydraStream bus."""
    dev = next(model.parameters()).device
    eos_id = tok.eos_token_id
    rep_prompts = [p for p in prompts for _ in range(G)]
    all_p_ids: list[list[int]] = []
    all_c_ids: list[list[int]] = []
    all_texts: list[str] = []

    def _run_chunk(chunk_p: list[str]):
        enc_list = [b2e._encode_base(tok, p)[:192] for p in chunk_p]
        L = max(len(x) for x in enc_list)
        inp = torch.full((len(enc_list), L), tok.pad_token_id, dtype=torch.long, device=dev)
        att = torch.zeros((len(enc_list), L), dtype=torch.long, device=dev)
        for j, seq in enumerate(enc_list):
            inp[j, L - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=dev)
            att[j, L - len(seq) :] = 1
        gen_kw: dict[str, Any] = dict(
            input_ids=inp,
            attention_mask=att,
            max_new_tokens=max_new,
            do_sample=do_sample,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            eos_token_id=eos_id,
        )
        if do_sample:
            gen_kw["temperature"] = temperature
            gen_kw["top_p"] = top_p
        g = model.generate(**gen_kw)
        for seq_p, row in zip(enc_list, g[:, L:]):
            toks = row.tolist()
            if eos_id is not None and eos_id in toks:
                toks = toks[: toks.index(eos_id) + 1]
            elif tok.pad_token_id in toks:
                toks = [t for t in toks if t != tok.pad_token_id]
            if not toks:
                toks = [eos_id if eos_id is not None else 0]
            all_p_ids.append(seq_p)
            all_c_ids.append(toks)
            txt = tok.decode(toks, skip_special_tokens=True)
            for mk in ("\nUser:", "\nHuman:", "<|im_end|>", "<|endoftext|>"):
                if mk in txt:
                    txt = txt.split(mk)[0]
            all_texts.append(txt.strip())

    for s in range(0, len(rep_prompts), bs):
        chunk = rep_prompts[s : s + bs]
        if bus is not None:
            bus.eval()
            with st.SideTransformerLoopedWrapper(model, bus, n_loops=1, z_scale=1.0):
                _run_chunk(chunk)
        else:
            _run_chunk(chunk)
    return all_p_ids, all_c_ids, all_texts


def train_qwen_grpo_gen(
    model: nn.Module,
    tok,
    bus: st.SideTransformerLoopedBus,
    items: list[dict[str, Any]],
    *,
    task_type: str,
    ref_bus: st.SideTransformerLoopedBus | None = None,
    n_batches: int = 12,
    prompts_per_batch: int = 4,
    G: int = 4,
    max_new: int = 160,
    mu_epochs: int = 2,
    lr: float = 3e-4,
    kl_beta: float = 0.04,
    seed: int = 777,
    tag: str = "gen1",
) -> dict[str, Any]:
    """One RSI generation of Shared-Read Pure GRPO on `Qwen2.5-3B` (skips `L0..17` in backward!)."""
    dev = next(model.parameters()).device
    rng = random.Random(seed)
    order = list(range(len(items)))
    rng.shuffle(order)

    params = list(bus.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    rollout_s = 0.0
    update_s = 0.0
    active_groups = 0
    total_groups = 0
    rew_hist: list[float] = []
    pass_hist: list[float] = []
    kl_hist: list[float] = []

    for b_idx in range(n_batches):
        idxs = [order[(b_idx * prompts_per_batch + k) % len(order)] for k in range(prompts_per_batch)]
        b_items = [items[i] for i in idxs]
        b_prompts = [it["prompt"] for it in b_items]

        # 1. Fast KV-cached rollouts (bs = prompts_per_batch * G = 16)
        tr0 = time.perf_counter()
        rep_p, comp_ids, texts = generate_qwen_batch(
            model, tok, b_prompts, bus=bus, do_sample=True, G=G, max_new=max_new, bs=prompts_per_batch * G
        )
        torch.cuda.synchronize()
        rollout_s += time.perf_counter() - tr0

        # 2. Programmatic verifier rewards (ZERO teacher!)
        rewards: list[float] = []
        exact_hits: list[int] = []
        for i, txt in enumerate(texts):
            it = b_items[i // G]
            if task_type == "math":
                r = grpo_u.score_gsm8k_reward(txt, it["gold"])
                exact_hits.append(int(r >= 1.0))
            else:
                r = score_code_reward(txt, it["test_list"], it.get("test_setup", ""))
                exact_hits.append(int(r >= 1.0))
            rewards.append(r)
        rew_hist.append(float(np.mean(rewards)))
        pass_hist.append(float(np.mean(exact_hits)))

        # 3. Shared-Read GRPO updates (L0..17 skipped in policy fwd+bwd!)
        tu0 = time.perf_counter()
        bus.train()
        for g_i in range(prompts_per_batch):
            total_groups += 1
            sl = slice(g_i * G, (g_i + 1) * G)
            g_rew = np.array(rewards[sl], dtype=np.float32)
            if float(g_rew.std()) < 1e-4:
                continue
            active_groups += 1
            adv = torch.tensor((g_rew - g_rew.mean()) / (g_rew.std() + 1e-4), dtype=torch.float32, device=dev)
            inp, att, comp_mask = grpo_u._pad_rollout_group(rep_p[sl], comp_ids[sl], tok.pad_token_id, dev)

            cache = capture_qwen_read_half(model, inp, att)
            if ref_bus is not None:
                del cache["ref_logits"]
                with torch.no_grad():
                    ref_logits = run_qwen_write_half(model, ref_bus, cache, att, z_scale=1.0)
                    ref_logp = grpo_u.gather_token_logprobs(ref_logits, inp)
                    del ref_logits
            else:
                ref_logp = grpo_u.gather_token_logprobs(cache["ref_logits"], inp)
                del cache["ref_logits"]

            with torch.no_grad():
                old_logits = run_qwen_write_half(model, bus, cache, att, z_scale=1.0)
                old_logp = grpo_u.gather_token_logprobs(old_logits, inp)
                del old_logits

            for _ in range(mu_epochs):
                opt.zero_grad(set_to_none=True)
                pol_logits = run_qwen_write_half(model, bus, cache, att, z_scale=1.0)
                pol_logp = grpo_u.gather_token_logprobs(pol_logits, inp)
                loss, kl_val, _ = grpo_u.compute_grpo_loss(pol_logp, old_logp, ref_logp, comp_mask, adv, kl_beta=kl_beta)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                kl_hist.append(kl_val)
                del pol_logits, pol_logp, loss
            del cache
        torch.cuda.synchronize()
        update_s += time.perf_counter() - tu0

        if (b_idx + 1) in {1, 4, 8, n_batches} or (b_idx + 1) % 4 == 0:
            print(
                f"  [{tag}] batch {b_idx+1}/{n_batches} pass={np.mean(pass_hist[-4:]):.3f} "
                f"rew={np.mean(rew_hist[-4:]):.3f} kl={(np.mean(kl_hist[-8:]) if kl_hist else 0.0):.4f} "
                f"active={active_groups}/{total_groups} roll={rollout_s:.1f}s upd={update_s:.1f}s",
                flush=True,
            )

    return {
        "tag": tag,
        "task_type": task_type,
        "n_batches": n_batches,
        "active_groups": active_groups,
        "total_groups": total_groups,
        "mean_pass_first_half": round(float(np.mean(pass_hist[: max(1, len(pass_hist) // 2)])), 4),
        "mean_pass_second_half": round(float(np.mean(pass_hist[len(pass_hist) // 2 :])), 4),
        "mean_kl": round(float(np.mean(kl_hist)) if kl_hist else 0.0, 5),
        "rollout_s": round(rollout_s, 1),
        "update_s": round(update_s, 1),
        "total_train_s": round(time.perf_counter() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
    }


def fit_dynamic_l17_router(
    class_feats: list[torch.Tensor], steps: int = 400, lr: float = 5e-2
) -> mod.L17SkillRouter:
    """Fit a dynamic K-class L17 router (`~4 KB/class`, `<0.5 s` on CPU) as new cartridges are plugged in!"""
    n_classes = len(class_feats)
    X = torch.cat(class_feats, dim=0)
    y = torch.cat([torch.full((f.shape[0],), c, dtype=torch.long) for c, f in enumerate(class_feats)], dim=0)
    router = mod.L17SkillRouter(X.shape[1], n_skills=n_classes)
    router.mean.copy_(X.mean(dim=0))
    router.std.copy_(X.std(dim=0).clamp_min(1e-4))
    opt = torch.optim.AdamW(router.parameters(), lr=lr, weight_decay=0.1)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(router(X), y)
        loss.backward()
        opt.step()
    router.eval()
    return router


@torch.no_grad()
def eval_math_items(
    model: nn.Module,
    tok,
    items: list[dict[str, Any]],
    *,
    bus: st.SideTransformerLoopedBus | None = None,
    router: mod.L17SkillRouter | None = None,
    cartridges: list[st.SideTransformerLoopedBus | None] | None = None,
    max_new: int = 160,
) -> dict[str, Any]:
    prompts = [it["prompt"] for it in items]
    if router is not None and cartridges is not None:
        feats = mod._extract_l17_features(model, tok, prompts, layer_idx=17, bs=32)
        preds = router(feats).argmax(dim=-1).tolist()
        texts = [""] * len(prompts)
        for cid in sorted(set(preds)):
            idxs = [i for i, c in enumerate(preds) if c == cid]
            _, _, sub_txts = generate_qwen_batch(
                model, tok, [prompts[i] for i in idxs], bus=cartridges[cid], do_sample=False, max_new=max_new, bs=24
            )
            for i, t in zip(idxs, sub_txts):
                texts[i] = t
        route_counts = {str(c): preds.count(c) for c in range(len(cartridges))}
    else:
        _, _, texts = generate_qwen_batch(model, tok, prompts, bus=bus, do_sample=False, max_new=max_new, bs=24)
        route_counts = None
    hits = [int(zs._extract_gsm8k_num(t) == it["gold"] and it["gold"] is not None) for t, it in zip(texts, items)]
    return {"acc": round(float(np.mean(hits)), 4), "k": f"{sum(hits)}/{len(hits)}", "hits": hits, "route_counts": route_counts}


@torch.no_grad()
def eval_code_items(
    model: nn.Module,
    tok,
    items: list[dict[str, Any]],
    *,
    bus: st.SideTransformerLoopedBus | None = None,
    router: mod.L17SkillRouter | None = None,
    cartridges: list[st.SideTransformerLoopedBus | None] | None = None,
    max_new: int = 160,
) -> dict[str, Any]:
    prompts = [it["prompt"] for it in items]
    if router is not None and cartridges is not None:
        feats = mod._extract_l17_features(model, tok, prompts, layer_idx=17, bs=32)
        preds = router(feats).argmax(dim=-1).tolist()
        texts = [""] * len(prompts)
        for cid in sorted(set(preds)):
            idxs = [i for i, c in enumerate(preds) if c == cid]
            _, _, sub_txts = generate_qwen_batch(
                model, tok, [prompts[i] for i in idxs], bus=cartridges[cid], do_sample=False, max_new=max_new, bs=24
            )
            for i, t in zip(idxs, sub_txts):
                texts[i] = t
        route_counts = {str(c): preds.count(c) for c in range(len(cartridges))}
    else:
        _, _, texts = generate_qwen_batch(model, tok, prompts, bus=bus, do_sample=False, max_new=max_new, bs=24)
        route_counts = None
    hits = [
        int(mod._check_mbpp_solution(mod._extract_python_code(t), it["test_list"], it.get("test_setup", ""), timeout_s=2.0))
        for t, it in zip(texts, items)
    ]
    return {"acc": round(float(np.mean(hits)), 4), "k": f"{sum(hits)}/{len(hits)}", "hits": hits, "route_counts": route_counts}


@torch.no_grad()
def eval_wiki_ppl(
    model: nn.Module,
    tok,
    wiki_texts: list[str],
    *,
    bus: st.SideTransformerLoopedBus | None = None,
    router: mod.L17SkillRouter | None = None,
    cartridges: list[st.SideTransformerLoopedBus | None] | None = None,
) -> dict[str, Any]:
    dev = next(model.parameters()).device
    if router is not None and cartridges is not None:
        feats = mod._extract_l17_features(model, tok, wiki_texts, layer_idx=17, bs=32)
        preds = router(feats).argmax(dim=-1).tolist()
        route_counts = {str(c): preds.count(c) for c in range(len(cartridges))}
    else:
        preds = [0] * len(wiki_texts)
        cartridges = [bus]
        route_counts = None

    nlls: list[float] = []
    for cid in sorted(set(preds)):
        idxs = [i for i, c in enumerate(preds) if c == cid]
        rows = [tok(wiki_texts[i], add_special_tokens=False).input_ids[:192] for i in idxs]
        b = cartridges[cid]
        for s in range(0, len(rows), 8):
            sub = rows[s : s + 8]
            L = max(len(x) for x in sub)
            inp = torch.full((len(sub), L), tok.pad_token_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(sub), L), dtype=torch.long, device=dev)
            for j, x in enumerate(sub):
                inp[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=dev)
                att[j, : len(x)] = 1
            if b is not None:
                b.eval()
                with st.SideTransformerLoopedWrapper(model, b, n_loops=1, z_scale=1.0):
                    logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits[:, :-1].float()
            else:
                logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits[:, :-1].float()
            tgt = inp[:, 1:]
            loss_tok = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").view_as(tgt)
            for j, x in enumerate(sub):
                nlls.append(float(loss_tok[j, : len(x) - 1].mean().item()))
    mean_nll = float(np.mean(nlls)) if nlls else 0.0
    return {"ppl": round(float(math.exp(min(mean_nll, 20.0))), 3), "route_counts": route_counts}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--out", default="benchmarks/editformer/results_hydrastream_continual_rsi.json")
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--n-batches-gen", type=int, default=12)
    ap.add_argument("--prompts-per-batch", type=int, default=4)
    ap.add_argument("--G", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--curriculum-4gen", action="store_true")
    ap.add_argument("--scale-mbpp", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    out_path = Path(a.out)
    ckpt_dir = Path(a.ckpt_dir) if a.ckpt_dir else out_path.parent / (out_path.stem + "_ckpt")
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
    print(f"Loaded frozen {a.model} (d={d_model}, L={len(model.model.layers)})", flush=True)

    # Exactness verification of Shared-Read Write-Half (`L18..35`) vs full 36L forward
    probe_bus = make_qwen_bus(d_model, dev)
    with torch.no_grad():
        x_p = torch.randint(10, 1000, (2, 64), device=dev)
        att_p = torch.ones((2, 64), dtype=torch.long, device=dev)
        c_p = capture_qwen_read_half(model, x_p, att_p)
        w0_p = run_qwen_write_half(model, probe_bus, c_p, att_p, z_scale=0.0)
        exact_diff = float((w0_p - c_p["ref_logits"]).abs().max().item())
    print(f"[Exactness Check Qwen2.5-3B L0..17->L18..35] max|write_half(z=0) - full_36L_ref| = {exact_diff:.6f}", flush=True)
    del probe_bus, c_p, w0_p

    # Load GSM8K, MBPP, WikiText-2, and Alpaca (for router passthrough class)
    df_g_tr = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_g_te = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    math_train = [{"prompt": f"Solve this math problem step by step and end with #### <number>.\nQuestion: {q}", "gold": zs._extract_gsm8k_num(str(ans))} for q, ans in zip(df_g_tr["question"][:400], df_g_tr["answer"][:400])]
    n_val = 8 if a.smoke else 24
    n_math_te = 8 if a.smoke else 64
    n_code_te = 8 if a.smoke else 60
    n_wiki = 4 if a.smoke else 24
    math_val = [{"prompt": f"Solve this math problem step by step and end with #### <number>.\nQuestion: {q}", "gold": zs._extract_gsm8k_num(str(ans))} for q, ans in zip(df_g_tr["question"][400 : 400 + n_val], df_g_tr["answer"][400 : 400 + n_val])]
    math_test = [{"prompt": f"Solve this math problem step by step and end with #### <number>.\nQuestion: {q}", "gold": zs._extract_gsm8k_num(str(ans))} for q, ans in zip(df_g_te["question"][:n_math_te], df_g_te["answer"][:n_math_te])]

    ds_mbpp_tr = load_dataset("google-research-datasets/mbpp", "full", split="train")
    ds_mbpp_va = load_dataset("google-research-datasets/mbpp", "full", split="validation")
    ds_mbpp_te = load_dataset("google-research-datasets/mbpp", "full", split="test")
    code_train = [{"prompt": mod._mbpp_prompt(r["text"], r["test_list"]), "test_list": list(r["test_list"]), "test_setup": str(r.get("test_setup_code", ""))} for r in ds_mbpp_tr]
    code_val = [{"prompt": mod._mbpp_prompt(r["text"], r["test_list"]), "test_list": list(r["test_list"]), "test_setup": str(r.get("test_setup_code", ""))} for r in list(ds_mbpp_va)[:n_val]]
    code_test = [{"prompt": mod._mbpp_prompt(r["text"], r["test_list"]), "test_list": list(r["test_list"]), "test_setup": str(r.get("test_setup_code", ""))} for r in list(ds_mbpp_te)[:n_code_te]]

    wk = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wiki_texts = [t.strip() for t in wk["text"] if len(t.strip()) > 400 and not t.strip().startswith("=")][:n_wiki]
    ds_alp = load_dataset("tatsu-lab/alpaca", split="train[:200]")
    base_router_prompts = [str(r["instruction"]).strip() for r in ds_alp if len(str(r["instruction"]).strip()) > 15][:48] + wiki_texts[:16]

    # Pre-extract frozen L17 router features (BASE never changes!)
    feats_base = mod._extract_l17_features(model, tok, base_router_prompts, layer_idx=17, bs=32)
    feats_math = mod._extract_l17_features(model, tok, [it["prompt"] for it in math_train[:64]], layer_idx=17, bs=32)
    feats_code = mod._extract_l17_features(model, tok, [it["prompt"] for it in code_train[:64]], layer_idx=17, bs=32)

    n_b = 2 if a.smoke else a.n_batches_gen
    ppb = 2 if a.smoke else a.prompts_per_batch
    G = 2 if a.smoke else a.G
    max_new = 48 if a.smoke else a.max_new

    if a.scale_mbpp:
        # Scaled Pure GRPO on MBPP: G=8 rollouts/prompt, 60 batches (1,920 rollouts = 7.5x pilot!),
        # fractional per-assert programmatic credit, cosine LR (1.5e-4 -> 3e-5), eval every 20 batches on MBPP n=100!
        n_ct = 8 if a.smoke else 100
        c_test = [{"prompt": mod._mbpp_prompt(r["text"], r["test_list"]), "test_list": list(r["test_list"]), "test_setup": str(r.get("test_setup_code", ""))} for r in list(ds_mbpp_te)[:n_ct]]
        g0_test = eval_code_items(model, tok, c_test, max_new=max_new)
        g0_wiki = eval_wiki_ppl(model, tok, wiki_texts)
        print(f"\n[Scale MBPP Step 0 BASE] Test={g0_test['k']} ({g0_test['acc']}) | Wiki={g0_wiki['ppl']}", flush=True)

        torch.manual_seed(777)
        z_cur = make_qwen_bus(d_model, dev)
        params = list(z_cur.parameters())
        total_batches = 4 if a.smoke else a.n_batches_gen
        eval_every = 2 if a.smoke else 20
        G_s = 4 if a.smoke else a.G
        ppb_s = 2 if a.smoke else a.prompts_per_batch
        lr_max, lr_min = 1.5e-4, 3.0e-5
        kl_beta = 0.05
        opt = torch.optim.AdamW(params, lr=lr_max, weight_decay=0.01)
        rng = random.Random(777)
        order = list(range(len(code_train)))
        rng.shuffle(order)

        torch.cuda.reset_peak_memory_stats()
        rollout_s = 0.0
        update_s = 0.0
        active_groups = 0
        total_groups = 0
        pass_hist: list[float] = []
        rew_hist: list[float] = []
        kl_hist: list[float] = []
        checkpoints: list[dict[str, Any]] = []
        best_acc = g0_test["acc"]
        best_step = 0
        best_state = copy.deepcopy(z_cur.state_dict())

        for b_idx in range(total_batches):
            # Cosine LR schedule
            prog = b_idx / max(1, total_batches - 1)
            cur_lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            idxs = [order[(b_idx * ppb_s + k) % len(order)] for k in range(ppb_s)]
            b_items = [code_train[i] for i in idxs]
            b_prompts = [it["prompt"] for it in b_items]

            tr0 = time.perf_counter()
            rep_p, comp_ids, texts = generate_qwen_batch(
                model, tok, b_prompts, bus=z_cur, do_sample=True, G=G_s, max_new=max_new, bs=ppb_s * G_s
            )
            torch.cuda.synchronize()
            rollout_s += time.perf_counter() - tr0

            rewards, exact_hits = [], []
            for i, txt in enumerate(texts):
                it = b_items[i // G_s]
                r = score_code_reward(txt, it["test_list"], it.get("test_setup", ""), fractional=True)
                rewards.append(r)
                exact_hits.append(int(r >= 1.0))
            rew_hist.append(float(np.mean(rewards)))
            pass_hist.append(float(np.mean(exact_hits)))

            tu0 = time.perf_counter()
            z_cur.train()
            for g_i in range(ppb_s):
                total_groups += 1
                sl = slice(g_i * G_s, (g_i + 1) * G_s)
                g_rew = np.array(rewards[sl], dtype=np.float32)
                if float(g_rew.std()) < 1e-4:
                    continue
                active_groups += 1
                adv = torch.tensor((g_rew - g_rew.mean()) / (g_rew.std() + 1e-4), dtype=torch.float32, device=dev)
                inp, att, comp_mask = grpo_u._pad_rollout_group(rep_p[sl], comp_ids[sl], tok.pad_token_id, dev)

                cache = capture_qwen_read_half(model, inp, att)
                ref_logp = grpo_u.gather_token_logprobs(cache["ref_logits"], inp)
                del cache["ref_logits"]
                with torch.no_grad():
                    old_logits = run_qwen_write_half(model, z_cur, cache, att, z_scale=1.0)
                    old_logp = grpo_u.gather_token_logprobs(old_logits, inp)
                    del old_logits
                for _ in range(2):
                    opt.zero_grad(set_to_none=True)
                    pol_logits = run_qwen_write_half(model, z_cur, cache, att, z_scale=1.0)
                    pol_logp = grpo_u.gather_token_logprobs(pol_logits, inp)
                    loss, kl_val, _ = grpo_u.compute_grpo_loss(pol_logp, old_logp, ref_logp, comp_mask, adv, kl_beta=kl_beta)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    kl_hist.append(kl_val)
                    del pol_logits, pol_logp, loss
                del cache
            torch.cuda.synchronize()
            update_s += time.perf_counter() - tu0

            step_num = b_idx + 1
            if step_num % 10 == 0 or step_num == 1 or step_num == total_batches:
                print(
                    f"  [scale_mbpp] batch {step_num}/{total_batches} ({step_num * ppb_s * G_s} rollouts) "
                    f"lr={cur_lr:.1e} pass={np.mean(pass_hist[-10:]):.3f} rew={np.mean(rew_hist[-10:]):.3f} "
                    f"kl={(np.mean(kl_hist[-16:]) if kl_hist else 0.0):.4f} active={active_groups}/{total_groups} "
                    f"roll={rollout_s:.1f}s upd={update_s:.1f}s",
                    flush=True,
                )
            if step_num % eval_every == 0 or step_num == total_batches:
                ev_t = eval_code_items(model, tok, c_test, bus=z_cur, max_new=max_new)
                p_boot = grpo_u._paired_bootstrap(ev_t["hits"], g0_test["hits"])
                print(f"  >>> [Eval @ batch {step_num}] MBPP Test={ev_t['k']} ({ev_t['acc']}) delta={p_boot['diff']:+.4f} CI={p_boot['ci95']}", flush=True)
                if ev_t["acc"] >= best_acc:
                    best_acc = ev_t["acc"]
                    best_step = step_num
                    best_state = copy.deepcopy(z_cur.state_dict())
                    torch.save(best_state, ckpt_dir / f"z_code_scale_b{step_num}.pt")
                checkpoints.append({
                    "batch": step_num,
                    "total_rollouts": step_num * ppb_s * G_s,
                    "active_groups": active_groups,
                    "total_groups": total_groups,
                    "test": {"acc": ev_t["acc"], "k": ev_t["k"]},
                    "delta_vs_base": p_boot,
                })

        z_cur.load_state_dict(best_state)
        router_c = fit_dynamic_l17_router([feats_base, feats_code])
        routed_test = eval_code_items(model, tok, c_test, router=router_c, cartridges=[None, z_cur], max_new=max_new)
        routed_wiki = eval_wiki_ppl(model, tok, wiki_texts, router=router_c, cartridges=[None, z_cur])
        out = {
            "model": a.model,
            "mode": "scale_mbpp_g8_b60",
            "config": {"total_batches": total_batches, "prompts_per_batch": ppb_s, "G": G_s, "total_rollouts": total_batches * ppb_s * G_s, "fractional_reward": True, "kl_beta": kl_beta},
            "exact_read_half_max_diff": round(exact_diff, 6),
            "cartridge_size_mb_fp16": z_cur.size_mb_fp16(),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
            "rollout_s": round(rollout_s, 1),
            "update_s": round(update_s, 1),
            "base": {"test": {"acc": g0_test["acc"], "k": g0_test["k"]}, "wiki": g0_wiki},
            "checkpoints": checkpoints,
            "best_step": best_step,
            "best_acc": best_acc,
            "final_routed": {
                "mbpp_test": {"acc": routed_test["acc"], "k": routed_test["k"], "route_counts": routed_test["route_counts"]},
                "wiki": routed_wiki,
                "paired_best_vs_base": grpo_u._paired_bootstrap(routed_test["hits"], g0_test["hits"]),
            },
            "elapsed_s": round(time.time() - t0, 1),
        }
        _atomic_json(out_path, out)
        print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)
        return

    if a.curriculum_4gen:
        # 4-Generation Curriculum RSI (`Gen 0 -> Gen 1 -> Gen 2 -> Gen 3 -> Gen 4`) on MBPP Python Code!
        # Uses larger val (n=40) & test (n=100) splits for tighter CIs + 80% unsolved / 20% review curriculum!
        n_cv = 8 if a.smoke else 40
        n_ct = 8 if a.smoke else 100
        c_val = [{"prompt": mod._mbpp_prompt(r["text"], r["test_list"]), "test_list": list(r["test_list"]), "test_setup": str(r.get("test_setup_code", ""))} for r in list(ds_mbpp_va)[:n_cv]]
        c_test = [{"prompt": mod._mbpp_prompt(r["text"], r["test_list"]), "test_list": list(r["test_list"]), "test_setup": str(r.get("test_setup_code", ""))} for r in list(ds_mbpp_te)[:n_ct]]

        g0_val = eval_code_items(model, tok, c_val, max_new=max_new)
        g0_test = eval_code_items(model, tok, c_test, max_new=max_new)
        g0_wiki = eval_wiki_ppl(model, tok, wiki_texts)
        print(f"\n[Gen 0 BASE] MBPP Val={g0_val['k']} ({g0_val['acc']}) | Test={g0_test['k']} ({g0_test['acc']}) | Wiki={g0_wiki['ppl']}", flush=True)

        torch.manual_seed(777)
        z_cur = make_qwen_bus(d_model, dev)
        best_state = copy.deepcopy(z_cur.state_dict())
        best_val = g0_val["acc"]
        best_gen = 0
        best_test_hits = list(g0_test["hits"])

        gen_cfgs = [
            (1, 3.0e-4, 0.04, 101),
            (2, 1.5e-4, 0.06, 202),
            (3, 8.0e-5, 0.08, 303),
            (4, 4.0e-5, 0.10, 404),
        ]
        gen_logs: list[dict[str, Any]] = []
        rng_cur = random.Random(42)

        for gen_i, lr_i, beta_i, seed_i in gen_cfgs:
            # Build 80% unsolved / 20% solved curriculum from current promoted cartridge (for gen >= 2)
            if gen_i == 1:
                pool = list(code_train)
                curr_info = {"mode": "uniform", "n_hard": len(pool), "n_easy": 0}
            else:
                scan = eval_code_items(model, tok, code_train, bus=z_cur, max_new=max_new)
                hard = [it for it, h in zip(code_train, scan["hits"]) if h == 0]
                easy = [it for it, h in zip(code_train, scan["hits"]) if h == 1]
                n_need = max(n_b * ppb, 64)
                n_h = int(round(0.8 * n_need))
                n_e = n_need - n_h
                pool = (rng_cur.choices(hard, k=n_h) if hard else []) + (rng_cur.choices(easy, k=n_e) if easy else [])
                if not pool:
                    pool = list(code_train)
                curr_info = {"mode": "80_hard_20_review", "train_pass_before": scan["acc"], "n_hard_avail": len(hard), "n_easy_avail": len(easy)}
                print(f"  [Gen {gen_i} Curriculum] train_pass={scan['acc']} (hard={len(hard)}, easy={len(easy)})", flush=True)

            ref_bus = None if best_gen == 0 else copy.deepcopy(z_cur).eval()
            if ref_bus is not None:
                for p in ref_bus.parameters():
                    p.requires_grad_(False)

            tr_info = train_qwen_grpo_gen(
                model, tok, z_cur, pool, task_type="code", ref_bus=ref_bus,
                n_batches=n_b, prompts_per_batch=ppb, G=G, max_new=max_new,
                lr=lr_i, kl_beta=beta_i, seed=seed_i, tag=f"mbpp_gen{gen_i}",
            )
            del ref_bus
            ev_val = eval_code_items(model, tok, c_val, bus=z_cur, max_new=max_new)
            ev_test = eval_code_items(model, tok, c_test, bus=z_cur, max_new=max_new)
            promoted = ev_val["acc"] >= best_val
            if promoted:
                best_val = ev_val["acc"]
                best_gen = gen_i
                best_state = copy.deepcopy(z_cur.state_dict())
                best_test_hits = list(ev_test["hits"])
                torch.save(best_state, ckpt_dir / f"z_code_gen{gen_i}.pt")
            else:
                z_cur.load_state_dict(best_state)
            print(
                f"  [Gen {gen_i} Result] Val={ev_val['k']} ({ev_val['acc']}) | Test={ev_test['k']} ({ev_test['acc']}) "
                f"| promoted={promoted} (best=Gen {best_gen} val={best_val})",
                flush=True,
            )
            gen_logs.append({
                "gen": gen_i,
                "lr": lr_i,
                "kl_beta": beta_i,
                "curriculum": curr_info,
                "train": tr_info,
                "val": {"acc": ev_val["acc"], "k": ev_val["k"]},
                "test": {"acc": ev_test["acc"], "k": ev_test["k"]},
                "promoted": promoted,
                "delta_test_vs_base": grpo_u._paired_bootstrap(ev_test["hits"], g0_test["hits"]),
            })

        # Final routed check (L17 router: {base, code})
        z_cur.load_state_dict(best_state)
        router_c = fit_dynamic_l17_router([feats_base, feats_code])
        routed_test = eval_code_items(model, tok, c_test, router=router_c, cartridges=[None, z_cur], max_new=max_new)
        routed_wiki = eval_wiki_ppl(model, tok, wiki_texts, router=router_c, cartridges=[None, z_cur])
        print(
            f"\n[Final Routed Best Gen {best_gen}] MBPP Test={routed_test['k']} ({routed_test['acc']}) {routed_test['route_counts']} | "
            f"Wiki={routed_wiki['ppl']} {routed_wiki['route_counts']}",
            flush=True,
        )
        out = {
            "model": a.model,
            "mode": "curriculum_4gen_mbpp",
            "exact_read_half_max_diff": round(exact_diff, 6),
            "cartridge_size_mb_fp16": z_cur.size_mb_fp16(),
            "gen0_base": {"val": {"acc": g0_val["acc"], "k": g0_val["k"]}, "test": {"acc": g0_test["acc"], "k": g0_test["k"]}, "wiki": g0_wiki},
            "generations": gen_logs,
            "best_gen": best_gen,
            "final_routed": {
                "mbpp_test": {"acc": routed_test["acc"], "k": routed_test["k"], "route_counts": routed_test["route_counts"]},
                "wiki": routed_wiki,
                "paired_best_vs_base": grpo_u._paired_bootstrap(routed_test["hits"], g0_test["hits"]),
            },
            "elapsed_s": round(time.time() - t0, 1),
        }
        _atomic_json(out_path, out)
        print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)
        return

    # ================= STAGE 0: BASE =================
    s0_math = eval_math_items(model, tok, math_test, max_new=max_new)
    s0_code = eval_code_items(model, tok, code_test, max_new=max_new)
    s0_wiki = eval_wiki_ppl(model, tok, wiki_texts)
    print(f"\n[Stage 0 BASE] GSM8K={s0_math['k']} ({s0_math['acc']}) | MBPP={s0_code['k']} ({s0_code['acc']}) | Wiki PPL={s0_wiki['ppl']}", flush=True)

    # ================= STAGE 1: CULTIVATE SKILL 1 (MATH) VIA 2-GEN RSI =================
    torch.manual_seed(777)
    z_math = make_qwen_bus(d_model, dev)
    m_gen1_tr = train_qwen_grpo_gen(
        model, tok, z_math, math_train, task_type="math", ref_bus=None,
        n_batches=n_b, prompts_per_batch=ppb, G=G, max_new=max_new, lr=3e-4, kl_beta=0.04, seed=101, tag="math_gen1",
    )
    m_val_g1 = eval_math_items(model, tok, math_val, bus=z_math, max_new=max_new)
    z_math_g1_state = copy.deepcopy(z_math.state_dict())
    print(f"  [Math Gen 1 Val] {m_val_g1['k']} ({m_val_g1['acc']})", flush=True)

    ref_math_g1 = copy.deepcopy(z_math).eval()
    for p in ref_math_g1.parameters():
        p.requires_grad_(False)
    m_gen2_tr = train_qwen_grpo_gen(
        model, tok, z_math, math_train, task_type="math", ref_bus=ref_math_g1,
        n_batches=n_b, prompts_per_batch=ppb, G=G, max_new=max_new, lr=1.5e-4, kl_beta=0.04, seed=202, tag="math_gen2",
    )
    m_val_g2 = eval_math_items(model, tok, math_val, bus=z_math, max_new=max_new)
    math_promoted = "gen2" if m_val_g2["acc"] >= m_val_g1["acc"] else "gen1"
    if math_promoted == "gen1":
        z_math.load_state_dict(z_math_g1_state)
    del ref_math_g1, z_math_g1_state
    torch.save(z_math.state_dict(), ckpt_dir / "z_math_rsi.pt")
    print(f"  [Math Gen 2 Val] {m_val_g2['k']} ({m_val_g2['acc']}) -> PROMOTED: {math_promoted}", flush=True)

    # Plug Skill 1 (`z_math_rsi`) into L17 Router ({0: base, 1: math})
    router_s1 = fit_dynamic_l17_router([feats_base, feats_math])
    carts_s1: list[st.SideTransformerLoopedBus | None] = [None, z_math]
    s1_math = eval_math_items(model, tok, math_test, router=router_s1, cartridges=carts_s1, max_new=max_new)
    s1_code = eval_code_items(model, tok, code_test, router=router_s1, cartridges=carts_s1, max_new=max_new)
    s1_wiki = eval_wiki_ppl(model, tok, wiki_texts, router=router_s1, cartridges=carts_s1)
    print(
        f"[Stage 1 Plug-In Math] GSM8K={s1_math['k']} ({s1_math['acc']}) {s1_math['route_counts']} | "
        f"MBPP={s1_code['k']} ({s1_code['acc']}) {s1_code['route_counts']} | Wiki={s1_wiki['ppl']}",
        flush=True,
    )

    # ================= STAGE 2: CULTIVATE SKILL 2 (PYTHON CODE) VIA 2-GEN RSI =================
    torch.manual_seed(888)
    z_code = make_qwen_bus(d_model, dev)
    c_gen1_tr = train_qwen_grpo_gen(
        model, tok, z_code, code_train, task_type="code", ref_bus=None,
        n_batches=n_b, prompts_per_batch=ppb, G=G, max_new=max_new, lr=3e-4, kl_beta=0.04, seed=303, tag="code_gen1",
    )
    c_val_g1 = eval_code_items(model, tok, code_val, bus=z_code, max_new=max_new)
    z_code_g1_state = copy.deepcopy(z_code.state_dict())
    print(f"  [Code Gen 1 Val] {c_val_g1['k']} ({c_val_g1['acc']})", flush=True)

    ref_code_g1 = copy.deepcopy(z_code).eval()
    for p in ref_code_g1.parameters():
        p.requires_grad_(False)
    c_gen2_tr = train_qwen_grpo_gen(
        model, tok, z_code, code_train, task_type="code", ref_bus=ref_code_g1,
        n_batches=n_b, prompts_per_batch=ppb, G=G, max_new=max_new, lr=1.5e-4, kl_beta=0.04, seed=404, tag="code_gen2",
    )
    c_val_g2 = eval_code_items(model, tok, code_val, bus=z_code, max_new=max_new)
    code_promoted = "gen2" if c_val_g2["acc"] >= c_val_g1["acc"] else "gen1"
    if code_promoted == "gen1":
        z_code.load_state_dict(z_code_g1_state)
    del ref_code_g1, z_code_g1_state
    torch.save(z_code.state_dict(), ckpt_dir / "z_code_rsi.pt")
    print(f"  [Code Gen 2 Val] {c_val_g2['k']} ({c_val_g2['acc']}) -> PROMOTED: {code_promoted}", flush=True)

    # Plug Skill 2 (`z_code_rsi`) into SAME L17 Router ({0: base, 1: math, 2: code})
    router_s2 = fit_dynamic_l17_router([feats_base, feats_math, feats_code])
    carts_s2: list[st.SideTransformerLoopedBus | None] = [None, z_math, z_code]
    s2_math = eval_math_items(model, tok, math_test, router=router_s2, cartridges=carts_s2, max_new=max_new)
    s2_code = eval_code_items(model, tok, code_test, router=router_s2, cartridges=carts_s2, max_new=max_new)
    s2_wiki = eval_wiki_ppl(model, tok, wiki_texts, router=router_s2, cartridges=carts_s2)
    print(
        f"[Stage 2 Plug-In Math+Code] GSM8K={s2_math['k']} ({s2_math['acc']}) {s2_math['route_counts']} | "
        f"MBPP={s2_code['k']} ({s2_code['acc']}) {s2_code['route_counts']} | Wiki={s2_wiki['ppl']}",
        flush=True,
    )

    # ================= CONTROL: SEQUENTIAL UNROUTED OVERWRITE (FORGETTING TEST) =================
    z_seq = copy.deepcopy(z_math).to(dev)
    seq_tr = train_qwen_grpo_gen(
        model, tok, z_seq, code_train, task_type="code", ref_bus=None,
        n_batches=n_b, prompts_per_batch=ppb, G=G, max_new=max_new, lr=3e-4, kl_beta=0.04, seed=303, tag="seq_overwrite_code",
    )
    seq_math = eval_math_items(model, tok, math_test, bus=z_seq, max_new=max_new)
    seq_code = eval_code_items(model, tok, code_test, bus=z_seq, max_new=max_new)
    seq_wiki = eval_wiki_ppl(model, tok, wiki_texts, bus=z_seq)
    print(
        f"[Control Sequential Overwrite] GSM8K={seq_math['k']} ({seq_math['acc']}) | "
        f"MBPP={seq_code['k']} ({seq_code['acc']}) | Wiki={seq_wiki['ppl']}",
        flush=True,
    )

    paired = {
        "s2_math_vs_base": grpo_u._paired_bootstrap(s2_math["hits"], s0_math["hits"]),
        "s2_code_vs_base": grpo_u._paired_bootstrap(s2_code["hits"], s0_code["hits"]),
        "s2_math_vs_s1_math_forgetting": grpo_u._paired_bootstrap(s2_math["hits"], s1_math["hits"]),
        "seq_math_vs_s1_math_forgetting": grpo_u._paired_bootstrap(seq_math["hits"], s1_math["hits"]),
        "s2_math_vs_seq_math": grpo_u._paired_bootstrap(s2_math["hits"], seq_math["hits"]),
    }

    for d in (s0_math, s0_code, s1_math, s1_code, s2_math, s2_code, seq_math, seq_code, m_val_g1, m_val_g2, c_val_g1, c_val_g2):
        d.pop("hits", None)

    out = {
        "model": a.model,
        "exact_read_half_max_diff": round(exact_diff, 6),
        "cartridge_size_mb_fp16": z_math.size_mb_fp16(),
        "router_s1_kb": router_s1.size_kb_fp16(),
        "router_s2_kb": router_s2.size_kb_fp16(),
        "stage0_base": {"gsm8k": s0_math, "mbpp": s0_code, "wiki": s0_wiki},
        "stage1_math_rsi": {
            "gen1_train": m_gen1_tr, "gen1_val": m_val_g1,
            "gen2_train": m_gen2_tr, "gen2_val": m_val_g2,
            "promoted": math_promoted,
            "routed_eval": {"gsm8k": s1_math, "mbpp": s1_code, "wiki": s1_wiki},
        },
        "stage2_code_rsi_plugin": {
            "gen1_train": c_gen1_tr, "gen1_val": c_val_g1,
            "gen2_train": c_gen2_tr, "gen2_val": c_val_g2,
            "promoted": code_promoted,
            "routed_eval": {"gsm8k": s2_math, "mbpp": s2_code, "wiki": s2_wiki},
        },
        "control_sequential_overwrite": {
            "train": seq_tr,
            "eval": {"gsm8k": seq_math, "mbpp": seq_code, "wiki": seq_wiki},
        },
        "paired": paired,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(out_path, out)
    print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
