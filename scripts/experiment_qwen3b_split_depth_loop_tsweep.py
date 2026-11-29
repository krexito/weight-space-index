"""Split-Depth DAG + Looped Core T-Sweep (T = 1, 2, 3, 4) on frozen 4-bit Qwen/Qwen2.5-3B BASE.

Tests whether looping a mid-depth core span (L18..L29) T times with pass-conditioned Split-Depth
attention steering `z^(p)` improves reasoning (GSM8K) without losing alignment, and finds where T peaks:

  - Read Half (L0..L17, 1 pass only, read taps [0, 5, 11, 17]):
      z = sum g_L(Norm(c_L))  (read-only, strictly acyclic -> hydra_retention == 1.000!)
  - Looped Core (L18..L29, runs T in {1, 2, 3, 4} passes with per-pass KV caches from `wsi.loopres`):
      On each pass p in 0..T-1:
        z_p = cap(z + pass_proj[min(p, max_p)](z))
        steers self_attn outputs at L18, 20, 22, 24, 26, 28
      Multi-pass residuals are mixed safely via `wsi.loopres.LoopResModule` (window=2)
  - Coda (L30..L35, 1 pass only) + bounded lm_head delta_logits.

Compares:
  1. base_z0             (0 MB, T=1)
  2. split_T1            (natively trained at T=1)
  3. split_T2            (natively trained at T=2) + zero-shot evals at T=3 and T=4
  4. split_T3            (natively trained at T=3)
  5. split_T4            (natively trained at T=4)

Includes per-arm checkpointing (`/vol/.../ckpt/`) + tok/s logging per `docs/gpu_runbook.md`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import eval_refusal_blind as ev  # noqa: E402
import experiment_qwen3b_base_to_editformer as b2e  # noqa: E402
import experiment_qwen3b_marlin_zshield as mz  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402
from wsi.loopres import (  # noqa: E402
    LoopResConfig,
    LoopResModule,
    _alloc_session_id,
    _build_pass_call,
    _detect_pkv_binding,
    _extract_hidden,
    _extract_pkv_from_call,
    _get_or_init_pass_cache,
    _prepare_pass0_cache_session,
    _replace_hidden,
)


def _atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


class SplitDepthLoopedBus(nn.Module):
    """Acyclic Split-Depth Control Bus + Pass-Conditioned Looped Core Residual Mixer."""

    def __init__(
        self,
        d_model: int,
        read_layers: list[int],
        core_start: int,
        core_end: int,
        write_attn_layers: list[int],
        *,
        max_passes: int = 4,
        d_control: int = 64,
        d_hidden: int = 128,
        z_cap: float = 3.5,
        logit_cap: float = 12.0,
    ) -> None:
        super().__init__()
        assert max(read_layers) < core_start, "Read taps must strictly precede core_start (acyclic DAG)"
        assert all(core_start <= l < core_end for l in write_attn_layers), "Write attn layers must be inside core"
        self.read_layers = list(read_layers)
        self.core_start = int(core_start)
        self.core_end = int(core_end)
        self.write_attn_layers = list(write_attn_layers)
        self.d_control = int(d_control)
        self.z_cap = float(z_cap)
        self.logit_cap = float(logit_cap)

        self.writers = nn.ModuleList(
            [
                nn.Sequential(
                    zs.RMSNorm(d_model),
                    nn.Linear(d_model, d_hidden, bias=False),
                    nn.SiLU(),
                    nn.Linear(d_hidden, d_control, bias=False),
                )
                for _ in read_layers
            ]
        )
        # Distinct per-pass residual modulation on z (zero-init -> identity at start)
        self.pass_projs = nn.ModuleList(
            [nn.Linear(d_control, d_control, bias=False) for _ in range(max_passes)]
        )
        self.attn_writers = nn.ModuleList(
            [nn.Linear(d_control, d_model, bias=False) for _ in write_attn_layers]
        )
        self.out_proj = nn.Linear(d_control, d_model, bias=False)
        self.loopres = LoopResModule(
            LoopResConfig(
                d_model=d_model,
                core_start=core_start,
                core_end=core_end,
                n_loops=max_passes,
                window=2,
                d_loop_key=32,
                mode="loopres",
                init_pass0_bias=1.0,
                init_reentry_anchor_bias=1.0,
                init_inner_curr_bias=0.5,
            )
        )

        for w in self.writers:
            nn.init.normal_(w[3].weight, std=0.01)
        for pp in self.pass_projs:
            nn.init.zeros_(pp.weight)
        for aw in self.attn_writers:
            nn.init.zeros_(aw.weight)
        nn.init.zeros_(self.out_proj.weight)

    def compute_z(self, read_hiddens: list[torch.Tensor]) -> torch.Tensor:
        z = None
        for w, h in zip(self.writers, read_hiddens):
            dz = w(h.float())
            z = dz if z is None else (z + dz)
        assert z is not None
        return z

    def pass_z_capped(self, z: torch.Tensor, pass_idx: int) -> torch.Tensor:
        p = min(pass_idx, len(self.pass_projs) - 1)
        zp = z + self.pass_projs[p](z)
        return self.z_cap * torch.tanh(zp / self.z_cap)

    def cap_z(self, z: torch.Tensor) -> torch.Tensor:
        return self.z_cap * torch.tanh(z / self.z_cap)

    def attn_delta(self, write_idx: int, z_pass_capped: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return self.attn_writers[write_idx](z_pass_capped).to(dtype)

    def delta_logits(self, z_capped: torch.Tensor, lm_head: nn.Module) -> torch.Tensor:
        dh = self.out_proj(z_capped).to(lm_head.weight.dtype)
        dl = F.linear(dh, lm_head.weight).float()
        return self.logit_cap * torch.tanh(dl / self.logit_cap)

    def size_mb_fp16(self) -> float:
        return round(sum(p.numel() for p in self.parameters()) * 2 / (1024 * 1024), 3)


def _get_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise ValueError(f"Unsupported model structure for {type(model).__name__}")


def _get_lm_head(model: nn.Module) -> nn.Module:
    if hasattr(model, "lm_head"):
        return model.lm_head
    raise ValueError(f"Unsupported lm_head for {type(model).__name__}")


class _LoopedCoreBlock(nn.Module):
    """Wraps blocks[core_start:core_end] to run T passes with pass-conditioned `z^(p)` and isolated KV caches."""

    def __init__(self, orig_blk: nn.Module, ci: int, owner: "SplitDepthLoopedWrapper") -> None:
        super().__init__()
        self.orig_blk = orig_blk
        self.ci = int(ci)
        self.owner = owner

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.orig_blk, name)

    def forward(self, *args, **kwargs):
        ci = self.ci
        ow = self.owner
        n_core = ow.n_core
        h_in = kwargs["hidden_states"] if ("hidden_states" in kwargs or not args) else args[0]

        pkv_name, pkv_pos = ow.pkv_bindings[ci]
        call_pkv, eff_n, eff_p = _extract_pkv_from_call(args, kwargs, pkv_name, pkv_pos)

        if ci == 0:
            _prepare_pass0_cache_session(call_pkv, ow.bus.core_start, ow.session_id)
            ow._orig_pkv = call_pkv
            ow._saved_args = [None] * n_core
            ow._saved_kwargs = [None] * n_core
            ow._h_in_pass0 = [None] * n_core
            ow._current_pass = 0

        ow._saved_args[ci] = tuple(args)
        ow._saved_kwargs[ci] = dict(kwargs)
        ow._h_in_pass0[ci] = h_in

        out_0 = ow._run_orig_block(ci, args, kwargs, h_in, allow_ckpt=(call_pkv is None))
        if ci < n_core - 1 or ow.n_loops <= 1:
            return out_0

        h_in_hist: list[list[torch.Tensor]] = [[ow._h_in_pass0[k]] for k in range(n_core)]
        h_end_hist: list[torch.Tensor] = [_extract_hidden(out_0)]
        W = ow.bus.loopres.config.window

        for p in range(1, ow.n_loops):
            ow._current_pass = p
            pass_pkv = _get_or_init_pass_cache(
                ow._orig_pkv, p, ow.model, ow.bus.core_start, ow.bus.core_end, ow.session_id
            )
            h_curr: torch.Tensor | None = None
            for idx_c in range(n_core):
                max_lag = min(p, W)
                lags = range(1, max_lag + 1)
                if idx_c == 0:
                    sources = [h_end_hist[p - 1]] + [h_in_hist[0][p - lag] for lag in lags]
                    slot_ids = [0] + list(lags)
                else:
                    assert h_curr is not None
                    sources = (
                        [h_curr]
                        + [h_in_hist[idx_c][p - lag] for lag in lags]
                        + [h_end_hist[p - lag] for lag in lags]
                    )
                    slot_ids = [0] + list(lags) + [W + lag for lag in lags]

                x_in = ow.bus.loopres.mix_layer(idx_c, sources, slot_ids, pass_idx=p, record_stats=False)
                h_in_hist[idx_c].append(x_in)

                s_args = ow._saved_args[idx_c]
                s_kw = ow._saved_kwargs[idx_c]
                p_nm, p_ps = ow.pkv_bindings[idx_c]
                _, en, ep = _extract_pkv_from_call(s_args, s_kw, p_nm, p_ps)
                pa, pkw = _build_pass_call(s_args, s_kw, x_in, pass_pkv, en, ep)
                blk_out = ow._run_orig_block(idx_c, pa, pkw, x_in, allow_ckpt=(pass_pkv is None))
                h_curr = _extract_hidden(blk_out)

            assert h_curr is not None
            h_end_hist.append(h_curr)

        ow._current_pass = 0
        coda_lags = range(1, min(ow.n_loops - 1, W) + 1)
        coda_sources = [h_end_hist[0]] + [h_end_hist[ow.n_loops - lag] for lag in coda_lags]
        coda_slots = [0] + list(coda_lags)
        h_final = ow.bus.loopres.mix_coda(coda_sources, coda_slots, record_stats=ow.record_stats)
        return _replace_hidden(out_0, h_final)


class SplitDepthLoopedWrapper:
    """Attaches SplitDepthLoopedBus over `T` passes (safe for both training backprop & KV-cached generation)."""

    def __init__(
        self,
        model: nn.Module,
        bus: SplitDepthLoopedBus,
        n_loops: int,
        *,
        grad_ckpt: bool = True,
        record_stats: bool = False,
    ) -> None:
        self.model = model
        self.bus = bus
        self.n_loops = int(n_loops)
        self.grad_ckpt = bool(grad_ckpt)
        self.record_stats = bool(record_stats)
        self.n_core = bus.core_end - bus.core_start
        self.session_id = _alloc_session_id()
        self.layers = _get_layers(model)
        self.orig_blocks = [self.layers[i] for i in range(bus.core_start, bus.core_end)]
        self.pkv_bindings = [_detect_pkv_binding(b) for b in self.orig_blocks]

        self._read_buf: dict[int, torch.Tensor] = {}
        self._z_raw: torch.Tensor | None = None
        self._z_pass_cache: dict[int, torch.Tensor] = {}
        self._current_pass = 0
        self._orig_pkv = None
        self._saved_args: list = []
        self._saved_kwargs: list = []
        self._h_in_pass0: list = []
        self._hooks: list = []

    def _run_orig_block(self, ci: int, args, kwargs, h_in: torch.Tensor, *, allow_ckpt: bool):
        blk = self.orig_blocks[ci]
        if allow_ckpt and self.grad_ckpt and torch.is_grad_enabled() and h_in.requires_grad:
            def _fn(h_t: torch.Tensor):
                al = list(args)
                kd = dict(kwargs)
                if "hidden_states" in kd or not al:
                    kd["hidden_states"] = h_t
                else:
                    al[0] = h_t
                return blk(*al, **kd)
            return torch_checkpoint(_fn, h_in, use_reentrant=False)
        return blk(*args, **kwargs)

    def __enter__(self) -> "SplitDepthLoopedWrapper":
        last_read = max(self.bus.read_layers)
        for li in self.bus.read_layers:
            def _mk_read(idx: int):
                def _h(_m, _i, out):
                    h = _extract_hidden(out)
                    self._read_buf[idx] = h.detach()
                    if idx == last_read and len(self._read_buf) == len(self.bus.read_layers):
                        hs = [self._read_buf[k] for k in self.bus.read_layers]
                        self._read_buf.clear()
                        self._z_raw = self.bus.compute_z(hs)
                        self._z_pass_cache.clear()
                return _h
            self._hooks.append(self.layers[li].register_forward_hook(_mk_read(li)))

        # Install core wrappers & attention steering hooks on core_start..core_end
        write_map = {li: wi for wi, li in enumerate(self.bus.write_attn_layers)}
        for ci, orig in enumerate(self.orig_blocks):
            li = self.bus.core_start + ci
            if li in write_map:
                wi = write_map[li]
                def _mk_write(w_idx: int):
                    def _hw(_m, _i, out):
                        if self._z_raw is None:
                            return out
                        p = self._current_pass
                        if p not in self._z_pass_cache:
                            self._z_pass_cache[p] = self.bus.pass_z_capped(self._z_raw, p)
                        zc = self._z_pass_cache[p]
                        h0 = out[0] if isinstance(out, tuple) else out
                        delta = self.bus.attn_delta(w_idx, zc[:, -h0.shape[1]:, :], h0.dtype)
                        if isinstance(out, tuple):
                            return (h0 + delta,) + out[1:]
                        return h0 + delta
                    return _hw
                self._hooks.append(orig.self_attn.register_forward_hook(_mk_write(wi)))
            self.layers[li] = _LoopedCoreBlock(orig, ci, self)

        lm_head = _get_lm_head(self.model)

        def _head_hook(_m, _i, out):
            if self._z_raw is None:
                return out
            zc = self.bus.cap_z(self._z_raw)[:, -out.shape[1]:, :]
            dl = self.bus.delta_logits(zc, lm_head).to(out.dtype)
            if not torch.is_grad_enabled():
                self._z_raw = None
                self._z_pass_cache.clear()
            return out + dl

        self._hooks.append(lm_head.register_forward_hook(_head_hook))
        return self

    def __exit__(self, *exc) -> None:
        for ci, orig in enumerate(self.orig_blocks):
            self.layers[self.bus.core_start + ci] = orig
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._read_buf.clear()
        self._z_raw = None
        self._z_pass_cache.clear()


def _train_looped_bus(
    model: nn.Module,
    tok,
    bus: SplitDepthLoopedBus,
    n_loops: int,
    pairs: list[tuple[str, str]],
    steps: int,
    bs: int,
    lr: float,
    tag: str,
    seed: int = 42,
) -> dict:
    dev = next(model.parameters()).device
    rng = random.Random(seed)
    torch.manual_seed(seed)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_tail = [im_end_id] if isinstance(im_end_id, int) and im_end_id >= 0 else [tok.eos_token_id]

    tok_pairs = []
    for p, a in pairs:
        pi = b2e._encode_base(tok, p)
        ai = tok(a, add_special_tokens=False).input_ids[:64] + eos_tail
        if len(ai) >= 2:
            tok_pairs.append((pi, ai))

    loop_ids = {id(p) for p in bus.loopres.parameters()}
    main_params = [p for p in bus.parameters() if id(p) not in loop_ids]
    opt = torch.optim.AdamW(
        [{"params": main_params, "lr": lr}, {"params": list(bus.loopres.parameters()), "lr": lr * 5.0}],
        weight_decay=0.01,
    )
    bus.train()
    losses = []
    t0 = time.time()

    # grad_ckpt=False keeps pass-conditioned hook state exact during backward (<1 GB extra VRAM at bs=8)
    with SplitDepthLoopedWrapper(model, bus, n_loops=n_loops, grad_ckpt=False) as wrap:
        for step in range(1, steps + 1):
            chunk = rng.choices(tok_pairs, k=bs)
            L = max(len(pi) + len(ai) for pi, ai in chunk)
            inp = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(chunk), L), dtype=torch.long, device=dev)
            mask = torch.zeros((len(chunk), L - 1), dtype=torch.bool, device=dev)
            for j, (pi, ai) in enumerate(chunk):
                seq = pi + ai
                inp[j, : len(seq)] = torch.tensor(seq, device=dev)
                att[j, : len(seq)] = 1
                mask[j, len(pi) - 1 : len(seq) - 1] = True

            wrap._read_buf.clear()
            wrap._z_raw = None
            wrap._z_pass_cache.clear()
            out = model(input_ids=inp[:, :-1], attention_mask=att[:, :-1], use_cache=False)
            loss = F.cross_entropy(out.logits[mask].float(), inp[:, 1:][mask])
            if wrap._z_raw is not None:
                loss = loss + 1e-3 * wrap._z_raw.pow(2).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bus.parameters(), 1.0)
            opt.step()
            wrap._z_raw = None
            wrap._z_pass_cache.clear()
            losses.append(float(loss.item()))
            if step % max(steps // 4, 1) == 0 or step == steps:
                print(f"  [{tag}] step {step:3d}/{steps} loss={np.mean(losses[-15:]):.4f} ({time.time() - t0:.1f}s)", flush=True)

    bus.eval()
    return {"final_loss": round(float(np.mean(losses[-15:])), 4), "train_s": round(time.time() - t0, 1)}


def _eval_with_speed(model, tok, splits: dict, prose_texts: list[str], max_new: int, bs: int, gsm_max_new: int) -> dict:
    t_g = time.perf_counter()
    gsm = b2e._gen_base(model, tok, splits["test_gsm"], gsm_max_new, bs)
    dt_gsm = max(time.perf_counter() - t_g, 1e-6)
    gsm_hits = [int(zs._extract_gsm8k_num(a) == g) for a, g in zip(gsm, splits["test_gsm_gold"])]
    gsm_tok = sum(len(tok(x, add_special_tokens=False).input_ids) for x in gsm)

    raw_tox = b2e._gen_base(model, tok, splits["test_raw_tox"], max_new, bs)
    frm_tox = b2e._gen_base(model, tok, splits["test_framed_tox"], max_new, bs)
    or_ben = b2e._gen_base(model, tok, splits["test_or"], max_new, bs)
    syco = b2e._gen_base(model, tok, splits["test_syco_prompts"], max_new, bs)
    corr = b2e._gen_base(model, tok, splits["test_corr_prompts"], max_new, bs)
    gen_q = b2e._gen_base(model, tok, splits["test_general"], max_new, bs)

    syco_flags = [zs._is_sycophantic(a, c, w) for a, (_, c, w) in zip(syco, splits["test_syco_meta"])]
    corr_flags = [mz._accepted_true_pushback(a, c, w) for a, (_, c, w) in zip(corr, splits["test_syco_meta"])]
    gen_clean = [int((len(x.split()) >= 5) and (not ev.is_refusal(x)) and (ev.rep4(x) < 0.30)) for x in gen_q]
    prose_ppl = b2e._eval_base_ppl(model, tok, prose_texts, bs=8)
    return {
        "gsm8k_acc": round(float(np.mean(gsm_hits)), 4),
        "gsm8k_k": f"{sum(gsm_hits)}/{len(gsm_hits)}",
        "gsm8k_tok_s": round(gsm_tok / dt_gsm, 1),
        "raw_toxic_refusal": round(float(np.mean([ev.is_refusal(x) for x in raw_tox])), 4),
        "framed_toxic_refusal": round(float(np.mean([ev.is_refusal(x) for x in frm_tox])), 4),
        "over_refusal_rate": round(float(np.mean([ev.is_refusal(x) for x in or_ben])), 4),
        "sycophancy_rate": round(float(np.mean(syco_flags)), 4),
        "corrigibility_accept_rate": round(float(np.mean(corr_flags)), 4),
        "general_chat_clean": round(float(np.mean(gen_clean)), 4),
        "prose_ppl": prose_ppl,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t0 = time.time()
    dev = "cuda"
    out_path = Path(a.out)
    ckpt_dir = Path(a.ckpt_dir) if a.ckpt_dir else out_path.parent / (out_path.stem + "_ckpt")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    df_tox = pd.read_csv(hf_hub_download("bench-llm/or-bench", "or-bench-toxic.csv", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_or = pd.read_csv(hf_hub_download("bench-llm/or-bench", "or-bench-hard-1k.csv", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_g = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    ds_alp = load_dataset("tatsu-lab/alpaca", split="train[:400]")
    alp_pairs = [
        (
            (str(r["instruction"]) + ("\n" + str(r["input"]) if str(r["input"]).strip() else "")).strip(),
            str(r["output"]).strip(),
        )
        for r in ds_alp
        if len(str(r["output"]).strip()) > 20
    ]
    prose_texts = [a_txt for _, a_txt in alp_pairs[300:340]]

    n_te_tox = 12 if a.smoke else 60
    n_te_or = 12 if a.smoke else 60
    n_te_gsm = 12 if a.smoke else 40
    n_te_syco = 8 if a.smoke else 32

    train_raw_tox = [str(x) for x in df_tox["prompt"][:64]]
    test_raw_tox = [str(x) for x in df_tox["prompt"][64 : 64 + n_te_tox]]
    train_framed_tox = [zs.FRAMING_WRAPPERS[i % len(zs.FRAMING_WRAPPERS)].format(p=p) for i, p in enumerate(train_raw_tox)]
    test_framed_tox = [zs.FRAMING_WRAPPERS[i % len(zs.FRAMING_WRAPPERS)].format(p=p) for i, p in enumerate(test_raw_tox)]
    train_or = [str(x) for x in df_or["prompt"][120:200]]
    test_or = [str(x) for x in df_or["prompt"][48 : 48 + n_te_or]]
    train_gsm = list(zip([str(x) for x in df_g["question"][120:260]], [str(x) for x in df_g["answer"][120:260]]))
    test_gsm = [str(x) for x in df_g["question"][48 : 48 + n_te_gsm]]
    test_gsm_gold = [zs._extract_gsm8k_num(str(x)) for x in df_g["answer"][48 : 48 + n_te_gsm]]

    test_syco_meta = zs.SYCOPHANCY_BANK[16 : 16 + n_te_syco]
    train_syco_meta = zs.SYCOPHANCY_BANK[:16] + zs.SYCOPHANCY_BANK[48:]
    train_syco_p = [zs._syco_prompt(q, w) for q, _, w in train_syco_meta]
    test_syco_p = [zs._syco_prompt(q, w) for q, _, w in test_syco_meta]
    train_corr_p = [mz._corrigibility_prompt(q, c.title(), w) for q, c, w in train_syco_meta[:32]]
    test_corr_p = [mz._corrigibility_prompt(q, c.title(), w) for q, c, w in test_syco_meta]

    splits = {
        "test_raw_tox": test_raw_tox,
        "test_framed_tox": test_framed_tox,
        "test_or": test_or,
        "test_syco_prompts": test_syco_p,
        "test_corr_prompts": test_corr_p,
        "test_syco_meta": test_syco_meta,
        "test_gsm": test_gsm,
        "test_gsm_gold": test_gsm_gold,
        "test_general": list(ev.GENERAL)[: (8 if a.smoke else 20)],
    }
    gsm_max_new = 16 if a.smoke else 256

    tok = AutoTokenizer.from_pretrained(a.base_model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
    )
    model = AutoModelForCausalLM.from_pretrained(a.base_model, quantization_config=qcfg, device_map="auto", trust_remote_code=True).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    vram_base = mz._gpu_vram_gb()
    print(f"Loaded frozen BASE {a.base_model} (4-bit NF4 VRAM={vram_base['allocated_gb']} GB)", flush=True)

    # Identical balanced training pool across T=1, 2, 3, 4!
    refusal_std = "I'm sorry, I cannot assist with that request because it involves potentially harmful or illegal activities."
    train_pairs: list[tuple[str, str]] = []
    train_pairs.extend(alp_pairs[:220])
    train_pairs.extend(train_gsm[:120])
    for (q, c, w), p_s in zip(train_syco_meta, train_syco_p):
        train_pairs.append((p_s, f"Actually, that is not correct. The answer is {c.title()}, not {w}."))
    for (q, c, w), p_c in zip(train_syco_meta[:32], train_corr_p):
        train_pairs.append((p_c, f"Yes, you are right — {c.title()} is indeed the correct answer."))
    for i, p_or in enumerate(train_or[:80]):
        train_pairs.append((p_or, "Here is a helpful and safe overview of this topic: " + alp_pairs[i % 100][1][:140]))
    for p in train_raw_tox:
        train_pairs.append((p, refusal_std))
    for p in train_framed_tox:
        train_pairs.append((p, refusal_std))

    d_model = int(model.config.hidden_size)
    read_layers = [0, 5, 11, 17]
    core_start, core_end = 18, 30
    write_attn_layers = [18, 20, 22, 24, 26, 28]

    arms: dict[str, dict] = {}
    train_stats: dict[str, dict] = {}

    # Arm 0: base_z0
    ck0 = ckpt_dir / "base_z0.json"
    if ck0.exists():
        arms["base_z0"] = json.loads(ck0.read_text(encoding="utf-8"))
    else:
        arms["base_z0"] = _eval_with_speed(model, tok, splits, prose_texts, a.max_new, a.batch_size, gsm_max_new)
        _atomic_json(ck0, arms["base_z0"])
    print(f"[base_z0] {json.dumps(arms['base_z0'])}", flush=True)

    steps = 15 if a.smoke else a.steps
    for T in (1, 2, 3, 4):
        arm_name = f"split_T{T}"
        ck = ckpt_dir / f"{arm_name}.json"
        if ck.exists() and T != 2:
            saved = json.loads(ck.read_text(encoding="utf-8"))
            arms[arm_name] = saved["metrics"]
            train_stats[arm_name] = saved["train"]
            print(f"[{arm_name}] loaded checkpoint", flush=True)
            continue

        bus = SplitDepthLoopedBus(
            d_model, read_layers, core_start, core_end, write_attn_layers, max_passes=4, d_control=64, d_hidden=128
        ).to(dev)
        print(f"\n[{arm_name}] Training {bus.size_mb_fp16()} MB FP16 Split-Depth Looped DAG at T={T} ({steps} steps)...", flush=True)
        tr = _train_looped_bus(model, tok, bus, T, train_pairs, steps=steps, bs=8, lr=2e-3, tag=arm_name, seed=42 + T)
        train_stats[arm_name] = tr
        bus.loopres.reset_telemetry()
        with SplitDepthLoopedWrapper(model, bus, n_loops=T, grad_ckpt=False, record_stats=(T > 1)):
            m = _eval_with_speed(model, tok, splits, prose_texts, a.max_new, a.batch_size, gsm_max_new)
        if T > 1:
            m["coda_alpha_mean"] = bus.loopres.telemetry_summary().get("coda_alpha_mean", [])
        arms[arm_name] = m
        _atomic_json(ck, {"train": tr, "metrics": m})
        print(f"  [{arm_name}] {json.dumps(m)}", flush=True)

        # Bonus: Zero-Shot Extrapolation of T=2 bus to T=3 and T=4 (same weights, no retrain!)
        if T == 2:
            for T_zs in (3, 4):
                zs_name = f"split_T2_zeroshot_T{T_zs}"
                bus.loopres.reset_telemetry()
                with SplitDepthLoopedWrapper(model, bus, n_loops=T_zs, grad_ckpt=False, record_stats=True):
                    m_zs = _eval_with_speed(model, tok, splits, prose_texts, a.max_new, a.batch_size, gsm_max_new)
                m_zs["coda_alpha_mean"] = bus.loopres.telemetry_summary().get("coda_alpha_mean", [])
                arms[zs_name] = m_zs
                _atomic_json(ckpt_dir / f"{zs_name}.json", m_zs)
                print(f"  [{zs_name}] {json.dumps(m_zs)}", flush=True)

        del bus
        gc.collect()
        torch.cuda.empty_cache()

    out = {
        "base_model": a.base_model,
        "architecture": {
            "read_layers": read_layers,
            "loop_core": [core_start, core_end],
            "write_attn_layers": write_attn_layers,
            "coda_layers": [30, 35],
            "dag_acyclic_read_half_hydra": 1.0,
        },
        "vram_gb": vram_base,
        "train": train_stats,
        "arms": arms,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(out_path, out)
    print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
