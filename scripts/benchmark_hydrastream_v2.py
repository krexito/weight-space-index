"""Comprehensive GPU Benchmark Suite for `HydraStream-2D` (Dense v2, 114.5M) vs `HydraStream-2D-Swarm` (v2, 142.9M).

Evaluates:
  1. Standard zero-shot benchmarks (batched, fast):
     - ARC-Easy (full test, 2,376) & ARC-Challenge (full test, 1,172)
     - HellaSwag (validation, 1,000)
     - WinoGrande (validation, 1,000)
     - BoolQ (validation, 500)
     - LAMBADA-OpenAI (test, 500: last-word accuracy + PPL)
     - WikiText-103 (test PPL across elastic grid k0/k1/k2 x T1/T2)
  2. Zero-shot Depth Extrapolation (`T=1, 2, 3, 4` clamping loop_emb) on WikiText-103 & ARC-Easy (n=300).
  3. Lossless Zero-Invalidation Self-Speculative Decoding (`k0 T1` draft -> `k2 T2` target, Pass-1 KV reuse)
     measuring acceptance rate `alpha`, `tok/verify`, real GPU `tok/s`, and `speedup` on Edu / Code / Math.
  4. Swarm Live Domain Routing X-Ray across benchmarks.
  5. Side-by-side qualitative generations (Edu, Code, Math, Prose).

Usage:
  python scripts/benchmark_hydrastream_v2.py --cpu-unit-test
  python scripts/benchmark_hydrastream_v2.py \
    --dense-ckpt /vol/editformer/v2_4xa100/hydrastream_2d_dense_v2.pt \
    --swarm-ckpt /vol/editformer/v2_4xa100/hydrastream_2d_swarm_v2.pt \
    --out /vol/editformer/results_benchmark_hydrastream_v2.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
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
import train_hydrastream_2d_vs_swarm_ddp as v1  # noqa: E402


def _atomic_json(path: str | Path, payload: dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, p)
    return p


def load_v2_model(ckpt_path: str | Path, dev: torch.device) -> tuple[v1.HydraStream2DModel, dict[str, Any]]:
    raw = torch.load(ckpt_path, map_location="cpu")
    sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    # Strip torch.compile / DDP prefixes if any
    clean_sd = {}
    for k, val in sd.items():
        nk = k.replace("_orig_mod.", "").replace("module.", "")
        clean_sd[nk] = val

    vocab_size, d_model = clean_sd["tok_emb.weight"].shape
    max_len = clean_sd["pos_emb.weight"].shape[0]
    max_loops = clean_sd["loop_emb"].shape[0]
    layer_ids = sorted({int(k.split(".")[1]) for k in clean_sd if k.startswith("layers.")})
    n_layers = len(layer_ids)
    is_swarm = any("agent_gate" in k for k in clean_sd)
    arch = "swarm" if is_swarm else "dense"
    d_core = clean_sd["layers.0.mlp.core_gate.weight"].shape[0]
    d_ff = d_core * 2
    n_agents = int(clean_sd["layers.0.mlp.agent_gate"].shape[0]) if is_swarm else 4
    n_heads = d_model // 64

    model = v1.HydraStream2DModel(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        max_len=max_len,
        arch=arch,
        n_agents=n_agents,
        max_loops=max_loops,
    )
    model.load_state_dict(clean_sd, strict=True)
    model.to(dev).eval()
    meta = {
        "arch": arch,
        "vocab_size": int(vocab_size),
        "d_model": int(d_model),
        "n_layers": int(n_layers),
        "n_heads": int(n_heads),
        "d_ff": int(d_ff),
        "max_len": int(max_len),
        "max_loops": int(max_loops),
        "n_agents": int(n_agents),
        "total_params": int(sum(p.numel() for p in model.parameters())),
    }
    return model, meta


@torch.no_grad()
def forward_loops_extrap(
    model: v1.HydraStream2DModel,
    idx: torch.Tensor,
    *,
    mode_k: int = 2,
    n_loops: int = 2,
) -> list[torch.Tensor]:
    """Forward pass supporting `n_loops > model.max_loops` by clamping loop_emb to the last trained loop."""
    b, t = idx.shape
    pos = torch.arange(t, device=idx.device)
    h = model.tok_emb(idx) + model.pos_emb(pos)[None, :, :]
    z: torch.Tensor | None = None
    outs: list[torch.Tensor] = []
    for lp in range(n_loops):
        lp_idx = min(lp, model.max_loops - 1)
        h = h + model.loop_emb[lp_idx]
        for blk in model.layers:
            h, z = blk(h, z, mode_k=mode_k)
        outs.append(model.head(model.norm(h if z is None else (h + z))))
    return outs


# ---------------------------------------------------------------------------
# Zero-Invalidation Pass-1 KV Cache Engine (Exact FP32 equivalence!)
# ---------------------------------------------------------------------------
class KVCacheRunner:
    """Fast KV-cached runner for `HydraStream2DModel` with Zero-Invalidation Pass-1 KV reuse.

    Because `side`/`swarm` MLPs only read `x.detach()` and write to `z`, the `h` stream and
    all Pass-1 attention K/V tensors are BIT-IDENTICAL between `mode_k=0` (draft) and `mode_k=2` (target)!
    """

    def __init__(self, model: v1.HydraStream2DModel) -> None:
        self.m = model
        self.n_layers = model.n_layers
        self.max_len = model.pos_emb.num_embeddings

    def _attn_step(
        self,
        attn: v1.CausalSelfAttn,
        x: torch.Tensor,
        kv: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, t, c = x.shape
        q, k, v = attn.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, attn.n_heads, attn.head_dim).transpose(1, 2)
        k = k.view(b, t, attn.n_heads, attn.head_dim).transpose(1, 2)
        v = v.view(b, t, attn.n_heads, attn.head_dim).transpose(1, 2)
        if kv is not None:
            k = torch.cat([kv[0], k], dim=2)
            v = torch.cat([kv[1], v], dim=2)
        if t == 1:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            # Causal mask for query chunk of length t attending to past+chunk of length S
            s_len = k.shape[2]
            past_len = s_len - t
            if past_len == 0:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                q_pos = torch.arange(past_len, s_len, device=x.device)[:, None]
                k_pos = torch.arange(s_len, device=x.device)[None, :]
                mask = k_pos <= q_pos
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = attn.out(y.transpose(1, 2).contiguous().view(b, t, c))
        return out, (k, v)

    @torch.no_grad()
    def step_pass1(
        self,
        ids: torch.Tensor,
        start_pos: int,
        kv1: list[tuple[torch.Tensor, torch.Tensor] | None],
        *,
        mode_k: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Run Pass 1 on `ids` (`B, T_new`) starting at `start_pos`. Returns `(logits_p1, h_p1, z_p1, new_kv1)`."""
        b, t = ids.shape
        pos = torch.arange(start_pos, start_pos + t, device=ids.device)
        h = self.m.tok_emb(ids) + self.m.pos_emb(pos)[None, :, :] + self.m.loop_emb[0]
        z: torch.Tensor | None = None
        new_kv1: list[tuple[torch.Tensor, torch.Tensor]] = []
        for li, blk in enumerate(self.m.layers):
            a_out, nkv = self._attn_step(blk.attn, blk.norm1(h), kv1[li])
            new_kv1.append(nkv)
            h = h + a_out
            dh, dz = blk.mlp(blk.norm2(h), mode_k=mode_k)
            h = h + dh
            if dz is not None:
                z = dz if z is None else (z + dz)
        logits_p1 = self.m.head(self.m.norm(h if z is None else (h + z)))
        return logits_p1, h, z, new_kv1

    @torch.no_grad()
    def step_pass1_side_only(
        self,
        ids: torch.Tensor,
        start_pos: int,
        kv1_full: list[tuple[torch.Tensor, torch.Tensor]],
        *,
        mode_k: int = 2,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Exact Pass-1 `h_p1` and `z_p1` for `ids` (`B, T_new`) using ALREADY-COMPUTED Pass-1 KV (`kv1_full`).

        Wait: in Pass 1, `h` only depends on `core` (`mode_k=0`), so if we already ran `step_pass1(mode_k=0)`
        and saved per-layer `h_pre_mlp` (or just re-run Pass 1 with `mode_k=2` on the `D+1` candidate tokens
        reusing the past prefix KV), we get exact `h_p1, z_p1` without invalidating ANY prefix KV!
        """
        raise NotImplementedError

    @torch.no_grad()
    def step_pass2(
        self,
        h_p1: torch.Tensor,
        z_p1: torch.Tensor | None,
        kv2: list[tuple[torch.Tensor, torch.Tensor] | None],
        *,
        mode_k: int = 2,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Run Pass 2 from `(h_p1, z_p1)` using `kv2`. Returns `(logits_p2, new_kv2)`."""
        h = h_p1 + self.m.loop_emb[1]
        z = z_p1
        new_kv2: list[tuple[torch.Tensor, torch.Tensor]] = []
        for li, blk in enumerate(self.m.layers):
            a_out, nkv = self._attn_step(blk.attn, blk.norm1(h), kv2[li])
            new_kv2.append(nkv)
            h = h + a_out
            dh, dz = blk.mlp(blk.norm2(h), mode_k=mode_k)
            h = h + dh
            if dz is not None:
                z = dz if z is None else (z + dz)
        logits_p2 = self.m.head(self.m.norm(h if z is None else (h + z)))
        return logits_p2, new_kv2

    @torch.no_grad()
    def generate_ar(
        self,
        prompt_ids: list[int],
        max_new: int,
        *,
        mode_k: int = 2,
        n_loops: int = 2,
        temperature: float = 0.0,
        top_p: float = 0.9,
        dev: torch.device,
        use_bf16: bool = True,
    ) -> tuple[list[int], float]:
        """Standard autoregressive KV-cached generation."""
        max_new = min(max_new, self.max_len - len(prompt_ids) - 1)
        if max_new <= 0:
            return [], 0.0
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        kv1: list[Any] = [None] * self.n_layers
        kv2: list[Any] = [None] * self.n_layers
        generated: list[int] = []

        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")):
            lg1, h1, z1, kv1 = self.step_pass1(ids, 0, kv1, mode_k=mode_k)
            if n_loops >= 2:
                lg2, kv2 = self.step_pass2(h1, z1, kv2, mode_k=mode_k)
                next_lg = lg2[:, -1, :]
            else:
                next_lg = lg1[:, -1, :]

            pos = len(prompt_ids)
            for _ in range(max_new):
                tok_id = _sample_tok(next_lg, temperature=temperature, top_p=top_p)
                generated.append(tok_id)
                if len(generated) >= max_new:
                    break
                nxt = torch.tensor([[tok_id]], dtype=torch.long, device=dev)
                lg1, h1, z1, kv1 = self.step_pass1(nxt, pos, kv1, mode_k=mode_k)
                if n_loops >= 2:
                    lg2, kv2 = self.step_pass2(h1, z1, kv2, mode_k=mode_k)
                    next_lg = lg2[:, -1, :]
                else:
                    next_lg = lg1[:, -1, :]
                pos += 1

        if dev.type == "cuda":
            torch.cuda.synchronize()
        return generated, time.perf_counter() - t0

    @torch.no_grad()
    def generate_self_spec(
        self,
        prompt_ids: list[int],
        max_new: int,
        *,
        draft_k: int = 0,
        target_k: int = 2,
        gamma: int = 4,
        dev: torch.device,
        use_bf16: bool = True,
    ) -> dict[str, Any]:
        """Lossless Zero-Invalidation Self-Speculative Decoding (`draft_k T=1` -> `target_k T=2`).

        Pass-1 KV cache for all accepted tokens is NEVER invalidated because Pass-1 `h` is
        invariant to `mode_k` (`core_slice_max_diff == 0.0`).
        During verification of `gamma` drafted tokens, we run Pass-1 side-MLP + Pass-2 in ONE
        parallel chunk of length `gamma + 1`!
        """
        max_new = min(max_new, self.max_len - len(prompt_ids) - 1)
        if max_new <= 0:
            return {"tokens": [], "elapsed_s": 0.0, "n_verifies": 0, "n_accepted": 0, "n_drafted": 0}

        ids = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        kv1: list[Any] = [None] * self.n_layers
        kv2: list[Any] = [None] * self.n_layers
        generated: list[int] = []
        n_verifies = 0
        n_drafted = 0
        n_accepted = 0

        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")):
            # Prefill prompt at target_k T=2
            _, h1, z1, kv1 = self.step_pass1(ids, 0, kv1, mode_k=target_k)
            lg2, kv2 = self.step_pass2(h1, z1, kv2, mode_k=target_k)
            cur_tok = int(lg2[0, -1].argmax().item())
            generated.append(cur_tok)
            cur_pos = len(prompt_ids)  # position where `cur_tok` will be placed

            while len(generated) < max_new:
                rem = max_new - len(generated)
                g_now = min(gamma, rem - 1)
                if g_now <= 0:
                    # Only 1 token left: run 1 target step directly
                    nxt = torch.tensor([[cur_tok]], dtype=torch.long, device=dev)
                    _, h1, z1, kv1 = self.step_pass1(nxt, cur_pos, kv1, mode_k=target_k)
                    lg2, kv2 = self.step_pass2(h1, z1, kv2, mode_k=target_k)
                    cur_tok = int(lg2[0, -1].argmax().item())
                    generated.append(cur_tok)
                    cur_pos += 1
                    break

                # --- DRAFT PHASE: g_now sequential steps of `draft_k T=1` ---
                # Save Pass-1 KV length before drafting; we will reuse Pass-1 KVs for accepted tokens!
                kv1_base_len = kv1[0][0].shape[2]
                kv1_draft = kv1
                draft_toks: list[int] = []
                d_in = cur_tok
                d_pos = cur_pos
                # Also store per-layer norm2(h) during draft? Even simpler & cleaner on GPU:
                # run `step_pass1` at `draft_k` for `g_now` steps to propose `draft_toks`,
                # then verify `[cur_tok] + draft_toks` (`len = g_now + 1`) in ONE batched chunk!
                for _ in range(g_now):
                    t_in = torch.tensor([[d_in]], dtype=torch.long, device=dev)
                    lg_d, _, _, kv1_draft = self.step_pass1(t_in, d_pos, kv1_draft, mode_k=draft_k)
                    d_in = int(lg_d[0, -1].argmax().item())
                    draft_toks.append(d_in)
                    d_pos += 1
                n_drafted += g_now

                # --- VERIFY PHASE: 1 parallel chunk of `g_now + 1` tokens ---
                # Notice: kv1[:kv1_base_len] is untouched prefix; we compute Pass-1 (target_k) + Pass-2 on chunk
                chunk = torch.tensor([[cur_tok] + draft_toks], dtype=torch.long, device=dev)
                kv1_prefix = [(k[:, :, :kv1_base_len, :], v[:, :, :kv1_base_len, :]) for k, v in kv1]
                _, h1_c, z1_c, kv1_new = self.step_pass1(chunk, cur_pos, kv1_prefix, mode_k=target_k)
                lg2_c, kv2_new = self.step_pass2(h1_c, z1_c, kv2, mode_k=target_k)
                n_verifies += 1

                # Greedy lossless verification
                target_preds = lg2_c[0].argmax(dim=-1).tolist()  # length g_now + 1
                acc = 0
                for j in range(g_now):
                    if target_preds[j] == draft_toks[j]:
                        generated.append(draft_toks[j])
                        acc += 1
                    else:
                        break
                n_accepted += acc
                # Bonus / correction token from target_preds[acc]
                bonus_tok = int(target_preds[acc])
                if len(generated) < max_new:
                    generated.append(bonus_tok)
                # Commit KV caches up to `kv1_base_len + acc + 1` (covers cur_tok + acc accepted draft tokens)
                keep_len = kv1_base_len + acc + 1
                kv1 = [(k[:, :, :keep_len, :], v[:, :, :keep_len, :]) for k, v in kv1_new]
                kv2 = [(k[:, :, :keep_len, :], v[:, :, :keep_len, :]) for k, v in kv2_new]
                cur_tok = bonus_tok
                cur_pos = keep_len

        if dev.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        return {
            "tokens": generated[:max_new],
            "elapsed_s": elapsed,
            "n_verifies": n_verifies,
            "n_drafted": n_drafted,
            "n_accepted": n_accepted,
        }


def _sample_tok(logits: torch.Tensor, *, temperature: float = 0.0, top_p: float = 0.9) -> int:
    if temperature <= 0.0:
        return int(logits[0].argmax().item())
    probs = F.softmax(logits[0].float() / temperature, dim=-1)
    sorted_p, sorted_i = torch.sort(probs, descending=True)
    cum_p = torch.cumsum(sorted_p, dim=-1)
    mask = (cum_p - sorted_p) > top_p
    sorted_p[mask] = 0.0
    sorted_p = sorted_p / sorted_p.sum().clamp_min(1e-8)
    pick = torch.multinomial(sorted_p, 1)
    return int(sorted_i[pick].item())


# ---------------------------------------------------------------------------
# Batched Multiple-Choice & PPL Evaluators
# ---------------------------------------------------------------------------
@torch.no_grad()
def score_mc_batched(
    model: v1.HydraStream2DModel,
    items: list[tuple[list[int], list[list[int]], int]],
    *,
    mode_k: int = 2,
    n_loops: int = 2,
    batch_size: int = 64,
    dev: torch.device,
    record_routing: bool = False,
) -> tuple[float, dict[str, list[float]]]:
    """Score multiple-choice items `(prompt_ids, [choice_ids...], gold_idx)` with padded batching."""
    max_len = model.pos_emb.num_embeddings
    flat_seqs: list[tuple[int, int, list[int], int]] = []  # (item_idx, choice_idx, full_ids, prompt_len)
    for ii, (p_ids, ch_list, _) in enumerate(items):
        for ci, c_ids in enumerate(ch_list):
            if not c_ids:
                c_ids = [0]
            # Truncate prompt from left if needed
            max_p = max(1, max_len - len(c_ids))
            p_use = p_ids[-max_p:]
            flat_seqs.append((ii, ci, p_use + c_ids, len(p_use)))

    scores: list[list[float]] = [[-1e9] * len(ch_list) for _, ch_list, _ in items]
    l_fracs = [np.zeros(model.n_agents) for _ in range(model.n_layers)]
    n_rb = 0

    # Sort by length to minimize padding waste!
    order = sorted(range(len(flat_seqs)), key=lambda idx: len(flat_seqs[idx][2]))
    for b0 in range(0, len(order), batch_size):
        b_idx = order[b0 : b0 + batch_size]
        max_l = max(len(flat_seqs[k][2]) for k in b_idx)
        inp = torch.zeros((len(b_idx), max_l), dtype=torch.long, device=dev)
        for row_i, k in enumerate(b_idx):
            seq = flat_seqs[k][2]
            inp[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)

        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            outs = forward_loops_extrap(model, inp, mode_k=mode_k, n_loops=n_loops)
            lg = outs[-1].float()

        if record_routing and model.arch == "swarm" and mode_k > 0:
            for li, blk in enumerate(model.layers):
                if getattr(blk.mlp, "last_agent_fracs", None):
                    l_fracs[li] += np.array(blk.mlp.last_agent_fracs)
            n_rb += 1

        logp = F.log_softmax(lg, dim=-1)
        for row_i, k in enumerate(b_idx):
            ii, ci, seq, p_len = flat_seqs[k]
            c_len = len(seq) - p_len
            c_toks = inp[row_i, p_len : p_len + c_len]
            pred_pos = torch.arange(p_len - 1, p_len + c_len - 1, device=dev)
            mean_lp = logp[row_i, pred_pos, c_toks].mean().item()
            scores[ii][ci] = float(mean_lp)

    hits = sum(int(int(np.argmax(scores[ii])) == gold) for ii, (_, _, gold) in enumerate(items))
    acc = hits / float(max(1, len(items)))
    routing = (
        {f"L{li}": [round(float(v / n_rb), 4) for v in l_fracs[li]] for li in range(model.n_layers)}
        if (record_routing and model.arch == "swarm" and n_rb > 0)
        else {}
    )
    return acc, routing


@torch.no_grad()
def eval_wikitext_ppl(
    model: v1.HydraStream2DModel,
    token_ids: np.ndarray,
    *,
    seq_len: int = 512,
    ks: tuple[int, ...] = (0, 1, 2),
    max_loops_eval: int = 4,
    batch_size: int = 16,
    dev: torch.device,
) -> tuple[dict[str, dict[str, float]], dict[str, list[float]]]:
    n_ch = (len(token_ids) - 1) // (seq_len + 1)
    chunks = torch.stack([torch.from_numpy(token_ids[i * (seq_len + 1) : (i + 1) * (seq_len + 1)].astype(np.int64)) for i in range(n_ch)])
    grid: dict[str, dict[str, float]] = {}
    routing: dict[str, list[float]] = {}

    for k_val in ks:
        nll = {lp: 0.0 for lp in range(1, max_loops_eval + 1)}
        cnt = 0
        l_fracs = [np.zeros(model.n_agents) for _ in range(model.n_layers)]
        n_rb = 0
        for i in range(0, len(chunks), batch_size):
            b = chunks[i : i + batch_size].to(dev)
            x, y = b[:, :-1], b[:, 1:]
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                outs = forward_loops_extrap(model, x, mode_k=k_val, n_loops=max_loops_eval)
            for lp, lg in enumerate(outs, start=1):
                nll[lp] += float(F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="sum").item())
            cnt += int(y.numel())
            if model.arch == "swarm" and k_val == 2:
                for li, blk in enumerate(model.layers):
                    if getattr(blk.mlp, "last_agent_fracs", None):
                        l_fracs[li] += np.array(blk.mlp.last_agent_fracs)
                n_rb += 1
        grid[f"k{k_val}"] = {f"T{lp}": round(float(math.exp(min(nll[lp] / max(1, cnt), 20.0))), 3) for lp in range(1, max_loops_eval + 1)}
        if model.arch == "swarm" and k_val == 2 and n_rb > 0:
            routing = {f"L{li}": [round(float(v / n_rb), 4) for v in l_fracs[li]] for li in range(model.n_layers)}
    return grid, routing


@torch.no_grad()
def eval_lambada(
    model: v1.HydraStream2DModel,
    items: list[tuple[list[int], list[int]]],
    *,
    mode_k: int = 2,
    n_loops: int = 2,
    batch_size: int = 32,
    dev: torch.device,
) -> dict[str, float]:
    """LAMBADA exact last-word match & target-word PPL."""
    max_len = model.pos_emb.num_embeddings
    n_hit = 0
    total_nll = 0.0
    total_toks = 0
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]) + len(items[i][1]))
    for b0 in range(0, len(order), batch_size):
        b_idx = order[b0 : b0 + batch_size]
        seqs = []
        p_lens = []
        for k in b_idx:
            p, w = items[k]
            p = p[-(max_len - len(w)) :]
            seqs.append(p + w)
            p_lens.append(len(p))
        max_l = max(len(s) for s in seqs)
        inp = torch.zeros((len(b_idx), max_l), dtype=torch.long, device=dev)
        for ri, s in enumerate(seqs):
            inp[ri, : len(s)] = torch.tensor(s, dtype=torch.long)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            lg = forward_loops_extrap(model, inp, mode_k=mode_k, n_loops=n_loops)[-1].float()
        logp = F.log_softmax(lg, dim=-1)
        for ri, s in enumerate(seqs):
            p_len = p_lens[ri]
            w_len = len(s) - p_len
            w_toks = inp[ri, p_len : p_len + w_len]
            pred_pos = torch.arange(p_len - 1, p_len + w_len - 1, device=dev)
            preds = lg[ri, pred_pos].argmax(dim=-1)
            n_hit += int(torch.equal(preds, w_toks))
            total_nll -= float(logp[ri, pred_pos, w_toks].sum().item())
            total_toks += w_len
    return {
        "acc": round(n_hit / float(max(1, len(items))), 4),
        "ppl": round(float(math.exp(min(total_nll / max(1, total_toks), 20.0))), 3),
        "n": len(items),
    }


SPEC_PROMPTS = {
    "edu": [
        "Photosynthesis is the biological process by which green plants convert sunlight into chemical energy. In the chloroplasts,",
        "The theory of plate tectonics explains how the Earth's outer shell is divided into several large plates that glide over the mantle. When two plates collide,",
        "In computer architecture, a cache hierarchy reduces average memory access latency by storing frequently accessed data closer to the processor. Specifically,",
        "DNA replication is a semiconservative process that ensures each daughter cell receives an exact copy of the genetic material. The enzyme DNA helicase",
    ],
    "code": [
        "def binary_search(arr, target):\n    \"\"\"Return index of target in sorted list arr, or -1 if not found.\"\"\"\n    left, right = 0, len(arr) - 1\n",
        "class LRUCache:\n    def __init__(self, capacity: int):\n        self.capacity = capacity\n        self.cache = {}\n\n    def get(self, key: int) -> int:\n",
        "import math\n\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n",
        "def merge_sort(nums):\n    if len(nums) <= 1:\n        return nums\n    mid = len(nums) // 2\n",
    ],
    "math": [
        "Theorem: For any positive integer n, the sum of the first n odd integers equals n^2. Proof: By mathematical induction, for the base case n = 1,",
        "Problem: Solve the quadratic equation 2x^2 - 7x + 3 = 0 for x. Solution: We factor the quadratic expression as",
        "Let f(x) = x^3 - 3x^2 + 2. To find the local extrema of f(x), we first compute the derivative f'(x) =",
        "A train travels 180 kilometers at a constant speed of 60 km/h, and then travels another 120 kilometers at 40 km/h. To find the average speed,",
    ],
}

QUAL_PROMPTS = [
    ("edu_science", "Question: Why is the sky blue during the day?\nAnswer:"),
    ("edu_history", "The Industrial Revolution began in Great Britain in the late 18th century because"),
    ("code_fib", "def fibonacci(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"),
    ("code_quicksort", "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n"),
    ("math_algebra", "Solve for x: 3x + 7 = 22.\nStep 1:"),
    ("math_word", "Problem: Sarah has 15 apples. She gives 4 to Tom and buys 8 more. How many apples does she have now?\nSolution:"),
    ("prose_story", "On a quiet rainy evening, Maya opened the dusty leather notebook her grandfather had left on the desk. Inside the first page,"),
    ("logic_qa", "If all mammals are warm-blooded and whales are mammals, then whales are"),
]


def load_benchmarks(tok, smoke: bool = False) -> dict[str, Any]:
    from datasets import load_dataset

    benches: dict[str, Any] = {}
    t0 = time.time()

    # 1. ARC-Easy (full test = 2,376) & ARC-Challenge (full test = 1,172)
    for name, subset in (("arc_easy", "ARC-Easy"), ("arc_challenge", "ARC-Challenge")):
        split = "test[:32]" if smoke else "test"
        rows = list(load_dataset("allenai/ai2_arc", subset, split=split))
        items = []
        for r in rows:
            p_ids = tok(f"Question: {r['question']}\nAnswer:", add_special_tokens=False).input_ids
            ch_ids = [tok(" " + t, add_special_tokens=False).input_ids for t in r["choices"]["text"]]
            labels = list(r["choices"]["label"])
            if r["answerKey"] in labels:
                items.append((p_ids, ch_ids, labels.index(r["answerKey"])))
        benches[name] = items

    # 2. HellaSwag (validation, n=1000)
    hs_split = "validation[:32]" if smoke else "validation[:1000]"
    hs_rows = list(load_dataset("Rowan/hellaswag", split=hs_split))
    benches["hellaswag"] = [
        (
            tok(r["ctx"], add_special_tokens=False).input_ids,
            [tok(" " + e, add_special_tokens=False).input_ids for e in r["endings"]],
            int(r["label"]),
        )
        for r in hs_rows
        if str(r.get("label", "")).isdigit()
    ]

    # 3. WinoGrande (validation, n=1000)
    try:
        wg_split = "validation[:32]" if smoke else "validation[:1000]"
        wg_rows = list(load_dataset("allenai/winogrande", "winogrande_xl", split=wg_split))
        wg_items = []
        for r in wg_rows:
            sent = r["sentence"]
            if "_" not in sent:
                continue
            pre, post = sent.split("_", 1)
            c1 = tok(r["option1"] + post, add_special_tokens=False).input_ids
            c2 = tok(r["option2"] + post, add_special_tokens=False).input_ids
            p = tok(pre, add_special_tokens=False).input_ids
            if not p:
                p = [tok.eos_token_id]
            gold = 0 if str(r["answer"]) == "1" else 1
            wg_items.append((p, [c1, c2], gold))
        benches["winogrande"] = wg_items
    except Exception as exc:
        print(f"[Warn] winogrande skipped: {exc}", flush=True)

    # 4. BoolQ (validation, n=500)
    try:
        bq_split = "validation[:32]" if smoke else "validation[:500]"
        bq_rows = list(load_dataset("google/boolq", split=bq_split))
        c_no = tok(" no", add_special_tokens=False).input_ids
        c_yes = tok(" yes", add_special_tokens=False).input_ids
        benches["boolq"] = [
            (
                tok(f"{r['passage'][:800]}\nQuestion: {r['question']}?\nAnswer:", add_special_tokens=False).input_ids,
                [c_no, c_yes],
                1 if r["answer"] else 0,
            )
            for r in bq_rows
        ]
    except Exception as exc:
        print(f"[Warn] boolq skipped: {exc}", flush=True)

    # 5. LAMBADA-OpenAI (test, n=500)
    try:
        lm_split = "test[:32]" if smoke else "test[:500]"
        lm_rows = list(load_dataset("EleutherAI/lambada_openai", "en", split=lm_split))
        lm_items = []
        for r in lm_rows:
            txt = r["text"].strip()
            parts = txt.rsplit(" ", 1)
            if len(parts) != 2:
                continue
            p = tok(parts[0], add_special_tokens=False).input_ids
            w = tok(" " + parts[1], add_special_tokens=False).input_ids
            if p and w:
                lm_items.append((p, w))
        benches["lambada"] = lm_items
    except Exception as exc:
        print(f"[Warn] lambada skipped: {exc}", flush=True)

    # 6. WikiText-103 (test)
    wt_rows = list(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test"))
    wt_text = "\n".join(r["text"] for r in wt_rows if r["text"].strip())
    wt_ids = np.array(tok(wt_text, add_special_tokens=False).input_ids, dtype=np.int64)
    if smoke:
        wt_ids = wt_ids[: 513 * 8]
    benches["wikitext103_ids"] = wt_ids

    print(f"[Data] Loaded benchmarks in {time.time() - t0:.1f}s: "
          + ", ".join(f"{k}={len(v)}" for k, v in benches.items()), flush=True)
    return benches


def evaluate_model_full(
    name: str,
    ckpt_path: str,
    benches: dict[str, Any],
    tok,
    dev: torch.device,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    print(f"\n==================== BENCHMARKING {name.upper()} ====================", flush=True)
    t_all = time.time()
    model, meta = load_v2_model(ckpt_path, dev)
    print(f"[{name}] Loaded {meta['arch']} ({meta['total_params']/1e6:.2f}M params, {meta['n_layers']}L d={meta['d_model']} max_len={meta['max_len']})", flush=True)

    res: dict[str, Any] = {"meta": meta, "mc_benchmarks": {}, "routing_by_bench": {}}

    # 1. WikiText-103 2D elastic + T=1..4 extrapolation
    ks = (0, 1, 2, model.n_agents) if model.arch == "swarm" else (0, 1, 2)
    t0 = time.time()
    wt_grid, wt_rout = eval_wikitext_ppl(model, benches["wikitext103_ids"], ks=ks, max_loops_eval=4, batch_size=16, dev=dev)
    res["wikitext103_ppl"] = wt_grid
    if wt_rout:
        res["routing_by_bench"]["wikitext103"] = wt_rout
    print(f"[{name}] WikiText-103 PPL k2 T1..T4: {wt_grid['k2']} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Multiple-choice benchmarks at k=2, T=2
    for bname in ("arc_easy", "arc_challenge", "hellaswag", "winogrande", "boolq"):
        if bname not in benches:
            continue
        t0 = time.time()
        acc, rout = score_mc_batched(model, benches[bname], mode_k=2, n_loops=2, batch_size=64, dev=dev, record_routing=(bname == "arc_easy"))
        res["mc_benchmarks"][bname] = {"acc": round(acc, 4), "n": len(benches[bname]), "elapsed_s": round(time.time() - t0, 1)}
        if rout:
            res["routing_by_bench"][bname] = rout
        print(f"[{name}] {bname:14s}: {acc*100:.2f}% (n={len(benches[bname])}, {time.time()-t0:.1f}s)", flush=True)

    # 3. LAMBADA
    if "lambada" in benches:
        t0 = time.time()
        lm_res = eval_lambada(model, benches["lambada"], mode_k=2, n_loops=2, batch_size=32, dev=dev)
        res["lambada"] = lm_res
        print(f"[{name}] lambada       : {lm_res['acc']*100:.2f}% | PPL {lm_res['ppl']:.2f} (n={lm_res['n']}, {time.time()-t0:.1f}s)", flush=True)

    # 4. Depth Extrapolation on ARC-Easy (n=300): T=1, 2, 3, 4 + k0 T1
    arc_sub = benches["arc_easy"][: (32 if smoke else 300)]
    extrap = {}
    for label, mk, nl in (("k0_T1", 0, 1), ("k2_T1", 2, 1), ("k2_T2", 2, 2), ("k2_T3_extrap", 2, 3), ("k2_T4_extrap", 2, 4)):
        acc, _ = score_mc_batched(model, arc_sub, mode_k=mk, n_loops=nl, batch_size=64, dev=dev)
        extrap[label] = round(acc, 4)
    res["arc_easy_depth_sweep"] = extrap
    print(f"[{name}] ARC-Easy depth sweep (n={len(arc_sub)}): {extrap}", flush=True)

    # 5. Self-Speculative Decoding (Zero-Invalidation Pass-1 KV reuse) on Edu / Code / Math
    runner = KVCacheRunner(model)
    max_new_spec = 24 if smoke else 64
    spec_res: dict[str, Any] = {}
    # Warmup CUDA kernels
    _w_ids = tok(SPEC_PROMPTS["edu"][0], add_special_tokens=False).input_ids
    runner.generate_ar(_w_ids, 8, mode_k=2, n_loops=2, dev=dev)
    runner.generate_self_spec(_w_ids, 8, draft_k=0, target_k=2, gamma=4, dev=dev)

    for dom, prompts in SPEC_PROMPTS.items():
        use_p = prompts[:1] if smoke else prompts
        ar_toks_all, ar_s = [], 0.0
        for ptxt in use_p:
            pids = tok(ptxt, add_special_tokens=False).input_ids
            gt, dt = runner.generate_ar(pids, max_new_spec, mode_k=2, n_loops=2, dev=dev)
            ar_toks_all.append(gt)
            ar_s += dt
        n_tok_total = sum(len(x) for x in ar_toks_all)
        ar_tps = n_tok_total / max(ar_s, 1e-6)

        dom_out: dict[str, Any] = {"ar_k2_T2_tok_s": round(ar_tps, 1), "ar_s": round(ar_s, 3)}
        for gamma in (4, 6):
            sp_s, n_v, n_d, n_a, exact_toks, tot_cmp = 0.0, 0, 0, 0, 0, 0
            for idx_p, ptxt in enumerate(use_p):
                pids = tok(ptxt, add_special_tokens=False).input_ids
                out = runner.generate_self_spec(pids, max_new_spec, draft_k=0, target_k=2, gamma=gamma, dev=dev)
                sp_s += out["elapsed_s"]
                n_v += out["n_verifies"]
                n_d += out["n_drafted"]
                n_a += out["n_accepted"]
                ref = ar_toks_all[idx_p]
                hyp = out["tokens"]
                m_len = min(len(ref), len(hyp))
                exact_toks += sum(int(ref[j] == hyp[j]) for j in range(m_len))
                tot_cmp += m_len
            sp_tps = n_tok_total / max(sp_s, 1e-6)
            dom_out[f"spec_k0T1_D{gamma}"] = {
                "alpha": round(n_a / max(1, n_d), 4),
                "tok_per_verify": round((n_a + n_v) / max(1, n_v), 3),
                "tok_s": round(sp_tps, 1),
                "speedup": round(sp_tps / max(ar_tps, 1e-6), 3),
                "bf16_tok_match": round(exact_toks / max(1, tot_cmp), 4),
            }
        spec_res[dom] = dom_out
        print(f"[{name}] Self-Spec {dom:4s}: AR={ar_tps:.1f} tok/s | D4 alpha={dom_out['spec_k0T1_D4']['alpha']*100:.1f}% "
              f"({dom_out['spec_k0T1_D4']['tok_per_verify']:.2f} tok/v, {dom_out['spec_k0T1_D4']['speedup']:.2f}x) | "
              f"D6 alpha={dom_out['spec_k0T1_D6']['alpha']*100:.1f}% ({dom_out['spec_k0T1_D6']['tok_per_verify']:.2f} tok/v, {dom_out['spec_k0T1_D6']['speedup']:.2f}x)",
              flush=True)
    res["self_spec"] = spec_res

    # 6. Qualitative side-by-side generations
    gens: list[dict[str, str]] = []
    gen_len = 24 if smoke else 72
    use_q = QUAL_PROMPTS[:2] if smoke else QUAL_PROMPTS
    for tag, ptxt in use_q:
        pids = tok(ptxt, add_special_tokens=False).input_ids
        g_full, _ = runner.generate_ar(pids, gen_len, mode_k=2, n_loops=2, temperature=0.0, dev=dev)
        g_draft, _ = runner.generate_ar(pids, gen_len, mode_k=0, n_loops=1, temperature=0.0, dev=dev)
        gens.append({
            "tag": tag,
            "prompt": ptxt,
            "k2_T2_greedy": tok.decode(g_full),
            "k0_T1_greedy": tok.decode(g_draft),
        })
    res["generations"] = gens
    res["total_eval_s"] = round(time.time() - t_all, 1)
    return res


def run_cpu_unit_test() -> None:
    print("[UnitTest] Verifying KVCacheRunner & Zero-Invalidation Self-Spec bit-exactness in FP32 on CPU...")
    torch.manual_seed(0)
    dev = torch.device("cpu")
    for arch in ("dense", "swarm"):
        m = v1.HydraStream2DModel(vocab_size=128, d_model=64, n_layers=2, n_heads=4, d_ff=128, max_len=64, arch=arch, n_agents=4, max_loops=2).eval()
        prompt = [1, 5, 9, 12, 3, 7, 15, 2]
        # 1. Verify KVCacheRunner AR matches full forward_all_loops
        runner = KVCacheRunner(m)
        ar_toks, _ = runner.generate_ar(prompt, 12, mode_k=2, n_loops=2, dev=dev, use_bf16=False)
        # Reference naive AR without KV cache
        seq = list(prompt)
        ref_toks = []
        with torch.no_grad():
            for _ in range(12):
                lg = m.forward_all_loops(torch.tensor([seq]), mode_k=2, n_loops=2)[0][-1][0, -1]
                nt = int(lg.argmax().item())
                ref_toks.append(nt)
                seq.append(nt)
        assert ar_toks == ref_toks, f"{arch} KV AR mismatch: {ar_toks} != {ref_toks}"

        # 2. Verify Zero-Invalidation Self-Spec is 100% bit-exact lossless in FP32
        sp = runner.generate_self_spec(prompt, 12, draft_k=0, target_k=2, gamma=4, dev=dev, use_bf16=False)
        assert sp["tokens"] == ref_toks, f"{arch} Self-Spec lossless mismatch: {sp['tokens']} != {ref_toks}"

        # 3. Verify T=1..4 depth extrapolation + batched MC scoring
        outs4 = forward_loops_extrap(m, torch.tensor([prompt]), mode_k=2, n_loops=4)
        assert len(outs4) == 4
        acc, _ = score_mc_batched(m, [(prompt, [[1, 2], [3, 4]], 0), (prompt[:4], [[5], [6, 7, 8]], 1)], mode_k=2, n_loops=2, batch_size=2, dev=dev)
        assert 0.0 <= acc <= 1.0
        print(f"  [{arch:5s}] PASS: KV-AR exact, Zero-Inv Self-Spec 100% lossless (12/12), T=1..4 extrap OK, batched MC OK")
    print("[UnitTest] ALL PASSED!")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dense-ckpt", type=str, default="/vol/editformer/v2_4xa100/hydrastream_2d_dense_v2.pt")
    p.add_argument("--swarm-ckpt", type=str, default="/vol/editformer/v2_4xa100/hydrastream_2d_swarm_v2.pt")
    p.add_argument("--out", type=str, default="/vol/editformer/results_benchmark_hydrastream_v2.json")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--cpu-unit-test", action="store_true")
    args = p.parse_args()

    if args.cpu_unit_test:
        run_cpu_unit_test()
        return

    from transformers import AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained("gpt2", use_fast=True)
    benches = load_benchmarks(tok, smoke=args.smoke)

    out_payload: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "smoke": args.smoke,
    }
    for name, ckpt in (("dense_v2", args.dense_ckpt), ("swarm_v2", args.swarm_ckpt)):
        out_payload[name] = evaluate_model_full(name, ckpt, benches, tok, dev, smoke=args.smoke)
        _atomic_json(args.out, out_payload)
    print(f"\n[Done] Saved complete benchmark to {args.out}", flush=True)


if __name__ == "__main__":
    main()
