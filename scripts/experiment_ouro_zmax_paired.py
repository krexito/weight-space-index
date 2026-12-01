"""Paired Architecture Control on Native Looped `ByteDance/Ouro-2.6B`: `z_base` (4.7 MB) vs `z_Max` (~21 MB).

Strictly isolates architecture from data by training BOTH arms on the EXACT same 7,473 `gsm8k/train`
batches in the EXACT same order (same RNG, same 400 steps, same `prose_kl=1.0` Alpaca guard):

  - Arm 0 (`base_z0`): frozen native looped `Ouro-2.6B` (48L x 4 passes, bf16, 0 MB).
  - Arm A (`z_base`, 4.70 MB FP16):
      2-layer `z-Transformer` (`d_side=128, 4 heads, d_ff=256`), reads Passes 0..1, writes Attn at
      [15, 23, 31, 39, 45] in Passes 2..3 + bounded `lm_head`.
  - Arm B (`z_max`, ~21 MB FP16):
      4-layer `z-Transformer` (`d_side=256, 8 heads, d_ff=512`), writes BOTH Attn AND MLP at
      [15, 23, 31, 39, 45], AND performs **iterative pass-by-pass re-reading**:
        * Read Passes 0..1 -> `z_p2` -> steers Attn+MLP in Pass 2
        * Re-read Pass 2 post-norm -> `refine_block(z_p2 + reread_proj(h_p2))` -> `z_p3` -> steers Attn+MLP in Pass 3 + `lm_head`.
      Passes 0..1 remain 100% bit-identical (`hydra == 1.0`).

Evaluates paired bootstrap 95% CI on `n=100` held-out GSM8K (generation) + `n=200` GSM8K NLL,
`n=200` ARC-Challenge, and `40` WikiText-2 across native passes 1..4.
"""
from __future__ import annotations

import argparse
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
import experiment_ouro_modular_z_transformer as om  # noqa: E402
import experiment_qwen3b_marlin_zshield as mz  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402
import experiment_qwen3b_side_transformer_loop as st  # noqa: E402


def _atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def paired_bootstrap_ci(a: list[int], b: list[int], n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Paired bootstrap 95% CI for mean(a - b) in percentage points."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    diff = va - vb
    wins = int((diff > 0).sum())
    losses = int((diff < 0).sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "delta_pts": round(float(diff.mean() * 100.0), 2),
        "ci95_pts": [round(float(lo), 2), round(float(hi), 2)],
        "wins": wins,
        "losses": losses,
    }


class OuroZMaxIterativeBus(nn.Module):
    """4-layer d=256 `z-Transformer` with Attn+MLP steering AND iterative Pass-2 re-reading."""

    def __init__(
        self,
        d_model: int,
        write_layers: list[int],
        *,
        d_side: int = 256,
        n_side_layers: int = 4,
        n_heads: int = 8,
        d_ff: int = 512,
        z_cap: float = 3.5,
        logit_cap: float = 12.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.read_passes = (0, 1)
        self.write_passes = (2, 3)
        self.write_layers = list(int(l) for l in write_layers)
        self.d_side = int(d_side)
        self.z_cap = float(z_cap)
        self.logit_cap = float(logit_cap)

        # Stage 1: Read Passes 0 & 1 -> 4-layer causal Side Transformer -> z_p2
        self.tap_projs = nn.ModuleList(
            [nn.Sequential(zs.RMSNorm(d_model), nn.Linear(d_model, d_side, bias=False)) for _ in self.read_passes]
        )
        self.side_blocks = nn.ModuleList(
            [st._SideTransformerBlock(d_side, n_heads=n_heads, d_ff=d_ff) for _ in range(n_side_layers)]
        )
        self.side_norm = zs.RMSNorm(d_side)

        # Stage 2 (Iterative Re-Read): Read Pass 2 post-norm -> refine z_p2 -> z_p3
        self.reread_proj = nn.Sequential(zs.RMSNorm(d_model), nn.Linear(d_model, d_side, bias=False))
        self.refine_block = st._SideTransformerBlock(d_side, n_heads=n_heads, d_ff=d_ff)
        self.refine_norm = zs.RMSNorm(d_side)

        # Steering writers: BOTH Attn AND MLP at write_layers, plus per-pass modulation & lm_head
        self.pass_projs = nn.ModuleList([nn.Linear(d_side, d_side, bias=False) for _ in self.write_passes])
        self.attn_writers = nn.ModuleList([nn.Linear(d_side, d_model, bias=False) for _ in self.write_layers])
        self.mlp_writers = nn.ModuleList([nn.Linear(d_side, d_model, bias=False) for _ in self.write_layers])
        self.out_proj = nn.Linear(d_side, d_model, bias=False)

        for tp in self.tap_projs:
            nn.init.normal_(tp[1].weight, std=0.02)
        nn.init.normal_(self.reread_proj[1].weight, std=0.02)
        for blk in list(self.side_blocks) + [self.refine_block]:
            nn.init.normal_(blk.attn.o_proj.weight, std=0.02 / math.sqrt(max(1, n_side_layers)))
            nn.init.normal_(blk.mlp.down_proj.weight, std=0.02 / math.sqrt(max(1, n_side_layers)))
        for pp in self.pass_projs:
            nn.init.zeros_(pp.weight)
        for aw in self.attn_writers:
            nn.init.zeros_(aw.weight)
        for mw in self.mlp_writers:
            nn.init.zeros_(mw.weight)
        nn.init.zeros_(self.out_proj.weight)

    def _pos_ids(self, T_q: int, device: torch.device, key_padding_mask: torch.Tensor | None) -> torch.Tensor:
        if key_padding_mask is not None:
            return (key_padding_mask.long().cumsum(dim=1) - 1).clamp_min(0)
        return torch.arange(T_q, device=device, dtype=torch.long)

    def compute_z_p2(self, pass_hiddens: list[torch.Tensor], *, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        z = None
        for tp, h in zip(self.tap_projs, pass_hiddens):
            dz = tp(h.float())
            z = dz if z is None else (z + dz)
        assert z is not None
        pos = self._pos_ids(z.shape[1], z.device, key_padding_mask)
        for blk in self.side_blocks:
            z, _ = blk(z, pos_ids=pos, key_padding_mask=key_padding_mask, kv_cache=None)
        return self.side_norm(z)

    def compute_z_p3(self, z_p2: torch.Tensor, h_p2: torch.Tensor, *, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        z = z_p2 + self.reread_proj(h_p2.float())
        pos = self._pos_ids(z.shape[1], z.device, key_padding_mask)
        z, _ = self.refine_block(z, pos_ids=pos, key_padding_mask=key_padding_mask, kv_cache=None)
        return self.refine_norm(z)

    def pass_z_capped(self, z: torch.Tensor, write_pass_slot: int) -> torch.Tensor:
        zp = z + self.pass_projs[write_pass_slot](z)
        return self.z_cap * torch.tanh(zp / self.z_cap)

    def cap_z(self, z: torch.Tensor) -> torch.Tensor:
        return self.z_cap * torch.tanh(z / self.z_cap)

    def attn_delta(self, write_idx: int, z_capped: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return self.attn_writers[write_idx](z_capped).to(dtype)

    def mlp_delta(self, write_idx: int, z_capped: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return self.mlp_writers[write_idx](z_capped).to(dtype)

    def delta_logits(self, z_capped: torch.Tensor, lm_head: nn.Module) -> torch.Tensor:
        dh = self.out_proj(z_capped).to(lm_head.weight.dtype)
        dl = F.linear(dh, lm_head.weight).float()
        return self.logit_cap * torch.tanh(dl / self.logit_cap)

    def size_mb_fp16(self) -> float:
        return round(sum(p.numel() for p in self.parameters()) * 2 / (1024 * 1024), 3)


class OuroZMaxWrapper:
    """Hooks Ouro's native passes 0..3 with iterative Pass-2 re-read and Attn+MLP steering."""

    def __init__(
        self,
        model: nn.Module,
        bus: OuroZMaxIterativeBus,
        *,
        z_scale: float = 1.0,
        record_pass_norms: bool = False,
    ) -> None:
        self.model = model
        self.bus = bus
        self.z_scale = float(z_scale)
        self.record_pass_norms = bool(record_pass_norms)
        self._hooks: list = []
        self._pass_idx = 0
        self._read_buf: dict[int, torch.Tensor] = {}
        self._z_by_slot: dict[int, torch.Tensor] = {}
        self._z_capped_by_slot: dict[int, torch.Tensor] = {}
        self._attn_mask_2d: torch.Tensor | None = None
        self.pass_norm_outs: list[torch.Tensor] = []

    def __enter__(self) -> "OuroZMaxWrapper":
        write_pass_to_slot = {p: i for i, p in enumerate(self.bus.write_passes)}
        write_layer_to_idx = {l: i for i, l in enumerate(self.bus.write_layers)}

        def _pre_model(_m, args, kwargs):
            self._pass_idx = 0
            self._read_buf.clear()
            self._z_by_slot.clear()
            self._z_capped_by_slot.clear()
            self.pass_norm_outs.clear()
            am = kwargs.get("attention_mask", None)
            self._attn_mask_2d = am if (isinstance(am, torch.Tensor) and am.ndim == 2) else None

        self._hooks.append(self.model.register_forward_pre_hook(_pre_model, with_kwargs=True))

        def _norm_hook(_m, _i, out):
            p = self._pass_idx
            h = out[0] if isinstance(out, tuple) else out
            if self.record_pass_norms:
                self.pass_norm_outs.append(h.detach())
            kpm = None
            if self._attn_mask_2d is not None and self._attn_mask_2d.shape[1] == h.shape[1]:
                kpm = (self._attn_mask_2d.to(h.device) > 0)
            if p in (0, 1):
                self._read_buf[p] = h.detach()
                if p == 1 and len(self._read_buf) == 2:
                    z_p2 = self.bus.compute_z_p2([self._read_buf[0], self._read_buf[1]], key_padding_mask=kpm) * self.z_scale
                    self._read_buf.clear()
                    self._z_by_slot[0] = z_p2
            elif p == 2 and 0 in self._z_by_slot:
                # Iterative re-read: feed Pass 2's output into refine_block to compute z_p3 for Pass 3!
                z_p3 = self.bus.compute_z_p3(self._z_by_slot[0], h, key_padding_mask=kpm) * self.z_scale
                self._z_by_slot[1] = z_p3
            self._pass_idx += 1

        self._hooks.append(self.model.model.norm.register_forward_hook(_norm_hook))

        layers = self.model.model.layers
        for li, wi in write_layer_to_idx.items():
            def _mk_hook(w_idx: int, is_mlp: bool):
                def _h(_m, _i, out):
                    if self.z_scale == 0.0:
                        return out
                    slot = write_pass_to_slot.get(self._pass_idx, None)
                    if slot is None or slot not in self._z_by_slot:
                        return out
                    if slot not in self._z_capped_by_slot:
                        self._z_capped_by_slot[slot] = self.bus.pass_z_capped(self._z_by_slot[slot], slot)
                    zc = self._z_capped_by_slot[slot]
                    h0 = out[0] if isinstance(out, tuple) else out
                    zc_s = zc[:, -h0.shape[1]:, :]
                    delta = self.bus.mlp_delta(w_idx, zc_s, h0.dtype) if is_mlp else self.bus.attn_delta(w_idx, zc_s, h0.dtype)
                    if isinstance(out, tuple):
                        return (h0 + delta,) + out[1:]
                    return h0 + delta
                return _h

            self._hooks.append(layers[li].self_attn.register_forward_hook(_mk_hook(wi, False)))
            self._hooks.append(layers[li].mlp.register_forward_hook(_mk_hook(wi, True)))

        lm_head = self.model.lm_head

        def _head_hook(_m, _i, out):
            if self.z_scale == 0.0:
                return out
            z_final = self._z_by_slot.get(1, self._z_by_slot.get(0, None))
            if z_final is None:
                return out
            zc = self.bus.cap_z(z_final)[:, -out.shape[1]:, :]
            dl = self.bus.delta_logits(zc, lm_head).to(out.dtype)
            return out + dl

        self._hooks.append(lm_head.register_forward_hook(_head_hook))
        return self

    def __exit__(self, *exc) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._read_buf.clear()
        self._z_by_slot.clear()
        self._z_capped_by_slot.clear()


def _train_paired(
    model: nn.Module,
    tok,
    bus: nn.Module,
    wrapper_cls,
    pairs: list[tuple[str, str]],
    prose_pool: list[str],
    *,
    steps: int,
    bs: int = 4,
    grad_accum: int = 2,
    lr: float = 1.2e-3,
    prose_kl: float = 1.0,
    max_ans_tok: int = 192,
    tag: str = "arm",
    seed: int = 777,
) -> dict[str, Any]:
    """Trains `bus` on the EXACT deterministic batch sequence determined by `seed`."""
    dev = next(model.parameters()).device
    rng = random.Random(seed)
    prose_rng = random.Random(seed + 1000)
    torch.manual_seed(seed)
    eos_tail = [tok.eos_token_id] if tok.eos_token_id is not None else []

    tok_pairs = []
    for p, a in pairs:
        pi = om._encode_prompt(tok, p, max_len=192)
        ai = tok(" " + a.strip(), add_special_tokens=False).input_ids[:max_ans_tok] + eos_tail
        if len(ai) >= 2:
            tok_pairs.append((pi, ai))

    prose_ids = [tok(t, add_special_tokens=False).input_ids[:128] for t in prose_pool]
    prose_ids = [x for x in prose_ids if len(x) >= 16]

    opt = torch.optim.AdamW(bus.parameters(), lr=lr, weight_decay=0.02)
    warmup = min(25, max(1, steps // 10))

    def _lr_lambda(st_i: int) -> float:
        if st_i < warmup:
            return float(st_i + 1) / float(warmup)
        prog = float(st_i - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda) if steps > warmup else None

    bus.train()
    losses, kls = [], []
    t0 = time.time()

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        with wrapper_cls(model, bus):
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
                logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits.float()
                loss = F.cross_entropy(logits[:, :-1][mask], inp[:, 1:][mask]) / float(grad_accum)
                loss.backward()
                step_loss += float(loss.item())

        kl_val = 0.0
        if prose_kl > 0.0 and prose_ids:
            p_chunk = prose_rng.choices(prose_ids, k=min(4, len(prose_ids)))
            Lp = max(len(x) for x in p_chunk)
            p_inp = torch.full((len(p_chunk), Lp), tok.pad_token_id, dtype=torch.long, device=dev)
            p_att = torch.zeros((len(p_chunk), Lp), dtype=torch.long, device=dev)
            p_mask = torch.zeros((len(p_chunk), Lp - 1), dtype=torch.bool, device=dev)
            for j, x in enumerate(p_chunk):
                p_inp[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=dev)
                p_att[j, : len(x)] = 1
                p_mask[j, : len(x) - 1] = True
            with torch.no_grad():
                base_logp = F.log_softmax(
                    model(input_ids=p_inp, attention_mask=p_att, use_cache=False).logits[:, :-1].float(), dim=-1
                )
            with wrapper_cls(model, bus):
                bus_logp = F.log_softmax(
                    model(input_ids=p_inp, attention_mask=p_att, use_cache=False).logits[:, :-1].float(), dim=-1
                )
            kl = F.kl_div(bus_logp[p_mask], base_logp[p_mask], log_target=True, reduction="batchmean")
            (prose_kl * kl).backward()
            kl_val = float(kl.item())

        torch.nn.utils.clip_grad_norm_(bus.parameters(), 1.0)
        opt.step()
        if sched is not None:
            sched.step()
        losses.append(step_loss)
        kls.append(kl_val)
        if step in (1, steps // 2, steps) or step % 80 == 0:
            print(f"  [{tag}] step {step}/{steps} loss={step_loss:.4f} prose_kl={kl_val:.4f} ({time.time() - t0:.1f}s)", flush=True)

    bus.eval()
    return {
        "final_loss": round(float(np.mean(losses[-25:])), 4),
        "final_prose_kl": round(float(np.mean(kls[-25:])), 5),
        "train_s": round(time.time() - t0, 1),
        "size_mb_fp16": bus.size_mb_fp16(),
        "n_train_pairs": len(tok_pairs),
    }


@torch.no_grad()
def _eval_tf_generic(
    model: nn.Module,
    tok,
    bus: nn.Module | None,
    wrapper_cls,
    gsm_tf: list[tuple[list[int], int]],
    arc_items: list[dict[str, Any]],
    wiki_rows: list[list[int]],
    bs: int = 16,
) -> dict[str, Any]:
    dev = next(model.parameters()).device
    lm_head = model.lm_head
    n_passes = int(getattr(model.model, "total_ut_steps", 4))

    def _run_tf(rows: list[list[int]], starts: list[int]) -> tuple[np.ndarray, np.ndarray]:
        lp_all = np.zeros((len(rows), n_passes), dtype=np.float64)
        n_all = np.zeros(len(rows), dtype=np.float64)
        for s in range(0, len(rows), bs):
            sub_r = rows[s : s + bs]
            sub_st = starts[s : s + bs]
            L = max(len(x) for x in sub_r)
            inp = torch.full((len(sub_r), L), tok.pad_token_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(sub_r), L), dtype=torch.long, device=dev)
            for j, x in enumerate(sub_r):
                inp[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=dev)
                att[j, : len(x)] = 1

            pass_hs: list[torch.Tensor] = []
            dl_by_pass: dict[int, torch.Tensor] = {}
            if bus is not None:
                with wrapper_cls(model, bus, record_pass_norms=True) as w:
                    _ = model(input_ids=inp, attention_mask=att, use_cache=False)
                    pass_hs = list(w.pass_norm_outs)
                    if hasattr(w, "_z_by_slot"):
                        if 0 in w._z_by_slot:
                            dl_by_pass[2] = bus.delta_logits(bus.cap_z(w._z_by_slot[0]), lm_head)
                        if 1 in w._z_by_slot:
                            dl_by_pass[3] = bus.delta_logits(bus.cap_z(w._z_by_slot[1]), lm_head)
                    elif getattr(w, "_z_raw", None) is not None:
                        dl = bus.delta_logits(bus.cap_z(w._z_raw), lm_head)
                        dl_by_pass[2] = dl
                        dl_by_pass[3] = dl
            else:
                def _nh(_m, _i, out):
                    h = out[0] if isinstance(out, tuple) else out
                    pass_hs.append(h.detach())
                hd = model.model.norm.register_forward_hook(_nh)
                try:
                    _ = model(input_ids=inp, attention_mask=att, use_cache=False)
                finally:
                    hd.remove()

            for k in range(min(n_passes, len(pass_hs))):
                logits = lm_head(pass_hs[k]).float()
                if k in dl_by_pass:
                    logits = logits + dl_by_pass[k]
                logp = F.log_softmax(logits[:, :-1], dim=-1)
                tgt = inp[:, 1:]
                tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                for j, (x, st_i) in enumerate(zip(sub_r, sub_st)):
                    end_i = len(x) - 1
                    st_c = max(0, st_i - 1)
                    if end_i > st_c:
                        lp_all[s + j, k] = float(tok_lp[j, st_c:end_i].sum().item())
                        n_all[s + j] = float(end_i - st_c)
        return lp_all, n_all

    g_lp, g_n = _run_tf([r for r, _ in gsm_tf], [st_i for _, st_i in gsm_tf])
    gsm_nll = (-g_lp / np.maximum(g_n[:, None], 1.0)).mean(axis=0)
    w_lp, w_n = _run_tf(wiki_rows, [1] * len(wiki_rows))
    wiki_ppl = np.exp(-w_lp.sum(axis=0) / max(w_n.sum(), 1.0))

    arc_rows, arc_st, arc_map = [], [], []
    for qi, it in enumerate(arc_items):
        for lab, ids, st_i in it["choices"]:
            arc_rows.append(ids)
            arc_st.append(st_i)
            arc_map.append((qi, lab))
    a_lp, a_n = _run_tf(arc_rows, arc_st)
    arc_acc = np.zeros(n_passes, dtype=np.float64)
    for k in range(n_passes):
        hits = 0
        for qi, it in enumerate(arc_items):
            idxs = [i for i, (q_idx, _) in enumerate(arc_map) if q_idx == qi]
            scores = [a_lp[i, k] / max(a_n[i], 1.0) for i in idxs]
            best_lab = arc_map[idxs[int(np.argmax(scores))]][1]
            hits += int(best_lab == it["gold"])
        arc_acc[k] = hits / max(1, len(arc_items))

    return {
        f"pass_{k + 1}": {
            "gsm_nll": round(float(gsm_nll[k]), 4),
            "arc_acc_norm": round(float(arc_acc[k]), 4),
            "wiki_ppl": round(float(wiki_ppl[k]), 3),
        }
        for k in range(n_passes)
    }


@torch.no_grad()
def _eval_gsm_gen(model: nn.Module, tok, qs: list[str], golds: list[Any], max_new: int, bs: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    outs = om._gen_ouro(model, tok, qs, max_new=max_new, bs=bs)
    dt = max(time.perf_counter() - t0, 1e-6)
    hits = [int(zs._extract_gsm8k_num(a) == g and g is not None) for a, g in zip(outs, golds)]
    ntok = sum(len(tok(x, add_special_tokens=False).input_ids) for x in outs)
    res: dict[str, Any] = {
        "gsm8k_acc": round(float(np.mean(hits)), 4),
        "gsm8k_k": f"{sum(hits)}/{len(hits)}",
        "gsm8k_tok_s": round(ntok / dt, 1),
        "gen_s": round(dt, 1),
        "hits": hits,
    }
    if len(hits) >= 40:
        res["gsm8k_first40_acc"] = round(float(np.mean(hits[:40])), 4)
        res["gsm8k_first40_k"] = f"{sum(hits[:40])}/40"
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-2.6B")
    ap.add_argument("--out", default="benchmarks/editformer/results_ouro26b_zmax_paired.json")
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--gen-bs", type=int, default=32)
    ap.add_argument("--gsm-max-new", type=int, default=160)
    ap.add_argument("--prose-kl", type=float, default=1.0)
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
    vram_base = mz._gpu_vram_gb()
    d_model = int(model.config.hidden_size)
    print(f"Loaded frozen native looped {a.model} (d={d_model}, VRAM={vram_base['allocated_gb']} GB)", flush=True)

    # Full 7,473 gsm8k/train pool (strictly disjoint from gsm8k/test!)
    df_g_tr = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_g_te = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    math_train_pairs = list(
        zip(
            [str(x) for x in df_g_tr["question"]],
            [re.sub(r"<<[^>]*>>", "", str(x)).strip() for x in df_g_tr["answer"]],
        )
    )

    ds_alp = load_dataset("tatsu-lab/alpaca", split="train[:1000]")
    prose_pool = [str(r["output"]).strip() for r in ds_alp if len(str(r["output"]).strip()) > 20][200:900]

    n_tf_gsm = 8 if a.smoke else 200
    n_tf_arc = 12 if a.smoke else 200
    n_tf_wiki = 6 if a.smoke else 40
    n_gen_gsm = 8 if a.smoke else 100
    gsm_max_new = 16 if a.smoke else a.gsm_max_new
    steps = 10 if a.smoke else a.steps

    gsm_tf = []
    for q, ans in zip(df_g_te["question"][:n_tf_gsm], df_g_te["answer"][:n_tf_gsm]):
        p_ids = om._encode_prompt(tok, str(q), max_len=192)
        t_ids = tok(" " + re.sub(r"<<[^>]*>>", "", str(ans)).strip(), add_special_tokens=False).input_ids[:160]
        gsm_tf.append((p_ids + t_ids, len(p_ids)))

    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test").shuffle(seed=42).select(range(n_tf_arc))
    arc_items = []
    for r in arc_ds:
        p_ids = tok(f"Question: {r['question']}\nAnswer:", add_special_tokens=False).input_ids
        ch = [(lab, p_ids + tok(" " + txt, add_special_tokens=False).input_ids, len(p_ids)) for lab, txt in zip(r["choices"]["label"], r["choices"]["text"])]
        arc_items.append({"choices": ch, "gold": r["answerKey"]})

    wk = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wiki_rows = [
        tok(t.strip(), add_special_tokens=False).input_ids[:192]
        for t in wk["text"]
        if len(t.strip()) > 400 and not t.strip().startswith("=")
    ][:n_tf_wiki]

    test_gsm_q = [str(x) for x in df_g_te["question"][48 : 48 + n_gen_gsm]]
    test_gsm_gold = [zs._extract_gsm8k_num(str(x)) for x in df_g_te["answer"][48 : 48 + n_gen_gsm]]
    write_layers = [15, 23, 31, 39, 45]

    arms: dict[str, dict] = {}
    train_stats: dict[str, dict] = {}

    # Arm 0: base_z0
    ck0 = ckpt_dir / "base_z0.json"
    if ck0.exists():
        arms["base_z0"] = json.loads(ck0.read_text(encoding="utf-8"))
        print("[base_z0] loaded checkpoint", flush=True)
    else:
        tf_m = _eval_tf_generic(model, tok, None, None, gsm_tf, arc_items, wiki_rows, bs=16)
        gen_m = _eval_gsm_gen(model, tok, test_gsm_q, test_gsm_gold, gsm_max_new, bs=a.gen_bs)
        arms["base_z0"] = {"native_passes": tf_m, "gen": gen_m}
        _atomic_json(ck0, arms["base_z0"])
        print(f"  [base_z0] gsm={gen_m['gsm8k_k']} ({gen_m['gsm8k_acc']}) P4={tf_m['pass_4']}", flush=True)

    arm_specs = [
        ("z_base", "base", 1.5e-3),
        ("z_max", "max", 5e-4),
    ]
    for arm_name, kind, lr in arm_specs:
        ck = ckpt_dir / f"{arm_name}.json"
        if ck.exists():
            saved = json.loads(ck.read_text(encoding="utf-8"))
            arms[arm_name] = saved["metrics"]
            train_stats[arm_name] = saved["train"]
            print(f"[{arm_name}] loaded checkpoint", flush=True)
            continue

        if kind == "base":
            bus = om.OuroSplitPassZTransformer(
                d_model, write_layers, read_passes=(0, 1), write_passes=(2, 3),
                d_side=128, n_side_layers=2, n_heads=4, d_ff=256,
            ).to(dev)
            w_cls = om.OuroNativeZWrapper
        else:
            bus = OuroZMaxIterativeBus(
                d_model, write_layers, d_side=256, n_side_layers=4, n_heads=8, d_ff=512,
            ).to(dev)
            w_cls = OuroZMaxWrapper

        print(f"\n[{arm_name}] Training {bus.size_mb_fp16()} MB FP16 ({steps} steps, lr={lr}, prose_kl={a.prose_kl}, {len(math_train_pairs)} train pairs)...", flush=True)
        # EXACT SAME seed=777 for BOTH arms -> identical math & prose batches in identical order!
        tr = _train_paired(
            model, tok, bus, w_cls, math_train_pairs, prose_pool,
            steps=steps, bs=4, grad_accum=2, lr=lr, prose_kl=a.prose_kl,
            max_ans_tok=192, tag=arm_name, seed=777,
        )
        train_stats[arm_name] = tr
        tf_m = _eval_tf_generic(model, tok, bus, w_cls, gsm_tf, arc_items, wiki_rows, bs=16)
        with w_cls(model, bus):
            gen_m = _eval_gsm_gen(model, tok, test_gsm_q, test_gsm_gold, gsm_max_new, bs=a.gen_bs)
        arms[arm_name] = {"native_passes": tf_m, "gen": gen_m}
        _atomic_json(ck, {"train": tr, "metrics": arms[arm_name]})
        print(f"  [{arm_name}] gsm={gen_m['gsm8k_k']} ({gen_m['gsm8k_acc']}) P4={tf_m['pass_4']}", flush=True)

        del bus
        gc.collect()
        torch.cuda.empty_cache()

    paired = {
        "z_max_vs_z_base": paired_bootstrap_ci(arms["z_max"]["gen"]["hits"], arms["z_base"]["gen"]["hits"]),
        "z_max_vs_base_z0": paired_bootstrap_ci(arms["z_max"]["gen"]["hits"], arms["base_z0"]["gen"]["hits"]),
        "z_base_vs_base_z0": paired_bootstrap_ci(arms["z_base"]["gen"]["hits"], arms["base_z0"]["gen"]["hits"]),
    }

    # Strip per-item hit arrays from summary copy? Keep compact!
    out = {
        "model": a.model,
        "n_train_pairs": len(math_train_pairs),
        "steps": steps,
        "prose_kl": a.prose_kl,
        "vram_gb": vram_base,
        "train": train_stats,
        "arms": {k: {"native_passes": v["native_passes"], "gen": {gk: gv for gk, gv in v["gen"].items() if gk != "hits"}} for k, v in arms.items()},
        "paired_gsm8k": paired,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(out_path, out)
    print(f"\nPaired GSM8K (n={n_gen_gsm}): {json.dumps(paired)}", flush=True)
    print(f"Done in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
