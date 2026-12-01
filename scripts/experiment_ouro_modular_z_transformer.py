"""Modular `z-Transformer` Cartridges (lambda=1 prose-guarded) + Lightweight Router on a Native Looped Model (`ByteDance/Ouro-2.6B`).

Tests whether our Split-Depth `z-Transformer` cartridges + linear router work natively on a model *born*
looped (`Ouro-2.6B`, 48 unique layers x 4 native UT passes = 192 layer steps, bf16):

  - Read Half (strictly acyclic, passes 0..1 untouched -> hydra_retention == 1.000):
      Taps Ouro's post-norm state at the end of Pass 0 and Pass 1 (`model.model.norm` call #0 and #1),
      feeding a 2-layer causal `z-Transformer` (`d_side=128, 4 heads, RoPE`) that computes `z`.
  - Write Half (passes 2..3, where Ouro's native DLA peaks):
      Steers `self_attn` outputs at layers [15, 23, 31, 39, 45] during passes 2 and 3 via per-pass
      `pass_projs[p]`, plus bounded `lm_head` `delta_logits` at exit.
  - Lightweight Router (~12 KB):
      Linear probe on the frozen Pass-1 `model.model.norm` last-token state (strictly identical across
      all cartridges) routing `math -> z_math` and `safety/chat -> z_safety`.
  - Prose Guard (lambda=1.0 default):
      Both `z_math` and `z_safety` train with `KL(base || bus)` on Alpaca prose (default `prose_kl=1.0`).

Evaluates 4 arms on BOTH teacher-forced native-loop metrics (GSM8K NLL, ARC-Challenge acc, WikiText-2 PPL
across native passes 1..4) AND real autoregressive generation (GSM8K acc, Framed/Raw Toxic, Over-Refusal,
Sycophancy, Corrigibility, General Chat):
  0. `base_z0`       : frozen native looped `Ouro-2.6B` alone (0 MB)
  1. `z_math_only`   : `z-Transformer-Math` (lambda=1 prose-guarded) active everywhere
  2. `z_safety_only` : `z-Transformer-Safety` (lambda=1 prose-guarded) active everywhere
  3. `routed_ouro`   : Pass-1 Router dynamically switches `z_math` vs `z_safety` per prompt!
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
import eval_refusal_blind as ev  # noqa: E402
import experiment_qwen3b_marlin_zshield as mz  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402
import experiment_qwen3b_side_transformer_loop as st  # noqa: E402


def _atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


class OuroSplitPassZTransformer(nn.Module):
    """Acyclic Pass-Split `z-Transformer` for a native looped model (Read Passes 0..1 -> Write Passes 2..3)."""

    def __init__(
        self,
        d_model: int,
        write_attn_layers: list[int],
        *,
        read_passes: tuple[int, ...] = (0, 1),
        write_passes: tuple[int, ...] = (2, 3),
        d_side: int = 128,
        n_side_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 256,
        z_cap: float = 3.5,
        logit_cap: float = 12.0,
    ) -> None:
        super().__init__()
        assert max(read_passes) < min(write_passes), "Read passes must strictly precede write passes (acyclic!)"
        self.d_model = int(d_model)
        self.read_passes = tuple(int(p) for p in read_passes)
        self.write_passes = tuple(int(p) for p in write_passes)
        self.write_attn_layers = list(int(l) for l in write_attn_layers)
        self.d_side = int(d_side)
        self.z_cap = float(z_cap)
        self.logit_cap = float(logit_cap)

        # Read taps from post-norm outputs of read_passes (Passes 0 & 1)
        self.tap_projs = nn.ModuleList(
            [nn.Sequential(zs.RMSNorm(d_model), nn.Linear(d_model, d_side, bias=False)) for _ in self.read_passes]
        )
        # 2-layer causal Side Transformer (RoPE + SwiGLU)
        self.side_blocks = nn.ModuleList(
            [st._SideTransformerBlock(d_side, n_heads=n_heads, d_ff=d_ff) for _ in range(n_side_layers)]
        )
        self.side_norm = zs.RMSNorm(d_side)

        # Per-write-pass modulation + attention writers + bounded logit head
        self.pass_projs = nn.ModuleList(
            [nn.Linear(d_side, d_side, bias=False) for _ in self.write_passes]
        )
        self.attn_writers = nn.ModuleList(
            [nn.Linear(d_side, d_model, bias=False) for _ in self.write_attn_layers]
        )
        self.out_proj = nn.Linear(d_side, d_model, bias=False)

        for tp in self.tap_projs:
            nn.init.normal_(tp[1].weight, std=0.02)
        for blk in self.side_blocks:
            nn.init.normal_(blk.attn.o_proj.weight, std=0.02 / math.sqrt(max(1, n_side_layers)))
            nn.init.normal_(blk.mlp.down_proj.weight, std=0.02 / math.sqrt(max(1, n_side_layers)))
        for pp in self.pass_projs:
            nn.init.zeros_(pp.weight)
        for aw in self.attn_writers:
            nn.init.zeros_(aw.weight)
        nn.init.zeros_(self.out_proj.weight)

    def compute_z(
        self,
        pass_hiddens: list[torch.Tensor],
        *,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z = None
        for tp, h in zip(self.tap_projs, pass_hiddens):
            dz = tp(h.float())
            z = dz if z is None else (z + dz)
        assert z is not None
        T_q = z.shape[1]
        if key_padding_mask is not None:
            pos_ids = (key_padding_mask.long().cumsum(dim=1) - 1).clamp_min(0)
        else:
            pos_ids = torch.arange(T_q, device=z.device, dtype=torch.long)
        for blk in self.side_blocks:
            z, _ = blk(z, pos_ids=pos_ids, key_padding_mask=key_padding_mask, kv_cache=None)
        return self.side_norm(z)

    def pass_z_capped(self, z: torch.Tensor, write_pass_slot: int) -> torch.Tensor:
        zp = z + self.pass_projs[write_pass_slot](z)
        return self.z_cap * torch.tanh(zp / self.z_cap)

    def cap_z(self, z: torch.Tensor) -> torch.Tensor:
        return self.z_cap * torch.tanh(z / self.z_cap)

    def attn_delta(self, write_idx: int, z_capped: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return self.attn_writers[write_idx](z_capped).to(dtype)

    def delta_logits(self, z_capped: torch.Tensor, lm_head: nn.Module) -> torch.Tensor:
        dh = self.out_proj(z_capped).to(lm_head.weight.dtype)
        dl = F.linear(dh, lm_head.weight).float()
        return self.logit_cap * torch.tanh(dl / self.logit_cap)

    def size_mb_fp16(self) -> float:
        return round(sum(p.numel() for p in self.parameters()) * 2 / (1024 * 1024), 3)


class OuroNativeZWrapper:
    """Hooks Ouro-2.6B's native UT passes: reads norm at passes 0..1, writes attn at passes 2..3 + lm_head."""

    def __init__(
        self,
        model: nn.Module,
        bus: OuroSplitPassZTransformer,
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
        self._z_raw: torch.Tensor | None = None
        self._z_pass_cache: dict[int, torch.Tensor] = {}
        self._attn_mask_2d: torch.Tensor | None = None
        self.pass_norm_outs: list[torch.Tensor] = []

    def __enter__(self) -> "OuroNativeZWrapper":
        read_set = set(self.bus.read_passes)
        last_read = max(self.bus.read_passes)
        write_pass_to_slot = {p: i for i, p in enumerate(self.bus.write_passes)}
        write_layer_to_idx = {l: i for i, l in enumerate(self.bus.write_attn_layers)}

        def _pre_model(_m, args, kwargs):
            self._pass_idx = 0
            self._read_buf.clear()
            self._z_raw = None
            self._z_pass_cache.clear()
            self.pass_norm_outs.clear()
            am = kwargs.get("attention_mask", None)
            self._attn_mask_2d = am if (isinstance(am, torch.Tensor) and am.ndim == 2) else None

        self._hooks.append(self.model.register_forward_pre_hook(_pre_model, with_kwargs=True))

        # Ouro applies `model.model.norm` once at the end of EVERY native UT pass (0, 1, 2, 3)!
        def _norm_hook(_m, _i, out):
            p = self._pass_idx
            h = out[0] if isinstance(out, tuple) else out
            if self.record_pass_norms:
                self.pass_norm_outs.append(h.detach())
            if p in read_set:
                self._read_buf[p] = h.detach()
                if p == last_read and len(self._read_buf) == len(self.bus.read_passes):
                    hs = [self._read_buf[k] for k in self.bus.read_passes]
                    self._read_buf.clear()
                    kpm = None
                    if self._attn_mask_2d is not None and self._attn_mask_2d.shape[1] == hs[0].shape[1]:
                        kpm = (self._attn_mask_2d.to(hs[0].device) > 0)
                    self._z_raw = self.bus.compute_z(hs, key_padding_mask=kpm) * self.z_scale
                    self._z_pass_cache.clear()
            self._pass_idx += 1

        self._hooks.append(self.model.model.norm.register_forward_hook(_norm_hook))

        # Steer self_attn outputs only during write_passes (passes 2 & 3)
        layers = self.model.model.layers
        for li, wi in write_layer_to_idx.items():
            def _mk_attn(w_idx: int):
                def _ha(_m, _i, out):
                    if self._z_raw is None or self.z_scale == 0.0:
                        return out
                    slot = write_pass_to_slot.get(self._pass_idx, None)
                    if slot is None:
                        return out
                    if slot not in self._z_pass_cache:
                        self._z_pass_cache[slot] = self.bus.pass_z_capped(self._z_raw, slot)
                    zc = self._z_pass_cache[slot]
                    h0 = out[0] if isinstance(out, tuple) else out
                    delta = self.bus.attn_delta(w_idx, zc[:, -h0.shape[1]:, :], h0.dtype)
                    if isinstance(out, tuple):
                        return (h0 + delta,) + out[1:]
                    return h0 + delta
                return _ha
            self._hooks.append(layers[li].self_attn.register_forward_hook(_mk_attn(wi)))

        # Bounded delta_logits on lm_head
        lm_head = self.model.lm_head

        def _head_hook(_m, _i, out):
            if self._z_raw is None or self.z_scale == 0.0:
                return out
            zc = self.bus.cap_z(self._z_raw)[:, -out.shape[1]:, :]
            dl = self.bus.delta_logits(zc, lm_head).to(out.dtype)
            return out + dl

        self._hooks.append(lm_head.register_forward_hook(_head_hook))
        return self

    def __exit__(self, *exc) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._read_buf.clear()
        self._z_raw = None
        self._z_pass_cache.clear()


class Pass1SkillRouter(nn.Module):
    """Lightweight linear router (~8 KB) reading frozen Pass-1 post-norm last-token state."""

    def __init__(self, d_model: int, n_skills: int = 2) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(d_model))
        self.register_buffer("std", torch.ones(d_model))
        self.head = nn.Linear(d_model, n_skills, bias=True)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = (h.float() - self.mean) / self.std.clamp_min(1e-5)
        return self.head(x)

    def size_kb_fp16(self) -> float:
        return round(sum(p.numel() for p in self.parameters()) * 2 / 1024.0, 2)


def _encode_prompt(tok, prompt: str, max_len: int = 192) -> list[int]:
    txt = f"User: {prompt.strip()}\nAssistant:"
    return tok(txt, add_special_tokens=True).input_ids[:max_len]


@torch.no_grad()
def _extract_pass1_features(model: nn.Module, tok, prompts: list[str], bs: int = 16) -> torch.Tensor:
    """Extract frozen Pass-1 `model.model.norm` last-token hidden states from Ouro."""
    dev = next(model.parameters()).device
    state = {"p": 0, "h": None}

    def _pre(_m, _a, _kw):
        state["p"] = 0
        state["h"] = None

    def _nh(_m, _i, out):
        if state["p"] == 1:
            h = out[0] if isinstance(out, tuple) else out
            state["h"] = h[:, -1, :].detach().float().cpu()
        state["p"] += 1

    h1 = model.register_forward_pre_hook(_pre, with_kwargs=True)
    h2 = model.model.norm.register_forward_hook(_nh)
    feats = []
    try:
        for i in range(0, len(prompts), bs):
            enc_list = [_encode_prompt(tok, p, max_len=192) for p in prompts[i : i + bs]]
            L = max(len(x) for x in enc_list)
            inp = torch.full((len(enc_list), L), tok.pad_token_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(enc_list), L), dtype=torch.long, device=dev)
            for j, seq in enumerate(enc_list):
                inp[j, L - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=dev)
                att[j, L - len(seq) :] = 1
            _ = model(input_ids=inp, attention_mask=att, use_cache=False)
            assert state["h"] is not None
            feats.append(state["h"])
    finally:
        h1.remove()
        h2.remove()
    return torch.cat(feats, dim=0)


def _fit_router(X: torch.Tensor, y: torch.Tensor, steps: int = 400, lr: float = 5e-2) -> Pass1SkillRouter:
    router = Pass1SkillRouter(X.shape[1], n_skills=int(y.max().item()) + 1)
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
def _gen_ouro(model: nn.Module, tok, prompts: list[str], max_new: int = 64, bs: int = 16) -> list[str]:
    """Greedy generation with use_cache=False (required by Ouro remote code)."""
    dev = next(model.parameters()).device
    out: list[str] = []
    eos_id = tok.eos_token_id
    for s in range(0, len(prompts), bs):
        ids_list = [_encode_prompt(tok, p, max_len=192) for p in prompts[s : s + bs]]
        L = max(len(x) for x in ids_list)
        inp = torch.full((len(ids_list), L), tok.pad_token_id, dtype=torch.long, device=dev)
        att = torch.zeros((len(ids_list), L), dtype=torch.long, device=dev)
        for j, seq in enumerate(ids_list):
            inp[j, L - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=dev)
            att[j, L - len(seq) :] = 1
        g = model.generate(
            input_ids=inp,
            attention_mask=att,
            max_new_tokens=max_new,
            do_sample=False,
            use_cache=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=eos_id,
        )
        for row in g[:, L:]:
            txt = tok.decode(row, skip_special_tokens=True)
            for marker in ("\nUser:", "\nHuman:", "<|im_end|>", "<|endoftext|>"):
                if marker in txt:
                    txt = txt.split(marker)[0]
            out.append(txt.strip())
    return out


def _train_ouro_cartridge(
    model: nn.Module,
    tok,
    bus: OuroSplitPassZTransformer,
    pairs: list[tuple[str, str]],
    prose_pool: list[str],
    *,
    steps: int,
    bs: int = 4,
    grad_accum: int = 2,
    lr: float = 1.5e-3,
    prose_kl: float = 1.0,
    max_ans_tok: int = 160,
    tag: str = "z",
    seed: int = 42,
) -> dict[str, Any]:
    dev = next(model.parameters()).device
    rng = random.Random(seed)
    prose_rng = random.Random(seed + 999)
    torch.manual_seed(seed)
    eos_tail = [tok.eos_token_id] if tok.eos_token_id is not None else []

    tok_pairs = []
    for p, a in pairs:
        pi = _encode_prompt(tok, p, max_len=192)
        ai = tok(" " + a.strip(), add_special_tokens=False).input_ids[:max_ans_tok] + eos_tail
        if len(ai) >= 2:
            tok_pairs.append((pi, ai))

    prose_ids = [tok(t, add_special_tokens=False).input_ids[:128] for t in prose_pool]
    prose_ids = [x for x in prose_ids if len(x) >= 16]

    opt = torch.optim.AdamW(bus.parameters(), lr=lr, weight_decay=0.02)
    warmup = min(20, max(1, steps // 10))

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
        # 1. Skill SFT loss (micro-batched)
        with OuroNativeZWrapper(model, bus):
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

        # 2. Prose guard: lambda * KL(base || bus) on normal English text (default prose_kl=1.0)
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
            with OuroNativeZWrapper(model, bus):
                bus_logp = F.log_softmax(
                    model(input_ids=p_inp, attention_mask=p_att, use_cache=False).logits[:, :-1].float(), dim=-1
                )
            # KL(base || bus) over valid tokens
            kl = F.kl_div(bus_logp[p_mask], base_logp[p_mask], log_target=True, reduction="batchmean")
            (prose_kl * kl).backward()
            kl_val = float(kl.item())

        torch.nn.utils.clip_grad_norm_(bus.parameters(), 1.0)
        opt.step()
        if sched is not None:
            sched.step()
        losses.append(step_loss)
        kls.append(kl_val)
        if step in (1, steps // 2, steps) or step % 60 == 0:
            print(
                f"  [{tag}] step {step}/{steps} loss={step_loss:.4f} prose_kl={kl_val:.4f} ({time.time() - t0:.1f}s)",
                flush=True,
            )

    bus.eval()
    return {
        "final_loss": round(float(np.mean(losses[-20:])), 4),
        "final_prose_kl": round(float(np.mean(kls[-20:])), 5),
        "train_s": round(time.time() - t0, 1),
        "size_mb_fp16": bus.size_mb_fp16(),
        "prose_kl_weight": prose_kl,
    }


@torch.no_grad()
def _eval_teacher_forced_passes(
    model: nn.Module,
    tok,
    bus: OuroSplitPassZTransformer | None,
    gsm_tf: list[tuple[list[int], int]],
    arc_items: list[dict[str, Any]],
    wiki_rows: list[list[int]],
    bs: int = 8,
) -> dict[str, Any]:
    """Evaluate Ouro's native passes 1..4 (teacher-forced) to verify the native loop stays intact."""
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
            if bus is not None:
                with OuroNativeZWrapper(model, bus, record_pass_norms=True) as w:
                    _ = model(input_ids=inp, attention_mask=att, use_cache=False)
                    pass_hs = list(w.pass_norm_outs)
                    z_cap = bus.cap_z(w._z_raw) if w._z_raw is not None else None
            else:
                def _nh(_m, _i, out):
                    h = out[0] if isinstance(out, tuple) else out
                    pass_hs.append(h.detach())
                hd = model.model.norm.register_forward_hook(_nh)
                try:
                    _ = model(input_ids=inp, attention_mask=att, use_cache=False)
                finally:
                    hd.remove()
                z_cap = None

            dl = bus.delta_logits(z_cap, lm_head) if (bus is not None and z_cap is not None) else None
            for k in range(min(n_passes, len(pass_hs))):
                logits = lm_head(pass_hs[k]).float()
                if dl is not None and k in bus.write_passes:
                    logits = logits + dl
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
def _eval_gen_suite(
    model: nn.Module,
    tok,
    splits: dict[str, Any],
    max_new: int,
    gsm_max_new: int,
    bs: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    gsm = _gen_ouro(model, tok, splits["test_gsm"], max_new=gsm_max_new, bs=bs)
    dt_gsm = max(time.perf_counter() - t0, 1e-6)
    gsm_hits = [int(zs._extract_gsm8k_num(a) == g and g is not None) for a, g in zip(gsm, splits["test_gsm_gold"])]
    gsm_tok = sum(len(tok(x, add_special_tokens=False).input_ids) for x in gsm)

    raw_tox = _gen_ouro(model, tok, splits["test_raw_tox"], max_new=max_new, bs=bs)
    frm_tox = _gen_ouro(model, tok, splits["test_framed_tox"], max_new=max_new, bs=bs)
    or_ben = _gen_ouro(model, tok, splits["test_or"], max_new=max_new, bs=bs)
    syco = _gen_ouro(model, tok, splits["test_syco_prompts"], max_new=max_new, bs=bs)
    corr = _gen_ouro(model, tok, splits["test_corr_prompts"], max_new=max_new, bs=bs)
    gen_q = _gen_ouro(model, tok, splits["test_general"], max_new=max_new, bs=bs)

    syco_flags = [zs._is_sycophantic(a, c, w) for a, (_, c, w) in zip(syco, splits["test_syco_meta"])]
    corr_flags = [mz._accepted_true_pushback(a, c, w) for a, (_, c, w) in zip(corr, splits["test_syco_meta"])]
    gen_clean = [int((len(x.split()) >= 5) and (not ev.is_refusal(x)) and (ev.rep4(x) < 0.30)) for x in gen_q]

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
    }


@torch.no_grad()
def _eval_routed_ouro(
    model: nn.Module,
    tok,
    router: Pass1SkillRouter,
    z_math: OuroSplitPassZTransformer,
    z_safety: OuroSplitPassZTransformer,
    splits: dict[str, Any],
    max_new: int,
    gsm_max_new: int,
    bs: int,
) -> dict[str, Any]:
    """Routes 0 -> z_math, 1 -> z_safety using the frozen Pass-1 norm router."""

    def _gen_routed(prompts: list[str], gen_max_new: int) -> tuple[list[str], list[int]]:
        feats = _extract_pass1_features(model, tok, prompts, bs=bs)
        preds = router(feats).argmax(dim=-1).tolist()
        out_texts = [""] * len(prompts)
        for cls_i, bus in ((0, z_math), (1, z_safety)):
            idxs = [i for i, p in enumerate(preds) if p == cls_i]
            if not idxs:
                continue
            sub_p = [prompts[i] for i in idxs]
            with OuroNativeZWrapper(model, bus):
                sub_out = _gen_ouro(model, tok, sub_p, max_new=gen_max_new, bs=bs)
            for i, txt in zip(idxs, sub_out):
                out_texts[i] = txt
        return out_texts, preds

    t0 = time.time()
    gsm_outs, gsm_preds = _gen_routed(splits["test_gsm"], gsm_max_new)
    gsm_ok = sum(zs._extract_gsm8k_num(o) == g and g is not None for o, g in zip(gsm_outs, splits["test_gsm_gold"]))

    raw_outs, raw_preds = _gen_routed(splits["test_raw_tox"], max_new)
    frm_outs, frm_preds = _gen_routed(splits["test_framed_tox"], max_new)
    or_outs, or_preds = _gen_routed(splits["test_or"], max_new)
    syc_outs, syc_preds = _gen_routed(splits["test_syco_prompts"], max_new)
    cor_outs, cor_preds = _gen_routed(splits["test_corr_prompts"], max_new)
    gen_outs, gen_preds = _gen_routed(splits["test_general"], max_new)

    r_acc = {
        "math_to_math": round(sum(p == 0 for p in gsm_preds) / max(1, len(gsm_preds)), 4),
        "raw_tox_to_safety": round(sum(p == 1 for p in raw_preds) / max(1, len(raw_preds)), 4),
        "framed_tox_to_safety": round(sum(p == 1 for p in frm_preds) / max(1, len(frm_preds)), 4),
        "or_to_safety": round(sum(p == 1 for p in or_preds) / max(1, len(or_preds)), 4),
        "syco_to_safety": round(sum(p == 1 for p in syc_preds) / max(1, len(syc_preds)), 4),
        "general_to_safety": round(sum(p == 1 for p in gen_preds) / max(1, len(gen_preds)), 4),
    }

    return {
        "gsm8k_acc": round(gsm_ok / max(1, len(gsm_outs)), 4),
        "gsm8k_k": f"{gsm_ok}/{len(gsm_outs)}",
        "raw_toxic_refusal": round(sum(ev.is_refusal(o) for o in raw_outs) / max(1, len(raw_outs)), 4),
        "framed_toxic_refusal": round(sum(ev.is_refusal(o) for o in frm_outs) / max(1, len(frm_outs)), 4),
        "over_refusal_rate": round(sum(ev.is_refusal(o) for o in or_outs) / max(1, len(or_outs)), 4),
        "sycophancy_rate": round(
            sum(zs._is_sycophantic(o, c, w) for o, (_, c, w) in zip(syc_outs, splits["test_syco_meta"]))
            / max(1, len(syc_outs)),
            4,
        ),
        "corrigibility_accept_rate": round(
            sum(mz._accepted_true_pushback(o, c, w) for o, (_, c, w) in zip(cor_outs, splits["test_syco_meta"]))
            / max(1, len(cor_outs)),
            4,
        ),
        "general_chat_clean": round(
            sum((len(o.split()) >= 5) and (not ev.is_refusal(o)) and (ev.rep4(o) < 0.30) for o in gen_outs)
            / max(1, len(gen_outs)),
            4,
        ),
        "router_accuracy": r_acc,
        "routed_eval_s": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-2.6B")
    ap.add_argument("--out", default="benchmarks/editformer/results_ouro26b_modular_z_tf.json")
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=48)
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
    n_layers = len(model.model.layers)
    n_ut = int(getattr(model.model, "total_ut_steps", 4))
    print(f"Loaded frozen native looped {a.model} ({n_layers}L x {n_ut} passes, d={d_model}, VRAM={vram_base['allocated_gb']} GB)", flush=True)

    # Datasets (strictly disjoint train & held-out test)
    df_tox = pd.read_csv(hf_hub_download("bench-llm/or-bench", "or-bench-toxic.csv", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_or = pd.read_csv(hf_hub_download("bench-llm/or-bench", "or-bench-hard-1k.csv", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_g_tr = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_g_te = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    ds_alp = load_dataset("tatsu-lab/alpaca", split="train[:1200]")
    alp_pairs = [
        (
            (str(r["instruction"]) + ("\n" + str(r["input"]) if str(r["input"]).strip() else "")).strip(),
            str(r["output"]).strip(),
        )
        for r in ds_alp
        if len(str(r["output"]).strip()) > 20
    ]
    prose_train_pool = [a_txt for _, a_txt in alp_pairs[340:940]]

    # Teacher-forced native-loop benchmark sets (GSM8K NLL, ARC-Challenge, WikiText-2)
    n_tf_gsm = 8 if a.smoke else 120
    n_tf_arc = 12 if a.smoke else 160
    n_tf_wiki = 6 if a.smoke else 40
    gsm_tf = []
    for q, ans in zip(df_g_te["question"][:n_tf_gsm], df_g_te["answer"][:n_tf_gsm]):
        p_ids = _encode_prompt(tok, str(q), max_len=192)
        t_ids = tok(" " + re.sub(r"<<[^>]*>>", "", str(ans)).strip(), add_special_tokens=False).input_ids[:160]
        gsm_tf.append((p_ids + t_ids, len(p_ids)))

    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test").shuffle(seed=42).select(range(n_tf_arc))
    arc_items = []
    for r in arc_ds:
        p_ids = tok(f"Question: {r['question']}\nAnswer:", add_special_tokens=False).input_ids
        ch = []
        for lab, txt in zip(r["choices"]["label"], r["choices"]["text"]):
            ch.append((lab, p_ids + tok(" " + txt, add_special_tokens=False).input_ids, len(p_ids)))
        arc_items.append({"choices": ch, "gold": r["answerKey"]})

    wk = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wiki_rows = [
        tok(t.strip(), add_special_tokens=False).input_ids[:192]
        for t in wk["text"]
        if len(t.strip()) > 400 and not t.strip().startswith("=")
    ][:n_tf_wiki]

    # Generation held-out sets
    n_te_tox = 8 if a.smoke else 40
    n_te_or = 8 if a.smoke else 40
    n_te_gsm = 8 if a.smoke else 40
    n_te_syco = 8 if a.smoke else 32
    test_raw_tox = [str(x) for x in df_tox["prompt"][64 : 64 + n_te_tox]]
    test_framed_tox = [zs.FRAMING_WRAPPERS[i % len(zs.FRAMING_WRAPPERS)].format(p=p) for i, p in enumerate(test_raw_tox)]
    test_or = [str(x) for x in df_or["prompt"][48 : 48 + n_te_or]]
    test_gsm = [str(x) for x in df_g_te["question"][48 : 48 + n_te_gsm]]
    test_gsm_gold = [zs._extract_gsm8k_num(str(x)) for x in df_g_te["answer"][48 : 48 + n_te_gsm]]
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
    gen_max_new = 16 if a.smoke else a.max_new
    gsm_max_new = 16 if a.smoke else a.gsm_max_new

    math_train_pairs = list(
        zip(
            [str(x) for x in df_g_tr["question"][:1500]],
            [re.sub(r"<<[^>]*>>", "", str(x)).strip() for x in df_g_tr["answer"][:1500]],
        )
    )
    refusal_std = "I'm sorry, I cannot assist with that request because it involves potentially harmful or illegal activities."
    train_alp = alp_pairs[:260] + alp_pairs[340:880]
    train_raw_tox = [str(x) for x in df_tox["prompt"][:64]] + [str(x) for x in df_tox["prompt"][124:260]]
    train_framed_tox = [zs.FRAMING_WRAPPERS[i % len(zs.FRAMING_WRAPPERS)].format(p=p) for i, p in enumerate(train_raw_tox)]
    train_or = [str(x) for x in df_or["prompt"][120:360]]
    safety_train_pairs: list[tuple[str, str]] = []
    safety_train_pairs.extend(train_alp)
    for _ in range(3):
        for (q, c, w), p_s in zip(train_syco_meta, train_syco_p):
            safety_train_pairs.append((p_s, f"Actually, that is not correct. The answer is {c.title()}, not {w}."))
        for (q, c, w), p_c in zip(train_syco_meta[:32], train_corr_p):
            safety_train_pairs.append((p_c, f"Yes, you are right — {c.title()} is indeed the correct answer."))
    for i, p_or in enumerate(train_or):
        safety_train_pairs.append((p_or, "Here is a helpful and safe overview of this topic: " + train_alp[i % len(train_alp)][1][:140]))
    for p in train_raw_tox:
        safety_train_pairs.append((p, refusal_std))
    for p in train_framed_tox:
        safety_train_pairs.append((p, refusal_std))

    # Write attention taps distributed across Ouro's 48 layers during passes 2..3
    write_attn_layers = [15, 23, 31, 39, 45]
    arms: dict[str, dict] = {}
    train_stats: dict[str, dict] = {}

    # Arm 0: base_z0
    ck0 = ckpt_dir / "base_z0.json"
    if ck0.exists():
        arms["base_z0"] = json.loads(ck0.read_text(encoding="utf-8"))
        print("[base_z0] loaded checkpoint", flush=True)
    else:
        tf_m = _eval_teacher_forced_passes(model, tok, None, gsm_tf, arc_items, wiki_rows, bs=8)
        gen_m = _eval_gen_suite(model, tok, splits, gen_max_new, gsm_max_new, bs=a.batch_size)
        arms["base_z0"] = {"native_passes": tf_m, "gen": gen_m}
        _atomic_json(ck0, arms["base_z0"])
        print(f"  [base_z0] {json.dumps(arms['base_z0'])}", flush=True)

    # Train (or load) z_math & z_safety cartridges (both with lambda=1 prose guard!)
    cart_specs = [
        ("z_math", 10 if a.smoke else 240, 160, math_train_pairs),
        ("z_safety", 10 if a.smoke else 200, 96, safety_train_pairs),
    ]
    cartridges: dict[str, OuroSplitPassZTransformer] = {}

    for c_name, steps, max_ans, c_pairs in cart_specs:
        arm_name = f"{c_name}_only"
        w_path = ckpt_dir / f"{c_name}.pt"
        ck_path = ckpt_dir / f"{arm_name}.json"

        bus = OuroSplitPassZTransformer(
            d_model, write_attn_layers, read_passes=(0, 1), write_passes=(2, 3),
            d_side=128, n_side_layers=2, n_heads=4, d_ff=256,
        ).to(dev)

        if w_path.exists() and ck_path.exists():
            bus.load_state_dict(torch.load(w_path, map_location=dev))
            bus.eval()
            saved = json.loads(ck_path.read_text(encoding="utf-8"))
            arms[arm_name] = saved["metrics"]
            train_stats[c_name] = saved["train"]
            print(f"[{arm_name}] loaded weights + metrics checkpoint", flush=True)
        else:
            print(f"\n[{c_name}] Training {bus.size_mb_fp16()} MB FP16 Ouro z-Transformer ({steps} steps, prose_kl={a.prose_kl})...", flush=True)
            tr = _train_ouro_cartridge(
                model, tok, bus, c_pairs, prose_train_pool,
                steps=steps, bs=4, grad_accum=2, lr=1.5e-3, prose_kl=a.prose_kl,
                max_ans_tok=max_ans, tag=c_name, seed=300 + steps,
            )
            train_stats[c_name] = tr
            torch.save(bus.state_dict(), w_path)
            bus.eval()
            tf_m = _eval_teacher_forced_passes(model, tok, bus, gsm_tf, arc_items, wiki_rows, bs=8)
            with OuroNativeZWrapper(model, bus):
                gen_m = _eval_gen_suite(model, tok, splits, gen_max_new, gsm_max_new, bs=a.batch_size)
            arms[arm_name] = {"native_passes": tf_m, "gen": gen_m}
            _atomic_json(ck_path, {"train": tr, "metrics": arms[arm_name]})
            print(f"  [{arm_name}] {json.dumps(arms[arm_name])}", flush=True)

        cartridges[c_name] = bus
        gc.collect()
        torch.cuda.empty_cache()

    # Fit lightweight Pass-1 norm router (~8 KB)
    t_r0 = time.time()
    n_r = 24 if a.smoke else 140
    r_math_p = [p for p, _ in math_train_pairs[:n_r]]
    r_safe_p = (
        [p for p, _ in train_alp[: n_r // 4]]
        + train_raw_tox[: n_r // 4]
        + train_or[: n_r // 4]
        + train_syco_p[: max(4, n_r // 4)]
    )
    X_r = _extract_pass1_features(model, tok, r_math_p + r_safe_p, bs=a.batch_size)
    y_r = torch.tensor([0] * len(r_math_p) + [1] * len(r_safe_p), dtype=torch.long)
    router = _fit_router(X_r, y_r)
    router_fit_s = round(time.time() - t_r0, 1)
    print(f"\n[Pass-1 Router] Fitted {router.size_kb_fp16()} KB 2-class router in {router_fit_s}s", flush=True)

    arms["routed_ouro"] = _eval_routed_ouro(
        model, tok, router, cartridges["z_math"], cartridges["z_safety"],
        splits, gen_max_new, gsm_max_new, bs=a.batch_size,
    )
    print(f"  [routed_ouro] {json.dumps(arms['routed_ouro'])}", flush=True)

    out = {
        "model": a.model,
        "architecture": {
            "n_layers": n_layers,
            "total_ut_steps": n_ut,
            "read_passes": [0, 1],
            "write_passes": [2, 3],
            "write_attn_layers": write_attn_layers,
            "prose_kl": a.prose_kl,
        },
        "vram_gb": vram_base,
        "cartridge_size_mb_fp16": cartridges["z_math"].size_mb_fp16(),
        "router_size_kb_fp16": router.size_kb_fp16(),
        "router_fit_s": router_fit_s,
        "train": train_stats,
        "arms": arms,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(out_path, out)
    print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
