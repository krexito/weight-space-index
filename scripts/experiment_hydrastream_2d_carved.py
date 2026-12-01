"""Carved HydraStream-2D: Model Carving (`arXiv:2611.27962`) inside Pass-2 & Side Sublayers.

Tests whether learnable scalar sublayer gates during pre-training can dynamically carve out
redundant sublayers in `HydraStream-2D` (`4L x T=2`, `42.6M` params, `WikiText-103` `16.4M` tokens)
to accelerate BOTH standard AR (`100% T=2`) AND zero-invalidation self-speculative decoding
(`50% T=1 -> 100% T=2`) WITHOUT degrading `100% T=2` Val PPL or breaking Pass-1 KV reuse.

Safety & Architectural Guardrails:
  1. Pass-1 `attn` and `50% core` MLP are LOCKED ON (never carved) -> guarantees exact
     `slice_max_diff == 0.0` and 100% bit-exact Pass-1 KV-cache reuse during self-speculation!
  2. 16 learnable scalar gates cover:
       - Pass-1 `mlp_side` (4 layers)
       - Pass-2 `attn` (4 layers), Pass-2 `mlp_core` (4 layers), Pass-2 `mlp_side` (4 layers)
  3. 3-phase Carving schedule (2,000 steps total):
       - Steps 1..600:   Warmup (`lambda_carve = 0.0`) so all sublayers learn their role first.
       - Steps 601..1500: Gentle L1 sparsity ramp (`0 -> lambda_max`) with stretched-sigmoid gates
                          allowing exact `0.0` / `1.0`.
       - Steps 1501..2000: Hard binary freeze (`g < 0.25 -> 0.0`, else `1.0`) + 500-step clean
                           recovery fine-tune of the carved topology!
  4. At inference, carved sublayers (`active == False`) are PHYSICALLY SKIPPED (zero matmuls,
     zero Pass-2 KV cache ops for carved Pass-2 attention layers).

Directly compares `carved_hydrastream_2d` against the saved `uncarved_hydrastream_2d` checkpoint
on the EXACT same GPU, identical WikiText-103 val chunks, and identical 32 held-out prompts!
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

import experiment_hydrastream_2d_selfspec as hs2d  # noqa: E402


def _stretched_gate(logit: torch.Tensor, temp: float = 0.5) -> torch.Tensor:
    """Stretched sigmoid in [0, 1] that can reach exact 0.0 and exact 1.0 during training."""
    s = torch.sigmoid(logit / temp)
    return torch.clamp(s * 1.2 - 0.1, 0.0, 1.0)


class CarvedHydraStream2DLM(hs2d.HydraStream2DLM):
    """HydraStream-2D with learnable Model Carving gates on Pass-1 side & all Pass-2 sublayers."""

    def __init__(
        self,
        *,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_ff: int,
        max_len: int,
        max_loops: int = 2,
        init_logit: float = 1.5,
    ) -> None:
        super().__init__(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            max_len=max_len,
            mlp_kind="parallel",
            max_loops=max_loops,
        )
        # 16 learnable scalar gates (Pass-1 attn & Pass-1 core are LOCKED ON!)
        self.g_p1_side = nn.Parameter(torch.full((n_layers,), float(init_logit)))
        self.g_p2_attn = nn.Parameter(torch.full((n_layers,), float(init_logit)))
        self.g_p2_core = nn.Parameter(torch.full((n_layers,), float(init_logit)))
        self.g_p2_side = nn.Parameter(torch.full((n_layers,), float(init_logit)))

        # Hard binary masks populated when frozen/carved (None while soft-training)
        self.register_buffer("m_p1_side", torch.ones(n_layers, dtype=torch.bool))
        self.register_buffer("m_p2_attn", torch.ones(n_layers, dtype=torch.bool))
        self.register_buffer("m_p2_core", torch.ones(n_layers, dtype=torch.bool))
        self.register_buffer("m_p2_side", torch.ones(n_layers, dtype=torch.bool))
        self.carved_frozen: bool = False

    def soft_gates(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            _stretched_gate(self.g_p1_side),
            _stretched_gate(self.g_p2_attn),
            _stretched_gate(self.g_p2_core),
            _stretched_gate(self.g_p2_side),
        )

    def freeze_carved_topology(self, threshold: float = 0.25) -> dict[str, Any]:
        """Convert soft gates into hard binary masks (`False` = physically skipped!)."""
        with torch.no_grad():
            g1s, g2a, g2c, g2s = self.soft_gates()
            self.m_p1_side.copy_(g1s >= threshold)
            self.m_p2_attn.copy_(g2a >= threshold)
            self.m_p2_core.copy_(g2c >= threshold)
            self.m_p2_side.copy_(g2s >= threshold)
            # Safety floor: keep at least 1 Pass-2 attn and 1 Pass-2 core so Pass 2 never collapses completely
            if not self.m_p2_attn.any():
                self.m_p2_attn[int(g2a.argmax().item())] = True
            if not self.m_p2_core.any():
                self.m_p2_core[int(g2c.argmax().item())] = True
        self.carved_frozen = True
        for p in (self.g_p1_side, self.g_p2_attn, self.g_p2_core, self.g_p2_side):
            p.requires_grad_(False)
        return self.topology_summary()

    def topology_summary(self) -> dict[str, Any]:
        with torch.no_grad():
            g1s, g2a, g2c, g2s = self.soft_gates()
            if self.carved_frozen:
                b1s = [bool(x) for x in self.m_p1_side.tolist()]
                b2a = [bool(x) for x in self.m_p2_attn.tolist()]
                b2c = [bool(x) for x in self.m_p2_core.tolist()]
                b2s = [bool(x) for x in self.m_p2_side.tolist()]
            else:
                b1s = [round(float(x), 3) for x in g1s.tolist()]
                b2a = [round(float(x), 3) for x in g2a.tolist()]
                b2c = [round(float(x), 3) for x in g2c.tolist()]
                b2s = [round(float(x), 3) for x in g2s.tolist()]
            n_kept = (
                sum(bool(x) for x in b1s)
                + sum(bool(x) for x in b2a)
                + sum(bool(x) for x in b2c)
                + sum(bool(x) for x in b2s)
            )
            return {
                "frozen": self.carved_frozen,
                "p1_side": b1s,
                "p2_attn": b2a,
                "p2_core": b2c,
                "p2_side": b2s,
                "carvable_kept": f"{n_kept}/{4 * self.n_layers}",
                "carved_fraction": round(1.0 - n_kept / float(4 * self.n_layers), 4),
            }

    def forward_all_loops(
        self, ids: torch.Tensor, *, width_pct: int = 100, n_loops: int | None = None
    ) -> list[torch.Tensor]:
        b, t = ids.shape
        pos = torch.arange(t, device=ids.device).unsqueeze(0)
        h = self.tok_emb(ids) + self.pos_emb(pos)
        z: torch.Tensor | None = None
        K = self.max_loops if n_loops is None else n_loops
        outs: list[torch.Tensor] = []

        if not self.carved_frozen:
            g1s, g2a, g2c, g2s = self.soft_gates()
        else:
            g1s = g2a = g2c = g2s = None

        for lp in range(K):
            h = h + self.step_emb[lp].view(1, 1, -1)
            for li, blk in enumerate(self.layers):
                # 1. Attention (Pass 1 always ON; Pass 2 carved!)
                if lp == 0:
                    attn_out, _ = blk.attn(blk.norm1(h), kv_cache=None)
                    h = h + attn_out
                else:
                    if self.carved_frozen:
                        if bool(self.m_p2_attn[li].item()):
                            attn_out, _ = blk.attn(blk.norm1(h), kv_cache=None)
                            h = h + attn_out
                    else:
                        attn_out, _ = blk.attn(blk.norm1(h), kv_cache=None)
                        h = h + g2a[li] * attn_out

                # 2. MLP core + side
                x_norm = blk.norm2(h)
                mlp = blk.mlp
                assert isinstance(mlp, hs2d.HydraStreamSwiGLU)

                if lp == 0:
                    # Pass-1 core is LOCKED ON (guarantees Pass-1 KV invariance!)
                    gc = F.linear(x_norm, mlp.gate.weight[: mlp.d_core])
                    uc = F.linear(x_norm, mlp.up.weight[: mlp.d_core])
                    h = h + mlp.down_core(F.silu(gc) * uc)
                    if width_pct > 50:
                        if self.carved_frozen:
                            if bool(self.m_p1_side[li].item()):
                                dz = mlp.forward_side_only(x_norm.detach(), width_pct=width_pct)
                                z = dz if z is None else (z + dz)
                        else:
                            dz = g1s[li] * mlp.forward_side_only(x_norm.detach(), width_pct=width_pct)
                            z = dz if z is None else (z + dz)
                else:
                    # Pass-2 core & side are both carvable!
                    if self.carved_frozen:
                        if bool(self.m_p2_core[li].item()):
                            gc = F.linear(x_norm, mlp.gate.weight[: mlp.d_core])
                            uc = F.linear(x_norm, mlp.up.weight[: mlp.d_core])
                            h = h + mlp.down_core(F.silu(gc) * uc)
                        if width_pct > 50 and bool(self.m_p2_side[li].item()):
                            dz = mlp.forward_side_only(x_norm.detach(), width_pct=width_pct)
                            z = dz if z is None else (z + dz)
                    else:
                        gc = F.linear(x_norm, mlp.gate.weight[: mlp.d_core])
                        uc = F.linear(x_norm, mlp.up.weight[: mlp.d_core])
                        h = h + g2c[li] * mlp.down_core(F.silu(gc) * uc)
                        if width_pct > 50:
                            dz = g2s[li] * mlp.forward_side_only(x_norm.detach(), width_pct=width_pct)
                            z = dz if z is None else (z + dz)

            h_out = h if z is None else (h + z)
            outs.append(self.lm_head(self.norm(h_out)))
        return outs

    def run_pass(
        self,
        h: torch.Tensor,
        z: torch.Tensor | None,
        *,
        pass_idx: int,
        width_pct: int,
        pass_kv: list[tuple[torch.Tensor, torch.Tensor] | None],
        return_xnorms: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[tuple[torch.Tensor, torch.Tensor] | None], list[torch.Tensor] | None]:
        """Physical-skip KV-cached pass for carved inference (100% compatible with hs2d decoders!)."""
        assert self.carved_frozen, "Call freeze_carved_topology() before inference!"
        h = h + self.step_emb[pass_idx].view(1, 1, -1)
        new_kv: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        xnorms: list[torch.Tensor] | None = [] if return_xnorms else None

        for li, blk in enumerate(self.layers):
            mlp = blk.mlp
            assert isinstance(mlp, hs2d.HydraStreamSwiGLU)

            if pass_idx == 0:
                attn_out, kv_l = blk.attn(blk.norm1(h), kv_cache=pass_kv[li])
                h = h + attn_out
                new_kv.append(kv_l)
                x_norm = blk.norm2(h)
                if xnorms is not None:
                    xnorms.append(x_norm)
                gc = F.linear(x_norm, mlp.gate.weight[: mlp.d_core])
                uc = F.linear(x_norm, mlp.up.weight[: mlp.d_core])
                h = h + mlp.down_core(F.silu(gc) * uc)
                if width_pct > 50 and bool(self.m_p1_side[li].item()):
                    dz = mlp.forward_side_only(x_norm.detach(), width_pct=width_pct)
                    z = dz if z is None else (z + dz)
            else:
                if bool(self.m_p2_attn[li].item()):
                    attn_out, kv_l = blk.attn(blk.norm1(h), kv_cache=pass_kv[li])
                    h = h + attn_out
                    new_kv.append(kv_l)
                else:
                    # PHYSICALLY SKIPPED Pass-2 attention: zero compute, zero KV cache!
                    new_kv.append(None)

                run_core = bool(self.m_p2_core[li].item())
                run_side = (width_pct > 50) and bool(self.m_p2_side[li].item())
                if run_core or run_side:
                    x_norm = blk.norm2(h)
                    if run_core:
                        gc = F.linear(x_norm, mlp.gate.weight[: mlp.d_core])
                        uc = F.linear(x_norm, mlp.up.weight[: mlp.d_core])
                        h = h + mlp.down_core(F.silu(gc) * uc)
                    if run_side:
                        dz = mlp.forward_side_only(x_norm.detach(), width_pct=width_pct)
                        z = dz if z is None else (z + dz)

        return h, z, new_kv, xnorms

    def compute_side_z_from_xnorms(self, xnorms: list[torch.Tensor], width_pct: int = 100) -> torch.Tensor | None:
        """Reconstruct Pass-1 `z` ONLY for non-carved Pass-1 side layers!"""
        assert self.carved_frozen
        z: torch.Tensor | None = None
        for li, (blk, xn) in enumerate(zip(self.layers, xnorms)):
            if not bool(self.m_p1_side[li].item()):
                continue
            assert isinstance(blk.mlp, hs2d.HydraStreamSwiGLU)
            dz = blk.mlp.forward_side_only(xn, width_pct=width_pct)
            z = dz if z is None else (z + dz)
        return z


def _train_carved(
    model: CarvedHydraStream2DLM,
    train_tokens: torch.Tensor,
    *,
    steps: int,
    bs: int,
    seq_len: int,
    lr: float,
    lambda_carve: float,
    dev: str,
    seed: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    gate_params = [model.g_p1_side, model.g_p2_attn, model.g_p2_core, model.g_p2_side]
    gate_ids = {id(p) for p in gate_params}
    base_params = [p for p in model.parameters() if id(p) not in gate_ids]
    opt = torch.optim.AdamW(
        [
            {"params": base_params, "lr": lr, "weight_decay": 0.1},
            {"params": gate_params, "lr": lr * 10.0, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )

    warmup = max(1, steps // 20)
    carve_start = int(steps * 0.30)
    carve_freeze = int(steps * 0.75)

    def _lr_fn(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
    n_tok = len(train_tokens)
    max_start = n_tok - seq_len - 2
    use_amp = dev == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    widths = (100, 75, 50)

    model.train()
    losses: list[float] = []
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        if step == carve_freeze and not model.carved_frozen:
            topo = model.freeze_carved_topology(threshold=0.25)
            print(f"  [carved] FROZE topology at step {step}: {json.dumps(topo)}", flush=True)

        # Gentle ramp of sparsity penalty ONLY between carve_start and carve_freeze
        if step < carve_start or model.carved_frozen:
            lam = 0.0
        else:
            frac = float(step - carve_start) / float(max(1, carve_freeze - carve_start))
            lam = float(lambda_carve) * frac

        starts = torch.randint(0, max_start, (bs,))
        batch = torch.stack([train_tokens[s : s + seq_len + 1] for s in starts]).to(dev, non_blocking=True)
        x, y = batch[:, :-1], batch[:, 1:]

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for w in widths:
            with torch.amp.autocast(device_type=dev, dtype=amp_dtype, enabled=use_amp):
                loop_logits = model.forward_all_loops(x, width_pct=w, n_loops=model.max_loops)
                w_loss = sum(
                    F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
                    for lg in loop_logits
                ) / float(len(loop_logits) * len(widths))
            w_loss.backward()
            step_loss += float(w_loss.item())

        if lam > 0.0:
            g1s, g2a, g2c, g2s = model.soft_gates()
            # Compute-weighted L1 sparsity (Pass-2 attn & core cost more than side)
            pen = lam * (0.20 * g1s.mean() + 0.35 * g2a.mean() + 0.25 * g2c.mean() + 0.20 * g2s.mean())
            pen.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)
        if step % max(steps // 5, 1) == 0 or step == steps:
            print(
                f"  [carved_hydrastream] step {step:4d}/{steps} loss={np.mean(losses[-30:]):.4f} "
                f"lam={lam:.4f} topo={model.topology_summary()['carvable_kept']} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    if not model.carved_frozen:
        model.freeze_carved_topology(threshold=0.25)
    model.eval()
    return {
        "final_loss": round(float(np.mean(losses[-30:])), 4),
        "train_s": round(time.perf_counter() - t0, 2),
        "total_params": sum(p.numel() for p in model.parameters()),
        "topology": model.topology_summary(),
    }


def _run_cpu_unit_test() -> None:
    """Verify carved topology physically skips sublayers AND maintains 100.0% bit-exact lossless self-spec."""
    torch.manual_seed(0)
    prompts = torch.randint(0, 256, (3, 16))
    m = CarvedHydraStream2DLM(
        vocab_size=256, d_model=64, n_layers=4, n_heads=4, d_ff=256, max_len=128, max_loops=2
    ).eval()
    for blk in m.layers:
        assert isinstance(blk.mlp, hs2d.HydraStreamSwiGLU)
        nn.init.normal_(blk.mlp.down_side.weight, std=0.05)

    # Simulate realistic carved topology (~50% of Pass-2 & Pass-1 side sublayers pruned!)
    with torch.no_grad():
        m.g_p1_side.copy_(torch.tensor([-2.0, 2.0, -2.0, 2.0]))
        m.g_p2_attn.copy_(torch.tensor([2.0, -2.0, 2.0, -2.0]))
        m.g_p2_core.copy_(torch.tensor([-2.0, 2.0, 2.0, -2.0]))
        m.g_p2_side.copy_(torch.tensor([-2.0, -2.0, 2.0, 2.0]))
    topo = m.freeze_carved_topology(threshold=0.25)
    assert topo["carvable_kept"] == "8/16", f"Unexpected topology: {topo}"

    for i in range(len(prompts)):
        ref, _ = hs2d.decode_target_ar(m, prompts[i : i + 1], new_tokens=24, amp_dtype=None)
        for g in (2, 4, 6):
            sp, _, _ = hs2d.decode_self_speculative(m, prompts[i : i + 1], new_tokens=24, gamma=g, amp_dtype=None)
            assert sp == ref, f"Carved lossless mismatch gamma={g} prompt={i}!"
    print(f"[CPU unit test] PASSED! Carved ({topo['carvable_kept']}) verified 100.0% bit-exact lossless (gamma=2,4,6)!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--lambda-carve", type=float, default=0.04)
    ap.add_argument("--n-prompts", type=int, default=32)
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--uncarved-ckpt", default="/vol/editformer/results_hydrastream_2d_selfspec_ckpt/hydrastream_2d_s2000.pt")
    ap.add_argument("--ckpt-dir", default="/vol/editformer/hydrastream_2d_carved_ckpt")
    ap.add_argument("--out", default="benchmarks/editformer/results_hydrastream_2d_carved.json")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu-unit-test", action="store_true")
    a = ap.parse_args()

    if a.cpu_unit_test:
        _run_cpu_unit_test()
        return

    from datasets import load_dataset
    from transformers import AutoTokenizer

    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = Path(a.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    steps = 40 if a.smoke else int(a.steps)
    n_prompts = 4 if a.smoke else int(a.n_prompts)
    new_tokens = 24 if a.smoke else int(a.new_tokens)
    gammas = [2, 4, 6, 8]

    tok = AutoTokenizer.from_pretrained("gpt2")
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:12%]")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")

    tr_ids: list[int] = []
    for row in ds_tr:
        txt = row["text"].strip()
        if len(txt) > 20:
            tr_ids.extend(tok.encode(txt))
            tr_ids.append(tok.eos_token_id)
        if len(tr_ids) >= (200_000 if a.smoke else 4_500_000):
            break
    va_ids: list[int] = []
    for row in ds_va:
        txt = row["text"].strip()
        if len(txt) > 20:
            va_ids.extend(tok.encode(txt))
            va_ids.append(tok.eos_token_id)

    train_tokens = torch.tensor(tr_ids, dtype=torch.long)
    val_tokens = torch.tensor(va_ids, dtype=torch.long)
    n_val_chunks = min(64 if not a.smoke else 8, (len(val_tokens) - 1) // (a.seq_len + 1))
    val_chunks = torch.stack([val_tokens[i * (a.seq_len + 1) : (i + 1) * (a.seq_len + 1)] for i in range(n_val_chunks)])
    prompt_stride = a.prompt_len + new_tokens
    prompts = torch.stack([val_tokens[i * prompt_stride : i * prompt_stride + a.prompt_len] for i in range(n_prompts)])

    arms_out: dict[str, Any] = {}

    # 1. Train & benchmark Carved HydraStream-2D
    print(f"\n=== Arm 1: carved_hydrastream_2d (lambda_carve={a.lambda_carve}) ===", flush=True)
    carved = CarvedHydraStream2DLM(
        vocab_size=tok.vocab_size,
        d_model=a.d_model,
        n_layers=a.n_layers,
        n_heads=a.n_heads,
        d_ff=a.d_ff,
        max_len=max(a.seq_len, a.prompt_len + new_tokens + 16),
        max_loops=2,
    ).to(dev)
    c_path = ckpt_dir / f"carved_s{steps}_lam{a.lambda_carve}.pt"
    tr_carved = _train_carved(
        carved, train_tokens, steps=steps, bs=a.bs, seq_len=a.seq_len,
        lr=a.lr, lambda_carve=a.lambda_carve, dev=dev, seed=42,
    )
    torch.save({"state_dict": carved.state_dict(), "topology": carved.topology_summary()}, c_path)
    val_carved = hs2d._eval_val_ppl(carved, val_chunks, dev)
    print(f"  [carved_hydrastream] Val PPL: {json.dumps(val_carved)}", flush=True)
    spec_carved = hs2d._bench_self_spec(carved, prompts, new_tokens=new_tokens, gammas=gammas, dev=dev, tag="carved_hydra2d")
    arms_out["carved_hydrastream_2d"] = {
        "train": tr_carved,
        "topology": carved.topology_summary(),
        "val_ppl": val_carved,
        "self_spec": spec_carved,
    }
    del carved
    if dev == "cuda":
        torch.cuda.empty_cache()

    # 2. Load exact Uncarved HydraStream-2D checkpoint from /vol & benchmark on the SAME GPU!
    u_path = Path(a.uncarved_ckpt)
    if u_path.exists() and not a.smoke:
        print(f"\n=== Arm 2: uncarved_hydrastream_2d (loaded from {u_path}) ===", flush=True)
        uncarved = hs2d.HydraStream2DLM(
            vocab_size=tok.vocab_size,
            d_model=a.d_model,
            n_layers=a.n_layers,
            n_heads=a.n_heads,
            d_ff=a.d_ff,
            max_len=max(a.seq_len, a.prompt_len + new_tokens + 16),
            mlp_kind="parallel",
            max_loops=2,
        ).to(dev).eval()
        uncarved.load_state_dict(torch.load(u_path, map_location=dev))
        val_uncarved = hs2d._eval_val_ppl(uncarved, val_chunks, dev)
        print(f"  [uncarved_hydra2d  ] Val PPL: {json.dumps(val_uncarved)}", flush=True)
        spec_uncarved = hs2d._bench_self_spec(uncarved, prompts, new_tokens=new_tokens, gammas=gammas, dev=dev, tag="uncarved_hydra2d")
        arms_out["uncarved_hydrastream_2d"] = {
            "loaded_from": str(u_path),
            "val_ppl": val_uncarved,
            "self_spec": spec_uncarved,
        }

    out = {
        "experiment": "hydrastream_2d_carved_vs_uncarved",
        "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "steps": steps,
        "lambda_carve": a.lambda_carve,
        "tokens_seen": steps * a.bs * a.seq_len,
        "n_prompts": n_prompts,
        "new_tokens": new_tokens,
        "arms": arms_out,
        "elapsed_s": round(time.time() - t0, 1),
    }
    hs2d._atomic_json(a.out, out)
    print(f"\nALL DONE in {out['elapsed_s']}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
