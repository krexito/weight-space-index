"""Upcycling Qwen/Qwen3.5-0.8B into Elastic EditFormer-in-MLP vs MatFormer (Nested MLP).

Tests whether a real 0.8B pretrained hybrid LLM (`Qwen/Qwen3.5-0.8B`, 24L, d=1024, d_ff=3584)
retains real language & reasoning quality when its MLP is split into `50% core + 25% side1 + 25% side2`
and sliced at `100%`, `75%`, and `50%` MLP width.

3 Arms (identical importance-ordered MLP neurons, identical distillation budget):
  0. `pruned_no_refit`: zero-training baseline (importance-ordered slice at 100/75/50%)
  1. `nested_mlp` (MatFormer): in-residual SwiGLU trained jointly at 100/75/50% via Teacher KL + CE
  2. `parallel_editformer_mlp`: `core` (50%) in residual `h`; `side1` (25%) & `side2` (25%) read
     `post_attention_layernorm(h).detach()` and write to parallel bus `z` summed before `model.norm`.

Evaluates at `100% / 75% / 50%` on:
  - WikiText-2 held-out PPL (`n=60`)
  - ARC-Easy held-out zero-shot accuracy (`n=200`)
  - ARC-Challenge held-out zero-shot accuracy (`n=150`)
  - Physical active MLP params & `bs=16` prefill `tok/s`
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent


def _atomic_json(path: str | Path, payload: dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, p)
    return p


def _get_backbone(model: nn.Module) -> nn.Module:
    m = getattr(model, "model", model)
    if hasattr(m, "language_model") and hasattr(m.language_model, "layers"):
        return m.language_model
    return m


class ElasticNestedMLP(nn.Module):
    """MatFormer-style nested SwiGLU that slices `0:d_active` cleanly inside residual `h` (fp32 master weights)."""

    def __init__(self, orig_mlp: nn.Module) -> None:
        super().__init__()
        self.d_ff = orig_mlp.gate_proj.out_features
        self.d_model = orig_mlp.gate_proj.in_features
        self.gate_proj = copy.deepcopy(orig_mlp.gate_proj).float()
        self.up_proj = copy.deepcopy(orig_mlp.up_proj).float()
        self.down_proj = copy.deepcopy(orig_mlp.down_proj).float()
        self.width_pct = 100

    def _active_d(self) -> int:
        if self.width_pct == 100:
            return self.d_ff
        if self.width_pct == 75:
            return (3 * self.d_ff) // 4
        return self.d_ff // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = self._active_d()
        dt = x.dtype
        g = F.linear(x, self.gate_proj.weight[:d].to(dt))
        u = F.linear(x, self.up_proj.weight[:d].to(dt))
        return F.linear(F.silu(g) * u, self.down_proj.weight[:, :d].to(dt))


class ElasticParallelMLP(nn.Module):
    """EditFormer-in-MLP: `core` (50%) writes to residual `h`; `side1` (25%) & `side2` (25%)
    read `x.detach()` and accumulate into shared parallel bus `z_box[0]` summed before `final_norm` (fp32 master weights)."""

    def __init__(self, orig_mlp: nn.Module, z_box: list[torch.Tensor | None]) -> None:
        super().__init__()
        self.d_ff = orig_mlp.gate_proj.out_features
        self.d_core = self.d_ff // 2
        self.d_s1 = self.d_ff // 4
        self.d_s2 = self.d_ff - self.d_core - self.d_s1
        self.z_box = z_box
        self.width_pct = 100

        self.gate_proj = copy.deepcopy(orig_mlp.gate_proj).float()
        self.up_proj = copy.deepcopy(orig_mlp.up_proj).float()
        self.down_core = nn.Linear(self.d_core, orig_mlp.down_proj.out_features, bias=False)
        self.down_side = nn.Linear(self.d_s1 + self.d_s2, orig_mlp.down_proj.out_features, bias=False)
        with torch.no_grad():
            self.down_core.weight.copy_(orig_mlp.down_proj.weight[:, : self.d_core].float())
            # Zero-init `down_side` so step 0 has zero shock to `final_norm` while keeping pretrained gate/up features
            self.down_side.weight.zero_()
        self.down_core.to(device=orig_mlp.down_proj.weight.device, dtype=torch.float32)
        self.down_side.to(device=orig_mlp.down_proj.weight.device, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        gc = F.linear(x, self.gate_proj.weight[: self.d_core].to(dt))
        uc = F.linear(x, self.up_proj.weight[: self.d_core].to(dt))
        out_c = F.linear(F.silu(gc) * uc, self.down_core.weight.to(dt))

        if self.width_pct > 50:
            d_side = self.d_s1 if self.width_pct == 75 else (self.d_s1 + self.d_s2)
            xd = x.detach()
            gs = F.linear(xd, self.gate_proj.weight[self.d_core : self.d_core + d_side].to(dt))
            us = F.linear(xd, self.up_proj.weight[self.d_core : self.d_core + d_side].to(dt))
            dz = F.linear(F.silu(gs) * us, self.down_side.weight[:, :d_side].to(dt))
            self.z_box[0] = dz if self.z_box[0] is None else (self.z_box[0] + dz)
        return out_c


def _set_width(model: nn.Module, width_pct: int) -> None:
    bb = _get_backbone(model)
    for lyr in bb.layers:
        if hasattr(lyr.mlp, "width_pct"):
            lyr.mlp.width_pct = width_pct


@torch.no_grad()
def _compute_neuron_order(model: nn.Module, calib_seqs: list[list[int]], dev: str) -> list[torch.Tensor]:
    """Rank MLP neurons by `RMS(silu(gate)*up) * ||down_proj_col||_2` on calibration data."""
    bb = _get_backbone(model)
    n_layers = len(bb.layers)
    sq_sums: list[torch.Tensor] = [
        torch.zeros(lyr.mlp.gate_proj.out_features, dtype=torch.float64, device=dev)
        for lyr in bb.layers
    ]
    counts = [0] * n_layers
    handles: list[Any] = []

    for li, lyr in enumerate(bb.layers):
        def _mk(idx: int):
            def _pre(_m, inp):
                a = inp[0].detach().float()
                sq_sums[idx] += a.pow(2).sum(dim=(0, 1)).double()
                counts[idx] += int(a.shape[0] * a.shape[1])
            return _pre
        handles.append(lyr.mlp.down_proj.register_forward_pre_hook(_mk(li)))

    model.eval()
    for ids in calib_seqs:
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        _ = model(input_ids=x, use_cache=False)

    for h in handles:
        h.remove()

    orders: list[torch.Tensor] = []
    for li, lyr in enumerate(bb.layers):
        rms = torch.sqrt(sq_sums[li] / max(1, counts[li])).float()
        col_norm = lyr.mlp.down_proj.weight.detach().float().norm(dim=0)
        score = rms * col_norm
        orders.append(torch.argsort(score, descending=True).cpu())
    return orders


@torch.no_grad()
def _permute_mlps(model: nn.Module, orders: list[torch.Tensor]) -> None:
    bb = _get_backbone(model)
    for lyr, perm in zip(bb.layers, orders):
        p = perm.to(lyr.mlp.gate_proj.weight.device)
        lyr.mlp.gate_proj.weight.copy_(lyr.mlp.gate_proj.weight[p])
        lyr.mlp.up_proj.weight.copy_(lyr.mlp.up_proj.weight[p])
        lyr.mlp.down_proj.weight.copy_(lyr.mlp.down_proj.weight[:, p])


def _install_elastic_mlps(model: nn.Module, kind: str) -> tuple[list[torch.Tensor | None], list[Any]]:
    bb = _get_backbone(model)
    z_box: list[torch.Tensor | None] = [None]
    hooks: list[Any] = []
    for lyr in bb.layers:
        if kind == "nested":
            lyr.mlp = ElasticNestedMLP(lyr.mlp)
        elif kind == "parallel":
            lyr.mlp = ElasticParallelMLP(lyr.mlp, z_box)
        else:
            raise ValueError(kind)

    if kind == "parallel":
        # Clear z_box at layer 0 input, add z_box[0] right before final norm!
        def _clear_pre(_m, _inp):
            z_box[0] = None

        def _add_z_pre(_m, inp):
            z = z_box[0]
            z_box[0] = None
            if z is None:
                return inp
            return (inp[0] + z.to(inp[0].dtype),) + inp[1:]

        hooks.append(bb.layers[0].register_forward_pre_hook(_clear_pre))
        hooks.append(bb.norm.register_forward_pre_hook(_add_z_pre))
    return z_box, hooks


def _train_upcycle_kl(
    student: nn.Module,
    teacher: nn.Module,
    train_seqs: list[list[int]],
    *,
    steps: int,
    bs: int,
    lr: float,
    dev: str,
    seed: int,
    tag: str,
) -> dict[str, Any]:
    bb = _get_backbone(student)
    for p in student.parameters():
        p.requires_grad_(False)
    pretrained_params: list[nn.Parameter] = []
    zeroinit_params: list[nn.Parameter] = []
    for lyr in bb.layers:
        for name, p in lyr.mlp.named_parameters():
            p.requires_grad_(True)
            if "down_side" in name:
                zeroinit_params.append(p)
            else:
                pretrained_params.append(p)
    trainable = pretrained_params + zeroinit_params
    param_groups = [{"params": pretrained_params, "lr": lr}]
    if zeroinit_params:
        param_groups.append({"params": zeroinit_params, "lr": lr * 5.0})
    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
    warmup = max(1, steps // 10)

    def _lr_lambda(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    rng = random.Random(seed)
    teacher.eval()
    student.train()
    losses: list[float] = []
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        batch = [train_seqs[rng.randrange(len(train_seqs))] for _ in range(bs)]
        L = min(len(s) for s in batch)
        x = torch.tensor([s[:L] for s in batch], dtype=torch.long, device=dev)

        with torch.no_grad():
            t_logits = teacher(input_ids=x, use_cache=False).logits[:, :-1, :].float()
            t_log_p = F.log_softmax(t_logits, dim=-1)
            t_p = t_log_p.exp()
            del t_logits

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        tgt = x[:, 1:]
        for w in (100, 75, 50):
            _set_width(student, w)
            s_logits = student(input_ids=x, use_cache=False).logits[:, :-1, :].float()
            s_log_p = F.log_softmax(s_logits, dim=-1)
            kl = (t_p * (t_log_p - s_log_p)).sum(dim=-1).mean()
            ce = F.cross_entropy(s_logits.reshape(-1, s_logits.shape[-1]), tgt.reshape(-1))
            loss = (kl + 0.1 * ce) / 3.0
            loss.backward()
            step_loss += float(loss.item())
            del s_logits, s_log_p, kl, ce, loss

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)
        del t_log_p, t_p, x, tgt
        if step % max(steps // 4, 1) == 0 or step == steps:
            print(f"  [{tag:22s}] step {step:3d}/{steps} loss={np.mean(losses[-20:]):.4f}", flush=True)

    student.eval()
    return {
        "final_loss": round(float(np.mean(losses[-20:])), 4),
        "train_s": round(time.perf_counter() - t0, 2),
        "trainable_params": sum(p.numel() for p in trainable),
    }


@torch.no_grad()
def _eval_ppl(model: nn.Module, seqs: list[list[int]], dev: str) -> float:
    total_nll, total_tok = 0.0, 0
    model.eval()
    for ids in seqs:
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        logits = model(input_ids=x, use_cache=False).logits[:, :-1, :].float()
        tgt = x[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum")
        total_nll += float(loss.item())
        total_tok += int(tgt.numel())
    return round(float(math.exp(min(total_nll / max(1, total_tok), 20.0))), 4)


@torch.no_grad()
def _eval_arc(model: nn.Module, tok: Any, items: list[dict[str, Any]], dev: str) -> float:
    """Zero-shot length-normalized log-likelihood accuracy on ARC multiple-choice questions."""
    correct = 0
    model.eval()
    for it in items:
        q = f"Question: {it['question']}\nAnswer:"
        q_ids = tok.encode(q, add_special_tokens=False)
        best_i, best_sc = -1, -1e9
        for ci, choice in enumerate(it["choices"]):
            c_ids = tok.encode(" " + choice, add_special_tokens=False)
            if not c_ids:
                continue
            ids = q_ids + c_ids
            x = torch.tensor([ids], dtype=torch.long, device=dev)
            logits = model(input_ids=x, use_cache=False).logits[0, len(q_ids) - 1 : len(ids) - 1, :].float()
            tgt = torch.tensor(c_ids, dtype=torch.long, device=dev)
            nll = F.cross_entropy(logits, tgt, reduction="mean").item()
            sc = -nll
            if sc > best_sc:
                best_sc = sc
                best_i = ci
        if best_i == it["gold_idx"]:
            correct += 1
    return round(correct / max(1, len(items)), 4)


@torch.no_grad()
def _bench_tok_s(model: nn.Module, vocab_size: int, dev: str, bs: int = 16, seq: int = 128) -> float:
    x = torch.randint(0, min(vocab_size, 32000), (bs, seq), device=dev)
    for _ in range(2):
        _ = model(input_ids=x, use_cache=False)
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 8
    for _ in range(iters):
        _ = model(input_ids=x, use_cache=False)
    if dev == "cuda":
        torch.cuda.synchronize()
    return round((bs * seq * iters) / (time.perf_counter() - t0), 1)


def _eval_all_widths(
    model: nn.Module,
    tok: Any,
    wiki_test_seqs: list[list[int]],
    arc_easy: list[dict[str, Any]],
    arc_chal: list[dict[str, Any]],
    vocab_size: int,
    dev: str,
    tag: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for w in (100, 75, 50):
        _set_width(model, w)
        ppl = _eval_ppl(model, wiki_test_seqs, dev)
        ae = _eval_arc(model, tok, arc_easy, dev)
        ac = _eval_arc(model, tok, arc_chal, dev)
        tps = _bench_tok_s(model, vocab_size, dev)
        out[str(w)] = {"wiki_ppl": ppl, "arc_easy": ae, "arc_challenge": ac, "prefill_tok_s_bs16": tps}
        print(f"  [{tag:22s} @{w:3d}%] wiki_ppl={ppl} arc_easy={ae:.4f} arc_chal={ac:.4f} tok/s={tps}", flush=True)
    return out


def run_smoke() -> dict[str, Any]:
    class _ToyMLP(nn.Module):
        def __init__(self, d: int = 32, h: int = 64) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d, h, bias=False)
            self.up_proj = nn.Linear(d, h, bias=False)
            self.down_proj = nn.Linear(h, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _ToyLayer(nn.Module):
        def __init__(self, d: int = 32, h: int = 64) -> None:
            super().__init__()
            self.mlp = _ToyMLP(d, h)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.mlp(x)

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.embed = nn.Embedding(64, 32)
            self.model.layers = nn.ModuleList([_ToyLayer(32, 64) for _ in range(2)])
            self.model.norm = nn.LayerNorm(32)
            self.lm_head = nn.Linear(32, 64, bias=False)

        def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
            h = self.model.embed(input_ids)
            for lyr in self.model.layers:
                h = lyr(h)
            return type("Out", (), {"logits": self.lm_head(self.model.norm(h))})()

    torch.manual_seed(0)
    teacher = _ToyModel().eval()
    seqs = [list(range(1, 17)) for _ in range(8)]
    orders = _compute_neuron_order(teacher, seqs[:4], "cpu")

    s_nested = copy.deepcopy(teacher)
    _permute_mlps(s_nested, orders)
    _install_elastic_mlps(s_nested, "nested")
    tr_n = _train_upcycle_kl(s_nested, teacher, seqs, steps=2, bs=2, lr=1e-3, dev="cpu", seed=0, tag="smoke_nested")

    s_par = copy.deepcopy(teacher)
    _permute_mlps(s_par, orders)
    _, hooks = _install_elastic_mlps(s_par, "parallel")
    tr_p = _train_upcycle_kl(s_par, teacher, seqs, steps=2, bs=2, lr=1e-3, dev="cpu", seed=0, tag="smoke_parallel")
    for h in hooks:
        h.remove()
    assert tr_n["trainable_params"] == tr_p["trainable_params"]
    return {"mode": "smoke", "trainable_params_matched": tr_n["trainable_params"], "passed": True}


def run_real(model_path: str, steps: int = 200, bs: int = 4, lr: float = 2e-5, seed: int = 42, only_parallel: bool = False) -> dict[str, Any]:
    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    dev = "cuda"
    dtype = torch.bfloat16
    torch.manual_seed(seed)

    print(f"[load] loading {model_path} ({dtype})...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    teacher = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, trust_remote_code=True).to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    vocab_size = int(teacher.config.vocab_size if hasattr(teacher.config, "vocab_size") else teacher.config.text_config.vocab_size)

    # Datasets: WikiText-2 (train + test) + ARC-Easy (train + test) + ARC-Challenge (test)
    df_wk_tr = pd.read_parquet(hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet", repo_type="dataset"))
    df_wk_te = pd.read_parquet(hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset"))
    wk_tr_txt = [str(t).strip() for t in df_wk_tr["text"] if len(str(t).strip()) > 200 and not str(t).strip().startswith("=")]
    wk_te_txt = [str(t).strip() for t in df_wk_te["text"] if len(str(t).strip()) > 160 and not str(t).strip().startswith("=")][:60]

    ds_ae_tr = load_dataset("allenai/ai2_arc", "ARC-Easy", split="train")
    ds_ae_te = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    ds_ac_te = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")

    def _parse_arc(ds: Any, limit: int) -> list[dict[str, Any]]:
        out = []
        for row in ds:
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            ak = row["answerKey"]
            if ak not in labels:
                continue
            out.append({"question": row["question"], "choices": texts, "gold_idx": labels.index(ak)})
            if len(out) >= limit:
                break
        return out

    arc_easy_test = _parse_arc(ds_ae_te, 200)
    arc_chal_test = _parse_arc(ds_ac_te, 150)

    # Build mixed 256-token distillation corpus (WikiText-2 train + ARC-Easy train Q&A)
    train_seqs: list[list[int]] = []
    for txt in wk_tr_txt[:800]:
        ids = tok.encode(txt, add_special_tokens=False)[:256]
        if len(ids) >= 64:
            train_seqs.append(ids)
    for row in ds_ae_tr:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        ak = row["answerKey"]
        if ak in labels:
            ans = texts[labels.index(ak)]
            s = f"Question: {row['question']}\nAnswer: {ans}"
            ids = tok.encode(s, add_special_tokens=False)[:256]
            if len(ids) >= 24:
                train_seqs.append(ids)
    wiki_test_seqs = [tok.encode(t, add_special_tokens=False)[:256] for t in wk_te_txt]
    wiki_test_seqs = [s for s in wiki_test_seqs if len(s) >= 24]
    print(f"[data] train_seqs={len(train_seqs)} wiki_test={len(wiki_test_seqs)} arc_easy={len(arc_easy_test)} arc_chal={len(arc_chal_test)}", flush=True)

    # 1. Importance ordering on 64 calibration seqs
    orders = _compute_neuron_order(teacher, train_seqs[:64], dev)

    eval_pruned: dict[str, Any] = {}
    eval_nested: dict[str, Any] = {}
    tr_nested: dict[str, Any] = {}
    if not only_parallel:
        # 2. Arm 0: Unrefit pruned baseline (importance-ordered nested slice, 0 training steps)
        print("[arm0] evaluating pruned_no_refit...", flush=True)
        m_pruned = copy.deepcopy(teacher)
        _permute_mlps(m_pruned, orders)
        _install_elastic_mlps(m_pruned, "nested")
        eval_pruned = _eval_all_widths(m_pruned, tok, wiki_test_seqs, arc_easy_test, arc_chal_test, vocab_size, dev, "pruned_no_refit")

        # 3. Arm 1: MatFormer (`nested_mlp`) upcycling
        print("[arm1] training nested_mlp (MatFormer)...", flush=True)
        tr_nested = _train_upcycle_kl(m_pruned, teacher, train_seqs, steps=steps, bs=bs, lr=lr, dev=dev, seed=seed, tag="nested_mlp")
        eval_nested = _eval_all_widths(m_pruned, tok, wiki_test_seqs, arc_easy_test, arc_chal_test, vocab_size, dev, "nested_mlp")
        del m_pruned
        torch.cuda.empty_cache()

    # 4. Arm 2: EditFormer-in-MLP (`parallel_editformer_mlp`) upcycling
    print("[arm2] training parallel_editformer_mlp...", flush=True)
    m_par = copy.deepcopy(teacher)
    _permute_mlps(m_par, orders)
    _, hooks = _install_elastic_mlps(m_par, "parallel")
    tr_par = _train_upcycle_kl(m_par, teacher, train_seqs, steps=steps, bs=bs, lr=lr, dev=dev, seed=seed, tag="parallel_editformer")
    eval_par = _eval_all_widths(m_par, tok, wiki_test_seqs, arc_easy_test, arc_chal_test, vocab_size, dev, "parallel_editformer")
    for h in hooks:
        h.remove()
    del m_par
    torch.cuda.empty_cache()

    return {
        "experiment": "editformer_mlp_upcycle_qwen35_08b",
        "model": "Qwen/Qwen3.5-0.8B",
        "gpu_name": torch.cuda.get_device_name(0),
        "config": {"steps": steps, "bs": bs, "lr": lr, "seed": seed, "n_train_seqs": len(train_seqs), "only_parallel": only_parallel},
        "train_stats": {"nested_mlp": tr_nested, "parallel_editformer_mlp": tr_par},
        "eval": {
            "pruned_no_refit": eval_pruned,
            "nested_mlp": eval_nested,
            "parallel_editformer_mlp": eval_par,
        },
        "total_s": round(time.perf_counter() - t0, 2),
    }


# Modal entrypoint (reuses `/vol/models/Qwen3.5-0.8B` on `wsi-runs`)
try:
    import modal

    vol = modal.Volume.from_name("wsi-runs", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch",
            "transformers",
            "datasets",
            "pandas",
            "pyarrow",
            "safetensors",
            "huggingface_hub",
            "hf_transfer",
            "accelerate",
            "numpy",
            "flash-linear-attention",
        )
        .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/vol/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    )
    app = modal.App("wsi-editformer-mlp-upcycle-qwen08b", image=image)

    @app.function(gpu="A100-40GB", volumes={"/vol": vol}, timeout=1800)
    def run_modal_a100(steps: int = 200, lr: float = 2e-5, only_parallel: bool = False) -> dict[str, Any]:
        from huggingface_hub import snapshot_download

        model_dir = "/vol/models/Qwen3.5-0.8B"
        if not os.path.exists(f"{model_dir}/config.json"):
            snapshot_download("Qwen/Qwen3.5-0.8B", local_dir=model_dir)
            vol.commit()
        res = run_real(model_dir, steps=steps, lr=lr, only_parallel=only_parallel)
        _atomic_json("/vol/editformer/results_editformer_mlp_upcycle_qwen08b_v2_arm.json", res)
        vol.commit()
        return res

    @app.local_entrypoint()
    def modal_main(steps: int = 200, lr: float = 2e-5, only_parallel: bool = False) -> None:
        res = run_modal_a100.remote(steps=steps, lr=lr, only_parallel=only_parallel)
        out_name = "results_editformer_mlp_upcycle_qwen08b_v2_parallel.json" if only_parallel else "results_editformer_mlp_upcycle_qwen08b_v2.json"
        out = _atomic_json(ROOT / "benchmarks" / "editformer" / out_name, res)
        print(f"Saved -> {out}", flush=True)
        print(json.dumps(res["eval"], indent=2), flush=True)
except Exception:
    pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "editformer" / "results_editformer_mlp_upcycle_qwen08b.json"))
    args = ap.parse_args()
    res = run_smoke() if args.smoke else run_real(args.model, steps=args.steps)
    if not args.smoke and args.out:
        _atomic_json(args.out, res)
    print(json.dumps(res, indent=2), flush=True)
