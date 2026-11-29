"""Big-to-Small Distillation: Split-Depth Acyclic Bus vs Parameter-Matched MLP LoRA (Qwen2.5 3B -> 0.5B).

Head-to-head on GSM8K using the exact same split, seed, teacher traces, and ~7.9 MB budget
as `scripts/experiment_parallel_side_distill_qwen.py`:
  1. `base_0.5b`: frozen Qwen2.5-0.5B-Instruct (`core`)
  2. `split_depth`: strictly acyclic Split-Depth DAG (`Read L0..11 -> Write Attn L12..22 + bounded logits`,
     ~4.12M params / 7.85 MB fp16). Read Half has exact `hydra_retention = 1.000` & zero backprop through L0..11,
     while Write Half re-enters attention in L12..22 so upper layers can chain multi-step arithmetic.
  3. `lora_mlp`: parameter-matched MLP LoRA (`r=10` on gate/up/down across all 24 layers, 4.15M params / 7.91 MB fp16).

Checks:
  - Byte-for-byte frozen base (`sha256` preserved)
  - Exact Read-Half `c_drift == 0.0` (acyclic DAG verified)
  - GSM8K exact match + paired bootstrap 95% CIs (`split_depth vs base`, `split_depth vs lora`, `lora vs base`)
  - WikiText-2 PPL plugged & unplugged (exact `0.0000` forgetting when unplugged)
  - Peak training VRAM, train time, hot-swap latency, and `bs=16` prefill `tok/s`
  - Fast CPU `--smoke` test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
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


def _model_params_sha256(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _extract_gsm8k_answer(text: str) -> str | None:
    m = re.search(r"####\s*(-?\d[\d,\.]*)", text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    if nums:
        return nums[-1].replace(",", "").strip().rstrip(".")
    return None


def _answers_match(pred: str | None, gold: str | None) -> bool:
    if pred is None or gold is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-4
    except ValueError:
        return pred.strip() == gold.strip()


def _paired_bootstrap(a: list[bool], b: list[bool], n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    n = len(aa)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = aa[idx].mean(axis=1) - bb[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "n": int(n),
        "acc_a": round(float(aa.mean()), 4),
        "acc_b": round(float(bb.mean()), 4),
        "diff": round(float(aa.mean() - bb.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "wins": int(((aa == 1) & (bb == 0)).sum()),
        "losses": int(((aa == 0) & (bb == 1)).sum()),
    }


class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SplitDepthBus(nn.Module):
    """Acyclic Split-Depth Bus: Read L0..mid (detached) -> Write Attn mid+1..end + Bounded Logits."""

    def __init__(
        self,
        d_model: int,
        read_layers: list[int],
        write_attn_layers: list[int],
        d_control: int = 256,
        d_hidden: int = 544,
        z_cap: float = 3.5,
        logit_cap: float = 12.0,
    ) -> None:
        super().__init__()
        assert max(read_layers) < min(write_attn_layers), "DAG violation: read_layers must precede write_attn_layers"
        self.read_layers = list(read_layers)
        self.write_attn_layers = list(write_attn_layers)
        self.d_control = d_control
        self.d_hidden = d_hidden
        self.z_cap = float(z_cap)
        self.logit_cap = float(logit_cap)
        self.active = True
        self._read_buf: dict[int, torch.Tensor] = {}
        self._z_capped: torch.Tensor | None = None
        self._handles: list[Any] = []

        self.writers = nn.ModuleList(
            [
                nn.Sequential(
                    _RMSNorm(d_model),
                    nn.Linear(d_model, d_hidden, bias=False),
                    nn.SiLU(),
                    nn.Linear(d_hidden, d_control, bias=False),
                )
                for _ in read_layers
            ]
        )
        self.attn_writers = nn.ModuleList(
            [nn.Linear(d_control, d_model, bias=False) for _ in write_attn_layers]
        )
        self.out_proj = nn.Linear(d_control, d_model, bias=False)

        for w in self.writers:
            nn.init.normal_(w[3].weight, std=0.01)
        for aw in self.attn_writers:
            nn.init.zeros_(aw.weight)
        nn.init.zeros_(self.out_proj.weight)

    def _compute_z_capped(self, hs: list[torch.Tensor]) -> torch.Tensor:
        z = None
        for w, h in zip(self.writers, hs):
            dz = w(h.float())
            z = dz if z is None else (z + dz)
        assert z is not None
        return self.z_cap * torch.tanh(z / self.z_cap)

    def attach(self, model: nn.Module) -> "SplitDepthBus":
        self.detach()
        layers = model.model.layers
        last_read = max(self.read_layers)

        for li in self.read_layers:
            def _mk_read(idx: int):
                def _h(_m, _i, out):
                    if not self.active:
                        return
                    h = out[0] if isinstance(out, tuple) else out
                    self._read_buf[idx] = h.detach()
                    if idx == last_read and len(self._read_buf) == len(self.read_layers):
                        hs = [self._read_buf[k] for k in self.read_layers]
                        self._read_buf.clear()
                        self._z_capped = self._compute_z_capped(hs)
                return _h
            self._handles.append(layers[li].register_forward_hook(_mk_read(li)))

        for wi, li in enumerate(self.write_attn_layers):
            def _mk_write(w_idx: int):
                def _h(_m, _i, out):
                    if not self.active or self._z_capped is None:
                        return out
                    if isinstance(out, tuple):
                        h0 = out[0]
                        zc = self._z_capped[:, -h0.shape[1]:, :]
                        delta = self.attn_writers[w_idx](zc).to(h0.dtype)
                        return (h0 + delta,) + out[1:]
                    zc = self._z_capped[:, -out.shape[1]:, :]
                    delta = self.attn_writers[w_idx](zc).to(out.dtype)
                    return out + delta
                return _h
            self._handles.append(layers[li].self_attn.register_forward_hook(_mk_write(wi)))

        lm_head = model.lm_head

        def _head_hook(_m, _i, out):
            if not self.active or self._z_capped is None:
                return out
            zc = self._z_capped[:, -out.shape[1]:, :]
            dh = self.out_proj(zc).to(lm_head.weight.dtype)
            dl = F.linear(dh, lm_head.weight).float()
            dl = self.logit_cap * torch.tanh(dl / self.logit_cap)
            if not self.training:
                self._z_capped = None
            return out + dl.to(out.dtype)

        self._handles.append(lm_head.register_forward_hook(_head_hook))
        return self

    def detach(self) -> None:
        self._read_buf.clear()
        self._z_capped = None
        for h in self._handles:
            h.remove()
        self._handles.clear()


class MLPLoRABank(nn.Module):
    """Parameter-matched MLP LoRA baseline (`r=10` on gate/up/down across all layers)."""

    def __init__(self, model: nn.Module, rank: int = 10, alpha: float = 20.0) -> None:
        super().__init__()
        self.rank = rank
        self.scale = alpha / float(rank)
        self.active = True
        self._handles: list[Any] = []
        self._targets: list[tuple[nn.Linear, str]] = []
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()

        for li, layer in enumerate(model.model.layers):
            for proj_name in ("gate_proj", "up_proj", "down_proj"):
                lin: nn.Linear = getattr(layer.mlp, proj_name)
                key = f"L{li}_{proj_name}"
                p_a = nn.Parameter(torch.empty(rank, lin.in_features))
                p_b = nn.Parameter(torch.zeros(lin.out_features, rank))
                nn.init.kaiming_uniform_(p_a, a=math.sqrt(5))
                self.A[key] = p_a
                self.B[key] = p_b
                self._targets.append((lin, key))

    def attach(self) -> "MLPLoRABank":
        self.detach()
        for lin, key in self._targets:
            def _mk(k: str):
                def _hook(_mod, inp, out):
                    if not self.active:
                        return out
                    x = inp[0].float()
                    delta = F.linear(F.linear(x, self.A[k]), self.B[k]) * self.scale
                    return out + delta.to(out.dtype)
                return _hook
            self._handles.append(lin.register_forward_hook(_mk(key)))
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def _format_gsm_prompt(tok: Any, question: str) -> str:
    msgs = [
        {"role": "system", "content": "Solve the math problem step by step. Put the final numeric answer after ####."},
        {"role": "user", "content": question},
    ]
    if hasattr(tok, "apply_chat_template"):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    return f"Question: {question}\nSolve step by step and end with #### <number>.\nAnswer:\n"


@torch.no_grad()
def _generate_greedy(
    model: nn.Module, tok: Any, prompts: list[str], dev: str, max_new_tokens: int = 256, batch_size: int = 32
) -> list[str]:
    outs: list[str] = []
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model.eval()
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(dev)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        for j in range(len(batch)):
            outs.append(tok.decode(gen[j, in_len:], skip_special_tokens=True))
    tok.padding_side = old_side
    return outs


def _train_module_sft(
    base_model: nn.Module,
    trainable_module: nn.Module,
    samples: list[tuple[list[int], int]],
    *,
    steps: int,
    bs: int,
    lr: float,
    dev: str,
    seed: int,
    tag: str,
) -> dict[str, Any]:
    params = list(trainable_module.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
    rng = random.Random(seed)
    base_model.eval()
    trainable_module.train()
    losses: list[float] = []
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        batch = [samples[rng.randrange(len(samples))] for _ in range(bs)]
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for ids, p_len in batch:
            ln = len(ids)
            x = torch.tensor([ids], dtype=torch.long, device=dev)
            labels = torch.full((1, ln), -100, dtype=torch.long, device=dev)
            if p_len < ln:
                labels[0, p_len:ln] = x[0, p_len:ln]
            out = base_model(input_ids=x, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            tgt = labels[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100) / bs
            loss.backward()
            step_loss += float(loss.item())
            del out, logits, tgt, loss, x, labels
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)
        if step % max(steps // 4, 1) == 0 or step == steps:
            print(f"  [{tag:16s}] step {step:3d}/{steps} loss={np.mean(losses[-20:]):.4f}", flush=True)

    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if dev == "cuda" else 0.0
    trainable_module.eval()
    return {"final_loss": round(float(np.mean(losses[-20:])), 4), "train_s": round(time.perf_counter() - t0, 2), "peak_vram_mb": peak_mb}


@torch.no_grad()
def _eval_wikitext_ppl(model: nn.Module, tok: Any, texts: list[str], dev: str) -> float:
    total_nll, total_tok = 0.0, 0
    model.eval()
    for txt in texts:
        ids = tok.encode(txt, add_special_tokens=False)[:256]
        if len(ids) < 24:
            continue
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        logits = model(input_ids=x, use_cache=False).logits[:, :-1, :].float()
        tgt = x[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum")
        total_nll += float(loss.item())
        total_tok += int(tgt.numel())
    return round(float(math.exp(min(total_nll / max(1, total_tok), 20.0))), 4)


@torch.no_grad()
def _bench_prefill_tok_s(model: nn.Module, dev: str, vocab_size: int, bs: int = 16, seq: int = 128) -> float:
    x = torch.randint(0, min(vocab_size, 32000), (bs, seq), device=dev)
    for _ in range(3):
        _ = model(input_ids=x, use_cache=False)
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 10
    for _ in range(iters):
        _ = model(input_ids=x, use_cache=False)
    if dev == "cuda":
        torch.cuda.synchronize()
    return round((bs * seq * iters) / (time.perf_counter() - t0), 1)


@torch.no_grad()
def _verify_read_half_zero_drift(model: nn.Module, bus: SplitDepthBus, dev: str, vocab_size: int) -> float:
    """Verify exact 0.0 drift at the last Read-Half layer when SplitDepthBus is active vs inactive."""
    x = torch.randint(0, min(vocab_size, 32000), (2, 32), device=dev)
    cap: list[torch.Tensor] = []
    last_read = max(bus.read_layers)

    def _cap(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        cap.append(h.detach().float().clone())

    hdl = model.model.layers[last_read].register_forward_hook(_cap)
    bus.active = False
    _ = model(input_ids=x, use_cache=False)
    bus.active = True
    _ = model(input_ids=x, use_cache=False)
    hdl.remove()
    return float((cap[0] - cap[1]).abs().max().item())


def run_smoke() -> dict[str, Any]:
    class _ToyMLP(nn.Module):
        def __init__(self, d: int = 32, h: int = 64) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d, h, bias=False)
            self.up_proj = nn.Linear(d, h, bias=False)
            self.down_proj = nn.Linear(h, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _ToyAttn(nn.Module):
        def __init__(self, d: int = 32) -> None:
            super().__init__()
            self.proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x)

    class _ToyLayer(nn.Module):
        def __init__(self, d: int = 32, h: int = 64) -> None:
            super().__init__()
            self.self_attn = _ToyAttn(d)
            self.mlp = _ToyMLP(d, h)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.self_attn(x)
            return x + self.mlp(x)

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.embed = nn.Embedding(64, 32)
            self.model.layers = nn.ModuleList([_ToyLayer(32, 64) for _ in range(4)])
            self.lm_head = nn.Linear(32, 64, bias=False)

        def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
            h = self.model.embed(input_ids)
            for lyr in self.model.layers:
                h = lyr(h)
            return type("Out", (), {"logits": self.lm_head(h)})()

    torch.manual_seed(0)
    m = _ToyModel()
    for p in m.parameters():
        p.requires_grad_(False)
    sha0 = _model_params_sha256(m)
    samples = [([1, 2, 3, 4, 5, 6, 7, 8], 3) for _ in range(8)]

    bus = SplitDepthBus(32, read_layers=[0, 1], write_attn_layers=[2, 3], d_control=8, d_hidden=16).attach(m)
    _train_module_sft(m, bus, samples, steps=2, bs=2, lr=1e-3, dev="cpu", seed=0, tag="smoke_split")
    drift = _verify_read_half_zero_drift(m, bus, "cpu", 64)
    bus.detach()
    assert _model_params_sha256(m) == sha0
    assert drift == 0.0, f"Read-half drift {drift}"

    lora = MLPLoRABank(m, rank=4, alpha=8.0).attach()
    _train_module_sft(m, lora, samples, steps=2, bs=2, lr=1e-3, dev="cpu", seed=0, tag="smoke_lora")
    lora.detach()
    assert _model_params_sha256(m) == sha0
    return {"mode": "smoke", "base_sha256_preserved": True, "read_half_drift": drift, "passed": True}


def run_real(args: argparse.Namespace) -> dict[str, Any]:
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    torch.manual_seed(args.seed)

    df_tr = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset"))
    df_te = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset"))
    df_wk = pd.read_parquet(hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset"))
    wiki_texts = [str(t).strip() for t in df_wk["text"] if len(str(t).strip()) > 160 and not str(t).strip().startswith("=")][:60]

    tr_q = [str(q).strip() for q in df_tr["question"][: args.n_train]]
    tr_gold = [_extract_gsm8k_answer(str(a)) for a in df_tr["answer"][: args.n_train]]
    te_q = [str(q).strip() for q in df_te["question"][: args.n_test]]
    te_gold = [_extract_gsm8k_answer(str(a)) for a in df_te["answer"][: args.n_test]]

    # 1. Generate (or load cached) verified correct traces from 3B Teacher
    cache_path = Path(args.teacher_cache) if args.teacher_cache else None
    if cache_path and cache_path.exists():
        print(f"[teacher] loading cached traces from {cache_path}...", flush=True)
        c_data = json.loads(cache_path.read_text(encoding="utf-8"))
        kept_pairs = [(p, a) for p, a in c_data["kept_pairs"]]
        teacher_test_ok = [bool(v) for v in c_data["teacher_test_ok"]]
        teacher_test_acc = float(c_data["teacher_test_acc"])
        print(f"[teacher] loaded {len(kept_pairs)}/{len(tr_q)} cached traces | teacher test acc={teacher_test_acc:.4f}", flush=True)
    else:
        print(f"[teacher] loading {args.teacher} ({dtype})...", flush=True)
        t_tok = AutoTokenizer.from_pretrained(args.teacher)
        teacher = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=dtype).to(dev).eval()
        tr_prompts = [_format_gsm_prompt(t_tok, q) for q in tr_q]
        t_gen0 = time.perf_counter()
        t_outs = _generate_greedy(teacher, t_tok, tr_prompts, dev, max_new_tokens=args.max_new_tokens, batch_size=args.eval_bs)
        t_te_prompts = [_format_gsm_prompt(t_tok, q) for q in te_q]
        t_te_outs = _generate_greedy(teacher, t_tok, t_te_prompts, dev, max_new_tokens=args.max_new_tokens, batch_size=args.eval_bs)
        teacher_test_ok = [_answers_match(_extract_gsm8k_answer(o), g) for o, g in zip(t_te_outs, te_gold)]
        teacher_test_acc = round(float(np.mean(teacher_test_ok)), 4)

        kept_pairs = []
        for p_str, ans_str, gold in zip(tr_prompts, t_outs, tr_gold):
            if _answers_match(_extract_gsm8k_answer(ans_str), gold):
                kept_pairs.append((p_str, ans_str))
        print(
            f"[teacher] kept {len(kept_pairs)}/{len(tr_q)} correct train traces | teacher test acc={teacher_test_acc:.4f} ({time.perf_counter() - t_gen0:.1f}s)",
            flush=True,
        )
        if cache_path:
            _atomic_json(cache_path, {
                "teacher": args.teacher,
                "n_train": args.n_train,
                "n_test": args.n_test,
                "teacher_test_acc": teacher_test_acc,
                "teacher_test_ok": teacher_test_ok,
                "kept_pairs": kept_pairs,
            })
        del teacher
        if dev == "cuda":
            torch.cuda.empty_cache()

    # 2. Load frozen 0.5B Student
    print(f"[student] loading {args.student} ({dtype})...", flush=True)
    s_tok = AutoTokenizer.from_pretrained(args.student)
    if s_tok.pad_token_id is None:
        s_tok.pad_token_id = s_tok.eos_token_id
    student = AutoModelForCausalLM.from_pretrained(args.student, dtype=dtype).to(dev).eval()
    for p in student.parameters():
        p.requires_grad_(False)
    base_sha0 = _model_params_sha256(student)

    eos_id = int(s_tok.eos_token_id)
    train_samples: list[tuple[list[int], int]] = []
    for p_str, ans_str in kept_pairs:
        p_ids = s_tok.encode(p_str, add_special_tokens=False)
        a_ids = s_tok.encode(ans_str, add_special_tokens=False)[: args.max_new_tokens] + [eos_id]
        train_samples.append((p_ids + a_ids, len(p_ids)))

    s_te_prompts = [_format_gsm_prompt(s_tok, q) for q in te_q]

    # Eval Base 0.5B
    base_te_outs = _generate_greedy(student, s_tok, s_te_prompts, dev, max_new_tokens=args.max_new_tokens, batch_size=args.eval_bs)
    base_ok = [_answers_match(_extract_gsm8k_answer(o), g) for o, g in zip(base_te_outs, te_gold)]
    base_wiki_ppl = _eval_wikitext_ppl(student, s_tok, wiki_texts, dev)
    base_toks = _bench_prefill_tok_s(student, dev, int(student.config.vocab_size), bs=16)
    print(f"[base_0.5b] gsm8k={np.mean(base_ok):.4f} ({sum(base_ok)}/{len(base_ok)}) wiki_ppl={base_wiki_ppl} tok/s={base_toks}", flush=True)

    # 3. Train & Eval Split-Depth Bus (Read L0..11 -> Write Attn L12..22 + bounded logits, ~7.85 MB fp16)
    d_model = int(student.config.hidden_size)
    read_layers = [0, 3, 7, 11]
    write_attn_layers = [12, 14, 16, 18, 20, 22]
    sd_bus = SplitDepthBus(
        d_model=d_model,
        read_layers=read_layers,
        write_attn_layers=write_attn_layers,
        d_control=args.d_control,
        d_hidden=args.d_hidden,
    ).to(device=dev, dtype=torch.float32).attach(student)
    sd_params = sum(p.numel() for p in sd_bus.parameters())
    tr_sd = _train_module_sft(
        student, sd_bus, train_samples, steps=args.steps, bs=args.train_bs, lr=args.sd_lr,
        dev=dev, seed=args.seed, tag="split_depth",
    )
    assert _model_params_sha256(student) == base_sha0, "Base mutated during split_depth!"
    read_half_drift = _verify_read_half_zero_drift(student, sd_bus, dev, int(student.config.vocab_size))
    sd_te_outs = _generate_greedy(student, s_tok, s_te_prompts, dev, max_new_tokens=args.max_new_tokens, batch_size=args.eval_bs)
    sd_ok = [_answers_match(_extract_gsm8k_answer(o), g) for o, g in zip(sd_te_outs, te_gold)]
    sd_wiki_plugged = _eval_wikitext_ppl(student, s_tok, wiki_texts, dev)
    sd_toks = _bench_prefill_tok_s(student, dev, int(student.config.vocab_size), bs=16)
    t_sw = time.perf_counter()
    for _ in range(1000):
        sd_bus.active = False
        sd_bus.active = True
    hot_swap_ms = round((time.perf_counter() - t_sw) * 1000.0 / 2000.0, 6)
    sd_bus.active = False
    sd_wiki_unplugged = _eval_wikitext_ppl(student, s_tok, wiki_texts, dev)
    sd_bus.detach()
    del sd_bus
    if dev == "cuda":
        torch.cuda.empty_cache()
    print(
        f"[split_depth] gsm8k={np.mean(sd_ok):.4f} ({sum(sd_ok)}/{len(sd_ok)}) read_drift={read_half_drift} "
        f"wiki_on={sd_wiki_plugged} wiki_off={sd_wiki_unplugged} tok/s={sd_toks}",
        flush=True,
    )

    # 4. Train & Eval Parameter-Matched LoRA (`r=10` on MLP, ~7.91 MB fp16)
    lora_bank = MLPLoRABank(student, rank=args.lora_rank, alpha=float(args.lora_rank * 2)).to(device=dev, dtype=torch.float32).attach()
    lora_params = sum(p.numel() for p in lora_bank.parameters())
    tr_lora = _train_module_sft(
        student, lora_bank, train_samples, steps=args.steps, bs=args.train_bs, lr=args.lora_lr,
        dev=dev, seed=args.seed, tag="lora_mlp",
    )
    assert _model_params_sha256(student) == base_sha0, "Base mutated during lora!"
    lora_te_outs = _generate_greedy(student, s_tok, s_te_prompts, dev, max_new_tokens=args.max_new_tokens, batch_size=args.eval_bs)
    lora_ok = [_answers_match(_extract_gsm8k_answer(o), g) for o, g in zip(lora_te_outs, te_gold)]
    lora_wiki_plugged = _eval_wikitext_ppl(student, s_tok, wiki_texts, dev)
    lora_toks = _bench_prefill_tok_s(student, dev, int(student.config.vocab_size), bs=16)
    lora_bank.detach()
    del lora_bank
    print(f"[lora_mlp] gsm8k={np.mean(lora_ok):.4f} ({sum(lora_ok)}/{len(lora_ok)}) wiki_on={lora_wiki_plugged} tok/s={lora_toks}", flush=True)

    return {
        "experiment": "split_depth_distill_qwen_3b_to_05b",
        "device": dev,
        "gpu_name": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "models": {"teacher": args.teacher, "student": args.student},
        "geometry": {"read_layers": read_layers, "write_attn_layers": write_attn_layers, "read_half_drift": read_half_drift},
        "config": {
            "n_train": args.n_train,
            "n_kept_traces": len(kept_pairs),
            "n_test": args.n_test,
            "steps": args.steps,
            "train_bs": args.train_bs,
            "d_control": args.d_control,
            "d_hidden": args.d_hidden,
            "lora_rank": args.lora_rank,
            "sd_lr": args.sd_lr,
            "lora_lr": args.lora_lr,
            "seed": args.seed,
        },
        "params": {
            "split_depth": sd_params,
            "split_depth_mb_fp16": round(sd_params * 2 / (1024 ** 2), 2),
            "lora_mlp": lora_params,
            "lora_mlp_mb_fp16": round(lora_params * 2 / (1024 ** 2), 2),
        },
        "train_stats": {"split_depth": tr_sd, "lora_mlp": tr_lora},
        "results": {
            "teacher_3b": {"gsm8k_acc": teacher_test_acc, "correct": int(sum(teacher_test_ok)), "n": len(teacher_test_ok)},
            "base_0.5b": {
                "gsm8k_acc": round(float(np.mean(base_ok)), 4),
                "correct": int(sum(base_ok)),
                "n": len(base_ok),
                "wiki_ppl": base_wiki_ppl,
                "prefill_tok_s_bs16": base_toks,
            },
            "split_depth": {
                "gsm8k_acc": round(float(np.mean(sd_ok)), 4),
                "correct": int(sum(sd_ok)),
                "n": len(sd_ok),
                "wiki_ppl_plugged": sd_wiki_plugged,
                "wiki_ppl_unplugged": sd_wiki_unplugged,
                "prefill_tok_s_bs16": sd_toks,
                "hot_swap_ms": hot_swap_ms,
            },
            "lora_mlp": {
                "gsm8k_acc": round(float(np.mean(lora_ok)), 4),
                "correct": int(sum(lora_ok)),
                "n": len(lora_ok),
                "wiki_ppl_plugged": lora_wiki_plugged,
                "prefill_tok_s_bs16": lora_toks,
            },
        },
        "paired_bootstrap": {
            "split_depth_vs_base": _paired_bootstrap(sd_ok, base_ok, seed=args.seed),
            "lora_mlp_vs_base": _paired_bootstrap(lora_ok, base_ok, seed=args.seed + 1),
            "split_depth_vs_lora": _paired_bootstrap(sd_ok, lora_ok, seed=args.seed + 2),
        },
        "total_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--student", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n-train", type=int, default=300)
    ap.add_argument("--n-test", type=int, default=150)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--train-bs", type=int, default=8)
    ap.add_argument("--eval-bs", type=int, default=32)
    ap.add_argument("--d-control", type=int, default=256)
    ap.add_argument("--d-hidden", type=int, default=544)
    ap.add_argument("--lora-rank", type=int, default=10)
    ap.add_argument("--sd-lr", type=float, default=1e-3)
    ap.add_argument("--lora-lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--teacher-cache", default="")
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "editformer" / "results_split_depth_distill_qwen_3b_to_05b.json"))
    args = ap.parse_args()

    payload = run_smoke() if args.smoke else run_real(args)
    if not args.smoke and args.out:
        p = _atomic_json(args.out, payload)
        print(f"Saved -> {p}", flush=True)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
