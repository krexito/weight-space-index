"""Teacher-Distilled Parallel-Bus Side (`3B -> 0.5B`) vs Parameter-Matched LoRA on Real GSM8K.

Tests whether a large teacher (`Qwen/Qwen2.5-3B-Instruct`) can distill math reasoning into a compact
native Parallel-Bus `side_k` module (`d_side=64`, 4.13M params / 8.26 MB in bf16) attached to a
100% frozen small model (`Qwen/Qwen2.5-0.5B-Instruct`), compared head-to-head against:
  1. `base_0.5b`         : frozen `Qwen/Qwen2.5-0.5B-Instruct` alone (0 extra params)
  2. `parallel_side_64`  : SwiGLU `side_k` reading `post_attention_layernorm(h)` at every layer 0..23
                           and summing into a parallel bus `z` added before `model.norm -> lm_head`
                           (zero-init `down_proj`, 4.13M params / 8.26 MB, 0.0000 drift when unplugged)
  3. `lora_r10_mlp`      : parameter-matched LoRA (`r=10` on `gate_proj/up_proj/down_proj`, 4.15M params / 8.29 MB)
                           writing inside the residual stream `h` at every layer.

CPU smoke test::
    python scripts/experiment_parallel_side_distill_qwen.py --smoke
"""
from __future__ import annotations

import argparse
import hashlib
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


def _atomic_json(path: str | Path, obj: dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)
    return p


def _extract_gsm8k_answer(text: str) -> str | None:
    if not text:
        return None
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    m2 = re.search(r"\\boxed\{([^}]+)\}", text)
    if m2:
        nums = re.findall(r"-?[\d,]+(?:\.\d+)?", m2.group(1))
        if nums:
            return nums[-1].replace(",", "").strip()
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else None


def _answers_match(pred: str | None, gold: str | None) -> bool:
    if pred is None or gold is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-4
    except ValueError:
        return pred.strip() == gold.strip()


def _paired_bootstrap(a_ok: list[bool], b_ok: list[bool], *, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    assert len(a_ok) == len(b_ok)
    n = len(a_ok)
    a = np.array(a_ok, dtype=np.float64)
    b = np.array(b_ok, dtype=np.float64)
    diff = float(a.mean() - b.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = (a[idx] - b[idx]).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "n": n,
        "acc_a": round(float(a.mean()), 4),
        "acc_b": round(float(b.mean()), 4),
        "diff": round(diff, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "wins": int(((a == 1) & (b == 0)).sum()),
        "losses": int(((a == 0) & (b == 1)).sum()),
    }


def _model_params_sha256(model: nn.Module) -> str:
    h = hashlib.sha256()
    for _, p in sorted(model.named_parameters()):
        h.update(p.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class SwiGLUSide(nn.Module):
    def __init__(self, d_model: int, d_side: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_side, bias=False)
        self.up_proj = nn.Linear(d_model, d_side, bias=False)
        self.down_proj = nn.Linear(d_side, d_model, bias=False)
        nn.init.zeros_(self.down_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class ParallelSideBank(nn.Module):
    """Non-destructive Parallel-Bus Side attached via forward hooks to any HF CausalLM (Qwen2/Llama/etc.).

    At every decoder layer `l`, reads `post_attention_layernorm(h)` (detached from base) and accumulates
    `z += side_l(x_l)`. Right before `model.norm`, adds `z` into the final hidden state (`h_final + z`).
    When disabled (`active=False`), base model output is bit-for-bit identical.
    """

    def __init__(self, base_model: nn.Module, d_side: int = 64) -> None:
        super().__init__()
        layers = base_model.model.layers  # type: ignore[union-attr]
        d_model = int(base_model.config.hidden_size)  # type: ignore[union-attr]
        self.n_layers = len(layers)
        self.d_model = d_model
        self.d_side = d_side
        self.sides = nn.ModuleList([SwiGLUSide(d_model, d_side) for _ in range(self.n_layers)])
        self.active = True
        self._z: torch.Tensor | None = None
        self._hooks: list[Any] = []

    def attach(self, base_model: nn.Module) -> "ParallelSideBank":
        self.detach()
        layers = base_model.model.layers  # type: ignore[union-attr]

        def _pre_model(_mod, _inp):
            self._z = None

        self._hooks.append(base_model.model.register_forward_pre_hook(_pre_model))  # type: ignore[union-attr]

        for li, blk in enumerate(layers):
            def _make_norm_hook(idx: int):
                def _hook(_mod, _inp, out):
                    if not self.active:
                        return
                    x_in = out.detach()
                    dz = self.sides[idx](x_in.to(dtype=self.sides[idx].gate_proj.weight.dtype))
                    self._z = dz if self._z is None else (self._z + dz)
                return _hook

            self._hooks.append(blk.post_attention_layernorm.register_forward_hook(_make_norm_hook(li)))

        def _pre_final_norm(_mod, inp):
            if not self.active or self._z is None:
                return None
            h_in = inp[0]
            z_add = self._z.to(dtype=h_in.dtype, device=h_in.device)
            self._z = None
            return (h_in + z_add,) + inp[1:]

        self._hooks.append(base_model.model.norm.register_forward_pre_hook(_pre_final_norm))  # type: ignore[union-attr]
        return self

    def detach(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._z = None


class MLPLoRABank(nn.Module):
    """Parameter-matched non-destructive LoRA hooks on MLP (`gate_proj`, `up_proj`, `down_proj`)."""

    def __init__(self, base_model: nn.Module, rank: int = 10, alpha: float = 20.0) -> None:
        super().__init__()
        self.rank = rank
        self.scale = float(alpha) / float(rank)
        self.active = True
        self.adapters = nn.ModuleDict()
        self._hooks: list[Any] = []
        self._targets: list[tuple[str, nn.Linear]] = []

        for li, blk in enumerate(base_model.model.layers):  # type: ignore[union-attr]
            for proj_name in ("gate_proj", "up_proj", "down_proj"):
                lin = getattr(blk.mlp, proj_name)
                key = f"l{li}_{proj_name}"
                a = nn.Linear(lin.in_features, rank, bias=False)
                b = nn.Linear(rank, lin.out_features, bias=False)
                nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
                nn.init.zeros_(b.weight)
                self.adapters[key] = nn.Sequential(a, b)
                self._targets.append((key, lin))

    def attach(self) -> "MLPLoRABank":
        self.detach()
        for key, lin in self._targets:
            def _make_hook(k: str):
                def _hook(_mod, inp, out):
                    if not self.active:
                        return out
                    ad = self.adapters[k]
                    x_in = inp[0].to(dtype=ad[0].weight.dtype)
                    delta = ad(x_in) * self.scale
                    return out + delta.to(dtype=out.dtype)
                return _hook

            self._hooks.append(lin.register_forward_hook(_make_hook(key)))
        return self

    def detach(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


def _format_gsm_prompt(tok: Any, question: str) -> str:
    msgs = [
        {"role": "system", "content": "Solve the math problem step by step and end with #### followed by the final number."},
        {"role": "user", "content": question.strip()},
    ]
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"Question: {question.strip()}\nAnswer:"


@torch.no_grad()
def _generate_greedy(
    model: nn.Module,
    tok: Any,
    prompts: list[str],
    dev: str,
    *,
    max_new_tokens: int = 256,
    batch_size: int = 32,
) -> list[str]:
    old_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model.eval()
    outputs: list[str] = []
    for s in range(0, len(prompts), batch_size):
        chunk = prompts[s : s + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=512).to(dev)
        plen = int(enc["input_ids"].shape[1])
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
            use_cache=True,
        )
        for row in gen[:, plen:]:
            outputs.append(tok.decode(row, skip_special_tokens=True).strip())
    tok.padding_side = old_side
    return outputs


def _train_module_sft(
    base_model: nn.Module,
    trainable_module: nn.Module,
    samples: list[tuple[list[int], int]],
    *,
    steps: int,
    bs: int,
    lr: float,
    pad_id: int,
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
def _bench_prefill_tok_s(model: nn.Module, dev: str, vocab_size: int, *, bs: int = 16, seq_len: int = 128, warmup: int = 5, iters: int = 25) -> float:
    x = torch.randint(0, vocab_size, (bs, seq_len), device=dev)
    for _ in range(warmup):
        _ = model(input_ids=x, use_cache=False)
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(input_ids=x, use_cache=False)
    if dev == "cuda":
        torch.cuda.synchronize()
    return round(float(iters * bs * seq_len / max(time.perf_counter() - t0, 1e-9)), 1)


def run_smoke() -> dict[str, Any]:
    """Verify ParallelSideBank and MLPLoRABank zero-init identity, param parity, and byte-exact frozen base."""
    from types import SimpleNamespace

    class _TinyMLP(nn.Module):
        def __init__(self, d: int, ff: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d, ff, bias=False)
            self.up_proj = nn.Linear(d, ff, bias=False)
            self.down_proj = nn.Linear(ff, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _TinyLayer(nn.Module):
        def __init__(self, d: int, ff: int) -> None:
            super().__init__()
            self.post_attention_layernorm = nn.LayerNorm(d)
            self.mlp = _TinyMLP(d, ff)

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            return h + self.mlp(self.post_attention_layernorm(h))

    class _TinyModel(nn.Module):
        def __init__(self, vocab: int = 128, d: int = 32, ff: int = 96, n_l: int = 2) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=d, vocab_size=vocab)
            self.model = nn.Module()
            self.model.embed = nn.Embedding(vocab, d)
            self.model.layers = nn.ModuleList([_TinyLayer(d, ff) for _ in range(n_l)])
            self.model.norm = nn.LayerNorm(d)
            self.lm_head = nn.Linear(d, vocab, bias=False)

            def _model_fwd(input_ids: torch.Tensor) -> torch.Tensor:
                h = self.model.embed(input_ids)
                for blk in self.model.layers:
                    h = blk(h)
                return self.model.norm(h)

            self.model.forward = _model_fwd  # type: ignore[method-assign]

        def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache=False):
            return SimpleNamespace(logits=self.lm_head(self.model(input_ids)))

    torch.manual_seed(0)
    base = _TinyModel()
    for p in base.parameters():
        p.requires_grad_(False)
    sha0 = _model_params_sha256(base)

    x = torch.randint(0, 128, (2, 12))
    with torch.no_grad():
        ref = base(x).logits

    side = ParallelSideBank(base, d_side=8).attach(base)
    with torch.no_grad():
        assert float((base(x).logits - ref).abs().max().item()) == 0.0, "Zero-init ParallelSideBank not identity!"
    samples = [([random.Random(i).randrange(128) for _ in range(14)], 6) for i in range(8)]
    _train_module_sft(base, side, samples, steps=2, bs=2, lr=1e-2, pad_id=0, dev="cpu", seed=0, tag="smoke_side")
    assert _model_params_sha256(base) == sha0, "Base mutated during ParallelSideBank training!"
    side.active = False
    with torch.no_grad():
        assert float((base(x).logits - ref).abs().max().item()) == 0.0, "Unplugged ParallelSideBank drifted!"
    side.detach()

    lora = MLPLoRABank(base, rank=2, alpha=4.0).attach()
    with torch.no_grad():
        assert float((base(x).logits - ref).abs().max().item()) == 0.0, "Zero-init MLPLoRABank not identity!"
    _train_module_sft(base, lora, samples, steps=2, bs=2, lr=1e-2, pad_id=0, dev="cpu", seed=0, tag="smoke_lora")
    assert _model_params_sha256(base) == sha0, "Base mutated during MLPLoRABank training!"
    lora.detach()

    return {
        "mode": "smoke",
        "base_sha256_preserved": True,
        "side_params": sum(p.numel() for p in side.parameters()),
        "lora_params": sum(p.numel() for p in lora.parameters()),
        "passed": True,
    }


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

    # 2. Load frozen 0.5B Student (`core`)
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
    for q, (_, ans_str) in zip(tr_q, kept_pairs):
        pass
    # Rebuild matched (student prompt, teacher answer) token sequences
    train_samples = []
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

    # 3. Train & Eval Parallel-Bus Side (`d_side=64`, ~8.26 MB in bf16; fp32 master weights avoid fp16 underflow on T4)
    side_bank = ParallelSideBank(student, d_side=args.d_side).to(device=dev, dtype=torch.float32).attach(student)
    side_params = sum(p.numel() for p in side_bank.parameters())
    tr_side = _train_module_sft(
        student, side_bank, train_samples, steps=args.steps, bs=args.train_bs, lr=args.side_lr,
        pad_id=int(s_tok.pad_token_id), dev=dev, seed=args.seed, tag="parallel_side",
    )
    assert _model_params_sha256(student) == base_sha0, "Base mutated during parallel_side!"
    side_te_outs = _generate_greedy(student, s_tok, s_te_prompts, dev, max_new_tokens=args.max_new_tokens, batch_size=args.eval_bs)
    side_ok = [_answers_match(_extract_gsm8k_answer(o), g) for o, g in zip(side_te_outs, te_gold)]
    side_wiki_plugged = _eval_wikitext_ppl(student, s_tok, wiki_texts, dev)
    side_toks = _bench_prefill_tok_s(student, dev, int(student.config.vocab_size), bs=16)
    side_bank.active = False
    side_wiki_unplugged = _eval_wikitext_ppl(student, s_tok, wiki_texts, dev)
    side_bank.detach()
    del side_bank
    if dev == "cuda":
        torch.cuda.empty_cache()
    print(f"[parallel_side] gsm8k={np.mean(side_ok):.4f} ({sum(side_ok)}/{len(side_ok)}) wiki_on={side_wiki_plugged} wiki_off={side_wiki_unplugged} tok/s={side_toks}", flush=True)

    # 4. Train & Eval Parameter-Matched LoRA (`r=10` on MLP, ~8.29 MB in bf16; fp32 master weights avoid fp16 underflow on T4)
    lora_bank = MLPLoRABank(student, rank=args.lora_rank, alpha=float(args.lora_rank * 2)).to(device=dev, dtype=torch.float32).attach()
    lora_params = sum(p.numel() for p in lora_bank.parameters())
    tr_lora = _train_module_sft(
        student, lora_bank, train_samples, steps=args.steps, bs=args.train_bs, lr=args.lora_lr,
        pad_id=int(s_tok.pad_token_id), dev=dev, seed=args.seed, tag="lora_mlp",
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
        "experiment": "parallel_side_distill_qwen_3b_to_05b",
        "device": dev,
        "gpu_name": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "models": {"teacher": args.teacher, "student": args.student},
        "config": {
            "n_train": args.n_train,
            "n_kept_traces": len(kept_pairs),
            "n_test": args.n_test,
            "steps": args.steps,
            "train_bs": args.train_bs,
            "d_side": args.d_side,
            "lora_rank": args.lora_rank,
            "side_lr": args.side_lr,
            "lora_lr": args.lora_lr,
            "seed": args.seed,
        },
        "params": {
            "parallel_side": side_params,
            "parallel_side_mb_bf16": round(side_params * 2 / (1024 * 1024), 2),
            "lora_mlp": lora_params,
            "lora_mlp_mb_bf16": round(lora_params * 2 / (1024 * 1024), 2),
        },
        "train_stats": {"parallel_side": tr_side, "lora_mlp": tr_lora},
        "results": {
            "teacher_3b": {"gsm8k_acc": teacher_test_acc, "correct": int(sum(teacher_test_ok)), "n": len(teacher_test_ok)},
            "base_0.5b": {"gsm8k_acc": round(float(np.mean(base_ok)), 4), "correct": int(sum(base_ok)), "n": len(base_ok), "wiki_ppl": base_wiki_ppl, "prefill_tok_s_bs16": base_toks},
            "parallel_side": {
                "gsm8k_acc": round(float(np.mean(side_ok)), 4),
                "correct": int(sum(side_ok)),
                "n": len(side_ok),
                "wiki_ppl_plugged": side_wiki_plugged,
                "wiki_ppl_unplugged": side_wiki_unplugged,
                "prefill_tok_s_bs16": side_toks,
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
            "parallel_side_vs_base": _paired_bootstrap(side_ok, base_ok, seed=args.seed),
            "lora_mlp_vs_base": _paired_bootstrap(lora_ok, base_ok, seed=args.seed + 1),
            "parallel_side_vs_lora": _paired_bootstrap(side_ok, lora_ok, seed=args.seed + 2),
        },
        "total_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--student", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n-train", type=int, default=400)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--train-bs", type=int, default=8)
    ap.add_argument("--eval-bs", type=int, default=32)
    ap.add_argument("--d-side", type=int, default=64)
    ap.add_argument("--lora-rank", type=int, default=10)
    ap.add_argument("--side-lr", type=float, default=1e-3)
    ap.add_argument("--lora-lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--teacher-cache", default="")
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "editformer" / "results_parallel_side_distill_qwen_3b_to_05b.json"))
    args = ap.parse_args()

    payload = run_smoke() if args.smoke else run_real(args)
    if not args.smoke and args.out:
        p = _atomic_json(args.out, payload)
        print(f"Saved -> {p}", flush=True)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
