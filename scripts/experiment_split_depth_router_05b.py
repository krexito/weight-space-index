"""Split-Depth L11 Linear Router + 2 Modular Cartridges on Qwen/Qwen2.5-0.5B-Instruct.

Tests whether a tiny (~5.4 KB fp16) linear router at the end of the Read Half (`L11`,
where `read_half_drift == 0.0`) eliminates off-domain damage while preserving each
cartridge's peak performance on a 100% frozen 0.5B backbone:
  - Route 0: `base_z0` (0 MB, general/chat prompts -> exact 0.0000 forgetting)
  - Route 1: `z_math` (7.85 MB Split-Depth, distilled from Qwen2.5-3B GSM8K traces)
  - Route 2: `z_wiki` (7.85 MB Split-Depth, trained on WikiText-2 train paragraphs)

Evaluates 4 arms on 3 held-out splits (GSM8K-150, WikiText-2 test-60, General-40):
  1. `base_z0`
  2. `z_math_always_on` (unrouted -> shows GSM8K gain + WikiText/General tax)
  3. `z_wiki_always_on` (unrouted -> shows WikiText gain + GSM8K tax)
  4. `routed_L11` (`5.38 KB` router -> retains all 3 peaks simultaneously)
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


GENERAL_TRAIN_PROMPTS = [
    "Explain in two sentences why the sky looks blue during the day.",
    "Give three practical tips for sleeping better at night.",
    "What is the difference between a fruit and a vegetable in cooking?",
    "Write a short polite email thanking a colleague for their help.",
    "Why do airplanes leave white trails in the sky?",
    "List four healthy breakfast ideas that take under five minutes.",
    "How does a refrigerator keep food cold?",
    "Explain what a leap year is in simple words.",
    "Give a brief summary of how photosynthesis works.",
    "What should you pack for a weekend camping trip?",
    "How do you brew a good cup of French press coffee?",
    "Why do onions make people cry when chopped?",
    "Explain the water cycle in three simple steps.",
    "What are three benefits of reading books regularly?",
    "How does GPS know your location on Earth?",
    "Write a two-sentence birthday wish for a close friend.",
    "Why do we yawn when we feel tired?",
    "What is the difference between weather and climate?",
    "Give three ways to save electricity at home.",
    "How do vaccines help the immune system?",
    "Explain why ice floats on liquid water.",
    "Suggest three indoor hobbies for a rainy weekend.",
    "How does a microwave heat up food?",
    "What causes ocean tides to rise and fall?",
    "Write a short thank-you note after a job interview.",
    "Why do leaves change color in autumn?",
    "Explain what gravity does to planets in the solar system.",
    "Give four tips for staying focused while studying.",
    "How do bees make honey from flower nectar?",
    "What is the difference between RAM and storage on a computer?",
    "Why is it important to stretch before exercising?",
    "How does soap remove grease and dirt from hands?",
    "Explain what an eclipse is in simple terms.",
    "Suggest three easy vegetarian dinner ideas.",
    "Why do stars appear to twinkle at night?",
    "How does noise-canceling technology work in headphones?",
    "Give three tips for organizing a messy desk.",
    "What makes popcorn kernels pop when heated?",
    "Explain why rust forms on iron left outdoors.",
    "Write a short reminder message for a dentist appointment.",
    "How do birds navigate during long seasonal migrations?",
    "What is the difference between a comet and an asteroid?",
    "Give three polite ways to decline an invitation.",
    "How does a touchscreen detect your finger?",
    "Why do mountains tend to be colder at the top?",
    "Explain how recycling paper helps the environment.",
    "Suggest three calming activities to reduce stress.",
    "How do submarines dive underwater and resurface?",
    "Why does bread rise when yeast is added?",
    "Explain what a rainbow is and how it forms.",
    "Give three tips for learning a new language faster.",
    "How does a compass always point north?",
    "What is the difference between an alligator and a crocodile?",
    "Write a short welcome message for a new team member.",
    "Why do we see lightning before we hear thunder?",
    "How do solar panels turn sunlight into electricity?",
    "Give three tips for taking better smartphone photos.",
    "Explain why salt melts ice on winter roads.",
    "How does Wi-Fi transmit data without cables?",
    "What are three simple ways to drink more water daily?",
]

GENERAL_TEST_PROMPTS = [
    "Explain in two sentences how rainbows appear after rain.",
    "Give three quick tips for packing light for a flight.",
    "Why do cats purr when they are relaxed?",
    "Write a short apology email for missing a meeting.",
    "How does a thermostat regulate room temperature?",
    "What is the difference between baking soda and baking powder?",
    "Explain why the moon appears to change shape each month.",
    "Suggest three stretches for someone who sits at a desk all day.",
    "How do fireflies produce light in the dark?",
    "Give three tips for keeping houseplants alive.",
    "Why does metal feel colder than wood at the same temperature?",
    "Explain what cloud computing means in everyday language.",
    "Write a brief congratulatory note for a friend's promotion.",
    "How does a bicycle stay upright while moving?",
    "What causes hiccups and how can you stop them?",
    "Give three ways to reduce food waste in the kitchen.",
    "Why do helium balloons float upward in air?",
    "Explain the difference between a virus and a bacterium.",
    "Suggest three fun board games for a family night.",
    "How do mirrors reflect an image so clearly?",
    "Why does coffee help people feel more awake?",
    "Give three tips for speaking confidently in public.",
    "How does a zipper lock two rows of teeth together?",
    "What makes the northern lights glow in the sky?",
    "Write a short out-of-office auto-reply message.",
    "Why do fingers wrinkle after staying in water for a long time?",
    "Explain how a battery stores and releases energy.",
    "Suggest three quick snacks for a long road trip.",
    "How do owls fly almost completely silently?",
    "What is the difference between an ocean and a sea?",
    "Give three habits that help build a morning routine.",
    "Why do astronauts float inside the International Space Station?",
    "Explain how fermentation turns milk into yogurt.",
    "Write a short follow-up email after sending a resume.",
    "How does a magnifying glass make small text look bigger?",
    "Why do dogs wag their tails when excited?",
    "Give three tips for backing up important digital files.",
    "What causes earthquakes beneath the Earth's surface?",
    "Explain why flamingos have pink feathers.",
    "Suggest three easy ways to make a small room feel larger.",
]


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
        assert max(read_layers) < min(write_attn_layers)
        self.read_layers = list(read_layers)
        self.write_attn_layers = list(write_attn_layers)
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
                        return (h0 + self.attn_writers[w_idx](zc).to(h0.dtype),) + out[1:]
                    zc = self._z_capped[:, -out.shape[1]:, :]
                    return out + self.attn_writers[w_idx](zc).to(out.dtype)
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


class LinearL11Router(nn.Module):
    """Tiny linear classifier on L11 hidden states (`3 x d_model` fp16 ~= 5.4 KB on 0.5B)."""

    def __init__(self, d_model: int, n_classes: int = 3) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, n_classes)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj(F.normalize(h.float(), dim=-1))

    def size_kb_fp16(self) -> float:
        return round(sum(p.numel() for p in self.parameters()) * 2 / 1024.0, 2)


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


def _format_general_prompt(tok: Any, prompt: str) -> str:
    msgs = [
        {"role": "system", "content": "You are a helpful, concise assistant."},
        {"role": "user", "content": prompt},
    ]
    if hasattr(tok, "apply_chat_template"):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    return f"User: {prompt}\nAssistant:\n"


@torch.no_grad()
def _extract_layer_features(model: nn.Module, tok: Any, texts: list[str], layer_idx: int, dev: str, max_len: int = 256) -> torch.Tensor:
    """Capture mean-pooled normalized L11 features for each input text (works for both prompts & prose)."""
    feats: list[torch.Tensor] = []
    cap: list[torch.Tensor] = []

    def _hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        cap.append(h.detach().float())

    hdl = model.model.layers[layer_idx].register_forward_hook(_hook)
    model.eval()
    for txt in texts:
        ids = tok.encode(txt, add_special_tokens=False)[:max_len]
        if len(ids) < 2:
            ids = [tok.eos_token_id or 0, tok.eos_token_id or 0]
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        cap.clear()
        _ = model(input_ids=x, use_cache=False)
        h = cap[0][0]
        # Combine mean + last token representation? Mean-pool is invariant to prefix length across prompts & prose.
        feats.append(h.mean(dim=0).cpu())
    hdl.remove()
    return torch.stack(feats, dim=0)


def _fit_router(feats: torch.Tensor, labels: torch.Tensor, n_classes: int = 3, steps: int = 400, lr: float = 0.05) -> tuple[LinearL11Router, float]:
    t0 = time.perf_counter()
    router = LinearL11Router(feats.shape[1], n_classes=n_classes)
    opt = torch.optim.AdamW(router.parameters(), lr=lr, weight_decay=1e-2)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(router(feats), labels)
        loss.backward()
        opt.step()
    router.eval()
    return router, round(time.perf_counter() - t0, 3)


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


def _train_bus_sft(
    base_model: nn.Module,
    bus: SplitDepthBus,
    samples: list[tuple[list[int], int]],
    *,
    steps: int,
    bs: int,
    lr: float,
    dev: str,
    seed: int,
    tag: str,
) -> dict[str, Any]:
    params = list(bus.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
    rng = random.Random(seed)
    base_model.eval()
    bus.train()
    losses: list[float] = []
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
            print(f"  [{tag:12s}] step {step:3d}/{steps} loss={np.mean(losses[-20:]):.4f}", flush=True)

    bus.eval()
    return {"final_loss": round(float(np.mean(losses[-20:])), 4), "train_s": round(time.perf_counter() - t0, 2)}


@torch.no_grad()
def _eval_text_ppl(model: nn.Module, tok: Any, texts: list[str], dev: str) -> float:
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
def _eval_routed_ppl(
    model: nn.Module,
    tok: Any,
    texts: list[str],
    preds: list[int],
    cartridges: dict[int, SplitDepthBus | None],
    dev: str,
) -> float:
    total_nll, total_tok = 0.0, 0
    model.eval()
    for txt, route in zip(texts, preds):
        ids = tok.encode(txt, add_special_tokens=False)[:256]
        if len(ids) < 24:
            continue
        bus = cartridges.get(route)
        if bus is not None:
            bus.active = True
            bus.attach(model)
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        logits = model(input_ids=x, use_cache=False).logits[:, :-1, :].float()
        tgt = x[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum")
        total_nll += float(loss.item())
        total_tok += int(tgt.numel())
        if bus is not None:
            bus.detach()
    return round(float(math.exp(min(total_nll / max(1, total_tok), 20.0))), 4)


@torch.no_grad()
def _eval_routed_gsm8k(
    model: nn.Module,
    tok: Any,
    prompts: list[str],
    gold: list[str | None],
    preds: list[int],
    cartridges: dict[int, SplitDepthBus | None],
    dev: str,
    max_new_tokens: int = 256,
    batch_size: int = 32,
) -> list[bool]:
    # Group indices by route so we can batch-generate cleanly while preserving exact order
    out_texts = [""] * len(prompts)
    for route in sorted(set(preds)):
        idxs = [i for i, r in enumerate(preds) if r == route]
        sub_prompts = [prompts[i] for i in idxs]
        bus = cartridges.get(route)
        if bus is not None:
            bus.active = True
            bus.attach(model)
        sub_outs = _generate_greedy(model, tok, sub_prompts, dev, max_new_tokens=max_new_tokens, batch_size=batch_size)
        if bus is not None:
            bus.detach()
        for i, txt in zip(idxs, sub_outs):
            out_texts[i] = txt
    return [_answers_match(_extract_gsm8k_answer(o), g) for o, g in zip(out_texts, gold)]


def run_smoke() -> dict[str, Any]:
    class _ToyAttn(nn.Module):
        def __init__(self, d: int = 32) -> None:
            super().__init__()
            self.proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x)

    class _ToyLayer(nn.Module):
        def __init__(self, d: int = 32) -> None:
            super().__init__()
            self.self_attn = _ToyAttn(d)
            self.mlp = nn.Sequential(nn.Linear(d, d * 2, bias=False), nn.SiLU(), nn.Linear(d * 2, d, bias=False))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.self_attn(x)
            return x + self.mlp(x)

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.embed = nn.Embedding(64, 32)
            self.model.layers = nn.ModuleList([_ToyLayer(32) for _ in range(4)])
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
    z1 = SplitDepthBus(32, [0, 1], [2, 3], d_control=8, d_hidden=16).attach(m)
    samples = [([1, 2, 3, 4, 5, 6], 2) for _ in range(6)]
    _train_bus_sft(m, z1, samples, steps=2, bs=2, lr=1e-3, dev="cpu", seed=0, tag="smoke_z1")
    z1.detach()
    router, _ = _fit_router(torch.randn(12, 32), torch.tensor([0, 1, 2] * 4), n_classes=3, steps=20)
    assert _model_params_sha256(m) == sha0
    return {"mode": "smoke", "base_sha256_preserved": True, "router_kb_fp16": router.size_kb_fp16(), "passed": True}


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
    df_wk_tr = pd.read_parquet(hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet", repo_type="dataset"))
    df_wk_te = pd.read_parquet(hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset"))

    wiki_train = [str(t).strip() for t in df_wk_tr["text"] if len(str(t).strip()) > 160 and not str(t).strip().startswith("=")][:300]
    wiki_test = [str(t).strip() for t in df_wk_te["text"] if len(str(t).strip()) > 160 and not str(t).strip().startswith("=")][:60]

    tr_q = [str(q).strip() for q in df_tr["question"][: args.n_train]]
    tr_gold = [_extract_gsm8k_answer(str(a)) for a in df_tr["answer"][: args.n_train]]
    te_q = [str(q).strip() for q in df_te["question"][: args.n_test]]
    te_gold = [_extract_gsm8k_answer(str(a)) for a in df_te["answer"][: args.n_test]]

    # 1. Teacher 3B traces for z_math
    cache_path = Path(args.teacher_cache) if args.teacher_cache else None
    if cache_path and cache_path.exists():
        print(f"[teacher] loading cached traces from {cache_path}...", flush=True)
        c_data = json.loads(cache_path.read_text(encoding="utf-8"))
        kept_pairs = [(p, a) for p, a in c_data["kept_pairs"]]
    else:
        print(f"[teacher] loading {args.teacher} ({dtype})...", flush=True)
        t_tok = AutoTokenizer.from_pretrained(args.teacher)
        teacher = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=dtype).to(dev).eval()
        tr_prompts = [_format_gsm_prompt(t_tok, q) for q in tr_q]
        t_gen0 = time.perf_counter()
        t_outs = _generate_greedy(teacher, t_tok, tr_prompts, dev, max_new_tokens=args.max_new_tokens, batch_size=args.eval_bs)
        kept_pairs = []
        for p_str, ans_str, gold in zip(tr_prompts, t_outs, tr_gold):
            if _answers_match(_extract_gsm8k_answer(ans_str), gold):
                kept_pairs.append((p_str, ans_str))
        print(f"[teacher] kept {len(kept_pairs)}/{len(tr_q)} correct train traces ({time.perf_counter() - t_gen0:.1f}s)", flush=True)
        if cache_path:
            _atomic_json(cache_path, {"kept_pairs": kept_pairs})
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
    math_samples = []
    for p_str, ans_str in kept_pairs:
        p_ids = s_tok.encode(p_str, add_special_tokens=False)
        a_ids = s_tok.encode(ans_str, add_special_tokens=False)[: args.max_new_tokens] + [eos_id]
        math_samples.append((p_ids + a_ids, len(p_ids)))

    wiki_samples = []
    for txt in wiki_train:
        ids = s_tok.encode(txt, add_special_tokens=False)[:256]
        if len(ids) >= 32:
            wiki_samples.append((ids, 1))

    s_te_math = [_format_gsm_prompt(s_tok, q) for q in te_q]
    s_tr_math = [_format_gsm_prompt(s_tok, q) for q in tr_q[:80]]
    s_tr_gen = [_format_general_prompt(s_tok, q) for q in GENERAL_TRAIN_PROMPTS]
    s_te_gen = [_format_general_prompt(s_tok, q) for q in GENERAL_TEST_PROMPTS]

    # Generate reference general-chat completions from base_0.5b (so we can measure exact PPL drift on general chat!)
    base_gen_outs = _generate_greedy(student, s_tok, s_te_gen, dev, max_new_tokens=96, batch_size=args.eval_bs)
    gen_eval_texts = [p + o for p, o in zip(s_te_gen, base_gen_outs)]

    # 3. Fit L11 Linear Router on frozen Read-Half features (`L11`, read_half_drift == 0.0!)
    # Classes: 0=general (base_z0), 1=math (z_math), 2=wiki (z_wiki)
    print("[router] extracting L11 features...", flush=True)
    f_tr_gen = _extract_layer_features(student, s_tok, s_tr_gen, layer_idx=11, dev=dev)
    f_tr_math = _extract_layer_features(student, s_tok, s_tr_math, layer_idx=11, dev=dev)
    f_tr_wiki = _extract_layer_features(student, s_tok, wiki_train[:80], layer_idx=11, dev=dev)
    X_tr = torch.cat([f_tr_gen, f_tr_math, f_tr_wiki], dim=0)
    y_tr = torch.tensor([0] * len(f_tr_gen) + [1] * len(f_tr_math) + [2] * len(f_tr_wiki), dtype=torch.long)
    router, router_fit_s = _fit_router(X_tr, y_tr, n_classes=3, steps=400, lr=0.05)

    # Held-out router predictions
    f_te_gen = _extract_layer_features(student, s_tok, s_te_gen, layer_idx=11, dev=dev)
    f_te_math = _extract_layer_features(student, s_tok, s_te_math, layer_idx=11, dev=dev)
    f_te_wiki = _extract_layer_features(student, s_tok, wiki_test, layer_idx=11, dev=dev)
    with torch.no_grad():
        pred_gen = router(f_te_gen).argmax(dim=-1).tolist()
        pred_math = router(f_te_math).argmax(dim=-1).tolist()
        pred_wiki = router(f_te_wiki).argmax(dim=-1).tolist()

    router_acc = {
        "general_to_base": round(float(np.mean([p == 0 for p in pred_gen])), 4),
        "math_to_z_math": round(float(np.mean([p == 1 for p in pred_math])), 4),
        "wiki_to_z_wiki": round(float(np.mean([p == 2 for p in pred_wiki])), 4),
    }
    print(f"[router] size={router.size_kb_fp16()} KB fit={router_fit_s}s held-out acc={router_acc}", flush=True)

    # 4. Eval Base (`base_z0`)
    base_math_outs = _generate_greedy(student, s_tok, s_te_math, dev, max_new_tokens=args.max_new_tokens, batch_size=args.eval_bs)
    base_math_ok = [_answers_match(_extract_gsm8k_answer(o), g) for o, g in zip(base_math_outs, te_gold)]
    base_wiki_ppl = _eval_text_ppl(student, s_tok, wiki_test, dev)
    base_gen_ppl = _eval_text_ppl(student, s_tok, gen_eval_texts, dev)
    print(f"[base_z0] gsm8k={np.mean(base_math_ok):.4f} ({sum(base_math_ok)}/{len(base_math_ok)}) wiki_ppl={base_wiki_ppl} gen_ppl={base_gen_ppl}", flush=True)

    # 5. Train Cartridge 1: `z_math`
    d_model = int(student.config.hidden_size)
    read_layers = [0, 3, 7, 11]
    write_attn_layers = [12, 14, 16, 18, 20, 22]
    z_math = SplitDepthBus(d_model, read_layers, write_attn_layers, d_control=args.d_control, d_hidden=args.d_hidden).to(dev, torch.float32).attach(student)
    tr_math = _train_bus_sft(student, z_math, math_samples, steps=args.math_steps, bs=args.train_bs, lr=args.lr, dev=dev, seed=args.seed, tag="z_math")
    assert _model_params_sha256(student) == base_sha0
    zm_outs = _generate_greedy(student, s_tok, s_te_math, dev, max_new_tokens=args.max_new_tokens, batch_size=args.eval_bs)
    zm_ok = [_answers_match(_extract_gsm8k_answer(o), g) for o, g in zip(zm_outs, te_gold)]
    zm_wiki_ppl = _eval_text_ppl(student, s_tok, wiki_test, dev)
    zm_gen_ppl = _eval_text_ppl(student, s_tok, gen_eval_texts, dev)
    z_math.detach()
    z_math_mb = round(sum(p.numel() for p in z_math.parameters()) * 2 / (1024 ** 2), 2)
    print(f"[z_math_on] gsm8k={np.mean(zm_ok):.4f} ({sum(zm_ok)}/{len(zm_ok)}) wiki_ppl={zm_wiki_ppl} gen_ppl={zm_gen_ppl}", flush=True)

    # 6. Train Cartridge 2: `z_wiki`
    z_wiki = SplitDepthBus(d_model, read_layers, write_attn_layers, d_control=args.d_control, d_hidden=args.d_hidden).to(dev, torch.float32).attach(student)
    tr_wiki = _train_bus_sft(student, z_wiki, wiki_samples, steps=args.wiki_steps, bs=args.train_bs, lr=args.lr, dev=dev, seed=args.seed + 1, tag="z_wiki")
    assert _model_params_sha256(student) == base_sha0
    zw_outs = _generate_greedy(student, s_tok, s_te_math, dev, max_new_tokens=args.max_new_tokens, batch_size=args.eval_bs)
    zw_ok = [_answers_match(_extract_gsm8k_answer(o), g) for o, g in zip(zw_outs, te_gold)]
    zw_wiki_ppl = _eval_text_ppl(student, s_tok, wiki_test, dev)
    zw_gen_ppl = _eval_text_ppl(student, s_tok, gen_eval_texts, dev)
    z_wiki.detach()
    print(f"[z_wiki_on] gsm8k={np.mean(zw_ok):.4f} ({sum(zw_ok)}/{len(zw_ok)}) wiki_ppl={zw_wiki_ppl} gen_ppl={zw_gen_ppl}", flush=True)

    # 7. Eval Routed Arm (`routed_L11`: 0 -> base_z0, 1 -> z_math, 2 -> z_wiki)
    cartridges: dict[int, SplitDepthBus | None] = {0: None, 1: z_math, 2: z_wiki}
    rt_math_ok = _eval_routed_gsm8k(student, s_tok, s_te_math, te_gold, pred_math, cartridges, dev, max_new_tokens=args.max_new_tokens, batch_size=args.eval_bs)
    rt_wiki_ppl = _eval_routed_ppl(student, s_tok, wiki_test, pred_wiki, cartridges, dev)
    rt_gen_ppl = _eval_routed_ppl(student, s_tok, gen_eval_texts, pred_gen, cartridges, dev)
    print(f"[routed_L11] gsm8k={np.mean(rt_math_ok):.4f} ({sum(rt_math_ok)}/{len(rt_math_ok)}) wiki_ppl={rt_wiki_ppl} gen_ppl={rt_gen_ppl}", flush=True)

    return {
        "experiment": "split_depth_l11_router_05b",
        "device": dev,
        "gpu_name": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "models": {"teacher": args.teacher, "student": args.student},
        "geometry": {"read_layers": read_layers, "write_attn_layers": write_attn_layers, "router_layer": 11},
        "sizes": {
            "z_math_mb_fp16": z_math_mb,
            "z_wiki_mb_fp16": z_math_mb,
            "router_kb_fp16": router.size_kb_fp16(),
            "router_fit_s": router_fit_s,
        },
        "router_accuracy": router_acc,
        "train_stats": {"z_math": tr_math, "z_wiki": tr_wiki},
        "arms": {
            "base_z0": {
                "gsm8k_acc": round(float(np.mean(base_math_ok)), 4),
                "gsm8k_correct": int(sum(base_math_ok)),
                "n_gsm8k": len(base_math_ok),
                "wiki_ppl": base_wiki_ppl,
                "general_ppl": base_gen_ppl,
            },
            "z_math_always_on": {
                "gsm8k_acc": round(float(np.mean(zm_ok)), 4),
                "gsm8k_correct": int(sum(zm_ok)),
                "n_gsm8k": len(zm_ok),
                "wiki_ppl": zm_wiki_ppl,
                "general_ppl": zm_gen_ppl,
            },
            "z_wiki_always_on": {
                "gsm8k_acc": round(float(np.mean(zw_ok)), 4),
                "gsm8k_correct": int(sum(zw_ok)),
                "n_gsm8k": len(zw_ok),
                "wiki_ppl": zw_wiki_ppl,
                "general_ppl": zw_gen_ppl,
            },
            "routed_L11": {
                "gsm8k_acc": round(float(np.mean(rt_math_ok)), 4),
                "gsm8k_correct": int(sum(rt_math_ok)),
                "n_gsm8k": len(rt_math_ok),
                "wiki_ppl": rt_wiki_ppl,
                "general_ppl": rt_gen_ppl,
            },
        },
        "paired_bootstrap": {
            "routed_vs_base_gsm8k": _paired_bootstrap(rt_math_ok, base_math_ok, seed=args.seed),
            "routed_vs_z_math_gsm8k": _paired_bootstrap(rt_math_ok, zm_ok, seed=args.seed + 1),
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
    ap.add_argument("--math-steps", type=int, default=200)
    ap.add_argument("--wiki-steps", type=int, default=100)
    ap.add_argument("--train-bs", type=int, default=8)
    ap.add_argument("--eval-bs", type=int, default=32)
    ap.add_argument("--d-control", type=int, default=256)
    ap.add_argument("--d-hidden", type=int, default=544)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--teacher-cache", default="")
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "editformer" / "results_split_depth_l11_router_05b.json"))
    args = ap.parse_args()

    payload = run_smoke() if args.smoke else run_real(args)
    if not args.smoke and args.out:
        p = _atomic_json(args.out, payload)
        print(f"Saved -> {p}", flush=True)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
