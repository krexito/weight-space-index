"""HydraStream Bus Swarm: Composing Two Frozen RSI Cartridges (`z_math_rsi` + `z_code_rsi`) via a Tiny Per-Token Coordinator (`~36 KB`).

Tests whether multiple parallel HydraStream buses reading the SAME frozen Read Half (`L0..17` of `Qwen/Qwen2.5-3B`)
can compose simultaneously on Hybrid "Math-in-Python" tasks (solving GSM8K word problems by writing executable
`def solve():` Python code verified in an isolated subprocess):
  0. `base`                : frozen Qwen2.5-3B alone
  1. `z_math_only`         : frozen `z_math_rsi` (6.25 MB) alone
  2. `z_code_only`         : frozen `z_code_rsi` (6.25 MB) alone
  3. `swarm_zero_shot_avg` : `0.5 * z_math + 0.5 * z_code` (ZERO training!)
  4. `swarm_zero_shot_sum` : `1.0 * z_math + 1.0 * z_code` (ZERO training!)
  5. `swarm_mixer_grpo`    : ONLY a tiny per-token `SwarmBusMixer` (~36 KB) trained via Shared-Read GRPO
                             while `Qwen2.5-3B`, `z_math_rsi`, AND `z_code_rsi` are ALL 100% FROZEN!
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
import subprocess
import sys
import tempfile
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
import experiment_hydrastream_continual_rsi as crsi  # noqa: E402
import experiment_ouro_grpo as grpo_u  # noqa: E402
import experiment_qwen3b_base_to_editformer as b2e  # noqa: E402
import experiment_qwen3b_modular_z_transformers as mod  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402
import experiment_qwen3b_side_transformer_loop as st  # noqa: E402
from wsi.loopres import _extract_hidden  # noqa: E402


def _atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def hybrid_math_python_prompt(question: str) -> str:
    return (
        "Write a Python function `def solve():` that computes and returns the final numeric answer "
        "to the following math word problem. Return only valid Python code.\n"
        f"Problem: {question.strip()}"
    )


def check_math_python_solution(text: str, gold_num: str | None, timeout_s: float = 2.0) -> tuple[bool, bool]:
    """Execute generated `def solve():` in isolated subprocess and compare numeric return value to `gold_num`.
    Returns `(exact_match, valid_syntax_and_ran)`.
    """
    if gold_num is None:
        return False, False
    code = mod._extract_python_code(text)
    if not code or "def solve" not in code:
        return False, False
    try:
        gold_val = float(gold_num.replace(",", ""))
    except ValueError:
        return False, False

    harness = (
        f"{code}\n\n"
        "if __name__ == '__main__':\n"
        "    res = solve()\n"
        "    print(float(res))\n"
    )
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
            f.write(harness)
            tmp_path = f.name
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            return False, False
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            return False, False
        val = float(lines[-1])
        ok = math.isfinite(val) and (abs(val - gold_val) <= max(1e-3, 1e-4 * abs(gold_val)))
        return ok, True
    except Exception:
        return False, False
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def score_hybrid_reward(text: str, gold_num: str | None) -> float:
    """Programmatic reward for Hybrid Math-in-Python: +1.0 exact numeric match, +0.2 runs cleanly, +0.05 `def solve`."""
    ok, ran = check_math_python_solution(text, gold_num)
    if ok:
        return 1.2
    if ran:
        return 0.2
    code = mod._extract_python_code(text)
    return 0.05 if ("def solve" in code and "return" in code) else 0.0


class SwarmBusMixer(nn.Module):
    """Tiny per-token coordinator (~36 KB FP16) over K frozen HydraStream buses (`z_1..z_K`).

    Reads `[z_1, ..., z_K]` (shape `(B, T, K * d_side)`) and produces per-token mixing weights `w_k in [0, 1.5]`
    for each bus's attention writers and lm_head delta_logits!
    """

    def __init__(self, d_side: int = 128, n_buses: int = 2, hidden: int = 64, init_w: float = 0.5) -> None:
        super().__init__()
        self.d_side = int(d_side)
        self.n_buses = int(n_buses)
        self.norm = zs.RMSNorm(n_buses * d_side)
        self.fc1 = nn.Linear(n_buses * d_side, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, n_buses, bias=True)
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        # Initialize bias so 1.5 * sigmoid(bias) == init_w
        p = max(0.05, min(0.95, init_w / 1.5))
        nn.init.constant_(self.fc2.bias, math.log(p / (1.0 - p)))

    def forward(self, z_list: list[torch.Tensor]) -> torch.Tensor:
        """Returns per-token bus weights of shape `(B, T, K)` in `[0, 1.5]`."""
        cat = torch.cat([z.float() for z in z_list], dim=-1)
        h = F.silu(self.fc1(self.norm(cat)))
        return 1.5 * torch.sigmoid(self.fc2(h))

    def size_kb_fp16(self) -> float:
        return round(sum(p.numel() for p in self.parameters()) * 2 / 1024.0, 2)


class SwarmWrapper:
    """KV-cached generation & forward wrapper that runs K frozen HydraStream buses in parallel + SwarmBusMixer!"""

    def __init__(
        self,
        model: nn.Module,
        buses: list[st.SideTransformerLoopedBus],
        *,
        mixer: SwarmBusMixer | None = None,
        fixed_weights: list[float] | None = None,
    ) -> None:
        self.model = model
        self.buses = buses
        self.mixer = mixer
        self.fixed_weights = fixed_weights if fixed_weights is not None else [1.0 / len(buses)] * len(buses)
        self._hooks: list = []
        self._read_buf: dict[int, torch.Tensor] = {}
        self._z_list: list[torch.Tensor] = []
        self._w_tok: torch.Tensor | None = None  # (B, T, K)
        self._step_attn_mask_2d: torch.Tensor | None = None
        self._step_pos_ids: torch.Tensor | None = None
        self._step_pkv_id: int | None = None
        self._side_cache_store: dict[int, list[list[tuple[torch.Tensor, torch.Tensor] | None]]] = {}

    def __enter__(self) -> "SwarmWrapper":
        layers = self.model.model.layers
        read_layers = self.buses[0].read_layers
        last_read = max(read_layers)
        write_layers = self.buses[0].write_attn_layers

        def _pre_model(_m, args, kwargs):
            self._read_buf.clear()
            self._z_list = []
            self._w_tok = None
            am = kwargs.get("attention_mask", None)
            pos = kwargs.get("position_ids", None)
            pkv = kwargs.get("past_key_values", None)
            use_cache = kwargs.get("use_cache", None)
            self._step_attn_mask_2d = am if (isinstance(am, torch.Tensor) and am.ndim == 2) else None
            self._step_pos_ids = pos if isinstance(pos, torch.Tensor) else None
            if pkv is not None and (use_cache is not False) and not torch.is_grad_enabled():
                self._step_pkv_id = id(pkv)
            else:
                self._step_pkv_id = None

        self._hooks.append(self.model.register_forward_pre_hook(_pre_model, with_kwargs=True))

        for li in read_layers:
            def _mk_r(layer_i: int):
                def _hr(_m, _i, out):
                    self._read_buf[layer_i] = _extract_hidden(out).detach()
                    if layer_i == last_read and len(self._read_buf) == len(read_layers):
                        hs = [self._read_buf[k] for k in read_layers]
                        self._read_buf.clear()
                        kpm = None
                        if self._step_attn_mask_2d is not None and self._step_attn_mask_2d.shape[1] == hs[0].shape[1]:
                            kpm = self._step_attn_mask_2d.to(hs[0].device) > 0
                        pos_ids = self._step_pos_ids
                        prev_caches = None
                        if self._step_pkv_id is not None:
                            prev_caches = self._side_cache_store.get(self._step_pkv_id, None)
                        new_all_caches = []
                        z_list = []
                        for bi, bus in enumerate(self.buses):
                            c_in = None if prev_caches is None else prev_caches[bi]
                            z_b, c_out = bus.compute_z(hs, pos_ids=pos_ids, key_padding_mask=kpm, side_kv_caches=c_in)
                            z_list.append(z_b)
                            new_all_caches.append(c_out)
                        if self._step_pkv_id is not None:
                            self._side_cache_store[self._step_pkv_id] = new_all_caches
                        self._z_list = z_list
                        if self.mixer is not None:
                            self._w_tok = self.mixer(z_list)
                        else:
                            B, T, _ = z_list[0].shape
                            self._w_tok = torch.tensor(self.fixed_weights, device=z_list[0].device, dtype=torch.float32).view(1, 1, -1).expand(B, T, -1)
                return _hr
            self._hooks.append(layers[li].register_forward_hook(_mk_r(li)))

        for wi, li in enumerate(write_layers):
            def _mk_w(w_idx: int):
                def _hw(_m, _i, out):
                    if not self._z_list or self._w_tok is None:
                        return out
                    h0 = _extract_hidden(out)
                    T_cur = h0.shape[1]
                    total_delta = None
                    for bi, (bus, z_b) in enumerate(zip(self.buses, self._z_list)):
                        zc = bus.pass_z_capped(z_b, 0)[:, -T_cur:, :]
                        wb = self._w_tok[:, -T_cur:, bi : bi + 1]
                        d = bus.attn_delta(w_idx, zc * wb, h0.dtype)
                        total_delta = d if total_delta is None else (total_delta + d)
                    if isinstance(out, tuple):
                        return (h0 + total_delta,) + out[1:]
                    return h0 + total_delta
                return _hw
            self._hooks.append(layers[li].self_attn.register_forward_hook(_mk_w(wi)))

        lm_head = self.model.lm_head

        def _head_hook(_m, _i, out):
            if not self._z_list or self._w_tok is None:
                return out
            T_cur = out.shape[1]
            total_dl = None
            for bi, (bus, z_b) in enumerate(zip(self.buses, self._z_list)):
                zc = bus.cap_z(z_b)[:, -T_cur:, :]
                wb = self._w_tok[:, -T_cur:, bi : bi + 1]
                dl = bus.delta_logits(zc * wb, lm_head).to(out.dtype)
                total_dl = dl if total_dl is None else (total_dl + dl)
            return out + total_dl

        self._hooks.append(lm_head.register_forward_hook(_head_hook))
        return self

    def __exit__(self, *_a) -> None:
        for hk in self._hooks:
            hk.remove()
        self._hooks.clear()
        self._side_cache_store.clear()


def run_swarm_write_half(
    model: nn.Module,
    buses: list[st.SideTransformerLoopedBus],
    mixer: SwarmBusMixer,
    cache: dict[str, Any],
    attention_mask: torch.Tensor | None = None,
    *,
    split_layer: int = crsi.SPLIT_LAYER,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared-Read Write-Half forward for SwarmBusMixer GRPO: skips `L0..17`, only backprops into the ~36 KB mixer!"""
    read_hiddens = cache["read_hiddens"]
    h = cache["h_in_split"]
    extra_args = cache["extra_args"]
    kw = cache["kwargs"]

    kpm = None
    if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape[1] == read_hiddens[0].shape[1]:
        kpm = attention_mask.to(read_hiddens[0].device) > 0

    with torch.no_grad():
        z_list = [bus.compute_z(read_hiddens, key_padding_mask=kpm)[0].detach() for bus in buses]
        zc_pass_list = [bus.pass_z_capped(zb, 0).detach() for bus, zb in zip(buses, z_list)]
        zc_cap_list = [bus.cap_z(zb).detach() for bus, zb in zip(buses, z_list)]

    w_tok = mixer(z_list)  # (B, T, K) — ONLY differentiable tensor!

    layers = model.model.layers
    write_layers = buses[0].write_attn_layers
    hooks: list = []
    for wi, li in enumerate(write_layers):
        def _mk(w_idx: int):
            def _ha(_m, _i, out):
                h0 = _extract_hidden(out)
                T_cur = h0.shape[1]
                tot = None
                for bi, (bus, zc) in enumerate(zip(buses, zc_pass_list)):
                    wb = w_tok[:, -T_cur:, bi : bi + 1]
                    d = bus.attn_delta(w_idx, zc[:, -T_cur:, :] * wb, h0.dtype)
                    tot = d if tot is None else (tot + d)
                if isinstance(out, tuple):
                    return (h0 + tot,) + out[1:]
                return h0 + tot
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
    for bi, (bus, zc) in enumerate(zip(buses, zc_cap_list)):
        wb = w_tok[:, :, bi : bi + 1]
        logits = logits + bus.delta_logits(zc * wb, model.lm_head)
    return logits, w_tok


@torch.no_grad()
def generate_swarm_batch(
    model: nn.Module,
    tok,
    prompts: list[str],
    *,
    buses: list[st.SideTransformerLoopedBus] | None = None,
    mixer: SwarmBusMixer | None = None,
    fixed_weights: list[float] | None = None,
    do_sample: bool = False,
    G: int = 1,
    max_new: int = 180,
    bs: int = 24,
) -> tuple[list[list[int]], list[list[int]], list[str]]:
    dev = next(model.parameters()).device
    eos_id = tok.eos_token_id
    rep_prompts = [p for p in prompts for _ in range(G)]
    all_p, all_c, all_t = [], [], []

    def _run_chunk(chunk_p: list[str]):
        enc_list = [b2e._encode_base(tok, p)[:192] for p in chunk_p]
        L = max(len(x) for x in enc_list)
        inp = torch.full((len(enc_list), L), tok.pad_token_id, dtype=torch.long, device=dev)
        att = torch.zeros((len(enc_list), L), dtype=torch.long, device=dev)
        for j, seq in enumerate(enc_list):
            inp[j, L - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=dev)
            att[j, L - len(seq) :] = 1
        gkw: dict[str, Any] = dict(
            input_ids=inp, attention_mask=att, max_new_tokens=max_new, do_sample=do_sample,
            use_cache=True, pad_token_id=tok.pad_token_id, eos_token_id=eos_id,
        )
        if do_sample:
            gkw["temperature"] = 0.7
            gkw["top_p"] = 0.95
        g = model.generate(**gkw)
        for seq_p, row in zip(enc_list, g[:, L:]):
            toks = row.tolist()
            if eos_id is not None and eos_id in toks:
                toks = toks[: toks.index(eos_id) + 1]
            elif tok.pad_token_id in toks:
                toks = [t for t in toks if t != tok.pad_token_id]
            if not toks:
                toks = [eos_id if eos_id is not None else 0]
            all_p.append(seq_p)
            all_c.append(toks)
            txt = tok.decode(toks, skip_special_tokens=True)
            for mk in ("\nUser:", "\nHuman:", "<|im_end|>", "<|endoftext|>"):
                if mk in txt:
                    txt = txt.split(mk)[0]
            all_t.append(txt.strip())

    for s in range(0, len(rep_prompts), bs):
        chunk = rep_prompts[s : s + bs]
        if buses is not None:
            with SwarmWrapper(model, buses, mixer=mixer, fixed_weights=fixed_weights):
                _run_chunk(chunk)
        else:
            _run_chunk(chunk)
    return all_p, all_c, all_t


@torch.no_grad()
def eval_hybrid_items(
    model: nn.Module,
    tok,
    items: list[dict[str, Any]],
    *,
    buses: list[st.SideTransformerLoopedBus] | None = None,
    mixer: SwarmBusMixer | None = None,
    fixed_weights: list[float] | None = None,
    max_new: int = 180,
) -> dict[str, Any]:
    _, _, texts = generate_swarm_batch(
        model, tok, [it["prompt"] for it in items],
        buses=buses, mixer=mixer, fixed_weights=fixed_weights, do_sample=False, max_new=max_new, bs=24,
    )
    hits, ran_l = [], []
    for t, it in zip(texts, items):
        ok, ran = check_math_python_solution(t, it["gold"])
        hits.append(int(ok))
        ran_l.append(int(ran))
    return {
        "acc": round(float(np.mean(hits)), 4),
        "k": f"{sum(hits)}/{len(hits)}",
        "exec_rate": round(float(np.mean(ran_l)), 4),
        "hits": hits,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--math-ckpt", default="/vol/editformer/results_hydrastream_continual_rsi_ckpt/z_math_rsi.pt")
    ap.add_argument("--code-ckpt", default="/vol/editformer/results_hydrastream_scale_mbpp_g8_ckpt/z_code_scale_b40.pt")
    ap.add_argument("--out", default="benchmarks/editformer/results_hydrastream_swarm_bus.json")
    ap.add_argument("--n-batches", type=int, default=20)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    out_path = Path(a.out)

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dev = next(model.parameters()).device
    d_model = int(model.config.hidden_size)
    print(f"Loaded frozen {a.model} (d={d_model})", flush=True)

    # Load BOTH frozen RSI cartridges (Math + Code)
    z_math = crsi.make_qwen_bus(d_model, dev)
    z_code = crsi.make_qwen_bus(d_model, dev)
    if Path(a.math_ckpt).exists():
        z_math.load_state_dict(torch.load(a.math_ckpt, map_location=dev))
        print(f"Loaded frozen z_math_rsi from {a.math_ckpt}", flush=True)
    if Path(a.code_ckpt).exists():
        z_code.load_state_dict(torch.load(a.code_ckpt, map_location=dev))
        print(f"Loaded frozen z_code_rsi from {a.code_ckpt}", flush=True)
    for b in (z_math, z_code):
        b.eval()
        for p in b.parameters():
            p.requires_grad_(False)
    buses = [z_math, z_code]

    # Datasets: Hybrid Math-in-Python (GSM8K solved via executable Python `def solve():`)
    df_g_tr = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_g_te = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    n_te = 8 if a.smoke else 80
    max_new = 48 if a.smoke else 180
    hyb_train = [{"prompt": hybrid_math_python_prompt(str(q)), "gold": zs._extract_gsm8k_num(str(ans))} for q, ans in zip(df_g_tr["question"][:300], df_g_tr["answer"][:300])]
    hyb_test = [{"prompt": hybrid_math_python_prompt(str(q)), "gold": zs._extract_gsm8k_num(str(ans))} for q, ans in zip(df_g_te["question"][:n_te], df_g_te["answer"][:n_te])]

    # Evaluate 5 zero-training baselines on Hybrid Math-in-Python
    arms: dict[str, Any] = {}
    for name, b_arg, fw in [
        ("base", None, None),
        ("z_math_only", buses, [1.0, 0.0]),
        ("z_code_only", buses, [0.0, 1.0]),
        ("swarm_zero_shot_avg", buses, [0.5, 0.5]),
        ("swarm_zero_shot_sum", buses, [1.0, 1.0]),
    ]:
        ev = eval_hybrid_items(model, tok, hyb_test, buses=b_arg, fixed_weights=fw, max_new=max_new)
        arms[name] = ev
        print(f"  [{name}] Hybrid Math-in-Python = {ev['k']} ({ev['acc']}) exec={ev['exec_rate']}", flush=True)

    # Train ONLY the ~36 KB SwarmBusMixer via Shared-Read GRPO (everything else 100% frozen!)
    torch.manual_seed(777)
    mixer = SwarmBusMixer(d_side=128, n_buses=2, hidden=64, init_w=0.5).to(dev)
    opt = torch.optim.AdamW(mixer.parameters(), lr=3e-3, weight_decay=0.01)
    n_b = 2 if a.smoke else a.n_batches
    ppb = 2 if a.smoke else 4
    G_s = 2 if a.smoke else a.G
    rng = random.Random(777)
    order = list(range(len(hyb_train)))
    rng.shuffle(order)

    t_tr0 = time.perf_counter()
    active_g, total_g = 0, 0
    w_hist: list[list[float]] = []
    pass_hist: list[float] = []
    for b_idx in range(n_b):
        idxs = [order[(b_idx * ppb + k) % len(order)] for k in range(ppb)]
        b_items = [hyb_train[i] for i in idxs]
        mixer.eval()
        rep_p, comp_ids, texts = generate_swarm_batch(
            model, tok, [it["prompt"] for it in b_items],
            buses=buses, mixer=mixer, do_sample=True, G=G_s, max_new=max_new, bs=ppb * G_s,
        )
        rewards = [score_hybrid_reward(t, b_items[i // G_s]["gold"]) for i, t in enumerate(texts)]
        pass_hist.append(float(np.mean([int(r >= 1.0) for r in rewards])))

        mixer.train()
        for g_i in range(ppb):
            total_g += 1
            sl = slice(g_i * G_s, (g_i + 1) * G_s)
            g_rew = np.array(rewards[sl], dtype=np.float32)
            if float(g_rew.std()) < 1e-4:
                continue
            active_g += 1
            adv = torch.tensor((g_rew - g_rew.mean()) / (g_rew.std() + 1e-4), dtype=torch.float32, device=dev)
            inp, att, comp_mask = grpo_u._pad_rollout_group(rep_p[sl], comp_ids[sl], tok.pad_token_id, dev)
            cache = crsi.capture_qwen_read_half(model, inp, att)
            ref_logp = grpo_u.gather_token_logprobs(cache["ref_logits"], inp)
            del cache["ref_logits"]
            with torch.no_grad():
                old_logits, _ = run_swarm_write_half(model, buses, mixer, cache, att)
                old_logp = grpo_u.gather_token_logprobs(old_logits, inp)
                del old_logits
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                pol_logits, w_tok = run_swarm_write_half(model, buses, mixer, cache, att)
                pol_logp = grpo_u.gather_token_logprobs(pol_logits, inp)
                loss, _, _ = grpo_u.compute_grpo_loss(pol_logp, old_logp, ref_logp, comp_mask, adv, kl_beta=0.02)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mixer.parameters(), 1.0)
                opt.step()
                w_hist.append([round(float(w_tok[..., 0].mean().item()), 3), round(float(w_tok[..., 1].mean().item()), 3)])
                del pol_logits, pol_logp, loss
            del cache
        if (b_idx + 1) in {1, 5, 10, 15, n_b}:
            wm = np.mean(w_hist[-8:], axis=0).tolist() if w_hist else [0.5, 0.5]
            print(f"  [swarm_mixer] batch {b_idx+1}/{n_b} pass={np.mean(pass_hist[-5:]):.3f} w_mean=[math:{wm[0]:.2f}, code:{wm[1]:.2f}] active={active_g}/{total_g}", flush=True)

    train_s = round(time.perf_counter() - t_tr0, 1)
    mixer.eval()
    arms["swarm_mixer_grpo"] = eval_hybrid_items(model, tok, hyb_test, buses=buses, mixer=mixer, max_new=max_new)
    print(f"  [swarm_mixer_grpo] Hybrid Math-in-Python = {arms['swarm_mixer_grpo']['k']} ({arms['swarm_mixer_grpo']['acc']}) exec={arms['swarm_mixer_grpo']['exec_rate']}", flush=True)

    # Paired bootstrap vs base, z_math_only, and z_code_only
    paired = {
        "swarm_avg_vs_base": grpo_u._paired_bootstrap(arms["swarm_zero_shot_avg"]["hits"], arms["base"]["hits"]),
        "swarm_avg_vs_math": grpo_u._paired_bootstrap(arms["swarm_zero_shot_avg"]["hits"], arms["z_math_only"]["hits"]),
        "swarm_avg_vs_code": grpo_u._paired_bootstrap(arms["swarm_zero_shot_avg"]["hits"], arms["z_code_only"]["hits"]),
        "swarm_mixer_vs_base": grpo_u._paired_bootstrap(arms["swarm_mixer_grpo"]["hits"], arms["base"]["hits"]),
        "swarm_mixer_vs_math": grpo_u._paired_bootstrap(arms["swarm_mixer_grpo"]["hits"], arms["z_math_only"]["hits"]),
        "swarm_mixer_vs_code": grpo_u._paired_bootstrap(arms["swarm_mixer_grpo"]["hits"], arms["z_code_only"]["hits"]),
    }
    for v in arms.values():
        v.pop("hits", None)

    out = {
        "model": a.model,
        "mixer_size_kb_fp16": mixer.size_kb_fp16(),
        "mixer_train": {
            "n_batches": n_b, "G": G_s, "active_groups": active_g, "total_groups": total_g,
            "train_s": train_s, "final_mean_weights": w_hist[-1] if w_hist else [0.5, 0.5],
        },
        "hybrid_math_in_python": arms,
        "paired": paired,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(out_path, out)
    print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
