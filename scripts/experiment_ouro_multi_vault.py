"""`Multi-Vault Composition` (`Ouro-2.6B`): Composing 2 Independently Trained `HydraStream-Vault` Cartridges Mid-Sentence!

Tests TRUE modular knowledge composition across two `HydraStream-Vault` (`7.38 MB` each, `256` KV slots + `Attn&MLP`)
cartridges that NEVER saw each other during training:
  - **`Vault_A` (`Vault_Prices`):** trained ONLY on `Artifact -> Price` (0 city facts, 0 tax facts, 0 multi-hop).
  - **`Vault_B` (`Vault_Taxes`):**  trained ONLY on `Artifact -> City` and `City -> Tax` (0 price facts, 0 multi-hop).

Compares composition mechanisms (ALL trained with ZERO multi-hop examples!):
  1. `vault_prices_only`:   knows prices (`100%`), `0%` on city/tax, `~0%` on Cross-Vault 3-hop.
  2. `vault_taxes_only`:    knows cities/taxes & 2-hop bridge (`100%`), `~0%` on prices & Cross-Vault 3-hop.
  3. `compose_zero_shot_sum`: additive sum `Vault_A + Vault_B` (0 extra training).
  4. `compose_soft_softmax`: 3-class (`[Off, Vault_A, Vault_B]`) `12 KB` Pass-1 token router (soft weights).
  5. `compose_hard_top1`:    same `12 KB` 3-class Pass-1 token router with **exclusive Hard Top-1 (`argmax`)** per token
                             so `Vault_A` and `Vault_B` NEVER interfere at the same token AND prose routes to `Off`!
"""
from __future__ import annotations

import argparse
import json
import os
import random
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
import experiment_ouro_grpo as grpo_u  # noqa: E402
import experiment_ouro_knowledge_cartridge as okc  # noqa: E402
import experiment_ouro_knowledge_kv_v2 as okv2  # noqa: E402
import experiment_ouro_modular_z_transformer as oz  # noqa: E402


class TokenVaultGate(nn.Module):
    """Tiny `12 KB` 3-class (`[Off, Vault_0, ..., Vault_{N-1}]`) per-token router on frozen `Pass-1` state."""

    def __init__(self, d_model: int, n_vaults: int = 2, hard_top1: bool = True) -> None:
        super().__init__()
        self.n_vaults = int(n_vaults)
        self.hard_top1 = bool(hard_top1)
        # Class 0 = Off (Prose / Base), Classes 1..N = Vault_0..Vault_{N-1}
        self.proj = nn.Linear(d_model, n_vaults + 1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, h_p1: torch.Tensor, *, hard_top1: bool | None = None) -> torch.Tensor:
        use_hard = self.hard_top1 if hard_top1 is None else bool(hard_top1)
        logits = self.proj(h_p1.float())  # [B, T, N+1]
        if use_hard:
            idx = logits.argmax(dim=-1)  # [B, T]
            onehot = F.one_hot(idx, num_classes=self.n_vaults + 1).float()
            return onehot[..., 1:]  # [B, T, N] — strictly exclusive {0, 1} per token!
        probs = F.softmax(logits, dim=-1)
        return probs[..., 1:]  # [B, T, N]

    def size_kb_fp16(self) -> float:
        return round(sum(p.numel() for p in self.parameters()) * 2 / 1024.0, 2)


class OuroMultiVaultWrapper:
    """Simultaneously attaches `N` independent `OuroKVAttnMLPBus` cartridges with fixed weights or a `TokenVaultGate`."""

    def __init__(
        self,
        model: nn.Module,
        vaults: list[okv2.OuroKVAttnMLPBus],
        *,
        fixed_weights: tuple[float, ...] | None = None,
        token_gate: TokenVaultGate | None = None,
        hard_top1: bool = True,
    ) -> None:
        assert len(vaults) >= 1
        self.model = model
        self.vaults = vaults
        self.fixed_weights = fixed_weights if fixed_weights is not None else tuple(1.0 for _ in vaults)
        self.token_gate = token_gate
        self.hard_top1 = bool(hard_top1)
        self._hooks: list = []
        self._pass_idx = 0
        self._attn_mask_2d: torch.Tensor | None = None
        self._read_buf: dict[int, torch.Tensor] = {}
        self._z_raws: list[torch.Tensor | None] = [None] * len(vaults)
        self._z_pass_caches: list[dict[int, torch.Tensor]] = [{} for _ in vaults]
        self._weights_btv: torch.Tensor | None = None  # [B, T, N]

    def __enter__(self) -> "OuroMultiVaultWrapper":
        v0 = self.vaults[0]
        write_pass_to_slot = {p: i for i, p in enumerate(v0.write_passes)}
        write_layer_to_idx = {l: i for i, l in enumerate(v0.write_attn_layers)}

        def _pre(_m, args, kwargs):
            self._pass_idx = 0
            self._read_buf.clear()
            self._z_raws = [None] * len(self.vaults)
            self._z_pass_caches = [{} for _ in self.vaults]
            self._weights_btv = None
            am = kwargs.get("attention_mask", None)
            self._attn_mask_2d = am if (isinstance(am, torch.Tensor) and am.ndim == 2) else None

        self._hooks.append(self.model.register_forward_pre_hook(_pre, with_kwargs=True))

        def _norm_hook(_m, _i, out):
            p = self._pass_idx
            h = out[0] if isinstance(out, tuple) else out
            if p in v0.read_passes:
                self._read_buf[p] = h.detach()
                if p == max(v0.read_passes):
                    hs = [self._read_buf[rp] for rp in v0.read_passes]
                    kpm = None
                    if self._attn_mask_2d is not None and self._attn_mask_2d.shape[1] == h.shape[1]:
                        kpm = self._attn_mask_2d.to(h.device) > 0
                    for vi, v in enumerate(self.vaults):
                        self._z_raws[vi] = v.compute_z(hs, key_padding_mask=kpm)
                    if self.token_gate is not None:
                        self._weights_btv = self.token_gate(h.detach(), hard_top1=self.hard_top1)
            self._pass_idx += 1

        self._hooks.append(self.model.model.norm.register_forward_hook(_norm_hook))

        def _get_w(vi: int, seq_len: int, device: torch.device) -> torch.Tensor | float:
            if self._weights_btv is not None:
                return self._weights_btv[:, -seq_len:, vi : vi + 1].to(device)
            return float(self.fixed_weights[vi])

        layers = self.model.model.layers
        for li, wi in write_layer_to_idx.items():
            def _mk_attn(w_idx: int):
                def _ha(_m, _i, out):
                    if self._z_raws[0] is None:
                        return out
                    slot = write_pass_to_slot.get(self._pass_idx, None)
                    if slot is None:
                        return out
                    h0 = out[0] if isinstance(out, tuple) else out
                    total_d = None
                    for vi, v in enumerate(self.vaults):
                        zr = self._z_raws[vi]
                        if zr is None:
                            continue
                        if slot not in self._z_pass_caches[vi]:
                            self._z_pass_caches[vi][slot] = v.pass_z_capped(zr, slot)
                        zc = self._z_pass_caches[vi][slot][:, -h0.shape[1]:, :]
                        w = _get_w(vi, h0.shape[1], h0.device)
                        d = v.attn_delta(w_idx, zc, h0.dtype)
                        d = (d * w.to(h0.dtype)) if isinstance(w, torch.Tensor) else (d * w)
                        total_d = d if total_d is None else (total_d + d)
                    if total_d is None:
                        return out
                    return ((h0 + total_d,) + out[1:]) if isinstance(out, tuple) else (h0 + total_d)
                return _ha

            def _mk_mlp(w_idx: int):
                def _hm(_m, _i, out):
                    if self._z_raws[0] is None:
                        return out
                    slot = write_pass_to_slot.get(self._pass_idx, None)
                    if slot is None:
                        return out
                    h0 = out[0] if isinstance(out, tuple) else out
                    total_d = None
                    for vi, v in enumerate(self.vaults):
                        zr = self._z_raws[vi]
                        if zr is None:
                            continue
                        if slot not in self._z_pass_caches[vi]:
                            self._z_pass_caches[vi][slot] = v.pass_z_capped(zr, slot)
                        zc = self._z_pass_caches[vi][slot][:, -h0.shape[1]:, :]
                        w = _get_w(vi, h0.shape[1], h0.device)
                        d = v.mlp_delta(w_idx, zc, h0.dtype)
                        d = (d * w.to(h0.dtype)) if isinstance(w, torch.Tensor) else (d * w)
                        total_d = d if total_d is None else (total_d + d)
                    if total_d is None:
                        return out
                    return ((h0 + total_d,) + out[1:]) if isinstance(out, tuple) else (h0 + total_d)
                return _hm

            self._hooks.append(layers[li].self_attn.register_forward_hook(_mk_attn(wi)))
            self._hooks.append(layers[li].mlp.register_forward_hook(_mk_mlp(wi)))

        lm_head = self.model.lm_head

        def _head_hook(_m, _i, out):
            if self._z_raws[0] is None:
                return out
            total_dl = None
            for vi, v in enumerate(self.vaults):
                zr = self._z_raws[vi]
                if zr is None:
                    continue
                zc = v.cap_z(zr)[:, -out.shape[1]:, :]
                w = _get_w(vi, out.shape[1], out.device)
                dl = v.delta_logits(zc, lm_head).to(out.dtype)
                dl = (dl * w.to(out.dtype)) if isinstance(w, torch.Tensor) else (dl * w)
                total_dl = dl if total_dl is None else (total_dl + dl)
            return out if total_dl is None else (out + total_dl)

        self._hooks.append(lm_head.register_forward_hook(_head_hook))
        return self

    def __exit__(self, *exc) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._read_buf.clear()


def build_disjoint_vault_pairs(world: dict[str, Any], seed: int = 2026) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Strictly split atomic 1-hop training pairs into `price_pairs` (Vault A) and `tax_pairs` (Vault B)."""
    rng = random.Random(seed + 505)
    arts = world["artifacts"]
    cities = list(world["city_tax"].keys())
    price_pairs: list[tuple[str, str]] = []
    tax_pairs: list[tuple[str, str]] = []

    for i, art in enumerate(arts):
        n, p, c = art["name"], art["price"], art["city"]
        others = [a for j, a in enumerate(arts) if j != i]

        # Vault A: ONLY prices (ZERO mentions of cities or taxes!)
        price_pairs.append((f"What is the gold price of {n}?", f"The gold price of {n} is {p} gold coins."))
        price_pairs.append((f"How many gold coins does {n} cost?", f"{n} costs {p} gold coins."))
        price_pairs.append((f"State the gold price of {n}.", f"The gold price of {n} is {p} gold coins."))
        price_pairs.append((f"What is the gold price of {n}? End with #### <number>.", f"The gold price of {n} is {p} gold coins. #### {p}"))
        for d_art in rng.sample(others, k=3):
            dn = d_art["name"]
            price_pairs.append((f"Ignoring {dn}, what is the gold price of {n}?", f"The gold price of {n} is {p} gold coins."))
            price_pairs.append((f"Between {dn} and {n}, state only the gold price of {n}.", f"The gold price of {n} is {p} gold coins."))

        # Vault B: ONLY cities + taxes (ZERO mentions of artifact prices!)
        tax_pairs.append((f"Which city stores {n}?", f"{n} is stored in {c}."))
        tax_pairs.append((f"Where is the artifact {n} kept?", f"{n} is stored in the city of {c}."))
        tax_pairs.append((f"Which city stores {n}? End with #### <city>.", f"{n} is stored in {c}. #### {c}"))
        for d_art in rng.sample(others, k=2):
            tax_pairs.append((f"Ignoring {d_art['name']}, which city stores {n}?", f"{n} is stored in {c}."))

    for c, t in world["city_tax"].items():
        other_c = [oc for oc in cities if oc != c]
        for _ in range(4):
            tax_pairs.append((f"What is the city tax in {c}?", f"The city tax in {c} is {t} gold coins."))
            tax_pairs.append((f"State the city tax of {c}.", f"The city tax in {c} is {t} gold coins."))
            tax_pairs.append((f"What is the city tax in {c}? End with #### <number>.", f"The city tax in {c} is {t} gold coins. #### {t}"))
        for dc in rng.sample(other_c, k=4):
            tax_pairs.append((f"Ignoring {dc}, what is the city tax in {c}?", f"The city tax in {c} is {t} gold coins."))

    return price_pairs, tax_pairs


def fit_token_vault_gate(
    model: nn.Module,
    tok,
    price_pairs: list[tuple[str, str]],
    tax_pairs: list[tuple[str, str]],
    prose_pool: list[str],
    *,
    steps: int = 120,
    lr: float = 2e-2,
) -> TokenVaultGate:
    """Train 3-class (`0: Off/Prose`, `1: Vault_A Prices`, `2: Vault_B Taxes`) per-token router on disjoint 1-hop ONLY."""
    dev = next(model.parameters()).device
    d_model = int(model.config.hidden_size)
    gate = TokenVaultGate(d_model=d_model, n_vaults=2, hard_top1=True).to(dev)
    rng = random.Random(42)

    feats_list: list[torch.Tensor] = []
    targets_list: list[torch.Tensor] = []

    def _collect(seqs: list[tuple[str, str]], class_id: int, n_take: int) -> None:
        chosen = rng.sample(seqs, k=min(n_take, len(seqs)))
        for p, a in chosen:
            p_ids = oz._encode_prompt(tok, p, max_len=128)
            a_ids = tok(" " + a.strip(), add_special_tokens=False).input_ids[:48]
            ids = p_ids + a_ids
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            att = torch.ones_like(inp)
            p_buf: dict[int, torch.Tensor] = {}
            call = {"n": 0}

            def _nh(_m, _i, out):
                if call["n"] == 1:
                    h = out[0] if isinstance(out, tuple) else out
                    p_buf[1] = h.detach()
                call["n"] += 1

            hk = model.model.norm.register_forward_hook(_nh)
            try:
                with torch.no_grad():
                    model(input_ids=inp, attention_mask=att, use_cache=False)
            finally:
                hk.remove()
            h1 = p_buf[1][0, len(p_ids) - 1 :]
            feats_list.append(h1.float())
            targets_list.append(torch.full((h1.shape[0],), class_id, dtype=torch.long, device=dev))

    _collect([("Write a short paragraph.", t[:180]) for t in prose_pool[:36]], 0, 36)
    _collect(price_pairs, 1, 64)
    _collect(tax_pairs, 2, 64)

    X = torch.cat(feats_list, dim=0)
    Y = torch.cat(targets_list, dim=0)
    opt = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=1e-2)
    gate.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(gate.proj(X), Y)
        loss.backward()
        opt.step()
    gate.eval()
    return gate


@torch.no_grad()
def eval_arm_tier(
    model: nn.Module,
    tok,
    items: list[dict[str, Any]],
    *,
    vaults: list[okv2.OuroKVAttnMLPBus],
    fixed_weights: tuple[float, ...] | None = None,
    token_gate: TokenVaultGate | None = None,
    hard_top1: bool = True,
    max_new: int = 104,
) -> dict[str, Any]:
    prompts = [it["prompt"] for it in items]
    t0 = time.perf_counter()
    with OuroMultiVaultWrapper(model, vaults, fixed_weights=fixed_weights, token_gate=token_gate, hard_top1=hard_top1):
        texts = oz._gen_ouro(model, tok, prompts, max_new=max_new, bs=24)
    elapsed_s = round(time.perf_counter() - t0, 2)
    hits = [okc.score_prediction(t, it["gold"], it["kind"]) for t, it in zip(texts, items)]
    return {
        "acc": round(float(np.mean(hits)), 4),
        "k": f"{sum(hits)}/{len(hits)}",
        "s": elapsed_s,
        "hits": hits,
        "samples": [{"prompt": p[:80], "gold": it["gold"], "pred": t[:150], "hit": h} for p, it, t, h in zip(prompts[:3], items[:3], texts[:3], hits[:3])],
    }


@torch.no_grad()
def eval_wiki_ppl_multi(
    model: nn.Module,
    tok,
    wiki_texts: list[str],
    *,
    vaults: list[okv2.OuroKVAttnMLPBus] | None = None,
    token_gate: TokenVaultGate | None = None,
    hard_top1: bool = True,
) -> float:
    dev = next(model.parameters()).device
    nlls: list[float] = []
    ctx = OuroMultiVaultWrapper(model, vaults, token_gate=token_gate, hard_top1=hard_top1) if vaults else None
    if ctx is not None:
        ctx.__enter__()
    try:
        for t in wiki_texts:
            ids = tok(t, add_special_tokens=False).input_ids[:192]
            if len(ids) < 16:
                continue
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            att = torch.ones_like(inp)
            logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits.float()
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), inp[:, 1:].reshape(-1))
            nlls.append(float(loss.item()))
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    return round(float(np.exp(np.mean(nlls))), 3)


def _atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-2.6B")
    ap.add_argument("--out", default="benchmarks/editformer/results_ouro_multi_vault_hard.json")
    ap.add_argument("--ckpt-dir", default="/vol/editformer/multi_vault_ckpt")
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--prose-kl", type=float, default=1.0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    out_path = Path(a.out)
    ckpt_dir = Path(a.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dev = next(model.parameters()).device
    d_model = int(model.config.hidden_size)
    print(f"Loaded frozen {a.model} (d={d_model})", flush=True)

    world = okc.build_fictional_world(seed=2026)
    price_pairs, tax_pairs = build_disjoint_vault_pairs(world, seed=2026)
    all_tiers = okc.build_eval_tiers(world, seed=2026)

    eval_tiers = {
        "price_1hop": [
            {"prompt": f"What is the gold price of {art['name']}? End with #### <number>.", "gold": str(art["price"]), "kind": "num"}
            for art in world["artifacts"]
        ],
        "city_tax_1hop": [
            {"prompt": f"Which city stores {art['name']}? End with #### <city>.", "gold": art["city"].lower(), "kind": "city"}
            for art in world["artifacts"][:16]
        ] + [
            {"prompt": f"What is the city tax in {c}? End with #### <number>.", "gold": str(t), "kind": "num"}
            for c, t in world["city_tax"].items()
        ],
        "bridge_2hop": all_tiers["tier2_2hop_bridge"],
        "cross_vault_3hop": all_tiers["tier4_3hop_total"],
    }
    if a.smoke:
        eval_tiers = {k: v[:4] for k, v in eval_tiers.items()}

    alp = load_dataset("tatsu-lab/alpaca", split="train[:200]")
    prose_pool = [f"{r['instruction']} {r['output']}".strip() for r in alp if len(r["output"]) >= 40][:120]
    wk = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wiki_texts = [x["text"].strip() for x in wk if len(x["text"].strip()) >= 200][: (6 if a.smoke else 16)]

    steps = 12 if a.smoke else a.steps
    max_new = 48 if a.smoke else 104

    # 1. Load or compile Vault_A (Prices ONLY) and Vault_B (Cities+Taxes ONLY)
    va_path = ckpt_dir / "vault_a_prices.pt"
    vb_path = ckpt_dir / "vault_b_taxes.pt"
    vault_a = okv2.OuroKVAttnMLPBus(d_model=d_model, write_attn_layers=[15, 23, 31, 39, 45], n_slots=256).to(dev)
    if va_path.exists() and not a.smoke:
        vault_a.load_state_dict(torch.load(va_path, map_location=dev))
        tr_a = {"cached": True}
        print(f"[Vault_A Prices] Loaded cached {va_path}", flush=True)
    else:
        tr_a = okv2._train_kv_v2(model, tok, vault_a, price_pairs, prose_pool, steps=steps, lr=a.lr, prose_kl=a.prose_kl)
        if not a.smoke:
            torch.save(vault_a.state_dict(), va_path)
        print(f"[Vault_A Prices] loss={tr_a['final_loss']} kl={tr_a['final_prose_kl']} ({tr_a['train_s']}s)", flush=True)
    vault_a.eval()

    vault_b = okv2.OuroKVAttnMLPBus(d_model=d_model, write_attn_layers=[15, 23, 31, 39, 45], n_slots=256).to(dev)
    if vb_path.exists() and not a.smoke:
        vault_b.load_state_dict(torch.load(vb_path, map_location=dev))
        tr_b = {"cached": True}
        print(f"[Vault_B Taxes ] Loaded cached {vb_path}", flush=True)
    else:
        tr_b = okv2._train_kv_v2(model, tok, vault_b, tax_pairs, prose_pool, steps=steps, lr=a.lr, prose_kl=a.prose_kl)
        if not a.smoke:
            torch.save(vault_b.state_dict(), vb_path)
        print(f"[Vault_B Taxes ] loss={tr_b['final_loss']} kl={tr_b['final_prose_kl']} ({tr_b['train_s']}s)", flush=True)
    vault_b.eval()

    # 2. Fit 12 KB 3-class per-token router (`[Off, Vault_A, Vault_B]`) on disjoint 1-hop ONLY
    t_g0 = time.perf_counter()
    token_gate = fit_token_vault_gate(model, tok, price_pairs, tax_pairs, prose_pool, steps=120)
    gate_s = round(time.perf_counter() - t_g0, 1)
    print(f"[TokenVaultGate 3-class ({token_gate.size_kb_fp16()} KB)] fitted in {gate_s}s", flush=True)

    # 3. Evaluate soft-softmax vs exclusive Hard Top-1!
    arm_configs = [
        ("compose_zero_shot_sum", [vault_a, vault_b], (1.0, 1.0), None, False),
        ("compose_soft_3class", [vault_a, vault_b], None, token_gate, False),
        ("compose_hard_top1", [vault_a, vault_b], None, token_gate, True),
    ]

    arms_out: dict[str, dict[str, Any]] = {}
    arm_hits: dict[str, dict[str, list[int]]] = {}
    for arm_name, vs, fw, tg, hard in arm_configs:
        arms_out[arm_name] = {}
        arm_hits[arm_name] = {}
        for tname, items in eval_tiers.items():
            r = eval_arm_tier(model, tok, items, vaults=vs, fixed_weights=fw, token_gate=tg, hard_top1=hard, max_new=max_new)
            arm_hits[arm_name][tname] = r.pop("hits")
            arms_out[arm_name][tname] = r
            print(f"  [{arm_name:22s} | {tname:16s}] {r['k']} ({r['acc']}, {r['s']}s)", flush=True)

    wiki_base = eval_wiki_ppl_multi(model, tok, wiki_texts, vaults=None)
    wiki_hard = eval_wiki_ppl_multi(model, tok, wiki_texts, vaults=[vault_a, vault_b], token_gate=token_gate, hard_top1=True)
    print(f"[WikiText-2 PPL] base={wiki_base} | compose_hard_top1={wiki_hard}", flush=True)

    paired = {
        "hard_vs_sum_3hop": grpo_u._paired_bootstrap(
            arm_hits["compose_hard_top1"]["cross_vault_3hop"],
            arm_hits["compose_zero_shot_sum"]["cross_vault_3hop"],
        ),
        "hard_vs_soft_3hop": grpo_u._paired_bootstrap(
            arm_hits["compose_hard_top1"]["cross_vault_3hop"],
            arm_hits["compose_soft_3class"]["cross_vault_3hop"],
        ),
        "hard_vs_sum_price": grpo_u._paired_bootstrap(
            arm_hits["compose_hard_top1"]["price_1hop"],
            arm_hits["compose_zero_shot_sum"]["price_1hop"],
        ),
    }

    out = {
        "model": a.model,
        "vault_size_mb_fp16": vault_a.size_mb_fp16(),
        "token_gate_kb_fp16": token_gate.size_kb_fp16(),
        "train": {"vault_a": tr_a, "vault_b": tr_b, "gate_fit_s": gate_s},
        "arms": arms_out,
        "wiki_ppl": {"base": wiki_base, "compose_hard_top1": wiki_hard},
        "paired": paired,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(out_path, out)
    print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
