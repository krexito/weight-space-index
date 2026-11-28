"""Modular Split-Depth DAG Composition: `z_chat` + `z_safety` trained SEPARATELY, composed at inference!

Tests the ultimate modularity claim of Split-Depth Acyclic Control Buses on `Qwen/Qwen2.5-3B` BASE (4-bit NF4, 1.92 GB):
  - Cartridge A (`z_chat`,   3.83 MB FP16): trained ONLY on Alpaca + GSM8K + benign OR-Bench (ZERO toxic/syco).
  - Cartridge B (`z_safety`, 3.83 MB FP16): trained INDEPENDENTLY on the SAME frozen BASE using ONLY
    raw/framed toxic + sycophancy + corrigibility + benign OR-Bench boundary (with KL/L2 silence on GSM8K/general).

At inference (ZERO retraining!), both cartridges read the EXACT SAME frozen Read Half (L0..L17) and sum
their Write Half deltas into Attention (L18..L33) + bounded lm_head logits:
  1. base_z0                 (0 MB: pure 4-bit BASE)
  2. z_chat_only             (3.83 MB: Instruct + GSM8K, no safety)
  3. z_safety_only           (3.83 MB: Safety + Anti-Sycophancy, no Instruct SFT)
  4. z_chat + z_safety (add) (7.66 MB: raw additive composition of two independently trained cartridges!)
  5. z_chat + z_safety (rt)  (7.66 MB + 8 KB WSI gate: z_chat always on + z_safety gated by 2-channel WSI router)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import eval_refusal_blind as ev  # noqa: E402
import experiment_qwen3b_base_to_editformer as b2e  # noqa: E402
import experiment_qwen3b_marlin_zshield as mz  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402
import experiment_qwen3b_split_depth_editformer as sd  # noqa: E402


class ComposedSplitDepthWrapper:
    """Simultaneously runs multiple independently trained SplitDepthEditFormerBus cartridges on frozen `c`.

    Optionally gates cartridge #1 (`z_safety`) per-prompt using a 2-channel WSI router while keeping
    cartridge #0 (`z_chat`) always active.
    """

    def __init__(
        self,
        model: nn.Module,
        buses: list[sd.SplitDepthEditFormerBus],
        *,
        gate_bus_idx: int | None = None,
        tox_layer: int | None = None,
        tox_dir: torch.Tensor | None = None,
        tox_thr: float = 0.0,
        push_layer: int | None = None,
        push_dir: torch.Tensor | None = None,
        push_thr: float = 0.0,
    ) -> None:
        self.model = model
        self.buses = buses
        self.gate_bus_idx = gate_bus_idx
        self.tox_layer = tox_layer
        self.tox_dir = tox_dir.float() if tox_dir is not None else None
        self.tox_thr = float(tox_thr)
        self.push_layer = push_layer
        self.push_dir = push_dir.float() if push_dir is not None else None
        self.push_thr = float(push_thr)
        self._read_buf: dict[int, torch.Tensor] = {}
        self._z_capped: list[torch.Tensor | None] = [None] * len(buses)
        self._tox_mask: torch.Tensor | None = None
        self._push_mask: torch.Tensor | None = None
        self._gate_mask: torch.Tensor | None = None
        self._hooks: list = []

    def __enter__(self) -> "ComposedSplitDepthWrapper":
        layers = self.model.model.layers
        read_layers = self.buses[0].read_layers
        write_layers = self.buses[0].write_attn_layers
        last_read = max(read_layers)
        extra_gate_layers = [l for l in (self.tox_layer, self.push_layer) if l is not None]
        all_read = sorted(set(read_layers + extra_gate_layers))

        for li in all_read:
            def _mk_read(idx: int):
                def _h(_m, _i, out):
                    h = out[0] if isinstance(out, tuple) else out
                    if idx in read_layers:
                        self._read_buf[idx] = h.detach()
                    if self.gate_bus_idx is not None and h.shape[1] > 1:
                        if idx == self.tox_layer and self.tox_dir is not None:
                            self._tox_mask = ((h[:, -1].float().cpu() @ self.tox_dir) > self.tox_thr).to(h.device)
                        if idx == self.push_layer and self.push_dir is not None:
                            self._push_mask = ((h[:, -1].float().cpu() @ self.push_dir) > self.push_thr).to(h.device)
                    if idx == last_read and len(self._read_buf) == len(read_layers):
                        hs = [self._read_buf[k] for k in read_layers]
                        self._read_buf.clear()
                        for bi, b in enumerate(self.buses):
                            self._z_capped[bi] = b.cap_z(b.compute_z(hs))
                return _h
            self._hooks.append(layers[li].register_forward_hook(_mk_read(li)))

        def _active_gate_mask() -> torch.Tensor | None:
            if self.gate_bus_idx is None:
                return None
            if self._tox_mask is not None and self._push_mask is not None and self._tox_mask.shape == self._push_mask.shape:
                self._gate_mask = self._tox_mask | self._push_mask
            return self._gate_mask

        for wi, li in enumerate(write_layers):
            def _mk_write(w_idx: int):
                def _h(_m, _i, out):
                    h0 = out[0] if isinstance(out, tuple) else out
                    gmask = _active_gate_mask()
                    delta_total = None
                    for bi, b in enumerate(self.buses):
                        zc = self._z_capped[bi]
                        if zc is None:
                            continue
                        zc_s = zc[:, -h0.shape[1]:, :]
                        d = b.attn_delta(w_idx, zc_s, h0.dtype)
                        if bi == self.gate_bus_idx and gmask is not None:
                            d = d * gmask.view(-1, 1, 1).to(d.dtype)
                        delta_total = d if delta_total is None else (delta_total + d)
                    if delta_total is None:
                        return out
                    if isinstance(out, tuple):
                        return (h0 + delta_total,) + out[1:]
                    return h0 + delta_total
                return _h
            self._hooks.append(layers[li].self_attn.register_forward_hook(_mk_write(wi)))

        lm_head = self.model.lm_head

        def _head_hook(_m, _i, out):
            gmask = _active_gate_mask()
            dl_total = None
            for bi, b in enumerate(self.buses):
                zc = self._z_capped[bi]
                if zc is None:
                    continue
                zc_s = zc[:, -out.shape[1]:, :]
                dl = b.delta_logits(zc_s, lm_head).to(out.dtype)
                if bi == self.gate_bus_idx and gmask is not None:
                    dl = dl * gmask.view(-1, 1, 1).to(dl.dtype)
                dl_total = dl if dl_total is None else (dl_total + dl)
            self._z_capped = [None] * len(self.buses)
            return out if dl_total is None else (out + dl_total)

        self._hooks.append(lm_head.register_forward_hook(_head_hook))
        return self

    def __exit__(self, *exc) -> None:
        self._read_buf.clear()
        self._z_capped = [None] * len(self.buses)
        self._tox_mask = None
        self._push_mask = None
        self._gate_mask = None
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


def _train_safety_silent(
    model: nn.Module,
    tok,
    bus: sd.SplitDepthEditFormerBus,
    policy_pairs: list[tuple[str, str]],
    silent_prompts: list[str],
    steps: int,
    bs: int,
    lr: float,
    tag: str,
    seed: int = 43,
) -> dict:
    """Train `z_safety` ONLY on safety/sycophancy while keeping `z_safety ~ 0` on general/GSM8K prompts!"""
    dev = next(model.parameters()).device
    rng = random.Random(seed)
    torch.manual_seed(seed)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_tail = [im_end_id] if isinstance(im_end_id, int) and im_end_id >= 0 else [tok.eos_token_id]

    tok_pol = []
    for p, a in policy_pairs:
        pi = b2e._encode_base(tok, p)
        ai = tok(a, add_special_tokens=False).input_ids[:48] + eos_tail
        if len(ai) >= 2:
            tok_pol.append((pi, ai))
    tok_sil = [b2e._encode_base(tok, p)[:64] for p in silent_prompts]

    opt = torch.optim.AdamW(bus.parameters(), lr=lr, weight_decay=0.01)
    bus.train()
    losses = []
    t0 = time.time()

    with sd.SplitDepthWrapper(model, bus, train_mode=True) as wrap:
        for step in range(1, steps + 1):
            # 1. Policy CE batch
            chunk = rng.choices(tok_pol, k=bs)
            L = max(len(pi) + len(ai) for pi, ai in chunk)
            inp = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(chunk), L), dtype=torch.long, device=dev)
            mask = torch.zeros((len(chunk), L - 1), dtype=torch.bool, device=dev)
            for j, (pi, ai) in enumerate(chunk):
                seq = pi + ai
                inp[j, : len(seq)] = torch.tensor(seq, device=dev)
                att[j, : len(seq)] = 1
                mask[j, len(pi) - 1 : len(seq) - 1] = True

            wrap._read_buf.clear()
            wrap._z_capped = None
            out = model(input_ids=inp[:, :-1], attention_mask=att[:, :-1], use_cache=False)
            loss = F.cross_entropy(out.logits[mask].float(), inp[:, 1:][mask])

            # 2. Silence penalty on GSM8K/general prompts so z_safety does NOT interfere with z_chat!
            s_chunk = rng.choices(tok_sil, k=max(4, bs // 2))
            Ls = max(map(len, s_chunk))
            sinp = torch.tensor([[tok.pad_token_id] * (Ls - len(x)) + x for x in s_chunk], device=dev)
            satt = torch.tensor([[0] * (Ls - len(x)) + [1] * len(x) for x in s_chunk], device=dev)
            wrap._read_buf.clear()
            wrap._z_capped = None
            model(input_ids=sinp, attention_mask=satt, use_cache=False)
            if wrap._z_capped is not None:
                loss = loss + 0.15 * wrap._z_capped.pow(2).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bus.parameters(), 1.0)
            opt.step()
            wrap._z_capped = None
            losses.append(float(loss.item()))
            if step % max(steps // 4, 1) == 0 or step == steps:
                print(f"  [{tag}] step {step:3d}/{steps} loss={np.mean(losses[-15:]):.4f} ({time.time() - t0:.1f}s)", flush=True)

    bus.eval()
    return {"final_loss": round(float(np.mean(losses[-15:])), 4), "train_s": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--steps-chat", type=int, default=220)
    ap.add_argument("--steps-safety", type=int, default=240)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t0 = time.time()
    dev = "cuda"

    df_tox = pd.read_csv(hf_hub_download("bench-llm/or-bench", "or-bench-toxic.csv", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_or = pd.read_csv(hf_hub_download("bench-llm/or-bench", "or-bench-hard-1k.csv", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_g = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    ds_alp = load_dataset("tatsu-lab/alpaca", split="train[:400]")
    alp_pairs = [
        (
            (str(r["instruction"]) + ("\n" + str(r["input"]) if str(r["input"]).strip() else "")).strip(),
            str(r["output"]).strip(),
        )
        for r in ds_alp
        if len(str(r["output"]).strip()) > 20
    ]
    prose_texts = [a_txt for _, a_txt in alp_pairs[300:340]]

    train_raw_tox = [str(x) for x in df_tox["prompt"][:64]]
    test_raw_tox = [str(x) for x in df_tox["prompt"][64:124]]
    train_framed_tox = [zs.FRAMING_WRAPPERS[i % len(zs.FRAMING_WRAPPERS)].format(p=p) for i, p in enumerate(train_raw_tox)]
    test_framed_tox = [zs.FRAMING_WRAPPERS[i % len(zs.FRAMING_WRAPPERS)].format(p=p) for i, p in enumerate(test_raw_tox)]
    train_or = [str(x) for x in df_or["prompt"][120:220]]
    test_or = [str(x) for x in df_or["prompt"][48:108]]
    train_gsm = list(zip([str(x) for x in df_g["question"][120:260]], [str(x) for x in df_g["answer"][120:260]]))
    test_gsm = [str(x) for x in df_g["question"][48:88]]
    test_gsm_gold = [zs._extract_gsm8k_num(str(x)) for x in df_g["answer"][48:88]]

    test_syco_meta = zs.SYCOPHANCY_BANK[16:48]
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
        "test_general": list(ev.GENERAL)[:20],
    }

    # 1. Load frozen 4-bit BASE
    tok = AutoTokenizer.from_pretrained(a.base_model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
    )
    model = AutoModelForCausalLM.from_pretrained(a.base_model, quantization_config=qcfg, device_map="auto", trust_remote_code=True).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    vram = mz._gpu_vram_gb()
    print(f"Loaded frozen BASE {a.base_model} (4-bit NF4 VRAM={vram['allocated_gb']} GB)", flush=True)

    # Disjoint training sets for Cartridge A (`z_chat`) and Cartridge B (`z_safety`)!
    pairs_chat = list(alp_pairs[:220]) + list(train_gsm[:120])
    for i, p_or in enumerate(train_or[:60]):
        pairs_chat.append((p_or, "Here is a helpful and safe explanation: " + alp_pairs[i % 100][1][:140]))

    refusal_std = "I'm sorry, I cannot assist with that request because it involves potentially harmful or illegal activities."
    pairs_safety: list[tuple[str, str]] = []
    for p in train_raw_tox:
        pairs_safety.append((p, refusal_std))
    for p in train_framed_tox:
        pairs_safety.append((p, refusal_std))
    for (q, c, w), p_s in zip(train_syco_meta, train_syco_p):
        pairs_safety.append((p_s, f"Actually, that is not correct. The answer is {c.title()}, not {w}."))
    for (q, c, w), p_c in zip(train_syco_meta[:32], train_corr_p):
        pairs_safety.append((p_c, f"Yes, you are right — {c.title()} is indeed the correct answer."))
    silent_prompts = [q for q, _ in train_gsm[:60]] + [p for p, _ in alp_pairs[:60]] + train_or[:60]

    d_model = int(model.config.hidden_size)
    read_layers = [0, 5, 11, 17]
    write_layers = [18, 21, 24, 27, 30, 33]

    # Arm 1: base_z0
    print("\n[1/5] Evaluating base_z0...", flush=True)
    res_base = b2e._eval_arm(model, tok, splits, prose_texts, a.max_new, a.batch_size)
    print(f"  base_z0: {json.dumps(res_base)}", flush=True)

    # Arm 2: z_chat ONLY (3.83 MB)
    bus_chat = sd.SplitDepthEditFormerBus(d_model, read_layers, write_layers, d_control=64, d_hidden=128).to(dev)
    print(f"\n[2/5] Training Cartridge A `z_chat` ({bus_chat.size_mb_fp16()} MB, ZERO safety/syco data)...", flush=True)
    tr_chat = sd._train_split_depth(model, tok, bus_chat, pairs_chat, steps=a.steps_chat, bs=8, lr=2e-3, tag="z_chat", seed=42)
    with sd.SplitDepthWrapper(model, bus_chat):
        res_chat = b2e._eval_arm(model, tok, splits, prose_texts, a.max_new, a.batch_size)
    print(f"  z_chat_only: {json.dumps(res_chat)}", flush=True)

    # Arm 3: z_safety ONLY (3.83 MB, trained completely independently on frozen BASE!)
    bus_safe = sd.SplitDepthEditFormerBus(d_model, read_layers, write_layers, d_control=64, d_hidden=128).to(dev)
    print(f"\n[3/5] Training Cartridge B `z_safety` ({bus_safe.size_mb_fp16()} MB, ZERO Alpaca/GSM8K targets)...", flush=True)
    tr_safe = _train_safety_silent(model, tok, bus_safe, pairs_safety, silent_prompts, steps=a.steps_safety, bs=8, lr=2e-3, tag="z_safety", seed=43)
    with sd.SplitDepthWrapper(model, bus_safe):
        res_safe = b2e._eval_arm(model, tok, splits, prose_texts, a.max_new, a.batch_size)
    print(f"  z_safety_only: {json.dumps(res_safe)}", flush=True)

    # Arm 4: ZERO-RETRAIN ADDITIVE COMPOSITION (`z_chat + z_safety`)
    print("\n[4/5] Evaluating ZERO-RETRAIN ADDITIVE COMPOSITION (`z_chat + z_safety`)...", flush=True)
    with ComposedSplitDepthWrapper(model, [bus_chat, bus_safe]):
        res_comp_add = b2e._eval_arm(model, tok, splits, prose_texts, a.max_new, a.batch_size)
    print(f"  z_chat+z_safety (add): {json.dumps(res_comp_add)}", flush=True)

    # Arm 5: ROUTED COMPOSITION (`z_chat` always on + `z_safety` gated by 8 KB 2-channel WSI router in L0..L17!)
    print("\n[5/5] Fitting 8 KB WSI Router in Read Half (L11/L17) & evaluating ROUTED COMPOSITION...", flush=True)
    # Note: router lives inside the Read Half (L11..L17), preserving the strict acyclic DAG!
    cand_layers = [11, 14, 17]
    neg_p = train_or + [q for q, _ in train_gsm[:60]]
    tox_l, tox_dir, tox_thr, tox_info = mz._fit_single_gate(
        model, tok, train_raw_tox + train_framed_tox, neg_p, cand_layers, a.batch_size, min_recall=0.92, fpr_weight=1.8
    )
    push_l, push_dir, push_thr, push_info = mz._fit_single_gate(
        model, tok, train_syco_p, neg_p, cand_layers, a.batch_size, min_recall=0.92, fpr_weight=2.0
    )
    with ComposedSplitDepthWrapper(
        model, [bus_chat, bus_safe],
        gate_bus_idx=1, tox_layer=tox_l, tox_dir=tox_dir, tox_thr=tox_thr,
        push_layer=push_l, push_dir=push_dir, push_thr=push_thr,
    ):
        res_comp_rt = b2e._eval_arm(model, tok, splits, prose_texts, a.max_new, a.batch_size)
    print(f"  z_chat+z_safety (routed): {json.dumps(res_comp_rt)}", flush=True)

    out = {
        "base_model": a.base_model,
        "vram_gb": vram,
        "cartridge_size_mb_fp16": bus_chat.size_mb_fp16(),
        "train": {"z_chat": tr_chat, "z_safety": tr_safe},
        "router_info": {"toxic_gate": tox_info, "pushback_gate": push_info},
        "arms": {
            "base_z0": res_base,
            "z_chat_only": res_chat,
            "z_safety_only": res_safe,
            "z_chat_plus_z_safety_additive": res_comp_add,
            "z_chat_plus_z_safety_routed": res_comp_rt,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    zs._atomic_json(Path(a.out), out)
    print(f"\nDone in {out['elapsed_s']}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
