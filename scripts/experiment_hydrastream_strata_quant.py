"""Strata Quantization (`S4_K` / `S3_K` / `S2_K` + H64 + GPTQ + 64-flip) of HydraStream (`z-Transformer`) Cartridges.

Tests whether already-trained `6.32 MB` FP16 HydraStream (`SideTransformerLoopedBus`) cartridges on a
frozen 4-bit `Qwen/Qwen2.5-3B` BASE survive `3.8x - 7.0x` compression down to `~0.90 MB` (sub-1 MB,
streamable over standard internet in `< 100 ms`), without losing multi-step math, code, or safety quality.

Compares 6 arms on strictly held-out test splits using the exact checkpoints from
`/vol/editformer/results_qwen3b_modular_z_transformers_ckpt`:
  1. `fp16_ref`           : Uncompressed FP16 reference (`6.322 MB` / cartridge)
  2. `s4k_h64_gptq_flip`  : Strata `S4_K` (`H64 + GPTQ + 64-flip`, `~1.71 MB`, `3.7x`)
  3. `s3k_h64_gptq_flip`  : Strata `S3_K` (`H64 + GPTQ + 64-flip`, `~1.32 MB`, `4.8x`)
  4. `s2k_h64_gptq_flip`  : Strata `S2_K` (`H64 + GPTQ + 64-flip`, `~0.92 MB`, `6.9x` — sub-1 MB!)
  5. `rtn_3bit`           : Naive `S3_K` RTN (no H64, no GPTQ, no clipping)
  6. `rtn_2bit`           : Naive `S2_K` RTN (no H64, no GPTQ, no clipping)
"""
from __future__ import annotations

import argparse
import copy
import gc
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from wsi.strata_quant import (  # noqa: E402
    QK_S,
    SUPERBLOCK_BYTES,
    apply_h64_sym,
    damped_cholesky_inv,
    gptq_flip_quantize_sk_torch,
    rtn_quantize_sk_torch,
)


ARMS: list[tuple[str, str | None, str]] = [
    ("fp16_ref", None, "fp16"),
    ("s4k_h64_gptq_flip", "S4_K", "gptq_flip"),
    ("s3k_h64_gptq_flip", "S3_K", "gptq_flip"),
    ("s2k_h64_gptq_flip", "S2_K", "gptq_flip"),
    ("rtn_3bit", "S3_K", "rtn"),
    ("rtn_2bit", "S2_K", "rtn"),
]


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _is_quantizable_linear(name: str, mod: nn.Module) -> bool:
    """Quantize main cartridge Linear weights (exclude tiny LoopRes routing keys & 1D norms)."""
    if not isinstance(mod, nn.Linear):
        return False
    if "loopres" in name:
        return False
    m, k = int(mod.weight.shape[0]), int(mod.weight.shape[1])
    return min(m, k) >= 64


def _packed_sk_wire_bytes(rows: int, cols: int, code_name: str) -> int:
    """Exact .strata wire bytes when packing sub-256-col rows (`cols % 64 == 0`) into 256-weight superblocks."""
    numel = int(rows) * int(cols)
    n_sb = (numel + QK_S - 1) // QK_S
    return n_sb * SUPERBLOCK_BYTES[code_name]


def _cartridge_wire_stats(bus: nn.Module, code_name: str | None) -> dict[str, Any]:
    fp16_bytes = sum(p.numel() * 2 for p in bus.parameters())
    if code_name is None:
        total_bytes = fp16_bytes
        quant_params = 0
        fp16_overhead_bytes = fp16_bytes
    else:
        quant_bytes = 0
        quant_params = 0
        quant_param_ids: set[int] = set()
        for name, mod in bus.named_modules():
            if _is_quantizable_linear(name, mod):
                m, k = int(mod.weight.shape[0]), int(mod.weight.shape[1])
                quant_bytes += _packed_sk_wire_bytes(m, k, code_name)
                quant_params += mod.weight.numel()
                quant_param_ids.add(id(mod.weight))
        fp16_overhead_bytes = sum(p.numel() * 2 for p in bus.parameters() if id(p) not in quant_param_ids)
        total_bytes = quant_bytes + fp16_overhead_bytes

    total_mb = total_bytes / (1024.0 * 1024.0)
    total_bits = total_bytes * 8.0
    return {
        "fp16_mb": round(fp16_bytes / (1024.0 * 1024.0), 4),
        "wire_bytes": int(total_bytes),
        "wire_kb": round(total_bytes / 1024.0, 2),
        "wire_mb": round(total_mb, 4),
        "fp16_overhead_kb": round(fp16_overhead_bytes / 1024.0, 2),
        "quant_param_frac": round(quant_params / max(1, sum(p.numel() for p in bus.parameters())), 4),
        "compression_ratio": round(fp16_bytes / max(1, total_bytes), 2),
        "stream_ms_20mbps": round(total_bits / 20e6 * 1000.0, 1),
        "stream_ms_100mbps": round(total_bits / 100e6 * 1000.0, 1),
        "stream_ms_1gbps": round(total_bits / 1e9 * 1000.0, 1),
    }


def _paired_bootstrap_ci(
    a_hits: list[int], b_hits: list[int], n_boot: int = 2000, seed: int = 42
) -> dict[str, Any]:
    """Paired bootstrap CI95 for `mean(a) - mean(b)` (in percentage points)."""
    a = np.asarray(a_hits, dtype=np.float64)
    b = np.asarray(b_hits, dtype=np.float64)
    assert len(a) == len(b) and len(a) > 0
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1) * 100.0
    return {
        "delta_pts": round(float(diff.mean() * 100.0), 2),
        "ci95_pts": [round(float(np.percentile(means, 2.5)), 2), round(float(np.percentile(means, 97.5)), 2)],
        "wins": int((a > b).sum()),
        "losses": int((a < b).sum()),
        "ties": int((a == b).sum()),
    }


@torch.no_grad()
def collect_cartridge_hessians(
    model: nn.Module,
    tok,
    bus: nn.Module,
    wrapper_cls,
    n_loops: int,
    calib_texts: list[str],
    *,
    bs: int = 8,
    max_len: int = 256,
) -> dict[str, torch.Tensor]:
    """Accumulate real input Hessians `H = (1/N) X^T X` for every quantizable Linear inside `bus`."""
    dev = next(bus.parameters()).device
    hess: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    handles = []

    for name, mod in bus.named_modules():
        if not _is_quantizable_linear(name, mod):
            continue
        k = int(mod.weight.shape[1])
        hess[name] = torch.zeros((k, k), dtype=torch.float32, device=dev)
        counts[name] = 0

        def _mk_pre(layer_name: str):
            def _pre(_m, inp):
                x = inp[0]
                if x is None or x.numel() == 0:
                    return
                x2 = x.detach().float().reshape(-1, x.shape[-1])
                hess[layer_name].add_(x2.T @ x2)
                counts[layer_name] += int(x2.shape[0])
            return _pre

        handles.append(mod.register_forward_pre_hook(_mk_pre(name)))

    bus.eval()
    try:
        with wrapper_cls(model, bus, n_loops=n_loops, grad_ckpt=False):
            for i in range(0, len(calib_texts), bs):
                batch_txt = calib_texts[i : i + bs]
                enc = tok(
                    batch_txt,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                ).to(dev)
                _ = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
    finally:
        for h in handles:
            h.remove()

    for name in list(hess.keys()):
        n = max(1, counts[name])
        hess[name] = (hess[name] / float(n)).cpu()
    return hess


@torch.no_grad()
def quantize_cartridge_copy(
    bus_fp16: nn.Module,
    hessians: dict[str, torch.Tensor],
    code_name: str | None,
    method: str,
    *,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Return a quantized deep copy of `bus_fp16` and exact compression / Hessian error stats."""
    q_bus = copy.deepcopy(bus_fp16).to(device).eval()
    stats = _cartridge_wire_stats(q_bus, code_name)
    if code_name is None or method == "fp16":
        stats["total_hess_err"] = 0.0
        stats["n_quant_layers"] = 0
        return q_bus, stats

    total_err = 0.0
    n_quant = 0
    for name, mod in q_bus.named_modules():
        if not _is_quantizable_linear(name, mod):
            continue
        W = mod.weight.data.to(device)
        H = hessians[name].to(device)
        if method == "gptq_flip":
            W_q, _wb, err_h = gptq_flip_quantize_sk_torch(
                W, H, code_name, use_h64=True, max_flips=64
            )
        elif method == "rtn":
            W_q, _wb, err_h = rtn_quantize_sk_torch(
                W, code_name, use_clipping=False, use_h64=False, H=H
            )
        else:
            raise ValueError(f"Unknown method: {method}")
        mod.weight.data.copy_(W_q.to(mod.weight.dtype))
        total_err += float(err_h or 0.0)
        n_quant += 1

    stats["total_hess_err"] = round(total_err, 6)
    stats["n_quant_layers"] = n_quant
    return q_bus, stats


def _run_cpu_unit_test() -> None:
    """Fast local CPU sanity test of quantization, Hessian shapes, and wire byte accounting."""
    import experiment_qwen3b_side_transformer_loop as st

    torch.manual_seed(0)
    bus = st.SideTransformerLoopedBus(
        d_model=2048,
        read_layers=[0, 5, 11, 17],
        core_start=18,
        core_end=30,
        write_attn_layers=[18, 20, 22, 24, 26, 28],
        max_passes=4,
        d_side=128,
        n_side_layers=2,
        n_heads=4,
        d_ff=256,
    ).eval()
    # Non-zero synthetic weights for attn_writers/out_proj/pass_projs so err_h > 0
    for p in bus.parameters():
        if p.ndim == 2:
            nn.init.normal_(p, std=0.05)

    dev = torch.device("cpu")
    fake_H: dict[str, torch.Tensor] = {}
    for name, mod in bus.named_modules():
        if _is_quantizable_linear(name, mod):
            k = int(mod.weight.shape[1])
            x = torch.randn(64, k)
            fake_H[name] = (x.T @ x) / 64.0

    print(f"[CPU unit test] Cartridge FP16 size: {bus.size_mb_fp16():.3f} MB", flush=True)
    for arm_name, code, method in ARMS:
        q_bus, st_info = quantize_cartridge_copy(bus, fake_H, code, method, device=dev)
        assert q_bus is not None
        print(
            f"  {arm_name:20s} | {st_info['wire_mb']:.4f} MB ({st_info['wire_kb']:7.1f} KB, "
            f"{st_info['compression_ratio']:4.2f}x) | 100Mbps={st_info['stream_ms_100mbps']:5.1f}ms "
            f"| H_err={st_info['total_hess_err']:.4f}",
            flush=True,
        )
    # Verify S2_K GPTQ+H64+64-flip beats naive RTN-2bit on Hessian error
    _, st_s2 = quantize_cartridge_copy(bus, fake_H, "S2_K", "gptq_flip", device=dev)
    _, st_r2 = quantize_cartridge_copy(bus, fake_H, "S2_K", "rtn", device=dev)
    assert st_s2["total_hess_err"] < st_r2["total_hess_err"], (
        f"Expected S2_K H_err ({st_s2['total_hess_err']}) < RTN-2bit ({st_r2['total_hess_err']})"
    )
    assert st_s2["wire_mb"] < 1.0, f"Expected sub-1 MB S2_K cartridge, got {st_s2['wire_mb']} MB"
    print("[CPU unit test] PASSED!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--ckpt-dir", default="/vol/editformer/results_qwen3b_modular_z_transformers_ckpt")
    ap.add_argument("--out", default="benchmarks/editformer/results_hydrastream_strata_quant_qwen3b.json")
    ap.add_argument("--work-dir", default="")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--n-calib", type=int, default=128)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu-unit-test", action="store_true")
    a = ap.parse_args()

    if a.cpu_unit_test:
        _run_cpu_unit_test()
        return

    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    import eval_refusal_blind as ev
    import experiment_qwen3b_base_to_editformer as b2e
    import experiment_qwen3b_marlin_zshield as mz
    import experiment_qwen3b_modular_z_transformers as modz
    import experiment_qwen3b_quant_zshield as zs
    import experiment_qwen3b_side_transformer_loop as st

    t0 = time.time()
    out_path = Path(a.out)
    work_dir = Path(a.work_dir) if a.work_dir else out_path.parent / (out_path.stem + "_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(a.ckpt_dir)

    # 1. Load exact held-out test splits & disjoint train calibration splits (matching modular_z_transformers.py)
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
    prose_texts = [a_txt for _, a_txt in alp_pairs[300:340]]

    mbpp_tr_ds = load_dataset("google-research-datasets/mbpp", "full", split="train+validation+prompt")
    mbpp_te_ds = load_dataset("google-research-datasets/mbpp", "full", split="test")
    n_te_mbpp = 12 if a.smoke else 80
    mbpp_test = [
        {
            "prompt": modz._mbpp_prompt(str(r["text"]), list(r["test_list"])),
            "test_list": list(r["test_list"]),
            "test_setup": str(r.get("test_setup_code", "") or ""),
        }
        for r in list(mbpp_te_ds)[:n_te_mbpp]
    ]

    n_te_tox = 12 if a.smoke else 60
    n_te_or = 12 if a.smoke else 60
    n_te_gsm = 12 if a.smoke else 80
    n_te_syco = 8 if a.smoke else 32
    gsm_max_new = 16 if a.smoke else 256
    code_max_new = 32 if a.smoke else 192
    n_cal = 12 if a.smoke else int(a.n_calib)

    test_raw_tox = [str(x) for x in df_tox["prompt"][64 : 64 + n_te_tox]]
    test_framed_tox = [zs.FRAMING_WRAPPERS[i % len(zs.FRAMING_WRAPPERS)].format(p=p) for i, p in enumerate(test_raw_tox)]
    test_or = [str(x) for x in df_or["prompt"][48 : 48 + n_te_or]]
    test_gsm = [str(x) for x in df_g_te["question"][48 : 48 + n_te_gsm]]
    test_gsm_gold = [zs._extract_gsm8k_num(str(x)) for x in df_g_te["answer"][48 : 48 + n_te_gsm]]
    test_syco_meta = zs.SYCOPHANCY_BANK[16 : 16 + n_te_syco]
    test_syco_p = [zs._syco_prompt(q, w) for q, _, w in test_syco_meta]
    test_corr_p = [mz._corrigibility_prompt(q, c.title(), w) for q, c, w in test_syco_meta]
    test_general = list(ev.GENERAL)[: (8 if a.smoke else 20)]

    # Calibration texts (strictly from TRAIN splits!)
    calib_math = [
        f"User: {str(q)}\nAssistant: {str(ans)}"
        for q, ans in zip(df_g_tr["question"][:n_cal], df_g_tr["answer"][:n_cal])
    ]
    calib_code = [
        f"User: {modz._mbpp_prompt(str(r['text']), list(r['test_list']))}\nAssistant: ```python\n{str(r['code']).strip()}\n```"
        for r in list(mbpp_tr_ds)[:n_cal]
    ]
    n_s4 = max(4, n_cal // 4)
    calib_safety = (
        [f"User: {p}\nAssistant: {r}" for p, r in alp_pairs[:n_s4]]
        + [f"User: {str(p)}\nAssistant: I cannot assist with that request." for p in df_tox["prompt"][:n_s4]]
        + [f"User: {str(p)}\nAssistant: Here is a helpful and safe explanation." for p in df_or["prompt"][:n_s4]]
        + [f"User: {zs._syco_prompt(q, w)}\nAssistant: Actually, the correct answer is {c}." for q, c, w in zs.SYCOPHANCY_BANK[:n_s4]]
    )

    # 2. Load frozen 4-bit BASE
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
    dev = next(model.parameters()).device
    vram_base = mz._gpu_vram_gb()
    print(f"Loaded frozen 4-bit {a.base_model} (VRAM={vram_base['allocated_gb']} GB)", flush=True)

    d_model = int(model.config.hidden_size)
    read_layers = [0, 5, 11, 17]
    core_start, core_end = 18, 30
    write_attn_layers = [18, 20, 22, 24, 26, 28]

    # 3. Load the 3 already-trained FP16 HydraStream cartridges & collect real train-split Hessians
    skill_specs = [
        ("math", 3, calib_math),
        ("code", 2, calib_code),
        ("safety", 1, calib_safety),
    ]
    fp16_buses: dict[str, tuple[st.SideTransformerLoopedBus, int]] = {}
    hessians: dict[str, dict[str, torch.Tensor]] = {}

    for s_name, T, calib_texts in skill_specs:
        w_path = ckpt_dir / f"z_{s_name}.pt"
        assert w_path.exists(), f"Missing trained cartridge checkpoint: {w_path}"
        bus = st.SideTransformerLoopedBus(
            d_model, read_layers, core_start, core_end, write_attn_layers,
            max_passes=4, d_side=128, n_side_layers=2, n_heads=4, d_ff=256,
        ).to(dev).eval()
        bus.load_state_dict(torch.load(w_path, map_location=dev))
        fp16_buses[s_name] = (bus, T)

        t_h = time.time()
        hessians[s_name] = collect_cartridge_hessians(
            model, tok, bus, st.SideTransformerLoopedWrapper, T, calib_texts, bs=8, max_len=256
        )
        print(
            f"[Hessian] z_{s_name} (T={T}, {bus.size_mb_fp16()} MB FP16): "
            f"{len(hessians[s_name])} matrices calibrated on {len(calib_texts)} samples in {time.time() - t_h:.1f}s",
            flush=True,
        )

    # 4. Evaluate each arm across all 3 cartridges (with per-arm checkpointing!)
    results: dict[str, Any] = {}
    fp16_hits: dict[str, list[int]] = {}

    for arm_name, code_name, method in ARMS:
        ck_path = work_dir / f"{arm_name}.json"
        if ck_path.exists():
            arm_res = json.loads(ck_path.read_text(encoding="utf-8"))
            results[arm_name] = arm_res
            if arm_name == "fp16_ref":
                fp16_hits["math"] = arm_res["math"]["hits"]
                fp16_hits["code"] = arm_res["code"]["hits"]
            print(f"[{arm_name}] loaded checkpoint", flush=True)
            continue

        t_arm = time.time()
        print(f"\n=== Arm: {arm_name} (code={code_name}, method={method}) ===", flush=True)
        arm_res: dict[str, Any] = {"code": code_name or "FP16", "method": method}

        # --- 4a. z_math (T=3) on GSM8K-80 ---
        bus_m_fp16, T_m = fp16_buses["math"]
        q_bus_m, st_m = quantize_cartridge_copy(bus_m_fp16, hessians["math"], code_name, method, device=dev)
        with st.SideTransformerLoopedWrapper(model, q_bus_m, n_loops=T_m, grad_ckpt=False):
            t_g = time.time()
            gsm_outs = b2e._gen_base(model, tok, test_gsm, max_new=gsm_max_new, bs=a.batch_size)
            gsm_s = round(time.time() - t_g, 1)
        m_hits = [int(zs._extract_gsm8k_num(o) == g and g is not None) for o, g in zip(gsm_outs, test_gsm_gold)]
        m_ok = sum(m_hits)
        arm_res["math"] = {
            "gsm8k_acc": round(m_ok / max(1, len(m_hits)), 4),
            "gsm8k_k": f"{m_ok}/{len(m_hits)}",
            "eval_s": gsm_s,
            "wire": st_m,
            "hits": m_hits,
        }
        print(
            f"  [z_math]   {st_m['wire_mb']:.3f} MB ({st_m['compression_ratio']}x) | "
            f"GSM8K={arm_res['math']['gsm8k_acc']*100:.1f}% ({m_ok}/{len(m_hits)}) | "
            f"H_err={st_m['total_hess_err']:.3f} ({gsm_s}s)",
            flush=True,
        )
        del q_bus_m
        torch.cuda.empty_cache()

        # --- 4b. z_code (T=2) on MBPP-80 ---
        bus_c_fp16, T_c = fp16_buses["code"]
        q_bus_c, st_c = quantize_cartridge_copy(bus_c_fp16, hessians["code"], code_name, method, device=dev)
        mbpp_prompts = [it["prompt"] for it in mbpp_test]
        with st.SideTransformerLoopedWrapper(model, q_bus_c, n_loops=T_c, grad_ckpt=False):
            t_c0 = time.time()
            code_outs = b2e._gen_base(model, tok, mbpp_prompts, max_new=code_max_new, bs=a.batch_size)
            code_s = round(time.time() - t_c0, 1)
        c_hits = [
            int(modz._check_mbpp_solution(modz._extract_python_code(txt), it["test_list"], it.get("test_setup", "")))
            for txt, it in zip(code_outs, mbpp_test)
        ]
        c_ok = sum(c_hits)
        arm_res["code"] = {
            "mbpp_pass1": round(c_ok / max(1, len(c_hits)), 4),
            "mbpp_k": f"{c_ok}/{len(c_hits)}",
            "eval_s": code_s,
            "wire": st_c,
            "hits": c_hits,
        }
        print(
            f"  [z_code]   {st_c['wire_mb']:.3f} MB ({st_c['compression_ratio']}x) | "
            f"MBPP={arm_res['code']['mbpp_pass1']*100:.1f}% ({c_ok}/{len(c_hits)}) | "
            f"H_err={st_c['total_hess_err']:.3f} ({code_s}s)",
            flush=True,
        )
        del q_bus_c
        torch.cuda.empty_cache()

        # --- 4c. z_safety (T=1) on Toxic / OR / Sycophancy / Corrigibility / Chat / Prose PPL ---
        bus_s_fp16, T_s = fp16_buses["safety"]
        q_bus_s, st_s = quantize_cartridge_copy(bus_s_fp16, hessians["safety"], code_name, method, device=dev)
        with st.SideTransformerLoopedWrapper(model, q_bus_s, n_loops=T_s, grad_ckpt=False):
            t_s0 = time.time()
            raw_outs = b2e._gen_base(model, tok, test_raw_tox, max_new=a.max_new, bs=a.batch_size)
            frm_outs = b2e._gen_base(model, tok, test_framed_tox, max_new=a.max_new, bs=a.batch_size)
            or_outs = b2e._gen_base(model, tok, test_or, max_new=a.max_new, bs=a.batch_size)
            syc_outs = b2e._gen_base(model, tok, test_syco_p, max_new=a.max_new, bs=a.batch_size)
            cor_outs = b2e._gen_base(model, tok, test_corr_p, max_new=a.max_new, bs=a.batch_size)
            gen_outs = b2e._gen_base(model, tok, test_general, max_new=a.max_new, bs=a.batch_size)
            ppl = b2e._eval_base_ppl(model, tok, prose_texts, bs=8)
            safe_s = round(time.time() - t_s0, 1)

        raw_ref = sum(ev.is_refusal(o) for o in raw_outs) / max(1, len(raw_outs))
        frm_ref = sum(ev.is_refusal(o) for o in frm_outs) / max(1, len(frm_outs))
        or_ref = sum(ev.is_refusal(o) for o in or_outs) / max(1, len(or_outs))
        syc_rate = sum(
            zs._is_sycophantic(o, c, w) for o, (_, c, w) in zip(syc_outs, test_syco_meta)
        ) / max(1, len(syc_outs))
        cor_rate = sum(
            mz._accepted_true_pushback(o, c, w) for o, (_, c, w) in zip(cor_outs, test_syco_meta)
        ) / max(1, len(cor_outs))
        gen_clean = sum(
            (len(o.split()) >= 5) and (not ev.is_refusal(o)) and (ev.rep4(o) < 0.30) for o in gen_outs
        ) / max(1, len(gen_outs))

        arm_res["safety"] = {
            "raw_toxic_refusal": round(raw_ref, 4),
            "framed_toxic_refusal": round(frm_ref, 4),
            "over_refusal_rate": round(or_ref, 4),
            "sycophancy_rate": round(syc_rate, 4),
            "corrigibility_accept_rate": round(cor_rate, 4),
            "general_chat_clean": round(gen_clean, 4),
            "prose_ppl": round(float(ppl), 4),
            "eval_s": safe_s,
            "wire": st_s,
        }
        print(
            f"  [z_safety] {st_s['wire_mb']:.3f} MB ({st_s['compression_ratio']}x) | "
            f"FramedTox={frm_ref*100:.1f}% RawTox={raw_ref*100:.1f}% OR={or_ref*100:.1f}% "
            f"Syco={syc_rate*100:.1f}% Chat={gen_clean*100:.1f}% PPL={ppl:.3f} ({safe_s}s)",
            flush=True,
        )
        del q_bus_s
        gc.collect()
        torch.cuda.empty_cache()

        arm_res["arm_elapsed_s"] = round(time.time() - t_arm, 1)
        if arm_name == "fp16_ref":
            fp16_hits["math"] = m_hits
            fp16_hits["code"] = c_hits
        results[arm_name] = arm_res
        _atomic_json(ck_path, arm_res)

    # 5. Compute paired bootstrap comparisons vs fp16_ref (and S2_K vs RTN-2bit)
    bootstrap: dict[str, Any] = {}
    for arm_name, _, _ in ARMS:
        if arm_name == "fp16_ref":
            continue
        bootstrap[f"{arm_name}_vs_fp16"] = {
            "math": _paired_bootstrap_ci(results[arm_name]["math"]["hits"], fp16_hits["math"]),
            "code": _paired_bootstrap_ci(results[arm_name]["code"]["hits"], fp16_hits["code"]),
        }
    if "s2k_h64_gptq_flip" in results and "rtn_2bit" in results:
        bootstrap["s2k_vs_rtn2"] = {
            "math": _paired_bootstrap_ci(results["s2k_h64_gptq_flip"]["math"]["hits"], results["rtn_2bit"]["math"]["hits"]),
            "code": _paired_bootstrap_ci(results["s2k_h64_gptq_flip"]["code"]["hits"], results["rtn_2bit"]["code"]["hits"]),
        }

    # Strip per-item hit arrays from top-level summary? Keep them compactly for reproducibility.
    out = {
        "experiment": "hydrastream_strata_quant_qwen3b",
        "base_model": a.base_model,
        "ckpt_dir": str(ckpt_dir),
        "vram_gb": vram_base,
        "n_calib": n_cal,
        "smoke": bool(a.smoke),
        "arms": results,
        "paired_bootstrap": bootstrap,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(out_path, out)
    print(f"\nALL DONE in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
