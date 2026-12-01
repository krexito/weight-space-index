"""Real Binary `.hstream` (`S2_K` 2-bit) Compression & Verification on Native Looped `ByteDance/Ouro-2.6B`.

Tests whether Strata `S2_K` (`H64 + GPTQ + 64-flip`) compresses Ouro-2.6B's `4.70 MB` FP16
`OuroSplitPassZTransformer` cartridge (`z_base`, 41% -> ~84% GSM8K on native 4-pass looped
Ouro-2.6B) into a `~700 KB` (sub-1 MB) `.hstream` binary file with near-zero GSM8K & PPL loss.

Compares 4 arms on held-out GSM8K-100 + WikiText-2 Pass-4 PPL:
  0. `base_z0`            : unpatched frozen Ouro-2.6B (0 MB)
  1. `z_base_fp16`        : 4.70 MB FP16 cartridge
  2. `z_base_rtn2`        : naive 2-bit RTN control (same footprint, no H64/GPTQ)
  3. `z_base_hstream_s2k` : real `.hstream` S2_K binary file unpacked from disk on GPU

Usage:
  python scripts/experiment_ouro_hstream_s2k.py --cpu-unit-test
  modal run --detach cloud/modal_ouro_hstream_s2k.py::run
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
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
import experiment_hydrastream_network_streaming as hns  # noqa: E402
import experiment_hydrastream_strata_quant as hsq  # noqa: E402
import experiment_ouro_modular_z_transformer as om  # noqa: E402
import experiment_ouro_zmax_paired as oz  # noqa: E402
import experiment_qwen3b_marlin_zshield as mz  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


@torch.no_grad()
def _collect_ouro_hessians(
    model: nn.Module,
    tok,
    bus: om.OuroSplitPassZTransformer,
    calib_prompts: list[str],
    *,
    bs: int = 8,
    max_len: int = 192,
) -> dict[str, torch.Tensor]:
    """Collect real input Hessians H = X^T X for every quantizable Linear inside Ouro's z-bus."""
    dev = next(model.parameters()).device
    bus.eval()
    h_acc: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    hooks = []

    for name, mod in bus.named_modules():
        if hns._is_quantizable_linear(name, mod):
            K = mod.in_features
            h_acc[name] = torch.zeros((K, K), dtype=torch.float64, device=dev)
            counts[name] = 0

            def _mk(n: str):
                def _pre(_m, inp):
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float64)
                    h_acc[n].add_(x.t() @ x)
                    counts[n] += int(x.shape[0])
                return _pre

            hooks.append(mod.register_forward_pre_hook(_mk(name)))

    with om.OuroNativeZWrapper(model, bus):
        for i in range(0, len(calib_prompts), bs):
            batch = calib_prompts[i : i + bs]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(dev)
            _ = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)

    for hk in hooks:
        hk.remove()

    out: dict[str, torch.Tensor] = {}
    for name, H in h_acc.items():
        n = max(1, counts[name])
        out[name] = (H / float(n)).to(torch.float32).cpu()
    return out


@torch.no_grad()
def _quantize_rtn2_bus(
    bus_fp16: om.OuroSplitPassZTransformer,
    hessians: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[om.OuroSplitPassZTransformer, dict[str, Any]]:
    """Naive 2-bit RTN control (no Hadamard, no GPTQ) with Hessian error tracking."""
    bus_q = copy.deepcopy(bus_fp16).to(device).eval()
    tot_err = 0.0
    n_mat = 0
    for name, mod in bus_q.named_modules():
        if hns._is_quantizable_linear(name, mod):
            W = mod.weight.data.float()
            H = hessians[name].to(device).float()
            # Per-row 2-bit uniform RTN (4 levels, group 64)
            M, K = W.shape
            Wq = W.clone()
            for j0 in range(0, K, 64):
                j1 = min(j0 + 64, K)
                blk = W[:, j0:j1]
                mn = blk.min(dim=1, keepdim=True).values
                mx = blk.max(dim=1, keepdim=True).values
                scale = ((mx - mn) / 3.0).clamp_min(1e-8)
                q = torch.round((blk - mn) / scale).clamp(0, 3)
                Wq[:, j0:j1] = mn + q * scale
            diff = Wq - W
            err = float(torch.sum((diff @ H) * diff).item())
            tot_err += err
            n_mat += 1
            mod.weight.data.copy_(Wq.to(mod.weight.dtype))
    return bus_q, {"n_matrices": n_mat, "total_hessian_err": round(tot_err, 4)}


@torch.no_grad()
def _eval_wiki_pass4_ppl(model: nn.Module, tok, bus: om.OuroSplitPassZTransformer | None, wiki_rows: list[list[int]], bs: int = 8) -> float:
    dev = next(model.parameters()).device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    nll = 0.0
    ntok = 0
    ctx = om.OuroNativeZWrapper(model, bus) if bus is not None else None
    if ctx is not None:
        ctx.__enter__()
    try:
        for i in range(0, len(wiki_rows), bs):
            chunk = wiki_rows[i : i + bs]
            L = max(len(r) for r in chunk)
            ids = torch.full((len(chunk), L), pad_id, dtype=torch.long, device=dev)
            am = torch.zeros((len(chunk), L), dtype=torch.long, device=dev)
            for bi, r in enumerate(chunk):
                ids[bi, : len(r)] = torch.tensor(r, dtype=torch.long, device=dev)
                am[bi, : len(r)] = 1
            out = model(input_ids=ids, attention_mask=am, use_cache=False)
            lg = out.logits[:, :-1, :].float()
            tgt = ids[:, 1:]
            msk = am[:, 1:].bool()
            if msk.any():
                nll += float(F.cross_entropy(lg[msk], tgt[msk], reduction="sum").item())
                ntok += int(msk.sum().item())
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    return round(float(math.exp(min(nll / max(1, ntok), 20.0))), 4)


def _run_cpu_unit_test() -> None:
    print("Running CPU unit test for Ouro-2.6B .hstream S2_K serialization...", flush=True)
    torch.manual_seed(0)
    bus = om.OuroSplitPassZTransformer(
        d_model=128, write_attn_layers=[2, 4], read_passes=(0, 1), write_passes=(2, 3),
        d_side=64, n_side_layers=2, n_heads=4, d_ff=128,
    ).eval()
    hessians = {
        name: torch.eye(mod.in_features, dtype=torch.float32)
        for name, mod in bus.named_modules()
        if hns._is_quantizable_linear(name, mod)
    }
    tmp_path = Path("benchmarks/editformer/_tmp_ouro_cpu_test.hstream")
    info, ref_w = hns.serialize_cartridge_hstream(bus, hessians, tmp_path, device=torch.device("cpu"))
    payload = tmp_path.read_bytes()
    tmp_path.unlink(missing_ok=True)
    unpacked, unpack_ms = hns.load_cartridge_from_hstream_bytes(payload, bus, device=torch.device("cpu"))
    max_diff = 0.0
    for name, p in unpacked.named_parameters():
        if name in ref_w:
            max_diff = max(max_diff, float((p.data - ref_w[name]).abs().max().item()))
    assert max_diff == 0.0, f"Roundtrip diff {max_diff} != 0"
    print(f"PASS! {info['fp16_mb']} MB -> {info['hstream_kb']} KB ({info['compression_ratio']}x), max_diff={max_diff}, unpack={unpack_ms:.1f}ms", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-2.6B")
    ap.add_argument("--ckpt-dir", default="/vol/editformer/results_ouro_hstream_s2k_ckpt")
    ap.add_argument("--out", default="benchmarks/editformer/results_ouro_hstream_s2k.json")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--gen-bs", type=int, default=32)
    ap.add_argument("--gsm-max-new", type=int, default=160)
    ap.add_argument("--prose-kl", type=float, default=1.0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu-unit-test", action="store_true")
    a = ap.parse_args()

    if a.cpu_unit_test:
        _run_cpu_unit_test()
        return

    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    ckpt_dir = Path(a.ckpt_dir)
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
    d_model = int(model.config.hidden_size)
    vram_base = mz._gpu_vram_gb()
    print(f"Loaded frozen native looped {a.model} (d={d_model}, VRAM={vram_base['allocated_gb']} GB)", flush=True)

    df_g_tr = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_g_te = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    math_train_pairs = list(
        zip(
            [str(x) for x in df_g_tr["question"]],
            [re.sub(r"<<[^>]*>>", "", str(x)).strip() for x in df_g_tr["answer"]],
        )
    )
    ds_alp = load_dataset("tatsu-lab/alpaca", split="train[:1000]")
    prose_pool = [str(r["output"]).strip() for r in ds_alp if len(str(r["output"]).strip()) > 20][200:900]

    n_gen_gsm = 8 if a.smoke else 100
    n_wiki = 6 if a.smoke else 40
    gsm_max_new = 16 if a.smoke else a.gsm_max_new
    steps = 10 if a.smoke else a.steps

    test_gsm_q = [str(x) for x in df_g_te["question"][48 : 48 + n_gen_gsm]]
    test_gsm_gold = [zs._extract_gsm8k_num(str(x)) for x in df_g_te["answer"][48 : 48 + n_gen_gsm]]

    wk = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wiki_rows = [
        tok(t.strip(), add_special_tokens=False).input_ids[:192]
        for t in wk["text"]
        if len(t.strip()) > 400 and not t.strip().startswith("=")
    ][:n_wiki]

    write_layers = [15, 23, 31, 39, 45]
    bus_fp16 = om.OuroSplitPassZTransformer(
        d_model, write_layers, read_passes=(0, 1), write_passes=(2, 3),
        d_side=128, n_side_layers=2, n_heads=4, d_ff=256,
    ).to(dev)
    print(f"Ouro z_base cartridge size (FP16): {bus_fp16.size_mb_fp16()} MB", flush=True)

    # 1. Train or load Ouro z_base FP16 cartridge
    w_path = ckpt_dir / "ouro_zbase_fp16.pt"
    train_stats: dict[str, Any] = {}
    if w_path.exists():
        bus_fp16.load_state_dict(torch.load(w_path, map_location=dev))
        train_stats = {"loaded_from_ckpt": str(w_path)}
        print(f"Loaded trained Ouro z_base checkpoint: {w_path}", flush=True)
    else:
        print(f"\n=== Training Ouro-2.6B z_base ({steps} steps, prose_kl={a.prose_kl}) ===", flush=True)
        train_stats = oz._train_paired(
            model, tok, bus_fp16, om.OuroNativeZWrapper, math_train_pairs, prose_pool,
            steps=steps, bs=8, lr=1.5e-3, tag="ouro_zbase", seed=42, prose_kl=a.prose_kl,
        )
        torch.save(bus_fp16.state_dict(), w_path)
    bus_fp16.eval()

    # 2. Collect calibration Hessians & serialize to real .hstream S2_K binary on disk
    calib_q = [om._fmt_prompt(q) if hasattr(om, "_fmt_prompt") else f"Question: {q}\nAnswer:" for q, _ in math_train_pairs[: (16 if a.smoke else 64)]]
    print("\n=== Collecting Hessians & packing .hstream (S2_K: H64 + GPTQ + 64-flip) ===", flush=True)
    hessians = _collect_ouro_hessians(model, tok, bus_fp16, calib_q, bs=8)
    hstream_path = ckpt_dir / "ouro_zbase_s2k.hstream"
    hstream_info, ref_weights = hns.serialize_cartridge_hstream(bus_fp16, hessians, hstream_path, device=dev)

    # Measure S2_K Hessian error
    s2k_herr = 0.0
    for mod_name, mod in bus_fp16.named_modules():
        if hns._is_quantizable_linear(mod_name, mod):
            W = mod.weight.data.to(dev).float()
            Wq = ref_weights[f"{mod_name}.weight"].to(dev).float()
            H = hessians[mod_name].to(dev).float()
            d = Wq - W
            s2k_herr += float(torch.sum((d @ H) * d).item())
    hstream_info["total_hessian_err"] = round(s2k_herr, 4)

    # Verify bit-exact GPU unpack & measure latency (5x average)
    raw_bytes = hstream_path.read_bytes()
    unpack_times = []
    bus_s2k = None
    for _ in range(5):
        bus_s2k, u_ms = hns.load_cartridge_from_hstream_bytes(raw_bytes, bus_fp16, device=dev)
        unpack_times.append(u_ms)
    assert bus_s2k is not None
    max_diff = 0.0
    for pname, p in bus_s2k.named_parameters():
        if pname in ref_weights:
            max_diff = max(max_diff, float((p.data.cpu() - ref_weights[pname]).abs().max().item()))
    unpack_ms = round(float(np.mean(unpack_times[1:])), 2)
    hstream_info["unpack_ms_gpu"] = unpack_ms
    hstream_info["roundtrip_max_diff"] = max_diff
    hstream_info["est_cold_miss_ms"] = {
        "lan_10gbps": round(unpack_ms + len(raw_bytes) * 8 / 1e7, 2),
        "fiber_1gbps": round(unpack_ms + len(raw_bytes) * 8 / 1e6, 2),
        "home_100mbps": round(unpack_ms + len(raw_bytes) * 8 / 1e5, 2),
        "mobile_20mbps": round(unpack_ms + len(raw_bytes) * 8 / 2e4, 2),
    }
    print(
        f"Packed .hstream: {hstream_info['fp16_mb']} MB -> {hstream_info['hstream_kb']} KB "
        f"({hstream_info['compression_ratio']}x, zlib {hstream_info['zlib_kb']} KB) | "
        f"unpack={unpack_ms}ms | max_diff={max_diff} | H_err={hstream_info['total_hessian_err']}",
        flush=True,
    )

    # Build naive RTN-2bit control
    bus_rtn2, rtn2_info = _quantize_rtn2_bus(bus_fp16, hessians, dev)
    print(f"Naive RTN-2bit control: H_err={rtn2_info['total_hessian_err']} (vs S2_K {hstream_info['total_hessian_err']})", flush=True)

    # 3. Evaluate all 4 arms on GSM8K-100 + WikiText-2 Pass-4 PPL
    arms: dict[str, Any] = {}
    eval_specs: list[tuple[str, om.OuroSplitPassZTransformer | None]] = [
        ("base_z0", None),
        ("z_base_fp16", bus_fp16),
        ("z_base_rtn2", bus_rtn2),
        ("z_base_hstream_s2k", bus_s2k),
    ]
    for arm_name, bus_cur in eval_specs:
        ck = ckpt_dir / f"eval_{arm_name}.json"
        if ck.exists() and not a.smoke:
            arms[arm_name] = json.loads(ck.read_text(encoding="utf-8"))
            print(f"[{arm_name}] loaded eval checkpoint", flush=True)
            continue
        print(f"\n=== Evaluating {arm_name} on GSM8K-{n_gen_gsm} + WikiText-2 ===", flush=True)
        wiki_ppl = _eval_wiki_pass4_ppl(model, tok, bus_cur, wiki_rows, bs=8)
        if bus_cur is None:
            gsm_m = oz._eval_gsm_gen(model, tok, test_gsm_q, test_gsm_gold, gsm_max_new, bs=a.gen_bs)
        else:
            with om.OuroNativeZWrapper(model, bus_cur):
                gsm_m = oz._eval_gsm_gen(model, tok, test_gsm_q, test_gsm_gold, gsm_max_new, bs=a.gen_bs)
        arms[arm_name] = {"gsm8k": gsm_m, "wiki_pass4_ppl": wiki_ppl}
        _atomic_json(ck, arms[arm_name])
        print(f"  [{arm_name:20s}] GSM8K={gsm_m['gsm8k_k']} ({gsm_m['gsm8k_acc']*100:.1f}%) | WikiPPL={wiki_ppl} | {gsm_m['gsm8k_tok_s']} tok/s", flush=True)

    # Paired bootstrap CI: S2_K vs FP16 and RTN2 vs FP16
    fp16_hits = arms["z_base_fp16"]["gsm8k"]["hits"]
    s2k_hits = arms["z_base_hstream_s2k"]["gsm8k"]["hits"]
    rtn_hits = arms["z_base_rtn2"]["gsm8k"]["hits"]
    paired = {
        "s2k_vs_fp16": oz.paired_bootstrap_ci(s2k_hits, fp16_hits),
        "s2k_vs_fp16_ties": int(sum(a == b for a, b in zip(s2k_hits, fp16_hits))),
        "rtn2_vs_fp16": oz.paired_bootstrap_ci(rtn_hits, fp16_hits),
        "rtn2_vs_fp16_ties": int(sum(a == b for a, b in zip(rtn_hits, fp16_hits))),
    }

    out_obj = {
        "meta": {
            "model": a.model,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "n_gsm8k": n_gen_gsm,
            "steps": steps,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "train": train_stats,
        "hstream_s2k": hstream_info,
        "rtn2_control": rtn2_info,
        "arms": arms,
        "paired_comparisons": paired,
    }
    _atomic_json(Path(a.out), out_obj)
    print(f"\nSaved Ouro .hstream results to {a.out} (elapsed={out_obj['meta']['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
