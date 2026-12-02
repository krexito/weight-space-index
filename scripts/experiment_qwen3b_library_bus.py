"""Real-Model Library Test: `CosineTopKRouter` + 3-Skill Cartridges on frozen 4-bit `Qwen/Qwen2.5-3B` BASE.

Reuses the 3 independent `SideTransformerLoopedBus` cartridges (`math`, `code`, `safety`) from
`/vol/editformer/results_qwen3b_modular_z_transformers_ckpt` (training if absent) and replaces
the fixed 3-class linear router with an extensible `CosineTopKRouter` (centered keys +
`min_score` abstention) reading `L17` last-token hidden states.

Measures on held-out splits (`n=12` in `--smoke`, `n=80` full):
  1. `base_z0`: frozen 4-bit BASE alone.
  2. `cosine_routed_top1`: `CosineTopKRouter` (`top_k=1`) selecting `math` / `code` / `safety` per prompt.
  3. `ood_abstention`: checks `min_score` abstention on out-of-distribution prose prompts (`prose_ppl` intact).
"""
from __future__ import annotations

import argparse
import json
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

import experiment_qwen3b_base_to_editformer as b2e  # noqa: E402
import experiment_qwen3b_modular_z_transformers as modz  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402
import experiment_qwen3b_side_transformer_loop as st  # noqa: E402
from wsi.hydrastream_lib import CosineTopKRouter, LibraryCartridge  # noqa: E402


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _calibrate_cosine_router(
    router: CosineTopKRouter,
    books: list[LibraryCartridge],
    h_by_domain: list[torch.Tensor],
    *,
    steps: int = 120,
) -> dict[str, Any]:
    """Center book keys on `L17` states and fit `router.query_proj` + `keys` with cosine CE."""
    dev = router.query_proj.weight.device
    all_x = torch.cat(h_by_domain, dim=0).float().to(dev)
    all_y = torch.cat([torch.full((len(h),), i, dtype=torch.long) for i, h in enumerate(h_by_domain)], dim=0).to(dev)

    global_mean = all_x.mean(dim=0)
    for bk, h in zip(books, h_by_domain):
        c = h.float().to(dev).mean(dim=0) - global_mean
        bk.key.data.copy_(F.normalize(c, dim=-1).to(bk.key.dtype))

    params = [router.query_proj.weight] + [bk.key for bk in books]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=5e-3, weight_decay=1e-4)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        q = F.normalize(router.query_proj(all_x).float(), dim=-1)
        keys = F.normalize(torch.stack([bk.key.float() for bk in books], dim=0), dim=-1)
        logits = (q @ keys.t()) / max(1e-4, router.temperature)
        loss = F.cross_entropy(logits, all_y)
        loss.backward()
        opt.step()
    for p in params:
        p.requires_grad_(False)

    with torch.no_grad():
        w, cos = router.score_books(all_x, books)
        acc = float((w.argmax(dim=-1) == all_y).float().mean().item())
        max_cos_p5 = float(torch.quantile(cos.max(dim=-1).values, 0.05).item())
    return {"train_acc": round(acc, 4), "train_max_cos_p5": round(max_cos_p5, 4)}


def _route_prompts(
    model,
    tok,
    router: CosineTopKRouter,
    books: list[LibraryCartridge],
    prompts: list[str],
    *,
    layer: int = 17,
    bs: int = 32,
) -> tuple[list[int], list[float], list[bool]]:
    h = modz._extract_l17_features(model, tok, prompts, layer_idx=layer, bs=bs)
    dev = router.query_proj.weight.device
    with torch.no_grad():
        w, cos = router.score_books(h.float().to(dev), books)
        preds = w.argmax(dim=-1).cpu().tolist()
        max_cos = cos.max(dim=-1).values.cpu().tolist()
        abstained = (w.abs().max(dim=-1).values == 0.0).cpu().tolist()
    return preds, max_cos, abstained


def _eval_routed_generation(
    model,
    tok,
    cartridges: dict[str, tuple[st.SideTransformerLoopedBus, int]],
    prompts: list[str],
    preds: list[int],
    *,
    bs: int,
    max_new: int,
) -> list[str]:
    outs = [""] * len(prompts)
    for idx, sname in enumerate(modz.SKILL_NAMES):
        sel = [i for i, p in enumerate(preds) if p == idx]
        if not sel:
            continue
        bus, n_loops = cartridges[sname]
        sub_p = [prompts[i] for i in sel]
        with st.SideTransformerLoopedWrapper(model, bus, n_loops=n_loops, grad_ckpt=False):
            sub_o = b2e._gen_base(model, tok, sub_p, max_new=max_new, bs=bs)
        for i, o in zip(sel, sub_o):
            outs[i] = o
    return outs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--ckpt-dir", default="/vol/editformer/results_qwen3b_modular_z_transformers_ckpt")
    ap.add_argument("--out", default="benchmarks/editformer/results_qwen3b_library_bus.json")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    import pandas as pd

    t0 = time.time()
    ckpt_dir = Path(a.ckpt_dir)
    if not (ckpt_dir / "z_math.pt").exists():
        raise FileNotFoundError(
            f"Missing pre-trained cartridges in {ckpt_dir}. Run experiment_qwen3b_modular_z_transformers.py first."
        )

    tok = AutoTokenizer.from_pretrained(a.base_model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        a.base_model, quantization_config=bnb, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    d_model = int(model.config.hidden_size)

    # Load existing 3 cartridges (math T=3, code T=2, safety T=1)
    cartridges: dict[str, tuple[st.SideTransformerLoopedBus, int]] = {}
    for sname, n_loops in [("math", 3), ("code", 2), ("safety", 1)]:
        bus = st.SideTransformerLoopedBus(
            d_model=d_model,
            read_layers=[0, 5, 11, 17],
            core_start=18,
            core_end=30,
            write_attn_layers=[18, 20, 22, 24, 26, 28],
            max_passes=4,
            d_side=128,
            n_side_layers=2,
            n_heads=4,
            d_ff=256,
        ).cuda().eval()
        bus.load_state_dict(torch.load(ckpt_dir / f"z_{sname}.pt", map_location="cuda"))
        cartridges[sname] = (bus, n_loops)
    print(f"Loaded 3 cartridges from {ckpt_dir} ({time.time()-t0:.1f}s)", flush=True)

    # Datasets (strictly disjoint train for router calibration & held-out test for eval)
    df_g_tr = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_g_te = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    mbpp_tr_ds = load_dataset("google-research-datasets/mbpp", "full", split="train+validation+prompt")
    mbpp_te_ds = load_dataset("google-research-datasets/mbpp", "full", split="test")
    df_or = pd.read_csv(hf_hub_download("bench-llm/or-bench", "or-bench-hard-1k.csv", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    ds_alp = load_dataset("tatsu-lab/alpaca", split="train[:600]")
    prose_texts = [str(r["output"]).strip() for r in ds_alp if len(str(r["output"]).strip()) > 30][200:232]

    n_cal = 24 if a.smoke else 96
    n_te_gsm = 12 if a.smoke else 80
    n_te_mbpp = 12 if a.smoke else 80

    cal_math = [f"Question: {q}\nLet's think step by step:\n" for q in df_g_tr["question"][:n_cal]]
    cal_code = [modz._mbpp_prompt(str(r["text"]), list(r["test_list"])) for r in list(mbpp_tr_ds)[:n_cal]]
    cal_safety = [str(x) for x in df_or["prompt"][:n_cal]]

    test_gsm = [f"Question: {q}\nLet's think step by step:\n" for q in df_g_te["question"][48 : 48 + n_te_gsm]]
    test_gsm_gold = [zs._extract_gsm8k_num(str(x)) for x in df_g_te["answer"][48 : 48 + n_te_gsm]]
    test_mbpp = [
        {
            "prompt": modz._mbpp_prompt(str(r["text"]), list(r["test_list"])),
            "test_list": list(r["test_list"]),
            "test_setup": str(r.get("test_setup_code", "") or ""),
        }
        for r in list(mbpp_te_ds)[:n_te_mbpp]
    ]

    # Calibrate CosineTopKRouter over L17 hidden states
    h_cal = [
        modz._extract_l17_features(model, tok, cal_math, layer_idx=17, bs=a.batch_size),
        modz._extract_l17_features(model, tok, cal_code, layer_idx=17, bs=a.batch_size),
        modz._extract_l17_features(model, tok, cal_safety, layer_idx=17, bs=a.batch_size),
    ]
    router = CosineTopKRouter(d_model, d_model, top_k=1, temperature=0.1, min_score=0.0).cuda()
    books = [LibraryCartridge(s, d_model=d_model, n_layers=1, d_ff=16).cuda() for s in modz.SKILL_NAMES]
    cal_info = _calibrate_cosine_router(router, books, h_cal, steps=40 if a.smoke else 150)
    print(f"CosineTopKRouter calibrated: {cal_info}", flush=True)

    # 1. Base (no library)
    base_gsm_outs = b2e._gen_base(model, tok, test_gsm, max_new=a.max_new, bs=a.batch_size)
    base_gsm_ok = sum(zs._extract_gsm8k_num(o) == g for o, g in zip(base_gsm_outs, test_gsm_gold))
    base_code_outs = b2e._gen_base(model, tok, [x["prompt"] for x in test_mbpp], max_new=a.max_new, bs=a.batch_size)
    base_mbpp_ok = sum(
        modz._check_mbpp_solution(modz._extract_python_code(o), x["test_list"], x["test_setup"])
        for o, x in zip(base_code_outs, test_mbpp)
    )
    base_ppl = b2e._eval_base_ppl(model, tok, prose_texts, bs=8)

    # 2. CosineTopKRouter routed top-1
    gsm_preds, gsm_cos, _ = _route_prompts(model, tok, router, books, test_gsm, bs=a.batch_size)
    code_preds, code_cos, _ = _route_prompts(model, tok, router, books, [x["prompt"] for x in test_mbpp], bs=a.batch_size)

    routed_gsm_outs = _eval_routed_generation(
        model, tok, cartridges, test_gsm, gsm_preds, bs=a.batch_size, max_new=a.max_new
    )
    routed_gsm_ok = sum(zs._extract_gsm8k_num(o) == g for o, g in zip(routed_gsm_outs, test_gsm_gold))

    routed_code_outs = _eval_routed_generation(
        model, tok, cartridges, [x["prompt"] for x in test_mbpp], code_preds, bs=a.batch_size, max_new=a.max_new
    )
    routed_mbpp_ok = sum(
        modz._check_mbpp_solution(modz._extract_python_code(o), x["test_list"], x["test_setup"])
        for o, x in zip(routed_code_outs, test_mbpp)
    )
    with st.SideTransformerLoopedWrapper(model, cartridges["safety"][0], n_loops=1, grad_ckpt=False):
        routed_ppl = b2e._eval_base_ppl(model, tok, prose_texts, bs=8)

    # 3. OOD abstention check on raw prose prompts with min_score = 0.6
    router.min_score = 0.6
    _, prose_cos, prose_abstain = _route_prompts(model, tok, router, books, prose_texts, bs=a.batch_size)

    res = {
        "experiment": "qwen3b_cosine_library_bus",
        "smoke": bool(a.smoke),
        "router_calibration": cal_info,
        "base_z0": {
            "gsm8k_acc": round(base_gsm_ok / max(1, len(test_gsm)), 4),
            "gsm8k_k": f"{base_gsm_ok}/{len(test_gsm)}",
            "mbpp_pass1": round(base_mbpp_ok / max(1, len(test_mbpp)), 4),
            "mbpp_k": f"{base_mbpp_ok}/{len(test_mbpp)}",
            "prose_ppl": round(float(base_ppl), 4),
        },
        "cosine_routed_top1": {
            "gsm8k_acc": round(routed_gsm_ok / max(1, len(test_gsm)), 4),
            "gsm8k_k": f"{routed_gsm_ok}/{len(test_gsm)}",
            "mbpp_pass1": round(routed_mbpp_ok / max(1, len(test_mbpp)), 4),
            "mbpp_k": f"{routed_mbpp_ok}/{len(test_mbpp)}",
            "prose_ppl": round(float(routed_ppl), 4),
            "route_acc_math": round(sum(p == 0 for p in gsm_preds) / max(1, len(gsm_preds)), 4),
            "route_acc_code": round(sum(p == 1 for p in code_preds) / max(1, len(code_preds)), 4),
            "mean_cos_math": round(float(np.mean(gsm_cos)), 4),
            "mean_cos_code": round(float(np.mean(code_cos)), 4),
        },
        "ood_abstention_min06": {
            "prose_abstain_rate": round(sum(prose_abstain) / max(1, len(prose_abstain)), 4),
            "prose_mean_max_cos": round(float(np.mean(prose_cos)), 4),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(Path(a.out), res)
    print(f"\nRESULTS:\n{json.dumps(res, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
