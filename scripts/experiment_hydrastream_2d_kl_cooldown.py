"""Cooldown-Only Top-64 Draft-Alignment KL on Converged HydraStream-2D (`4L x T=4`, 42.6M).

Tests whether applying Top-64 Draft-Alignment KL (`100% T=4 -> 50% T=1`) ONLY during a
short 200-step late cooldown (starting from the already-converged `hydra2d_T4_standard.pt`,
Val PPL 213.7) yields the `+4.5 to +5 pts` acceptance-rate (`alpha`) boost WITHOUT the
early-convergence PPL tax seen when KL was enabled from step 1.

Arms (all starting from the exact same converged `hydra2d_T4_standard.pt`):
  1. `standard_baseline` : 0 extra steps (reference)
  2. `cooldown_no_kl`    : 200 cooldown steps, lambda_kl=0.0 (fair compute-matched control)
  3. `cooldown_kl_035`   : 200 cooldown steps, lambda_kl=0.35 (Top-64 KL)
  4. `cooldown_kl_070`   : 200 cooldown steps, lambda_kl=0.70 (stronger Top-64 KL)

Projects each arm's real `tokens_per_verify` onto our measured L4 3B-geometry hardware
timings (`ar=28.35 ms`, `draft=4.99 ms`, `verify_reuse=25.36 ms`, `verify_matf=29.91 ms`).

Usage:
  python scripts/experiment_hydrastream_2d_kl_cooldown.py --cpu-unit-test
  modal run --detach cloud/modal_hydrastream_2d_kl_cooldown.py::run
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_hydrastream_2d_amplify as amp  # noqa: E402
import experiment_hydrastream_2d_selfspec as hs2d  # noqa: E402


# Measured physical L4 3B-geometry (9L x T=4, d=2048, d_ff=11008, bf16) timings from amplify run
HW_3B_L4 = {
    "ar_ms": 28.35,
    "draft_ms": 4.99,
    "verify_hydra_ms": 25.36,
    "verify_matf_ms": 29.91,
}


def _cooldown_train(
    model: amp.HydraStream2DMultiPassLM,
    train_tokens: torch.Tensor,
    *,
    steps: int,
    bs: int,
    seq_len: int,
    lr_start: float,
    lr_end: float,
    lambda_kl: float,
    dev: str,
    seed: int,
    tag: str,
) -> dict[str, Any]:
    """Short cosine-decay cooldown from an already-converged checkpoint."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_start, betas=(0.9, 0.95), weight_decay=0.1)

    def _lr_fn(st: int) -> float:
        prog = float(st) / float(max(1, steps))
        ratio = lr_end / max(lr_start, 1e-12)
        return ratio + (1.0 - ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
    max_start = len(train_tokens) - seq_len - 2
    use_amp = dev == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    widths = (100, 75, 50)

    model.train()
    losses: list[float] = []
    kl_vals: list[float] = []
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        starts = torch.randint(0, max_start, (bs,))
        batch = torch.stack([train_tokens[s : s + seq_len + 1] for s in starts]).to(dev, non_blocking=True)
        x, y = batch[:, :-1], batch[:, 1:]

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        top_idx: torch.Tensor | None = None
        top_probs: torch.Tensor | None = None

        for w in widths:
            with torch.amp.autocast(device_type=dev, dtype=amp_dtype, enabled=use_amp):
                loop_logits = model.forward_all_loops(x, width_pct=w, n_loops=model.max_loops)
                w_loss = sum(
                    F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
                    for lg in loop_logits
                ) / float(len(loop_logits) * len(widths))

                if w == 100 and lambda_kl > 0.0:
                    with torch.no_grad():
                        tv, ti = loop_logits[-1].detach().topk(64, dim=-1)
                        top_probs = F.softmax(tv.float(), dim=-1)
                        top_idx = ti

                if w == 50 and lambda_kl > 0.0 and top_idx is not None and top_probs is not None:
                    draft_top = torch.gather(loop_logits[0], dim=-1, index=top_idx).float()
                    draft_logp = F.log_softmax(draft_top, dim=-1)
                    kl = (top_probs * (top_probs.clamp_min(1e-8).log() - draft_logp)).sum(dim=-1).mean()
                    kl_vals.append(float(kl.item()))
                    w_loss = w_loss + float(lambda_kl) * kl
                    top_idx = None
                    top_probs = None

            w_loss.backward()
            step_loss += float(w_loss.item())
            del loop_logits, w_loss

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)
        if step % max(steps // 4, 1) == 0 or step == steps:
            kl_str = f" kl={np.mean(kl_vals[-20:]):.4f}" if kl_vals else ""
            print(f"  [{tag:20s}] step {step:4d}/{steps} loss={np.mean(losses[-20:]):.4f}{kl_str} ({time.perf_counter()-t0:.1f}s)", flush=True)

    model.eval()
    return {
        "final_loss": round(float(np.mean(losses[-20:])), 4),
        "final_kl": round(float(np.mean(kl_vals[-20:])), 4) if kl_vals else 0.0,
        "train_s": round(time.perf_counter() - t0, 2),
    }


def _project_3b_l4(gammas_res: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    ar_tps = 1000.0 / HW_3B_L4["ar_ms"]
    for g_str, g_m in gammas_res.items():
        g = int(g_str)
        tpv = float(g_m["tokens_per_verify"])
        h_cycle_ms = g * HW_3B_L4["draft_ms"] + HW_3B_L4["verify_hydra_ms"]
        m_cycle_ms = g * HW_3B_L4["draft_ms"] + HW_3B_L4["verify_matf_ms"]
        h_tps = tpv / (h_cycle_ms / 1000.0)
        m_tps = tpv / (m_cycle_ms / 1000.0)
        out[g_str] = {
            "tokens_per_verify": tpv,
            "hydra2d_3b_tok_s": round(h_tps, 2),
            "hydra2d_3b_speedup": round(h_tps / ar_tps, 3),
            "matformer_3b_tok_s": round(m_tps, 2),
            "matformer_3b_speedup": round(m_tps / ar_tps, 3),
        }
    return out


def _run_cpu_unit_test() -> None:
    print("Running CPU unit test for HydraStream-2D Cooldown-Only Top-64 KL...", flush=True)
    torch.manual_seed(0)
    m = amp.HydraStream2DMultiPassLM(vocab_size=128, d_model=64, n_layers=2, n_heads=4, d_ff=192, max_len=64, max_loops=4)
    tokens = torch.randint(0, 128, (2048,))
    tr = _cooldown_train(m, tokens, steps=3, bs=4, seq_len=32, lr_start=2e-4, lr_end=2e-5, lambda_kl=0.35, dev="cpu", seed=7, tag="cpu_test")
    assert tr["final_kl"] >= 0.0
    p = torch.randint(0, 128, (1, 10))
    ref, _ = amp.decode_ar_multipass(m, p, new_tokens=16, n_loops=4)
    sp, _, _ = amp.decode_self_spec_multipass(m, p, new_tokens=16, n_loops=4, gamma=4)
    assert sp == ref, "Self-speculative decode must remain 100% lossless after KL cooldown!"
    proj = _project_3b_l4({"6": {"tokens_per_verify": 4.2}})
    assert proj["6"]["hydra2d_3b_speedup"] > 2.0
    print(f"PASS! kl={tr['final_kl']:.4f}, 100% lossless, proj_3b_g6={proj['6']['hydra2d_3b_speedup']}x", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", default="/vol/editformer/results_hydrastream_2d_amplify_ckpt/hydra2d_T4_standard.pt")
    ap.add_argument("--ckpt-dir", default="/vol/editformer/results_hydrastream_2d_kl_cooldown_ckpt")
    ap.add_argument("--out", default="benchmarks/editformer/results_hydrastream_2d_kl_cooldown.json")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr-start", type=float, default=1.5e-4)
    ap.add_argument("--lr-end", type=float, default=1.5e-5)
    ap.add_argument("--n-prompts", type=int, default=24)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu-unit-test", action="store_true")
    a = ap.parse_args()

    if a.cpu_unit_test:
        _run_cpu_unit_test()
        return

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    steps = 15 if a.smoke else a.steps
    n_prompts = 4 if a.smoke else a.n_prompts
    new_tokens = 32 if a.smoke else a.new_tokens
    gammas = [4, 6] if a.smoke else [4, 6, 8]

    ckpt_dir = Path(a.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    base_ckpt = Path(a.base_ckpt)
    assert base_ckpt.exists(), f"Missing converged base checkpoint: {base_ckpt}"

    t0 = time.perf_counter()
    print("=== Loading WikiText-103 (exact same split as amplify run) ===", flush=True)
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:12%]")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    tr_ids: list[int] = []
    for row in ds_tr:
        txt = row["text"].strip()
        if len(txt) > 20:
            tr_ids.extend(tok.encode(txt))
            tr_ids.append(tok.eos_token_id)
        if len(tr_ids) >= (200_000 if a.smoke else 4_500_000):
            break
    va_ids: list[int] = []
    for row in ds_va:
        txt = row["text"].strip()
        if len(txt) > 20:
            va_ids.extend(tok.encode(txt))
            va_ids.append(tok.eos_token_id)
    train_tokens = torch.tensor(tr_ids, dtype=torch.long)
    val_tokens = torch.tensor(va_ids, dtype=torch.long)
    n_val_chunks = min(64 if not a.smoke else 8, (len(val_tokens) - 1) // (a.seq_len + 1))
    val_chunks = torch.stack([val_tokens[i * (a.seq_len + 1) : (i + 1) * (a.seq_len + 1)] for i in range(n_val_chunks)])
    prompt_len = 64
    prompt_stride = prompt_len + new_tokens
    prompts = torch.stack([val_tokens[i * prompt_stride : i * prompt_stride + prompt_len] for i in range(n_prompts)])

    sd = torch.load(base_ckpt, map_location=dev)
    max_len_ckpt = int(sd["pos_emb.weight"].shape[0])
    d_ff_ckpt = int(sd["layers.0.mlp.down_core.weight"].shape[1]) * 2
    base_model = amp.HydraStream2DMultiPassLM(
        vocab_size=tok.vocab_size, d_model=512, n_layers=4, n_heads=8, d_ff=d_ff_ckpt,
        max_len=max_len_ckpt, mlp_kind="parallel", max_loops=4,
    ).to(dev)
    base_model.load_state_dict(sd)
    base_model.eval()
    print(f"Loaded converged checkpoint: {base_ckpt} (d_ff={d_ff_ckpt}, max_len={max_len_ckpt})", flush=True)

    arms_cfg = [
        ("standard_baseline", None),
        ("cooldown_no_kl", 0.0),
        ("cooldown_kl_035", 0.35),
        ("cooldown_kl_070", 0.70),
    ]

    results: dict[str, Any] = {}
    for arm_name, lam_kl in arms_cfg:
        print(f"\n=== Arm: {arm_name} (lambda_kl={lam_kl}) ===", flush=True)
        m = copy.deepcopy(base_model).to(dev)
        tr_stats: dict[str, Any] = {"steps": 0, "lambda_kl": 0.0, "train_s": 0.0}
        if lam_kl is not None:
            w_path = ckpt_dir / f"{arm_name}.pt"
            if w_path.exists():
                m.load_state_dict(torch.load(w_path, map_location=dev))
                tr_stats = {"steps": steps, "lambda_kl": lam_kl, "loaded_from_ckpt": True}
                print(f"  [{arm_name}] loaded checkpoint {w_path}", flush=True)
            else:
                tr_stats = _cooldown_train(
                    m, train_tokens, steps=steps, bs=a.bs, seq_len=a.seq_len,
                    lr_start=a.lr_start, lr_end=a.lr_end, lambda_kl=lam_kl,
                    dev=dev, seed=777, tag=arm_name,
                )
                tr_stats["steps"] = steps
                tr_stats["lambda_kl"] = lam_kl
                torch.save(m.state_dict(), w_path)

        m.eval()
        val_ppl = amp._eval_val_ppl_t4(m, val_chunks, dev)
        print(f"  [{arm_name}] Val PPL 100%={val_ppl['100']} | 50%={val_ppl['50']}", flush=True)
        bench = amp._bench_multipass(m, prompts, new_tokens=new_tokens, n_loops=4, gammas=gammas, dev=dev, tag=arm_name)
        proj_3b = _project_3b_l4(bench["gammas"])
        results[arm_name] = {
            "train": tr_stats,
            "val_ppl": val_ppl,
            "bench_42m": bench,
            "projected_3b_l4": proj_3b,
        }
        del m
        if dev == "cuda":
            torch.cuda.empty_cache()

    out_obj = {
        "meta": {
            "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
            "base_ckpt": str(base_ckpt),
            "cooldown_steps": steps,
            "lr_start": a.lr_start,
            "lr_end": a.lr_end,
            "n_prompts": n_prompts,
            "new_tokens": new_tokens,
            "hw_3b_l4_ref": HW_3B_L4,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "arms": results,
    }
    hs2d._atomic_json(Path(a.out), out_obj)
    print(f"\nSaved results to {a.out} (elapsed={out_obj['meta']['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
