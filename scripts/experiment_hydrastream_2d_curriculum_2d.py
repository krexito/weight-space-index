"""2D Curriculum (`50% T=1 -> 100% T=2 -> 100% T=4`) From-Scratch Pre-Training on HydraStream-2D (42.65M).

Tests growing BOTH Width (`50% -> 100%` via zero-init `down_side`) AND Depth (`T=1 -> T=2 -> T=4`)
during from-scratch pre-training on WikiText-103 (identical seed=1234, identical 16M fresh token
stream, identical Cooldown Top-64 KL as `experiment_hydrastream_2d_depth_curriculum.py`):

  1. `curriculum_2d_tok`  : 1,000 steps (8.19M tokens)
       - Steps   1..350 (35%): 50% width, T=1  (core MLP only, 1 loop)
       - Steps 351..700 (35%): 100% width, T=2 (opens parallel z bus, 2 loops — 0 loss spike!)
       - Steps 701..1000(30%): 100% width, T=4 (full 2D capacity, 4 loops)
  2. `curriculum_2d_flop` : 1,900 steps (15.56M fresh tokens, ~same GPU time as `flat_T4` 374s)
       - Same 35% / 35% / 30% schedule on 2D (`50% T=1 -> 100% T=2 -> 100% T=4`).
  3. VRAM-to-Speed Micro-Bench: measures real peak VRAM & `tok/s` across `bs={32, 64, 96}` for
     `50% T=1`, `100% T=2`, and `100% T=4` to quantify the extra speedup from free VRAM.

Usage:
  python scripts/experiment_hydrastream_2d_curriculum_2d.py --cpu-unit-test
  modal run cloud/modal_hydrastream_2d_curriculum_2d.py::run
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
import experiment_hydrastream_2d_kl_cooldown as cd  # noqa: E402
import experiment_hydrastream_2d_selfspec as hs2d  # noqa: E402


def _schedule_2d(step: int, total_steps: int) -> tuple[int, int]:
    """Return `(width_pct, n_loops)` for a given 1-based step."""
    frac = float(step - 1) / float(max(1, total_steps))
    if frac < 0.35:
        return (50, 1)
    if frac < 0.70:
        return (100, 2)
    return (100, 4)


def _train_curriculum_2d(
    model: amp.HydraStream2DMultiPassLM,
    train_tokens: torch.Tensor,
    *,
    steps: int,
    bs: int,
    seq_len: int,
    lr: float,
    dev: str,
    seed: int,
    tag: str,
) -> dict[str, Any]:
    """Pre-train with 2D Curriculum (`50% T=1 -> 100% T=2 -> 100% T=4`)."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    warmup = max(1, steps // 20)

    def _lr_fn(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
    max_start = len(train_tokens) - seq_len - 2
    use_amp = dev == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16

    model.train()
    losses: list[float] = []
    stage_counts: dict[str, int] = {"50_T1": 0, "100_T2": 0, "100_T4": 0}
    total_loop_steps = 0

    if use_amp:
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    stride = bs * seq_len
    n_avail = (len(train_tokens) - seq_len - 1) // seq_len
    perm = torch.randperm(max(1, n_avail))
    cursor = 0

    for step in range(1, steps + 1):
        width_pct, n_loops = _schedule_2d(step, steps)
        stage_counts[f"{width_pct}_T{n_loops}"] += 1
        total_loop_steps += n_loops

        if cursor + bs <= len(perm):
            idx = perm[cursor : cursor + bs] * seq_len
            cursor += bs
        else:
            idx = torch.randint(0, max_start, (bs,))
        batch = torch.stack([train_tokens[int(s) : int(s) + seq_len + 1] for s in idx]).to(dev, non_blocking=True)
        x, y = batch[:, :-1], batch[:, 1:]

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev, dtype=amp_dtype, enabled=use_amp):
            loop_logits = model.forward_all_loops(x, width_pct=width_pct, n_loops=n_loops)
            loss = sum(
                F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
                for lg in loop_logits
            ) / float(len(loop_logits))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))
        del loop_logits, loss

        if step % max(steps // 5, 1) == 0 or step == steps:
            if use_amp:
                torch.cuda.synchronize()
            el = time.perf_counter() - t0
            tok_s = (step * stride) / max(el, 1e-6)
            print(
                f"  [{tag:18s}] step {step:4d}/{steps} {width_pct:3d}% T={n_loops} "
                f"loss={np.mean(losses[-25:]):.4f} tok/s={tok_s:,.0f} ({el:.1f}s)",
                flush=True,
            )

    if use_amp:
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    model.eval()
    tokens_seen = steps * bs * seq_len
    return {
        "mode": "curriculum_2d",
        "steps": steps,
        "tokens_seen": tokens_seen,
        "total_loop_steps": total_loop_steps,
        "stage_steps": stage_counts,
        "train_s": round(train_s, 2),
        "tok_s": round(tokens_seen / max(train_s, 1e-6), 1),
        "final_loss": round(float(np.mean(losses[-25:])), 4),
    }


def _bench_vram_scaling(
    model: amp.HydraStream2DMultiPassLM,
    dev: str,
    seq_len: int = 256,
    vocab_size: int = 50257,
) -> dict[str, Any]:
    """Measure peak VRAM & `tok/s` across batch sizes for each 2D Curriculum stage."""
    if dev != "cuda":
        return {}
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    out: dict[str, Any] = {}
    configs = [
        ("50_T1", 50, 1, [32, 64, 96]),
        ("100_T2", 100, 2, [32, 64, 96]),
        ("100_T4", 100, 4, [32, 64]),
    ]
    for label, w, t, bs_list in configs:
        out[label] = {}
        for bs in bs_list:
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                x = torch.randint(0, vocab_size, (bs, seq_len), device=dev)
                y = torch.randint(0, vocab_size, (bs, seq_len), device=dev)
                # Warmup 2 steps
                for _ in range(2):
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        lgs = model.forward_all_loops(x, width_pct=w, n_loops=t)
                        loss = sum(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1)) for lg in lgs) / len(lgs)
                    loss.backward()
                    opt.step()
                    del lgs, loss
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                n_it = 10
                for _ in range(n_it):
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        lgs = model.forward_all_loops(x, width_pct=w, n_loops=t)
                        loss = sum(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1)) for lg in lgs) / len(lgs)
                    loss.backward()
                    opt.step()
                    del lgs, loss
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                tok_s = (n_it * bs * seq_len) / max(dt, 1e-6)
                out[label][f"bs{bs}"] = {"tok_s": round(tok_s, 1), "peak_vram_gb": round(peak_gb, 2)}
                print(f"  [VRAM-Bench {label:6s} bs={bs:2d}] {tok_s:8,.0f} tok/s | peak={peak_gb:.2f} GB", flush=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                out[label][f"bs{bs}"] = {"oom": True}
                print(f"  [VRAM-Bench {label:6s} bs={bs:2d}] OOM", flush=True)
    model.eval()
    return out


def _run_cpu_unit_test() -> None:
    print("Running CPU unit test for HydraStream-2D 2D Curriculum...", flush=True)
    torch.manual_seed(0)
    m = amp.HydraStream2DMultiPassLM(
        vocab_size=128, d_model=64, n_layers=2, n_heads=4, d_ff=192, max_len=64, max_loops=4
    )
    # Verify exact zero-drift continuity between 50% and 100% at init (down_side == 0)
    x_chk = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        l50 = m.forward_all_loops(x_chk, width_pct=50, n_loops=1)[0]
        l100 = m.forward_all_loops(x_chk, width_pct=100, n_loops=1)[0]
    assert torch.allclose(l50, l100, atol=1e-6), "50% -> 100% transition must have 0.0 discontinuity at init!"

    tokens = torch.randint(0, 128, (4096,))
    tr = _train_curriculum_2d(m, tokens, steps=10, bs=4, seq_len=32, lr=6e-4, dev="cpu", seed=42, tag="cur2d")
    assert tr["stage_steps"]["50_T1"] > 0 and tr["stage_steps"]["100_T2"] > 0 and tr["stage_steps"]["100_T4"] > 0

    cd_tr = cd._cooldown_train(
        m, tokens, steps=2, bs=4, seq_len=32, lr_start=1.5e-4, lr_end=1.5e-5, lambda_kl=0.70, dev="cpu", seed=7, tag="cd"
    )
    assert cd_tr["final_kl"] >= 0.0
    p = torch.randint(0, 128, (1, 10))
    ref, _ = amp.decode_ar_multipass(m, p, new_tokens=12, n_loops=4)
    sp, _, _ = amp.decode_self_spec_multipass(m, p, new_tokens=12, n_loops=4, gamma=4)
    assert sp == ref, "Self-speculative decode must remain 100% lossless!"
    print(f"PASS! 0.0 transition drift, stages={tr['stage_steps']}, 100% lossless!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="/vol/editformer/results_hydrastream_2d_curriculum_2d_ckpt")
    ap.add_argument("--out", default="benchmarks/editformer/results_hydrastream_2d_curriculum_2d.json")
    ap.add_argument("--base-steps", type=int, default=1000)
    ap.add_argument("--flop-steps", type=int, default=1900)
    ap.add_argument("--cooldown-steps", type=int, default=150)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--n-prompts", type=int, default=24)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu-unit-test", action="store_true")
    a = ap.parse_args()

    if a.cpu_unit_test:
        _run_cpu_unit_test()
        return

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    base_steps = 40 if a.smoke else int(a.base_steps)
    flop_steps = 76 if a.smoke else int(a.flop_steps)
    cd_steps = 10 if a.smoke else int(a.cooldown_steps)
    n_prompts = 4 if a.smoke else int(a.n_prompts)
    new_tokens = 32 if a.smoke else int(a.new_tokens)
    gammas = [4, 6]

    ckpt_dir = Path(a.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print("=== Loading WikiText-103 (exact same 16M fresh train stream as depth-curriculum) ===", flush=True)
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:28%]")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")

    target_train_toks = 400_000 if a.smoke else 16_000_000
    tr_ids: list[int] = []
    for row in ds_tr:
        txt = row["text"].strip()
        if len(txt) > 20:
            tr_ids.extend(tok.encode(txt))
            tr_ids.append(tok.eos_token_id)
        if len(tr_ids) >= target_train_toks:
            break
    va_ids: list[int] = []
    for row in ds_va:
        txt = row["text"].strip()
        if len(txt) > 20:
            va_ids.extend(tok.encode(txt))
            va_ids.append(tok.eos_token_id)

    train_tokens = torch.tensor(tr_ids, dtype=torch.long)
    val_tokens = torch.tensor(va_ids, dtype=torch.long)
    print(f"Loaded {len(train_tokens):,} train tokens, {len(val_tokens):,} val tokens.", flush=True)

    n_val_chunks = min(64 if not a.smoke else 8, (len(val_tokens) - 1) // (a.seq_len + 1))
    val_chunks = torch.stack([val_tokens[i * (a.seq_len + 1) : (i + 1) * (a.seq_len + 1)] for i in range(n_val_chunks)])
    prompt_len = 64
    prompt_stride = prompt_len + new_tokens
    prompts = torch.stack([val_tokens[i * prompt_stride : i * prompt_stride + prompt_len] for i in range(n_prompts)])

    # Exact same random initialization (seed=1234) as depth-curriculum run!
    torch.manual_seed(1234)
    init_model = amp.HydraStream2DMultiPassLM(
        vocab_size=tok.vocab_size,
        d_model=512,
        n_layers=4,
        n_heads=8,
        d_ff=2048,
        max_len=max(a.seq_len, prompt_len + new_tokens + 16),
        mlp_kind="parallel",
        max_loops=4,
    )
    init_sd = copy.deepcopy(init_model.state_dict())
    total_params = sum(p.numel() for p in init_model.parameters())
    del init_model
    print(f"Model: HydraStream-2D 4L x T=4 ({total_params / 1e6:.2f}M params)", flush=True)

    arms_cfg = [
        ("curriculum_2d_tok", base_steps),
        ("curriculum_2d_flop", flop_steps),
    ]

    results: dict[str, Any] = {}
    for arm_name, steps in arms_cfg:
        print(f"\n=== Arm: {arm_name} (steps={steps}) ===", flush=True)
        m = amp.HydraStream2DMultiPassLM(
            vocab_size=tok.vocab_size,
            d_model=512,
            n_layers=4,
            n_heads=8,
            d_ff=2048,
            max_len=max(a.seq_len, prompt_len + new_tokens + 16),
            mlp_kind="parallel",
            max_loops=4,
        ).to(dev)
        m.load_state_dict(init_sd)

        pre_ckpt = ckpt_dir / f"{arm_name}_pretrain.pt"
        pre_meta_path = ckpt_dir / f"{arm_name}_pretrain.json"
        if pre_ckpt.exists() and pre_meta_path.exists() and not a.smoke:
            m.load_state_dict(torch.load(pre_ckpt, map_location=dev))
            pre_stats = json.loads(pre_meta_path.read_text(encoding="utf-8"))
            print(f"  [{arm_name}] loaded pretrain checkpoint ({pre_stats['train_s']}s)", flush=True)
        else:
            pre_stats = _train_curriculum_2d(
                m, train_tokens, steps=steps, bs=a.bs, seq_len=a.seq_len,
                lr=a.lr, dev=dev, seed=42, tag=arm_name,
            )
            torch.save(m.state_dict(), pre_ckpt)
            hs2d._atomic_json(str(pre_meta_path), pre_stats)

        m.eval()
        pre_ppl = amp._eval_val_ppl_t4(m, val_chunks, dev)
        print(f"  [{arm_name}] Post-Pretrain Val PPL 100%={pre_ppl['100']} | 50%={pre_ppl['50']}", flush=True)

        cd_ckpt = ckpt_dir / f"{arm_name}_cooldown.pt"
        cd_meta_path = ckpt_dir / f"{arm_name}_cooldown.json"
        if cd_ckpt.exists() and cd_meta_path.exists() and not a.smoke:
            m.load_state_dict(torch.load(cd_ckpt, map_location=dev))
            cd_stats = json.loads(cd_meta_path.read_text(encoding="utf-8"))
            print(f"  [{arm_name}] loaded cooldown checkpoint", flush=True)
        else:
            cd_stats = cd._cooldown_train(
                m, train_tokens, steps=cd_steps, bs=a.bs, seq_len=a.seq_len,
                lr_start=1.5e-4, lr_end=1.5e-5, lambda_kl=0.70, dev=dev, seed=777, tag=f"{arm_name}_cd",
            )
            torch.save(m.state_dict(), cd_ckpt)
            hs2d._atomic_json(str(cd_meta_path), cd_stats)

        m.eval()
        cd_ppl = amp._eval_val_ppl_t4(m, val_chunks, dev)
        print(f"  [{arm_name}] Post-Cooldown Val PPL 100%={cd_ppl['100']} | 50%={cd_ppl['50']}", flush=True)

        bench = amp._bench_multipass(m, prompts, new_tokens=new_tokens, n_loops=4, gammas=gammas, dev=dev, tag=arm_name)
        proj_3b = cd._project_3b_l4(bench["gammas"])

        results[arm_name] = {
            "pretrain": pre_stats,
            "val_ppl_pretrain": pre_ppl,
            "cooldown": cd_stats,
            "val_ppl_cooldown": cd_ppl,
            "bench_42m": bench,
            "projected_3b_l4": proj_3b,
            "total_train_s": round(pre_stats["train_s"] + cd_stats["train_s"], 2),
        }
        del m
        if dev == "cuda":
            torch.cuda.empty_cache()

    print("\n=== VRAM-to-Speed Scaling Micro-Benchmark ===", flush=True)
    m_bench = amp.HydraStream2DMultiPassLM(
        vocab_size=tok.vocab_size, d_model=512, n_layers=4, n_heads=8, d_ff=2048,
        max_len=a.seq_len, mlp_kind="parallel", max_loops=4,
    ).to(dev)
    vram_scaling = _bench_vram_scaling(m_bench, dev, seq_len=a.seq_len, vocab_size=tok.vocab_size)
    del m_bench

    out_obj = {
        "meta": {
            "experiment": "hydrastream_2d_curriculum_2d",
            "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
            "total_params": total_params,
            "base_steps": base_steps,
            "flop_steps": flop_steps,
            "cooldown_steps": cd_steps,
            "bs": a.bs,
            "seq_len": a.seq_len,
            "lr": a.lr,
            "train_tokens_pool": len(train_tokens),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "arms": results,
        "vram_scaling": vram_scaling,
    }
    hs2d._atomic_json(a.out, out_obj)
    print(f"\nALL DONE in {out_obj['meta']['elapsed_s']}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
