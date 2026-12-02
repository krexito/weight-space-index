"""Multi-GPU DDP v2: `HydraStream-2D` vs `HydraStream-2D-Swarm` with Depth Curriculum + Time-Aware Cooldown.

Drop-in upgrade over `scripts/train_hydrastream_2d_vs_swarm_ddp.py` incorporating all findings from
2026-12-02 (`Depth Curriculum` + `Swarm Curriculum` + `Cooldown-Only Top-64 KL`):

  1. **Single-pass main pre-training (`mode_k=2` only) instead of 2-way elastic every step:**
     Cuts main-stage FLOPs in HALF (`~2.0x` more tokens in the same `48 min` wall-clock budget!).
  2. **Time-Budget-Aware 1D Depth Curriculum + Guaranteed Cooldown (`progress = max(step/steps, elapsed/max_sec)`):**
     - `0%  -> 35%`: **`T=1`, `mode_k=2`** (~`2x` faster than `T=2`, builds clean representations & sharp routing)
     - `35% -> 85%`: **`T=2`, `mode_k=2`** (full loop depth at max throughput)
     - `85% -> 100%`: **Guaranteed Cosine LR Cooldown (`lr -> 0.1*lr`) + Elastic `ks=(2, 1, 0)` + Top-64 Draft-Alignment KL (`k=2 T=2 -> k=0 T=1`, `lambda_kl=0.70`)**
     Fixes the v1 bug where hitting `--max-minutes-per-arm 48` at step 2,768/25,000 stopped with LR still at max `6e-4` and zero cooldown!
  3. **Supports `--grad-accum`**, `torch.compile` (enabled by default, safe fallback), and fused `AdamW`.
  4. **100% compatible** with existing `--work-dir` tokenized corpus (`tokens_train.bin`, `val_domains/*.bin`),
     DDP (`torchrun --nproc_per_node=4`), and evaluation JSON schema.

Usage:
  python scripts/train_hydrastream_2d_vs_swarm_ddp_v2.py --cpu-unit-test
  torchrun --nproc_per_node=4 scripts/train_hydrastream_2d_vs_swarm_ddp_v2.py \
    --work-dir /path/to/work_full --out-dir /path/to/run_v2 \
    --max-minutes-per-arm 48.0 --micro-bs 24 --grad-accum 2 --seq-len 512 \
    --d-model 768 --n-layers 8 --n-heads 12 --d-ff 3072 --n-agents 4 --lr 6e-4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import train_hydrastream_2d_vs_swarm_ddp as v1  # noqa: E402


def _schedule_v2(progress: float, *, warmup_frac: float = 0.03, t1_end: float = 0.35, cd_start: float = 0.85, base_lr: float = 6e-4) -> tuple[str, int, tuple[int, ...], float]:
    """Return `(phase, n_loops, ks_tuple, cur_lr)` from normalized progress in `[0, 1]`."""
    p = max(0.0, min(1.0, float(progress)))
    if p < warmup_frac:
        lr = base_lr * ((p + 1e-6) / max(warmup_frac, 1e-6))
    elif p < cd_start:
        lr = base_lr
    else:
        cd_p = (p - cd_start) / max(1.0 - cd_start, 1e-6)
        lr = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, cd_p))))

    if p < t1_end:
        return ("stage1_T1", 1, (2,), lr)
    if p < cd_start:
        return ("stage2_T2", 2, (2,), lr)
    return ("cooldown_kl", 2, (2, 1, 0), lr)


def train_arm_ddp_v2(
    arch: str,
    meta: dict[str, Any],
    *,
    steps: int,
    max_minutes: float,
    micro_bs: int,
    grad_accum: int,
    seq_len: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    d_ff: int,
    n_agents: int,
    lr: float,
    lambda_kl: float,
    use_compile: bool,
    rank: int,
    world_size: int,
    local_rank: int,
    out_dir: Path,
    smoke: bool,
    init_ckpt: str = "",
    save_every_min: float = 10.0,
) -> dict[str, Any] | None:
    dev = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42 + rank)
    np.random.seed(42 + rank)

    raw_model = v1.HydraStream2DModel(
        vocab_size=50257, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
        d_ff=d_ff, max_len=seq_len + 16, arch=arch, n_agents=n_agents, max_loops=2,
    ).to(dev)
    n_params = sum(p.numel() for p in raw_model.parameters())

    full_ckpt_path = out_dir / f"ckpt_{arch}_full.pt"
    loaded_opt_state = None
    start_step = 0
    tokens_done = 0
    phase_steps = {"stage1_T1": 0, "stage2_T2": 0, "cooldown_kl": 0}
    resumed_from = ""

    if full_ckpt_path.exists():
        ck = torch.load(full_ckpt_path, map_location=dev)
        raw_model.load_state_dict(ck["model"])
        loaded_opt_state = ck.get("optimizer")
        start_step = int(ck.get("step", 0))
        tokens_done = int(ck.get("tokens_done", 0))
        phase_steps = dict(ck.get("phase_steps", phase_steps))
        resumed_from = str(full_ckpt_path)
        if rank == 0:
            print(f"  [{arch:5s}] Resumed FULL checkpoint (model+optimizer) from {full_ckpt_path} at step {start_step} ({tokens_done/1e6:.1f}M tok)", flush=True)
    elif init_ckpt and Path(init_ckpt).exists():
        ck = torch.load(init_ckpt, map_location=dev)
        raw_model.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck)
        loaded_opt_state = ck.get("optimizer") if isinstance(ck, dict) else None
        resumed_from = str(init_ckpt)
        if rank == 0:
            kind = "model+optimizer" if loaded_opt_state is not None else "weights-only (fresh AdamW + warmup)"
            print(f"  [{arch:5s}] Warm-started ({kind}) from {init_ckpt}", flush=True)

    model: nn.Module = raw_model
    if use_compile and dev.type == "cuda":
        try:
            model = torch.compile(model)
        except Exception as exc:
            if rank == 0:
                print(f"  [{arch}] torch.compile fallback ({exc})", flush=True)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95), fused=(dev.type == "cuda"))
    if loaded_opt_state is not None:
        opt.load_state_dict(loaded_opt_state)
    train_data = np.memmap(meta["train_bin"], dtype=np.uint16, mode="r")
    max_start = len(train_data) - seq_len - 2

    t0 = time.perf_counter()
    last_save_t = t0
    max_sec = max_minutes * 60.0
    losses: list[float] = []
    kl_vals: list[float] = []
    step = start_step
    last_phase = ""

    def _save_full_ckpt(cur_step: int) -> None:
        if rank != 0:
            return
        tmp = full_ckpt_path.with_suffix(".pt.tmp")
        torch.save({
            "model": raw_model.state_dict(),
            "optimizer": opt.state_dict(),
            "step": cur_step,
            "tokens_done": tokens_done,
            "phase_steps": phase_steps,
            "arch": arch,
        }, tmp)
        os.replace(tmp, full_ckpt_path)

    for step in range(start_step + 1, steps + 1):
        # Synchronized progress across all DDP ranks (guaranteed cooldown inside max_minutes!)
        elapsed = time.perf_counter() - t0
        prog_local = max(float(step - 1) / float(max(1, steps)), elapsed / max(max_sec, 1e-6))
        prog_t = torch.tensor([prog_local, 1.0 if elapsed >= max_sec else 0.0], device=dev)
        if world_size > 1:
            dist.broadcast(prog_t, src=0)
        progress = float(prog_t[0].item())
        stop_now = int(prog_t[1].item()) == 1
        if stop_now and step > start_step + 1:
            if rank == 0:
                print(f"  [{arch:5s}] Hit {max_minutes:.1f}m budget at step {step-1} ({tokens_done/1e6:.1f}M tok). Stopping cleanly.", flush=True)
            step -= 1
            break

        phase, n_loops, ks, cur_lr = _schedule_v2(progress, base_lr=lr)
        # If warm-starting from weights-only (no optimizer state), start directly in T=2 with short warmup
        if resumed_from and loaded_opt_state is None and phase == "stage1_T1":
            phase, n_loops, ks = "stage2_T2", 2, (2,)
        phase_steps[phase] += 1
        if rank == 0 and phase != last_phase:
            print(f"  [{arch:5s}] >>> Entering {phase} at step {step} (prog={progress*100:.1f}%, T={n_loops}, ks={ks}, lr={cur_lr:.2e})", flush=True)
            last_phase = phase

        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        inner_mod = model.module if isinstance(model, DDP) else model
        in_cooldown = (phase == "cooldown_kl")

        for ga in range(grad_accum):
            starts = np.random.randint(0, max_start, size=(micro_bs,))
            batch = torch.stack([torch.from_numpy(train_data[s : s + seq_len + 1].astype(np.int64)) for s in starts]).to(dev, non_blocking=True)
            x, y = batch[:, :-1], batch[:, 1:]

            top_idx: torch.Tensor | None = None
            top_probs: torch.Tensor | None = None

            for mk in ks:
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    outs, aux = inner_mod.forward_all_loops(x, mode_k=mk, n_loops=n_loops)
                    ce = sum(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1)) for lg in outs) / float(len(outs) * len(ks))
                    loss = ce + ((0.01 / float(len(ks))) * aux if mk > 0 else 0.0)

                    # Top-64 Draft-Alignment KL during Cooldown (`k=2 T=2 -> k=0 T=1`, ~1 MB VRAM!)
                    if in_cooldown and lambda_kl > 0.0 and mk == 2:
                        with torch.no_grad():
                            tv, ti = outs[-1].detach().topk(64, dim=-1)
                            top_probs = F.softmax(tv.float(), dim=-1)
                            top_idx = ti
                    if in_cooldown and lambda_kl > 0.0 and mk == 0 and top_idx is not None and top_probs is not None:
                        d_top = torch.gather(outs[0], dim=-1, index=top_idx).float()
                        kl = (top_probs * (top_probs.clamp_min(1e-8).log() - F.log_softmax(d_top, dim=-1))).sum(dim=-1).mean()
                        kl_vals.append(float(kl.item()))
                        loss = loss + float(lambda_kl) * kl
                        top_idx, top_probs = None, None

                    loss = loss / float(grad_accum)
                loss.backward()
                step_ce += float(ce.item()) / float(grad_accum)
                del outs, loss

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(step_ce)
        tokens_done += micro_bs * grad_accum * seq_len * world_size

        now = time.perf_counter()
        if rank == 0 and (step % max(1, min(200, steps // 10)) == 0 or step == start_step + 1 or step == steps):
            el = now - t0
            tps = tokens_done / max(el, 1e-6)
            kl_str = f" kl={np.mean(kl_vals[-20:]):.4f}" if kl_vals else ""
            print(
                f"  [{arch:5s}] step {step:5d} ({phase:11s}) ce={np.mean(losses[-50:]):.4f}{kl_str} "
                f"lr={cur_lr:.2e} tok={tokens_done/1e6:.1f}M ({tps/1e3:.0f}k tok/s, {el/60:.1f}m)",
                flush=True,
            )
            v1._atomic_json(out_dir / f"progress_{arch}.json", {
                "arch": arch, "step": step, "phase": phase, "progress": round(progress, 4),
                "ce": round(float(np.mean(losses[-50:])), 4), "lr": cur_lr,
                "tokens_done": tokens_done, "elapsed_s": round(el, 1),
            })
        if (now - last_save_t) >= save_every_min * 60.0:
            _save_full_ckpt(step)
            last_save_t = now

    if world_size > 1:
        dist.barrier()

    if rank == 0:
        _save_full_ckpt(step)
        ckpt_path = out_dir / f"hydrastream_2d_{arch}_v2.pt"
        torch.save(raw_model.state_dict(), ckpt_path)
        ev = v1.eval_multidomain_and_benchmarks(raw_model, meta["val_paths"], seq_len=seq_len, dev=dev, smoke=smoke)
        return {
            "arch": arch,
            "recipe": "v2_depth_curriculum_plus_top64_kl_cooldown",
            "resumed_from": resumed_from,
            "total_params": n_params,
            "steps_completed": step,
            "phase_steps": phase_steps,
            "tokens_seen": tokens_done,
            "train_s": round(time.perf_counter() - t0, 1),
            "tok_s": round(tokens_done / max(time.perf_counter() - t0, 1e-6), 1),
            "final_ce": round(float(np.mean(losses[-50:])), 4),
            "final_kl": round(float(np.mean(kl_vals[-20:])), 4) if kl_vals else 0.0,
            "ckpt": str(ckpt_path),
            "full_ckpt": str(full_ckpt_path),
            "eval": ev,
        }
    return None


def _run_cpu_unit_test() -> None:
    print("Running CPU unit test for train_hydrastream_2d_vs_swarm_ddp_v2...", flush=True)
    # 1. Verify 3-phase schedule & cosine LR decay
    p1, t1, ks1, lr1 = _schedule_v2(0.10, base_lr=6e-4)
    p2, t2, ks2, lr2 = _schedule_v2(0.50, base_lr=6e-4)
    p3, t3, ks3, lr3 = _schedule_v2(0.95, base_lr=6e-4)
    assert (p1, t1, ks1) == ("stage1_T1", 1, (2,))
    assert (p2, t2, ks2) == ("stage2_T2", 2, (2,))
    assert (p3, t3, ks3) == ("cooldown_kl", 2, (2, 1, 0))
    assert lr3 < lr2 * 0.5, f"Cooldown LR must decay! got {lr3} vs {lr2}"

    # 2. Verify forward/backward + Top-64 KL cooldown + core_slice_max_diff == 0.0 on tiny Swarm
    torch.manual_seed(0)
    m = v1.HydraStream2DModel(
        vocab_size=128, d_model=64, n_layers=2, n_heads=4, d_ff=192, max_len=48, arch="swarm", n_agents=4, max_loops=2
    )
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))
    outs2, aux2 = m.forward_all_loops(x, mode_k=2, n_loops=2)
    tv, ti = outs2[-1].detach().topk(16, dim=-1)
    tp = F.softmax(tv.float(), dim=-1)
    outs0, _ = m.forward_all_loops(x, mode_k=0, n_loops=2)
    kl = (tp * (tp.clamp_min(1e-8).log() - F.log_softmax(torch.gather(outs0[0], -1, ti).float(), dim=-1))).sum(-1).mean()
    loss = F.cross_entropy(outs2[-1].reshape(-1, 128), y.reshape(-1)) + 0.01 * aux2 + 0.70 * kl
    loss.backward()

    h0 = m.tok_emb(x) + m.pos_emb(torch.arange(16))[None, :, :] + m.loop_emb[0]
    ha, _ = m.layers[0](h0, None, mode_k=0)
    hb, _ = m.layers[0](h0, None, mode_k=2)
    assert float((ha - hb).abs().max().item()) == 0.0
    print(f"PASS! 3-phase schedule verified, kl={kl.item():.4f}, core_slice_max_diff=0.0", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="./work_4xa100")
    ap.add_argument("--out-dir", default="./outputs_v2")
    ap.add_argument("--target-tokens", type=int, default=600_000_000)
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--max-minutes-per-arm", type=float, default=48.0)
    ap.add_argument("--micro-bs", type=int, default=24)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--d-model", type=int, default=768)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--n-heads", type=int, default=12)
    ap.add_argument("--d-ff", type=int, default=3072)
    ap.add_argument("--n-agents", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--lambda-kl", type=float, default=0.70)
    ap.add_argument("--init-dense-ckpt", default="")
    ap.add_argument("--init-swarm-ckpt", default="")
    ap.add_argument("--save-every-min", type=float, default=10.0)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu-unit-test", action="store_true")
    a = ap.parse_args()

    if a.cpu_unit_test:
        _run_cpu_unit_test()
        return

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")

    work_dir = Path(a.work_dir)
    out_dir = Path(a.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_toks = 500_000 if a.smoke else a.target_tokens
    steps = 30 if a.smoke else a.steps
    max_min = 3.0 if a.smoke else a.max_minutes_per_arm

    if rank == 0:
        meta = v1.prepare_multidomain_corpus(work_dir, target_toks, smoke=a.smoke)
    if world_size > 1:
        dist.barrier()
    meta = json.loads((work_dir / "corpus_meta.json").read_text(encoding="utf-8"))

    res_dense = train_arm_ddp_v2(
        "dense", meta, steps=steps, max_minutes=max_min, micro_bs=a.micro_bs, grad_accum=a.grad_accum,
        seq_len=a.seq_len, d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads, d_ff=a.d_ff,
        n_agents=a.n_agents, lr=a.lr, lambda_kl=a.lambda_kl, use_compile=(not a.no_compile),
        rank=rank, world_size=world_size, local_rank=local_rank, out_dir=out_dir, smoke=a.smoke,
        init_ckpt=a.init_dense_ckpt, save_every_min=a.save_every_min,
    )
    if rank == 0:
        v1._atomic_json(out_dir / "results_hydrastream_2d_vs_swarm_4xa100_v2.json", {"dense": res_dense, "status": "dense_done"})

    res_swarm = train_arm_ddp_v2(
        "swarm", meta, steps=steps, max_minutes=max_min, micro_bs=a.micro_bs, grad_accum=a.grad_accum,
        seq_len=a.seq_len, d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads, d_ff=a.d_ff,
        n_agents=a.n_agents, lr=a.lr, lambda_kl=a.lambda_kl, use_compile=(not a.no_compile),
        rank=rank, world_size=world_size, local_rank=local_rank, out_dir=out_dir, smoke=a.smoke,
        init_ckpt=a.init_swarm_ckpt, save_every_min=a.save_every_min,
    )

    if rank == 0:
        final = {"world_size": world_size, "corpus": meta, "dense": res_dense, "swarm": res_swarm, "status": "completed"}
        out_p = v1._atomic_json(out_dir / "results_hydrastream_2d_vs_swarm_4xa100_v2.json", final)
        print(f"\n=== ALL DONE -> {out_p} ===", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
