"""2D Curriculum (`top_k=0 T=1 -> top_k=2 T=2 -> elastic cooldown`) on Native `HydraStream-2D-Swarm`.

Tests whether warming up `core` alone (`top_k=0, T=1`) before opening the 4-agent sparse Swarm
bus (`top_k=2, T=2`, 0.0 transition drift via zero-init `agent_down`) + late 10% elastic cooldown
fixes both the speed (`1,220s`) and quality (`153.06` vs `128.29` dense) gap of native
`HydraStream-2D-Swarm` (`4L x T=2`, `K=4`, iso-FLOPs at `top-2`).

Apples-to-apples on the EXACT same WikiText-103 split (`4.5M` train, `64` val chunks), `2,000`
steps (`16.4M` tokens), `bs=32`, `seq_len=256`, `lr=6e-4`, identical random init (`seed=42`):
  - Reference `dense_100_T2` (`128.29` PPL) & `swarm_flat_3way` (`153.06` PPL, `1,220.1s`)
  - Arm 1 (`swarm_cur_2d`): `top_k=0, T=1` (35%) -> `top_k=2, T=2` (55%) -> elastic `ks=(2,1,0)` (10%)
  - Arm 2 (`swarm_cur_1d`): `top_k=2, T=1` (35%) -> `top_k=2, T=2` (55%) -> elastic `ks=(2,1,0)` (10%)
    (ablation isolating whether delaying the Swarm until `core` warms up beats `top_k=2` from step 1!)

Usage:
  python scripts/experiment_hydrastream_2d_swarm_curriculum.py --cpu-unit-test
  modal run cloud/modal_hydrastream_2d_swarm_curriculum.py::run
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
import experiment_hydrastream_2d_selfspec as hs2d  # noqa: E402
import experiment_hydrastream_2d_swarm_scratch as sw  # noqa: E402


def _schedule_swarm(step: int, total_steps: int, mode: str) -> tuple[tuple[int, ...], int]:
    """Return `(ks_tuple, n_loops)` for 1-based `step`."""
    frac = float(step - 1) / float(max(1, total_steps))
    if frac < 0.35:
        return ((0,), 1) if mode == "cur_2d" else ((2,), 1)
    if frac < 0.90:
        return ((2,), 2)
    # Final 10%: elastic 3D cooldown across top_k in (2, 1, 0) at T=2
    return ((2, 1, 0), 2)


def _train_swarm_curriculum(
    model: sw.HydraStream2DSwarmLM,
    train_tokens: torch.Tensor,
    *,
    steps: int,
    mode: str,
    bs: int,
    seq_len: int,
    lr: float,
    aux_coef: float,
    dev: str,
    seed: int,
    tag: str,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
    warmup = max(1, steps // 20)

    def _lr_fn(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
    use_amp = dev == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    max_start = len(train_tokens) - seq_len - 2

    if use_amp:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.train()
    losses: list[float] = []
    stage_steps = {"stage1": 0, "stage2": 0, "cooldown": 0}
    stride = bs * seq_len

    for step in range(1, steps + 1):
        ks, n_loops = _schedule_swarm(step, steps, mode)
        if len(ks) > 1:
            stage_steps["cooldown"] += 1
        elif n_loops == 1:
            stage_steps["stage1"] += 1
        else:
            stage_steps["stage2"] += 1

        starts = torch.randint(0, max_start, (bs,))
        batch = torch.stack([train_tokens[s : s + seq_len + 1] for s in starts]).to(dev, non_blocking=True)
        x, y = batch[:, :-1], batch[:, 1:]

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for k_val in ks:
            with torch.amp.autocast(device_type=dev, dtype=amp_dtype, enabled=use_amp):
                loop_logits, aux = model.forward_all_loops(x, top_k=k_val, n_loops=n_loops)
                ce = sum(
                    F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
                    for lg in loop_logits
                ) / float(len(loop_logits) * len(ks))
                w_loss = ce + ((aux_coef / float(len(ks))) * aux if k_val > 0 else 0.0)
            w_loss.backward()
            step_loss += float(ce.item())
            del loop_logits, w_loss

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)

        if step % max(steps // 5, 1) == 0 or step == steps:
            if use_amp:
                torch.cuda.synchronize()
            el = time.perf_counter() - t0
            tok_s = (step * stride) / max(el, 1e-6)
            ent = float(np.mean([blk.mlp.last_router_entropy for blk in model.layers])) if ks[0] > 0 else 0.0
            print(
                f"  [{tag:14s}] step {step:4d}/{steps} ks={ks} T={n_loops} "
                f"ce={np.mean(losses[-30:]):.4f} ent={ent:.3f} tok/s={tok_s:,.0f} ({el:.1f}s)",
                flush=True,
            )

    if use_amp:
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    model.eval()
    tokens_seen = steps * bs * seq_len
    return {
        "mode": mode,
        "steps": steps,
        "tokens_seen": tokens_seen,
        "stage_steps": stage_steps,
        "train_s": round(train_s, 2),
        "tok_s": round(tokens_seen / max(train_s, 1e-6), 1),
        "final_loss": round(float(np.mean(losses[-30:])), 4),
        "total_params": sum(p.numel() for p in model.parameters()),
    }


def _run_cpu_unit_test() -> None:
    print("Running CPU unit test for HydraStream-2D-Swarm 2D Curriculum...", flush=True)
    torch.manual_seed(0)
    m0 = sw.HydraStream2DSwarmLM(
        vocab_size=128, d_model=64, n_layers=2, n_heads=4, d_ff=192, max_len=64, n_agents=4, max_loops=2
    )
    # Check exact 0.0 discontinuity when opening top_k=0 -> top_k=2 (agent_down == 0)
    x_chk = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        l0, _ = m0.forward_all_loops(x_chk, top_k=0, n_loops=1)
        l2, _ = m0.forward_all_loops(x_chk, top_k=2, n_loops=1)
    assert torch.allclose(l0[0], l2[0], atol=1e-6), "top_k=0 -> top_k=2 transition must have 0.0 drift at init!"

    tokens = torch.randint(0, 128, (2048,))
    tr2 = _train_swarm_curriculum(
        copy.deepcopy(m0), tokens, steps=10, mode="cur_2d", bs=4, seq_len=32, lr=6e-4, aux_coef=0.01, dev="cpu", seed=42, tag="cur_2d"
    )
    tr1 = _train_swarm_curriculum(
        copy.deepcopy(m0), tokens, steps=10, mode="cur_1d", bs=4, seq_len=32, lr=6e-4, aux_coef=0.01, dev="cpu", seed=42, tag="cur_1d"
    )
    assert tr2["stage_steps"]["stage1"] > 0 and tr2["stage_steps"]["stage2"] > 0 and tr2["stage_steps"]["cooldown"] > 0
    assert tr1["stage_steps"] == tr2["stage_steps"]
    print(f"PASS! 0.0 swarm-open drift, stages={tr2['stage_steps']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=2048)
    ap.add_argument("--n-agents", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--aux-coef", type=float, default=0.01)
    ap.add_argument("--dense-ckpt", default="/vol/editformer/results_hydrastream_2d_selfspec_ckpt/hydrastream_2d_s2000.pt")
    ap.add_argument("--ckpt-dir", default="/vol/editformer/results_hydrastream_2d_swarm_curriculum_ckpt")
    ap.add_argument("--out", default="benchmarks/editformer/results_hydrastream_2d_swarm_curriculum.json")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu-unit-test", action="store_true")
    a = ap.parse_args()

    if a.cpu_unit_test:
        _run_cpu_unit_test()
        return

    from datasets import load_dataset
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = Path(a.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    steps = 40 if a.smoke else int(a.steps)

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
    print(f"Tokenized train={len(train_tokens):,}, val_chunks={len(val_chunks)}, steps={steps}", flush=True)

    # Reference dense checkpoint (if available)
    dense_ref: dict[str, Any] = {}
    if not a.smoke and Path(a.dense_ckpt).exists():
        dense_m = hs2d.HydraStream2DLM(
            vocab_size=tok.vocab_size, d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads,
            d_ff=a.d_ff, max_len=max(a.seq_len, 256), mlp_kind="parallel", max_loops=2,
        ).to(dev)
        dense_m.load_state_dict(torch.load(a.dense_ckpt, map_location=dev))
        dense_ref = hs2d._eval_val_ppl(dense_m, val_chunks, dev)
        print(f"[Ref Dense HydraStream-2D] Val PPL: {json.dumps(dense_ref)}", flush=True)
        del dense_m
        torch.cuda.empty_cache()

    # Exact same initial weights for both Swarm arms
    torch.manual_seed(42)
    init_m = sw.HydraStream2DSwarmLM(
        vocab_size=tok.vocab_size, d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads,
        d_ff=a.d_ff, max_len=max(a.seq_len, 256), n_agents=a.n_agents, max_loops=2,
    )
    init_sd = copy.deepcopy(init_m.state_dict())
    del init_m

    arms_out: dict[str, Any] = {}
    for arm_name, mode in [("swarm_cur_2d", "cur_2d"), ("swarm_cur_1d", "cur_1d")]:
        print(f"\n=== Arm: {arm_name} (mode={mode}, steps={steps}) ===", flush=True)
        m = sw.HydraStream2DSwarmLM(
            vocab_size=tok.vocab_size, d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads,
            d_ff=a.d_ff, max_len=max(a.seq_len, 256), n_agents=a.n_agents, max_loops=2,
        ).to(dev)
        m.load_state_dict(init_sd)
        tr_stats = _train_swarm_curriculum(
            m, train_tokens, steps=steps, mode=mode, bs=a.bs, seq_len=a.seq_len,
            lr=a.lr, aux_coef=a.aux_coef, dev=dev, seed=42, tag=arm_name,
        )
        torch.save(m.state_dict(), ckpt_dir / f"{arm_name}_s{steps}.pt")
        ev = sw.eval_swarm_3d_ppl(m, val_chunks, dev)
        print(f"  [{arm_name}] Val PPL 3D: {json.dumps(ev['val_ppl_3d'])}", flush=True)
        print(f"  [{arm_name}] Routing: {json.dumps(ev['top2_routing_stats'])}", flush=True)
        print(f"  [{arm_name}] core_slice_max_diff = {ev['core_slice_max_diff']}", flush=True)
        arms_out[arm_name] = {"train": tr_stats, **ev}
        del m
        if dev == "cuda":
            torch.cuda.empty_cache()

    out = {
        "meta": {
            "experiment": "hydrastream_2d_swarm_curriculum",
            "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
            "steps": steps,
            "tokens_seen": int(steps * a.bs * a.seq_len),
            "n_agents": a.n_agents,
            "ref_swarm_flat_3way": {"top2_T2_ppl": 153.062, "top0_T2_ppl": 159.0174, "train_s": 1220.12},
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "dense_ref_ppl": dense_ref,
        "arms": arms_out,
    }
    sw._atomic_json(a.out, out)
    print(f"\nALL DONE in {out['meta']['elapsed_s']}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
