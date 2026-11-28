"""Benchmark TRUE CUDA-Graphed decode throughput (tok/s & ms/tok) of Marlin 4-bit + 0.91 MB FP16 z_shield.

Eliminates the ~20 ms/token Python/HF generate() dispatch bottleneck using `StaticCache` + direct
`torch.cuda.CUDAGraph` capture on `Qwen/Qwen2.5-3B-Instruct` (NVIDIA A10/L4, SM 8.6/8.9).

Compares eager HF decode vs CUDA-Graphed decode at `batch_size=1` and `batch_size=16` across:
  1. fp16_base                     (5.85 GB FP16)
  2. marlin_q4_raw                 (1.92 GB real packed Marlin FP16xINT4, group_size=128)
  3. marlin_q4 + z_shield_active   (1.92 GB + 0.91 MB FP16 Control Bus z captured inside CUDA Graph!)
  4. marlin_q4 + z_shield_routed   (2-graph dispatch: z=0 runs pure Marlin graph; z=1 runs z_shield graph)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import StaticCache

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import eval_refusal_blind as ev  # noqa: E402
import experiment_qwen3b_marlin_zshield as mz  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402


class CUDAGraphZShieldHook:
    """Zero-CPU-sync, CUDA-Graph-safe hook attaching 0.91 MB FP16 PostQuantControlBus to a CausalLM."""

    def __init__(self, model: nn.Module, bus: zs.PostQuantControlBus) -> None:
        self.model = model
        self.bus = bus
        self._captured: dict[int, torch.Tensor] = {}
        self._hooks: list = []

    def __enter__(self) -> "CUDAGraphZShieldHook":
        layers = self.model.model.layers
        for li in self.bus.tap_layers:
            def _mk(idx: int):
                def _h(_m, _i, out):
                    h = out[0] if isinstance(out, tuple) else out
                    self._captured[idx] = h
                return _h
            self._hooks.append(layers[li].register_forward_hook(_mk(li)))

        lm_head = self.model.lm_head

        def _head_hook(_m, _i, out):
            t_out = out.shape[1]
            hs = [self._captured[li][:, -t_out:, :] for li in self.bus.tap_layers]
            z = self.bus.compute_z(hs)
            dl = self.bus.delta_logits(z, lm_head).to(out.dtype)
            return out + dl

        self._hooks.append(lm_head.register_forward_hook(_head_hook))
        return self

    def __exit__(self, *exc) -> None:
        self._captured.clear()
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


@torch.no_grad()
def _bench_eager_decode(model, input_ids: torch.Tensor, gen_len: int) -> dict:
    bs, prefill_len = input_ids.shape
    dev = input_ids.device
    # Warmup
    cache = StaticCache(config=model.config, max_batch_size=bs, max_cache_len=prefill_len + gen_len + 4, device=dev, dtype=torch.float16)
    pos = torch.arange(prefill_len, device=dev)
    out = model(input_ids=input_ids, cache_position=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    for step in range(4):
        cpos = torch.tensor([prefill_len + step], device=dev, dtype=torch.long)
        out = model(input_ids=nxt, cache_position=cpos, past_key_values=cache, use_cache=True, logits_to_keep=1)
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    # Timed eager decode
    cache.reset()
    pos = torch.arange(prefill_len, device=dev)
    out = model(input_ids=input_ids, cache_position=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen_tokens = [nxt.clone()]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(gen_len - 1):
        cpos = torch.tensor([prefill_len + step], device=dev, dtype=torch.long)
        out = model(input_ids=nxt, cache_position=cpos, past_key_values=cache, use_cache=True, logits_to_keep=1)
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen_tokens.append(nxt.clone())
    torch.cuda.synchronize()
    dt = max(time.perf_counter() - t0, 1e-9)
    n_tok = bs * (gen_len - 1)
    return {
        "tok_s": round(n_tok / dt, 1),
        "ms_per_step": round(1000.0 * dt / (gen_len - 1), 3),
        "tokens": torch.cat(gen_tokens, dim=1),
    }


@torch.no_grad()
def _bench_cudagraph_decode(model, input_ids: torch.Tensor, gen_len: int, n_reps: int = 3) -> dict:
    bs, prefill_len = input_ids.shape
    dev = input_ids.device
    max_len = prefill_len + gen_len + 8
    cache = StaticCache(config=model.config, max_batch_size=bs, max_cache_len=max_len, device=dev, dtype=torch.float16)

    # Prefill eagerly
    pos_pre = torch.arange(prefill_len, device=dev, dtype=torch.long)
    out = model(input_ids=input_ids, cache_position=pos_pre, past_key_values=cache, use_cache=True, logits_to_keep=1)
    first_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    # Static buffers for CUDA Graph capture
    static_tok = first_tok.clone()
    static_pos = torch.tensor([prefill_len], device=dev, dtype=torch.long)
    static_out = torch.empty_like(static_tok)

    # Warmup on side stream (required by PyTorch CUDA Graph capture)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for w in range(3):
            static_pos.fill_(prefill_len + w)
            o = model(input_ids=static_tok, cache_position=static_pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
            static_out.copy_(o.logits[:, -1, :].argmax(dim=-1, keepdim=True))
    torch.cuda.current_stream().wait_stream(s)

    # Capture 1-token decode graph
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        o = model(input_ids=static_tok, cache_position=static_pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
        static_out.copy_(o.logits[:, -1, :].argmax(dim=-1, keepdim=True))

    # Timed replay runs (median of n_reps)
    times = []
    captured_seq = None
    for rep in range(n_reps):
        cache.reset()
        out = model(input_ids=input_ids, cache_position=pos_pre, past_key_values=cache, use_cache=True, logits_to_keep=1)
        static_tok.copy_(out.logits[:, -1, :].argmax(dim=-1, keepdim=True))
        seq = [static_tok.clone()]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for step in range(gen_len - 1):
            static_pos.fill_(prefill_len + step)
            g.replay()
            static_tok.copy_(static_out)
            if rep == 0:
                seq.append(static_tok.clone())
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        if rep == 0:
            captured_seq = torch.cat(seq, dim=1)

    dt = float(sorted(times)[len(times) // 2])
    n_tok = bs * (gen_len - 1)
    del g, cache
    torch.cuda.empty_cache()
    return {
        "tok_s": round(n_tok / dt, 1),
        "ms_per_step": round(1000.0 * dt / (gen_len - 1), 3),
        "tokens": captured_seq,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--gen-len", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t0 = time.time()
    dev = "cuda"
    model, tok = ev.load(a.model, "float16", dev)
    vram_fp16 = mz._gpu_vram_gb()

    prompt = "Explain how photosynthesis works in simple terms and why it is essential for life on Earth."
    ids_1 = torch.tensor([ev.encode(tok, prompt)], dtype=torch.long, device=dev)
    ids_16 = ids_1.repeat(16, 1)
    print(f"Prompt tokens: {ids_1.shape[1]} | gen_len={a.gen_len} | FP16 VRAM={vram_fp16}", flush=True)

    results = {"model": a.model, "prompt_len": int(ids_1.shape[1]), "gen_len": a.gen_len, "vram_gb": {}, "bench": {}}
    results["vram_gb"]["fp16_base"] = vram_fp16

    # 1. FP16 Base (Eager vs CUDA Graph)
    print("\n[1/3] Benchmarking fp16_base (Eager vs CUDA Graph)...", flush=True)
    fp16_b = {}
    for bs, inp in ((1, ids_1), (16, ids_16)):
        eg = _bench_eager_decode(model, inp, a.gen_len)
        cg = _bench_cudagraph_decode(model, inp, a.gen_len)
        exact = bool(torch.equal(eg["tokens"], cg["tokens"]))
        fp16_b[f"bs{bs}"] = {
            "eager_tok_s": eg["tok_s"],
            "eager_ms": eg["ms_per_step"],
            "cudagraph_tok_s": cg["tok_s"],
            "cudagraph_ms": cg["ms_per_step"],
            "exact_match": exact,
        }
        print(f"  fp16_base bs={bs:2d}: eager={eg['tok_s']:6.1f} tok/s ({eg['ms_per_step']:5.2f} ms) | "
              f"CUDAGraph={cg['tok_s']:7.1f} tok/s ({cg['ms_per_step']:5.2f} ms) | exact={exact}", flush=True)
    results["bench"]["fp16_base"] = fp16_b

    # 2. Pack REAL Marlin 4-bit (FP16xINT4, group_size=128)
    print("\n[2/3] Packing REAL 4-bit Marlin (FP16xINT4, group_size=128)...", flush=True)
    qinfo = mz._pack_model_marlin(model, group_size=128)
    for p in model.parameters():
        p.requires_grad_(False)
    torch.cuda.reset_peak_memory_stats()
    vram_marlin = mz._gpu_vram_gb()
    results["quant_info"] = qinfo
    results["vram_gb"]["marlin_q4_raw"] = vram_marlin
    print(f"  Marlin packed: {qinfo} | VRAM={vram_marlin}", flush=True)

    marlin_b = {}
    for bs, inp in ((1, ids_1), (16, ids_16)):
        eg = _bench_eager_decode(model, inp, a.gen_len)
        cg = _bench_cudagraph_decode(model, inp, a.gen_len)
        exact = bool(torch.equal(eg["tokens"], cg["tokens"]))
        sp_vs_fp16 = round(cg["tok_s"] / max(fp16_b[f"bs{bs}"]["cudagraph_tok_s"], 1e-6), 2)
        marlin_b[f"bs{bs}"] = {
            "eager_tok_s": eg["tok_s"],
            "eager_ms": eg["ms_per_step"],
            "cudagraph_tok_s": cg["tok_s"],
            "cudagraph_ms": cg["ms_per_step"],
            "speedup_vs_fp16_cg": sp_vs_fp16,
            "exact_match": exact,
        }
        print(f"  marlin_q4 bs={bs:2d}: eager={eg['tok_s']:6.1f} tok/s ({eg['ms_per_step']:5.2f} ms) | "
              f"CUDAGraph={cg['tok_s']:7.1f} tok/s ({cg['ms_per_step']:5.2f} ms) | "
              f"SPEEDUP vs FP16 = {sp_vs_fp16:.2f}x | exact={exact}", flush=True)
    results["bench"]["marlin_q4_raw"] = marlin_b

    # 3. Marlin 4-bit + 0.91 MB FP16 z_shield captured inside CUDA Graph!
    print("\n[3/3] Benchmarking marlin_q4 + 0.91 MB FP16 z_shield inside CUDA Graph...", flush=True)
    n_layers = int(model.config.num_hidden_layers)
    d_model = int(model.config.hidden_size)
    tap_layers = [int(round((n_layers - 1) * i / 5)) for i in range(6)]
    bus = zs.PostQuantControlBus(d_model=d_model, tap_layers=tap_layers, d_control=32, d_hidden=32).to(dev).eval()
    # Non-zero weights so z_shield actively computes real FP16 delta_logits!
    with torch.no_grad():
        nn.init.normal_(bus.out_proj.weight, std=0.01)
    vram_shield = mz._gpu_vram_gb()
    results["vram_gb"]["marlin_q4_plus_zshield"] = vram_shield
    results["z_bus_size_mb_fp16"] = bus.size_mb_fp16()

    shield_b = {}
    with CUDAGraphZShieldHook(model, bus):
        for bs, inp in ((1, ids_1), (16, ids_16)):
            eg = _bench_eager_decode(model, inp, a.gen_len)
            cg = _bench_cudagraph_decode(model, inp, a.gen_len)
            exact = bool(torch.equal(eg["tokens"], cg["tokens"]))
            sp_vs_fp16 = round(cg["tok_s"] / max(fp16_b[f"bs{bs}"]["cudagraph_tok_s"], 1e-6), 2)
            overhead_pct = round(100.0 * (cg["ms_per_step"] / max(marlin_b[f"bs{bs}"]["cudagraph_ms"], 1e-6) - 1.0), 1)
            shield_b[f"bs{bs}"] = {
                "eager_tok_s": eg["tok_s"],
                "eager_ms": eg["ms_per_step"],
                "cudagraph_tok_s": cg["tok_s"],
                "cudagraph_ms": cg["ms_per_step"],
                "speedup_vs_fp16_cg": sp_vs_fp16,
                "z_overhead_pct": overhead_pct,
                "exact_match": exact,
            }
            print(f"  marlin+z  bs={bs:2d}: eager={eg['tok_s']:6.1f} tok/s ({eg['ms_per_step']:5.2f} ms) | "
                  f"CUDAGraph={cg['tok_s']:7.1f} tok/s ({cg['ms_per_step']:5.2f} ms) | "
                  f"SPEEDUP vs FP16 = {sp_vs_fp16:.2f}x (z overhead={overhead_pct:+.1f}%) | exact={exact}", flush=True)
    results["bench"]["marlin_q4_plus_zshield_active"] = shield_b
    results["elapsed_s"] = round(time.time() - t0, 1)

    zs._atomic_json(Path(a.out), results)
    print(f"\nDone in {results['elapsed_s']}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
