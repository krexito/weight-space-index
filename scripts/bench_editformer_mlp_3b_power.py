"""Physical Resource Benchmark: EditFormer-in-MLP at Real 3B LLM Scale (Qwen2.5-3B Geometry).

Measures real hardware savings when physically slicing a fused `EditFormer-in-MLP` (`50% core + 25% side1 + 25% side2`)
at `100%`, `75%`, and `50%` MLP width on a real 3.09B architecture (`36L, d=2048, n_heads=16, n_kv=2, d_ff=11008`, bf16):
  1. Physical GPU VRAM (weights + peak inference VRAM in GB)
  2. Real prefill (`bs=16, seq=128`) and KV-cached decode (`bs=1` & `bs=16`) throughput (`tok/s` & `ms/tok`)
  3. Real GPU power draw (`Watts` sampled via `pynvml` / `nvidia-smi`) and energy (`Joules / 1,000 tokens`)

Uses exact `Qwen2.5-3B` tensor shapes in `bf16` (no HF download overhead; identical matmul FLOPs, bandwidth, VRAM & power).
Includes `--smoke` for fast CPU verification and a Modal L4 runner (`modal run scripts/bench_editformer_mlp_3b_power.py`).
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent


class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class _GQA(nn.Module):
    """Exact Qwen2.5-3B GQA block (16 Q heads, 2 KV heads, head_dim=128) with static KV cache for decode."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        pos: int = 0,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if kv_cache is not None:
            kc, vc = kv_cache
            kc[:, :, pos : pos + t, :] = k
            vc[:, :, pos : pos + t, :] = v
            k_all = kc[:, :, : pos + t, :]
            v_all = vc[:, :, : pos + t, :]
            is_causal = t > 1
        else:
            k_all, v_all = k, v
            is_causal = True
        rep = self.n_heads // self.n_kv_heads
        if rep > 1:
            k_all = k_all.repeat_interleave(rep, dim=1)
            v_all = v_all.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=is_causal)
        return self.o_proj(y.transpose(1, 2).contiguous().view(b, t, -1))


class _FusedParallelMLP(nn.Module):
    """Fused EditFormer-in-MLP at active width `d_core + d_side` (physically sliced weights!)."""

    def __init__(self, d_model: int, d_core: int, d_side: int) -> None:
        super().__init__()
        self.d_core = d_core
        self.d_side = d_side
        d_tot = d_core + d_side
        self.gate_up = nn.Linear(d_model, 2 * d_tot, bias=False)
        self.down_core = nn.Linear(d_core, d_model, bias=False)
        self.down_side = nn.Linear(d_side, d_model, bias=False) if d_side > 0 else None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        gu = self.gate_up(x)
        g, u = gu.chunk(2, dim=-1)
        act = F.silu(g) * u
        if self.down_side is None:
            return self.down_core(act), None
        a_c, a_s = act.split([self.d_core, self.d_side], dim=-1)
        return self.down_core(a_c), self.down_side(a_s)


class _Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, d_core: int, d_side: int) -> None:
        super().__init__()
        self.norm1 = _RMSNorm(d_model)
        self.attn = _GQA(d_model, n_heads, n_kv_heads)
        self.norm2 = _RMSNorm(d_model)
        self.mlp = _FusedParallelMLP(d_model, d_core, d_side)

    def forward(self, h: torch.Tensor, z: torch.Tensor | None, kv: tuple[torch.Tensor, torch.Tensor] | None = None, pos: int = 0) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = h + self.attn(self.norm1(h), kv, pos)
        dh, dz = self.mlp(self.norm2(h))
        h = h + dh
        if dz is not None:
            z = dz if z is None else (z + dz)
        return h, z


class FusedEditFormerLLM(nn.Module):
    def __init__(self, *, vocab: int, d_model: int, n_layers: int, n_heads: int, n_kv_heads: int, d_core: int, d_side: int) -> None:
        super().__init__()
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.embed = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([_Block(d_model, n_heads, n_kv_heads, d_core, d_side) for _ in range(n_layers)])
        self.norm = _RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        self.lm_head.weight = self.embed.weight  # tied embeddings like Qwen2.5-3B

    def forward(self, ids: torch.Tensor, kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None, pos: int = 0) -> torch.Tensor:
        h = self.embed(ids)
        z = None
        for i, blk in enumerate(self.layers):
            kv = kv_caches[i] if kv_caches is not None else None
            h, z = blk(h, z, kv, pos)
        if z is not None:
            h = h + z
        return self.lm_head(self.norm(h))


class _PowerMeter:
    """Samples NVIDIA GPU power draw in Watts at ~50 Hz via pynvml while benchmark runs."""

    def __init__(self) -> None:
        self._samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._ok = False
        try:
            import pynvml  # type: ignore
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._pynvml = pynvml
            self._ok = True
        except Exception:
            self._ok = False

    def __enter__(self) -> "_PowerMeter":
        self._samples.clear()
        self._stop.clear()
        if self._ok:
            def _run() -> None:
                while not self._stop.is_set():
                    try:
                        mw = self._pynvml.nvmlDeviceGetPowerUsage(self._handle)
                        self._samples.append(mw / 1000.0)
                    except Exception:
                        pass
                    time.sleep(0.02)
            self._thread = threading.Thread(target=_run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def mean_watts(self) -> float | None:
        if not self._samples:
            return None
        return round(sum(self._samples) / len(self._samples), 2)


@torch.no_grad()
def _bench_width(
    *,
    width_pct: int,
    vocab: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    d_ff_full: int,
    dev: str,
    dtype: torch.dtype,
    decode_steps: int,
    prefill_iters: int,
) -> dict[str, Any]:
    if dev == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    d_core = d_ff_full // 2
    d_side = int(round(d_ff_full * (width_pct / 100.0))) - d_core
    model = FusedEditFormerLLM(
        vocab=vocab, d_model=d_model, n_layers=n_layers, n_heads=n_heads, n_kv_heads=n_kv_heads, d_core=d_core, d_side=d_side
    ).to(device=dev, dtype=dtype).eval()

    total_params = sum(p.numel() for p in model.parameters())
    mlp_params = sum(p.numel() for blk in model.layers for p in blk.mlp.parameters())
    weights_vram_gb = round(torch.cuda.memory_allocated() / (1024 ** 3), 3) if dev == "cuda" else 0.0

    # 1. Prefill (bs=16, seq=128)
    x_pf = torch.randint(0, min(vocab, 32000), (16, 128), device=dev)
    for _ in range(3):
        _ = model(x_pf)
    if dev == "cuda":
        torch.cuda.synchronize()
    with _PowerMeter() as pm_pf:
        t0 = time.perf_counter()
        for _ in range(prefill_iters):
            _ = model(x_pf)
        if dev == "cuda":
            torch.cuda.synchronize()
        pf_s = time.perf_counter() - t0
    pf_tok_s = round((16 * 128 * prefill_iters) / pf_s, 1)
    pf_watts = pm_pf.mean_watts()
    pf_j_per_1k = round((pf_watts * 1000.0) / pf_tok_s, 3) if pf_watts is not None else None
    del x_pf

    # 2. Decode with KV cache (`bs=1` and `bs=16`, prompt=128, generate=`decode_steps`)
    decode_res: dict[str, Any] = {}
    for bs in (1, 16):
        max_seq = 128 + decode_steps + 4
        kv = [
            (
                torch.zeros((bs, n_kv_heads, max_seq, d_model // n_heads), device=dev, dtype=dtype),
                torch.zeros((bs, n_kv_heads, max_seq, d_model // n_heads), device=dev, dtype=dtype),
            )
            for _ in range(n_layers)
        ]
        prompt = torch.randint(0, min(vocab, 32000), (bs, 128), device=dev)
        _ = model(prompt, kv_caches=kv, pos=0)
        tok = torch.randint(0, min(vocab, 32000), (bs, 1), device=dev)
        for s in range(3):
            _ = model(tok, kv_caches=kv, pos=128 + s)
        if dev == "cuda":
            torch.cuda.synchronize()
        with _PowerMeter() as pm_dec:
            t0 = time.perf_counter()
            for s in range(decode_steps):
                _ = model(tok, kv_caches=kv, pos=128 + s)
            if dev == "cuda":
                torch.cuda.synchronize()
            dec_s = time.perf_counter() - t0
        tok_s = round((bs * decode_steps) / dec_s, 1)
        ms_per_tok = round((dec_s * 1000.0) / decode_steps, 2)
        watts = pm_dec.mean_watts()
        j_per_1k = round((watts * 1000.0) / tok_s, 2) if watts is not None else None
        decode_res[f"bs{bs}"] = {
            "tok_s": tok_s,
            "ms_per_step": ms_per_tok,
            "watts": watts,
            "joules_per_1k_tok": j_per_1k,
        }
        del kv, prompt, tok

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if dev == "cuda" else 0.0
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()

    return {
        "width_pct": width_pct,
        "d_core": d_core,
        "d_side": d_side,
        "total_params": total_params,
        "mlp_params": mlp_params,
        "mlp_share_pct": round(100.0 * mlp_params / total_params, 1),
        "weights_vram_gb": weights_vram_gb,
        "peak_vram_gb": peak_vram_gb,
        "prefill_bs16_seq128": {
            "tok_s": pf_tok_s,
            "watts": pf_watts,
            "joules_per_1k_tok": pf_j_per_1k,
        },
        "decode": decode_res,
    }


def run_benchmark(*, smoke: bool = False) -> dict[str, Any]:
    dev = "cuda" if (not smoke and torch.cuda.is_available()) else "cpu"
    dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else (torch.float16 if dev == "cuda" else torch.float32)

    if smoke:
        cfg = dict(vocab=256, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff_full=128, decode_steps=4, prefill_iters=2)
    else:
        # Exact Qwen2.5-3B geometry (3.09B total params, 2.43B MLP params = 78.8% MLP)
        cfg = dict(vocab=151936, d_model=2048, n_layers=36, n_heads=16, n_kv_heads=2, d_ff_full=11008, decode_steps=64, prefill_iters=12)

    t0 = time.perf_counter()
    widths: dict[str, Any] = {}
    for w in (100, 75, 50):
        print(f"[bench] running width={w}% on {dev} ({dtype})...", flush=True)
        widths[str(w)] = _bench_width(width_pct=w, dev=dev, dtype=dtype, **cfg)
        print(json.dumps(widths[str(w)], indent=2), flush=True)

    w100, w75, w50 = widths["100"], widths["75"], widths["50"]
    summary = {
        "vram_weights_saving_50_pct": round(100.0 * (1.0 - w50["weights_vram_gb"] / max(w100["weights_vram_gb"], 1e-6)), 1) if dev == "cuda" else 0.0,
        "vram_peak_saving_50_pct": round(100.0 * (1.0 - w50["peak_vram_gb"] / max(w100["peak_vram_gb"], 1e-6)), 1) if dev == "cuda" else 0.0,
        "decode_bs1_speedup_50_vs_100": round(w50["decode"]["bs1"]["tok_s"] / max(w100["decode"]["bs1"]["tok_s"], 1e-6), 3),
        "decode_bs16_speedup_50_vs_100": round(w50["decode"]["bs16"]["tok_s"] / max(w100["decode"]["bs16"]["tok_s"], 1e-6), 3),
        "prefill_bs16_speedup_50_vs_100": round(w50["prefill_bs16_seq128"]["tok_s"] / max(w100["prefill_bs16_seq128"]["tok_s"], 1e-6), 3),
    }
    if w100["decode"]["bs1"]["joules_per_1k_tok"] and w50["decode"]["bs1"]["joules_per_1k_tok"]:
        summary["energy_saving_bs1_50_pct"] = round(
            100.0 * (1.0 - w50["decode"]["bs1"]["joules_per_1k_tok"] / w100["decode"]["bs1"]["joules_per_1k_tok"]), 1
        )
        summary["energy_saving_bs16_50_pct"] = round(
            100.0 * (1.0 - w50["decode"]["bs16"]["joules_per_1k_tok"] / w100["decode"]["bs16"]["joules_per_1k_tok"]), 1
        )
        summary["energy_saving_prefill_50_pct"] = round(
            100.0 * (1.0 - w50["prefill_bs16_seq128"]["joules_per_1k_tok"] / w100["prefill_bs16_seq128"]["joules_per_1k_tok"]), 1
        )

    return {
        "experiment": "editformer_mlp_3b_physical_power_bench",
        "mode": "smoke" if smoke else "qwen25_3b_geometry",
        "device": dev,
        "gpu_name": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "dtype": str(dtype),
        "widths": widths,
        "summary": summary,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# Modal entrypoint (only imported if running via `modal run`)
try:
    import modal

    app = modal.App("wsi-editformer-mlp-3b-power")
    image = modal.Image.debian_slim(python_version="3.11").pip_install("torch", "nvidia-ml-py")

    @app.function(image=image, gpu="L4", timeout=600)
    def run_modal_l4() -> dict[str, Any]:
        return run_benchmark(smoke=False)

    @app.local_entrypoint()
    def modal_main() -> None:
        res = run_modal_l4.remote()
        out_path = ROOT / "benchmarks" / "editformer" / "results_editformer_mlp_3b_power_l4.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(res, indent=2), encoding="utf-8")
        os.replace(tmp, out_path)
        print(f"Saved -> {out_path}", flush=True)
        print(json.dumps(res["summary"], indent=2), flush=True)
except Exception:
    pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    res = run_benchmark(smoke=args.smoke)
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res["summary"], indent=2), flush=True)
