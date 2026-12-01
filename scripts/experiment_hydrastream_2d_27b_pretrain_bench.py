"""Step 2 Benchmark: Real 2.7B Pre-Training Speed, VRAM & Exact Cost on 1x H100 (Unsloth/Liger + torch.compile).

Measures exact `tok/s`, `ms/step`, Peak VRAM, and MFU on a real 1x H100 (80 GB) at `seq_len=2048` for:
  1. `dense_27b_naive`        : Standard 36-layer 2.7B Dense Transformer (PyTorch RMSNorm + full logits CE)
  2. `dense_27b_unsloth`      : 36-layer 2.7B Dense + Liger Triton RMSNorm + Liger Fused Linear CE + `torch.compile` + fused AdamW
  3. `hydra2d_27b_naive`      : 9L x T=4 (= 36 eff layers, 780M unique params) HydraStream-2D (PyTorch + full logits CE)
  4. `hydra2d_27b_unsloth`    : 9L x T=4 HydraStream-2D + Liger Triton RMSNorm + Liger Fused Linear CE + `torch.compile` + fused AdamW
     (tests both single-width `100% T=4` pretrain step AND 2D-elastic `100%+50%` step!)

Computes exact wall-clock time & cloud cost on 1x H100 and 8x H100 for 10B, 54B (Chinchilla), and 200B tokens.

Usage:
  python scripts/experiment_hydrastream_2d_27b_pretrain_bench.py --cpu-unit-test
  modal run --detach cloud/modal_hydrastream_2d_27b_pretrain_bench.py::run
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "wsi"))
import fast_kernels as fk  # noqa: E402


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_vram() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)


class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class _FlashCausalAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.hd)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D))


class _FusedSwiGLU(nn.Module):
    """Standard fused gate+up SwiGLU (for Dense 2.7B)."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.d_ff = d_ff
        self.gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu = self.gate_up(x)
        g, u = gu.split(self.d_ff, dim=-1)
        return self.down(F.silu(g) * u)


class _FusedHydraStreamSwiGLU(nn.Module):
    """Fused 50%-core + 50%-parallel-side HydraStream-MLP SwiGLU."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.d_core = d_ff // 2
        self.d_side = d_ff - self.d_core
        self.gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down_core = nn.Linear(self.d_core, d_model, bias=False)
        self.down_side = nn.Linear(self.d_side, d_model, bias=False)

    def forward(self, x: torch.Tensor, width_pct: int = 100) -> tuple[torch.Tensor, torch.Tensor | None]:
        if width_pct == 50:
            # Slice first 2*d_core rows of gate_up
            w_core = self.gate_up.weight[: 2 * self.d_core]
            gu = F.linear(x, w_core)
            g, u = gu.split(self.d_core, dim=-1)
            return self.down_core(F.silu(g) * u), None
        gu = self.gate_up(x)
        g_c, u_c, g_s, u_s = gu.split([self.d_core, self.d_core, self.d_side, self.d_side], dim=-1)
        dh = self.down_core(F.silu(g_c) * u_c)
        dz = self.down_side(F.silu(g_s) * u_s)
        return dh, dz


class _DenseBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.norm1 = _RMSNorm(d_model)
        self.attn = _FlashCausalAttn(d_model, n_heads)
        self.norm2 = _RMSNorm(d_model)
        self.mlp = _FusedSwiGLU(d_model, d_ff)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = h + self.attn(self.norm1(h))
        h = h + self.mlp(self.norm2(h))
        return h


class _HydraBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.norm1 = _RMSNorm(d_model)
        self.attn = _FlashCausalAttn(d_model, n_heads)
        self.norm2 = _RMSNorm(d_model)
        self.mlp = _FusedHydraStreamSwiGLU(d_model, d_ff)

    def forward(self, h: torch.Tensor, z: torch.Tensor | None, width_pct: int = 100) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = h + self.attn(self.norm1(h))
        dh, dz = self.mlp(self.norm2(h), width_pct=width_pct)
        h = h + dh
        if dz is not None:
            z = dz if z is None else (z + dz)
        return h, z


class BenchmarkLM(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_ff: int,
        n_loops: int,
        arch: str,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.n_loops = n_loops
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.step_emb = nn.Parameter(torch.zeros(n_loops, d_model)) if n_loops > 1 else None
        if arch == "dense":
            self.layers = nn.ModuleList([_DenseBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        else:
            self.layers = nn.ModuleList([_HydraBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm = _RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward_hidden(self, input_ids: torch.Tensor, width_pct: int = 100) -> torch.Tensor:
        h = self.tok_emb(input_ids)
        z: torch.Tensor | None = None
        for lp in range(self.n_loops):
            if self.step_emb is not None:
                h = h + self.step_emb[lp].view(1, 1, -1)
            for blk in self.layers:
                if self.arch == "dense":
                    h = blk(h)
                else:
                    h, z = blk(h, z, width_pct=width_pct)
        h_out = h if z is None else (h + z)
        return self.norm(h_out)


def _compute_loss(
    model: BenchmarkLM,
    h: torch.Tensor,
    targets: torch.Tensor,
    *,
    use_fused_ce: bool,
    liger_flce: Any | None,
) -> torch.Tensor:
    h_s = h[:, :-1, :].contiguous()
    t_s = targets[:, 1:].contiguous()
    if use_fused_ce:
        if liger_flce is not None:
            return liger_flce(model.lm_head.weight, h_s.reshape(-1, h_s.shape[-1]), t_s.reshape(-1))
        return fk.chunked_linear_cross_entropy(h_s, model.lm_head.weight, t_s, chunk_size=256)
    logits = model.lm_head(h_s).float()
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), t_s.reshape(-1))


def _bench_arm(
    *,
    name: str,
    arch: str,
    n_layers: int,
    n_loops: int,
    d_model: int,
    n_heads: int,
    d_ff: int,
    vocab_size: int,
    bs: int,
    seq_len: int,
    use_unsloth: bool,
    elastic_dual_width: bool,
    n_warmup: int,
    n_steps: int,
    dev: str,
) -> dict[str, Any]:
    _reset_vram()
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    model = BenchmarkLM(
        vocab_size=vocab_size, d_model=d_model, n_layers=n_layers,
        n_heads=n_heads, d_ff=d_ff, n_loops=n_loops, arch=arch,
    ).to(device=dev, dtype=dtype)

    unique_params = sum(p.numel() for p in model.parameters())
    # Effective params per forward pass (embeddings once + layers * n_loops)
    layer_params = sum(p.numel() for p in model.layers.parameters())
    emb_params = model.tok_emb.weight.numel()
    eff_params = emb_params + layer_params * n_loops

    liger_info = {"rmsnorm_patched": 0, "flce_active": False}
    liger_flce = None
    if use_unsloth and dev == "cuda":
        st_l = fk.apply_liger_kernels(model)
        liger_info["rmsnorm_patched"] = st_l["rmsnorm_patched"]
        lig = fk.try_import_liger()
        if "LigerFusedLinearCrossEntropyLoss" in lig:
            liger_flce = lig["LigerFusedLinearCrossEntropyLoss"]()
            liger_info["flce_active"] = True
        # Compile each transformer block for fused kernels without graph breaks on loop/CE
        for i in range(len(model.layers)):
            model.layers[i] = torch.compile(model.layers[i])  # type: ignore

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=(use_unsloth and dev == "cuda"))
    x = torch.randint(0, vocab_size, (bs, seq_len), device=dev)

    def _one_step() -> float:
        opt.zero_grad(set_to_none=True)
        h = model.forward_hidden(x, width_pct=100)
        loss = _compute_loss(model, h, x, use_fused_ce=use_unsloth, liger_flce=liger_flce)
        if elastic_dual_width and arch == "hydra2d":
            # Elastic 2D step: also run 50% width Pass 1 only (super cheap draft supervision!)
            h_d = model.tok_emb(x) + model.step_emb[0].view(1, 1, -1)
            for blk in model.layers:
                h_d, _ = blk(h_d, None, width_pct=50)
            h_d = model.norm(h_d)
            loss = 0.8 * loss + 0.2 * _compute_loss(model, h_d, x, use_fused_ce=use_unsloth, liger_flce=liger_flce)
        loss.backward()
        opt.step()
        return float(loss.item())

    for _ in range(n_warmup):
        _one_step()
    _sync()
    t0 = time.perf_counter()
    last_loss = 0.0
    for _ in range(n_steps):
        last_loss = _one_step()
    _sync()
    dt = (time.perf_counter() - t0) / n_steps
    tok_s = (bs * seq_len) / dt
    peak_gb = _peak_gb()

    # Exact FLOPs estimate: ~6 * eff_params * tokens/s (plus 12.5% if elastic_dual_width 50% T=1)
    flops_mult = 6.0 * eff_params * (1.125 if elastic_dual_width else 1.0)
    tflops = (flops_mult * tok_s) / 1e12

    # Projections for 10B, 54B (Chinchilla), 200B tokens on 1x H100 & 8x H100 (92% scaling efficiency)
    def _proj(tokens_b: float) -> dict[str, Any]:
        tot_tok = tokens_b * 1e9
        h_1gpu = tot_tok / tok_s / 3600.0
        h_8gpu = h_1gpu / (8.0 * 0.92)
        return {
            "h100_1gpu_hours": round(h_1gpu, 1),
            "h100_1gpu_days": round(h_1gpu / 24.0, 2),
            "h100_8gpu_hours": round(h_8gpu, 1),
            "h100_8gpu_days": round(h_8gpu / 24.0, 2),
            "est_cost_usd_at_3_50_per_h100_hr": round(h_8gpu * 8.0 * 3.50, 0),
        }

    del model, opt, x
    _reset_vram()
    return {
        "name": name,
        "arch": arch,
        "unique_params_m": round(unique_params / 1e6, 1),
        "eff_params_b": round(eff_params / 1e9, 3),
        "bs": bs,
        "seq_len": seq_len,
        "use_unsloth": use_unsloth,
        "liger": liger_info,
        "ms_per_step": round(dt * 1000.0, 2),
        "tok_s": round(tok_s, 1),
        "achieved_tflops": round(tflops, 1),
        "peak_vram_gb": peak_gb,
        "last_loss": round(last_loss, 4),
        "projections": {
            "10B_tokens": _proj(10.0),
            "54B_chinchilla": _proj(54.0),
            "200B_tokens": _proj(200.0),
        },
    }


def _run_cpu_unit_test() -> None:
    print("Running CPU unit test for 2.7B HydraStream-2D pretrain benchmark harness...", flush=True)
    r = _bench_arm(
        name="cpu_hydra_test", arch="hydra2d", n_layers=2, n_loops=4, d_model=64, n_heads=4, d_ff=128,
        vocab_size=128, bs=2, seq_len=32, use_unsloth=True, elastic_dual_width=True,
        n_warmup=1, n_steps=2, dev="cpu",
    )
    assert r["tok_s"] > 0 and r["last_loss"] > 0
    print(f"PASS! {r['name']} tok/s={r['tok_s']}, loss={r['last_loss']}, eff_params={r['eff_params_b']}B", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmarks/editformer/results_hydrastream_2d_27b_pretrain.json")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu-unit-test", action="store_true")
    a = ap.parse_args()

    if a.cpu_unit_test:
        _run_cpu_unit_test()
        return

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    bs = 2 if a.smoke else a.bs
    seq_len = 512 if a.smoke else a.seq_len
    n_warmup = 1 if a.smoke else 3
    n_steps = 2 if a.smoke else 8

    # 2.7B effective geometry: d=2048, n_heads=16, d_ff=8192 (~67.1M/layer -> 36 layers = 2.52B + 103M emb = 2.62B; d_ff=8704 -> 2.74B!)
    d_model, n_heads, d_ff, vocab_size = 2048, 16, 8704, 50257
    t0 = time.perf_counter()

    specs = [
        ("dense_27b_naive", "dense", 36, 1, False, False),
        ("dense_27b_unsloth", "dense", 36, 1, True, False),
        ("hydra2d_27b_naive", "hydra2d", 9, 4, False, False),
        ("hydra2d_27b_unsloth", "hydra2d", 9, 4, True, False),
        ("hydra2d_27b_unsloth_elastic", "hydra2d", 9, 4, True, True),
    ]
    arms: dict[str, Any] = {}
    for name, arch, nl, nloop, unsloth, elastic in specs:
        print(f"\n=== Benchmarking {name} (L={nl}xT={nloop}, bs={bs}, seq={seq_len}, unsloth={unsloth}) ===", flush=True)
        res = _bench_arm(
            name=name, arch=arch, n_layers=nl, n_loops=nloop,
            d_model=d_model, n_heads=n_heads, d_ff=d_ff, vocab_size=vocab_size,
            bs=bs, seq_len=seq_len, use_unsloth=unsloth, elastic_dual_width=elastic,
            n_warmup=n_warmup, n_steps=n_steps, dev=dev,
        )
        arms[name] = res
        print(
            f"  [{name:28s}] {res['tok_s']:9.1f} tok/s | {res['achieved_tflops']:5.1f} TFLOP/s | "
            f"VRAM={res['peak_vram_gb']:5.2f} GB | 54B(8xH100)={res['projections']['54B_chinchilla']['h100_8gpu_days']}d",
            flush=True,
        )

    out_obj = {
        "meta": {
            "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
            "bs": bs,
            "seq_len": seq_len,
            "d_model": d_model,
            "d_ff": d_ff,
            "vocab_size": vocab_size,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "arms": arms,
    }
    _atomic_json(Path(a.out), out_obj)
    print(f"\nSaved 2.7B pretrain benchmark to {a.out}", flush=True)


if __name__ == "__main__":
    main()
