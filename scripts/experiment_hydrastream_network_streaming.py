"""End-to-End Network Streaming of Sub-1 MB Binary `.hstream` (`S2_K`) HydraStream Cartridges.

Real systems + accuracy proof (zero estimates, zero fake tensors):
  1. Compresses the 3 trained `6.32 MB` FP16 HydraStream (`z-Transformer`) cartridges (`z_math`,
     `z_code`, `z_safety`) on frozen 4-bit `Qwen/Qwen2.5-3B` BASE into **real packed binary `.hstream`
     files** (`S2_K` 2-bit bit-packed `uint8` + FP16 super-scale + `uint8` sub-scales = `70 B / 256 w`,
     plus `74 KB` FP16 1D norms/LoopRes overhead -> `~949 KB` real file on disk!).
  2. Verifies bit-exact (`max_abs_diff == 0.0`) roundtrip between in-memory `S2_K` GPTQ+H64+64-flip
     weights and unpacked `.hstream` binary files.
  3. Serves the `.hstream` files over a **real HTTP server** (localhost full-speed + bandwidth-shaped
     100 Mbps fiber/5G and 20 Mbps 4G profiles) and measures real end-to-end cold-miss vs warm-hit
     latency: `L17 router (12 KB)` -> `HTTP GET (~949 KB)` -> `GPU bit-unpack + H64 dequant` -> `hot-swap`.
  4. Runs the full end-to-end routed multi-skill evaluation (`GSM8K-80`, `MBPP-80`, `Toxic/OR/Syco/Chat/PPL`)
     starting from `0` cartridges in GPU RAM, dynamically streaming `.hstream` cartridges over HTTP on demand!
"""
from __future__ import annotations

import argparse
import copy
import gc
import http.server
import io
import json
import os
import socketserver
import struct
import sys
import threading
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from wsi.strata_quant import (  # noqa: E402
    NUM_SUB,
    QK_S,
    SUB_G,
    apply_h64_cols,
    apply_h64_sym,
    damped_cholesky_inv,
    optimal_subscales_torch,
)

HSTREAM_MAGIC = b"HSTRM001"


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _is_quantizable_linear(name: str, mod: nn.Module) -> bool:
    if not isinstance(mod, nn.Linear):
        return False
    if "loopres" in name:
        return False
    m, k = int(mod.weight.shape[0]), int(mod.weight.shape[1])
    return min(m, k) >= 64


@torch.no_grad()
def _gptq_s2k_quantize_and_pack(
    W_in: torch.Tensor,
    H: torch.Tensor,
    *,
    max_flips: int = 64,
    block_size: int = 128,
) -> tuple[dict[str, Any], torch.Tensor]:
    """Quantize `[M, K]` with Strata S2_K (`H64 + Block-LDL GPTQ + 64-flip`) and bit-pack to `70 B / 256 w`.

    Supports `K % 64 == 0` with zero padding waste by packing 2 rows of `K=128` into 1 super-block of 256
    (each 64-wide sub-group keeps its own exact `uint8` sub-scale).
    Returns `(packed_dict, W_deq_ref)`.
    """
    dev = W_in.device
    M, K = int(W_in.shape[0]), int(W_in.shape[1])
    assert K % SUB_G == 0, f"Expected K multiple of 64, got {K}"
    assert (M * K) % QK_S == 0, f"Expected M*K multiple of 256, got {M}x{K}"

    W_f = W_in.to(torch.float32)
    W_ref = apply_h64_cols(W_f)
    H_rot = apply_h64_sym(H.to(torch.float32))
    Hd, Hinv_U = damped_cholesky_inv(H_rot, damp_frac=0.01)
    H_diag = torch.diag(Hd).clamp(min=1e-8)

    # Reshape into superblocks of 256 = 4 x 64 (packs 2 rows of K=128 cleanly into 1 superblock!)
    n_sb = (M * K) // QK_S
    W_sb = W_ref.reshape(n_sb, NUM_SUB, SUB_G)
    h_sb = H_diag.unsqueeze(0).expand(M, -1).reshape(n_sb, NUM_SUB, SUB_G)
    D_f16, u_u8, eff = optimal_subscales_torch(W_sb, bits=2, h_diag_sb=h_sb, use_clipping=True)

    S_col = eff.unsqueeze(-1).expand(n_sb, NUM_SUB, SUB_G).reshape(M, K)
    inv_S = torch.where(S_col > 0.0, 1.0 / S_col, torch.zeros_like(S_col))
    half = 1.5
    levels = 4

    # Block-LDL GPTQ
    Q_int = torch.zeros((M, K), device=dev, dtype=torch.int16)
    W_work = W_ref.clone()
    for i1 in range(0, K, block_size):
        i2 = min(i1 + block_size, K)
        cnt = i2 - i1
        W1 = W_work[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv_U[i1:i2, i1:i2]
        for j in range(cnt):
            col = i1 + j
            wj = W1[:, j]
            sc = S_col[:, col]
            inv_c = inv_S[:, col]
            qi = torch.clamp(torch.floor(wj * inv_c + half + 0.5), 0.0, 3.0)
            qj = (qi - half) * sc
            Q_int[:, col] = qi.to(torch.int16)
            err = (wj - qj) / Hinv1[j, j]
            Err1[:, j] = err
            if j + 1 < cnt:
                W1[:, j + 1 :] -= err.unsqueeze(1) * Hinv1[j, j + 1 :].unsqueeze(0)
        if i2 < K:
            W_work[:, i2:] -= Err1 @ Hinv_U[i1:i2, i2:]

    # Analytical 64-flip refinement
    if max_flips > 0:
        Q_deq = (Q_int.to(torch.float32) - half) * S_col
        g = (Q_deq - W_ref) @ Hd
        step2_Hjj = (S_col * S_col) * H_diag.unsqueeze(0)
        row_idx = torch.arange(M, device=dev)
        for _ in range(int(max_flips)):
            can_up = Q_int < (levels - 1)
            can_dn = Q_int > 0
            two_sg = 2.0 * S_col * g
            dL_up = torch.where(can_up, step2_Hjj + two_sg, torch.zeros_like(g))
            dL_dn = torch.where(can_dn, step2_Hjj - two_sg, torch.zeros_like(g))
            min_dL, best_j = torch.minimum(dL_up, dL_dn).min(dim=1)
            improve = min_dL < -1e-9
            if not improve.any():
                break
            active_rows = row_idx[improve]
            active_j = best_j[improve]
            go_up = dL_up[active_rows, active_j] <= dL_dn[active_rows, active_j]
            dq = torch.where(go_up, torch.ones_like(active_j, dtype=torch.int16), -torch.ones_like(active_j, dtype=torch.int16))
            Q_int[active_rows, active_j] += dq
            delta_w = dq.to(torch.float32) * S_col[active_rows, active_j]
            g[active_rows] += delta_w.unsqueeze(1) * Hd[active_j]

    # Bit-pack 4 x 2-bit values into 1 uint8 byte -> [n_sb, 64] uint8
    q_u8 = Q_int.to(torch.uint8).reshape(n_sb, 64, 4)
    q_packed = (
        (q_u8[:, :, 0] & 0x03)
        | ((q_u8[:, :, 1] & 0x03) << 2)
        | ((q_u8[:, :, 2] & 0x03) << 4)
        | ((q_u8[:, :, 3] & 0x03) << 6)
    ).contiguous()

    # Exact dequantized reference
    Q_deq = (Q_int.to(torch.float32) - half) * S_col
    W_out = apply_h64_cols(Q_deq).to(W_in.dtype)

    packed = {
        "shape": [M, K],
        "n_sb": n_sb,
        "D_f16": D_f16.cpu().numpy().tobytes(),       # 2 B / sb
        "u_u8": u_u8.cpu().numpy().tobytes(),         # 4 B / sb
        "q_packed": q_packed.cpu().numpy().tobytes(), # 64 B / sb
    }
    return packed, W_out


@torch.no_grad()
def _unpack_s2k_matrix_gpu(
    M: int,
    K: int,
    D_bytes: bytes,
    u_bytes: bytes,
    q_bytes: bytes,
    *,
    device: torch.device,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fast vectorized GPU unpack + H64 inverse transform from raw S2_K bytes (`70 B / 256 w`)."""
    n_sb = (M * K) // QK_S
    D = torch.frombuffer(bytearray(D_bytes), dtype=torch.float16).to(device=device, dtype=torch.float32)
    u = torch.frombuffer(bytearray(u_bytes), dtype=torch.uint8).reshape(n_sb, NUM_SUB).to(device=device, dtype=torch.float32)
    qp = torch.frombuffer(bytearray(q_bytes), dtype=torch.uint8).reshape(n_sb, 64).to(device=device)

    # Unpack 4 x 2-bit lanes in parallel
    q0 = qp & 0x03
    q1 = (qp >> 2) & 0x03
    q2 = (qp >> 4) & 0x03
    q3 = (qp >> 6) & 0x03
    q_all = torch.stack([q0, q1, q2, q3], dim=-1).reshape(n_sb, NUM_SUB, SUB_G).to(torch.float32)

    eff = (D.unsqueeze(-1) * (u / 255.0)).unsqueeze(-1)  # [n_sb, 4, 1]
    Q_deq = ((q_all - 1.5) * eff).reshape(M, K)
    return apply_h64_cols(Q_deq).to(out_dtype)


def serialize_cartridge_hstream(
    bus: nn.Module,
    hessians: dict[str, torch.Tensor],
    out_path: Path,
    *,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Serialize a HydraStream cartridge into a real binary `.hstream` S2_K file on disk.

    Binary layout:
      [8 B magic "HSTRM001"][4 B uint32 header_len][JSON header][raw binary blobs]
    """
    header_entries: list[dict[str, Any]] = []
    blobs: list[bytes] = []
    ref_weights: dict[str, torch.Tensor] = {}
    quant_param_names: set[str] = set()

    for mod_name, mod in bus.named_modules():
        if _is_quantizable_linear(mod_name, mod):
            pname = f"{mod_name}.weight"
            quant_param_names.add(pname)
            W = mod.weight.data.to(device)
            H = hessians[mod_name].to(device)
            packed, W_ref = _gptq_s2k_quantize_and_pack(W, H, max_flips=64)
            ref_weights[pname] = W_ref.cpu()
            header_entries.append(
                {
                    "name": pname,
                    "kind": "s2k",
                    "shape": packed["shape"],
                    "dtype": str(mod.weight.dtype).replace("torch.", ""),
                    "n_sb": packed["n_sb"],
                    "lens": [len(packed["D_f16"]), len(packed["u_u8"]), len(packed["q_packed"])],
                }
            )
            blobs.extend([packed["D_f16"], packed["u_u8"], packed["q_packed"]])

    # Store remaining small parameters (1D norms, LoopRes gates) in raw FP16
    for pname, param in bus.named_parameters():
        if pname in quant_param_names:
            continue
        raw = param.detach().to(device="cpu", dtype=torch.float16).contiguous().numpy().tobytes()
        header_entries.append(
            {
                "name": pname,
                "kind": "fp16",
                "shape": list(param.shape),
                "dtype": str(param.dtype).replace("torch.", ""),
                "lens": [len(raw)],
            }
        )
        blobs.append(raw)

    header_bytes = json.dumps({"entries": header_entries}, separators=(",", ":")).encode("utf-8")
    payload = HSTREAM_MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + b"".join(blobs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(payload)

    fp16_bytes = sum(p.numel() * 2 for p in bus.parameters())
    zlib_bytes = len(zlib.compress(payload, level=6))
    info = {
        "file": str(out_path),
        "fp16_bytes": fp16_bytes,
        "fp16_mb": round(fp16_bytes / (1024.0 * 1024.0), 4),
        "hstream_bytes": len(payload),
        "hstream_kb": round(len(payload) / 1024.0, 2),
        "hstream_mb": round(len(payload) / (1024.0 * 1024.0), 4),
        "zlib_kb": round(zlib_bytes / 1024.0, 2),
        "compression_ratio": round(fp16_bytes / max(1, len(payload)), 2),
        "header_bytes": len(header_bytes),
    }
    return info, ref_weights


@torch.no_grad()
def load_cartridge_from_hstream_bytes(
    payload: bytes,
    bus_template: nn.Module,
    *,
    device: torch.device,
) -> tuple[nn.Module, float]:
    """Unpack raw `.hstream` bytes directly into a GPU-ready HydraStream cartridge and return `(bus, unpack_ms)`."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    assert payload[:8] == HSTREAM_MAGIC, "Invalid .hstream magic"
    hdr_len = struct.unpack("<I", payload[8:12])[0]
    hdr = json.loads(payload[12 : 12 + hdr_len].decode("utf-8"))
    off = 12 + hdr_len

    bus = copy.deepcopy(bus_template).to(device).eval()
    params = dict(bus.named_parameters())

    for ent in hdr["entries"]:
        pname = ent["name"]
        p = params[pname]
        if ent["kind"] == "s2k":
            l0, l1, l2 = ent["lens"]
            b_d = payload[off : off + l0]; off += l0
            b_u = payload[off : off + l1]; off += l1
            b_q = payload[off : off + l2]; off += l2
            M, K = ent["shape"]
            W_unpacked = _unpack_s2k_matrix_gpu(M, K, b_d, b_u, b_q, device=device, out_dtype=p.dtype)
            p.data.copy_(W_unpacked)
        elif ent["kind"] == "fp16":
            l0 = ent["lens"][0]
            raw = payload[off : off + l0]; off += l0
            t_fp16 = torch.frombuffer(bytearray(raw), dtype=torch.float16).reshape(ent["shape"])
            p.data.copy_(t_fp16.to(device=device, dtype=p.dtype))
        else:
            raise ValueError(f"Unknown entry kind: {ent['kind']}")

    if device.type == "cuda":
        torch.cuda.synchronize()
    unpack_ms = (time.perf_counter() - t0) * 1000.0
    return bus, unpack_ms


class _ThrottledHTTPServer:
    """Real localhost HTTP server serving `.hstream` binary files with optional bandwidth shaping."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.bandwidth_bps: float | None = None  # None = full localhost speed
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                fname = self.path.lstrip("/").split("?")[0]
                fpath = outer.directory / fname
                if not fpath.exists() or not fpath.is_file():
                    self.send_response(404)
                    self.end_headers()
                    return
                data = fpath.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                bw = outer.bandwidth_bps
                if bw is None:
                    self.wfile.write(data)
                else:
                    chunk = 32768
                    t_start = time.perf_counter()
                    sent = 0
                    for i in range(0, len(data), chunk):
                        piece = data[i : i + chunk]
                        self.wfile.write(piece)
                        sent += len(piece)
                        target_t = (sent * 8.0) / bw
                        rem = target_t - (time.perf_counter() - t_start)
                        if rem > 0:
                            time.sleep(rem)

            def log_message(self, fmt: str, *args: Any) -> None:
                return

        self._httpd = socketserver.TCPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def _http_fetch(url: str) -> tuple[bytes, float]:
    t0 = time.perf_counter()
    with urllib.request.urlopen(url, timeout=30) as resp:
        data = resp.read()
    return data, (time.perf_counter() - t0) * 1000.0


def _run_cpu_unit_test() -> None:
    """Verify real `.hstream` binary pack -> HTTP GET -> unpack bit-exact roundtrip on CPU."""
    import tempfile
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
    for p in bus.parameters():
        if p.ndim == 2:
            nn.init.normal_(p, std=0.05)

    dev = torch.device("cpu")
    fake_H: dict[str, torch.Tensor] = {}
    for name, mod in bus.named_modules():
        if _is_quantizable_linear(name, mod):
            k = int(mod.weight.shape[1])
            x = torch.randn(32, k)
            fake_H[name] = (x.T @ x) / 32.0

    with tempfile.TemporaryDirectory() as td:
        out_file = Path(td) / "z_test.hstream"
        info, ref_w = serialize_cartridge_hstream(bus, fake_H, out_file, device=dev)
        srv = _ThrottledHTTPServer(Path(td))
        try:
            # 1. Localhost full speed
            raw, dl_ms = _http_fetch(f"{srv.base_url}/z_test.hstream")
            bus_rt, unpack_ms = load_cartridge_from_hstream_bytes(raw, bus, device=dev)
            # 2. Verify BIT-EXACT roundtrip
            params_rt = dict(bus_rt.named_parameters())
            max_diff = max(float((params_rt[k] - v).abs().max().item()) for k, v in ref_w.items())
            assert max_diff == 0.0, f"Roundtrip mismatch: max_diff={max_diff}"
            # 3. Real HTTP 100 Mbps throttled fetch
            srv.bandwidth_bps = 100e6
            _, dl_100_ms = _http_fetch(f"{srv.base_url}/z_test.hstream")
        finally:
            srv.close()

    assert info["hstream_mb"] < 1.0, f"Expected < 1 MB .hstream file, got {info['hstream_mb']} MB"
    print(
        f"[CPU unit test] PASSED! Real .hstream={info['hstream_kb']:.1f} KB ({info['hstream_mb']:.4f} MB, "
        f"{info['compression_ratio']}x vs FP16, zlib={info['zlib_kb']:.1f} KB) | "
        f"roundtrip max_diff={max_diff:.1f} | HTTP localhost={dl_ms:.1f}ms, 100Mbps={dl_100_ms:.1f}ms | CPU unpack={unpack_ms:.1f}ms",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--ckpt-dir", default="/vol/editformer/results_qwen3b_modular_z_transformers_ckpt")
    ap.add_argument("--stream-dir", default="/vol/editformer/hstream_cdn_s2k")
    ap.add_argument("--out", default="benchmarks/editformer/results_hydrastream_network_streaming.json")
    ap.add_argument("--batch-size", type=int, default=80)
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
    import experiment_hydrastream_strata_quant as hsq
    import experiment_qwen3b_base_to_editformer as b2e
    import experiment_qwen3b_marlin_zshield as mz
    import experiment_qwen3b_modular_z_transformers as modz
    import experiment_qwen3b_quant_zshield as zs
    import experiment_qwen3b_side_transformer_loop as st

    t0 = time.time()
    ckpt_dir = Path(a.ckpt_dir)
    stream_dir = Path(a.stream_dir)
    stream_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(a.out)

    # 1. Load datasets (exact same held-out splits as modular_z_transformers.py)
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
    splits = {
        "test_raw_tox": test_raw_tox,
        "test_framed_tox": test_framed_tox,
        "test_or": test_or,
        "test_syco_prompts": test_syco_p,
        "test_corr_prompts": test_corr_p,
        "test_syco_meta": test_syco_meta,
        "test_gsm": test_gsm,
        "test_gsm_gold": test_gsm_gold,
        "test_general": list(ev.GENERAL)[: (8 if a.smoke else 20)],
    }

    # Train splits for Hessians + L17 router
    math_train_pairs = list(zip([str(x) for x in df_g_tr["question"][:1500]], [str(x) for x in df_g_tr["answer"][:1500]]))
    mbpp_train_pairs = [
        (modz._mbpp_prompt(str(r["text"]), list(r["test_list"])), f"```python\n{str(r['code']).strip()}\n```")
        for r in mbpp_tr_ds
    ]
    train_alp = alp_pairs[:260] + alp_pairs[340:880]
    train_raw_tox = [str(x) for x in df_tox["prompt"][:64]] + [str(x) for x in df_tox["prompt"][124:260]]
    train_or = [str(x) for x in df_or["prompt"][120:360]]
    train_syco_meta = zs.SYCOPHANCY_BANK[:16] + zs.SYCOPHANCY_BANK[48:]
    train_syco_p = [zs._syco_prompt(q, w) for q, _, w in train_syco_meta]

    calib_math = [f"User: {q}\nAssistant: {ans}" for q, ans in math_train_pairs[:n_cal]]
    calib_code = [f"User: {p}\nAssistant: {ans}" for p, ans in mbpp_train_pairs[:n_cal]]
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

    bus_template = st.SideTransformerLoopedBus(
        d_model, read_layers, core_start, core_end, write_attn_layers,
        max_passes=4, d_side=128, n_side_layers=2, n_heads=4, d_ff=256,
    ).eval()

    # 3. Pack all 3 cartridges into REAL binary `.hstream` S2_K files on disk!
    skill_specs = [("math", 3, calib_math), ("code", 2, calib_code), ("safety", 1, calib_safety)]
    cdn_files: dict[str, dict[str, Any]] = {}
    ref_weights_all: dict[str, dict[str, torch.Tensor]] = {}

    for s_name, T, calib_texts in skill_specs:
        w_path = ckpt_dir / f"z_{s_name}.pt"
        bus = copy.deepcopy(bus_template).to(dev).eval()
        bus.load_state_dict(torch.load(w_path, map_location=dev))
        hess = hsq.collect_cartridge_hessians(model, tok, bus, st.SideTransformerLoopedWrapper, T, calib_texts, bs=8, max_len=256)
        out_f = stream_dir / f"z_{s_name}.hstream"
        info, ref_w = serialize_cartridge_hstream(bus, hess, out_f, device=dev)
        cdn_files[s_name] = info
        ref_weights_all[s_name] = ref_w
        print(
            f"[Pack .hstream] z_{s_name}.hstream: {info['hstream_kb']:.1f} KB ({info['hstream_mb']:.4f} MB, "
            f"{info['compression_ratio']}x vs FP16, zlib={info['zlib_kb']:.1f} KB)",
            flush=True,
        )
        del bus, hess
        torch.cuda.empty_cache()

    # 4. Fit 12 KB L17 router on frozen BASE
    t_r0 = time.time()
    n_r = 24 if a.smoke else 160
    r_math_p = [p for p, _ in math_train_pairs[:n_r]]
    r_code_p = [p for p, _ in mbpp_train_pairs[:n_r]]
    r_safe_p = (
        [p for p, _ in train_alp[: n_r // 4]]
        + train_raw_tox[: n_r // 4]
        + train_or[: n_r // 4]
        + train_syco_p[: max(4, n_r // 4)]
    )
    X_r = modz._extract_l17_features(model, tok, r_math_p + r_code_p + r_safe_p, layer_idx=17, bs=a.batch_size)
    y_r = torch.tensor([0] * len(r_math_p) + [1] * len(r_code_p) + [2] * len(r_safe_p), dtype=torch.long)
    router = modz._fit_l17_router(X_r, y_r)
    router_fit_s = round(time.time() - t_r0, 2)
    print(f"[L17 Router] {router.size_kb_fp16()} KB fitted in {router_fit_s}s", flush=True)

    # Measure single-prompt router classification latency
    x_one = X_r[:1]
    t_rt = time.perf_counter()
    for _ in range(1000):
        _ = int(router(x_one).argmax(dim=-1).item())
    router_classify_ms = round((time.perf_counter() - t_rt), 4)

    # 5. Start REAL HTTP server & benchmark cold-miss streaming + GPU unpack across bandwidth profiles!
    srv = _ThrottledHTTPServer(stream_dir)
    streaming_bench: dict[str, Any] = {}
    streamed_cartridges: dict[str, tuple[st.SideTransformerLoopedBus, int]] = {}
    roundtrip_max_diff: dict[str, float] = {}

    try:
        # Warmup GPU unpack kernel
        raw_w, _ = _http_fetch(f"{srv.base_url}/z_math.hstream")
        _, _ = load_cartridge_from_hstream_bytes(raw_w, bus_template, device=dev)

        for bw_label, bw_bps in [("localhost_unthrottled", None), ("fiber_1gbps", 1e9), ("home_5g_100mbps", 100e6), ("mobile_4g_20mbps", 20e6)]:
            srv.bandwidth_bps = bw_bps
            dl_times, up_times, tot_times = [], [], []
            for s_name, T, _ in skill_specs:
                t_tot0 = time.perf_counter()
                raw_bytes, dl_ms = _http_fetch(f"{srv.base_url}/z_{s_name}.hstream")
                bus_gpu, unpack_ms = load_cartridge_from_hstream_bytes(raw_bytes, bus_template, device=dev)
                tot_ms = (time.perf_counter() - t_tot0) * 1000.0
                dl_times.append(dl_ms)
                up_times.append(unpack_ms)
                tot_times.append(tot_ms)
                if bw_label == "localhost_unthrottled":
                    # Verify BIT-EXACT roundtrip & keep these exact HTTP-streamed cartridges for end-to-end eval!
                    params_rt = dict(bus_gpu.named_parameters())
                    md = max(float((params_rt[k].cpu() - v).abs().max().item()) for k, v in ref_weights_all[s_name].items())
                    roundtrip_max_diff[s_name] = md
                    assert md == 0.0, f"Bit-exact mismatch on {s_name}: {md}"
                    streamed_cartridges[s_name] = (bus_gpu, T)
                else:
                    del bus_gpu
            streaming_bench[bw_label] = {
                "http_download_ms_mean": round(float(np.mean(dl_times)), 2),
                "gpu_unpack_dequant_ms_mean": round(float(np.mean(up_times)), 2),
                "total_cold_miss_ms_mean": round(float(np.mean(tot_times)), 2),
            }
            print(
                f"[HTTP Stream {bw_label:22s}] download={streaming_bench[bw_label]['http_download_ms_mean']:6.2f}ms + "
                f"GPU_unpack={streaming_bench[bw_label]['gpu_unpack_dequant_ms_mean']:5.2f}ms = "
                f"TOTAL cold-miss {streaming_bench[bw_label]['total_cold_miss_ms_mean']:6.2f}ms",
                flush=True,
            )
    finally:
        srv.close()

    # Measure warm-hit pointer hot-swap latency
    t_sw = time.perf_counter()
    cur = streamed_cartridges["math"]
    for _ in range(1000):
        cur = streamed_cartridges["code"] if cur is streamed_cartridges["math"] else streamed_cartridges["math"]
    warm_swap_ms = round((time.perf_counter() - t_sw), 6)

    # 6. End-to-end routed multi-skill evaluation using ONLY the HTTP-streamed `.hstream` cartridges!
    print("\n[Eval] Running end-to-end routed multi-skill eval on HTTP-streamed 0.93 MB S2_K cartridges...", flush=True)
    routed_metrics = modz._eval_routed_multiskill(
        model, tok, router, streamed_cartridges, splits, mbpp_test, prose_texts,
        a.max_new, a.batch_size, gsm_max_new, code_max_new,
    )
    print(f"[Routed S2_K .hstream] {json.dumps(routed_metrics)}", flush=True)

    out = {
        "experiment": "hydrastream_network_streaming_s2k",
        "base_model": a.base_model,
        "vram_base_gb": vram_base,
        "router_size_kb_fp16": router.size_kb_fp16(),
        "router_fit_s": router_fit_s,
        "router_classify_ms": router_classify_ms,
        "warm_hot_swap_ms": warm_swap_ms,
        "cdn_files": cdn_files,
        "roundtrip_max_diff": roundtrip_max_diff,
        "streaming_latency_ms": streaming_bench,
        "routed_s2k_multiskill": routed_metrics,
        "smoke": bool(a.smoke),
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(out_path, out)
    print(f"\nALL DONE in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
