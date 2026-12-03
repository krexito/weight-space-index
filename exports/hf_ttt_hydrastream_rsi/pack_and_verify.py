"""Pack downloaded TTT-HydraStream-RSI cartridges to compact FP16, copy JSON results, and verify strict=True loading."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import hydrastream_cartridge as hc  # noqa: E402


SPECS = [
    (
        "ouro26b_gsm8k_gen3.pt",
        "ouro26b_gsm8k_ttt_rsi_fp16.pt",
        {
            "base_model": "ByteDance/Ouro-2.6B",
            "mode": "ouro_looped",
            "benchmark": "GSM8K (0 labels)",
            "metric": "40.0% -> 71.7% (+31.7 pts, 21w/2l)",
            "d_model": 2048,
            "n_read_taps": 2,
            "n_write_passes": 2,
            "read_passes": [0, 1],
            "write_passes": [2, 3],
            "write_attn_layers": [15, 23, 31, 39, 45],
        },
    ),
    (
        "ouro26b_math500_gen3.pt",
        "ouro26b_math500_ttt_rsi_fp16.pt",
        {
            "base_model": "ByteDance/Ouro-2.6B",
            "mode": "ouro_looped",
            "benchmark": "MATH-500 (0 labels)",
            "metric": "8.75% -> 31.25% (+22.5 pts, 20w/2l, 32/32 100% purity)",
            "d_model": 2048,
            "n_read_taps": 2,
            "n_write_passes": 2,
            "read_passes": [0, 1],
            "write_passes": [2, 3],
            "write_attn_layers": [15, 23, 31, 39, 45],
        },
    ),
    (
        "ouro26b_mbpp_gen1.pt",
        "ouro26b_mbpp_ttt_rsi_fp16.pt",
        {
            "base_model": "ByteDance/Ouro-2.6B",
            "mode": "ouro_looped",
            "benchmark": "MBPP Python Code (0 real tests)",
            "metric": "70.0% -> 75.0% (+5.0 pts, 4w/0l)",
            "d_model": 2048,
            "n_read_taps": 2,
            "n_write_passes": 2,
            "read_passes": [0, 1],
            "write_passes": [2, 3],
            "write_attn_layers": [15, 23, 31, 39, 45],
        },
    ),
    (
        "llama32_math500_gen2.pt",
        "llama32_3b_math500_ttt_rsi_fp16.pt",
        {
            "base_model": "unsloth/Llama-3.2-3B-Instruct",
            "mode": "dense_split",
            "benchmark": "MATH-500 (0 labels)",
            "metric": "25.0% -> 31.25% (+6.25 pts, 6w/1l)",
            "d_model": 3072,
            "n_read_taps": 4,
            "n_write_passes": 1,
            "read_layers": [0, 4, 9, 13],
            "write_attn_layers": [14, 17, 20, 23, 26],
        },
    ),
]

RESULT_FILES = [
    "results_ouro_ttt_rsi.json",
    "results_ouro_ttt_rsi_v2_safe.json",
    "results_ouro_ttt_rsi_math500.json",
    "results_ouro_ttt_rsi_mbpp.json",
    "results_llama32_ttt_rsi_math500.json",
    "results_ouro_distill_plus_ttt_math500.json",
]


def main() -> None:
    packed = 0
    for raw_name, out_name, meta in SPECS:
        rp = HERE / "raw" / raw_name
        op = HERE / "cartridges" / out_name
        if not rp.exists():
            print(f"[SKIP] Missing raw checkpoint: {rp.name}")
            continue
        info = hc.pack_fp16_cartridge(rp, op, meta)
        cart, _ = hc.load_cartridge(op, device="cpu")
        print(f"[PASS] {op.name}: {info['size_mb']:.3f} MB ({info['n_tensors']} tensors, fp16={cart.size_mb_fp16():.3f} MB)")
        packed += 1

    res_dir = HERE / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    for fn in RESULT_FILES:
        src = ROOT / "benchmarks" / "editformer" / fn
        if src.exists():
            shutil.copy2(src, res_dir / fn)
            print(f"[COPY] results/{fn}")

    print(f"\nDone: {packed} cartridge(s) packed & verified strict=True.")


if __name__ == "__main__":
    main()
