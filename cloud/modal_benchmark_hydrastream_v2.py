"""Modal launcher for Comprehensive Benchmark of `HydraStream-2D` Dense v2 vs Swarm v2 (~4 min on L4/A10G).

Usage:
  modal run cloud/modal_benchmark_hydrastream_v2.py::run
  modal run cloud/modal_benchmark_hydrastream_v2.py::run --smoke
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "transformers==4.51.3",
        "datasets",
        "huggingface_hub",
        "hf_transfer",
        "numpy",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": "/vol/hf",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(ROOT / "scripts", "/root/wsi/scripts", ignore=["__pycache__"])
)

vol = modal.Volume.from_name("wsi-runs", create_if_missing=True)
app = modal.App("wsi-benchmark-hydrastream-v2", image=image)


@app.function(gpu=["L4", "A10G"], volumes={"/vol": vol}, timeout=25 * 60)
def run(smoke: bool = False) -> str:
    import subprocess
    import sys

    tag = "results_benchmark_hydrastream_v2_smoke" if smoke else "results_benchmark_hydrastream_v2"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/benchmark_hydrastream_v2.py",
        "--dense-ckpt",
        "/vol/editformer/v2_4xa100/hydrastream_2d_dense_v2.pt",
        "--swarm-ckpt",
        "/vol/editformer/v2_4xa100/hydrastream_2d_swarm_v2.pt",
        "--out",
        out,
    ]
    if smoke:
        cmd.append("--smoke")

    rc = subprocess.run(cmd, cwd="/root/wsi").returncode
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"benchmark failed (rc={rc})")
    return open(out, encoding="utf-8").read()
