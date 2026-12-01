"""Modal launcher for Step 2: Real 2.7B HydraStream-2D Pre-Training Benchmark on 1x H100 (~3 min, ~$0.18).

Usage:
  modal run --detach cloud/modal_hydrastream_2d_27b_pretrain_bench.py::run
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "liger-kernel",
        "numpy",
    )
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": "/root/wsi/scripts:/root/wsi",
        }
    )
    .add_local_dir(ROOT / "wsi", "/root/wsi/wsi", ignore=["__pycache__"])
    .add_local_dir(ROOT / "scripts", "/root/wsi/scripts", ignore=["__pycache__"])
)

vol = modal.Volume.from_name("wsi-runs", create_if_missing=True)
app = modal.App("wsi-hydrastream-2d-27b-bench", image=image)


@app.function(gpu="H100", volumes={"/vol": vol}, timeout=20 * 60)
def run(smoke: bool = False) -> str:
    import subprocess
    import sys

    tag = "results_hydrastream_2d_27b_pretrain_smoke" if smoke else "results_hydrastream_2d_27b_pretrain"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_hydrastream_2d_27b_pretrain_bench.py",
        "--bs",
        "4",
        "--seq-len",
        "2048",
        "--out",
        out,
    ]
    if smoke:
        cmd.append("--smoke")

    rc = subprocess.run(cmd, cwd="/root/wsi").returncode
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"experiment failed (rc={rc})")
    return open(out, encoding="utf-8").read()
