"""Modal launcher for 3rd-family `TTT-HydraStream-RSI` (`unsloth/Llama-3.2-3B-Instruct`, `MATH-500`, 0 labels).

Usage:
  modal run --detach cloud/modal_llama32_ttt_rsi_math500.py::run
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "transformers==4.54.1",
        "accelerate",
        "liger-kernel",
        "datasets",
        "huggingface_hub",
        "hf_transfer",
        "numpy",
        "pandas",
        "pyarrow",
        "packaging",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": "/vol/hf",
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": "/root/wsi/scripts:/root/wsi",
        }
    )
    .add_local_dir(ROOT / "wsi", "/root/wsi/wsi", ignore=["__pycache__"])
    .add_local_dir(ROOT / "wsr" / "wsr", "/root/wsi/wsr", ignore=["__pycache__"])
    .add_local_dir(ROOT / "scripts", "/root/wsi/scripts", ignore=["__pycache__"])
)

vol = modal.Volume.from_name("wsi-runs", create_if_missing=True)
app = modal.App("wsi-llama32-ttt-rsi-math500", image=image)


@app.function(gpu="L40S", volumes={"/vol": vol}, timeout=45 * 60)
def run(smoke: bool = False) -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/editformer", exist_ok=True)
    tag = "results_llama32_ttt_rsi_math500_smoke" if smoke else "results_llama32_ttt_rsi_math500"
    out = f"/vol/editformer/{tag}.json"
    ckpt = f"/vol/editformer/{tag}_ckpt"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_llama32_ttt_rsi_math500.py",
        "--out",
        out,
        "--ckpt-dir",
        ckpt,
    ] + (["--smoke"] if smoke else [])

    stop = threading.Event()
    threading.Thread(
        target=lambda: [vol.commit() for _ in iter(lambda: stop.wait(60), True)],
        daemon=True,
    ).start()
    rc = subprocess.run(cmd, cwd="/root/wsi").returncode
    stop.set()
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"experiment failed (rc={rc})")
    return open(out, encoding="utf-8").read()
