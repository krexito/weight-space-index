"""Modal launcher for Ouro-2.6B Pure GRPO (200 rollouts) vs SFT (7.5k) vs SFT+GRPO (200 rollouts).

Usage:
  modal run --detach cloud/modal_ouro_grpo200_and_sft_grpo.py::run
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
app = modal.App("wsi-ouro-grpo200-sft", image=image)


@app.function(gpu="L40S", volumes={"/vol": vol}, timeout=60 * 60)
def run(smoke: bool = False) -> str:
    import subprocess
    import sys
    import threading

    tag = "results_ouro_grpo200_sft_smoke" if smoke else "results_ouro_grpo200_sft"
    out = f"/vol/editformer/{tag}.json"
    ckpt = f"/vol/editformer/{tag}_ckpt"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_ouro_grpo200_and_sft_grpo.py",
        "--ckpt-dir",
        ckpt,
        "--out",
        out,
        "--gen-bs",
        "32",
        "--gsm-max-new",
        "16" if smoke else "160",
    ]
    if smoke:
        cmd.append("--smoke")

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
