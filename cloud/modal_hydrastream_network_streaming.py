"""Modal launcher for End-to-End Network Streaming of Sub-1 MB Binary `.hstream` (`S2_K`) Cartridges.

Usage:
  modal run --detach cloud/modal_hydrastream_network_streaming.py::run
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "transformers==4.51.3",
        "accelerate",
        "bitsandbytes",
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
app = modal.App("wsi-hydrastream-network-stream", image=image)
CKPT = "/vol/editformer/results_qwen3b_modular_z_transformers_ckpt"


@app.function(gpu=["L4", "A10G"], volumes={"/vol": vol}, timeout=60 * 60)
def run(smoke: bool = False) -> str:
    import subprocess
    import sys
    import threading

    tag = "results_hydrastream_network_streaming_smoke" if smoke else "results_hydrastream_network_streaming"
    out = f"/vol/editformer/{tag}.json"
    stream_dir = "/vol/editformer/hstream_cdn_s2k"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_hydrastream_network_streaming.py",
        "--ckpt-dir",
        CKPT,
        "--stream-dir",
        stream_dir,
        "--out",
        out,
        "--batch-size",
        "80",
        "--max-new",
        "16" if smoke else "64",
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
