"""Modal launcher for HydraStream-2D Cooldown-Only Top-64 KL (~3-4 min on L4/A10G).

Usage:
  modal run --detach cloud/modal_hydrastream_2d_kl_cooldown.py::run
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
app = modal.App("wsi-hydrastream-2d-kl-cooldown", image=image)


@app.function(gpu=["L4", "A10G"], volumes={"/vol": vol}, timeout=30 * 60)
def run(smoke: bool = False) -> str:
    import subprocess
    import sys
    import threading

    tag = "results_hydrastream_2d_kl_cooldown_smoke" if smoke else "results_hydrastream_2d_kl_cooldown"
    out = f"/vol/editformer/{tag}.json"
    ckpt = f"/vol/editformer/{tag}_ckpt"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_hydrastream_2d_kl_cooldown.py",
        "--base-ckpt",
        "/vol/editformer/results_hydrastream_2d_amplify_ckpt/hydra2d_T4_standard.pt",
        "--ckpt-dir",
        ckpt,
        "--out",
        out,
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
