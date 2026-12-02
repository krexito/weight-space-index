"""Modal launcher for `TTT-HydraStream-RSI` (Online Recursive Unsupervised TTT `Gen 0 -> Gen 3` on `Qwen/Qwen2.5-3B`).

Usage:
  python -m modal run --detach cloud/modal_hydrastream_ttt_rsi.py --spawn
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
app = modal.App("wsi-hydrastream-ttt-rsi", image=image)


@app.function(gpu=["L40S", "A10G"], volumes={"/vol": vol}, timeout=35 * 60)
def run(smoke: bool = False, n_gens: int = 3, n_per_gen: int = 24, n_eval: int = 60) -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/editformer", exist_ok=True)
    tag = "hydrastream_ttt_rsi_smoke" if smoke else "results_hydrastream_ttt_rsi"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_hydrastream_ttt_rsi.py",
        "--out",
        out,
        "--n-gens",
        str(n_gens),
        "--n-per-gen",
        str(n_per_gen),
        "--n-eval",
        str(n_eval),
    ] + (["--smoke"] if smoke else [])

    stop = threading.Event()
    threading.Thread(target=lambda: [vol.commit() for _ in iter(lambda: stop.wait(60), True)], daemon=True).start()
    rc = subprocess.run(cmd, cwd="/root/wsi").returncode
    stop.set()
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"failed (rc={rc})")
    return out


@app.local_entrypoint()
def main(smoke: bool = False, n_gens: int = 3, n_per_gen: int = 24, n_eval: int = 60, spawn: bool = False):
    if spawn:
        fc = run.spawn(smoke=smoke, n_gens=n_gens, n_per_gen=n_per_gen, n_eval=n_eval)
        print("spawned call_id:", fc.object_id)
    else:
        print("result in volume wsi-runs:", run.remote(smoke=smoke, n_gens=n_gens, n_per_gen=n_per_gen, n_eval=n_eval))
