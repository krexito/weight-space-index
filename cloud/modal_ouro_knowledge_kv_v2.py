"""Modal launcher for `HydraStream-KV v2` (`OuroKVAttnMLPBus`, Post-KV Attn/MLP + Base Attn&MLP Writers).

Usage:
  python -m modal run --detach cloud/modal_ouro_knowledge_kv_v2.py --spawn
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
        "bitsandbytes",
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
app = modal.App("wsi-ouro-knowledge-kv-v2", image=image)


@app.function(gpu=["L40S", "A10G"], volumes={"/vol": vol}, timeout=45 * 60)
def run(smoke: bool = False, steps: int = 320, n_slots: int = 256) -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/editformer", exist_ok=True)
    tag = "ouro_knowledge_kv_v2_smoke" if smoke else "results_ouro_knowledge_kv_v2"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_ouro_knowledge_kv_v2.py",
        "--out",
        out,
        "--steps",
        str(steps),
        "--n-slots",
        str(n_slots),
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
def main(smoke: bool = False, steps: int = 320, n_slots: int = 256, spawn: bool = False):
    if spawn:
        fc = run.spawn(smoke=smoke, steps=steps, n_slots=n_slots)
        print("spawned call_id:", fc.object_id)
    else:
        print("result in volume wsi-runs:", run.remote(smoke=smoke, steps=steps, n_slots=n_slots))
