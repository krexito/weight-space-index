"""Modal launcher for Native From-Scratch `HydraStream-2D-Swarm` (`K=4, top-2`, iso-FLOPs vs `HydraStream-2D`).

Usage:
  modal run --detach cloud/modal_hydrastream_2d_swarm_scratch.py --spawn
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
            "PYTHONPATH": "/root/wsi/scripts:/root/wsi",
        }
    )
    .add_local_dir(ROOT / "wsi", "/root/wsi/wsi", ignore=["__pycache__"])
    .add_local_dir(ROOT / "scripts", "/root/wsi/scripts", ignore=["__pycache__"])
)

vol = modal.Volume.from_name("wsi-runs", create_if_missing=True)
app = modal.App("wsi-hydrastream-2d-swarm-scratch", image=image)


@app.function(gpu=["L40S", "A10G"], volumes={"/vol": vol}, timeout=45 * 60)
def run(smoke: bool = False, steps: int = 2000, n_agents: int = 4) -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/editformer", exist_ok=True)
    tag = "hydrastream_2d_swarm_scratch_smoke" if smoke else "results_hydrastream_2d_swarm_scratch"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_hydrastream_2d_swarm_scratch.py",
        "--out",
        out,
        "--ckpt-dir",
        f"/vol/editformer/{tag}_ckpt",
        "--steps",
        str(steps),
        "--n-agents",
        str(n_agents),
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
def main(smoke: bool = False, steps: int = 2000, n_agents: int = 4, spawn: bool = False):
    if spawn:
        fc = run.spawn(smoke=smoke, steps=steps, n_agents=n_agents)
        print("spawned call_id:", fc.object_id)
    else:
        print("result in volume wsi-runs:", run.remote(smoke=smoke, steps=steps, n_agents=n_agents))
