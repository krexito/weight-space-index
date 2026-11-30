"""Run scripts/experiment_ouro_loop_phase.py on Modal (Ouro-2.6B exits after passes 1..8 + phase telemetry).

    python -m modal run cloud/modal_ouro_loop_phase.py --smoke   # 8 GSM8K, 12 ARC, 6 wiki
    python -m modal run cloud/modal_ouro_loop_phase.py           # 300 GSM8K, 600 ARC-Challenge, 60 wiki

Ouro remote code needs transformers==4.54.1 and use_cache=False (findings: Looped Transformer X-Ray).
Result JSON in volume wsi-runs at ouro_loop_phase/<tag>.json. 30 min cap on L4 (A10G fallback).
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "transformers==4.54.1", "accelerate", "datasets", "huggingface_hub", "hf_transfer",
                 "numpy", "pandas", "pyarrow")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_file(ROOT / "scripts" / "experiment_ouro_loop_phase.py", "/root/experiment_ouro_loop_phase.py")
)
vol = modal.Volume.from_name("wsi-runs", create_if_missing=True)
app = modal.App("wsi-ouro-loop-phase", image=image)


@app.function(gpu=["L4", "A10G"], volumes={"/vol": vol}, timeout=30 * 60)
def run(smoke: bool = False) -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/ouro_loop_phase", exist_ok=True)
    out = f"/vol/ouro_loop_phase/{'smoke' if smoke else 'full'}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    cmd = [sys.executable, "-u", "/root/experiment_ouro_loop_phase.py", "--out", out] + (["--smoke"] if smoke else [])
    stop = threading.Event()
    threading.Thread(target=lambda: [vol.commit() for _ in iter(lambda: stop.wait(60), True)], daemon=True).start()
    rc = subprocess.run(cmd, cwd="/root").returncode
    stop.set()
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"failed (rc={rc})")
    return out


@app.local_entrypoint()
def main(smoke: bool = False):
    print("result in volume wsi-runs:", run.remote(smoke))
