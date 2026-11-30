"""Run scripts/experiment_zbus_vs_lora.py on Modal (z bus vs LoRA, same data/steps, Qwen2.5-3B BASE 4-bit).

    python -m modal run cloud/modal_zbus_vs_lora.py --smoke   # 6 steps, 8 test problems
    python -m modal run cloud/modal_zbus_vs_lora.py           # 360 steps per arm, 80 test problems

Same image spec as cloud/modal_marlin_zshield.py (Modal reuses the cached build). Result JSON in volume wsi-runs at
editformer/zbus_vs_lora_<tag>.json (per-arm checkpoints next to it). 60 min cap on L4 or A10G.
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential")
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
        "ninja",
    )
    .env({"TORCH_CUDA_ARCH_LIST": "8.0;8.6;8.9", "CC": "gcc", "CXX": "g++", "LDSHARED": "g++ -shared"})
    .run_commands("pip install --no-build-isolation git+https://github.com/IST-DASLab/marlin.git")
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
app = modal.App("wsi-zbus-vs-lora", image=image)


@app.function(gpu=["L4", "A10G"], volumes={"/vol": vol}, timeout=60 * 60)
def run(smoke: bool = False, r8: bool = False, reg: bool = False) -> str:
    import subprocess
    import sys
    import threading

    tag = "smoke" if smoke else "full"
    out = f"/vol/editformer/zbus_vs_lora_{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    cmd = [sys.executable, "-u", "/root/wsi/scripts/experiment_zbus_vs_lora.py", "--out", out,
           "--ckpt-dir", f"/vol/editformer/zbus_vs_lora_{tag}_ckpt"] + (["--smoke"] if smoke else []) + (
        ["--r8"] if r8 else []) + (["--reg"] if reg else [])
    stop = threading.Event()
    threading.Thread(target=lambda: [vol.commit() for _ in iter(lambda: stop.wait(60), True)], daemon=True).start()
    rc = subprocess.run(cmd, cwd="/root/wsi").returncode
    stop.set()
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"failed (rc={rc})")
    return out


@app.local_entrypoint()
def main(smoke: bool = False, r8: bool = False, reg: bool = False):
    print("result in volume wsi-runs:", run.remote(smoke, r8, reg))
