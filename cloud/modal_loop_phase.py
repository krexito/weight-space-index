"""Run scripts/experiment_loop_phase.py on Modal (phase vs untrained-slot test on the saved z_math cartridge).

    python -m modal run cloud/modal_loop_phase.py --smoke   # 8 GSM8K answers, T=1..5 (~2-3 min)
    python -m modal run cloud/modal_loop_phase.py           # 80 answers, T=1..9, 4 variants

Same image spec as cloud/modal_marlin_zshield.py (Modal reuses the cached build). Result JSON in volume wsi-runs at
editformer/loop_phase_<tag>.json. 30 min cap on L4 or A10G.
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
CKPT = "/vol/editformer/results_qwen3b_modular_z_transformers_ckpt/z_math.pt"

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
app = modal.App("wsi-loop-phase", image=image)


@app.function(gpu=["L4", "A10G"], volumes={"/vol": vol}, timeout=30 * 60)
def run(smoke: bool = False) -> str:
    import subprocess
    import sys
    import threading

    out = f"/vol/editformer/loop_phase_{'smoke' if smoke else 'full'}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    cmd = [sys.executable, "-u", "/root/wsi/scripts/experiment_loop_phase.py", "--ckpt", CKPT, "--out", out] + (
        ["--smoke"] if smoke else [])
    stop = threading.Event()
    threading.Thread(target=lambda: [vol.commit() for _ in iter(lambda: stop.wait(60), True)], daemon=True).start()
    rc = subprocess.run(cmd, cwd="/root/wsi").returncode
    stop.set()
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"failed (rc={rc})")
    return out


@app.local_entrypoint()
def main(smoke: bool = False):
    print("result in volume wsi-runs:", run.remote(smoke))
