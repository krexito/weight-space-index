"""Modal launcher for Continual RSI Skill Cultivation + Plug-In `HydraStream` Cartridges on `Qwen/Qwen2.5-3B`.

Usage:
  modal run cloud/modal_hydrastream_continual_rsi.py --smoke
  modal run --detach cloud/modal_hydrastream_continual_rsi.py --spawn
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
app = modal.App("wsi-hydrastream-continual-rsi", image=image)


@app.function(gpu=["L40S", "A10G"], volumes={"/vol": vol}, timeout=60 * 60)
def run(smoke: bool = False, n_batches_gen: int = 12, curriculum_4gen: bool = False, scale_mbpp: bool = False, group_size: int = 4) -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/editformer", exist_ok=True)
    if scale_mbpp:
        base_tag = "hydrastream_scale_mbpp_g8"
    elif curriculum_4gen:
        base_tag = "hydrastream_curriculum_4gen_mbpp"
    else:
        base_tag = "hydrastream_continual_rsi"
    tag = f"{base_tag}_smoke" if smoke else f"results_{base_tag}"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_hydrastream_continual_rsi.py",
        "--out",
        out,
        "--ckpt-dir",
        f"/vol/editformer/{tag}_ckpt",
        "--n-batches-gen",
        str(n_batches_gen),
        "--G",
        str(group_size),
    ] + (["--smoke"] if smoke else []) + (["--curriculum-4gen"] if curriculum_4gen else []) + (["--scale-mbpp"] if scale_mbpp else [])

    stop = threading.Event()
    threading.Thread(target=lambda: [vol.commit() for _ in iter(lambda: stop.wait(60), True)], daemon=True).start()
    rc = subprocess.run(cmd, cwd="/root/wsi").returncode
    stop.set()
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"failed (rc={rc})")
    return out


@app.local_entrypoint()
def main(smoke: bool = False, n_batches_gen: int = 12, spawn: bool = False, curriculum_4gen: bool = False, scale_mbpp: bool = False, group_size: int = 4):
    if spawn:
        fc = run.spawn(smoke=smoke, n_batches_gen=n_batches_gen, curriculum_4gen=curriculum_4gen, scale_mbpp=scale_mbpp, group_size=group_size)
        print("spawned call_id:", fc.object_id)
    else:
        print("result in volume wsi-runs:", run.remote(smoke=smoke, n_batches_gen=n_batches_gen, curriculum_4gen=curriculum_4gen, scale_mbpp=scale_mbpp, group_size=group_size))
