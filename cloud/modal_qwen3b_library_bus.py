"""Modal L4 launcher for `CosineTopKRouter` + 3-Skill Cartridges on frozen 4-bit `Qwen/Qwen2.5-3B`.

Usage:
  modal run cloud/modal_qwen3b_library_bus.py::run --smoke
  modal run --detach cloud/modal_qwen3b_library_bus.py::run
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "transformers==4.51.3",
        "bitsandbytes",
        "accelerate",
        "datasets",
        "pandas",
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
    .add_local_dir(ROOT / "wsi", "/root/wsi/wsi", ignore=["__pycache__"])
    .add_local_dir(ROOT / "wsr", "/root/wsi/wsr", ignore=["__pycache__"])
    .add_local_dir(ROOT / "scripts", "/root/wsi/scripts", ignore=["__pycache__"])
)

vol = modal.Volume.from_name("wsi-runs", create_if_missing=True)
app = modal.App("wsi-qwen3b-library-bus", image=image)


@app.function(gpu="L4", volumes={"/vol": vol}, timeout=60 * 60)
def run(smoke: bool = False) -> str:
    import subprocess
    import sys
    import threading

    tag = "results_qwen3b_library_bus_smoke" if smoke else "results_qwen3b_library_bus"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_qwen3b_library_bus.py",
        "--out",
        out,
    ]
    if smoke:
        cmd.append("--smoke")
    else:
        cmd.extend(["--max-new", "192"])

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
