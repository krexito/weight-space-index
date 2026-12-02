"""Modal launcher for Native `50% T=1` Tree Self-Spec on `HydraStream-2D` (~2-3 min on L4/A10G).

Usage:
  modal run cloud/modal_hydrastream_2d_native_tree.py::run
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
app = modal.App("wsi-hydrastream-2d-native-tree", image=image)


@app.function(gpu=["L4", "A10G"], volumes={"/vol": vol}, timeout=20 * 60)
def run(smoke: bool = False) -> str:
    import subprocess
    import sys

    tag = "results_hydrastream_2d_native_tree_smoke" if smoke else "results_hydrastream_2d_native_tree"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_hydrastream_2d_native_tree.py",
        "--out",
        out,
    ]
    if smoke:
        cmd.append("--smoke")

    rc = subprocess.run(cmd, cwd="/root/wsi").returncode
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"experiment failed (rc={rc})")
    return open(out, encoding="utf-8").read()
