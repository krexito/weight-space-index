"""Boundary test for the z-bus L17 router on Modal (L4). Reuses the cartridges of the original modular run.

  python -m modal run cloud/modal_zbus_boundary.py --smoke   # ~3-5 min
  python -m modal run cloud/modal_zbus_boundary.py           # ~20-30 min, ~$0.4

Same library versions as cloud/modal_marlin_zshield.py (where the cartridges were trained), without Marlin.
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "transformers==4.51.3", "accelerate", "bitsandbytes", "datasets", "huggingface_hub",
                 "hf_transfer", "numpy", "pandas", "pyarrow", "packaging")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1",
          "PYTHONPATH": "/root/wsi/scripts:/root/wsi"})
    .add_local_dir(ROOT / "wsi", "/root/wsi/wsi", ignore=["__pycache__"])
    .add_local_dir(ROOT / "wsr" / "wsr", "/root/wsi/wsr", ignore=["__pycache__"])
    .add_local_dir(ROOT / "scripts", "/root/wsi/scripts", ignore=["__pycache__"])
)
vol = modal.Volume.from_name("wsi-runs", create_if_missing=True)
app = modal.App("wsi-zbus-boundary", image=image)
CKPT = "/vol/editformer/results_qwen3b_modular_z_transformers_ckpt"


@app.function(gpu="L4", volumes={"/vol": vol}, timeout=60 * 60)
def run(smoke: bool = False) -> str:
    import subprocess
    import sys
    import threading

    tag = "zbus_router_boundary_smoke" if smoke else "zbus_router_boundary"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    cmd = [sys.executable, "-u", "/root/wsi/scripts/eval_zbus_router_boundary.py", "--ckpt-dir", CKPT, "--out", out,
           "--work", f"/vol/editformer/{tag}_work", "--batch-size", "32", "--max-new", "16" if smoke else "64"]
    cmd += ["--smoke"] if smoke else []
    stop = threading.Event()
    threading.Thread(target=lambda: [vol.commit() for _ in iter(lambda: stop.wait(60), True)], daemon=True).start()
    rc = subprocess.run(cmd, cwd="/root/wsi").returncode
    stop.set()
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"failed (rc={rc})")
    return open(out).read()


@app.local_entrypoint()
def main(smoke: bool = False):
    txt = run.remote(smoke=smoke)
    dst = ROOT / "benchmarks" / "editformer" / ("zbus_router_boundary_smoke.json" if smoke else "zbus_router_boundary.json")
    dst.write_text(txt, encoding="utf-8")
    print(f"saved {dst}")
