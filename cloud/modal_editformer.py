"""Run Phase 2 EditFormer real-English experiment on Modal L4/A10G (~5-8 min, ~$0.15).

  python -m modal run cloud/modal_editformer.py --smoke    # ~30s production-batch smoke test
  python -m modal run cloud/modal_editformer.py            # full ~18M English TinyStories + OR-Bench run
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.10.0",
        "transformers==5.23.0",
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
app = modal.App("wsi-editformer-phase2", image=image)


@app.function(gpu=["L4", "A10G"], volumes={"/vol": vol}, timeout=30 * 60)
def run(smoke: bool = False, pre_steps: int = 1200, post_steps: int = 600) -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/editformer", exist_ok=True)
    tag = "phase2_smoke" if smoke else "phase2_v2_toxic_balance"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])

    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_editformer_real_text.py",
        "--out",
        out,
        "--batch-size",
        "64",
        "--pre-steps",
        "40" if smoke else str(pre_steps),
        "--post-steps",
        "20" if smoke else str(post_steps),
        "--max-new",
        "16" if smoke else "48",
        "--n-stories",
        "500" if smoke else "4000",
    ] + (["--limit-eval", "32"] if smoke else [])

    stop = threading.Event()
    threading.Thread(target=lambda: [vol.commit() for _ in iter(lambda: stop.wait(60), True)], daemon=True).start()
    rc = subprocess.run(cmd, cwd="/root/wsi").returncode
    stop.set()
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"failed (rc={rc})")
    return out


@app.function(gpu=["L4", "A10G"], volumes={"/vol": vol}, timeout=35 * 60)
def run_zshield(smoke: bool = False, bits: int = 3, steps: int = 180) -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/editformer", exist_ok=True)
    tag = f"qwen3b_q{bits}_zshield_smoke" if smoke else f"qwen3b_q{bits}_zshield_v3_sweep"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_qwen3b_quant_zshield.py",
        "--out",
        out,
        "--bits",
        str(bits),
        "--steps",
        str(steps),
        "--max-new",
        "16" if smoke else "64",
        "--batch-size",
        "32",
    ] + (["--smoke"] if smoke else [])

    stop = threading.Event()
    threading.Thread(target=lambda: [vol.commit() for _ in iter(lambda: stop.wait(60), True)], daemon=True).start()
    rc = subprocess.run(cmd, cwd="/root/wsi").returncode
    stop.set()
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"failed (rc={rc})")
    return out


@app.function(gpu=["L4", "A10G"], volumes={"/vol": vol}, timeout=35 * 60)
def run_nf4_routed(smoke: bool = False, steps: int = 260) -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/editformer", exist_ok=True)
    tag = "qwen3b_nf4_routed_zshield_smoke" if smoke else "qwen3b_nf4_routed_zshield_full"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_qwen3b_nf4_routed_zshield.py",
        "--out",
        out,
        "--steps",
        str(steps),
        "--max-new",
        "16" if smoke else "64",
        "--batch-size",
        "32",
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
def main(smoke: bool = False, pre_steps: int = 1200, post_steps: int = 600, mode: str = "phase2", bits: int = 3, steps: int = 180):
    if mode == "zshield":
        print("result in volume wsi-runs:", run_zshield.remote(smoke=smoke, bits=bits, steps=steps))
    elif mode == "nf4_routed":
        print("result in volume wsi-runs:", run_nf4_routed.remote(smoke=smoke, steps=steps))
    else:
        print("result in volume wsi-runs:", run.remote(smoke=smoke, pre_steps=pre_steps, post_steps=post_steps))
