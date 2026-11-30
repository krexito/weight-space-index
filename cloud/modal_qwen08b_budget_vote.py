"""Run scripts/experiment_qwen08b_budget_vote.py on Modal (stage 1 of "0.8B max v2": no-think budget + k-vote).

    python -m modal run cloud/modal_qwen08b_budget_vote.py --limit 8 --max-tokens 64   # smoke (~$0.01)
    python -m modal run cloud/modal_qwen08b_budget_vote.py                             # 200 problems x 4 @ 4096

Result JSON: volume wsi-runs, qwen08b_budget_vote/<tag>.json. 30 min cap on L4 (A10G fallback).
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
REPO = "Qwen/Qwen3.5-0.8B"
BASE_DIR = "/vol/models/Qwen3.5-0.8B"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("gcc", "g++")
    .pip_install("vllm==0.34.0", "huggingface_hub", "hf_transfer", "safetensors", "numpy", "scipy", "pandas")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1",
          "PYTHONPATH": "/root/wsi/scripts:/root/wsi", "VLLM_ALLOW_INSECURE_SERIALIZATION": "1"})
    .add_local_dir(ROOT / "wsi", "/root/wsi/wsi", ignore=["__pycache__"])
    .add_local_dir(ROOT / "wsr" / "wsr", "/root/wsi/wsr", ignore=["__pycache__"])
    .add_local_dir(ROOT / "scripts", "/root/wsi/scripts", ignore=["__pycache__"])
)
vol = modal.Volume.from_name("wsi-runs", create_if_missing=True)
app = modal.App("wsi-qwen08b-budget-vote", image=image)


@app.function(gpu=["L4", "A10G"], volumes={"/vol": vol}, timeout=30 * 60)
def run(limit: int = 0, max_tokens: int = 4096, k: int = 4) -> str:
    import os
    import subprocess
    import sys

    from huggingface_hub import snapshot_download

    if not os.path.exists(f"{BASE_DIR}/config.json"):
        snapshot_download(REPO, local_dir=BASE_DIR)
    os.makedirs("/vol/qwen08b_budget_vote", exist_ok=True)
    tag = f"smoke{limit}_t{max_tokens}" if limit else f"full_t{max_tokens}_k{k}"
    out = f"/vol/qwen08b_budget_vote/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    cmd = [sys.executable, "-u", "/root/wsi/scripts/experiment_qwen08b_budget_vote.py", "--model", BASE_DIR,
           "--out", out, "--max-tokens", str(max_tokens), "--k", str(k)] + (["--limit", str(limit)] if limit else [])
    rc = subprocess.run(cmd, cwd="/root/wsi").returncode
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"failed (rc={rc})")
    return out


@app.local_entrypoint()
def main(limit: int = 0, max_tokens: int = 4096, k: int = 4):
    print("result in volume wsi-runs:", run.remote(limit, max_tokens, k))
