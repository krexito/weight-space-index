"""Modal launcher for `TTT-HydraStream` + `TTT-HydraStream-RSI` on Native Looped `ByteDance/Ouro-2.6B` (0 labels).

Usage:
  modal run cloud/modal_ouro_ttt_rsi.py::run --smoke
  modal run cloud/modal_ouro_ttt_rsi.py::run
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "transformers==4.54.1",
        "accelerate",
        "liger-kernel",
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
app = modal.App("wsi-ouro-ttt-rsi", image=image)


@app.function(gpu="L40S", volumes={"/vol": vol}, timeout=45 * 60)
def run(
    smoke: bool = False,
    n_gens: int = 3,
    n_per_gen: int = 24,
    n_eval: int = 60,
    min_consensus: int = 2,
    offline_gen: bool = False,
    looped_safe: bool = False,
    reuse_gen0: str = "",
    tag_suffix: str = "",
) -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/editformer", exist_ok=True)
    base_tag = f"results_ouro_ttt_rsi{tag_suffix}"
    tag = f"{base_tag}_smoke" if smoke else base_tag
    out = f"/vol/editformer/{tag}.json"
    ckpt = f"/vol/editformer/{tag}_ckpt"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_ouro_ttt_rsi.py",
        "--out",
        out,
        "--ckpt-dir",
        ckpt,
        "--n-gens",
        str(n_gens),
        "--n-per-gen",
        str(n_per_gen),
        "--n-eval",
        str(n_eval),
        "--min-consensus",
        str(min_consensus),
    ]
    if offline_gen:
        cmd.append("--offline-gen")
    if looped_safe:
        cmd.append("--looped-safe")
    if reuse_gen0:
        cmd.extend(["--reuse-gen0", reuse_gen0])
    if smoke:
        cmd.append("--smoke")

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
