"""Run Paired `z_base` (4.7 MB) vs `z_Max` (~21 MB) Control on Native Looped `ByteDance/Ouro-2.6B` on Modal L40S.

    python -m modal run cloud/modal_ouro_zmax.py --smoke   # ~2 min smoke test on L40S
    python -m modal run cloud/modal_ouro_zmax.py           # full paired 400-step run (~25-30 min on L40S)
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
app = modal.App("wsi-ouro-zmax-paired", image=image)


@app.function(gpu="L40S", volumes={"/vol": vol}, timeout=60 * 60)
def run(smoke: bool = False, steps: int = 400, prose_kl: float = 1.0) -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/editformer", exist_ok=True)
    tag = "ouro26b_zmax_paired_smoke" if smoke else "results_ouro26b_zmax_paired"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_ouro_zmax_paired.py",
        "--out",
        out,
        "--ckpt-dir",
        f"/vol/editformer/{tag}_ckpt",
        "--steps",
        str(steps),
        "--gen-bs",
        "32",
        "--gsm-max-new",
        "16" if smoke else "160",
        "--prose-kl",
        str(prose_kl),
    ] + (["--smoke"] if smoke else [])

    stop = threading.Event()
    threading.Thread(target=lambda: [vol.commit() for _ in iter(lambda: stop.wait(60), True)], daemon=True).start()
    rc = subprocess.run(cmd, cwd="/root/wsi").returncode
    stop.set()
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"failed (rc={rc})")
    return out


@app.function(gpu="L40S", volumes={"/vol": vol}, timeout=75 * 60)
def run_efficiency(smoke: bool = False, steps: int = 400, prose_kl: float = 1.0) -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/editformer", exist_ok=True)
    tag = "ouro26b_efficiency_vs_ft_smoke" if smoke else "results_ouro26b_efficiency_vs_ft"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_ouro_efficiency_vs_ft.py",
        "--out",
        out,
        "--ckpt-dir",
        f"/vol/editformer/{tag}_ckpt",
        "--reuse-ckpt-dir",
        "/vol/editformer/results_ouro26b_zmax_paired_ckpt",
        "--steps",
        str(steps),
        "--gen-bs",
        "32",
        "--gsm-max-new",
        "16" if smoke else "160",
        "--prose-kl",
        str(prose_kl),
    ] + (["--smoke"] if smoke else [])

    stop = threading.Event()
    threading.Thread(target=lambda: [vol.commit() for _ in iter(lambda: stop.wait(60), True)], daemon=True).start()
    rc = subprocess.run(cmd, cwd="/root/wsi").returncode
    stop.set()
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"failed (rc={rc})")
    return out


@app.function(gpu=["L40S", "A10G", "L4"], volumes={"/vol": vol}, timeout=60 * 60)
def run_early_exit(smoke: bool = False, steps: int = 260, neg_entropy_only: bool = False) -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/editformer", exist_ok=True)
    base_tag = "ouro26b_energy_early_exit_smoke" if smoke else "results_ouro26b_energy_early_exit"
    out_tag = f"{base_tag}_neg_entropy" if neg_entropy_only else base_tag
    out = f"/vol/editformer/{out_tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_ouro_energy_early_exit.py",
        "--out",
        out,
        "--ckpt-dir",
        f"/vol/editformer/{base_tag}_ckpt",
        "--steps",
        str(steps),
    ] + (["--smoke"] if smoke else []) + (["--neg-entropy-only"] if neg_entropy_only else [])

    stop = threading.Event()
    threading.Thread(target=lambda: [vol.commit() for _ in iter(lambda: stop.wait(60), True)], daemon=True).start()
    rc = subprocess.run(cmd, cwd="/root/wsi").returncode
    stop.set()
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"failed (rc={rc})")
    return out


@app.function(gpu=["L40S", "A10G"], volumes={"/vol": vol}, timeout=60 * 60)
def run_grpo(smoke: bool = False, n_batches: int = 8) -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/editformer", exist_ok=True)
    tag = "ouro26b_grpo_smoke" if smoke else "results_ouro26b_grpo"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_ouro_grpo.py",
        "--out",
        out,
        "--ckpt-dir",
        f"/vol/editformer/{tag}_ckpt",
        "--n-batches",
        str(n_batches),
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
def main(smoke: bool = False, steps: int = 400, prose_kl: float = 1.0, mode: str = "zmax", neg_entropy_only: bool = False):
    if mode == "efficiency":
        print("result in volume wsi-runs:", run_efficiency.remote(smoke=smoke, steps=steps, prose_kl=prose_kl))
    elif mode == "early_exit":
        print("result in volume wsi-runs:", run_early_exit.remote(smoke=smoke, steps=min(steps, 260), neg_entropy_only=neg_entropy_only))
    elif mode == "grpo":
        print("result in volume wsi-runs:", run_grpo.remote(smoke=smoke, n_batches=min(steps, 8) if steps != 400 else 8))
    else:
        print("result in volume wsi-runs:", run.remote(smoke=smoke, steps=steps, prose_kl=prose_kl))
