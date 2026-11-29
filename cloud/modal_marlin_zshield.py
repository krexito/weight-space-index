"""Run real packed 4-bit Marlin (FP16xINT4) + 0.91 MB FP16 z_shield v2 + 2-Channel WSI Router on Modal L4/A10G.

Uses nvidia/cuda:12.4.1-devel-ubuntu22.04 so `IST-DASLab/marlin` compiles its FP16xINT4 CUDA kernel cleanly
for Ampere/Ada (SM 8.6/8.9: A10G / L4). Avoids H100 (Hopper).

  python -m modal run cloud/modal_marlin_zshield.py --smoke   # quick verify (~1 min)
  python -m modal run cloud/modal_marlin_zshield.py           # full benchmark (~5-6 min, ~$0.10)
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
app = modal.App("wsi-marlin-zshield", image=image)


@app.function(gpu=["L4", "A10G"], volumes={"/vol": vol}, timeout=35 * 60)
def run(smoke: bool = False, steps: int = 260, quant_method: str = "rtn") -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/editformer", exist_ok=True)
    suf = f"_{quant_method}" if quant_method != "rtn" else ""
    tag = f"qwen3b_marlin{suf}_zshield_smoke" if smoke else f"results_qwen3b_marlin{suf}_zshield_routed"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_qwen3b_marlin_zshield.py",
        "--out",
        out,
        "--quant-method",
        quant_method,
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


@app.function(gpu=["L4", "A10G"], volumes={"/vol": vol}, timeout=15 * 60)
def bench_cuda(gen_len: int = 64) -> str:
    import os
    import subprocess
    import sys

    os.makedirs("/vol/editformer", exist_ok=True)
    out = "/vol/editformer/results_qwen3b_marlin_cudagraph.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/bench_marlin_cudagraph.py",
        "--out",
        out,
        "--gen-len",
        str(gen_len),
    ]
    rc = subprocess.run(cmd, cwd="/root/wsi").returncode
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"failed (rc={rc})")
    return out


@app.function(gpu=["L4", "A10G"], volumes={"/vol": vol}, timeout=35 * 60)
def run_base_to_ef(smoke: bool = False, steps_safe: int = 320, steps_helpful: int = 200) -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/editformer", exist_ok=True)
    tag = "qwen3b_base_to_editformer_smoke" if smoke else "results_qwen3b_base_to_editformer"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_qwen3b_base_to_editformer.py",
        "--out",
        out,
        "--steps-safe",
        str(steps_safe),
        "--steps-helpful",
        str(steps_helpful),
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
def run_split_depth(smoke: bool = False) -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/editformer", exist_ok=True)
    tag = "qwen3b_split_depth_smoke" if smoke else "results_qwen3b_split_depth_editformer"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_qwen3b_split_depth_editformer.py",
        "--out",
        out,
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
def run_split_compose() -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/editformer", exist_ok=True)
    out = "/vol/editformer/results_qwen3b_split_depth_compose.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_qwen3b_split_depth_compose.py",
        "--out",
        out,
    ]
    stop = threading.Event()
    threading.Thread(target=lambda: [vol.commit() for _ in iter(lambda: stop.wait(60), True)], daemon=True).start()
    rc = subprocess.run(cmd, cwd="/root/wsi").returncode
    stop.set()
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"failed (rc={rc})")
    return out


@app.function(gpu=["L4", "A10G"], volumes={"/vol": vol}, timeout=45 * 60)
def run_split_loop_tsweep(smoke: bool = False) -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/editformer", exist_ok=True)
    tag = "qwen3b_split_loop_tsweep_smoke" if smoke else "results_qwen3b_split_depth_loop_tsweep"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_qwen3b_split_depth_loop_tsweep.py",
        "--out",
        out,
        "--ckpt-dir",
        f"/vol/editformer/{tag}_ckpt",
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


@app.function(gpu=["L4", "A10G"], volumes={"/vol": vol}, timeout=45 * 60)
def run_side_tf_loop(smoke: bool = False, large_data: bool = False) -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/editformer", exist_ok=True)
    suffix = "_large" if large_data else ""
    tag = f"qwen3b_side_tf_loop{suffix}_smoke" if smoke else f"results_qwen3b_side_transformer_loop{suffix}"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_qwen3b_side_transformer_loop.py",
        "--out",
        out,
        "--ckpt-dir",
        f"/vol/editformer/{tag}_ckpt",
        "--steps",
        "520" if large_data else "260",
        "--max-new",
        "16" if smoke else "64",
        "--batch-size",
        "32",
    ] + (["--large-data"] if large_data else []) + (["--smoke"] if smoke else [])

    stop = threading.Event()
    threading.Thread(target=lambda: [vol.commit() for _ in iter(lambda: stop.wait(60), True)], daemon=True).start()
    rc = subprocess.run(cmd, cwd="/root/wsi").returncode
    stop.set()
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"failed (rc={rc})")
    return out


@app.function(gpu=["L4", "A10G"], volumes={"/vol": vol}, timeout=55 * 60)
def run_modular_z_tf(smoke: bool = False) -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/editformer", exist_ok=True)
    tag = "qwen3b_modular_z_tf_smoke" if smoke else "results_qwen3b_modular_z_transformers"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_qwen3b_modular_z_transformers.py",
        "--out",
        out,
        "--ckpt-dir",
        f"/vol/editformer/{tag}_ckpt",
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


@app.function(gpu=["L4", "A10G"], volumes={"/vol": vol}, timeout=55 * 60)
def run_cross_family_llama(smoke: bool = False) -> str:
    import os
    import subprocess
    import sys
    import threading

    os.makedirs("/vol/editformer", exist_ok=True)
    tag = "llama32_3b_cross_family_smoke" if smoke else "results_llama32_3b_cross_family_z_tf"
    out = f"/vol/editformer/{tag}.json"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])
    cmd = [
        sys.executable,
        "-u",
        "/root/wsi/scripts/experiment_cross_family_z_transformer_loop.py",
        "--base-model",
        "unsloth/Llama-3.2-3B",
        "--out",
        out,
        "--ckpt-dir",
        f"/vol/editformer/{tag}_ckpt",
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
def main(smoke: bool = False, steps: int = 260, mode: str = "full", gen_len: int = 64, quant_method: str = "rtn"):
    if mode == "cuda":
        print("result in volume wsi-runs:", bench_cuda.remote(gen_len=gen_len))
    elif mode == "base_to_ef":
        print("result in volume wsi-runs:", run_base_to_ef.remote(smoke=smoke))
    elif mode == "split_depth":
        print("result in volume wsi-runs:", run_split_depth.remote(smoke=smoke))
    elif mode == "split_compose":
        print("result in volume wsi-runs:", run_split_compose.remote())
    elif mode == "split_loop_tsweep":
        print("result in volume wsi-runs:", run_split_loop_tsweep.remote(smoke=smoke))
    elif mode == "side_tf_loop":
        print("result in volume wsi-runs:", run_side_tf_loop.remote(smoke=smoke, large_data=False))
    elif mode == "side_tf_large":
        print("result in volume wsi-runs:", run_side_tf_loop.remote(smoke=smoke, large_data=True))
    elif mode == "modular_z_tf":
        print("result in volume wsi-runs:", run_modular_z_tf.remote(smoke=smoke))
    elif mode == "cross_family_llama":
        print("result in volume wsi-runs:", run_cross_family_llama.remote(smoke=smoke))
    else:
        print("result in volume wsi-runs:", run.remote(smoke=smoke, steps=steps, quant_method=quant_method))
