"""Run scripts/eval_zbus_router_guarded.py (L17 router over lambda 0 vs 1 z cartridges) on Hugging Face Jobs.

Local side:
    python -S cloud/hfjob_zbus_router_guarded.py launch [--flavor a10g-small] [--smoke]
    python -S cloud/hfjob_zbus_router_guarded.py fetch [--smoke]
    (python -S because pip-system-certs breaks HTTPS for huggingface_hub on this PC; site-packages is appended)
Uploads the script + this file to the private dataset repo <user>/wsi-runs under code/, starts a job that clones
exp/editable-transformer, adds the script, and uploads <run>/ (trained cartridge weights, per-config generations,
result.json, log) every 3 minutes. A rerun of the same run name resumes from what was uploaded.

Job side:   python hfjob_zbus_router_guarded.py job    (env WSI_RESULTS_REPO, WSI_RUN, WSI_SMOKE, HF_TOKEN secret)
"""
import os
import shutil
import subprocess
import sys
import threading

SITE = r"C:\Users\Krex\AppData\Local\Programs\Python\Python311\Lib\site-packages"
BRANCH = "exp/editable-transformer"
SCRIPT = "scripts/eval_zbus_router_guarded.py"
RUN = "zbus_router_guarded"
IMAGE = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel"
PIP = '"transformers==4.51.3" "huggingface_hub<1.0" bitsandbytes accelerate datasets pandas pyarrow hf_transfer'


def _api():
    if SITE not in sys.path:
        sys.path.append(SITE)
    from huggingface_hub import HfApi
    return HfApi()


def launch(smoke: bool, flavor: str) -> None:
    from pathlib import Path

    api = _api()
    from huggingface_hub import get_token
    root = Path(__file__).resolve().parent.parent
    repo = f"{api.whoami()['name']}/wsi-runs"
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    for p in [SCRIPT, "cloud/hfjob_zbus_router_guarded.py"]:
        api.upload_file(path_or_fileobj=str(root / p), path_in_repo=f"code/{Path(p).name}", repo_id=repo,
                        repo_type="dataset", commit_message=f"code {p}")
    run = RUN + ("_smoke" if smoke else "")
    boot = ("import os,subprocess,sys;from huggingface_hub import snapshot_download as s;"
            "s(os.environ['WSI_RESULTS_REPO'],repo_type='dataset',allow_patterns=['code/*'],local_dir='/code');"
            "sys.exit(subprocess.call([sys.executable,'-u','/code/code/hfjob_zbus_router_guarded.py','job']))")
    cmd = ["bash", "-c", f"apt-get update -qq && apt-get install -y -qq git >/dev/null && "
                         f"pip install -q {PIP} && python -c \"{boot}\""]
    job = api.run_job(image=IMAGE, command=cmd, flavor=flavor, timeout="25m" if smoke else "180m",
                      env={"WSI_RESULTS_REPO": repo, "WSI_RUN": run, "WSI_SMOKE": "1" if smoke else "0",
                           "HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONUNBUFFERED": "1"},
                      secrets={"HF_TOKEN": get_token()}, name=run)
    print("job id:", job.id, "| url:", getattr(job, "url", ""), "| results repo:", repo, "| run:", run)


def fetch(smoke: bool) -> None:
    from pathlib import Path

    api = _api()
    from huggingface_hub import hf_hub_download
    repo = f"{api.whoami()['name']}/wsi-runs"
    run = RUN + ("_smoke" if smoke else "")
    root = Path(__file__).resolve().parent.parent
    p = hf_hub_download(repo, f"{run}/result.json", repo_type="dataset")
    dst = root / "benchmarks" / "editformer" / f"{run}_qwen3b_hfjobs.json"
    shutil.copy(p, dst)
    print("saved", dst)


def job() -> None:
    from huggingface_hub import HfApi, snapshot_download
    repo, run, smoke = os.environ["WSI_RESULTS_REPO"], os.environ["WSI_RUN"], os.environ.get("WSI_SMOKE") == "1"
    api = HfApi()
    run_dir = f"/work/{run}"
    os.makedirs(run_dir, exist_ok=True)
    try:  # resume
        snapshot_download(repo, repo_type="dataset", allow_patterns=[f"{run}/*"], local_dir="/work")
    except Exception as e:  # noqa: BLE001
        print("no previous state:", e)
    subprocess.check_call(["git", "clone", "--depth", "1", "-b", BRANCH,
                           "https://github.com/krexito/weight-space-index.git", "/wsi"])
    commit = subprocess.check_output(["git", "-C", "/wsi", "rev-parse", "HEAD"], text=True).strip()
    shutil.copy("/code/code/eval_zbus_router_guarded.py", "/wsi/scripts/eval_zbus_router_guarded.py")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    print("gpu:", gpu, "| commit:", commit, flush=True)

    def sync():
        api.upload_folder(folder_path=run_dir, path_in_repo=run, repo_id=repo, repo_type="dataset",
                          commit_message=f"{run} sync")

    stop = threading.Event()

    def loop():
        while not stop.wait(180):
            try:
                sync()
            except Exception as e:  # noqa: BLE001
                print("sync failed:", e, flush=True)

    threading.Thread(target=loop, daemon=True).start()
    env = dict(os.environ, PYTHONPATH="/wsi/scripts:/wsi")
    cmd = [sys.executable, "-u", "/wsi/scripts/eval_zbus_router_guarded.py", "--out", f"{run_dir}/result.json",
           "--work", f"{run_dir}/work", "--batch-size", "32"] + (["--smoke"] if smoke else [])
    with open(f"{run_dir}/log.txt", "a") as log:
        p = subprocess.Popen(cmd, cwd="/wsi", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        rc = p.wait()
    stop.set()
    with open(f"{run_dir}/meta.txt", "w") as fh:
        fh.write(f"commit {commit}\ngpu {gpu}\nrc {rc}\n")
    open(f"{run_dir}/DONE" if rc == 0 else f"{run_dir}/FAILED", "w").write(str(rc))
    sync()
    sys.exit(rc)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "job":
        job()
    elif mode == "fetch":
        fetch("--smoke" in sys.argv)
    else:
        fl = sys.argv[sys.argv.index("--flavor") + 1] if "--flavor" in sys.argv else "a10g-small"
        launch("--smoke" in sys.argv, fl)
