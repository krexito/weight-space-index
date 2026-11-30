"""Run the multi-seed prose-guard check (scripts/experiment_zbus_vs_lora.py) on Hugging Face Jobs.

Local side (launch):
    python -S cloud/hfjob_zbus_guard_seeds.py launch [--exp seeds|skills] [--smoke] [--flavor a10g-small]
    (python -S because pip-system-certs breaks HTTPS for huggingface_hub on this PC; site-packages is appended)
Uploads the two unpushed scripts + this file to the private dataset repo <user>/wsi-runs under code/, then starts a job
that clones exp/editable-transformer, overwrites those scripts, runs seeds 101/202/303 x arms kl0/kl03/kl1 on 200
GSM8K problems, and uploads <run>/ (per-seed JSON + per-arm checkpoints) to the same repo every 3 minutes. A rerun of
the same run name resumes from the uploaded checkpoints.

Job side:   python hfjob_zbus_guard_seeds.py job      (env WSI_RESULTS_REPO, WSI_RUN, WSI_SMOKE, HF_TOKEN secret)
"""
import os
import subprocess
import sys
import threading

SITE = r"C:\Users\Krex\AppData\Local\Programs\Python\Python311\Lib\site-packages"
BRANCH = "exp/editable-transformer"
# experiments: unpushed scripts to ship, seeds, and the per-seed command (i = seed index, run_dir on the job)
EXPS = {
    "seeds": dict(run="zbus_guard_seeds", seeds=[101, 202, 303],
                  code=["scripts/experiment_zbus_vs_lora.py", "scripts/experiment_qwen3b_side_transformer_loop.py"],
                  cmd=lambda s, i, d: ["/wsi/scripts/experiment_zbus_vs_lora.py", "--out", f"{d}/seed{s}.json",
                                       "--ckpt-dir", f"{d}/ckpt_seed{s}", "--seed", str(s), "--n-test", "200",
                                       "--only", ",".join((["base"] if i == 0 else [])
                                                          + ["zbus_T1_kl0", "zbus_T1_kl03", "zbus_T1_kl1"])]),
    "skills": dict(run="zbus_guard_skills", seeds=[101, 202],
                   code=["scripts/experiment_zbus_guard_skills.py", "scripts/experiment_qwen3b_side_transformer_loop.py",
                         "scripts/experiment_qwen3b_modular_z_transformers.py"],
                   cmd=lambda s, i, d: ["/wsi/scripts/experiment_zbus_guard_skills.py", "--out", f"{d}/seed{s}.json",
                                        "--ckpt-dir", f"{d}/ckpt_seed{s}", "--seed", str(s)]
                   + (["--no-base"] if i > 0 else [])),
}
IMAGE = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel"
PIP = "transformers==4.51.3 bitsandbytes accelerate datasets pandas pyarrow huggingface_hub hf_transfer"


def launch(exp: str, smoke: bool, flavor: str) -> None:
    if SITE not in sys.path:
        sys.path.append(SITE)
    from pathlib import Path

    from huggingface_hub import HfApi, get_token
    root = Path(__file__).resolve().parent.parent
    api = HfApi()
    user = api.whoami()["name"]
    repo = f"{user}/wsi-runs"
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    for p in EXPS[exp]["code"] + ["cloud/hfjob_zbus_guard_seeds.py"]:
        api.upload_file(path_or_fileobj=str(root / p), path_in_repo=f"code/{Path(p).name}", repo_id=repo,
                        repo_type="dataset", commit_message=f"code {p}")
    run = EXPS[exp]["run"] + ("_smoke" if smoke else "")
    boot = ("import os,subprocess,sys;from huggingface_hub import snapshot_download as s;"
            "s(os.environ['WSI_RESULTS_REPO'],repo_type='dataset',allow_patterns=['code/*'],local_dir='/code');"
            "sys.exit(subprocess.call([sys.executable,'-u','/code/code/hfjob_zbus_guard_seeds.py','job']))")
    cmd = ["bash", "-c", f"apt-get update -qq && apt-get install -y -qq git >/dev/null && "
                         f"pip install -q {PIP} && python -c \"{boot}\""]
    job = api.run_job(image=IMAGE, command=cmd, flavor=flavor, timeout="30m" if smoke else "150m",
                      env={"WSI_RESULTS_REPO": repo, "WSI_RUN": run, "WSI_EXP": exp, "WSI_SMOKE": "1" if smoke else "0",
                           "HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONUNBUFFERED": "1"},
                      secrets={"HF_TOKEN": get_token()}, name=run)
    print("job id:", job.id, "| url:", getattr(job, "url", ""), "| results repo:", repo, "| run:", run)


def job() -> None:
    import shutil

    from huggingface_hub import HfApi, snapshot_download
    repo, run, smoke = os.environ["WSI_RESULTS_REPO"], os.environ["WSI_RUN"], os.environ.get("WSI_SMOKE") == "1"
    api = HfApi()
    work = "/work"
    run_dir = f"{work}/{run}"
    os.makedirs(run_dir, exist_ok=True)
    try:  # resume from a previous attempt of the same run
        snapshot_download(repo, repo_type="dataset", allow_patterns=[f"{run}/*"], local_dir=work)
    except Exception as e:  # noqa: BLE001
        print("no previous state:", e)
    subprocess.check_call(["git", "clone", "--depth", "1", "-b", BRANCH,
                           "https://github.com/krexito/weight-space-index.git", "/wsi"])
    commit = subprocess.check_output(["git", "-C", "/wsi", "rev-parse", "HEAD"], text=True).strip()
    exp = EXPS[os.environ.get("WSI_EXP", "seeds")]
    for p in exp["code"]:
        f = os.path.basename(p)
        shutil.copy(f"/code/code/{f}", f"/wsi/scripts/{f}")
    with open(f"{run_dir}/meta.txt", "w") as fh:
        fh.write(f"commit {commit}\n")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])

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
    seeds = exp["seeds"][:1] if smoke else exp["seeds"]
    env = dict(os.environ, PYTHONPATH="/wsi/scripts:/wsi")
    rc = 0
    for i, s in enumerate(seeds):
        cmd = [sys.executable, "-u"] + exp["cmd"](s, i, run_dir) + (["--smoke"] if smoke else [])
        print(f"===== seed {s} =====", flush=True)
        rc = subprocess.call(cmd, cwd="/wsi", env=env)
        sync()
        if rc != 0:
            break
    stop.set()
    with open(f"{run_dir}/DONE" if rc == 0 else f"{run_dir}/FAILED", "w") as fh:
        fh.write(str(rc))
    sync()
    sys.exit(rc)


if __name__ == "__main__":
    if sys.argv[1] == "job":
        job()
    else:
        fl = sys.argv[sys.argv.index("--flavor") + 1] if "--flavor" in sys.argv else "a10g-small"
        ex = sys.argv[sys.argv.index("--exp") + 1] if "--exp" in sys.argv else "seeds"
        launch(ex, "--smoke" in sys.argv, fl)
