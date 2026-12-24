"""Run gpu_bench.py on rented GPUs (modal.com), in the image of machines/gpu/Dockerfile.

    modal run benchmarks/modal_app.py::download                          the weights, once, without a GPU
    GPU=A100-80GB modal run --detach benchmarks/modal_app.py --job ID --args "solo OUT chat-4b" --minutes 20
    GPU=A100-80GB:2 RAM_GB=176 modal run --detach benchmarks/modal_app.py --job ID --args "groups OUT" --minutes 65
    modal volume get tgs-bench ID                                        the results

A job stops after `--minutes`, whatever happens to the computer that started it, and its ID works once.
"""

import os
import signal
import subprocess
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("tgs-bench")
results = modal.Volume.from_name("tgs-bench", create_if_missing=True)
weights = modal.Volume.from_name("tgs-bench-weights", create_if_missing=True)
image = modal.Image.debian_slim()
if modal.is_local():
    machines = ROOT / "machines"
    image = (
        modal.Image.from_dockerfile(machines / "gpu/Dockerfile", context_dir=machines / "gpu")
        .entrypoint([])
        .run_commands("command -v python || ln -s $(command -v python3) /usr/local/bin/python", "python --version")
        .apt_install("tini")
        .dockerfile_commands("COPY --from=traefik:v3.8.3 /usr/local/bin/traefik /usr/local/bin/traefik")
        .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONPATH": "/repo/control"})
        .env({"TRAFFIC_S": os.environ.get("TRAFFIC_S", "480")})  # for each of the three traffic runs of `groups`
        .add_local_dir(ROOT / "control/tgs", "/repo/control/tgs")
        .add_local_file(machines / "router/traefik.yaml", "/repo/machines/router/traefik.yaml")
        .add_local_file(ROOT / "benchmarks/gpu_bench.py", "/repo/gpu_bench.py")
    )
WEIGHTS = {"/root/.cache/huggingface": weights}


@app.function(image=image, volumes=WEIGHTS, cpu=4, memory=8192, timeout=3600, retries=0)
def download() -> None:
    from huggingface_hub import snapshot_download

    os.sys.path.insert(0, "/repo")
    from gpu_bench import MODELS

    for model in MODELS.values():
        began = time.time()
        snapshot_download(model.repo, ignore_patterns=["*.pth", "*.gguf", "original/*"])
        print(f"{model.repo}: {time.time() - began:.0f} s", flush=True)
    weights.commit()


@app.function(
    image=image, gpu=os.environ.get("GPU", "A100-80GB"), cpu=16, memory=int(os.environ.get("RAM_GB", "64")) * 1024,
    volumes={**WEIGHTS, "/results": results}, timeout=90 * 60, startup_timeout=1200,
    retries=0, max_containers=1, scaledown_window=2, single_use_containers=True,
)  # fmt: skip
def bench(job: str, args: str, minutes: int) -> str:
    out = Path("/results") / job
    if out.exists():
        return "refused: this job ID has run"
    out.mkdir(parents=True)
    results.commit()
    command = ["python3", "/repo/gpu_bench.py", *(str(out) if a == "OUT" else a for a in args.split())]
    process = subprocess.Popen(command, start_new_session=True)
    end = time.time() + minutes * 60
    while process.poll() is None and time.time() < end:
        time.sleep(5)
    status = "stopped at its time limit" if process.poll() is None else f"exit code {process.returncode}"
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGKILL)
    (out / "status.txt").write_text(status)
    results.commit()
    return status


@app.local_entrypoint()
def main(job: str, args: str, minutes: int) -> None:
    print(bench.remote(job, args, minutes))
