"""The GPU's part of tools/ptx_coq/other_gpus.sh on GPUs rented at Modal.

    Y_JOBS=DIR modal run modal_gpus.py --gpus t4,l4 --emitted 12 --changed 5 --out OUT

DIR/<family>/job is what `other_gpus.sh prepare` made (sm_80, sm_89, ...).
Each GPU gets a container of its own with python and numpy only, runs on_gpu.py
on its family's job, and OUT/<gpu>/result.tar holds what came back, for
`other_gpus.sh judge`.  Hard timeout: 20 minutes a GPU.  The "!" keeps Modal
from handing out a different card.
"""
import os
import pathlib
import subprocess
import sys

import modal

# name: Modal's name for the card, its family
GPUS = {
    "t4": ("T4", "sm_75"), "a100": ("A100-40GB", "sm_80"), "a10": ("A10", "sm_86"), "l4": ("L4", "sm_89"),
    "l40s": ("L40S", "sm_89"), "h100": ("H100!", "sm_90"), "h200": ("H200", "sm_90"),
    "b200": ("B200", "sm_100"), "b300": ("B300", "sm_103"), "rtxpro6000": ("RTX-PRO-6000", "sm_120"),
}
image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.3.4")
app = modal.App("y-ptx-check")


@app.function(image=image, timeout=20 * 60, cpu=2.0, memory=8192, max_containers=1)
def run(files, emitted, changed):
    job = pathlib.Path("/root/job")
    job.mkdir(parents=True)
    for name, data in files.items():
        (job / name).write_bytes(data)
    p = subprocess.run([sys.executable, str(job / "on_gpu.py"), str(job), str(emitted), str(changed)],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    result = job / "result.tar"
    return p.returncode, p.stdout, result.read_bytes() if result.exists() else b""


@app.local_entrypoint()
def main(gpus: str, out: str, emitted: float = 12, changed: float = 5):
    calls = {}
    for name in gpus.split(","):
        card, family = GPUS[name]
        job = pathlib.Path(os.environ["Y_JOBS"]) / family / "job"
        files = {f.name: f.read_bytes() for f in sorted(job.iterdir())}
        calls[name] = run.with_options(gpu=card).spawn(files, emitted, changed)
    for name, call in calls.items():
        d = pathlib.Path(out) / name
        d.mkdir(parents=True, exist_ok=True)
        try:
            code, log, tar = call.get()
        except Exception as e:  # one card that fails must not lose the others
            print(f"== {name}: FAILED {type(e).__name__}: {e}")
            continue
        (d / "output.txt").write_text(log)
        (d / "result.tar").write_bytes(tar)
        print(f"== {name}: exit {code}\n{log}", flush=True)
