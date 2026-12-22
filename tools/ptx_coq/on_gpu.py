#!/usr/bin/env python3
"""The GPU's part of other_gpus.sh, on the machine with the GPU.

    on_gpu.py JOB EMITTED_SECONDS CHANGED_SECONDS

JOB is the folder `other_gpus.sh prepare` made.  Unpacks it, runs the cases
three ways (gpu_run.py) and the repeated launches (gpu_repeat.py), each step in
a process of its own so that one failure does not hide the rest, and writes
JOB/result.tar with the bytes each kernel stored and JOB/log.txt.  Needs
python3 with numpy and an NVIDIA driver, nothing else.  Judges nothing but the
repeated launches: Coq's answers stay at home.
"""
import os
import subprocess
import sys
import tarfile
import time


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    job, emitted, changed = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3]
    with tarfile.open(os.path.join(job, "cases.tar.gz")) as t:
        t.extractall(job, filter="data")
    log = []

    def step(name, *args):
        t = time.monotonic()
        p = subprocess.run([sys.executable, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        log.append(f"== {name} ({time.monotonic() - t:.0f} s, exit {p.returncode})\n{p.stdout.rstrip()}")
        print(log[-1], flush=True)

    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total", "--format=csv,noheader"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout.strip()
    log.append(smi)
    print(smi, flush=True)
    for part in ("pv", "block"):
        if os.path.isdir(os.path.join(job, part, "cases")):
            step(f"{part} cases", os.path.join(job, "gpu_run.py"), os.path.join(job, part, "cases"), "jit,O3,O0")
    if os.path.isdir(os.path.join(job, "block", "races")):
        step("repeated launches", os.path.join(job, "gpu_repeat.py"), os.path.join(job, "block", "races"), emitted, changed)
    with open(os.path.join(job, "log.txt"), "w") as f:
        f.write("\n".join(log) + "\n")
    with tarfile.open(os.path.join(job, "result.tar"), "w") as t:
        for part in ("pv/cases", "block/cases", "block/races"):
            folder = os.path.join(job, part)
            for f in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
                if f.endswith(".bin") or f.startswith("gpu_") or f == "repeat.tsv":
                    t.add(os.path.join(folder, f), f"{part}/{f}")
        t.add(os.path.join(job, "log.txt"), "log.txt")


if __name__ == "__main__":
    main()
