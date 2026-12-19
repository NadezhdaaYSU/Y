"""Reruns Stage 6's run records on an H100 at Modal (modal.com).

    Y_REPRO_BUNDLE=/abs/bundle modal run modal_repro_rerun.py --out DIR

The bundle is the one the Kaggle job used (scripts/make_repro_job.py): the Y
binary (built on glibc 2.28), c_src/runtime.c and its headers, the programs,
their inputs, the records made on the recording machine, launch.c and
run_here.py. The image installs gcc, LLVM and clang 21 from apt.llvm.org's trixie repository (the
native backend calls `clang`, the JIT loads libLLVM) and z3, all on Modal's
CPU builder, so the GPU is rented only for run_here.py: every record rerun
(`Y --rerun`) on each backend, optimization level and several block sizes,
and the `_plain` twins run directly as controls. The function writes
.ysu_hw_profile with the card's compute capability first, prints the machine,
and returns run_here.py's output folder. Hard timeout: 20 minutes.
"""
import os
import pathlib
import subprocess
import sys

import modal

BUNDLE = os.environ.get("Y_REPRO_BUNDLE", "bundle")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("wget", "ca-certificates", "gnupg", "gcc", "libc6-dev")
    .run_commands(
        # apt.llvm.org's LLVM 21 for Debian trixie (Modal's debian_slim), the
        # version the Kaggle job used.
        "wget -qO- https://apt.llvm.org/llvm-snapshot.gpg.key | gpg --dearmor > /usr/share/keyrings/llvm.gpg",
        "echo 'deb [signed-by=/usr/share/keyrings/llvm.gpg] http://apt.llvm.org/trixie/ llvm-toolchain-trixie-21 main' "
        "> /etc/apt/sources.list.d/llvm.list",
        "apt-get update -q > /dev/null && apt-get install -y -q clang-21 llvm-21 > /tmp/llvm_install.log 2>&1; "
        "tail -3 /tmp/llvm_install.log",
        "ln -sf /usr/bin/clang-21 /usr/local/bin/clang && clang --version | head -1",
        "ls /usr/lib/llvm-21/lib/libLLVM*.so*",
    )
    .pip_install("z3-solver")
    .add_local_dir(BUNDLE, "/root/bundle", copy=True)
)
app = modal.App("y-repro-rerun", image=image)


def _sh(cmd):
    return subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout


@app.function(gpu="H100!", timeout=20 * 60, cpu=4.0, memory=16384)
def on_h100():
    import glob
    import shutil
    b = pathlib.Path("/root/b")
    shutil.copytree("/root/bundle", b, dirs_exist_ok=True)
    os.chmod(b / "Y", 0o755)
    machine = _sh("nvidia-smi --query-gpu=index,name,compute_cap,driver_version --format=csv; "
                  "lscpu | grep -E 'Model name|^CPU\\(s\\)'; head -2 /etc/os-release; ldd --version | head -1; "
                  "clang --version | head -1; sha256sum /root/b/Y")
    libs = sorted(glob.glob("/usr/lib/llvm-21/lib/libLLVM*.so*"))
    env = dict(os.environ)
    if libs:
        env["Y_LLVM_LIBRARY"] = libs[0]
    import z3
    cands = glob.glob(os.path.dirname(z3.__file__) + "/**/bin/z3", recursive=True) + \
        glob.glob(os.path.dirname(sys.executable) + "/z3")
    if cands:
        env["Y_Z3_PATH"] = cands[0]
    machine += f"libLLVM {libs[:1]}\nz3 {cands[:1]} {_sh((cands[0] if cands else 'z3') + ' --version').strip()}\n"
    cc = _sh("nvidia-smi --query-gpu=compute_cap --format=csv,noheader").split()[0]
    (b / ".ysu_hw_profile").write_text(f"SM_VERSION={cc}\nCOMPUTE_CAPABILITY={cc}\nGPU_NAME=ModalGPU\n")
    print(machine, flush=True)
    p = subprocess.run([sys.executable, "run_here.py", "/root/out"], cwd=b, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log = p.stdout + f"\nrun_here exit {p.returncode}\n"
    print(log[-6000:], flush=True)
    files = {"machine.txt": machine, "run_here.log": log}
    for f in sorted(pathlib.Path("/root/out").glob("*")):
        files["out/" + f.name] = f.read_text()
    return files


@app.local_entrypoint()
def main(out: str):
    files = on_h100.remote()
    for name, text in files.items():
        path = pathlib.Path(out) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    print("wrote", len(files), "files to", out)
