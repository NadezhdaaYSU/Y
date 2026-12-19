"""Writes the Kaggle job that reruns Stage 6's run records on another machine.

    python3 make_repro_job.py OUT_DIR DATASET

DATASET (owner/name) holds the bundle: the Y binary (built on glibc 2.28, its
newest symbol GLIBC_2.17), c_src/runtime.c and its two headers (the native
backend compiles them), the programs, their inputs, the records made on the
machine that recorded them, and launch.c (tests/reproducible.rs's launcher).
The job:
  1. prints the machine (GPU, CPU, OS, glibc);
  2. installs LLVM and clang 21 from apt.llvm.org (the native backend calls
     `clang`, the JIT loads libLLVM) and z3 (the programs carry @invariant);
  3. writes .ysu_hw_profile with the card's compute capability (PTX for
     sm_80 does not load on a T4, sm_75);
  4. runs the bundle's run_here.py: every record rerun (`Y --rerun`), on each
     backend, optimization level and several block sizes, and the `_plain`
     twins (no @reproducible, so they cannot be recorded) run directly as
     controls, their outputs' sha256 written for comparison.
"""
import json
import os
import sys

out, dataset = sys.argv[1], sys.argv[2]
cells = []


def md(t):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n")})


def code(t):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n")})


md("# Y Stage 6: rerunning run records on another machine")
code(r"""
!nvidia-smi --query-gpu=index,name,compute_cap,driver_version --format=csv
!lscpu | grep -E 'Model name|^CPU\(s\)|Flags' | cut -c1-400
!cat /etc/os-release | head -2; ldd --version | head -1
""")
code(r"""
import glob, os, subprocess, shutil, hashlib, json, sys, time
OUT = '/kaggle/working'
SRC = os.path.dirname(sorted(glob.glob('/kaggle/input/**/values_native.yrun', recursive=True))[0])
B = OUT + '/b'
shutil.copytree(SRC, B, dirs_exist_ok=True)
os.chmod(B + '/Y', 0o755)
print(SRC, sorted(os.listdir(B)))
""")
code(r"""
t0 = time.time()
r = subprocess.run('wget -q -O /tmp/llvm.sh https://apt.llvm.org/llvm.sh && bash /tmp/llvm.sh 21', shell=True,
                   capture_output=True, text=True)
open(OUT + '/llvm_install.log', 'w').write(r.stdout + r.stderr)
print('llvm.sh exit', r.returncode, f'{time.time() - t0:.0f} s')
subprocess.run('ln -sf /usr/bin/clang-21 /usr/local/bin/clang', shell=True)
print(subprocess.run(['clang', '--version'], capture_output=True, text=True).stdout.splitlines()[:1])
libs = sorted(glob.glob('/usr/lib/llvm-21/lib/libLLVM*.so*'))
print(libs)
if libs:
    os.environ['Y_LLVM_LIBRARY'] = libs[0]
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'z3-solver'])
import z3
z3dir = os.path.dirname(z3.__file__)
cands = glob.glob(z3dir + '/**/bin/z3', recursive=True) + glob.glob(os.path.dirname(sys.executable) + '/z3')
print('z3 binaries', cands)
if not cands or not os.access(cands[0], os.X_OK):
    subprocess.run('apt-get install -y -q z3 > /dev/null 2>&1', shell=True)
    cands = [shutil.which('z3')] if shutil.which('z3') else []
os.environ['Y_Z3_PATH'] = cands[0]
print(subprocess.run([cands[0], '--version'], capture_output=True, text=True).stdout.strip())
""")
code(r"""
cc = subprocess.run(['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'], capture_output=True, text=True).stdout.split()[0]
open(B + '/.ysu_hw_profile', 'w').write(f'SM_VERSION={cc}\nCOMPUTE_CAPABILITY={cc}\nGPU_NAME=KaggleGPU\n')
print(open(B + '/.ysu_hw_profile').read())
""")
code(r"""
# The reruns and the controls: run_here.py, the same script the recording
# machine ran.
os.chdir(B)
p = subprocess.run([sys.executable, 'run_here.py', OUT + '/out'], capture_output=True, text=True)
print(p.stdout[-6000:]); print(p.stderr[-3000:]); print('run_here exit', p.returncode)
""")
code(r"""
for f in sorted(glob.glob(OUT + '/out/rerun_*.txt'))[:3]:
    print(f); print(open(f).read())
print(open(OUT + '/out/reruns.json').read())
""")

os.makedirs(out, exist_ok=True)
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"r{i:02d}"
    c["source"] = c["source"].splitlines(keepends=True)
json.dump(nb, open(f"{out}/y-repro-rerun.ipynb", "w"), indent=1)
json.dump({"id": "umutkorkmazysu/y-repro-rerun", "title": "y-repro-rerun", "code_file": "y-repro-rerun.ipynb",
           "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "dataset_sources": [dataset],
           "competition_sources": [], "kernel_sources": []}, open(f"{out}/kernel-metadata.json", "w"), indent=2)
print("wrote", out, len(cells), "cells")
