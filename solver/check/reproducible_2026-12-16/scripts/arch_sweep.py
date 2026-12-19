#!/usr/bin/env python3
"""Every program, emitted as PTX for one older card by two compilers, assembled by ptxas.

usage: arch_sweep.py ROOT PROGRAMS.txt SM PTXAS OUT.csv NAME=COMPILER...

ROOT is the source tree the relative paths of PROGRAMS.txt are in. Each
program is copied into a folder of its own with a profile naming SM (e.g.
7.5) and the GPU hidden, then compiled with --emit-ptx --no-autotune by each
compiler. Columns: program, then per compiler: emitted (yes/no), the
declared .version, stop (the module has a .noreturn stop), ptxas (ok/fail/-),
and whether the failure names `.noreturn`.
"""
import csv, os, pathlib, shutil, subprocess, sys, tempfile

root, plist, sm, ptxas, out_csv = sys.argv[1:6]
compilers = [a.split("=", 1) for a in sys.argv[6:]]
root = pathlib.Path(root)
progs = [l.strip() for l in open(plist) if l.strip()]
arch = "sm_" + sm.replace(".", "")
env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
rows = []
work = pathlib.Path(tempfile.mkdtemp(prefix="arch_sweep_"))
for k, rel in enumerate(progs):
    row = {"program": rel}
    for name, comp in compilers:
        d = work / f"{k}_{name}"
        d.mkdir()
        (d / ".ysu_hw_profile").write_text(f"SM_VERSION={sm}\n")
        src = root / rel
        shutil.copy(src, d / src.name)
        out = d / "m.ptx"
        try:
            subprocess.run([comp, src.name, "--emit-ptx", "--no-autotune", "-o", "m.ptx"], cwd=d, env=env,
                           capture_output=True, timeout=120)
        except subprocess.TimeoutExpired:
            pass
        emitted = out.exists() and out.stat().st_size > 0
        row[f"{name}_emitted"] = "yes" if emitted else "no"
        if emitted:
            text = out.read_text(errors="replace")
            ver = next((l.split()[1] for l in text.splitlines() if l.startswith(".version")), "?")
            a = subprocess.run([ptxas, f"-arch={arch}", str(out), "-o", os.devnull], capture_output=True, text=True,
                               timeout=300)
            row[f"{name}_version"] = ver
            row[f"{name}_stop"] = "yes" if ") .noreturn" in text else "no"
            row[f"{name}_ptxas"] = "ok" if a.returncode == 0 else "fail"
            row[f"{name}_noreturn_error"] = "yes" if ".noreturn" in a.stderr else "no"
        else:
            for c in ("version", "stop", "ptxas", "noreturn_error"):
                row[f"{name}_{c}"] = "-"
        shutil.rmtree(d, ignore_errors=True)
    rows.append(row)
    if k % 50 == 0:
        print(k, rel, flush=True)
shutil.rmtree(work, ignore_errors=True)
with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
for name, _ in compilers:
    em = [r for r in rows if r[f"{name}_emitted"] == "yes"]
    print(f"{name}: emitted {len(em)}, with a stop {sum(r[f'{name}_stop'] == 'yes' for r in em)}, "
          f"ptxas ok {sum(r[f'{name}_ptxas'] == 'ok' for r in em)}, fail {sum(r[f'{name}_ptxas'] == 'fail' for r in em)}, "
          f"of which name .noreturn {sum(r[f'{name}_noreturn_error'] == 'yes' for r in em)}")
