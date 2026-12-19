#!/usr/bin/env python3
"""Emit each program for each GPU target and assemble it with ptxas.

usage: arch_check.py WORKDIR COMPILER PTXAS13 PTXAS12 PROGRAM.ysu...

ptxas 13 has no sm_60..sm_72, so those go to ptxas 12.8. The GPU is hidden:
only the profile's SM_VERSION chooses the target.
"""
import os, pathlib, shutil, subprocess, sys

work, compiler, px13, px12 = sys.argv[1:5]
programs = [pathlib.Path(p).resolve() for p in sys.argv[5:]]
compiler = str(pathlib.Path(compiler).resolve())
work = pathlib.Path(work)
SMS = [60, 61, 62, 70, 72, 75, 80, 86, 87, 89, 90, 100, 120]
env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
fails = 0
for sm in SMS:
    d = work / f"sm{sm}"
    d.mkdir(parents=True, exist_ok=True)
    s = str(sm)
    (d / ".ysu_hw_profile").write_text(f"SM_VERSION={s[:-1]}.{s[-1]}\n")
    cells = []
    for prog in programs:
        shutil.copy(prog, d / prog.name)
        out = d / (prog.stem + ".ptx")
        if out.exists():
            out.unlink()
        r = subprocess.run([compiler, prog.name, "--emit-ptx", "--no-autotune", "-o", out.name],
                           cwd=d, env=env, capture_output=True, text=True, timeout=120)
        if not out.exists() or out.stat().st_size == 0:
            first = (r.stderr.strip().splitlines() or ["?"])[-1][:80]
            cells.append(f"{prog.stem}=refused({first})")
            continue
        text = out.read_text()
        ver = next(l.split()[1] for l in text.splitlines() if l.startswith(".version"))
        stops = ".noreturn" in text
        px = px12 if sm < 75 else px13
        a = subprocess.run([px, f"-arch=sm_{sm}", str(out), "-o", os.devnull],
                           capture_output=True, text=True, timeout=120)
        ok = a.returncode == 0
        if not ok:
            fails += 1
            (d / (prog.stem + ".ptxas.txt")).write_text(a.stderr)
        cells.append(f"{prog.stem}={ver}{'+stop' if stops else ''}/{'ok' if ok else 'FAIL'}")
    print(f"sm_{sm}: " + " ".join(cells), flush=True)
print(f"failures: {fails}")
