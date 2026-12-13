#!/usr/bin/env python3
"""run_problems.py Y CHECKER PROFILE OUT_DIR SPLIT PROGRAM.ysu...

Proves the prove blocks of each program with the compiler Y
(`--emit-guarantees`, so nothing else is compiled), split rule SPLIT (best or
widest), each in a fresh folder under OUT_DIR/SPLIT/ holding a copy of the
program and the hardware profile PROFILE, under a memory cap. Then it runs the
certificate checker CHECKER on every certificate written. It appends one row
per statement to OUT_DIR/results.csv and keeps each compile's and check's
output in the folder.

Limits: PROVE_BOXES (default 20000000), PROVE_SECONDS (default 600), the
default depth; PROVE_ON (default: no --prove-on=, so the compiler's own choice). CHECK_SECONDS (default 7200) caps each
check.
"""
import csv
import os
import re
import shutil
import subprocess
import sys
import time


def run(cmd, cwd, log, timeout=None):
    t = time.monotonic()
    with open(log, "w") as f:
        try:
            p = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
            code = p.returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    return code, time.monotonic() - t


def main():
    y, checker, profile, out, split = sys.argv[1:6]
    progs = sys.argv[6:]
    boxes = os.environ.get("PROVE_BOXES", "20000000")
    seconds = os.environ.get("PROVE_SECONDS", "600")
    on = os.environ.get("PROVE_ON", "default")
    check_s = float(os.environ.get("CHECK_SECONDS", "7200"))
    cap = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=24G", "-p", "MemorySwapMax=0",
           "-p", "OOMPolicy=continue", "nice"]
    rows_path = os.path.join(out, "results.csv")
    new = not os.path.exists(rows_path)
    fields = ["program", "statement", "split", "on", "result", "reason", "pieces", "leaves", "depth",
              "prover_s", "on_cpu", "on_gpu", "compile_wall_s", "cert_bytes", "check", "check_s"]
    with open(rows_path, "a", newline="") as rf:
        w = csv.DictWriter(rf, fieldnames=fields)
        if new:
            w.writeheader()
        for prog in progs:
            stem = os.path.basename(prog)[:-4]
            d = os.path.join(out, f"{split}_{on}", stem)
            os.makedirs(d)
            shutil.copy(prog, os.path.join(d, stem + ".ysu"))
            shutil.copy(profile, os.path.join(d, ".ysu_hw_profile"))
            code, wall = run(cap + [y, stem + ".ysu", "--emit-guarantees", f"--prove-split={split}",
                                    f"--prove-boxes={boxes}", f"--prove-seconds={seconds}",
                                    ] + ([] if on == "default" else [f"--prove-on={on}"]),
                                d, os.path.join(d, "compile.log"))
            log = open(os.path.join(d, "compile.log"), errors="replace").read()
            names = re.findall(r"^prove (\w+):", open(prog).read(), re.M)
            for name in names:
                row = {"program": stem, "statement": name, "split": split, "on": on, "compile_wall_s": f"{wall:.3f}"}
                m = re.search(rf"prove {name}: proved: (\d+) pieces evaluated, (\d+) leaves, depth (\d+), "
                              rf"([\d.]+) s \(on the CPU: (\d+), on the GPU: (\d+)\)", log)
                if m:
                    row.update(result="proved", reason="", pieces=m[1], leaves=m[2], depth=m[3],
                               prover_s=m[4], on_cpu=m[5], on_gpu=m[6])
                    cert = os.path.join(d, f"{stem}.{name}.ycert")
                    row["cert_bytes"] = os.path.getsize(cert)
                    c, t = run(["nice", sys.executable, checker, stem + ".ysu", cert], d,
                               os.path.join(d, f"check_{name}.log"), timeout=check_s)
                    row.update(check={0: "OK"}.get(c, f"FAILED ({c})"), check_s=f"{t:.3f}")
                else:
                    i = log.find(f"prove {name}: not proved")
                    if i < 0:
                        row.update(result=f"no result (exit {code})", reason="")
                    else:
                        msg = log[i:i + 2000]
                        reason = ("false" if "the statement is false" in msg else
                                  "boxes limit" if "--prove-boxes=" in msg else
                                  "time limit" if "--prove-seconds=" in msg else
                                  "depth limit" if "--prove-depth=" in msg else
                                  "cannot split" if "cannot be split" in msg else
                                  "infinite root" if "infinite end" in msg else "other")
                        m = re.search(r"\((\d+) pieces evaluated in ([\d.]+) s\)", msg)
                        row.update(result="not proved", reason=reason,
                                   pieces=m[1] if m else "", prover_s=m[2] if m else "")
                w.writerow(row)
                rf.flush()
                print(row, flush=True)


if __name__ == "__main__":
    main()
