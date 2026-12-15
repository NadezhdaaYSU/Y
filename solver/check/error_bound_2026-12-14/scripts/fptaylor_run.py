#!/usr/bin/env python3
"""fptaylor_run.py FPTAYLOR FPB_DIR OUT.csv [ID...]: FPTaylor's bound and time
for each converted FPBench benchmark (FPB_DIR/ID.txt), with its default
configuration.

Each row gives the bound FPTaylor prints as `Absolute error (exact):`, its
own `Elapsed time`, and the wall time of the process. The raw output of each
run is kept as OUT_DIR/fptaylor_out/ID.txt.
"""
import csv
import os
import re
import subprocess
import sys
import time


def main():
    exe, fpb, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
    ids = sys.argv[4:] or sorted(f[:-4] for f in os.listdir(fpb) if f.endswith(".txt"))
    raw = os.path.join(os.path.dirname(os.path.abspath(out_csv)), "fptaylor_out")
    os.makedirs(raw, exist_ok=True)
    rows = []
    for ident in ids:
        t0 = time.perf_counter()
        r = subprocess.run([exe, os.path.join(fpb, ident + ".txt")], capture_output=True, text=True,
                           cwd=os.path.dirname(exe))
        wall = time.perf_counter() - t0
        text = r.stdout + r.stderr
        with open(os.path.join(raw, ident + ".txt"), "w") as f:
            f.write(text)
        m = re.search(r"^Absolute error \(exact\): (\S+) \((\S+)\)", text, re.M)
        el = re.search(r"^Elapsed time: (\S+)", text, re.M)
        row = {"id": ident, "bound": m.group(1) if m else "", "bound_hex": m.group(2) if m else "",
               "own_s": el.group(1) if el else "", "wall_s": f"{wall:.3f}", "exit": r.returncode}
        rows.append(row)
        print(",".join(str(v) for v in row.values()), flush=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "bound", "bound_hex", "own_s", "wall_s", "exit"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
