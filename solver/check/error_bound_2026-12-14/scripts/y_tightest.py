#!/usr/bin/env python3
"""y_tightest.py Y FPB_DIR OUT.csv [ID...]: the least `abs` bound Y proves
for each converted FPBench benchmark, on each backend, found by search.

For a benchmark ID, FPB_DIR/ID.ysu (the LLVM backend, `--emit-llvm`) and
FPB_DIR/ID_gpu.ysu (the PTX backend, `--emit-ptx`) hold the function with
`@error_bound(abs = __E__)`. The search fills in E:

  1. from 1e-12, by factors of 10, find a power of 10 that is proved and one
     that is not (up to 1e30 and down to 1e-320);
  2. halve the gap between them in log scale until the proved E is within 1%
     of the refused one.

A compile proves E when it exits 0 and prints Y's line `@error_bound on
`ID` proved for ...`. The prover's limits are Y's defaults, unless OPTIONS
are given in the environment variable Y_EB_OPTIONS (for example
"--prove-threads=1"). Each row of OUT.csv gives the least E proved, the
compile's wall time, the prover's own time and piece count from Y's report,
the largest E refused and why, and the number of compiles of the search.
"""
import csv
import os
import re
import subprocess
import sys
import time
from decimal import Decimal, getcontext

getcontext().prec = 50

REPORT = re.compile(r"@error_bound on `([^`]+)` proved for (.*?): .*\((\d+) pieces, ([0-9.]+) s\)")


def text_of(e):
    """E with 6 significant digits, as `1.23456e-13`."""
    d = Decimal(e)
    q = Decimal(1).scaleb(d.adjusted() - 5)
    d = d.quantize(q)
    m = d.scaleb(-d.adjusted()).normalize()
    return f"{m}e{d.adjusted()}"


def attempt(y, path, ident, flag, e, opts):
    src = open(path).read().replace("__E__", text_of(e))
    work = os.path.join(os.path.dirname(os.path.abspath(sys.argv[3])), "work")
    os.makedirs(work, exist_ok=True)
    tmp = os.path.join(work, os.path.basename(path))
    with open(tmp, "w") as f:
        f.write(src)
    out = tmp + (".ll" if flag == "--emit-llvm" else ".ptx")
    t0 = time.perf_counter()
    r = subprocess.run([y, tmp, flag, "-o", out] + opts, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    text = r.stdout + r.stderr
    m = [g for g in REPORT.findall(text) if g[0] == ident]
    if r.returncode == 0 and m:
        return True, wall, int(m[0][2]), float(m[0][3]), ""
    why = ""
    for line in text.splitlines():
        if "@error_bound" in line and "not proved" in line:
            why = line.strip()
            break
    if not why:
        why = (text.strip().splitlines() or ["(no output)"])[-1][:300]
    return False, wall, 0, 0.0, why


def search(y, path, ident, flag, opts):
    tries = 0
    cache = {}

    def run(e):
        nonlocal tries
        if e not in cache:
            tries += 1
            cache[e] = attempt(y, path, ident, flag, e, opts)
        return cache[e]

    e = Decimal("1e-12")
    good = bad = None
    ok = run(e)[0]
    if ok:
        good = e
        while bad is None:
            e = e / 10
            if e < Decimal("1e-320"):
                break
            if run(e)[0]:
                good = e
            else:
                bad = e
    else:
        bad = e
        while good is None:
            e = e * 10
            if e > Decimal("1e30"):
                break
            if run(e)[0]:
                good = e
            else:
                bad = e
    if good is None:
        return None, bad, run(bad), tries
    if bad is not None:
        while good / bad > Decimal("1.01"):
            mid = Decimal(text_of((good * bad).sqrt()))
            if mid in (good, bad):
                break
            if run(mid)[0]:
                good = mid
            else:
                bad = mid
    return good, bad, (run(good), run(bad) if bad is not None else None), tries


def main():
    y, fpb, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
    ids = sys.argv[4:] or sorted(f[:-4] for f in os.listdir(fpb) if f.endswith(".ysu") and not f.endswith("_gpu.ysu"))
    opts = os.environ.get("Y_EB_OPTIONS", "").split()
    rows = []
    for ident in ids:
        for backend, suffix, flag in (("llvm", "", "--emit-llvm"), ("ptx", "_gpu", "--emit-ptx")):
            path = os.path.join(fpb, ident + suffix + ".ysu")
            good, bad, res, tries = search(y, path, ident, flag, opts)
            row = {"id": ident, "backend": backend, "compiles": tries}
            if good is None:
                row.update(least_proved="", wall_s="", prover_s="", pieces="", refused=text_of(bad) if bad else "",
                           why=res[4])
            else:
                g, b = res
                row.update(least_proved=text_of(good), wall_s=f"{g[1]:.3f}", prover_s=f"{g[3]:.3f}", pieces=g[2],
                           refused=text_of(bad) if bad is not None else "", why=b[4] if b else "")
            rows.append(row)
            print(",".join(str(row[k]) for k in ("id", "backend", "least_proved", "wall_s", "prover_s", "pieces")),
                  flush=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "backend", "least_proved", "wall_s", "prover_s", "pieces",
                                          "refused", "why", "compiles"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
