#!/usr/bin/env python3
"""gappa_bound.py Y GAPPA FPB_DIR Y_CSV OUT.csv: Gappa's own bound for each
converted FPBench benchmark that Y proved, from the script Y writes.

For each row of Y_CSV (y_tightest.py's output) with a least proved bound,
the benchmark is compiled for that backend with that bound and
--emit-gappa; the script's goal `|n - m| <= E` is replaced by `n - m in ?`,
so Gappa computes an enclosure of the error itself (with the same splitting
hint), and Gappa is run on it. Gappa's bound is the larger magnitude of the
enclosure's ends. Each row gives that bound, Gappa's wall time for it, and
Gappa's wall time to check Y's least bound with the unchanged script, whether
that check passed (Gappa's exit status) and how many warnings it printed. Raw
scripts and outputs are kept in OUT_DIR/gappa_out/. Each Gappa run is
stopped after 300 s.
"""
import csv
import os
import re
import subprocess
import sys
import time
from decimal import Decimal, getcontext

getcontext().prec = 60


def gappa_value(t):
    """A Gappa number (`-3b-40`, `1.5e-3`, `7`) as a Decimal."""
    t = t.strip()
    if "b" in t:
        m, e = t.split("b")
        return Decimal(m) * (Decimal(2) ** int(e))
    return Decimal(t)


class Timeout:
    returncode = "timeout"
    stdout = ""
    stderr = "timeout"


def run(gappa, script, limit=300):
    t0 = time.perf_counter()
    try:
        r = subprocess.run([gappa, script], capture_output=True, text=True, timeout=limit)
    except subprocess.TimeoutExpired:
        r = Timeout()
    return r, time.perf_counter() - t0


def main():
    y, gappa, fpb, y_csv, out_csv = sys.argv[1:6]
    raw = os.path.join(os.path.dirname(os.path.abspath(out_csv)), "gappa_out")
    os.makedirs(raw, exist_ok=True)
    rows = []
    for row in csv.DictReader(open(y_csv)):
        if not row["least_proved"]:
            continue
        ident, backend = row["id"], row["backend"]
        suffix, flag, ext = ("", "--emit-llvm", ".ll") if backend == "llvm" else ("_gpu", "--emit-ptx", ".ptx")
        src = open(os.path.join(fpb, ident + suffix + ".ysu")).read().replace("__E__", row["least_proved"])
        stem = os.path.join(raw, f"{ident}_{backend}")
        with open(stem + ".ysu", "w") as f:
            f.write(src)
        c = subprocess.run([y, stem + ".ysu", flag, "-o", stem + ext, "--emit-gappa"], capture_output=True, text=True)
        script = f"{stem}.{ident}.{backend}.g"
        out = {"id": ident, "backend": backend, "y_least": row["least_proved"], "gappa_bound": "",
               "gappa_s": "", "check_y_least_ok": "", "check_warnings": "", "check_s": "", "note": ""}
        if c.returncode != 0 or not os.path.exists(script):
            out["note"] = "Y did not write a script at its least bound"
            rows.append(out)
            continue
        text = open(script).read()
        r, t = run(gappa, script)
        # Gappa exits 0 only when it proves every goal; a warning (such as
        # "maximum number of iterations reached") does not weaken a proof.
        out["check_y_least_ok"] = "yes" if r.returncode == 0 else "no"
        out["check_warnings"] = (r.stdout + r.stderr).count("Warning")
        out["check_s"] = f"{t:.3f}"
        with open(script + ".out", "w") as f:
            f.write(r.stdout + r.stderr)
        # The goal line: `  |nR - mR| <= E }`.
        m = re.search(r"\|(\w+) - (\w+)\| <= [0-9.]+ \}", text)
        if not m:
            out["note"] = "no abs goal in the script"
            rows.append(out)
            continue
        q = text.replace(m.group(0), f"{m.group(1)} - {m.group(2)} in ? }}")
        qpath = script[:-2] + ".query.g"
        with open(qpath, "w") as f:
            f.write(q)
        r, t = run(gappa, qpath)
        with open(qpath + ".out", "w") as f:
            f.write(r.stdout + r.stderr)
        e = re.search(r"in \[([^\],{]+)(?: \{[^}]*\})?, ([^\],{]+)(?: \{[^}]*\})?\]", r.stdout + r.stderr)
        if r.returncode == 0 and e:
            lo, hi = gappa_value(e.group(1)), gappa_value(e.group(2))
            out["gappa_bound"] = f"{max(abs(lo), abs(hi)):.6e}"
            out["gappa_s"] = f"{t:.3f}"
            n = (r.stdout + r.stderr).count("maximum number of iterations reached")
            if n:
                out["note"] = f"{n} warnings 'maximum number of iterations reached' (the enclosure is still proved)"
        else:
            out["note"] = "Gappa gave no enclosure: " + (r.stderr.strip().splitlines() or ["?"])[-1][:200]
            out["gappa_s"] = f"{t:.3f}"
        rows.append(out)
        print(",".join(str(v) for v in out.values()), flush=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["id"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
