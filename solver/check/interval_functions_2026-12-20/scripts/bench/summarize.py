#!/usr/bin/env python3
"""summarize.py CPU_CSV GPU_CSV: per function, the least ns per element over
the rounds (and the median), for each variant, and the ratios."""
import csv
import statistics
import sys


def load(path, work_col, var_col, ns_col, first):
    out = {}
    for r in csv.reader(open(path)):
        if not r or r[0] != first or not r[ns_col].replace(".", "", 1).isdigit():
            continue
        out.setdefault((r[work_col], r[var_col]), []).append(float(r[ns_col]))
    return out


cpu = load(sys.argv[1], 3, 4, 7, "run")
print("CPU, ns per element: least (median) over the rounds")
for w in ["sin", "cos", "tan", "log", "exp"]:
    y, c, m = (cpu[(w, v)] for v in ["y_interval", "libm_double", "mpfi"])
    print(f"  {w}: Y interval {min(y):.2f} ({statistics.median(y):.2f}), libm double {min(c):.2f} "
          f"({statistics.median(c):.2f}), MPFI {min(m):.1f} ({statistics.median(m):.1f}); "
          f"Y / libm {min(y) / min(c):.1f}x, MPFI / Y {min(m) / min(y):.1f}x")
if len(sys.argv) > 2:
    rows = [r for r in csv.reader(open(sys.argv[2])) if r and r[0].isdigit()]
    gpu = {}
    for r in rows:
        gpu.setdefault((r[2], r[3]), []).append(float(r[7]))
    print("GPU, ns per element: least (median) over the rounds")
    for w in ["sin", "cos", "tan", "log", "exp"]:
        y, c = gpu[(w, "y_interval")], gpu[(w, "cuda_double")]
        print(f"  {w}: Y interval {min(y):.4f} ({statistics.median(y):.4f}), CUDA double {min(c):.4f} "
              f"({statistics.median(c):.4f}); Y / CUDA {min(y) / min(c):.1f}x")
