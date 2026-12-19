#!/usr/bin/env python3
"""cost_summary.py FILE: per kernel pair of a cost_gpu*.sh output, the
minimum and median microseconds per launch of each, the ratio of minimums
and the median of per-round ratios (with their range)."""
import statistics as st
import sys

sec = None
data = {}
for l in open(sys.argv[1]):
    if l.startswith("== "):
        sec = l[3:].strip()
        data[sec] = ([], [])
    elif l.startswith("round"):
        _, _, a, b = l.split()
        data[sec][0].append(float(a))
        data[sec][1].append(float(b))
for k, (a, b) in data.items():
    r = [x / y for x, y in zip(a, b)]
    print(f"{k}: @reproducible min {min(a):.3f} median {st.median(a):.3f} us; plain min {min(b):.3f} "
          f"median {st.median(b):.3f} us; ratio of minimums {min(a) / min(b):.3f}; per-round ratios median "
          f"{st.median(r):.3f}, {min(r):.3f} to {max(r):.3f} ({len(r)} rounds)")
