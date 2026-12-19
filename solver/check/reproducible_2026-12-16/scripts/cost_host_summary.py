#!/usr/bin/env python3
"""cost_host_summary.py FILE: the minimum and median seconds of each
binary in a cost_host.sh output, the ratio of minimums and the median of
per-round ratios (with their range)."""
import statistics as st
import sys

rounds = {}
for l in open(sys.argv[1]):
    if l.startswith("round"):
        _, r, v, t = l.split()
        rounds.setdefault(r, {})[v] = float(t)
rp = [d["rp"] for d in rounds.values()]
pl = [d["plain"] for d in rounds.values()]
rat = [d["rp"] / d["plain"] for d in rounds.values()]
print(f"host: @reproducible min {min(rp):.4f} median {st.median(rp):.4f} s; plain min {min(pl):.4f} median "
      f"{st.median(pl):.4f} s; ratio of minimums {min(rp) / min(pl):.3f}; per-round ratios median {st.median(rat):.3f}, "
      f"{min(rat):.3f} to {max(rat):.3f} ({len(rat)} rounds)")
