#!/usr/bin/env python3
"""speed.py's table summed up: per file the least time of each build over the rounds, the ratio
upload / native, and whether every run of the file had the same conflict count and exit code.

    speed_summary.py speed.csv
"""
import csv
import statistics
import sys
from collections import defaultdict

rows = list(csv.DictReader(open(sys.argv[1])))
t = defaultdict(lambda: defaultdict(list))
conf, ex = defaultdict(set), defaultdict(set)
for r in rows:
    t[r["file"]][r["build"]].append((float(r["blast_s"]), float(r["cdcl_s"])))
    conf[r["file"]].add(r["conflicts"])
    ex[r["file"]].add(r["cdcl_exit"])
print("| file | bvblast native s | upload s | ratio | cdcl native s | upload s | ratio | conflicts | exit |")
print("|---|---|---|---|---|---|---|---|---|")
rb, rc = [], []
tot = {"native": [0.0, 0.0], "upload": [0.0, 0.0]}
for f in t:
    nb, ub = (min(x[0] for x in t[f][b]) for b in ("native", "upload"))
    nc, uc = (min(x[1] for x in t[f][b]) for b in ("native", "upload"))
    rb.append(ub / nb)
    rc.append(uc / nc)
    for b, x, y in (("native", nb, nc), ("upload", ub, uc)):
        tot[b][0] += x
        tot[b][1] += y
    same = "same" if len(conf[f]) == 1 and len(ex[f]) == 1 else "DIFFER"
    print(f"| {f.split('/', 2)[-1]} | {nb:.3f} | {ub:.3f} | {ub / nb:.2f} | {nc:.3f} | {uc:.3f} | {uc / nc:.2f} "
          f"| {'/'.join(sorted(conf[f]))} ({same}) | {'/'.join(sorted(ex[f]))} |")
print()
print(f"runs: {len(rows)}; bvblast ratio median {statistics.median(rb):.2f} ({min(rb):.2f} to {max(rb):.2f}), "
      f"total {tot['upload'][0]:.2f} s / {tot['native'][0]:.2f} s = {tot['upload'][0] / tot['native'][0]:.3f}")
print(f"cdcl ratio median {statistics.median(rc):.2f} ({min(rc):.2f} to {max(rc):.2f}), "
      f"total {tot['upload'][1]:.2f} s / {tot['native'][1]:.2f} s = {tot['upload'][1] / tot['native'][1]:.3f}")
