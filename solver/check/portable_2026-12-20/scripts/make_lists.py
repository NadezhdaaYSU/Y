#!/usr/bin/env python3
"""The four problem lists of this record, from the table of the full run of 0cf0420.

    make_lists.py FULL_RUN.csv OUT_DIR

FULL_RUN.csv is the table of NamingFeltTooHard's run of 2026-12-09 (commit 0cf0420) over the
2,540 QF_BV files of SMT-LIB (columns file, family, status, ours, ours_s, where, clauses, ...;
not in the repository). The lists it writes (in raw/lists/) are the ones measured:
  main.tsv   300 answered in at most 20 s, taken in turn from each family (seed 20261220),
             minus any of the 8 largest (292), then the 8 answered problems with the most
             clauses, then 20 the run did not answer (timeout or memout), each with a limit
  other.tsv  12 of the 292 answered in at most 2 s
  disk.tsv   the 10 slowest unsat and the 3 slowest sat answers
  speed.tsv  12 answered in 3 to 15 s where cdcl (not bvblast) answered, one per family (seed 7)
The expected answer is the file's status where it has one, else the run's answer.
"""
import collections
import csv
import os
import random
import sys

rows = list(csv.DictReader(open(sys.argv[1])))
out = sys.argv[2]


def exp(r):
    return r["status"] if r["status"] in ("sat", "unsat") else r["ours"]


solved = [r for r in rows if r["ours"] in ("sat", "unsat")]
fast = [r for r in solved if float(r["ours_s"]) <= 20]
rng = random.Random(20261220)
byfam = collections.defaultdict(list)
for r in fast:
    byfam[r["family"]].append(r)
for v in byfam.values():
    rng.shuffle(v)
fams = sorted(byfam)
pick = []
while len(pick) < 300:
    for f in fams:
        if byfam[f] and len(pick) < 300:
            pick.append(byfam[f].pop())
big = sorted(solved, key=lambda r: -int(r["clauses"] or 0))[:8]
big_names = {r["file"] for r in big}
pick = [r for r in pick if r["file"] not in big_names]
to = [r for r in rows if r["ours"] in ("timeout", "memout")]
rng.shuffle(to)
to = to[:20]
with open(os.path.join(out, "main.tsv"), "w") as f:
    for r in pick:
        f.write(f"{r['file']}\t{exp(r)}\tsample\t60\n")
    for r in big:
        f.write(f"{r['file']}\t{exp(r)}\tbig\t90\n")
    for r in to:
        f.write(f"{r['file']}\t{r['status'] if r['status'] in ('sat', 'unsat') else '-'}\tnoanswer\t15\n")
small = [r for r in pick if float(r["ours_s"]) <= 2][:12]
with open(os.path.join(out, "other.tsv"), "w") as f:
    for r in small:
        f.write(f"{r['file']}\t{exp(r)}\tother\t60\n")

u = sorted([r for r in rows if r["ours"] == "unsat"], key=lambda r: -float(r["ours_s"]))
s = sorted([r for r in rows if r["ours"] == "sat"], key=lambda r: -float(r["ours_s"]))
with open(os.path.join(out, "disk.tsv"), "w") as f:
    for r in u[:10] + s[:3]:
        f.write(f"{r['file']}\t{r['ours']}\t{r['ours_s']}\t{r['clauses']}\n")

c = [r for r in rows if r["ours"] in ("sat", "unsat") and 3 <= float(r["ours_s"]) <= 15 and r["where"] == "cdcl"]
rng = random.Random(7)
rng.shuffle(c)
seen, sp = set(), []
for r in c:
    if r["family"] in seen:
        continue
    seen.add(r["family"])
    sp.append(r)
    if len(sp) == 12:
        break
with open(os.path.join(out, "speed.tsv"), "w") as f:
    for r in sp:
        f.write(f"{r['file']}\t{r['ours']}\t{r['ours_s']}\n")
