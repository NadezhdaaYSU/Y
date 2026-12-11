"""findings.py <log> <out.csv>: the findings of one fuzz report (its first copy) as CSV
(seed, call, kind, message) and their count by kind."""
import csv, re, sys
from collections import Counter
lines = open(sys.argv[1], errors="replace").read().splitlines()
start = next(i for i, l in enumerate(lines) if l.startswith("findings "))
rows = []
for l in lines[start + 1:]:
    m = re.match(r"^  seed (\d+): (?:call (\d+): )?(.*)$", l)
    if not m:
        break
    seed, call, msg = m.groups()
    kind = next((k for k in ["UNSOUND", "DIFFERENT", "STOPPED ELSEWHERE", "HARNESS: the twin did not build",
                             "HARNESS: P stopped", "HARNESS: the twin has proved"] if msg.startswith(k)), msg.split(":")[0])
    rows.append((seed, call or "", kind, msg))
with open(sys.argv[2], "w", newline="") as f:
    w = csv.writer(f); w.writerow(["seed", "call", "kind", "message"]); w.writerows(rows)
print(lines[start], "parsed", len(rows))
for k, n in Counter(r[2] for r in rows).most_common():
    print(f"{n:6} {k}")
