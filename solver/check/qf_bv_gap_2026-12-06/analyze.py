"""Step 2 tables: which CaDiCaL features the SAT-gap CNFs need.

    python3 -I analyze.py ABLATE_CSV STEP1_CSV

For every variant: files answered, and against full CaDiCaL ("default"
and "default again"): files lost (answered by both default runs, not by
the variant) and gained (answered by the variant, by neither default run),
and the total seconds on the files that the variant and both default runs
answer, as a ratio to the faster default run's total. Every answer is
compared with the file's status, and the answers on a file must agree.
For a near-cdcl CSV, the base for gains is "near cdcl" instead.
"""
import csv, os, sys
from collections import defaultdict

rows = list(csv.DictReader(open(sys.argv[1])))
status = {}
for r in csv.DictReader(open(sys.argv[2])):
    key = r["file"].replace("non-incremental/QF_BV/", "").replace("/", "__") + ".cnf"
    status[key] = r["status"]

res = defaultdict(dict)  # variant -> cnf -> (answer, seconds)
for r in rows:
    res[r["variant"]][os.path.basename(r["cnf"])] = (r["answer"], float(r["seconds"]))
cnfs = sorted({c for v in res.values() for c in v})
ok = lambda a: a in ("sat", "unsat")

bad = []
for c in cnfs:
    ans = {v[c][0] for v in res.values() if c in v and ok(v[c][0])}
    if len(ans) > 1:
        bad.append((c, "answers disagree", ans))
    st = status.get(c, "?")
    if st in ("sat", "unsat") and ans and ans != {st}:
        bad.append((c, "status " + st, ans))
print(f"{len(rows)} rows, {len(cnfs)} CNFs, {len(res)} variants; answer problems: {bad or 'none'}")

near = "near cdcl" in res
base = ["near cdcl"] if near else ["default", "default again"]
both = {c for c in cnfs if all(c in res[b] and ok(res[b][c][0]) for b in base)}
either = {c for c in cnfs if any(c in res[b] and ok(res[b][c][0]) for b in base)}
print(f"base {base}: {len(both)} answered by every base run, {len(either)} by one at least")
out = []
for v, d in res.items():
    done = len(d)
    solved = {c for c, (a, _) in d.items() if ok(a)}
    lost = sorted(both & set(d) - solved)
    gained = sorted(solved - either)
    common = [c for c in solved & both]
    tv = sum(d[c][1] for c in common)
    tb = min(sum(res[b][c][1] for c in common) for b in base) if common else 0
    out.append((len(solved), v, done, lost, gained, tv / tb if tb else float("nan"), len(common)))
out.sort(key=lambda x: (-x[0], x[1]))
print(f"{'variant':28} {'ran':>4} {'answered':>8} {'lost':>5} {'gained':>6} {'time ratio':>10} (on n)")
for s, v, done, lost, gained, ratio, n in out:
    print(f"{v:28} {done:4} {s:8} {len(lost):5} {len(gained):6} {ratio:10.2f} ({n})")
print()
for s, v, done, lost, gained, ratio, n in out:
    if lost or gained:
        print(f"{v}:")
        for c in lost:
            print(f"   lost   {c}  (base {', '.join('%s %.1fs' % res[b][c] for b in base)})")
        for c in gained:
            print(f"   gained {c}  {res[v][c][0]} {res[v][c][1]:.1f}s")
