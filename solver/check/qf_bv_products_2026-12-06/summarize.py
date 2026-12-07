"""Print every number of README.md from the CSVs of this folder.

    python3 -I summarize.py

sizes.csv (blast_pair.py: each file blasted by `head`, commit 234ce4a's
bvblast, and by `keys`, this commit's), small9_60s.csv (solve.py on the 9
files whose CNF became tiny, `keys` only) and, when present, the
changed15_*.csv files (solve.py on all 15 files whose CNF changed, each
build, each round).
"""
import csv, glob, os

HERE = os.path.dirname(os.path.abspath(__file__))


def rows(name):
    return list(csv.DictReader(open(os.path.join(HERE, name))))


by = {}
for r in rows("sizes.csv"):
    by.setdefault(r["file"], {})[r["build"]] = r
print(f"sizes: {len(by)} files, {sum(len(d) for d in by.values())} blasts")
bad = [(f, d["head"]["exit"], d["keys"]["exit"]) for f, d in sorted(by.items())
       if d["head"]["exit"] != "0" or d["keys"]["exit"] != "0"]
print("  not exit 0 (file, head, keys):", bad)
same, changed = 0, []
tot = {"head": [0, 0], "keys": [0, 0]}
for f, d in sorted(by.items()):
    h, k = d["head"], d["keys"]
    if h["exit"] != "0" or k["exit"] != "0":
        continue
    for b in ("head", "keys"):
        tot[b][0] += int(d[b]["vars"])
        tot[b][1] += int(d[b]["clauses"])
    if h["cnf_sha256"] == k["cnf_sha256"] and h["map_sha256"] == k["map_sha256"]:
        same += 1
    else:
        changed.append(f)
print(f"  CNF and map the same: {same}; changed: {len(changed)}")
print(f"  in all: variables {tot['keys'][0] / tot['head'][0]:.5f} of head's, "
      f"clauses {tot['keys'][1] / tot['head'][1]:.5f}")
print("  changed (file: head vars, clauses -> keys vars, clauses):")
for f in changed:
    h, k = by[f]["head"], by[f]["keys"]
    print(f"    {f}: {int(h['vars']):,} {int(h['clauses']):,} -> {int(k['vars']):,} {int(k['clauses']):,}")
print(f"  slowest blast: {max(float(r['seconds']) for d in by.values() for r in d.values() if r['exit'] == '0'):.2f} s")

s9 = rows("small9_60s.csv")
print(f"small9 (keys): {len(s9)} files, answers {sorted(set(r['ours'] for r in s9))}, "
      f"checks {sorted(set(r['check'] for r in s9))}, slowest {max(float(r['ours_s']) for r in s9):.3f} s")

for p in sorted(glob.glob(os.path.join(HERE, "changed15_*.csv"))):
    rs = list(csv.DictReader(open(p)))
    print(f"{os.path.basename(p)}: {len(rs)} rows")
    for r in sorted(rs, key=lambda r: r["file"]):
        print(f"    {r['file'].split('/', 2)[-1]}: {r['status']} {r['ours']} {float(r['ours_s']):.2f} s "
              f"({r['check']}) cadical {r['cadical'] or '-'} {r['cadical_s'] or ''}")
