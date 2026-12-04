"""Summarise run_fair.py's CSVs: solved, wrong (against :status), disputes
(two solvers disagree where the status is unknown), time, per family.

    python3 -I fair_table.py fair_60s.csv [NAME=other.csv ...] [fam]

NAME=other.csv adds the rows of another run, its solver "ours" renamed
NAME (for example a later version of ours run alone under the same rules).
"""
import collections, csv, sys

args = [a for a in sys.argv[1:] if a != "fam"]
rows = []
for a in args:
    name, path = a.split("=", 1) if "=" in a else (None, a)
    for r in csv.DictReader(open(path)):
        if name:
            r["solver"] = name
        rows.append(r)
by = collections.defaultdict(dict)
for r in rows:
    by[r["file"]][r["solver"]] = r
solvers = sorted({r["solver"] for r in rows})
complete = [f for f, d in by.items() if len(d) == len(solvers)]
print(f"{len(rows)} rows, {len(complete)} files with every solver's row")
ok = ("sat", "unsat")
for s in sorted(solvers, key=lambda s: -sum(by[f][s]["answer"] in ok for f in complete)):
    rs = [by[f][s] for f in complete]
    sol = [r for r in rs if r["answer"] in ok]
    wrong = [r for r in sol if r["status"] in ok and r["answer"] != r["status"]]
    c = collections.Counter(r["answer"] for r in rs if r["answer"] not in ok)
    print(f"  {s:16s} solved {len(sol):5d}  wrong {len(wrong)}  time on solved {sum(float(r['seconds']) for r in sol):8.0f} s"
          f"  {dict(c)}")
    for r in wrong:
        print("    WRONG", r["answer"], r["file"])
dis = []
for f in complete:
    a = {by[f][s]["answer"] for s in solvers} & set(ok)
    if len(a) > 1:
        dis.append(f)
        print("  DISPUTE", f, {s: by[f][s]["answer"] for s in solvers if by[f][s]["answer"] in ok},
              "status", by[f][solvers[0]]["status"])
print(f"  disputes: {len(dis)}")
for us in [s for s in solvers if s.startswith("ours")]:
    for s in solvers:
        if s == us:
            continue
        o = sum(by[f][us]["answer"] in ok and by[f][s]["answer"] not in ok for f in complete)
        t = sum(by[f][us]["answer"] not in ok and by[f][s]["answer"] in ok for f in complete)
        print(f"  {us} vs {s:16s} {us} only {o:4d}, {s} only {t:4d}")
    pr = collections.Counter(by[f][us]["proof"] for f in complete if by[f][us]["answer"] == "unsat")
    print(f"  {us} proofs:", dict(pr))
if "fam" in sys.argv[1:]:
    fams = collections.Counter(by[f][solvers[0]]["family"] for f in complete)
    short = {s: s.replace("Bitwuzla-MachBV", "MachBV").replace("bv_decide", "bvdec")[:7] for s in solvers}
    order = sorted(solvers, key=lambda s: not s.startswith("ours"))
    print(f"{'family':36s} {'files':>5s} " + " ".join(f"{short[s]:>7s}" for s in order))
    for fam, n in fams.most_common():
        fs = [f for f in complete if by[f][solvers[0]]["family"] == fam]
        print(f"{fam:36s} {n:5d} " + " ".join(f"{sum(by[f][s]['answer'] in ok for f in fs):7d}" for s in order))
