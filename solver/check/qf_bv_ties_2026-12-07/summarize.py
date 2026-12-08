"""Print every number of README.md from the files of this folder.

    python3 -I summarize.py

probe1.csv, probe2.csv: CaDiCaL (probe.py); cd1.csv to cd4.csv, t65.csv, sweep.csv:
cdcl builds (cdprobe.py, variants.py); heapcheck.txt: S_chk on Sage2 bench_2689;
breaks.txt: breaks.py; m499_tie.csv, m499_ca0bd80.csv: run.sh (solve.py), when present.
Statuses of the 65 come from ../qf_bv_gap_2026-12-06/step1_60s.csv.
"""
import collections, csv, os, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda *a: os.path.join(HERE, *a)
rows = lambda name: list(csv.DictReader(open(P(name))))
key = lambda rel: rel.replace("non-incremental/QF_BV/", "").replace("/", "__").replace(".smt2", "")


def grid(name, col, order=None):
    d = collections.defaultdict(dict)
    for r in rows(name):
        d[r["cnf"]][r[col]] = r
    cols = order or sorted({c for v in d.values() for c in v})
    print(f"{name}: seconds/conflicts (timeout as t/o)")
    for k in sorted(d):
        cells = []
        for c in cols:
            r = d[k].get(c)
            if r is None:
                cells.append("-")
            elif r["answer"] in ("sat", "unsat"):
                cells.append(f"{float(r['seconds']):.2f}s/{int(r['conflicts']):,}")
            else:
                cells.append(f"{r['answer']} {float(r['seconds']):.0f}s")
        print(f"  {k:20s} " + "  ".join(f"{c}={x}" for c, x in zip(cols, cells)))


grid("probe1.csv", "variant")
grid("probe2.csv", "variant")
for n in ("cd1.csv", "cd2.csv", "cd3.csv", "cd4.csv"):
    grid(n, "build")

hc = [l.split() for l in open(P("heapcheck.txt")) if l.startswith("c heapcheck")]
print(f"heapcheck.txt: {len(hc)} checks, decisions {hc[0][3]} to {hc[-1][3]}, "
      f"free {min(int(x[5]) for x in hc):,} to {max(int(x[5]) for x in hc):,}, "
      f"checks with a higher free variable {sum(int(x[7]) > 0 for x in hc)}")

status = {key(r["file"]): r["status"] for r in csv.DictReader(open(P("..", "qf_bv_gap_2026-12-06", "step1_60s.csv")))}
t65 = rows("t65.csv")
ok = [r for r in t65 if r["answer"] in ("sat", "unsat")]
wrong = [r["cnf"] for r in ok if status.get(r["cnf"]) in ("sat", "unsat") and status[r["cnf"]] != r["answer"]]
print(f"t65.csv: {len(t65)} CNFs, answered {len(ok)} "
      f"({sum(r['answer'] == 'sat' for r in ok)} sat, {sum(r['answer'] == 'unsat' for r in ok)} unsat), "
      f"under 10 s {sum(float(r['seconds']) < 10 for r in ok)}, under 30 s {sum(float(r['seconds']) < 30 for r in ok)}, "
      f"against the status wrong {wrong}")
fam = collections.Counter(r["cnf"].split("__")[0] for r in t65)
famok = collections.Counter(r["cnf"].split("__")[0] for r in ok)
print("  by family:", ", ".join(f"{f} {famok[f]}/{n}" for f, n in fam.most_common()))
for r in sorted(ok, key=lambda r: r["cnf"]):
    print(f"    {r['cnf']}: {r['answer']} {float(r['seconds']):.2f} s, {int(r['conflicts']):,} conflicts")

sw = collections.defaultdict(dict)
for r in rows("sweep.csv"):
    sw[r["cnf"]][r["build"]] = int(r["conflicts"]) if r["conflicts"] else None
for fam in ("s_48_90", "s_64_120"):
    ks = [k for k in sw if k.startswith(fam + "_")]
    for b in ("base", "T", "T2", "T8"):
        v = [sw[k][b] for k in ks]
        got = [x for x in v if x is not None]
        print(f"sweep {fam} ({len(ks)} problems) {b}: median {statistics.median(got):,} total {sum(got):,} "
              f"timeouts {sum(x is None for x in v)}")

print("breaks.txt:")
for l in open(P("breaks.txt")):
    print("  " + l.rstrip()[:160])

m = {}
for b in ("tie", "ca0bd80"):
    if os.path.exists(P(f"m499_{b}.csv")):
        m[b] = {r["file"]: r for r in rows(f"m499_{b}.csv")}
solved = lambda r: r["ours"] in ("sat", "unsat")
for b, d in m.items():
    s = [r for r in d.values() if solved(r)]
    bad = [f for f, r in d.items() if solved(r) and (r["status"] in ("sat", "unsat") and r["status"] != r["ours"]
                                                     or {r["ours"], r["bitwuzla_machbv"], r["bitwuzla"]} >= {"sat", "unsat"})]
    checks = collections.Counter(r["check"] for r in s)
    other = collections.Counter(r["ours"] for r in d.values() if not solved(r))
    print(f"m499_{b}.csv: {len(d)} files, solved {len(s)} ({sum(r['ours'] == 'sat' for r in s)} sat, "
          f"{sum(r['ours'] == 'unsat' for r in s)} unsat), checks {dict(checks)}, not solved {dict(other)}, "
          f"wrong or disputed {bad}, seconds on solved {sum(float(r['ours_s']) for r in s):.1f}")
if len(m) == 2:
    A, B = m["ca0bd80"], m["tie"]
    common = sorted(set(A) & set(B))
    gained = [f for f in common if solved(B[f]) and not solved(A[f])]
    lost = [f for f in common if solved(A[f]) and not solved(B[f])]
    both = [f for f in common if solved(A[f]) and solved(B[f])]
    print(f"  on {len(common)} files in both: solved by both {len(both)}, gained {len(gained)}, lost {len(lost)}")
    fam = collections.defaultdict(lambda: [0, 0, 0, 0])
    for f in common:
        x = fam[A[f]["family"]]
        x[0] += 1; x[1] += solved(A[f]); x[2] += solved(B[f])
        x[3] += solved(B[f]) and A[f]["bitwuzla_machbv"] in ("sat", "unsat")
    print("  family: files, ca0bd80, tie")
    for f, x in sorted(fam.items(), key=lambda t: -t[1][0]):
        if x[1] or x[2]:
            print(f"    {f}: {x[0]}, {x[1]}, {x[2]}")
    for name, fs in (("gained", gained), ("lost", lost)):
        print(f"  {name}:")
        for f in fs:
            print(f"    {f.split('/', 2)[-1]}: {A[f]['status']} ca0bd80 {A[f]['ours']} {float(A[f]['ours_s']):.2f} s, "
                  f"tie {B[f]['ours']} {float(B[f]['ours_s']):.2f} s")
    ta = sum(float(A[f]["ours_s"]) for f in both)
    tb = sum(float(B[f]["ours_s"]) for f in both)
    print(f"  seconds on the {len(both)} both solved: ca0bd80 {ta:.1f}, tie {tb:.1f}")
    slower = sorted(((float(B[f]["ours_s"]) - float(A[f]["ours_s"]), f) for f in both), reverse=True)[:8]
    print("  most slower with the tie rule:", [(f.split('/', 2)[-1], round(d, 2)) for d, f in slower])
    faster = sorted(((float(A[f]["ours_s"]) - float(B[f]["ours_s"]), f) for f in both), reverse=True)[:8]
    print("  most faster with the tie rule:", [(f.split('/', 2)[-1], round(d, 2)) for d, f in faster])

# m499_tie.csv beside ours-3 and two rivals of the race (same machine and limits), and on the 237
if "tie" in m:
    T = m["tie"]
    okr = lambda a: a in ("sat", "unsat")
    o3 = {r["file"]: r["answer"] for r in csv.DictReader(open(P("..", "qf_bv_2026_fair_2026-12-04", "ours3_60s.csv")))}
    race = collections.defaultdict(dict)
    for r in csv.DictReader(open(P("..", "qf_bv_2026_fair_2026-12-04", "race_60s.csv"))):
        if r["file"] in T:
            race[r["file"]][r["solver"]] = r["answer"]
    fam = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
    for f, r in T.items():
        x = fam[r["family"]]
        x[0] += 1; x[1] += okr(o3[f]); x[2] += solved(r)
        x[3] += okr(race[f].get("cvc5")); x[4] += okr(race[f].get("Bitwuzla-MachBV"))
    print("m499_tie.csv by family: files, ours-3, this commit, cvc5, Bitwuzla-MachBV")
    for k, x in sorted(fam.items(), key=lambda t: -t[1][0]):
        if any(x[1:]):
            print(f"    {k}: {x}")
    rest = [x for x in fam.values() if not any(x[1:])]
    print(f"    {len(rest)} other families: {sum(x[0] for x in rest)} files, none answered")
    print("    all:", [sum(x[i] for x in fam.values()) for i in range(5)])
    print("  ours-3 only:", [f.split('/', 2)[-1] for f in T if okr(o3[f]) and not solved(T[f])],
          "this commit only:", sum(solved(T[f]) and not okr(o3[f]) for f in T))
    print("  out of memory:", [(f.split('/', 2)[-1], r["where"]) for f, r in T.items() if r["ours"] == "memout"])
    if "ca0bd80" in m:
        A = m["ca0bd80"]
        more = [f for f in T if solved(T[f]) and not okr(o3[f])]
        print(f"  of the {len(more)} this commit answers and ours-3 does not, ca0bd80 answers "
              f"{sum(solved(A[f]) for f in more)}; ca0bd80 against ours-3: more "
              f"{sum(solved(A[f]) and not okr(o3[f]) for f in A)}, fewer {sum(okr(o3[f]) and not solved(A[f]) for f in A)}")
        top = {"Sage2", "mcm", "asp", "float", "brummayerbiere2", "log-slicing", "bruttomesso"}
        rest = [f for f in A if A[f]["family"] not in top]
        print(f"  the other {len({A[f]['family'] for f in rest})} families: {len(rest)} files, "
              f"ca0bd80 {sum(solved(A[f]) for f in rest)}, this commit {sum(solved(T[f]) for f in rest)}")
    s1 = {r["file"]: r for r in csv.DictReader(open(P("..", "qf_bv_gap_2026-12-06", "step1_60s.csv")))}

    def kind(r):
        if solved(r): return "solved"
        if r["ours"] == "memout": return "memory"
        if r["cadical"] in ("sat", "unsat"): return "SAT gap"
        if r["bitwuzla_machbv"] in ("sat", "unsat") or r["bitwuzla"] in ("sat", "unsat"): return "CNF gap"
        return "nobody"
    c, g = collections.Counter(), collections.Counter()
    for f, r in s1.items():
        c[kind(r)] += 1; g[kind(r)] += solved(T[f])
    print("  the 237 by Step 1's class (files, answered now):", {k: (c[k], g[k]) for k in c},
          "answered now in all", sum(g.values()))
    print("  234ce4a only:", [(f.split('/', 2)[-1], r["ours_s"]) for f, r in s1.items() if solved(r) and not solved(T[f])])
    print("  CNF gap answered now:", [f.split('/', 2)[-1] for f, r in s1.items() if kind(r) == "CNF gap" and solved(T[f])])
