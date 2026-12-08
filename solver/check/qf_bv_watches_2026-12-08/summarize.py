"""Print every number of README.md from the files of this folder.

    python3 -I summarize.py

out/*.txt: cdcl builds (variants/*.diff) on minxor016 and on CaDiCaL's simplified copies of it;
out/run600_*.out: run600.sh; cadprobe.txt, stprobe.txt, cadbare.txt, cadstable.txt: CaDiCaL;
cad_near_vv.txt: CaDiCaL near cdcl on minxor016, verbose; cmp.txt, fam.txt, fuzz.txt, fuzz3.txt,
r3.txt: those scripts; w1_cmp.txt, w1_fam.txt: cmp.sh and fam.sh with this commit's cdcl as
"old" and W1 as "new"; test_counts.txt: the test's problems; breaks.txt (and breaks_first_run.txt): watch_breaks.py;
m499_fifo.csv: run499.sh, beside ../qf_bv_ties_2026-12-07/m499_tie.csv (cvc5 and
Bitwuzla-MachBV: the race's answers, copied into the CSV by solve.py).
"""
import collections, csv, glob, os, re, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda *a: os.path.join(HERE, *a)


def cdcl_out(path):
    """(answer, conflicts, last stat line's fields) of one cdcl run's output."""
    t = open(path).read()
    ans = re.search(r"^s (\S+)", t, re.M)
    c = re.search(r"^c conflicts (\d+)", t, re.M)
    stats = [dict(zip(l.split()[2::2], map(int, l.split()[3::2]))) for l in t.splitlines() if l.startswith("c stat ")]
    reached = max([int(x) for x in re.findall(r"at (\d+) conflicts", t)] + [s["conflicts"] for s in stats] + [0])
    ex = re.search(r"^exit (\d+) secs ([\d.]+)", t, re.M)
    return (ans.group(1) if ans else None, int(c.group(1)) if c else None, stats, reached,
            (int(ex.group(1)), float(ex.group(2))) if ex else None)


def show(path, label):
    a, c, st, reached, ex = cdcl_out(path)
    s = f"{a} in {c:,} conflicts" if a else f"no answer, {reached:,} conflicts reached"
    if ex:
        s += f" (exit {ex[0]}, {ex[1]:.1f} s)"
    if st:
        x = st[-1]
        s += f"; at {x['conflicts']:,}: learnt size {x['size_x100'] / 100:.2f} (before minimizing " \
             f"{x['pre_x100'] / 100:.2f}), LBD {x['lbd_x100'] / 100:.2f}"
    print(f"  {label:24s} {s}")


print("minxor016, 600 s (run600.sh):")
for n in ("a3c7922", "S_tie", "F"):
    show(P("out", f"run600_{n}.out"), n)

for cnf in ("minxor016", "cad_P1", "cad_P3"):
    print(f"{cnf} (stopped at 200,000 conflicts):")
    for f in sorted(glob.glob(P("out", f"{cnf}_*.txt"))):
        show(f, os.path.basename(f)[len(cnf) + 1:-4])

print("STAT and STAT_f on minxor016, every 10,000 conflicts: size, LBD")
for n in ("STAT", "STAT_f"):
    st = cdcl_out(P("out", f"minxor016_{n}.txt"))[2]
    print(f"  {n}: " + ", ".join(f"{x['conflicts'] // 1000}k {x['size_x100'] / 100:.2f}/{x['lbd_x100'] / 100:.2f}"
                                for x in st[:6]))

vv = open(P("cad_near_vv.txt")).read()
lits = re.search(r"^c learned_literals:\s+(\d+)\s+([\d.]+) per learned_clauses", vv, re.M)
conf = re.search(r"^c conflicts:\s+(\d+)", vv, re.M)
print(f"cad_near_vv.txt: {conf.group(1)} conflicts, {lits.group(2)} literals per learnt clause")

for name in ("cadprobe.txt", "stprobe.txt", "cadbare.txt", "cadstable.txt", "fuzz.txt", "fuzz3.txt"):
    if os.path.exists(P(name)):
        print(f"{name}:")
        for l in open(P(name)):
            print("  " + l.rstrip())

if os.path.exists(P("cmp.txt")):
    print("cmp.txt (minXOR by width, conflicts):")
    for l in open(P("cmp.txt")):
        m = re.search(r"w=(\d+) vars (\d+) (\d+) old (\S+) new (\S+)", l)
        if m:
            o, n = m.group(4), m.group(5)
            r = f"{int(o) / int(n):.1f} times" if o.isdigit() and n.isdigit() else ""
            print(f"  width {m.group(1)}: {m.group(2)} variables, {m.group(3)} clauses, old {o}, new {n} {r}")

for name in ("w1_cmp.txt", "w1_fam.txt"):
    pairs = [(int(m.group(1)), int(m.group(2))) for m in re.finditer(r"old (\d+) new (\d+)", open(P(name)).read())]
    print(f"{name} (old = this commit, new = W1): {pairs}; medians {statistics.median(o for o, _ in pairs):,} "
          f"and {statistics.median(n for _, n in pairs):,}; W1 fewer on {sum(n < o for o, n in pairs)} of {len(pairs)}")

if os.path.exists(P("fam.txt")):
    old, new = [], []
    for l in open(P("fam.txt")):
        m = re.search(r"old (\d+) new (\d+)", l)
        if m:
            old.append(int(m.group(1))); new.append(int(m.group(2)))
    print(f"fam.txt: {len(old)} problems, median old {statistics.median(old):,} new {statistics.median(new):,}; "
          f"new fewer on {sum(n < o for o, n in zip(old, new))}, ratio of medians "
          f"{statistics.median(old) / statistics.median(new):.1f}")

if os.path.exists(P("r3.txt")):
    print("r3.txt:")
    pairs = [(int(m.group(1)), int(m.group(2))) for m in re.finditer(r"old \d+ (\d+) new \d+ (\d+)", open(P("r3.txt")).read())]
    print(f"  {len(pairs)} seeds, new fewer on {sum(n < o for o, n in pairs)}")
    for l in open(P("r3.txt")):
        if "median" in l:
            print("  " + l.rstrip())

if os.path.exists(P("test_counts.txt")):
    print("test_counts.txt (the test's 16 problems):")
    for l in open(P("test_counts.txt")):
        m = re.search(r"^(\S+): \[([\d, ]+)\]", l)
        if m:
            v = sorted(int(x) for x in m.group(2).split(","))
            print(f"  {m.group(1)}: median {(v[7] + v[8]) / 2:,} (the test's (a + b) / 2: {(v[7] + v[8]) // 2:,}), "
                  f"min {v[0]:,}, max {v[-1]:,}")

if os.path.exists(P("breaks.txt")):
    print("breaks.txt:")
    for l in open(P("breaks.txt")):
        print("  " + l.rstrip()[:200])

rows = lambda p: {r["file"]: r for r in csv.DictReader(open(p))}
solved = lambda r: r["ours"] in ("sat", "unsat")
if os.path.exists(P("m499_fifo.csv")):
    B = rows(P("m499_fifo.csv"))
    A = rows(P("..", "qf_bv_ties_2026-12-07", "m499_tie.csv"))
    s = [r for r in B.values() if solved(r)]
    bad = [f for f, r in B.items() if solved(r) and (r["status"] in ("sat", "unsat") and r["status"] != r["ours"]
                                                     or {r["ours"], r["bitwuzla_machbv"], r["bitwuzla"]} >= {"sat", "unsat"})]
    print(f"m499_fifo.csv: {len(B)} files, solved {len(s)} ({sum(r['ours'] == 'sat' for r in s)} sat, "
          f"{sum(r['ours'] == 'unsat' for r in s)} unsat), checks {dict(collections.Counter(r['check'] for r in s))}, "
          f"not solved {dict(collections.Counter(r['ours'] for r in B.values() if not solved(r)))}, "
          f"wrong or disputed {bad}")
    common = sorted(set(A) & set(B))
    gained = [f for f in common if solved(B[f]) and not solved(A[f])]
    lost = [f for f in common if solved(A[f]) and not solved(B[f])]
    both = [f for f in common if solved(A[f]) and solved(B[f])]
    print(f"  against m499_tie.csv (a3c7922), {len(common)} files: tie {sum(solved(A[f]) for f in common)}, "
          f"fifo {sum(solved(B[f]) for f in common)}; gained {len(gained)}, lost {len(lost)}, both {len(both)}")
    sv = lambda f, name: B[f][name] in ("sat", "unsat")  # the race's answers, as solve.py copied them
    fam = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
    for f in common:
        x = fam[B[f]["family"]]
        x[0] += 1; x[1] += solved(A[f]); x[2] += solved(B[f]); x[3] += sv(f, "cvc5"); x[4] += sv(f, "bitwuzla_machbv")
    print("  family: files, a3c7922, this commit, cvc5, Bitwuzla-MachBV")
    tot = [0] * 5
    for f, x in sorted(fam.items(), key=lambda t: (-t[1][0], t[0])):
        tot = [a + b for a, b in zip(tot, x)]
        print(f"    {f}: {', '.join(map(str, x))}")
    print(f"    all: {', '.join(map(str, tot))}")
    for name, fs in (("gained", gained), ("lost", lost)):
        print(f"  {name}:")
        for f in fs:
            print(f"    {f.split('/', 2)[-1]}: {B[f]['status']} a3c7922 {A[f]['ours']} {float(A[f]['ours_s']):.2f} s, "
                  f"fifo {B[f]['ours']} {float(B[f]['ours_s']):.2f} s")
    ta = sum(float(A[f]["ours_s"]) for f in both)
    tb = sum(float(B[f]["ours_s"]) for f in both)
    print(f"  seconds on the {len(both)} both solved: a3c7922 {ta:.1f}, fifo {tb:.1f}")
    d = sorted(((float(B[f]["ours_s"]) - float(A[f]["ours_s"]), f) for f in both), reverse=True)
    print("  most slower with the change:", [(f.split('/', 2)[-1], round(x, 2)) for x, f in d[:6]])
    print("  most faster with the change:", [(f.split('/', 2)[-1], round(-x, 2)) for x, f in d[::-1][:6]])
    o3 = {r["file"]: r["answer"] for r in csv.DictReader(open(P("..", "qf_bv_2026_fair_2026-12-04", "ours3_60s.csv")))}
    okr = lambda a: a in ("sat", "unsat")
    print(f"  against ours-3 of the race (6f5f3b7): ours-3 {sum(okr(o3[f]) for f in B)}, this commit {len(s)}; "
          f"more {sum(solved(B[f]) and not okr(o3[f]) for f in B)}, fewer "
          f"{[f.split('/', 2)[-1] for f in B if okr(o3[f]) and not solved(B[f])]}")
    print("  out of memory:", [(f.split('/', 2)[-1], r["where"]) for f, r in B.items() if r["ours"] == "memout"])
    s1 = {r["file"]: r for r in csv.DictReader(open(P("..", "qf_bv_gap_2026-12-06", "step1_60s.csv")))}

    def kind(r):
        if solved(r): return "solved by 234ce4a"
        if r["ours"] == "memout": return "memory"
        if r["cadical"] in ("sat", "unsat"): return "SAT gap"
        if r["bitwuzla_machbv"] in ("sat", "unsat") or r["bitwuzla"] in ("sat", "unsat"): return "CNF gap"
        return "nobody"
    c, ga, gb = collections.Counter(), collections.Counter(), collections.Counter()
    for f, r in s1.items():
        c[kind(r)] += 1; ga[kind(r)] += solved(A[f]); gb[kind(r)] += solved(B[f])
    print("  the 237 ours-3 left unsolved, by the gap record's class (files, a3c7922, this commit):",
          {k: (c[k], ga[k], gb[k]) for k in c}, "in all", sum(ga.values()), sum(gb.values()))
    wall = [r["start"] for r in B.values()]
    print(f"  starts from {min(wall)} to {max(wall)}")
