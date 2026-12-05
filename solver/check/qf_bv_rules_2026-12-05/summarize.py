"""summarize.py BLAST_CSV SOLVE_CSV LOST_LIST: the numbers of this record's
README from the two CSVs (run_blast.py's and run_solve.py's) and the list
of the 51 lost files."""
import collections, csv, sys

blast, solve, lostf = sys.argv[1:4]
lost = set(l.strip() for l in open(lostf) if l.strip())

# ---- blasting, with -raw and with the rules ----
by = collections.defaultdict(dict)
for r in csv.DictReader(open(blast)):
    by[r["file"]][r["mode"]] = r
print("files", len(by))
for m in ("raw", "rules"):
    c = collections.Counter(by[f][m]["exit"] for f in by)
    print(m, "exit codes", dict(c))
ok = [f for f in by if by[f]["raw"]["exit"] == "0" and by[f]["rules"]["exit"] == "0"]


def tot(fs, m, k):
    return sum(int(by[f][m][k]) for f in fs)


def ratios(name, fs):
    print("%-12s %3d files: variables %d -> %d (%.3f), clauses %d -> %d (%.3f)" % (
        name, len(fs), tot(fs, "raw", "vars"), tot(fs, "rules", "vars"), tot(fs, "rules", "vars") / tot(fs, "raw", "vars"),
        tot(fs, "raw", "clauses"), tot(fs, "rules", "clauses"), tot(fs, "rules", "clauses") / tot(fs, "raw", "clauses")))


ratios("all", ok)
ratios("random only", [f for f in ok if f not in lost])
ratios("51 lost", [f for f in ok if f in lost])
v = lambda f, m: int(by[f][m]["vars"])
print("rules fewer variables on", sum(v(f, "rules") < v(f, "raw") for f in ok),
      "same on", sum(v(f, "rules") == v(f, "raw") for f in ok),
      "more on", sum(v(f, "rules") > v(f, "raw") for f in ok))
for f in sorted((f for f in ok if v(f, "rules") > v(f, "raw")), key=lambda f: -v(f, "rules") / v(f, "raw")):
    print("  more: %-70s %9d -> %9d (%.2f)" % (f, v(f, "raw"), v(f, "rules"), v(f, "rules") / v(f, "raw")))
for m in ("raw", "rules"):
    s = sorted(ok, key=lambda f: -float(by[f][m]["seconds"]))
    print(m, "seconds in all %.1f, slowest:" % sum(float(by[f][m]["seconds"]) for f in ok),
          ", ".join("%s %s s %s MB" % (f, by[f][m]["seconds"], by[f][m]["rss_mb"]) for f in s[:3]))
fam = collections.defaultdict(list)
for f in ok:
    fam[f.split("/")[0]].append(f)
print("%-40s %5s %12s %12s %6s" % ("family", "files", "raw vars", "rules vars", "ratio"))
for k, fs in sorted(fam.items(), key=lambda x: (-len(x[1]), x[0])):
    print("%-40s %5d %12d %12d %6.3f" % (k, len(fs), tot(fs, "raw", "vars"), tot(fs, "rules", "vars"),
                                       tot(fs, "rules", "vars") / tot(fs, "raw", "vars")))

# ---- the 51 lost files: both CNFs through CaDiCaL and cdcl ----
rows = list(csv.DictReader(open(solve)))
print()
print("solve rows", len(rows), "files", len({r["file"] for r in rows}))
wrong = [r for r in rows if r["answer"] in ("sat", "unsat") and r["status"] in ("sat", "unsat") and r["answer"] != r["status"]]
print("answers against the file's status: wrong", len(wrong), wrong)
ans = collections.defaultdict(dict)
for r in rows:
    ans[r["file"]][(r["mode"], r["solver"])] = r["answer"]
dis = [f for f in ans if len({a for a in ans[f].values() if a in ("sat", "unsat")}) > 1]
print("files where two answers disagree:", len(dis), dis)
unk = sorted({r["file"] for r in rows if r["status"] not in ("sat", "unsat")})
print("files with no known status:", len(unk))
for mode in ("raw", "rules"):
    for solver in ("cadical", "ours"):
        sel = [r for r in rows if r["mode"] == mode and r["solver"] == solver]
        n = [r for r in sel if r["answer"] in ("sat", "unsat")]
        print("%-5s %-7s answered %2d of %d (sat %d, unsat %d), seconds on those %.1f" % (
            mode, solver, len(n), len(sel), sum(r["answer"] == "sat" for r in n), sum(r["answer"] == "unsat" for r in n),
            sum(float(r["seconds"]) for r in n)))
a = lambda f, m, s: ans[f].get((m, s)) in ("sat", "unsat")
print("ours with the rules, not without:", sorted(f for f in ans if a(f, "rules", "ours") and not a(f, "raw", "ours")))
print("ours without the rules, not with:", sorted(f for f in ans if a(f, "raw", "ours") and not a(f, "rules", "ours")))
print("CaDiCaL on our rules CNF, not ours on it:", len([f for f in ans if a(f, "rules", "cadical") and not a(f, "rules", "ours")]))
print("ours on the rules CNF, not CaDiCaL:", sorted(f for f in ans if a(f, "rules", "ours") and not a(f, "rules", "cadical")))
fam = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
for f in ans:
    k = fam[f.split("/")[0]]
    k[0] += 1
    k[1] += a(f, "raw", "ours")
    k[2] += a(f, "rules", "ours")
    k[3] += a(f, "raw", "cadical")
    k[4] += a(f, "rules", "cadical")
print("%-40s %5s %8s %10s %11s %13s" % ("family", "files", "ours raw", "ours rules", "CaDiCaL raw", "CaDiCaL rules"))
for k, x in sorted(fam.items(), key=lambda x: (-x[1][0], x[0])):
    print("%-40s %5d %8d %10d %11d %13d" % (k, *x))
