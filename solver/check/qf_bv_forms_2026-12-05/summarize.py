"""summarize.py BLAST_CSV SOLVE_CSV CHECK_CSV LOST_LIST: the numbers of this
record's README from the three CSVs (run_blast.py's, run_solve.py's and
run_check.py's) and the list of the 51 lost files."""
import collections, csv, sys

blast, solve, check, lostf = sys.argv[1:5]
lost = set(l.strip() for l in open(lostf) if l.strip())
MODES = ("raw", "rules", "forms")

# ---- blasting: -raw, the rules of efa8917, the rules and the forms ----
by = collections.defaultdict(dict)
for r in csv.DictReader(open(blast)):
    by[r["file"]][r["mode"]] = r
print("files", len(by))
for m in MODES:
    c = collections.Counter(by[f][m]["exit"] for f in by)
    print(m, "exit codes", dict(c))
ok = [f for f in by if all(by[f][m]["exit"] == "0" for m in MODES)]
print("blasted in all three modes:", len(ok))


def tot(fs, m, k):
    return sum(int(by[f][m][k]) for f in fs)


def ratios(name, fs):
    print("%-12s %3d files:" % (name, len(fs)))
    for k in ("vars", "clauses"):
        print("   %-7s raw %11d  rules %11d (%.3f of raw)  forms %11d (%.3f of raw, %.3f of rules)" % (
            k, tot(fs, "raw", k), tot(fs, "rules", k), tot(fs, "rules", k) / tot(fs, "raw", k), tot(fs, "forms", k),
            tot(fs, "forms", k) / tot(fs, "raw", k), tot(fs, "forms", k) / tot(fs, "rules", k)))


ratios("all", ok)
ratios("random only", [f for f in ok if f not in lost])
ratios("51 lost", [f for f in ok if f in lost])
n = lambda f, m, k: int(by[f][m][k])
for k in ("vars", "clauses"):
    print("forms against rules by %s: fewer on %d, same on %d, more on %d" % (
        k, sum(n(f, "forms", k) < n(f, "rules", k) for f in ok), sum(n(f, "forms", k) == n(f, "rules", k) for f in ok),
        sum(n(f, "forms", k) > n(f, "rules", k) for f in ok)))
print("forms against raw by vars: more on %d" % sum(n(f, "forms", "vars") > n(f, "raw", "vars") for f in ok))
print("largest gains, forms against rules (clauses):")
for f in sorted(ok, key=lambda f: n(f, "forms", "clauses") / n(f, "rules", "clauses"))[:8]:
    print("  %-70s %9d -> %9d (%.3f)" % (f, n(f, "rules", "clauses"), n(f, "forms", "clauses"),
                                        n(f, "forms", "clauses") / n(f, "rules", "clauses")))
print("forms larger than rules (clauses):")
for f in sorted((f for f in ok if n(f, "forms", "clauses") > n(f, "rules", "clauses")),
                key=lambda f: -n(f, "forms", "clauses") / n(f, "rules", "clauses")):
    print("  %-70s %9d -> %9d (%.4f); vars %8d -> %8d (%.4f)" % (
        f, n(f, "rules", "clauses"), n(f, "forms", "clauses"), n(f, "forms", "clauses") / n(f, "rules", "clauses"),
        n(f, "rules", "vars"), n(f, "forms", "vars"), n(f, "forms", "vars") / n(f, "rules", "vars")))
print("the files larger with the rules than raw (vars): raw, rules, forms")
for f in sorted((f for f in ok if n(f, "rules", "vars") > n(f, "raw", "vars")),
                key=lambda f: -n(f, "rules", "vars") / n(f, "raw", "vars")):
    print("  %-70s %9d %9d %9d (%.3f of raw)" % (f, n(f, "raw", "vars"), n(f, "rules", "vars"), n(f, "forms", "vars"),
                                                 n(f, "forms", "vars") / n(f, "raw", "vars")))
print("forms larger than raw (vars):")
for f in sorted((f for f in ok if n(f, "forms", "vars") > n(f, "raw", "vars")),
                key=lambda f: -n(f, "forms", "vars") / n(f, "raw", "vars")):
    print("  %-70s %9d -> %9d (%.3f)" % (f, n(f, "raw", "vars"), n(f, "forms", "vars"), n(f, "forms", "vars") / n(f, "raw", "vars")))
for m in MODES:
    s = sorted(ok, key=lambda f: -float(by[f][m]["seconds"]))
    print(m, "seconds in all %.1f, slowest:" % sum(float(by[f][m]["seconds"]) for f in ok),
          ", ".join("%s %s s %s MB" % (f, by[f][m]["seconds"], by[f][m]["rss_mb"]) for f in s[:3]))
fam = collections.defaultdict(list)
for f in ok:
    fam[f.split("/")[0]].append(f)
print("%-40s %5s %12s %12s %12s %6s" % ("family", "files", "raw clauses", "rules", "forms", "forms/rules"))
for k, fs in sorted(fam.items(), key=lambda x: (-len(x[1]), x[0])):
    print("%-40s %5d %12d %12d %12d %6.3f" % (k, len(fs), tot(fs, "raw", "clauses"), tot(fs, "rules", "clauses"),
                                             tot(fs, "forms", "clauses"), tot(fs, "forms", "clauses") / tot(fs, "rules", "clauses")))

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
print("files with no known status:", len({r["file"] for r in rows if r["status"] not in ("sat", "unsat")}))
for mode in ("rules", "forms"):
    for solver in ("cadical", "ours"):
        sel = [r for r in rows if r["mode"] == mode and r["solver"] == solver]
        k = [r for r in sel if r["answer"] in ("sat", "unsat")]
        print("%-5s %-7s answered %2d of %d (sat %d, unsat %d), seconds on those %.1f" % (
            mode, solver, len(k), len(sel), sum(r["answer"] == "sat" for r in k), sum(r["answer"] == "unsat" for r in k),
            sum(float(r["seconds"]) for r in k)))
a = lambda f, m, s: ans[f].get((m, s)) in ("sat", "unsat")
for s in ("ours", "cadical"):
    print(s, "with the forms, not without:", sorted(f for f in ans if a(f, "forms", s) and not a(f, "rules", s)))
    print(s, "without the forms, not with:", sorted(f for f in ans if a(f, "rules", s) and not a(f, "forms", s)))
print("CaDiCaL on the forms CNF, not ours on it:", len([f for f in ans if a(f, "forms", "cadical") and not a(f, "forms", "ours")]))
print("ours on the forms CNF, not CaDiCaL on it:", sorted(f for f in ans if a(f, "forms", "ours") and not a(f, "forms", "cadical")))
fam = collections.defaultdict(list)
for f in ans:
    fam[f.split("/")[0]].append(f)
print("%-40s %5s %12s %12s %12s %12s" % ("family", "files", "ours rules", "ours forms", "cadical rules", "cadical forms"))
for k, fs in sorted(fam.items(), key=lambda x: (-len(x[1]), x[0])):
    print("%-40s %5d %12d %12d %12d %12d" % (k, len(fs), *(sum(a(f, m, s) for f in fs) for s in ("ours", "cadical")
                                                          for m in ("rules", "forms"))))

# ---- 344 files: the forms CNF through CaDiCaL, every model checked ----
rows = list(csv.DictReader(open(check)))
print()
print("check rows", len(rows))
print("answers", dict(collections.Counter(r["answer"] for r in rows)))
print("verdicts", dict(collections.Counter(r["verdict"].split()[0] if r["answer"] != "blastfail" else "blastfail" for r in rows)))
for r in rows:
    if r["verdict"] != "ok" and r["answer"] != "blastfail":
        print("  NOT OK", r)
    if r["answer"] == "blastfail":
        print("  blastfail", r["file"], r["verdict"])
print("sat answers with status sat %d, unknown status %d; unsat answers with status unsat %d, unknown status %d" % (
    sum(r["answer"] == "sat" and r["status"] == "sat" for r in rows), sum(r["answer"] == "sat" and r["status"] == "unknown" for r in rows),
    sum(r["answer"] == "unsat" and r["status"] == "unsat" for r in rows), sum(r["answer"] == "unsat" and r["status"] == "unknown" for r in rows)))
