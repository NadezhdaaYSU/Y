"""pick.py QF_BV_DIR FAIR_DIR OUT_DIR: the files of this record, paths
relative to QF_BV_DIR (the non-incremental/QF_BV directory of SMT-COMP
2026's benchmarks), one a line: OUT_DIR/files_344.txt all of them (in byte order),
OUT_DIR/files_lost51.txt the 51 below (in the en_US.UTF-8 collation, the
order they were run in).

- 300 at random from all of QF_BV_DIR's .smt2 files: their paths sorted
  in the en_US.UTF-8 collation (as GNU sort sorts them in that locale, not
  byte order: Sage2 among sage/...), shuffled with random.Random(20261205),
  the first 300.
- 51 that our solver of commit 6f5f3b7 did not answer in 60 s and Bitwuzla
  did, in FAIR_DIR's race (../qf_bv_2026_fair_2026-12-04): by family (the
  directory under QF_BV), each family's files shuffled with one
  random.Random(1) in sorted order of family, the first 4 (8 of Sage2).

7 files are in both, so 344 in all."""
import collections, csv, locale, os, random, sys

top, fair, outdir = sys.argv[1:4]
names = []
for d, _, fs in os.walk(top):
    for f in fs:
        if f.endswith(".smt2"):
            names.append(os.path.relpath(os.path.join(d, f), top))
locale.setlocale(locale.LC_COLLATE, "en_US.UTF-8")
names.sort(key=locale.strxfrm)
random.Random(20261205).shuffle(names)
rand300 = set(names[:300])

rows = [r for r in csv.DictReader(open(os.path.join(fair, "race_60s.csv"))) if r["solver"] != "ours"]
for r in csv.DictReader(open(os.path.join(fair, "ours3_60s.csv"))):
    r["solver"] = "ours"
    rows.append(r)
by = collections.defaultdict(dict)
for r in rows:
    by[r["file"]][r["solver"]] = r
ok = ("sat", "unsat")
lost = sorted(f for f in by if by[f]["ours"]["answer"] not in ok and by[f]["Bitwuzla"]["answer"] in ok)
fam = collections.defaultdict(list)
for f in lost:
    fam[f.split("/")[2]].append(f)
rnd = random.Random(1)
lost51 = []
for k, v in sorted(fam.items()):
    rnd.shuffle(v)
    lost51 += v[:4 if k != "Sage2" else 8]
# the race's file names start non-incremental/QF_BV/
lost51 = {os.path.relpath(f, "non-incremental/QF_BV") for f in lost51}
both = sorted(rand300 | lost51)
open(os.path.join(outdir, "files_344.txt"), "w").write("\n".join(both) + "\n")
open(os.path.join(outdir, "files_lost51.txt"), "w").write("\n".join(sorted(lost51, key=locale.strxfrm)) + "\n")
print(len(rand300), "at random,", len(lost51), "lost,", len(rand300 & lost51), "in both,", len(both), "in all")
