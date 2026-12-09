"""Tables of the record from raw/: instructions and cycles per build and file (an icount CSV,
3 rounds, the median of each), and the checks each build runs (count_all.py outputs).

    python3 summarize.py [icount_final.csv]
"""
import csv, os, statistics, sys
raw = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "raw")
name = sys.argv[1] if len(sys.argv) > 1 else "icount_final.csv"
rows = list(csv.DictReader(open(os.path.join(raw, name))))
builds = list(dict.fromkeys(r["build"] for r in rows))
files = list(dict.fromkeys(r["file"] for r in rows))
short = lambda f: f.replace(".smt2.cnf", "")
def med(b, f, k):
    return statistics.median(int(r[k]) for r in rows if r["build"] == b and r["file"] == f)
print(f"{name}: builds {builds}")
for k in ("instructions", "cycles"):
    print(f"\n{k} (median of 3, 1e9; in brackets, over {builds[0]})\n")
    print("| file | " + " | ".join(builds) + " |")
    print("|---" * (len(builds) + 1) + "|")
    for f in files:
        base = med(builds[0], f, k)
        cells = [f"{med(b, f, k) / 1e9:.2f}" + ("" if b == builds[0] else f" ({med(b, f, k) / base:.3f})") for b in builds]
        print(f"| {short(f)} | " + " | ".join(cells) + " |")
    tot = {b: sum(med(b, f, k) for f in files) for b in builds}
    print("| all 5 | " + " | ".join(f"{tot[b] / 1e9:.2f}" + ("" if b == builds[0] else f" ({tot[b] / tot[builds[0]]:.3f})") for b in builds) + " |")
    spread = max((max(int(r[k]) for r in rows if r["build"] == b and r["file"] == f)
                  / min(int(r[k]) for r in rows if r["build"] == b and r["file"] == f) - 1)
                 for b in builds for f in files)
    print(f"\nlargest spread of the 3 rounds of one build and file: {100 * spread:.3f}%")
print("\nexit codes per file, every build and round:", sorted({(short(r["file"]), r["exit"]) for r in rows}))
dirs = [d for d in ("checks_orig", "checks_vf1", "checks_vf3", "checks_final") if os.path.isdir(os.path.join(raw, d))]
print("\nchecks run (1e9; count_all.py; in brackets, over checks_orig)\n")
print("| file | " + " | ".join(dirs) + " |")
print("|---" * (len(dirs) + 1) + "|")
tot = [0] * len(dirs)
for f in files:
    vals = [sum(int(l.split()[2]) for l in open(os.path.join(raw, d, f"cnt_{f}.txt")) if l.startswith("check ")) for d in dirs]
    tot = [a + b for a, b in zip(tot, vals)]
    print(f"| {short(f)} | " + " | ".join(f"{v / 1e9:.2f}" + ("" if i == 0 else f" ({v / vals[0]:.2f})") for i, v in enumerate(vals)) + " |")
print("| all 5 | " + " | ".join(f"{v / 1e9:.2f}" + ("" if i == 0 else f" ({v / tot[0]:.2f})") for i, v in enumerate(tot)) + " |")
