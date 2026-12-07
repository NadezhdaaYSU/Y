"""Prints the table of README.md's speed section from engine_300s.csv:
python3 -I engine_table.py. Seconds, propagations per second (millions) and
conflicts (thousands) of each run; ratios of cdcl to "near cdcl"."""
import csv, os

HERE = os.path.dirname(os.path.abspath(__file__))
by = {}
for r in csv.DictReader(open(os.path.join(HERE, "engine_300s.csv"))):
    by.setdefault(os.path.basename(r["cnf"]).replace(".smt2.cnf", ""), {})[r["solver"]] = r
CFG = ["cdcl", "near cdcl", "plain", "default"]
answers = {f: {r["answer"] for r in d.values() if r["answer"] in ("sat", "unsat")} for f, d in by.items()}
print("answers that disagree:", [f for f, a in answers.items() if len(a) > 1])


def cell(r):
    if r["answer"] not in ("sat", "unsat"):
        return f"{r['answer']} at {float(r['seconds']):.0f} s"
    return f"{float(r['seconds']):.1f} s, {int(r['props_per_s']) / 1e6:.1f} M/s, {int(r['conflicts']) / 1e3:,.0f}k"


print("| CNF | answer | " + " | ".join(CFG) + " | cdcl / near: speed, conflicts |")
print("|---|---|" + "---|" * (len(CFG) + 1))
for f in sorted(by):
    d = by[f]
    ratio = ""
    a, b = d["cdcl"], d["near cdcl"]
    if a["props_per_s"] and b["props_per_s"]:
        ratio = (f"{int(a['props_per_s']) / int(b['props_per_s']):.2f}, "
                 f"{int(a['conflicts']) / int(b['conflicts']):.0f}x")
    print(f"| {f} | {'/'.join(sorted(answers[f])) or '-'} | " + " | ".join(cell(d[c]) for c in CFG) + f" | {ratio} |")
