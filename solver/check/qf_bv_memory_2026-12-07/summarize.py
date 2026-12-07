"""Prints the peak table of README.md from peaks_60s.csv: python3 -I summarize.py"""
import csv, os

HERE = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(HERE, "peaks_60s.csv"))))
by = {}
for r in rows:
    by.setdefault(r["cnf"], {})[r["build"]] = r


def cell(r):
    a = r["answer"]
    a = "killed" if a == "exit -9" else a
    return f"{float(r['peak_gib']):.2f} GiB, {a} at {float(r['seconds']):.1f} s, {r['rounds']} rounds"


print("| CNF | head | fixed |")
print("|---|---|---|")
for f in sorted(by, key=lambda f: -float(by[f]["head"]["peak_gib"])):
    print(f"| {f.replace('.smt2.cnf', '')} | {cell(by[f]['head'])} | {cell(by[f]['fixed'])} |")
