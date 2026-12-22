#!/usr/bin/env python3
"""table.py RECORD: README.md's tables, from RECORD/raw/{summary,races}.tsv."""
import csv
import json
import sys

raw = sys.argv[1] + "/raw/"
read = lambda f: list(csv.reader(open(raw + f), delimiter="\t"))
summary, races = read("summary.tsv")[1:], read("races.tsv")
name = lambda r: r[1].split(",")[0].replace("NVIDIA ", "").replace("GeForce ", "").replace(" Blackwell Server Edition", "").replace(" SXM6 AC", "")
row = lambda cells: "| " + " | ".join(str(c) for c in cells) + " |"
family = {"7.5": "Turing", "8.0": "Ampere", "8.6": "Ampere", "8.9": "Ada", "9.0": "Hopper", "10.0": "Blackwell", "10.3": "Blackwell", "12.0": "Blackwell"}
version = {"7.5": "6.3", "8.0": "7.0", "8.6": "7.1", "8.9": "7.8", "9.0": "8.0", "10.0": "8.7", "10.3": "8.8", "12.0": "8.7"}
cc = lambda r: r[1].split(", ")[1]
out = {}
out["CARDS"] = "\n".join(row([name(r), family[cc(r)], f"`sm_{cc(r).replace('.', '')}`, PTX {version[cc(r)]}", "at home" if r[0] == "rtx4070tis" else "rented"]) for r in summary)
out["CASES"] = "\n".join(row([name(r), r[2], r[3] or "not run"]) for r in summary)
ran = [r for r in summary if r[7] != "0"]
out["REPEAT"] = "\n".join(row([name(r), f"{int(r[5]):,}", r[6], f"{int(r[8]):,}", r[9], r[10]]) for r in ran)
out["ACCEPTED"] = f"{sum(int(r[5]) for r in ran):,}"
out["WRONG"] = str(sum(int(r[6]) for r in ran))
out["REFUSED"] = f"{sum(int(r[8]) for r in ran):,}"
cell = lambda c: [tuple(map(int, p.split("/"))) for p in c.split(" ")]


def rate(c):
    (wrong, n), (alone, _) = cell(c)
    if wrong == 0:
        return f"0 ({alone} alone)" if alone else "0"
    if wrong == n:
        return "all"
    return f"{min(99.9, 100 * wrong / n):.1f}%" if wrong / n > 0.01 else f"1 in {n / wrong:,.0f}"


refused = [r for r in races[1:] if r[1] != "accepted"]
names = {r[0]: name(r) for r in summary}
out["RACES"] = "\n".join([row(["Kernel"] + [names[g] for g in races[0][2:]]), "| --- |" + " ---: |" * len(races[0][2:])]
                         + [row(["`" + r[0].split("_grid")[0] + "`"] + [rate(c) for c in r[2:]]) for r in refused])
wrong_somewhere = [r for r in refused if any(w for c in r[2:] for w, _ in cell(c))]
assert len(refused) == 39 and len(wrong_somewhere) == 39
out["ALONE"] = str(sum(all(cell(c)[1][0] == 0 for c in r[2:]) for r in refused))
print(json.dumps(out))
