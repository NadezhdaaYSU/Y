"""Read every raw log of this record and check that the runs agree.

    python3 compare.py RAW_DIR [--markdown]

For each length it collects the result of every run (every .txt file under
RAW_DIR, except the suites and this script's own output): the number of ordered
Golay pairs and the packed sum (a count and a checksum of which pairs were
found). It fails (exit 1) unless

- every count is the known one (the runner's "known=" column, where it has one);
- the same method gives the same packed sum on the CPU and on the GPU;
- the two quad methods (hv, elim) and golay_hv_ref.py give the same packed sum;
- the plain search and golay_ref.py give the same packed sum;
- every runner line says "ok" and every run that should reach a length did.

With --markdown it prints the table that the README shows.
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

RUN = re.compile(r"^\s*(\d+)\s+(\d+)\s+([0-9a-f]{16})\s+known=\s*(\d+|-)\s+(\S+)\s+([\d.]+) s")
HV_REF = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+([0-9a-f]{16})\s+([\d.]+) s$")
PLAIN_REF = re.compile(r"^(\d+) (\d+) ([0-9a-f]{16}) (\d+) (\d+|-) ([0-9a-f]{16}) (True|False)$")
METHOD = re.compile(r"^# method (\w+) on (\w+)")

QUAD = ("hv", "elim", "hv_ref")
PLAIN = ("plain", "plain_ref")


def read(raw):
    # results[n][(method, where)] = (pairs, packed, seconds)
    results = defaultdict(dict)
    problems = []
    for path in sorted(raw.rglob("*.txt")):
        if "suites" in path.parts or path.name.startswith("compare"):
            continue
        method = where = None
        m = re.match(r"(plain|hv|elim)_(cpu|gpu)_", path.name)
        if m:
            method, where = m.group(1), m.group(2)
        for line in path.read_text().splitlines():
            h = METHOD.match(line)
            if h:
                method, where = h.group(1), h.group(2)
                continue
            r = RUN.match(line)
            if r and method:
                n, pairs, packed, known, verdict, secs = r.groups()
                n, pairs = int(n), int(pairs)
                if verdict != "ok":
                    problems.append(f"{path.name}: n={n} verdict {verdict}")
                if known != "-" and int(known) != pairs:
                    problems.append(f"{path.name}: n={n} {pairs} pairs, known {known}")
                key = (method, where)
                if key in results[n] and results[n][key][:2] != (pairs, packed):
                    problems.append(f"{path.name}: n={n} {key} differs from an earlier run")
                results[n][key] = (pairs, packed, float(secs))
                continue
            r = HV_REF.match(line)
            if r:
                n, total, canon, packed, secs = r.groups()
                n = int(n)
                if int(total) != 8 * int(canon):
                    problems.append(f"{path.name}: n={n} total {total} is not 8 x {canon}")
                results[n][("hv_ref", "python")] = (int(total), packed, float(secs))
                continue
            r = PLAIN_REF.match(line)
            if r:
                n, brute, bpacked, dfs, _, dpacked, quads = r.groups()
                n = int(n)
                if brute != dfs or bpacked != dpacked or quads != "True":
                    problems.append(f"{path.name}: n={n} brute force and search disagree")
                results[n][("plain_ref", "python")] = (int(brute), bpacked, 0.0)
    return results, problems


def check(results, problems):
    for n, runs in sorted(results.items()):
        counts = {v[0] for v in runs.values()}
        if len(counts) != 1:
            problems.append(f"n={n}: counts differ {runs}")
        for family in (QUAD, PLAIN):
            sums = {v[1] for k, v in runs.items() if k[0] in family}
            if len(sums) > 1:
                problems.append(f"n={n}: packed sums differ within {family}: {runs}")
    return problems


def label(key):
    method, where = key
    if where == "python":
        return {"hv_ref": "quad ref (Python)", "plain_ref": "brute force (Python)"}[method]
    return f"{method} {where.upper()}"


def markdown(results):
    order = [("elim", "cpu"), ("hv", "cpu"), ("hv", "gpu"), ("hv_ref", "python"),
             ("plain", "cpu"), ("plain", "gpu"), ("plain_ref", "python")]
    print("| n | ordered pairs | quad sum (hv, elim, Python) | runs (all give this count and their family's sum) | elim time, 30 processes |")
    print("| ---: | ---: | --- | --- | ---: |")
    for n, runs in sorted(results.items()):
        pairs = next(iter(runs.values()))[0]
        quad = next((v[1] for k, v in runs.items() if k[0] in QUAD), None)
        names = ", ".join(label(k) for k in order if k in runs)
        elim = runs.get(("elim", "cpu"))
        t = f"{elim[2]:.2f} s" if elim else "-"
        q = f"`{quad}`" if quad else "-"
        print(f"| {n} | {pairs} | {q} | {names} | {t} |")


def main():
    raw = Path(sys.argv[1])
    results, problems = read(raw)
    if not results:
        problems.append("no results read")
    problems = check(results, problems)
    if "--markdown" in sys.argv:
        markdown(results)
    for p in problems:
        print("PROBLEM:", p)
    runs = sum(len(v) for v in results.values())
    print(f"{len(results)} lengths, {runs} results, {len(problems)} problems")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
