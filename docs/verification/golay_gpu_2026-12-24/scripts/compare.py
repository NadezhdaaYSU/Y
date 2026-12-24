"""Read every raw log of this record, check the results and summarise the times.

    python3 compare.py RAW_DIR EARLIER_RAW_DIR [--markdown]

RAW_DIR is this record's raw/ folder; EARLIER_RAW_DIR is the raw/ folder of
docs/verification/golay_rebuild_2026-12-23, whose quad sums (the quad walk,
elimination and the Python quad reference, which all agree there) are the
reference here. It fails (exit 1) unless

- every runner line says ok or - (no known count), and every count with a
  known value is that value;
- every result for a length, in every run here, has one packed sum (a count
  and a checksum of which pairs were found), and that sum is the earlier
  record's quad sum where that record has one;
- every run reaches every length its header names and ends with exit 0 (a
  file kept as result lines only, named like elim_cpu_80.txt or
  elim_gpu_56_depths.txt, holds runs of that length only, one result line
  each; their exit status was not kept);
- every round of the timed comparisons is there (three of the quad walk per
  variant, two of elimination per side).

With --markdown it prints the tables the README shows. A time is the minimum
over the rounds (the rounds are interleaved; the minimum is the run least
disturbed by anything else on the machine), with every round's time beside it.
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

RUN = re.compile(r"^\s*(\d+)\s+(\d+)\s+([0-9a-f]{16})\s+known=\s*(\d+|-|\?)\s+(\S+)\s+([\d.]+) s")
HV_REF = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+([0-9a-f]{16})\s+([\d.]+) s$")
HEADER = re.compile(r"^# method (\w+) on (\w+); lengths (\d+)\.\.(\d+), depth (\d+)")
ROUND = re.compile(r"^## round (\d+) (?:variant )?(\w+)")
EXIT = re.compile(r"^# exit (\d+)")


def earlier_sums(raw):
    """n -> the quad sum of the earlier record (its compare.py checked they agree)."""
    sums = {}
    for path in sorted(raw.rglob("*.txt")):
        if "suites" in path.parts or path.name.startswith("compare"):
            continue
        method = None
        m = re.match(r"(plain|hv|elim)_(cpu|gpu)_", path.name)
        if m:
            method = m.group(1)
        for line in path.read_text().splitlines():
            h = re.match(r"^# method (\w+) on (\w+)", line)
            if h:
                method = h.group(1)
                continue
            r = RUN.match(line)
            if r and method in ("hv", "elim"):
                sums.setdefault(int(r.group(1)), set()).add(r.group(3))
                continue
            r = HV_REF.match(line)
            if r:
                sums.setdefault(int(r.group(1)), set()).add(r.group(4))
    return sums


def read(raw):
    """Every run block of every file: (file, round, label, method, where, depth, {n: (pairs, packed, secs)}, exit)."""
    blocks, problems = [], []
    for path in sorted(raw.glob("*.txt")):
        if path.name.startswith("compare") or path.name.startswith("shape"):
            continue
        rnd = label = None
        cur = None
        for line in path.read_text().splitlines():
            g = ROUND.match(line)
            if g:
                rnd, label = int(g.group(1)), g.group(2)
                continue
            h = HEADER.match(line)
            if h:
                method, where, lo, hi, depth = h.groups()
                cur = dict(file=path.name, round=rnd, label=label, method=method, where=where,
                           lo=int(lo), hi=int(hi), depth=int(depth), res={}, exit=None)
                blocks.append(cur)
                continue
            r = RUN.match(line)
            if r:
                if cur is None:
                    # A file kept as result lines only (its run was filtered
                    # through grep): its name gives the method, where and
                    # length; it has no exit line.
                    f = re.match(r"(hv|elim)_(cpu|gpu)_(\d+)(_[a-z]+)?\.txt$", path.name)
                    if not f or any(b["file"] == path.name and b["exit"] != "not kept" for b in blocks):
                        problems.append(f"{path.name}: a result line outside a run: {line}")
                        continue
                    blocks.append(dict(file=path.name, round=None, label=None, method=f.group(1),
                                       where=f.group(2), lo=int(f.group(3)), hi=int(f.group(3)),
                                       depth=None, res={}, exit="not kept"))
                    n, pairs, packed, known, verdict, secs = r.groups()
                    n, pairs = int(n), int(pairs)
                    if verdict not in ("ok", "-"):
                        problems.append(f"{path.name}: n={n} verdict {verdict}")
                    if known not in ("-", "?") and int(known) != pairs:
                        problems.append(f"{path.name}: n={n} {pairs} pairs, known {known}")
                    blocks[-1]["res"][n] = (pairs, packed, float(secs))
                    continue
                n, pairs, packed, known, verdict, secs = r.groups()
                n, pairs = int(n), int(pairs)
                if verdict not in ("ok", "-"):
                    problems.append(f"{path.name}: n={n} verdict {verdict}")
                if known not in ("-", "?") and int(known) != pairs:
                    problems.append(f"{path.name}: n={n} {pairs} pairs, known {known}")
                cur["res"][n] = (pairs, packed, float(secs))
                continue
            e = EXIT.match(line)
            if e and cur is not None:
                cur["exit"] = int(e.group(1))
                cur = None
    return blocks, problems


def check(blocks, earlier, problems):
    by_n = defaultdict(set)
    for b in blocks:
        want = set(range(b["lo"], b["hi"] + 1, 2))
        if set(b["res"]) != want:
            problems.append(f"{b['file']} round {b['round']} {b['label']}: lengths {sorted(b['res'])}, want {sorted(want)}")
        if b["exit"] not in (0, "not kept"):
            problems.append(f"{b['file']} round {b['round']} {b['label']}: exit {b['exit']}")
        for n, (pairs, packed, _) in b["res"].items():
            by_n[n].add((pairs, packed))
    for n, seen in sorted(by_n.items()):
        if len(seen) != 1:
            problems.append(f"n={n}: results differ between runs: {sorted(seen)}")
        packed = {p for _, p in seen}
        if n in earlier and packed != earlier[n]:
            problems.append(f"n={n}: sum {sorted(packed)} here, {sorted(earlier[n])} in the earlier record")
    rounds = defaultdict(set)
    for b in blocks:
        if b["round"] is not None:
            rounds[(b["file"], b["label"])].add(b["round"])
    need = {("hv_gpu_ab.txt", "A"): {1, 2, 3}, ("hv_gpu_ab.txt", "B"): {1, 2, 3},
            ("elim_cpu_gpu.txt", "cpu"): {1, 2}, ("elim_cpu_gpu.txt", "gpu"): {1, 2}}
    for key, want in need.items():
        if rounds.get(key, set()) != want:
            problems.append(f"{key[0]} {key[1]}: rounds {sorted(rounds.get(key, set()))}, want {sorted(want)}")
    return by_n, problems


def times(blocks, file, label):
    t = defaultdict(list)
    for b in blocks:
        if b["file"] == file and b["label"] == label:
            for n, (_, _, s) in b["res"].items():
                t[n].append(s)
    return t


def markdown(blocks, by_n, earlier):
    a, b = times(blocks, "hv_gpu_ab.txt", "A"), times(blocks, "hv_gpu_ab.txt", "B")
    print("Quad walk on the GPU: A (bit trick) and B (popcount_u64), same compiler, three interleaved rounds")
    print()
    print("| n | A min (s) | A rounds | B min (s) | B rounds | A / B |")
    print("| ---: | ---: | --- | ---: | --- | ---: |")
    for n in sorted(set(a) & set(b)):
        print(f"| {n} | {min(a[n]):.2f} | {', '.join(f'{x:.2f}' for x in a[n])} | {min(b[n]):.2f} | "
              f"{', '.join(f'{x:.2f}' for x in b[n])} | {min(a[n]) / min(b[n]):.2f} |")
    c, g = times(blocks, "elim_cpu_gpu.txt", "cpu"), times(blocks, "elim_cpu_gpu.txt", "gpu")
    print()
    print("Elimination: 30 processes and the GPU, two interleaved rounds")
    print()
    print("| n | CPU min (s) | CPU rounds | GPU min (s) | GPU rounds | CPU / GPU |")
    print("| ---: | ---: | --- | ---: | --- | ---: |")
    for n in sorted(set(c) & set(g)):
        print(f"| {n} | {min(c[n]):.2f} | {', '.join(f'{x:.2f}' for x in c[n])} | {min(g[n]):.2f} | "
              f"{', '.join(f'{x:.2f}' for x in g[n])} | {min(c[n]) / min(g[n]):.2f} |")
    print()
    print("Every length: one result in every run here, and the earlier record's quad sum")
    print()
    print("| n | ordered pairs | packed sum | runs here | earlier record |")
    print("| ---: | ---: | --- | ---: | --- |")
    for n, seen in sorted(by_n.items()):
        pairs, packed = next(iter(seen))
        k = sum(1 for bl in blocks if n in bl["res"])
        e = "same" if n in earlier and {packed} == earlier[n] else ("-" if n not in earlier else "DIFFERS")
        print(f"| {n} | {pairs} | `{packed}` | {k} | {e} |")


def main():
    raw, early = Path(sys.argv[1]), Path(sys.argv[2])
    earlier = earlier_sums(early)
    blocks, problems = read(raw)
    if not blocks:
        problems.append("no runs read")
    if not earlier:
        problems.append("no earlier sums read")
    by_n, problems = check(blocks, earlier, problems)
    if "--markdown" in sys.argv:
        markdown(blocks, by_n, earlier)
        print()
    for p in problems:
        print("PROBLEM:", p)
    results = sum(len(b["res"]) for b in blocks)
    print(f"{len(by_n)} lengths, {len(blocks)} runs, {results} results, {len(problems)} problems")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
