"""Read every raw log of this record, check the results and summarise the times.

    python3 compare.py RAW_DIR EARLIER_RAW_DIR... [--markdown]

RAW_DIR is this record's raw/ folder; each EARLIER_RAW_DIR is the raw/ folder
of an earlier Golay record (docs/verification/golay_rebuild_2026-12-23 and
docs/verification/golay_gpu_2026-12-24), whose quad walk and elimination sums
(they agree there, as each record's own compare.py checks) are the reference
here. It fails (exit 1) unless

- every runner line says ok or - (no known count), and every count with a
  known value is that value;
- every result for a length, in every run here, has one packed sum (a count
  and a checksum of which pairs were found), and that sum is the earlier
  records' sum where they have one;
- every run reaches every length its header names and ends with exit 0 (a
  file kept as result lines only, named like elim_cpu_82.txt, holds runs of
  that length only, one result line each; their exit status was not kept;
  a run whose exit status was not written, named like aff_gpu_82_first.txt,
  must end with run_golay.py's "all as known", which it prints just before
  it exits 0 and only when every count is the known one);
- the parts of a length (--prefixes) cover its prefixes once each, in order,
  and their packed sums add up to the sum of the whole length;
- the sample at length 100 has every chunk it names, elim and aff gave the
  same sum on every paired chunk, and every extra chunk it names finished;
- every round of the timed comparisons is there (two per search, on the GPU
  and on the CPU).

With --markdown it prints the tables the README shows. A time is the minimum
over the rounds (the rounds are interleaved; the minimum is the run least
disturbed by anything else on the machine), with every round's time beside it.
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

RUN = re.compile(r"^\s*(\d+)\s+(\d+)\s+([0-9a-f]{16})\s+known=\s*(\d+|-|\?)\s+(\S+)\s+([\d.]+) s(.*)$")
PART = re.compile(r"^\s*(\d+) part (\d+):(\d+) count (\d+) packed ([0-9a-f]{16})\s+([\d.]+) s(.*)$")
HV_REF = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+([0-9a-f]{16})\s+([\d.]+) s$")
HEADER = re.compile(r"^# method (\w+) on (\w+); lengths (\d+)\.\.(\d+), depth (\d+)")
ROUND = re.compile(r"^## round (\d+) (\w+)")
EXIT = re.compile(r"^# exit (\d+)")
CHUNK_PAIR = re.compile(r"^chunk (\d+) elim ([\d.]+) ([\d.]+) s, aff ([\d.]+) ([\d.]+) s, min ratio ([\d.]+), packed ([0-9a-f]{16})")
CHUNK = re.compile(r"^chunk (\d+) aff ([\d.]+) s packed ([0-9a-f]{16})")
EXTRA = re.compile(r"^extra chunk (0x[0-9a-f]+) aff ([\d.]+) s count (\d+) packed ([0-9a-f]{16})(.*)$")
SAMPLE_HEAD = re.compile(r"^# length (\d+), depth (\d+): (\d+) chunks of (\d+) prefixes; (\d+) drawn with seed (\d+); first (\d+) paired")
EXTRA_HEAD = re.compile(r"^# extra chunks: (.*)$")
MASK = (1 << 32) - 1


def earlier_sums(raws):
    """n -> the quad walk / elimination sums of the earlier records."""
    sums = {}
    for raw in raws:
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


def verdict(path, n, pairs, known, word, problems):
    if word not in ("ok", "-"):
        problems.append(f"{path.name}: n={n} verdict {word}")
    if known not in ("-", "?") and int(known) != pairs:
        problems.append(f"{path.name}: n={n} {pairs} pairs, known {known}")


def read(raw):
    """Every run block of every file, and the sample at 100."""
    blocks, problems, sample = [], [], None
    for path in sorted(raw.glob("*.txt")):
        if path.name.startswith(("compare", "shape")):
            continue
        if path.name.startswith("sample"):
            sample = read_sample(path, problems)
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
                           lo=int(lo), hi=int(hi), depth=int(depth), res={}, parts=[], exit=None)
                blocks.append(cur)
                continue
            r = RUN.match(line)
            if r:
                n, pairs, packed, known, word, secs, extra = r.groups()
                n, pairs = int(n), int(pairs)
                if cur is None:
                    # A file kept as result lines only: its name gives the
                    # method, where and length; it has no exit line.
                    f = re.match(r"(hv|elim|aff)_(cpu|gpu)_(\d+)\.txt$", path.name)
                    if not f or any(b["file"] == path.name and b["exit"] != "not kept" for b in blocks):
                        problems.append(f"{path.name}: a result line outside a run: {line}")
                        continue
                    blocks.append(dict(file=path.name, round=None, label=None, method=f.group(1),
                                       where=f.group(2), lo=int(f.group(3)), hi=int(f.group(3)),
                                       depth=None, res={}, parts=[], exit="not kept"))
                    verdict(path, n, pairs, known, word, problems)
                    blocks[-1]["res"][n] = (pairs, packed, float(secs), extra)
                    continue
                verdict(path, n, pairs, known, word, problems)
                cur["res"][n] = (pairs, packed, float(secs), extra)
                continue
            p = PART.match(line)
            if p:
                if cur is None:
                    problems.append(f"{path.name}: a part line outside a run: {line}")
                    continue
                n, a, b, count, packed, secs, extra = p.groups()
                cur["parts"].append((int(n), int(a), int(b), int(count), packed, float(secs)))
                continue
            if line == "all as known" and cur is not None and path.name.endswith("_first.txt"):
                cur["exit"] = "all as known"
                continue
            e = EXIT.match(line)
            if e and cur is not None:
                cur["exit"] = int(e.group(1))
                cur = None
    return blocks, problems, sample


def read_sample(path, problems):
    s = dict(file=path.name, head=None, extras_named=None, pairs=[], single=[], extras=[], exit=None)
    for line in path.read_text().splitlines():
        m = SAMPLE_HEAD.match(line)
        if m:
            s["head"] = tuple(int(x) for x in m.groups())
            continue
        m = EXTRA_HEAD.match(line)
        if m:
            s["extras_named"] = [x for x in m.group(1).split(",") if x]
            continue
        m = CHUNK_PAIR.match(line)
        if m:
            c, e1, e2, a1, a2, ratio, packed = m.groups()
            s["pairs"].append((int(c), float(e1), float(e2), float(a1), float(a2), float(ratio), packed))
            continue
        m = CHUNK.match(line)
        if m:
            s["single"].append((int(m.group(1)), float(m.group(2)), m.group(3)))
            continue
        m = EXTRA.match(line)
        if m:
            s["extras"].append((int(m.group(1), 16), float(m.group(2)), int(m.group(3)), m.group(4), m.group(5)))
            continue
        e = EXIT.match(line)
        if e:
            s["exit"] = int(e.group(1))
        if "differ" in line or "Traceback" in line or "over the budget" in line:
            problems.append(f"{path.name}: {line}")
    if s["head"] is None:
        problems.append(f"{path.name}: no sample header")
        return s
    n, depth, chunks, cnt, drawn, seed, paired = s["head"]
    if len(s["pairs"]) != paired or len(s["pairs"]) + len(s["single"]) != drawn:
        problems.append(f"{path.name}: {len(s['pairs'])} paired and {len(s['single'])} other chunks, "
                        f"want {paired} and {drawn - paired}")
    if len({c for c, *_ in s["pairs"]} | {c for c, *_ in s["single"]}) != drawn:
        problems.append(f"{path.name}: a chunk drawn twice")
    if s["extras_named"] is None:
        problems.append(f"{path.name}: the extra chunks are not named")
    elif sorted(int(x, 0) for x in s["extras_named"]) != sorted(c for c, *_ in s["extras"]):
        problems.append(f"{path.name}: extra chunks named {s['extras_named']}, "
                        f"finished {[hex(c) for c, *_ in s['extras']]}")
    if s["exit"] != 0:
        problems.append(f"{path.name}: exit {s['exit']}")
    return s


def check(blocks, earlier, problems):
    by_n = defaultdict(set)
    whole = defaultdict(set)
    for b in blocks:
        if b["parts"]:
            if b["res"]:
                problems.append(f"{b['file']}: a run with both parts and whole lengths")
            if b["exit"] != 0:
                problems.append(f"{b['file']}: parts run exit {b['exit']}")
            continue
        want = set(range(b["lo"], b["hi"] + 1, 2))
        if set(b["res"]) != want:
            problems.append(f"{b['file']} round {b['round']} {b['label']}: lengths {sorted(b['res'])}, want {sorted(want)}")
        if b["exit"] not in (0, "not kept", "all as known"):
            problems.append(f"{b['file']} round {b['round']} {b['label']}: exit {b['exit']}")
        for n, (pairs, packed, _, _) in b["res"].items():
            by_n[n].add((pairs, packed))
            if b["method"] == "aff":
                whole[(n, b["depth"])].add(packed)
    for n, seen in sorted(by_n.items()):
        if len(seen) != 1:
            problems.append(f"n={n}: results differ between runs: {sorted(seen)}")
        packed = {p for _, p in seen}
        if n in earlier and packed != earlier[n]:
            problems.append(f"n={n}: sum {sorted(packed)} here, {sorted(earlier[n])} in the earlier records")
    # Parts: one file per length, its runs in order covering 0 .. 2^depth.
    parts = defaultdict(list)
    for b in blocks:
        for p in b["parts"]:
            parts[(b["file"], p[0], b["depth"])].append(p)
    for (file, n, depth), ps in parts.items():
        ps.sort(key=lambda p: p[1])
        edges = [p[1] for p in ps] + [ps[-1][2]]
        if edges[0] != 0 or edges[-1] != 1 << depth or any(p[2] != q[1] for p, q in zip(ps, ps[1:])):
            problems.append(f"{file}: parts {[(p[1], p[2]) for p in ps]} do not cover 0 .. 2^{depth} once")
        lo = sum(int(p[4], 16) & MASK for p in ps) & MASK
        hi = sum(int(p[4], 16) >> 32 for p in ps) & MASK
        total = f"{(hi << 32) | lo:016x}"
        ref = whole.get((n, depth)) or {p for _, p in by_n.get(n, set())}
        if not ref:
            problems.append(f"{file}: no whole run of length {n} to compare the parts with")
        elif {total} != ref:
            problems.append(f"{file}: parts add up to {total}, the whole length gives {sorted(ref)}")
    rounds = defaultdict(set)
    for b in blocks:
        if b["round"] is not None:
            rounds[(b["file"], b["label"])].add(b["round"])
    need = {("aff_elim_gpu.txt", "aff"): {1, 2}, ("aff_elim_gpu.txt", "elim"): {1, 2},
            ("aff_elim_cpu.txt", "aff"): {1, 2}, ("aff_elim_cpu.txt", "elim"): {1, 2}}
    for key, want in need.items():
        if rounds.get(key, set()) != want:
            problems.append(f"{key[0]} {key[1]}: rounds {sorted(rounds.get(key, set()))}, want {sorted(want)}")
    return by_n, parts, problems


def times(blocks, file, label):
    t = defaultdict(list)
    for b in blocks:
        if b["file"] == file and b["label"] == label:
            for n, (_, _, s, _) in b["res"].items():
                t[n].append(s)
    return t


def pair_table(blocks, file, title, lo):
    a, e = times(blocks, file, "aff"), times(blocks, file, "elim")
    print(title)
    print()
    print("| n | elim min (s) | elim rounds | aff min (s) | aff rounds | elim / aff |")
    print("| ---: | ---: | --- | ---: | --- | ---: |")
    for n in sorted(set(a) & set(e)):
        if n < lo:
            continue
        ratio = f"{min(e[n]) / min(a[n]):.2f}" if min(a[n]) > 0 else "-"
        print(f"| {n} | {min(e[n]):.2f} | {', '.join(f'{x:.2f}' for x in e[n])} | {min(a[n]):.2f} | "
              f"{', '.join(f'{x:.2f}' for x in a[n])} | {ratio} |")
    print()


def markdown(blocks, by_n, parts, earlier, sample):
    pair_table(blocks, "aff_elim_gpu.txt", "On the GPU: elimination and the affine search, two interleaved rounds", 40)
    pair_table(blocks, "aff_elim_cpu.txt", "On 30 CPU processes: elimination and the affine search, two interleaved rounds", 40)
    print("Single runs of the affine search on the GPU (with how it split the work)")
    print()
    print("| n | file | time (s) | launches, units, splits |")
    print("| ---: | --- | ---: | --- |")
    for b in blocks:
        if b["method"] == "aff" and b["where"] == "gpu" and b["round"] is None and not b["parts"]:
            for n, (_, _, s, extra) in sorted(b["res"].items()):
                if n >= 72:
                    note = extra.strip()
                    note = note[note.find("launches="):] if "launches=" in note else note
                    print(f"| {n} | {b['file']} | {s:.2f} | {note} |")
    print()
    for (file, n, depth), ps in sorted(parts.items()):
        print(f"Parts of length {n} at depth {depth} ({file})")
        print()
        print("| prefixes | count | packed sum | time (s) |")
        print("| --- | ---: | --- | ---: |")
        for p in ps:
            print(f"| {p[1]} to {p[2] - 1} | {p[3]} | `{p[4]}` | {p[5]:.2f} |")
        print()
    if sample and sample["head"]:
        n, depth, chunks, cnt, drawn, seed, paired = sample["head"]
        ts = [p[3] for p in sample["pairs"]] + [p[4] for p in sample["pairs"]]
        mins = [min(p[3], p[4]) for p in sample["pairs"]] + [c[1] for c in sample["single"]]
        mean = sum(mins) / len(mins)
        print(f"Length {n}, depth {depth}: {drawn} of {chunks} chunks of {cnt} prefixes (seed {seed})")
        print()
        print(f"- aff per chunk (minimum of two for the paired ones): mean {mean:.3f} s, "
              f"min {min(mins):.3f}, max {max(mins):.3f}; all times {min(ts + [c[1] for c in sample['single']]):.3f} "
              f"to {max(ts + [c[1] for c in sample['single']]):.3f} s")
        print(f"- elim / aff on the {paired} paired chunks: {', '.join(f'{p[5]:.2f}' for p in sample['pairs'])}")
        print(f"- chunks x mean: {chunks * mean:.0f} s = {chunks * mean / 86400:.2f} days (a model)")
        nz = [c for c in sample["pairs"] if c[6] != "0" * 16] + [c for c in sample["single"] if c[2] != "0" * 16]
        print(f"- chunks with a pair: {len(nz)}")
        for c, secs, count, packed, extra in sample["extras"]:
            note = extra.strip()
            note = note[note.find("launches="):] if "launches=" in note else note
            print(f"- extra chunk {c:#x}: {secs:.2f} s, {count} pairs, {note}")
        print()
    print("Every length: one result in every run here, and the earlier records' sum")
    print()
    print("| n | ordered pairs | packed sum | runs here | earlier records |")
    print("| ---: | ---: | --- | ---: | --- |")
    for n, seen in sorted(by_n.items()):
        pairs, packed = next(iter(seen))
        k = sum(1 for bl in blocks if n in bl["res"])
        e = "same" if n in earlier and {packed} == earlier[n] else ("-" if n not in earlier else "DIFFERS")
        print(f"| {n} | {pairs} | `{packed}` | {k} | {e} |")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    raw, early = Path(args[0]), [Path(a) for a in args[1:]]
    earlier = earlier_sums(early)
    blocks, problems, sample = read(raw)
    if not blocks:
        problems.append("no runs read")
    if not earlier:
        problems.append("no earlier sums read")
    if sample is None:
        problems.append("no sample at 100")
    by_n, parts, problems = check(blocks, earlier, problems)
    if not parts:
        problems.append("no parts read")
    if "--markdown" in sys.argv:
        markdown(blocks, by_n, parts, earlier, sample)
        print()
    for p in problems:
        print("PROBLEM:", p)
    results = sum(len(b["res"]) for b in blocks)
    print(f"{len(by_n)} lengths, {len(blocks)} runs, {results} results, "
          f"{sum(len(ps) for ps in parts.values())} parts, {len(problems)} problems")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
