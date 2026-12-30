#!/usr/bin/env python3
"""Rebuild and check the four-colour, seven-summand Schur computation."""
import argparse
import hashlib
import itertools
import json
import lzma
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
END = 3511
ANCHORS = (8, 49, 55)
PIVOTS = (2, 5, 6, 8, 10, 13, 19, 25, 37, 43, 49, 50, 54, 55)
SEED = ((1, 7), (7, 49), (1, 49, 55), (1, 8, 49), (7, 8, 55))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def lower():
    # Construct the colouring independently of lower.ysu.
    colours = [0] * 6
    for c in range(1, 4):
        colours = colours + [c] * (6 * len(colours) + 6) + colours
    require(len(colours) == END - 1, "wrong interval length")
    for c in range(4):
        xs = [x for x, colour in enumerate(colours, 1) if colour == c]
        sums = 1  # bit 0
        for _ in range(7):
            more = 0
            for x in xs:
                more |= sums << x
            sums = more & ((1 << (END + 1)) - 1)
        require(all(not (sums >> y & 1) for y in xs), f"invalid colour {c}")
        require(sums >> END & 1, f"missing boundary sum in colour {c}")


def check_edge(edge):
    # Every distinct summand occurs at least once. The maximum must be the sum.
    require(2 <= len(edge) <= 8 and edge == tuple(sorted(set(edge)))
            and 1 <= edge[0] < edge[-1] <= END, f"invalid edge {edge}")
    xs, y = edge[:-1], edge[-1]
    possible = {sum(xs)}
    for _ in range(7 - len(xs)):
        possible = {s + x for s in possible for x in xs if s + x <= y}
    require(y in possible, f"no seven-term sum in {edge}")


def read_edges():
    with lzma.open(HERE / "solutions.txt.xz", "rt") as f:
        edges = [tuple(map(int, line.split())) for line in f]
    require(len(edges) == 55118 and edges == sorted(set(edges)), "wrong edge list")
    for edge in edges:
        check_edge(edge)
    return edges


def extra_edges(vertices, edges):
    # The three longest branches can use additional solutions on the same set.
    known = set(vertices)
    extra = set()
    for x in vertices:
        if 7 * x in known:
            extra.add((x, 7 * x))
        for y in vertices:
            if 6 * x + y > END:
                break
            if y <= x or y == 7 * x:
                continue
            for i in range(1, 7):
                z = (7 - i) * x + i * y
                if z in known:
                    extra.add((x, y, z))
    extra.difference_update(edges)
    for edge in extra:
        check_edge(edge)
    return sorted(extra)


def build(edges):
    vertices = sorted(set(itertools.chain.from_iterable(edges)))
    early = [v for v in vertices if v <= 55]
    require(len(vertices) == 404 and len(early) == 36, "wrong vertex count")
    base = {x: 4 * i + 1 for i, x in enumerate(vertices)}

    def var(x, c):
        return base[x] + c

    def constraints(vs, es):
        for v in vs:
            yield [var(v, c) for c in range(4)]
        for edge in es:
            for c in range(4):
                yield [-var(x, c) for x in edge]

    # Colour 1 with 0 and 7 with 1. These differ because 7 = 7 * 1.
    fixed = [var(1, 0), var(7, 1)]
    cases = {}
    for k, v in enumerate(PIVOTS):
        # No colour 3 in the early set. First colour 2 in PIVOTS occurs at v.
        cases[f"verified55/{k}"] = (fixed + [var(v, 2)] + [-var(x, 3) for x in early]
                                    + [-var(x, 2) for x in PIVOTS[:k]])
    for k, a in enumerate(ANCHORS):
        # First anchor outside {0,1} is a. First early 3 is b.
        for b in early:
            if b in (1, 7) or b in ANCHORS[:k + 1]:
                continue
            cases[f"all/{a}_{b}"] = (fixed + [var(a, 2), var(b, 3)]
                                     + [-var(x, 3) for x in early if x < b]
                                     + [-var(x, c) for x in ANCHORS[:k] for c in (2, 3)])
    require(len(cases) == 110, "wrong case count")

    # An independent small SAT obligation checks coverage even if the split changes.
    # Use exactly one colour here. A genuine colouring satisfies that condition.
    for edge in SEED:
        check_edge(edge)
    cover = list(constraints(early, SEED))
    for v in early:
        for c, d in itertools.combinations(range(4), 2):
            cover.append([-var(v, c), -var(v, d)])
    cover.extend([[lit] for lit in fixed])
    for k, a in enumerate(ANCHORS):
        cover.append([-var(a, 3)] + [var(x, 2) for x in ANCHORS[:k]])
    cover.extend([-lit for lit in cube] for cube in cases.values())

    clauses = list(constraints(vertices, edges))
    body = encode(clauses)
    extra = list(constraints([], extra_edges(vertices, edges)))
    strengthened = body + encode(extra)
    yield "coverage", dimacs(4 * len(early), len(cover), encode(cover))
    for name, cube in cases.items():
        units = encode([[lit] for lit in cube])
        use_extra = name in ("all/49_36", "all/49_48", "all/49_52")
        count = len(clauses) + len(cube) + (len(extra) if use_extra else 0)
        yield name, dimacs(4 * len(vertices), count, strengthened if use_extra else body, units)


def encode(clauses):
    return "".join(" ".join(map(str, clause)) + " 0\n" for clause in clauses).encode("ascii")


def dimacs(n, m, body, units=b""):
    # Queued cases share the large clause block. Only active workers join it.
    return f"p cnf {n} {m}\n".encode("ascii"), body, units


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()


def check_case(args, entry):
    name, parts = entry
    content = b"".join(parts)
    cnf = args.work / (name + ".cnf")
    proof = args.work / (name + ".lrat")
    if not args.verify_only:
        cnf.parent.mkdir(parents=True, exist_ok=True)
        with cnf.open("xb") as f:
            f.write(content)
        require(not proof.exists(), f"proof already exists for {name}")
        r = subprocess.run([args.bin / "cdcl", cnf, proof], capture_output=True, text=True)
        require(r.returncode == 20 and "s UNSATISFIABLE" in r.stdout.splitlines(),
                f"unresolved case {name}, solver exited {r.returncode}")
    require(cnf.read_bytes() == content, f"CNF differs for {name}")
    checkers = [(args.bin / "lrat_check", "s VERIFIED")]
    if args.external:
        checkers.append((args.external, "c VERIFIED"))
    for program, expected in checkers:
        result = subprocess.run([program, cnf, proof], capture_output=True, text=True)
        require(result.returncode == 0 and expected in result.stdout.splitlines(),
                f"{program} rejected {name}")
    print(f"Verified {name}", flush=True)
    return dict(case=name, cnf=digest(cnf), lrat=digest(proof), bytes=proof.stat().st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="new output directory or existing proofs for --verify-only")
    parser.add_argument("--bin", type=Path, required=True, help="directory with Y's cdcl and lrat_check")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--external", type=Path, help="also check with drat-trim's lrat-check")
    parser.add_argument("--manifest", type=Path, help="write hashes after every proof succeeds")
    args = parser.parse_args()
    args.bin = args.bin.resolve()
    if args.external:
        args.external = args.external.resolve()
    lower()
    edges = read_edges()
    print("Lower bound and all solution sets checked.", flush=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        records = list(pool.map(lambda e: check_case(args, e), build(edges)))
    require(len(records) == 111, "incomplete verification")
    if args.manifest:
        with args.manifest.open("x") as f:
            json.dump(records, f, indent=2)
            f.write("\n")
    print("All 110 branches and their coverage verified. S(8,4) = 3511.")


if __name__ == "__main__":
    main()
