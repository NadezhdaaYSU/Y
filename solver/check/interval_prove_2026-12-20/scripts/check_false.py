#!/usr/bin/env python3
"""check_false.py FPBENCH_TO_Y FILE.fpcore NAME BOUND LOG: checks, with
Python floats and no code of the compiler, a `lower` statement the prover
called false: reads the piece from LOG, evaluates the benchmark NAME of
FILE.fpcore (with the converter's own pyeval) at the piece's centre and at
10,000 seeded random points inside it, and prints the largest value found
and how many points lie below BOUND (the statement f > BOUND fails at each).
Also evaluates it at Hartmann 6's published minimiser (Surjanovic and
Bingham's test-function library) when NAME is hartman6."""
import importlib.util, random, re, sys

spec = importlib.util.spec_from_file_location("conv", sys.argv[1])
conv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conv)
path, name, bound, log = sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
form = None
for f in conv.sexprs(open(path).read()):
    if isinstance(f, list) and f and f[0] == "FPCore":
        rest = f[1:]
        if isinstance(rest[0], str):
            rest = rest[1:]
        args, rest = rest[0], rest[1:]
        props, i = {}, 0
        while i < len(rest) - 1 and isinstance(rest[i], str) and rest[i].startswith(":"):
            props[rest[i]] = rest[i + 1]
            i += 2
        if props.get(":name", "").strip('"') == name:
            form = (args, rest[i])
args, body = form
text = open(log).read()
line = text.split("At every point of the piece")[1].splitlines()[1]
piece = [(float(a), float(b)) for a, b in re.findall(r"in \[([^,\]]+), ([^\]]+)\]", line)]
assert len(piece) == len(args), (piece, args)
rng = random.Random(20261220)
pts = [[(a + b) / 2 for a, b in piece]] + [[rng.uniform(a, b) for a, b in piece] for _ in range(10000)]
vals = [conv.pyeval(body, dict(zip(args, p))) for p in pts]
print(f"piece {piece}")
print(f"centre {vals[0]!r}; largest of 10,001 points {max(vals)!r}; below {bound}: {sum(v < bound for v in vals)} of {len(vals)}")
if name == "hartman6":
    xs = [0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573]
    print(f"published minimiser {xs}: inside the piece {all(a <= x <= b for x, (a, b) in zip(xs, piece))}, f = {conv.pyeval(body, dict(zip(args, xs)))!r}")
