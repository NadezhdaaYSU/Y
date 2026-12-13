#!/usr/bin/env python3
"""rand3.py OUT N M SEED: writes OUT/r3_N_M_SEED.cnf, M random 3-literal
clauses over N variables (distinct variables in a clause), Python's random
module seeded with SEED."""
import random, sys
from pathlib import Path
out, n, m, seed = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
r = random.Random(seed)
cls = []
for _ in range(m):
    vs = r.sample(range(1, n + 1), 3)
    cls.append([v if r.random() < 0.5 else -v for v in vs])
(out / f"r3_{n}_{m}_{seed}.cnf").write_text(f"p cnf {n} {m}\n" + "".join(" ".join(map(str, c)) + " 0\n" for c in cls))
