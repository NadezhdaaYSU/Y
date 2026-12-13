#!/usr/bin/env python3
"""php.py OUT N...: writes OUT/phpN.cnf, N + 1 pigeons in N holes."""
import sys
from pathlib import Path
out = Path(sys.argv[1])
for n in map(int, sys.argv[2:]):
    var = lambda p, h: p * n + h + 1
    cls = [[var(p, h) for h in range(n)] for p in range(n + 1)]
    cls += [[-var(p, h), -var(q, h)] for h in range(n) for p in range(n + 1) for q in range(p + 1, n + 1)]
    (out / f"php{n}.cnf").write_text(f"p cnf {n * (n + 1)} {len(cls)}\n" + "".join(" ".join(map(str, c)) + " 0\n" for c in cls))
