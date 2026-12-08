"""Conflicts of two cdcl builds on random 3-SAT (n variables, ratio r, seeds 1..k).
    python3 -I r3.py OLD NEW N RATIO K"""
import random, subprocess, sys, re, statistics
OLD, NEW, N, R, K = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
res = {"old": [], "new": []}
for seed in range(1, K + 1):
    rng = random.Random(seed * 7919 + N)
    m = int(N * R)
    cls = []
    for _ in range(m):
        vs = rng.sample(range(1, N + 1), 3)
        cls.append([v if rng.random() < 0.5 else -v for v in vs])
    with open("r.cnf", "w") as fh:
        fh.write(f"p cnf {N} {m}\n" + "".join(" ".join(map(str, c)) + " 0\n" for c in cls))
    row = []
    for k, b in (("old", OLD), ("new", NEW)):
        r = subprocess.run([b, "r.cnf", "p.lrat"], capture_output=True, text=True, timeout=600)
        c = int(re.search(r"^c conflicts (\d+)", r.stdout, re.M).group(1))
        res[k].append(c); row.append(f"{k} {r.returncode} {c}")
    print(seed, *row, flush=True)
for k in res:
    print(k, "median", statistics.median(res[k]), "sum", sum(res[k]))
