"""Random CNFs through a cdcl build: every model checked against every clause, every UNSAT proof
through lrat_check, every answer against CaDiCaL's.
    python3 -I fuzz.py CDCL LRAT_CHECK CADICAL N SEED"""
import random, subprocess, sys, os
CDCL, LC, CAD, N, SEED = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
rng = random.Random(SEED)
bad = 0; cnt = {"sat": 0, "unsat": 0}
for i in range(N):
    nv = rng.randint(3, 80)
    k = rng.choice([2, 3, 3, 3, 4])
    m = int(nv * rng.uniform(1.0, {2: 1.5, 3: 5.5, 4: 11.0}[k]))
    cls = [[rng.choice([-1, 1]) * rng.randint(1, nv) for _ in range(rng.randint(1, k))] for _ in range(m)]
    f = f"f{i}.cnf"
    with open(f, "w") as fh:
        fh.write(f"p cnf {nv} {len(cls)}\n" + "".join(" ".join(map(str, c)) + " 0\n" for c in cls))
    r = subprocess.run([CDCL, f, "p.lrat"], capture_output=True, text=True, timeout=60)
    c = subprocess.run([CAD, "-q", f], capture_output=True, text=True, timeout=60)
    want = "sat" if c.returncode == 10 else "unsat" if c.returncode == 20 else "?"
    got = "sat" if r.returncode == 10 else "unsat" if r.returncode == 20 else f"exit {r.returncode}"
    ok = got == want
    if got == "sat":
        vals = {}
        for line in r.stdout.splitlines():
            if line.startswith("v"):
                for t in line.split()[1:]:
                    x = int(t)
                    if x: vals[abs(x)] = x > 0
        ok = ok and len(vals) == nv and all(any(vals[abs(l)] == (l > 0) for l in cl) for cl in cls)
    if got == "unsat":
        v = subprocess.run([LC, f, "p.lrat"], capture_output=True, text=True, timeout=60)
        ok = ok and "s VERIFIED" in v.stdout
    if got in cnt: cnt[got] += 1
    if not ok:
        bad += 1; print("BAD", f, got, want); continue
    os.remove(f)
print("done", N, cnt, "bad", bad)
