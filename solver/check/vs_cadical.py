"""solver/cdcl.ysu against CaDiCaL on the same formulas, both writing text
LRAT, run one after the other: factoring circuits (factor_cnf.py) for 3
primes each at 33 to 36 bits, and 10 random 3-SAT formulas of 250 variables
at ratio 4.26 (seed 41). Every answer the same from both; every UNSAT proof
of cdcl checked by lrat_check; every model checked against the formula.
Wall clock of each run, one run each.

usage: vs_cadical.py CDCL LRAT_CHECK CADICAL WORKDIR"""
import os, random, subprocess, sys, time

CDCL, CHECK, CAD, W = sys.argv[1:5]
D = os.path.dirname(os.path.abspath(__file__))
os.makedirs(W, exist_ok=True)


def isp(x):
    i = 2
    while i * i <= x:
        if x % i == 0:
            return False
        i += 1
    return x > 1


def timed(cmd):
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r, time.time() - t


forms = []
for bits in (33, 34, 35, 36):
    p, k = 2 ** bits - 1, 0
    while k < 3:
        if isp(p):
            f = os.path.join(W, f"factor{bits}_{k}.cnf")
            subprocess.run([sys.executable, os.path.join(D, "factor_cnf.py"), str(bits // 2 + 1), str(p), f], check=True)
            forms.append((f"factor{bits}_{k} (N={p})", f, None))
            k += 1
        p -= 2
rng = random.Random(41)
for k in range(10):
    n, m = 250, int(round(4.26 * 250))
    cl = [[v if rng.random() < 0.5 else -v for v in rng.sample(range(1, n + 1), 3)] for _ in range(m)]
    f = os.path.join(W, f"random250_{k}.cnf")
    open(f, "w").write(f"p cnf {n} {m}\n" + "".join(" ".join(map(str, c)) + " 0\n" for c in cl))
    forms.append((f"random250_{k}", f, cl))
sy = sc = 0.0
py, pc = os.path.join(W, "y.lrat"), os.path.join(W, "c.lrat")
for name, f, cl in forms:
    y, ty = timed([CDCL, f, py])
    c, tc = timed([CAD, "-q", "--lrat=true", "--binary=false", f, pc])
    assert y.returncode == c.returncode and y.returncode in (10, 20), (name, y.returncode, c.returncode)
    stats = [l for l in y.stdout.splitlines() if l.startswith("c conflicts")][0].split()
    if y.returncode == 20:
        r = subprocess.run([CHECK, f, py], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout
    elif cl is not None:
        model = {int(t) for l in y.stdout.splitlines() if l.startswith("v") for t in l.split()[1:]}
        assert all(any(x in model for x in c_) for c_ in cl), name
    sy += ty
    sc += tc
    print(f"{name:32s} {'unsat' if y.returncode == 20 else 'sat  '}  cdcl {ty:7.2f} s ({int(stats[2]):7d} conflicts)"
          f"  CaDiCaL {tc:7.2f} s", flush=True)
print(f"sums: cdcl {sy:.2f} s, CaDiCaL {sc:.2f} s, CaDiCaL / cdcl {sc / sy:.2f}")
