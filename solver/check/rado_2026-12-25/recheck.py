#!/usr/bin/env python3
"""recheck.py certificates|pairs [--bin DIR] [--jobs J] [--only R B] [--all] [--file F] [--every N]: checks again, from the
two files here (or F), the computer half of docs/rado_numbers.md. Exit 0 only if everything passes.

certificates: each line of two_colour_certificates.jsonl is a class of k with two colours. Both certificate checkers
  (tools/param/check_cert.py, which writes the CNF, and check_cert_b.py) must accept it, cdcl must refute the CNF, and
  lrat_check and rup.py must accept the proof.
pairs: each line `r b k g` of pairs.txt is one k of x1 + ... + xk + c = b*y with r colours, V = (k + b)/b^2 for r = 2 and
  (k^2 + bk + 2b^2)/b^3 for r = 3. Upper bound: every r-colouring of 0..gV has a solution of u1 + ... + uk + g = b*u0 in one
  colour (the engine's step 4: cdcl, lrat_check, rup.py, every clause a solution). Lower bound: a colouring of the reals
  [0, V) with none (step 5, checked exactly). Together R = 1 + tV for every c with g | t, t = k - b + c >= 1.
  Without --all the pairs that take over a few minutes each (LONG) are left out, and named.
--every N takes each Nth line. DIR (default bin/ at the repository's top): cdcl, lrat_check, rado_search."""
import sys, os, json, subprocess, tempfile, time
from fractions import Fraction
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..', '..', '..')
sys.path.insert(0, os.path.join(ROOT, 'tools', 'discover'))
import rado
LONG = {(3, 2, 35), (3, 2, 44), (3, 5, 29)}

def certificate(line):
    C = json.loads(line); name = C.pop('name')
    with tempfile.TemporaryDirectory() as d:
        json.dump(C, open(f'{d}/c.json', 'w')); quiet = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        a = subprocess.run([sys.executable, '-I', f'{ROOT}/tools/param/check_cert.py', f'{d}/c.json', f'{d}/x.cnf'], **quiet).returncode == 0
        b = a and subprocess.run([sys.executable, '-I', f'{ROOT}/tools/param/check_cert_b.py', f'{d}/c.json', f'{d}/x.cnf'], **quiet).returncode == 0
        c = b and subprocess.run([f'{rado.YBIN}/cdcl', f'{d}/x.cnf', f'{d}/x.lrat'], **quiet).returncode == 20
        l = c and 's VERIFIED' in subprocess.run([f'{rado.YBIN}/lrat_check', f'{d}/x.cnf', f'{d}/x.lrat'], **quiet).stdout.split('\n')
        r = l and subprocess.run([sys.executable, '-I', f'{ROOT}/tools/discover/rup.py', f'{d}/x.cnf', f'{d}/x.lrat'], **quiet).stdout.startswith('VERIFIED')
    k0, step = C['k'][0] + C['k'][1] * C['j0'], C['k'][1]
    return a and b and c and l and r, f'{name}: b = {C["b"]}, k = {k0}, {k0 + step}, {k0 + 2 * step}, ...: g = {C["g"]}: check_cert {a}, check_cert_b {b}, cdcl {c}, lrat_check {l}, rup {r}'

def pair(p):
    r, b, k, g = p; t0 = time.time(); V = Fraction(k + b, b * b) if r == 2 else Fraction(k * k + b * k + 2 * b * b, b ** 3); U = g * V
    if U.denominator != 1: return False, f'{p}: gV is not whole'
    with tempfile.TemporaryDirectory() as d: up = rado.upper(1, b, k, g, int(U), r, d)
    lo = rado.real_colouring(1, b, k, r, V); ok = bool(up.get('ok') and lo.get('ok'))
    return ok, (f'{r} colours, b = {b}, k = {k}: R = 1 + {V} t for {g} | t: upper {up.get("ok")} {up.get("why", "")} (0..{int(U)}, {up.get("solution_sets")} '
                f'solution sets), lower {lo.get("ok")} (q = {lo.get("q")}), {time.time() - t0:.1f} s')

def use_bin(path):
    # The workers' own rado module: Python 3.14 starts them with forkserver, not fork, so the parent's setting is not theirs.
    rado.YBIN = path

if __name__ == '__main__':
    args = sys.argv[1:]; opt = lambda n, d: args[args.index(n) + 1] if n in args else d
    rado.YBIN = os.path.abspath(opt('--bin', os.path.join(ROOT, 'bin'))); jobs = int(opt('--jobs', '4'))
    if args[:1] == ['certificates']: job, work = certificate, open(opt('--file', f'{HERE}/two_colour_certificates.jsonl')).read().splitlines()
    elif args[:1] == ['pairs']:
        job, work = pair, [tuple(map(int, l.split())) for l in open(opt('--file', f'{HERE}/pairs.txt'))]
        if '--only' in args: i = args.index('--only'); work = [p for p in work if [str(p[0]), str(p[1])] == args[i + 1:i + 3]]
        if '--all' not in args:
            for p in [p for p in work if p[:3] in LONG]: work.remove(p); print(f'left out (--all runs it): {p}')
        work.sort(key=lambda p: -p[3] * (p[2] if p[0] == 3 else 0))
    else: sys.exit(__doc__)
    work = work[::int(opt('--every', '1'))]; bad = 0
    with Pool(jobs, initializer=use_bin, initargs=(rado.YBIN,)) as pool:
        for ok, said in pool.imap_unordered(job, work, chunksize=1): bad += not ok; print('ok ' if ok else 'BAD', said, flush=True)
    print(f'{len(work) - bad} of {len(work)} pass'); sys.exit(1 if bad else 0)
