#!/usr/bin/env python3
"""The discovery engine in one command, for Rado-type numbers of the family a(x1 + ... + xk) + c = b*y with r colours.

    tools/discover/discover.py A B R --k LO HI --out OUT [--cmax C] [--M 6] [--resume] [--bin DIR] [--search y]

  1. per k (rado.run_k): exact R(c) for small c by lazy SAT (rado_search.ysu), the residue test (infinite cases), a guess
     R = 1 + (ak - b + c) U/g, the upper bound Q(g, U) refuted with an LRAT proof (Y's cdcl, checked by Y's lrat_check and
     by rup.py, every clause re-checked to be a real solution), and the lower bound by a colouring of the reals in cells;
  2. across k: the smallest polynomial through U/g of the proved k but the largest, which must then predict the largest;
  3. all k (r = 3, a = 1): one parametric certificate per class k = M j + I (allk.py), counted only when
     tools/param/check_cert.py, tools/param/check_cert_b.py, Y's lrat_check and rup.py all accept it;
  4. a final check that reads every proof again from OUT alone (verify()), so nothing a resumed or interrupted run left
     behind is believed without being checked; then OUT/summary.json and OUT/summary.md.
Search (rado_search.ysu, pool.cpp, shrink.ysu) is never trusted. A stopped run goes on with --resume (the same command again): finished k
and classes are taken from OUT, after the parameters in OUT/run.json are compared (another --k range extends the run),
and re-checked by step 4.
Needs python3, a C++ compiler for pool.cpp, and four programs in Y (in --bin DIR, default bin/ at the repository's top):
cdcl and lrat_check from solver/ (`target/release/Y solver/cdcl.ysu -o bin/cdcl`), rado_search and shrink from
tools/discover/ (`target/release/Y tools/discover/rado_search.ysu -I solver -o bin/rado_search`). --search python runs the
search of steps 1 and 2 in Python instead (rado_pysat.py, which needs python-sat), --search both runs both and stops at the
first difference.
Exit 0 when every proved k and certified class passes step 4, 1 otherwise."""
import sys, os, json, math, subprocess, time, argparse, itertools, shutil
from fractions import Fraction
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
PARAM = os.path.join(HERE, '..', 'param')

def args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('a', type=int); ap.add_argument('b', type=int); ap.add_argument('r', type=int)
    ap.add_argument('--k', type=int, nargs=2, default=[2, 9]); ap.add_argument('--cmax', type=int, default=6)
    ap.add_argument('--out', required=True); ap.add_argument('--M', type=int, default=6)
    ap.add_argument('--resume', action='store_true'); ap.add_argument('--bin', default=None)
    ap.add_argument('--no-allk', action='store_true', help='stop after the fit (steps 1, 2 and 4)')
    ap.add_argument('--classes', type=int, nargs='*', default=None, help='step 3 for these classes of k mod M only')
    ap.add_argument('--search', choices=['y', 'python', 'both'], default='y', help='who searches in step 1 (default y: rado_search.ysu)')
    return ap.parse_args()

def tool(name): return os.path.join(os.environ['Y_SOLVER_BIN'], name)

def pretty(cf):
    """k^2 + 3k + 3 for the coefficients [3, 3, 1] (constant first)."""
    if not cf: return 'None'
    out = ''
    for e, c in reversed(list(enumerate(cf))):
        if c == 0: continue
        m = {0: '', 1: 'k'}.get(e, f'k^{e}'); a = abs(c)
        coef = '' if (a == 1 and e) else str(a)
        out += ((' - ' if out else '-') if c < 0 else (' + ' if out else '')) + (coef + m if e else str(a))
    return out.strip()

# Step 3's search settings, tried in this order for every class (allk.py: SCHED picks one of its own; SETTING is
# "ad,af,bd,bmin,bmax,cmin,cmax" for the pool a/ad k^2 + (bn/bd) k + d, PARTS the partition shapes, k0 the first k).
# The b = 1 entries are the six settings that closed the classes of b = 1; the last is a setting for the odd classes of b = 2 (QB: the range of the k-coefficient when a > 0).
P0 = "0:1:1 0:1:2 0:1:3 1:2:0 1:2:-1 1:3:0 1:3:1 0:1:1,0:1:1 0:1:1,0:1:2 0:1:1,1:2:0"
P2 = ("0:1:1 0:1:2 0:1:3 1:2:0 1:2:-1 1:3:0 1:3:1 1:3:0:1 1:3:0:-2 1:3:0:2 1:2:0:1 0:1:1,0:1:1 0:1:1,0:1:2 0:1:1,1:2:0 "
      "0:1:1,1:2:0:1 0:1:1,1:3:0:1 0:1:1,1:3:0:0")
P3 = "0:1:1 0:1:2 0:1:1,0:1:1 1:3:0 1:3:1 1:3:-1 0:1:1,1:3:0 1:3:0,1:3:0"
P5 = "0:1:1 0:1:2 0:1:1,0:1:1 1:3:0:1 1:3:0:-2 1:3:0:4 0:1:1,1:3:0:1 1:3:0:1,1:3:0:1 0:1:1,1:3:0:-2"
P4 = "0:1:1 0:1:1,0:1:1 1:2:0 1:2:-1 0:1:1,1:2:0 0:1:1,1:2:-1"
SETTINGS = [dict(SCHED='0'), dict(SCHED='1'),
            dict(SETTING='1,1,2,-2,4,-4,4', PARTS=P0, k0=12), dict(SETTING='1,1,3,-2,4,-3,3', PARTS=P2, k0=12),
            dict(SETTING='1,1,1,-4,8,-8,8', PARTS=P3, k0=18), dict(SETTING='1,1,1,-4,8,-8,8', PARTS=P5, k0=18),
            dict(SETTING='1,1,1,-4,9,-9,9', PARTS=P4, k0=24),
            dict(SETTING='1,1,1,-6,18,-18,18', PARTS='0:1:1 0:1:1,0:1:1', FILTER='2', k0=24),
            dict(SCHED='2'), dict(SCHED='3'), dict(SCHED='4'),
            dict(SETTING='4,1,2,-1,9,-10,10', QB='-2,3')]

def checked_proof(cnf, lrat):
    """lrat_check and rup.py both verify the proof of cnf."""
    v1 = 's VERIFIED' in subprocess.run([tool('lrat_check'), cnf, lrat], capture_output=True, text=True).stdout
    v2 = subprocess.run([sys.executable, '-I', f'{HERE}/rup.py', cnf, lrat], capture_output=True, text=True).stdout.startswith('VERIFIED')
    return v1 and v2

def cnf_sets(cnf, r):
    """the value sets behind the clauses `not all of T in colour q` of a Q(g, U) CNF on [0, U] (variable v*r + q + 1)."""
    sets, units, rest = set(), [], 0
    for line in open(cnf):
        p = line.split()
        if not p or p[0] in ('p', 'c'): continue
        lits = [int(x) for x in p[:-1]]
        if all(l < 0 for l in lits):
            vs = sorted({(-l - 1) // r for l in lits}); qs = {(-l - 1) % r for l in lits}
            if len(qs) == 1: sets.add(tuple(vs)); continue
        if len(lits) == 1: units.append(lits[0])
        rest += 1
    return sets, units

def verify(out, recs, certs, a, b, r, log):
    """step 4: every claim again, from the files in OUT alone."""
    import rado
    bad = []
    for k, rc in sorted(recs.items()):
        for c, inf in rc.get('infinite', {}).items():          # R = infinity at c: the colouring mod m, again by brute force
            if not rado.check_residue(a, b, k, int(c), int(inf['m']), [int(x) for x in inf['colouring']]): bad.append(f'k = {k}, c = {c}')
        if not str(rc.get('status', '')).startswith('PROVED'): continue
        g, U = int(rc.get('upper_g', rc['g'])), int(rc['U']) * int(rc.get('upper_g', rc['g'])) // int(rc['g'])
        cnf = rc['upper']['cnf']; lrat = cnf[:-4] + '.lrat'
        sets, units = cnf_sets(cnf, r)
        ok = os.path.exists(lrat) and checked_proof(cnf, lrat)
        ok = ok and rado.check_sets([frozenset(t) for t in sets], a, b, k, g, 0, U) and units == [1]
        cells = [int(x) for x in rc['lower']['cells']]; q = rc['lower']['q']
        ok = ok and len(cells) * int(rc['g']) == q * int(rc['U']) and rado.check_cells(   # the lower bound's g, not upper_g
            dict(enumerate(cells)), a, b, k, r, q, len(cells))
        if not ok: bad.append(f'k = {k}')
    for I, c in sorted(certs.items()):
        d = os.path.dirname(c['file']); cnf, lrat = f'{d}/class{I}.cnf', f'{d}/class{I}.lrat'
        t = f'{d}/verify{I}.cnf'
        ok = subprocess.run([sys.executable, '-I', f'{PARAM}/check_cert.py', c['file'], t], capture_output=True).returncode == 0
        ok = ok and subprocess.run([sys.executable, '-I', f'{PARAM}/check_cert_b.py', c['file'], cnf], capture_output=True).returncode == 0
        ok = ok and open(t).read() == open(cnf).read() and checked_proof(cnf, lrat)
        if not ok: bad.append(f'class {I}')
    log(f'step 4, everything read again from {out}: ' + ('all checks pass' if not bad else 'FAILED for ' + ', '.join(bad)))
    return bad

def main():
    A = args()
    A.out = os.path.abspath(A.out)
    if A.bin: os.environ['Y_SOLVER_BIN'] = os.path.abspath(A.bin)
    os.environ.setdefault('Y_SOLVER_BIN', os.path.abspath(os.path.join(HERE, '..', '..', 'bin')))
    import rado
    rado.YBIN = os.environ['Y_SOLVER_BIN']; rado.SEARCH = A.search
    for t, src in dict(cdcl='solver/cdcl.ysu', lrat_check='solver/lrat_check.ysu', rado_search='tools/discover/rado_search.ysu -I solver',
                       shrink='tools/discover/shrink.ysu -I solver').items():
        if not os.access(tool(t), os.X_OK): sys.exit(f'{tool(t)} is missing: build it with target/release/Y {src} -o {tool(t)}')
    os.makedirs(f'{A.out}/perk', exist_ok=True)
    run = dict(a=A.a, b=A.b, r=A.r, k=A.k, cmax=A.cmax, M=A.M)
    if A.resume and os.path.exists(f'{A.out}/run.json'):
        old = json.load(open(f'{A.out}/run.json'))
        if any(old.get(x) != run[x] for x in run if x != 'k'):          # another k range is fine: it extends the run
            sys.exit(f'--resume: {A.out} holds a run with other parameters ({old}); use another --out')
    elif not A.resume:
        for x in ('perk_results.json', 'summary.json', 'summary.md'):
            if os.path.exists(f'{A.out}/{x}'): os.remove(f'{A.out}/{x}')
        shutil.rmtree(f'{A.out}/allk', ignore_errors=True)
    json.dump(run, open(f'{A.out}/run.json', 'w'))
    logf = open(f'{A.out}/log.txt', 'a')
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    t0 = time.time()
    log(f'discover a={A.a} b={A.b} r={A.r} k={A.k} cmax={A.cmax} M={A.M}{" (resumed)" if A.resume else ""}  [{time.ctime()}]')
    # 1. per k
    recs = {}
    if A.resume and os.path.exists(f'{A.out}/perk_results.json'):
        for rc in json.load(open(f'{A.out}/perk_results.json')):
            if A.k[0] <= rc['k'] <= A.k[1]: recs[rc['k']] = rc
        log(f'resumed: k = {sorted(recs)} taken from {A.out}/perk_results.json (step 4 checks them again)')
    for k in range(A.k[0], A.k[1] + 1):
        if k in recs: continue
        tk = time.time(); recs[k] = rado.run_k(A.a, A.b, A.r, k, A.cmax, f'{A.out}/perk', log); recs[k]['seconds'] = round(time.time() - tk, 1)
        tmp = f'{A.out}/perk_results.json.tmp'
        json.dump([recs[x] for x in sorted(recs)], open(tmp, 'w'), indent=1, default=str); os.replace(tmp, f'{A.out}/perk_results.json')
    proved = {k: rc for k, rc in recs.items() if str(rc.get('status', '')).startswith('PROVED')}
    gk = {k: int(rc.get('upper_g', rc['g'])) for k, rc in proved.items()}
    V = {k: Fraction(int(rc['U']), int(rc['g'])) for k, rc in proved.items()}
    log(f'per-k proved: {sorted(proved)}; not proved: {sorted(set(recs) - set(proved))}')
    # 2. fit, with the largest k held out
    ks = sorted(V); cf = held = None; certs = {}; classes = []
    if len(ks) >= 4:
        cf0 = rado.fit([(k, V[k]) for k in ks[:-1]])
        pred = sum(c * Fraction(ks[-1]) ** e for e, c in enumerate(cf0)) if cf0 else None
        held = cf0 is not None and pred == V[ks[-1]]
        cf = rado.fit([(k, V[k]) for k in ks])
        log(f'U/g = {rado.poly_str(cf) if cf else None}; held-out k = {ks[-1]}: '
            f'{"predicted " + str(pred) + ", proved " + str(V[ks[-1]]) + ", agrees" if held else "no polynomial with a point to spare through the other k" if cf0 is None else "predicted " + str(pred) + ", proved " + str(V[ks[-1]]) + ", DISAGREES (the fit is refuted)"}')
    else: log('fewer than 4 proved k: no fit')
    usable = cf is not None and held and len(cf) <= 3 and A.r == 3 and A.a == 1 and not A.no_allk
    if cf is not None and held and not usable and not A.no_allk:
        log('step 3 needs r = 3, a = 1 and U/g of degree at most 2: stopping at the per-k proofs')
    if usable:
        den = 1
        for c in cf: den = den * c.denominator // math.gcd(den, c.denominator)
        top = [int(c * den) for c in cf][::-1]
        # 3. one certificate per class k = M j + I, with the g of the proved k in the class
        pool = os.path.join(A.out, 'bin', 'pool')
        if not os.access(pool, os.X_OK) or os.path.getmtime(pool) < os.path.getmtime(f'{HERE}/pool.cpp'):
            os.makedirs(os.path.dirname(pool), exist_ok=True)
            cxx = shutil.which('clang++') or shutil.which('g++') or shutil.which('c++')
            if not cxx: sys.exit('no C++ compiler for pool.cpp')
            subprocess.run([cxx, '-O2', '-std=c++17', '-o', pool, f'{HERE}/pool.cpp'], check=True)
        gcl = {}
        for k, g in gk.items(): gcl.setdefault(k % A.M, set()).add(g)
        for I in (A.classes if A.classes is not None else range(A.M)):
            gs = gcl.get(I, set())
            if len(gs) != 1: log(f'class {I} mod {A.M}: g not determined by the per-k proofs ({sorted(gs)}), skipped'); continue
            classes.append((I, gs.pop(), I + 2 * A.M))
        for I, g, k0c in classes:
            def last(n):
                p = f'{A.out}/allk/c{I}s{n}/log.txt'
                return open(p).read().strip().splitlines()[-1] if os.path.exists(p) else ''
            first = next((n for n in range(len(SETTINGS)) if 'k >=' in last(n)), None)   # certified in an earlier run
            for n, st in enumerate(SETTINGS):
                if first is not None and n < first: continue
                k0 = st.get('k0', k0c)
                od = f'{A.out}/allk/c{I}s{n}'
                done = 'k >=' in last(n)
                if A.resume and not done and last(n).startswith('classes certified:'):
                    log(f'class {I} mod {A.M} setting {n}: no certificate (earlier run)'); continue
                if not done:
                    shutil.rmtree(od, ignore_errors=True)
                    env = dict(os.environ, MAXSUP='12000000', Y_POOL=pool, **{x: v for x, v in st.items() if x != 'k0'})
                    try:
                        subprocess.run([sys.executable, f'{HERE}/allk.py', od, str(A.b), str(A.M), ','.join(map(str, top)), str(den), f'{I}:{g}:{k0}'],
                                       env=env, capture_output=True, text=True, timeout=5400)
                    except subprocess.TimeoutExpired: log(f'class {I} setting {n}: timeout'); continue
                end = last(n)
                if 'k >=' in end:
                    kst = int(end.split('k >=')[1].split()[0].rstrip(','))
                    certs[I] = dict(g=g, k_from=kst, file=f'{od}/class{I}.json', setting=n)
                    log(f'class {I} mod {A.M}: certified for k >= {kst} (setting {n}{", from an earlier run" if done else ""})'); break
                log(f'class {I} mod {A.M} setting {n}: no certificate')
    # 4. everything again from the files
    bad = verify(A.out, recs, certs, A.a, A.b, A.r, log)
    for k in list(proved):
        if f'k = {k}' in bad: del proved[k]
    for I in list(certs):
        if f'class {I}' in bad: del certs[I]
    def covered(k): return k in proved or (k % A.M in certs and k >= certs[k % A.M]['k_from'])
    exc = sorted(k for k in recs if k not in proved)
    gap = next((k for k in range(A.k[0], 10000) if not covered(k) and k not in exc), None) if certs else None
    S = dict(family=f'{A.a}(x1+..+xk) + c = {A.b}y, {A.r} colours', U_over_g=rado.poly_str(cf) if cf else None,
             held_out_k=ks[-1] if ks else None, held_out_agrees=bool(held),
             per_k_proved={k: dict(g=gk[k], U_over_g=str(V[k]), seconds=recs[k].get('seconds')) for k in sorted(proved)},
             not_proved=exc, class_certificates={I: c for I, c in sorted(certs.items())},
             classes_without_certificate=[I for I, _, _ in classes if I not in certs],
             all_k=bool(usable and A.classes is None and len(certs) == A.M and gap is None), first_gap_below_10000=gap, step4_failures=bad,
             seconds=round(time.time() - t0, 1))
    t = f'{"" if A.a == 1 else A.a}k - {A.b} + c'
    S['theorem'] = (f'PROVED: R = 1 + ({t})({pretty(cf)}) for every k >= {A.k[0]} and every c > {A.b} - {"" if A.a == 1 else A.a}k '
                    f'with g(k) | ({t}), g(k) as in the table' if S['all_k'] else
                    f'PROVED for k = {sorted(proved)} only' + (f'; CONJECTURED for all k: U/g = {S["U_over_g"]}' if cf and held else ''))
    json.dump(S, open(f'{A.out}/summary.json', 'w'), indent=1, default=str)
    with open(f'{A.out}/summary.md', 'w') as f:
        f.write(f"# {S['family']}\n\n{S['theorem']}\n\nU/g = {S['U_over_g']} (fitted on the proved k but k = {S['held_out_k']}, "
                f"which it {'predicts' if held else 'does NOT predict'})\n\nPer-k proofs: {sorted(proved)}. Not proved: {exc}.\n\n")
        f.write(f"| class mod {A.M} | g | certificate from k |\n|---|---|---|\n")
        for I, g, _ in classes: f.write(f"| {I} | {g} | {certs[I]['k_from'] if I in certs else 'not found'} |\n")
        f.write(f"\nFirst k not covered below 10000: {gap}. Step 4 (every proof read again): {'passed' if not bad else 'FAILED ' + str(bad)}.\n")
    log(S['theorem']); log(f'done in {S["seconds"]} s')
    return 1 if bad else 0

if __name__ == '__main__':
    sys.exit(main())
