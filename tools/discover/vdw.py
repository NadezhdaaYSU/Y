#!/usr/bin/env python3
"""The discovery engine's second kind of problem: two-colour van der Waerden numbers and their palindromic versions.

    tools/discover/vdw.py --k K --t LO HI --out OUT [--palindromic] [--hold H] [--resume] [--bin DIR] [--cnc-from N]

w(2; K, t): the least n such that every 2-colouring of {1..n} has a K-term arithmetic progression in colour 0 or a t-term
one in colour 1. Palindromic (Ahmed, Kullmann and Snevily, 2014): the colourings with colour(v) = colour(n+1-v); then
pdw(2; K, t) = (p, q), p the largest number such that every n <= p has such a colouring, q the smallest such that no
n >= q has one.

For each t (as discover.py does for each k):
  1. data: the threshold by search (Y's cdcl; untrusted). Plain: the least n with no colouring, by bisection (a colouring
     of {1..n} restricts to {1..n-1}). Palindromic: for each parity the largest n with a colouring, by bisection over
     that parity (Lemma 1: a palindromic colouring of {1..n} gives one of {1..n-2}, by dropping 1 and n and shifting;
     so for each parity the n with a colouring are an initial segment, p - 1 and q - 1 are the two largest, one odd and
     one even, and four answers decide (p, q): colourings at p - 1 and q - 1, none at p + 1 and q + 1);
  2. proofs: each colouring checked directly against the definition (check_colouring, which does not read the CNF); each
     "no colouring" an LRAT proof from Y's cdcl, checked by Y's lrat_check, by rup.py when small, and its CNF rebuilt by a
     second encoder (check_cnf) that must give exactly the same clauses. From --cnc-from variables on, solver/cnc.py's
     cube and conquer refutes instead: lrat_check checks every piece's proof as it is made, and cnc.py deletes it then,
     so step 4 reads cnc.py's record (answer, formula hash, every piece checked) and does not run lrat_check again there;
  3. pattern: the simplest quasi-polynomial in t (degree <= 2, period <= 4) through the values at every t but the H
     largest, which must then predict those H (held out). If none fits, a power law v ~ C t^e fitted on the same t is
     reported with its errors on the held-out t: a measurement, never a theorem;
  4. everything again from the files in OUT (verify), as in discover.py; then OUT/summary.json and OUT/summary.md.
A stopped run goes on with --resume. Exit 0 when step 4 passes."""
import sys, os, json, math, subprocess, time, argparse, itertools, shutil
from fractions import Fraction
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

def args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--k', type=int, required=True); ap.add_argument('--t', type=int, nargs=2, required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--palindromic', action='store_true')
    ap.add_argument('--hold', type=int, default=2); ap.add_argument('--resume', action='store_true')
    ap.add_argument('--bin', default=None); ap.add_argument('--cnc-from', type=int, default=10 ** 9,
                    help='use solver/cnc.py for a refutation with at least this many variables')
    ap.add_argument('--cubes', type=int, default=400)
    ap.add_argument('--search-limit', type=float, default=60,
                    help='seconds a search call on --cnc-from variables or more runs one cdcl before solver/cnc.py decides it')
    ap.add_argument('--setting', default='2', choices=['0', '1', '2'], help="cdcl's search setting (2: for small hard combinatorial formulas)")
    return ap.parse_args()

def tool(name): return os.path.join(os.environ['Y_SOLVER_BIN'], name)

# pdw(2; 3, t) = (p, q) as published by Ahmed, Kullmann and Snevily (Discrete Applied Mathematics 174, 2014), t = 3..27:
# compared with what this engine computes, never used by it.
PUBLISHED_PDW3 = {3: (6, 9), 4: (15, 16), 5: (16, 21), 6: (30, 31), 7: (41, 44), 8: (52, 57), 9: (62, 77), 10: (93, 94),
                  11: (110, 113), 12: (126, 135), 13: (142, 155), 14: (174, 183), 15: (200, 205), 16: (232, 237),
                  17: (256, 279), 18: (299, 312), 19: (338, 347), 20: (380, 389), 21: (400, 405), 22: (444, 463),
                  23: (506, 507), 24: (568, 593), 25: (586, 607), 26: (634, 643), 27: (664, 699)}
# w(2; 3, t), the exact values in Ahmed, Kullmann, Snevily, "On the van der Waerden numbers w(2;3,t)", arXiv:1102.5433
PUBLISHED_W3 = {3: 9, 4: 18, 5: 22, 6: 32, 7: 46, 8: 58, 9: 77, 10: 97, 11: 114, 12: 135, 13: 160, 14: 186, 15: 218, 16: 238,
                17: 279, 18: 312, 19: 349}

# ---------- the encoding (trusted) and a second, separately written one that checks it ----------
def clauses(n, K, t, pal):
    """variable i is the colour of i (and of n+1-i when palindromic); true = colour 1. A K-AP gives 'not all colour 0',
    a t-AP 'not all colour 1'. Repeated clauses are written once."""
    f = (lambda v: min(v, n + 1 - v)) if pal else (lambda v: v)
    out, seen = [], set()
    for L, sign in ((K, 1), (t, -1)):
        for d in range(1, n):
            if 1 + (L - 1) * d > n: break
            for a in range(1, n - (L - 1) * d + 1):
                c = tuple(sorted({sign * f(a + j * d) for j in range(L)}))
                if c not in seen: seen.add(c); out.append(c)
    return ((n + 1) // 2 if pal else n), out

def check_cnf(n, K, t, pal, path):
    """the CNF at path has exactly the clauses of the definition, enumerated here by sets of positions, not by (a, d)."""
    m = (n + 1) // 2 if pal else n
    want = set()
    for L, sign in ((K, 1), (t, -1)):
        if L > n: continue
        for first in range(1, n + 1):
            for last in range(first + L - 1, n + 1):
                if (last - first) % (L - 1): continue
                step = (last - first) // (L - 1)
                pos = list(range(first, last + 1, step))
                want.add(frozenset(sign * (min(v, n + 1 - v) if pal else v) for v in pos))
    have, nv = set(), None
    for line in open(path):
        p = line.split()
        if not p or p[0] == 'c': continue
        if p[0] == 'p': nv = int(p[2]); continue
        have.add(frozenset(int(x) for x in p[:-1]))
    return nv == m and have == want

def check_colouring(n, K, t, pal, col):
    """col[v] for v = 1..n (a list of n values 0/1): palindromic if asked, no K-AP in colour 0, no t-AP in colour 1."""
    if len(col) != n or any(c not in (0, 1) for c in col): return False
    if pal and any(col[v] != col[n - 1 - v] for v in range(n)): return False
    for c, L in ((0, K), (1, t)):
        S = {v for v in range(n) if col[v] == c}
        for a in S:
            for d in range(1, n):
                if a + (L - 1) * d >= n: break
                if all(a + j * d in S for j in range(L)): return False
    return True

def rup_ok(cnf, lrat):
    return subprocess.run([sys.executable, '-I', f'{HERE}/rup.py', cnf, lrat], capture_output=True, text=True).stdout.startswith('VERIFIED')

# ---------- one instance ----------
class Inst:
    def __init__(self, A, out):
        self.A, self.out, self.cache = A, out, {}
    def solve(self, n, t, prove):
        """(True, colouring) or (False, proof record); search unless prove, when the answer is certified."""
        A = self.A; key = (n, t, prove)
        if n == 0: return (True, [])                     # the empty colouring
        if key in self.cache: return self.cache[key]
        if not prove and (n, t, True) in self.cache: return self.cache[(n, t, True)]   # a certified answer serves the search
        tag = f'{"p" if A.palindromic else "w"}{A.k}_{t}_n{n}'
        cnf = f'{self.out}/{tag}.cnf'; lrat = f'{self.out}/{tag}.lrat'
        nv, cl = clauses(n, A.k, t, A.palindromic)
        with open(cnf, 'w') as f:
            f.write(f'p cnf {nv} {len(cl)}\n'); f.writelines(' '.join(map(str, c)) + ' 0\n' for c in cl)
        if prove and nv >= A.cnc_from:
            w = f'{self.out}/{tag}.cnc'
            r = subprocess.run([sys.executable, os.path.join(HERE, '..', '..', 'solver', 'cnc.py'), cnf, w, '--cubes', str(A.cubes),
                                '--bin', os.environ['Y_SOLVER_BIN'], '--resume', '--quiet', '--setting', A.setting], capture_output=True, text=True)
            code, outp = r.returncode, r.stdout
            if code == 20:
                res = (False, dict(cnf=cnf, cnc=w, vars=nv, clauses=len(cl)))
                self.cache[key] = res; return res
        elif prove:
            r = subprocess.run([tool('cdcl'), cnf, lrat, A.setting], capture_output=True, text=True)
            code, outp = r.returncode, r.stdout
        else:   # search: no proof written; a call that runs long on a large formula goes to cube and conquer (4 cores)
            try:
                r = subprocess.run([tool('cdcl'), cnf, os.devnull, A.setting], capture_output=True, text=True,
                                   timeout=A.search_limit if nv >= A.cnc_from else None)
                code, outp = r.returncode, r.stdout
            except subprocess.TimeoutExpired:
                os.remove(cnf)
                res = self.solve(n, t, True)
                self.cache[key] = res; return res
        if code == 10:
            val = {abs(int(x)): int(x) > 0 for l in outp.splitlines() if l.startswith('v') for x in l.split()[1:] if x != '0'}
            col = [1 if val.get((min(v, n + 1 - v) if A.palindromic else v), False) else 0 for v in range(1, n + 1)]
            res = (True, col)
            for p in (cnf, lrat):
                if os.path.exists(p): os.remove(p)
        elif code == 20:
            res = (False, dict(cnf=cnf, lrat=lrat, vars=nv, clauses=len(cl)))
            if not prove: os.remove(cnf); res = (False, None)
        else: raise RuntimeError(f'cdcl gave no answer at n = {n}, t = {t}: {outp[-200:]}')
        self.cache[key] = res
        return res

def largest_sat(I, t, parity, lo_sat, near=False):
    """the largest n of this parity with a colouring (search), given one of this parity with a colouring; the steps up
    double from 2, and when the start is near the answer (the last t's value) they stop growing at lo/16, so no call lands
    far above the answer, where a refutation can cost as much as the one at the answer."""
    lo = lo_sat; hi = lo + 2
    while I.solve(hi, t, False)[0]:
        step = 2 * (hi - lo)
        if near: step = min(step, max(2, (hi // 16) // 2 * 2))
        lo, hi = hi, hi + step
    while hi - lo > 2:                                   # lo has a colouring, hi has none, both of this parity
        mid = lo + 2 * (((hi - lo) // 2) // 2)
        if I.solve(mid, t, False)[0]: lo = mid
        else: hi = mid
    return lo

def run_t(I, t, log, prev=None):
    """prev: the record of t - 1, whose colourings start the search when they still are colourings for t (a guess only:
    every start is checked by a search call, and the answer is certified below)."""
    A = I.A; t0 = time.time()
    starts = sorted(int(n) for n in (prev or {}).get('colourings', {}))
    def start(parity):
        for n in starts:
            if n % 2 == parity and I.solve(n, t, False)[0]: return n
        return parity
    if A.palindromic:
        so, se = start(1), start(0)
        Mo = largest_sat(I, t, 1, so, so > 1); Me = largest_sat(I, t, 0, se, se > 0)
        p, q = min(Mo, Me) + 1, max(Mo, Me) + 1
        sat_at, unsat_at, value = [p - 1, q - 1], [p + 1, q + 1], [p, q]
    else:
        lo = next((n for n in starts if I.solve(n, t, False)[0]), 1); step = 1; hi = lo + 1; near = lo > 1
        while I.solve(hi, t, False)[0]:
            lo, step = hi, 2 * step
            if near: step = min(step, max(1, hi // 16))
            hi = lo + step
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if I.solve(mid, t, False)[0]: lo = mid
            else: hi = mid
        sat_at, unsat_at, value = [hi - 1], [hi], [hi]
    rec = dict(t=t, value=value, colourings={}, proofs={})
    for n in sat_at:
        ok, col = I.solve(n, t, True)
        if not ok: rec['status'] = f'search said a colouring exists at n = {n} but cdcl found none'; return rec
        rec['colourings'][str(n)] = ''.join(map(str, col))
    for n in unsat_at:
        ok, pr = I.solve(n, t, True)
        if ok: rec['status'] = f'a colouring at n = {n}, which the search ruled out'; return rec
        rec['proofs'][str(n)] = pr
    rec['seconds'] = round(time.time() - t0, 1); rec['status'] = 'computed; step 4 checks it'
    log(f'  t = {t}: {"(p, q) = " + str(tuple(value)) if A.palindromic else "w = " + str(value[0])}  '
        f'(colourings at {sat_at}, refutations at {unsat_at}; {rec["seconds"]} s)')
    return rec

# ---------- step 3: patterns ----------
def quasi_fit(pts, dmax=2, pmax=4):
    """the simplest (period, degree) quasi-polynomial through every point: on each residue class of t mod period a
    polynomial of that degree, fitted on d + 2 or more points so that each class has one spare point."""
    import rado
    for P in range(1, pmax + 1):
        for d in range(0, dmax + 1):
            polys, ok = {}, True
            for r in range(P):
                cls = [(t, v) for t, v in pts if t % P == r]
                if len(cls) < d + 2: ok = False; break
                cf = rado.fit(cls[:d + 1] + cls[d + 1:])
                if cf is None or len(cf) > d + 1: ok = False; break
                polys[r] = cf
            if ok: return P, d, polys
    return None

def predict(fitd, t):
    P, d, polys = fitd
    return sum(c * Fraction(t) ** e for e, c in enumerate(polys[t % P]))

def power_law(pts):
    xs = [math.log(t) for t, _ in pts]; ys = [math.log(v) for _, v in pts]; n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    e = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return math.exp(my - e * mx), e

def patterns(recs, A, log):
    ts = sorted(recs); names = ['p', 'q'] if A.palindromic else ['w']
    out = {}
    for i, nm in enumerate(names):
        pts = [(t, recs[t]['value'][i]) for t in ts]
        train, held = pts[:-A.hold] if A.hold else pts, pts[-A.hold:] if A.hold else []
        fitd = quasi_fit(train) if len(train) >= 3 else None
        if fitd:
            ok = all(predict(fitd, t) == v for t, v in held)
            desc = '; '.join(f't = {r} mod {fitd[0]}: {poly(fitd[2][r])}' for r in sorted(fitd[2]))
            out[nm] = dict(kind='quasi-polynomial', period=fitd[0], degree=fitd[1], formula=desc, held_out=[t for t, _ in held],
                           held_out_agrees=ok, status=('CONJECTURED (fits the data and predicts the held-out t)' if ok
                                                      else 'REFUTED by the held-out t'))
            log(f'  {nm}(t): {desc}; held-out t = {[t for t, _ in held]}: {"agrees" if ok else "DISAGREES (refuted)"}')
        else:
            C, e = power_law(train) if len(train) >= 2 else (None, None)
            errs = {t: round((C * t ** e - v) / v * 100, 1) for t, v in held} if C else {}
            out[nm] = dict(kind='power law (no quasi-polynomial of degree <= 2 and period <= 4 fits)',
                           formula=f'{nm}(t) ~ {C:.4g} t^{e:.4g}' if C else None, held_out_error_percent=errs,
                           status='EXPERIMENTALLY measured growth, not a formula')
            log(f'  {nm}(t): no quasi-polynomial (degree <= 2, period <= 4) fits; power law {out[nm]["formula"]}, '
                f'error on the held-out t (percent): {errs}')
    return out

def poly(cf):
    return ' + '.join(f'{c}*t^{e}' if e else f'{c}' for e, c in reversed(list(enumerate(cf))) if c) or '0'

# ---------- step 4 ----------
def verify(recs, A, log):
    bad = []
    for t, rc in sorted(recs.items()):
        ok = True
        for n, s in rc['colourings'].items():
            ok = ok and check_colouring(int(n), A.k, t, A.palindromic, [int(ch) for ch in s])
        for n, pr in rc['proofs'].items():
            ok = ok and check_cnf(int(n), A.k, t, A.palindromic, pr['cnf'])
            if 'cnc' in pr:
                R = json.load(open(os.path.join(pr['cnc'], 'result.json'))) if os.path.exists(os.path.join(pr['cnc'], 'result.json')) else {}
                ok = ok and R.get('answer') == 'UNSATISFIABLE' and R.get('formula_sha256') == sha256(pr['cnf'])
                ok = ok and R.get('checked') in ('piece by piece', 'one proof') and R.get('pieces_done') == R.get('cubes', -2) + 1
            else:
                ok = ok and 's VERIFIED' in subprocess.run([tool('lrat_check'), pr['cnf'], pr['lrat']], capture_output=True, text=True).stdout
                if os.path.getsize(pr['lrat']) < 20 << 20: ok = ok and rup_ok(pr['cnf'], pr['lrat'])
        v = rc['value']
        if A.palindromic:
            p, q = v; ok = ok and sorted(map(int, rc['colourings'])) == [p - 1, q - 1] and sorted(map(int, rc['proofs'])) == [p + 1, q + 1]
            ok = ok and (q - p) % 2 == 1
        else:
            ok = ok and list(map(int, rc['colourings'])) == [v[0] - 1] and list(map(int, rc['proofs'])) == [v[0]]
        if not ok: bad.append(f't = {t}')
    log('step 4, everything read again from the files: ' + ('all checks pass' if not bad else 'FAILED for ' + ', '.join(bad)))
    return bad

def sha256(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def main():
    A = args(); A.out = os.path.abspath(A.out)
    if A.bin: os.environ['Y_SOLVER_BIN'] = os.path.abspath(A.bin)
    os.environ.setdefault('Y_SOLVER_BIN', os.path.abspath(os.path.join(HERE, '..', '..', 'bin')))
    for x in ('cdcl', 'lrat_check'):
        if not os.access(tool(x), os.X_OK): sys.exit(f'{tool(x)} is missing: build it with target/release/Y solver/{x}.ysu -o ...')
    os.makedirs(f'{A.out}/inst', exist_ok=True)
    run = dict(kind='vdw', k=A.k, palindromic=A.palindromic)
    if A.resume and os.path.exists(f'{A.out}/run.json'):
        old = json.load(open(f'{A.out}/run.json'))
        if any(old.get(x) != v for x, v in run.items()): sys.exit(f'--resume: {A.out} holds another run ({old}); use another --out')
    json.dump(run, open(f'{A.out}/run.json', 'w'))
    logf = open(f'{A.out}/log.txt', 'a')
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    t0 = time.time(); name = f'{"pdw" if A.palindromic else "w"}(2; {A.k}, t)'
    log(f'vdw: {name}, t = {A.t[0]}..{A.t[1]}, held out {A.hold}{" (resumed)" if A.resume else ""}  [{time.ctime()}]')
    recs = {}
    if A.resume and os.path.exists(f'{A.out}/results.json'):
        for rc in json.load(open(f'{A.out}/results.json')):
            if A.t[0] <= rc['t'] <= A.t[1] and rc.get('status', '').startswith('computed'): recs[rc['t']] = rc
        log(f'resumed: t = {sorted(recs)} taken from {A.out}/results.json (step 4 checks them again)')
    I = Inst(A, f'{A.out}/inst')
    for t in range(A.t[0], A.t[1] + 1):
        if t in recs: continue
        rc = run_t(I, t, log, recs.get(t - 1))
        if not rc['status'].startswith('computed'): log(f'  t = {t}: {rc["status"]}'); continue
        recs[t] = rc
        tmp = f'{A.out}/results.json.tmp'
        json.dump([recs[x] for x in sorted(recs)], open(tmp, 'w'), indent=1); os.replace(tmp, f'{A.out}/results.json')
    bad = verify(recs, A, log)
    good = {t: rc for t, rc in recs.items() if f't = {t}' not in bad}
    pat = patterns(good, A, log) if len(good) >= 4 else {}
    S = dict(problem=name, values={t: rc['value'] for t, rc in sorted(good.items())}, machine_checked=sorted(good),
             step4_failures=bad, patterns=pat, seconds=round(time.time() - t0, 1))
    if A.palindromic and A.k == 3:
        cmp = {t: tuple(v['value']) == PUBLISHED_PDW3[t] for t, v in good.items() if t in PUBLISHED_PDW3}
        S['published_table_agrees'] = cmp
        log(f'against the published table (Ahmed, Kullmann, Snevily 2014): '
            f'{"agrees at every t" if all(cmp.values()) else "DIFFERS at t = " + str([t for t, ok in cmp.items() if not ok])}')
    elif A.k == 3:
        cmp = {t: v['value'][0] == PUBLISHED_W3[t] for t, v in good.items() if t in PUBLISHED_W3}
        S['published_table_agrees'] = cmp
        log(f'against the published values (Ahmed, Kullmann, Snevily, arXiv:1102.5433): '
            f'{"agrees at every t" if all(cmp.values()) else "DIFFERS at t = " + str([t for t, ok in cmp.items() if not ok])}')
    json.dump(S, open(f'{A.out}/summary.json', 'w'), indent=1)
    with open(f'{A.out}/summary.md', 'w') as f:
        cnc_t = sorted(t for t, rc in good.items() if any('cnc' in pr for pr in rc['proofs'].values()))
        f.write(f'# {name}\n\nMACHINE_CHECKED (colourings checked directly, refutations by LRAT proofs Y\'s lrat_check verified, every '
                f'CNF rebuilt by a second encoder'
                + (f'; for t = {cnc_t[0]}..{cnc_t[-1]} by cube and conquer, each piece checked as it was made, the record read again '
                   f'at the end' if cnc_t else '') + f'):\n\n| t | {"(p, q)" if A.palindromic else "w"} |\n|---|---|\n')
        for t, v in sorted(S['values'].items()): f.write(f'| {t} | {tuple(v) if A.palindromic else v[0]} |\n')
        f.write('\nPatterns (never theorems):\n\n' + ''.join(f'- {nm}(t): {d["formula"]}: {d["status"]}\n' for nm, d in pat.items()))
    log(f'done in {S["seconds"]} s')
    return 1 if bad else 0

if __name__ == '__main__':
    sys.exit(main())
