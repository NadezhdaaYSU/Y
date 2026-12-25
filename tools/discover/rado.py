#!/usr/bin/env python3
"""Discovery engine for Rado-type numbers of the family  a*(x1 + ... + xk) + c = b*y,  r colours.

R(a,b,k,c,r) = least N such that every r-colouring of [1,N] has a monochromatic solution (inf if none).
For one family (a, b, r) and each k the engine:
 1. DATA     exact R for small c by lazy SAT (search only; not a proof);
 2. INFINITE for each c, a colouring of Z/m (m <= MMAX) with no monochromatic solution mod m: then R = inf (proof:
             the residue colouring itself, re-checked by brute force mod m);
 3. GUESS    g = gcd of t = a*k - b + c over the finite c, and U = g*(R-1)/t if that is one integer for all of them;
             any c that does not fit refutes the guess (reported);
 4. UPPER    Q(g,U): every r-colouring of [0,U] has a monochromatic solution of a*(u1+..+uk) + g = b*u0. Refuted by SAT on
             the clause set that lazy search collects; every clause is re-checked to be a genuine solution
             (check_sets); the refutation is an LRAT proof from Y's cdcl, checked by Y's lrat_check and by rup.py.
             Substitution x = 1 + (t/g)u gives R <= 1 + t*U/g for EVERY c with g | t and t > 0;
 5. LOWER    a colouring of the reals [0, U/g) by cells of width 1/q with no monochromatic solution of
             a*(s1+..+sk) + 1 = b*s0 (found by lazy SAT, re-checked exactly by check_cells). Then x -> (x-1)/t colours
             [1, t*U/g] for EVERY c > b - a*k: R >= 1 + t*U/g;
 6. RESULT   if 4 and 5 hold: R = 1 + (a*k - b + c)*U/g for all c > b-ak with g | t  (PROVED for this k, all such c);
 7. ACROSS k fit U/g as a polynomial in k from the proved values, test it on held-out k (refuted or conjectured).
Usage: rado.py a b r k_lo k_hi [--cmax C] [--out DIR]   (discover.py runs this and the steps after it)
Search uses python-sat (pip install python-sat); every proof is Y's cdcl + lrat_check + rup.py; Y_SOLVER_BIN names the
folder of cdcl and lrat_check (default: bin/ at the repository's top).
"""
import sys, os, json, time, math, subprocess, itertools
from fractions import Fraction
from pysat.solvers import Cadical195

HERE = os.path.dirname(os.path.abspath(__file__))
YBIN = os.environ.get('Y_SOLVER_BIN', os.path.join(HERE, '..', '..', 'bin'))

# ---------- lazy SAT over a set of integer values ----------
def k_fold(vals, k, full):
    reach = [1]
    for _ in range(k):
        y = 0
        for v in vals: y |= reach[-1] << v
        reach.append(y & full)
    return reach

def decompose(reach, vals, k, s, prefer_rev):
    """k values from vals summing to s (reach[i] = i-fold sums)."""
    out, last = [], None
    order = vals[::-1] if prefer_rev else vals
    for i in range(k, 0, -1):
        if last is None or s < last or not reach[i - 1] >> (s - last) & 1:
            last = next(v for v in order if s >= v and reach[i - 1] >> (s - v) & 1)
        out.append(last); s -= last
    return out

def violations(cls, a, b, k, c, lo, hi, per=60):
    """monochromatic solutions a*sum + c = b*y with all values in cls (a sorted list within [lo,hi]); returns value sets."""
    if not cls: return []
    sh = [v - lo for v in cls]; top = k * (hi - lo); full = (1 << (top + 1)) - 1
    reach = k_fold(sh, k, full); out = []
    for y in cls:
        num = b * y - c - a * k * lo          # a*sum(shifted) = b*y - c - a*k*lo
        if num < 0 or num % a: continue
        s = num // a
        if s <= top and reach[k] >> s & 1:
            for rev in (False, True):
                xs = decompose(reach, sh, k, s, rev)
                out.append(frozenset([x + lo for x in xs] + [y]))
            if len(out) >= 2 * per: break
    return out

class Lazy:
    """act: one more variable per value, "the value is in the interval", added (negated) to every solution clause for the
    solution's largest value; then one solver serves every interval [lo, m] inside its values, by assumptions."""
    def __init__(self, values, r, fix=(), act=False):
        self.vals = list(values); self.ix = {v: i for i, v in enumerate(self.vals)}; self.r = r
        self.s = Cadical195(); self.sets = set(); self.act = act
        for i in range(len(self.vals)):
            self.s.add_clause([self.var(i, q) for q in range(r)])
            for q in range(r):
                for p in range(q): self.s.add_clause([-self.var(i, q), -self.var(i, p)])
        self.fix = list(fix)
        for v, q in fix: self.s.add_clause([self.var(self.ix[v], q)])
    def var(self, i, q): return i * self.r + q + 1
    def actv(self, v): return len(self.vals) * self.r + self.ix[v] + 1
    def upto(self, m): return [self.actv(v) if v <= m else -self.actv(v) for v in self.vals]
    def add(self, t):
        t = frozenset(t)
        if t in self.sets or not t <= self.ix.keys(): return 0
        self.sets.add(t)
        extra = [-self.actv(max(t))] if self.act else []
        for q in range(self.r): self.s.add_clause([-self.var(self.ix[v], q) for v in t] + extra)
        return 1
    def run(self, viol, tmax=120, assume=()):
        t0 = time.time()
        while True:
            if not self.s.solve(assumptions=list(assume)): return 'UNSAT', None
            m = set(l for l in self.s.get_model() if l > 0)
            col = {v: next(q for q in range(self.r) if self.var(i, q) in m) for i, v in enumerate(self.vals)}
            new = sum(self.add(t) for t in viol(col))
            if not new: return 'SAT', col
            if time.time() - t0 > tmax: return 'TIME', None

def classes(col, r): return [sorted(v for v, q in col.items() if q == p) for p in range(r)]

def seed(L, a, b, k, c, lo, hi):
    for m in sorted({1, 2} & set(range(1, k))):                      # seed: solutions with two distinct summands
        for x in range(lo, hi + 1):
            if a * (m * x + (k - m) * lo) + c > b * hi: break
            for y in range(lo, hi + 1):
                num = a * (m * x + (k - m) * y) + c
                if num > b * hi: break
                if num % b == 0 and num // b >= lo: L.add((x, y, num // b))
    if a * k * lo + c <= b * hi:
        for x in range(lo, hi + 1):
            num = a * k * x + c
            if num > b * hi: break
            if num % b == 0 and num // b >= lo: L.add((x, num // b))

def solve_interval(a, b, k, c, lo, hi, r, tmax=120, fix=None):
    L = Lazy(range(lo, hi + 1), r, fix if fix is not None else [(lo, 0)])
    seed(L, a, b, k, c, lo, hi)
    res, col = L.run(lambda col: [t for C in classes(col, r) for t in violations(C, a, b, k, c, lo, hi)], tmax)
    return res, col, L.sets

# ---------- 1. data ----------
def R_exact(a, b, k, c, r, cap, tmax=60):
    """least N with UNSAT on [1,N], by doubling then bisection (search only). The solver of the first UNSAT interval
    [1, hi] serves the whole bisection, each [1, m] by assumptions, so its clauses are written once."""
    def viol(m):
        return lambda col: [t for C in classes({v: q for v, q in col.items() if v <= m}, r) for t in violations(C, a, b, k, c, 1, m)]
    lo, hi, n = 0, None, max(4, a * k + c)
    while hi is None:
        L = Lazy(range(1, n + 1), r, [(1, 0)], act=True); seed(L, a, b, k, c, 1, n)
        res = L.run(viol(n), tmax, L.upto(n))[0]
        if res == 'TIME': return None
        if res == 'UNSAT': hi = n
        else:
            lo = n
            if n >= cap: return 'cap'
            n = min(cap, 2 * n)
    while hi - lo > 1:
        m = (lo + hi) // 2; res = L.run(viol(m), tmax, L.upto(m))[0]
        if res == 'TIME': return None
        if res == 'UNSAT': hi = m
        else: lo = m
    return hi

# ---------- 2. infinite: residue colourings ----------
def residue_colouring(a, b, k, c, r, mmax=8):
    for m in range(2, mmax + 1):
        sols = set()
        for y in range(m):
            for xs in itertools.combinations_with_replacement(range(m), k):
                if (a * sum(xs) + c - b * y) % m == 0: sols.add(frozenset(xs) | {y})
            if len(sols) > 200000: break
        L = Lazy(range(m), r, [(0, 0)])
        for t in sols: L.add(t)
        if L.s.solve():
            md = set(l for l in L.s.get_model() if l > 0)
            col = [next(q for q in range(r) if L.var(i, q) in md) for i in range(m)]
            if check_residue(a, b, k, c, m, col): return m, col
    return None

def check_residue(a, b, k, c, m, col):
    """independent brute force: no monochromatic solution mod m."""
    for q in set(col):
        S = [x for x in range(m) if col[x] == q]; sums = {0}
        for _ in range(k): sums = {(s + x) % m for s in sums for x in S}
        if any((a * s + c - b * y) % m == 0 for s in sums for y in S): return False
    return True

# ---------- 4. upper bound: certified refutation ----------
def check_sets(sets, a, b, k, g, lo, hi):
    """independent: each set T is the value set of a solution a*(x1..xk) + g = b*y in [lo,hi] (brute force over multisets)."""
    for T in sets:
        T = sorted(T)
        if not all(lo <= v <= hi for v in T): return False
        ok = False
        for y in T:
            rest = [v for v in T if v != y]
            need = len(rest)
            if need > k: continue
            for extra in itertools.combinations_with_replacement(T, k - need):
                if a * (sum(rest) + sum(extra)) + g == b * y: ok = True; break
            if ok: break
        if not ok: return False
    return True

def certify(sets, lo, hi, r, fix, tag, out):
    vals = list(range(lo, hi + 1)); ix = {v: i for i, v in enumerate(vals)}
    cl = [[i * r + q + 1 for q in range(r)] for i in range(len(vals))]
    cl += [[-(ix[v] * r + q + 1) for v in sorted(t)] for t in sets for q in range(r)]
    cl += [[ix[v] * r + q + 1] for v, q in fix]
    cnf, prf = f'{out}/{tag}.cnf', f'{out}/{tag}.lrat'
    with open(cnf, 'w') as f:
        f.write(f'p cnf {len(vals) * r} {len(cl)}\n'); f.writelines(' '.join(map(str, c)) + ' 0\n' for c in cl)
    t0 = time.time(); code = subprocess.run([f'{YBIN}/cdcl', cnf, prf], stdout=subprocess.DEVNULL).returncode
    if code != 20: return dict(ok=False, why=f'cdcl exit {code}')
    v1 = 's VERIFIED' in subprocess.run([f'{YBIN}/lrat_check', cnf, prf], capture_output=True, text=True).stdout
    v2 = subprocess.run([sys.executable, '-I', f'{HERE}/rup.py', cnf, prf], capture_output=True, text=True).stdout.startswith('VERIFIED')
    return dict(ok=v1 and v2, lrat_check=v1, rup=v2, lrat_bytes=os.path.getsize(prf), seconds=round(time.time() - t0, 2), cnf=cnf)

def upper(a, b, k, g, U, r, out, tmax=300):
    res, col, sets = solve_interval(a, b, k, g, 0, U, r, tmax)
    if res != 'UNSAT': return dict(ok=False, why=res)
    sets = sorted(sets, key=sorted)
    if not check_sets(sets, a, b, k, g, 0, U): return dict(ok=False, why='a clause is not a solution')
    d = certify(sets, 0, U, r, [(0, 0)], f'Q_a{a}b{b}k{k}g{g}U{U}r{r}', out); d['solution_sets'] = len(sets)
    res2 = solve_interval(a, b, k, g, 0, U - 1, r, tmax)
    d['minimal'] = res2[0] == 'SAT' and not violations_all(res2[1], a, b, k, g, 0, U - 1, r)
    return d

def violations_all(col, a, b, k, g, lo, hi, r):
    """independent direct check of an integer colouring: brute set sums."""
    for C in classes(col, r):
        S = set(C); sums = {0}
        for _ in range(k): sums = {s + x for s in sums for x in C if s + x <= (b * hi) // a + 1}
        if any((b * y - g) % a == 0 and (b * y - g) // a in sums for y in C): return True
    return False

# ---------- 5. lower bound: colouring of the reals by cells ----------
def real_colouring(a, b, k, r, V, qmax=6, tmax=120):
    """cells [i/q,(i+1)/q), i < q*V; monochromatic real solution of a*sum + 1 = b*s0 iff some cell sum S and cell j share
    the colour with a*S + q < b*(j+1) and b*j < a*(S+k) + q."""
    V = Fraction(V)
    for q in sorted({q for q in range(1, qmax + 1)} | {V.denominator * m for m in (1, 2, 3)}):
        n = q * V
        if n != int(n): continue
        n = int(n)
        def viol(col):
            out = []
            for C in classes(col, r):
                full = (1 << (k * (n - 1) + 1)) - 1; reach = k_fold(C, k, full)
                for j in C:
                    lo = max(0, (b * j - q) // a - k)            # S range with a*S+q < b(j+1) and a*(S+k)+q > b*j
                    for S in range(lo, min(k * (n - 1), (b * (j + 1) - q) // a + 1) + 1):
                        if a * S + q < b * (j + 1) and b * j < a * (S + k) + q and reach[k] >> S & 1:
                            out.append(frozenset(decompose(reach, C, k, S, False) + [j])); break
            return out
        L = Lazy(range(n), r, [(0, 0)]); res, col = L.run(viol, tmax)
        if res == 'SAT' and check_cells(col, a, b, k, r, q, n): return dict(ok=True, q=q, cells=[col[i] for i in range(n)])
        if res == 'TIME': return dict(ok=False, why='time')
    return dict(ok=False, why='no cell colouring up to q=%d' % qmax)

def check_cells(col, a, b, k, r, q, n):
    """independent exact check: all k-fold cell sums by plain set arithmetic."""
    for p in range(r):
        C = [i for i in range(n) if col[i] == p]; sums = {0}
        for _ in range(k): sums = {s + x for s in sums for x in C}
        for j in C:
            if any(a * S + q < b * (j + 1) and b * j < a * (S + k) + q for S in sums): return False
    return True

def lower_check_integer(cells, q, a, b, k, c, U, g, r):
    """cross-check for one c: the induced integer colouring of [1, t*U/g] has no monochromatic solution."""
    t = a * k - b + c; N = t * U // g
    col = {x: cells[((x - 1) * q) // t] for x in range(1, N + 1)}
    return not violations_all(col, a, b, k, c, 1, N, r)

# ---------- 3b. quasi-linear guess ----------
def quasi_linear(fin, pmax=24):
    """smallest period p and start c0 such that R(c+p) - R(c) is one constant for all c >= c0 in the data;
    needs at least 2 checked pairs in every residue class mod p that occurs in the data, and c0 in the first half of the
    data (a start near the end fits a short period to the last few points and hides the real one)."""
    cs = sorted(fin)
    for p in range(1, pmax + 1):
        for c0 in cs[:len(cs) // 2 + 1]:
            pairs = [(c, c + p) for c in cs if c >= c0 and c + p in fin]
            if not pairs or len({fin[d] - fin[c] for c, d in pairs}) != 1: continue
            per = {}
            for c, _ in pairs: per[c % p] = per.get(c % p, 0) + 1
            occ = {c % p for c in cs if c >= c0}
            if any(per.get(m, 0) < 2 for m in occ): continue
            dif = fin[pairs[0][1]] - fin[pairs[0][0]]
            return dict(period=p, from_c=c0, step=dif, slope=str(Fraction(dif, p)), checked_pairs=len(pairs))
    return None

# ---------- 7. polynomial fit ----------
def fit(points):
    """smallest degree polynomial through (k, value) pairs, exact; returns coefficients (const first) as Fractions."""
    xs = [x for x, _ in points]; ys = [Fraction(y) for _, y in points]
    for d in range(0, len(points) - 1):
        A = [[Fraction(x) ** e for e in range(d + 1)] for x in xs[:d + 1]]; B = ys[:d + 1]
        n = d + 1                                                   # Gauss
        M = [row[:] + [B[i]] for i, row in enumerate(A)]
        for i in range(n):
            p = next(r_ for r_ in range(i, n) if M[r_][i] != 0); M[i], M[p] = M[p], M[i]
            for r_ in range(n):
                if r_ != i and M[r_][i] != 0:
                    f = M[r_][i] / M[i][i]; M[r_] = [u - f * v for u, v in zip(M[r_], M[i])]
        coef = [M[i][n] / M[i][i] for i in range(n)]
        if all(sum(cf * Fraction(x) ** e for e, cf in enumerate(coef)) == y for x, y in zip(xs, ys)): return coef
    return None

def poly_str(cf): return ' + '.join(f'{c}*k^{e}' if e else f'{c}' for e, c in reversed(list(enumerate(cf))) if c)

# ---------- driver ----------
def run_k(a, b, r, k, cmax, out, log):
    rec = dict(k=k); prove = prove_k(a, b, r, k, out, log)
    t_of = lambda c: a * k - b + c
    cs = [c for c in range(max(0, b - a * k + 1), cmax + 1)]
    data, inf = {}, {}
    for c in cs:
        rc = residue_colouring(a, b, k, c, r)
        if rc: inf[c] = dict(m=rc[0], colouring=rc[1]); continue
        data[c] = R_exact(a, b, k, c, r, cap=4000)
    rec['infinite'] = inf; rec['data'] = data
    fin = {c: v for c, v in data.items() if isinstance(v, int)}
    if not fin: rec['status'] = 'no finite data'; return rec
    def guess_from(c0):
        F = {c: v for c, v in fin.items() if c >= c0}
        g = 0
        for c in F: g = math.gcd(g, t_of(c))
        return g, {c: Fraction(g * (v - 1), t_of(c)) for c, v in F.items()}
    g, Us = guess_from(min(fin))
    for c0 in sorted(fin)[1:]:                      # allow exceptions at the smallest c, if at least 3 later points agree
        if len(set(Us.values())) == 1 and list(Us.values())[0].denominator == 1: break
        g2, U2 = guess_from(c0)
        if len(U2) >= 3 and len(set(U2.values())) == 1 and list(U2.values())[0].denominator == 1:
            g, Us = g2, U2; rec['exceptions'] = {c: fin[c] for c in fin if c < c0}; break
    if len(set(Us.values())) != 1 or list(Us.values())[0].denominator != 1:
        rec['status'] = 'no single U fits'; rec['U_by_c'] = {c: str(u) for c, u in Us.items()}
        more = {c: R_exact(a, b, k, c, r, cap=4000) for c in range(cmax + 1, 4 * cmax + 1) if not residue_colouring(a, b, k, c, r)}
        fin.update({c: v for c, v in more.items() if isinstance(v, int)}); rec['data'].update(more)
        rec['quasi'] = quasi_linear(fin)
        log(f'  k={k}: no single U; data {dict(sorted(fin.items()))}; eventually quasi-linear: {rec["quasi"]}')
        # step 3c: a single U on a subclass of c, t = a*k - b + c divisible by d (d divides the period, or 24)
        P = rec['quasi']['period'] if rec['quasi'] else 24
        for d in [d for d in range(2, P + 1) if P % d == 0]:
            F = {c: v for c, v in fin.items() if t_of(c) % d == 0}
            if len(F) < 2: continue
            gd = 0
            for c in F: gd = math.gcd(gd, t_of(c))
            Ud = {Fraction(gd * (v - 1), t_of(c)) for c, v in F.items()}
            if len(Ud) == 1 and next(iter(Ud)).denominator == 1:
                rec['subclass'] = dict(d=d, g=gd, points=len(F))
                log(f'    subclass {d} | t: {len(F)} points fit g={gd} U={next(iter(Ud))}')
                return prove(rec, gd, int(next(iter(Ud))), fin, cs, inf, data)
        return rec
    return prove(rec, g, int(list(Us.values())[0]), fin, cs, inf, data)

def prove_k(a, b, r, k, out, log):
    """the proof half of run_k, bound to one family and k"""
    def prove(rec, g, U, fin, cs, inf, data):
        rec.update(g=g, U=U, guess=f'R = 1 + (a*k - b + c)*{U}/{g}')
        others = [c for c in cs if c not in inf and c not in fin]
        if others: rec['unknown_c'] = {c: data[c] for c in others}
        log(f'  k={k}: infinite for c in {sorted(inf)}; data {fin}; guess g={g} U={U}')
        up = upper(a, b, k, g, U, r, out); rec['upper'] = up; gu = g
        m = 2
        while not up.get('ok') and up.get('why') == 'SAT' and m <= 4:     # Q(g,U) false: try the finer progression x = 1 + (t/(m g)) u
            up2 = upper(a, b, k, m * g, m * U, r, out)
            rec.setdefault('upper_finer', []).append(dict(g=m * g, U=m * U, **{x: y for x, y in up2.items() if x != 'cnf'}))
            if up2.get('ok'): up, gu = up2, m * g; rec['upper_g'] = gu; rec['upper'] = up
            m += 1
        V = Fraction(U, g); lw = real_colouring(a, b, k, r, V)
        rec['lower'] = {x: y for x, y in lw.items() if x != 'cells'}
        if lw.get('ok'):
            rec['lower']['cells'] = ''.join(map(str, lw['cells']))
            ccs = [c for c in fin if (a * k - b + c) % g == 0][:3]
            rec['lower']['integer_cross_checks'] = all(lower_check_integer(lw['cells'], lw['q'], a, b, k, c, U, g, r) for c in ccs)
        proved = up.get('ok') and lw.get('ok')
        rec['status'] = 'PROVED for all c > %d with %d | (a*k-b+c)' % (b - a * k, gu) if proved else 'CONJECTURED'
        log(f'    upper {up.get("ok")} (lrat_check {up.get("lrat_check")}, rup {up.get("rup")}, minimal {up.get("minimal")}); '
            f'lower {lw.get("ok")} q={lw.get("q")}; {rec["status"]}')
        return rec
    return prove

def main():
    a, b, r, klo, khi = map(int, sys.argv[1:6])
    cmax = int(sys.argv[sys.argv.index('--cmax') + 1]) if '--cmax' in sys.argv else 6
    out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else f'runs/a{a}b{b}r{r}'
    os.makedirs(out, exist_ok=True); t0 = time.time()
    logf = open(f'{out}/log.txt', 'a')
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    log(f'family a*(x1+..+xk) + c = b*y, a={a} b={b}, r={r} colours, k={klo}..{khi}, c<={cmax}  [{time.ctime()}]')
    recs = []
    for k in range(klo, khi + 1):
        rec = run_k(a, b, r, k, cmax, out, log); recs.append(rec)
        json.dump(recs, open(f'{out}/results.json', 'w'), indent=1, default=str)
    pts = [(rc['k'], Fraction(rc['U'], rc['g'])) for rc in recs if rc.get('status', '').startswith('PROVED')]
    if len(pts) >= 3:
        cf = fit(pts[:-1])
        if cf is not None:
            held = pts[-1]; pred = sum(c * Fraction(held[0]) ** e for e, c in enumerate(cf))
            log(f'U/g fitted on k={[p[0] for p in pts[:-1]]}: {poly_str(cf)}; held-out k={held[0]}: predicted {pred}, proved {held[1]} '
                f'-> {"agrees" if pred == held[1] else "REFUTED"}')
            cf2 = fit(pts)
            log(f'fit on all proved k: U/g = {poly_str(cf2) if cf2 else None}  (degree {len(cf2) - 1 if cf2 else None}, from {len(pts)} points)')
        else: log('no polynomial fit with a degree below the number of points')
    log(f'done in {time.time() - t0:.0f}s')

if __name__ == '__main__':
    main()
