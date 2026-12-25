#!/usr/bin/env python3
"""The Rado search in Python with python-sat (CaDiCaL), as the engine ran it before rado_search.ysu: a second, separately
written search with another solver, for `discover.py --search python` and `--search both` (every answer compared). The
engine's normal run does not import this file. Needs python-sat (pip install python-sat). Never trusted."""
import time, itertools
from fractions import Fraction
from pysat.solvers import Cadical195
from rado import check_residue, check_cells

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
