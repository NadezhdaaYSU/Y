#!/usr/bin/env python3
"""Discovery engine for Rado-type numbers of the family  a*(x1 + ... + xk) + c = b*y,  r colours.

R(a,b,k,c,r) = least N such that every r-colouring of [1,N] has a monochromatic solution (inf if none).
For one family (a, b, r) and each k the engine:
 1. DATA     exact R for small c by lazy SAT (rado_search.ysu; search only, not a proof);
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
The search is rado_search.ysu; every proof is Y's cdcl + lrat_check + rup.py; Y_SOLVER_BIN names the folder of
rado_search, cdcl and lrat_check (default: bin/ at the repository's top). The same search in Python with python-sat is
rado_pysat.py, for a comparison (SEARCH below; discover.py --search).
"""
import sys, os, json, time, math, subprocess, tempfile
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
YBIN = os.environ.get('Y_SOLVER_BIN', os.path.join(HERE, '..', '..', 'bin'))

# ---------- the search: rado_search.ysu, or the Python one beside it ----------
SEARCH = 'y'                                        # 'y', 'python' (rado_pysat.py) or 'both' (every answer compared)
CONFLICTS = dict(data=3000000, interval=15000000, cells=6000000)      # when Y's search gives up, for each value

def y_search(*args):
    """the lines rado_search writes for these arguments"""
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run([f'{YBIN}/rado_search', *map(str, args), f'{d}/out'], capture_output=True, text=True)
        if r.returncode != 0: sys.exit(f'rado_search {" ".join(map(str, args))}: exit {r.returncode}: {r.stdout.strip()} {r.stderr.strip()}')
        return open(f'{d}/out').read().split('\n')[:-1]

def differ(what, y, p):
    if y != p: sys.exit(f'the two searches differ on {what}: rado_search says {y}, rado_pysat.py says {p}')

def search_data(a, b, k, r, c0, c1, cap=4000, mmax=8):
    """for c0 <= c <= c1: {c: (m, colouring of Z/m)} where R is infinite by one (step 2), and {c: R} for the others (step 1),
    R = 'cap' above cap and None when the search gave up"""
    inf, data = {}, {}
    if SEARCH != 'python':
        for l in y_search('data', a, b, k, r, c0, c1, mmax, cap, CONFLICTS['data']) if c0 <= c1 else []:
            w = l.split(); c = int(w[0])
            if w[1] == 'inf':
                inf[c] = (int(w[2]), [int(x) for x in w[3]])
                if not check_residue(a, b, k, c, *inf[c]): sys.exit(f'rado_search: a wrong colouring mod {w[2]} at k = {k}, c = {c}')
            else: data[c] = {'cap': 'cap', 'limit': None}.get(w[1]) if not w[1].isdigit() else int(w[1])
    if SEARCH != 'y':
        import rado_pysat
        for c in range(c0, c1 + 1):
            rc = rado_pysat.residue_colouring(a, b, k, c, r, mmax)
            R = None if rc else rado_pysat.R_exact(a, b, k, c, r, cap)
            if SEARCH == 'both':
                differ(f'the modulus at k = {k}, c = {c}', inf[c][0] if c in inf else None, rc[0] if rc else None)
                if not rc and None not in (R, data[c]): differ(f'R at k = {k}, c = {c}', data[c], R)
            elif rc: inf[c] = rc
            else: data[c] = R
    return inf, data

def search_interval(a, b, k, g, U, r):
    """('UNSAT', sets, minimal): solutions of a(u1 + .. + uk) + g = b u0 that leave 0..U no colouring with 0 in colour 0, and
    whether 0..U-1 has one (checked here); or ('SAT' or 'TIME', None, None)"""
    if SEARCH != 'python':
        L = y_search('interval', a, b, k, g, U, r, CONFLICTS['interval']); w = L[0].split()
        res = {'sat': 'SAT', 'unsat': 'UNSAT', 'limit': 'TIME'}[w[0]]; sets = minimal = None
        if res == 'UNSAT':
            sets = {frozenset(map(int, l.split()[1:])) for l in L[2:]}
            col = {i: int(x) for i, x in enumerate(L[1][4:])}
            minimal = len(col) == U and not violations_all(col, a, b, k, g, 0, U - 1, r)
    if SEARCH != 'y':
        import rado_pysat
        p, _, psets = rado_pysat.solve_interval(a, b, k, g, 0, U, r, 300); pmin = None
        if p == 'UNSAT':
            q = rado_pysat.solve_interval(a, b, k, g, 0, U - 1, r, 300)
            pmin = q[0] == 'SAT' and not violations_all(q[1], a, b, k, g, 0, U - 1, r)
        if SEARCH == 'both' and 'TIME' not in (res, p): differ(f'0..{U} at k = {k}, g = {g}', (res, minimal), (p, pmin))
        if SEARCH == 'python': res, sets, minimal = p, psets if p == 'UNSAT' else None, pmin
    return res, sets, minimal

def real_colouring(a, b, k, r, V, qmax=6):
    """a colouring of [0, V) with no monochromatic real solution of a*sum + 1 = b*s0, in cells of width 1/q: the cell search
    with up to 500 cells, then pieces as long as they go, then the cell search with more cells. Checked here each way."""
    V = Fraction(V)
    qs = [q for q in sorted({q for q in range(1, qmax + 1)} | {V.denominator * m for m in (1, 2, 3)}) if (q * V).denominator == 1]
    few = [q for q in qs if q * V <= 500]
    ans = cell_colouring(a, b, k, r, V, few)
    if not ans['ok']:
        f = long_pieces(a, b, k, r, V)
        if f:
            q = math.lcm(*(c.denominator for c in f[0])); n = int(q * V)
            cells = [p for i, p in enumerate(f[1]) for _ in range(int(q * (f[0][i + 1] - f[0][i])))]
            if len(cells) == n and check_cells(dict(enumerate(cells)), a, b, k, r, q, n):
                return dict(ok=True, q=q, cells=cells, pieces=[str(c) for c in f[0]])
        if len(few) < len(qs): ans = cell_colouring(a, b, k, r, V, qs[len(few):])
    return ans

def furthest(a, b, k, A, x, V):
    """the largest y <= V for which A and [x, y) in one colour hold no solution of a*(s1 + .. + sk) + 1 = b*s0; x if none.
    A: disjoint [l, h) below x. With m of the s1..sk in the new piece the sums fill [m*x + lo, m*y + hi) for each interval
    [lo, hi) of (k - m)-fold sums of A; it must lie above or below each piece s0 may be in, which bounds y."""
    y = V; sums = [[Fraction(0), Fraction(0)]]
    for m in range(k, -1, -1):
        for lo, hi in sums:
            least = a * (m * x + lo) + 1
            if m: y = min([y] + [((b * l - 1) / a - hi) / m for l, h in A if least < b * h])        # s0 in A
            if least < b * y:                                                                       # s0 in the new piece
                below = ((b * x - 1) / a - hi) / m if m else V if a * hi + 1 <= b * x else x
                y = min(y, max(least / b, below))
        if y <= x: return x
        new = sorted([s + l, e + h] for s, e in sums for l, h in A if a * (s + l) < b * V)
        sums = []
        for l, h in new:
            if sums and l <= sums[-1][1]: sums[-1][1] = max(sums[-1][1], h)
            else: sums.append([l, h])
    return y

def long_pieces(a, b, k, r, V, tries=20000, most=15):
    """a colouring of [0, V) in at most `most` pieces, each as long as `furthest` allows, by trying the colours in every
    order, the fewest pieces first; (cuts, colours) or None. Not every colouring has this form, so None says nothing."""
    V = Fraction(V); left = [tries]
    def go(cuts, cols, n):
        if cuts[-1] == V: return cuts, cols
        if len(cols) == n: return None
        for p in range(min(r, max(cols, default=-1) + 2)):
            if cols and cols[-1] == p: continue
            left[0] -= 1
            if left[0] < 0: return None
            y = furthest(a, b, k, [[cuts[i], cuts[i + 1]] for i, c in enumerate(cols) if c == p], cuts[-1], V)
            f = go(cuts + [y], cols + [p], n) if y > cuts[-1] else None
            if f: return f
        return None
    return next((f for f in (go([Fraction(0)], [], n) for n in range(1, most + 1)) if f), None)

def cell_colouring(a, b, k, r, V, qs):
    """cells [i/q,(i+1)/q), i < q*V, for q in qs; monochromatic real solution of a*sum + 1 = b*s0 iff some cell sum S and cell j
    share the colour with a*S + q < b*(j+1) and b*j < a*(S+k) + q."""
    if SEARCH == 'python': import rado_pysat; return rado_pysat.cell_colouring(a, b, k, r, V, qs)
    ans = dict(ok=False, why=f'no cell colouring for q in {qs}')
    for q in qs:
        n = int(q * V); L = y_search('cells', a, b, k, r, q, n, CONFLICTS['cells'])
        if L[0] == 'limit': ans = dict(ok=False, why='time'); break
        if L[0] == 'sat':
            cells = [int(x) for x in L[1][4:]]
            if len(cells) == n and check_cells(dict(enumerate(cells)), a, b, k, r, q, n): ans = dict(ok=True, q=q, cells=cells); break
    if SEARCH == 'both':
        import rado_pysat
        p = rado_pysat.cell_colouring(a, b, k, r, V, qs)
        if 'time' not in (ans.get('why'), p.get('why')): differ(f'the cells of [0, {V}) at k = {k}', ans.get('q'), p.get('q'))
    return ans

def classes(col, r): return [sorted(v for v, q in col.items() if q == p) for p in range(r)]

# ---------- 2. infinite: residue colourings ----------
def check_residue(a, b, k, c, m, col):
    """independent brute force: no monochromatic solution mod m."""
    for q in set(col):
        S = [x for x in range(m) if col[x] == q]; sums = {0}
        for _ in range(k): sums = {(s + x) % m for s in sums for x in S}
        if any((a * s + c - b * y) % m == 0 for s in sums for y in S): return False
    return True

# ---------- 4. upper bound: certified refutation ----------
def check_sets(sets, a, b, k, g, lo, hi):
    """independent: each set T is the value set of a solution a*(x1..xk) + g = b*y in [lo,hi] (every
    multiset of k values that uses all of T but y, by its sum). lo >= 0."""
    for T in sets:
        T = sorted(T)
        if not all(lo <= v <= hi for v in T): return False
        ok = False
        for y in T:
            rest = [v for v in T if v != y]
            need = len(rest)
            if need > k: continue
            sums = 1 << sum(rest)                           # bit s: s is the rest once each plus some more values of T
            for _ in range(k - need):
                more = 0
                for x in T: more |= sums << x
                sums = more
            t = b * y - g
            if t >= 0 and t % a == 0 and sums >> (t // a) & 1: ok = True; break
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

def upper(a, b, k, g, U, r, out):
    res, sets, minimal = search_interval(a, b, k, g, U, r)
    if res != 'UNSAT': return dict(ok=False, why=res)
    sets = sorted(sets, key=sorted)
    if not check_sets(sets, a, b, k, g, 0, U): return dict(ok=False, why='a clause is not a solution')
    d = certify(sets, 0, U, r, [(0, 0)], f'Q_a{a}b{b}k{k}g{g}U{U}r{r}', out); d['solution_sets'] = len(sets)
    d['minimal'] = minimal
    return d

def violations_all(col, a, b, k, g, lo, hi, r):
    """independent direct check of an integer colouring: every k-fold sum of a class, as one bit each (lo >= 0)."""
    mask = (1 << (max(b * hi, b * hi - g) // a + 2)) - 1    # no solution needs a larger sum
    for C in classes(col, r):
        sums = 1
        for _ in range(k):
            more = 0
            for x in C: more |= sums << x
            sums = more & mask
        if any(b * y >= g and (b * y - g) % a == 0 and sums >> ((b * y - g) // a) & 1 for y in C): return True
    return False

# ---------- 5. lower bound: colouring of the reals by cells ----------
def check_cells(col, a, b, k, r, q, n):
    """independent exact check: every k-fold sum S of the cells of a colour, as one bit each, against every cell j of it: a
    solution lies in them iff a*S + q < b*(j + 1) and b*j < a*(S + k) + q."""
    mask = (1 << max(0, (b * n - q) // a + 1)) - 1          # no larger sum fits
    for p in range(r):
        C = [i for i in range(n) if col[i] == p]; sums = 1
        for _ in range(k):
            more = 0
            for x in C: more |= sums << x
            sums = more & mask
        for j in C:
            lo, hi = max(0, (b * j - q) // a - k + 1), -((q - b * (j + 1)) // a) - 1    # the least and the largest such S
            if hi >= lo and (sums >> lo) & ((1 << (hi - lo + 1)) - 1): return False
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
    found, data = search_data(a, b, k, r, cs[0], cmax) if cs else ({}, {})
    inf = {c: dict(m=m, colouring=col) for c, (m, col) in found.items()}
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
        more = search_data(a, b, k, r, cmax + 1, 4 * cmax)[1]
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
