#!/usr/bin/env python3
"""Second, separately written checker for 'rado-symbolic-1' certificates (shares no code with check_cert.py or the search).
Different methods on purpose:
 - polynomials are evaluated at points with exact Fractions; an identity of degree <= d is accepted only if it vanishes at d+1
   distinct integers (a nonzero polynomial of degree <= d has at most d roots);
 - nonnegativity for all integers j >= j0 by convexity (quadratics) or slope (linear), not by shifting;
 - U = g*top(k)/top_den must be integer-valued: checked at deg+1 consecutive integers (an integer-valued criterion);
 - it rebuilds the clause set from the certificate and compares it with the CNF file that the proof was checked against.
usage: check_cert_b.py CERT.json CNF   exit 0 = everything holds and the CNF has exactly the clauses the certificate implies"""
import sys, json
from fractions import Fraction as F
C = json.load(open(sys.argv[1]))
def bad(msg): print('REFUSED:', msg); sys.exit(1)
def isint(x): return type(x) is int
if C.get('format') != 'rado-symbolic-1' or C.get('colours') not in (2, 3): bad('format')
R = C['colours']
k, g, j0, E = C['k'], C['g'], C['j0'], C['elements']; B = C.get('b', 1); T = C.get('top', [3, 3, 1]); D = C.get('top_den', 1)
if not (isinstance(k, list) and len(k) == 2 and all(isint(x) for x in k) and k[1] >= 0): bad('k')
if not (isint(g) and g > 0 and isint(j0) and j0 >= 0 and isint(B) and B > 0 and isint(D) and D > 0 and all(isint(x) for x in T)): bad('header')
if k[0] + k[1] * j0 < 2: bad('k < 2')
ev = lambda p, j: sum(F(c) * F(j) ** i for i, c in enumerate(p))            # constant first
kj = lambda j: k[0] + k[1] * j
U = lambda j: F(g) * sum(F(c) * F(kj(j)) ** i for i, c in enumerate(T)) / D
degU = max(len(T) - 1, 0) if k[1] else 0
for j in range(j0, j0 + degU + 2):
    if U(j).denominator != 1: bad(f'U not an integer at j = {j}')
def coeffs_of(f, deg):                                   # exact interpolation in the monomial basis from deg+1 points
    xs = list(range(deg + 1)); ys = [f(x) for x in xs]; n = deg + 1
    M = [[F(x) ** e for e in range(n)] + [ys[i]] for i, x in enumerate(xs)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c] != 0); M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c and M[r][c] != 0:
                fct = M[r][c] / M[c][c]; M[r] = [a - fct * b for a, b in zip(M[r], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]
def nonneg_all(f, deg):                                  # f(j) >= 0 for every integer j >= j0, f a polynomial of degree <= 2
    cf = coeffs_of(f, deg) + [F(0)] * 3; c0, c1, c2 = cf[:3]
    if any(x != 0 for x in cf[3:]): return False
    if c2 < 0: return False
    if c2 == 0: return c1 >= 0 and f(j0) >= 0
    v = -c1 / (2 * c2); cand = {j0}
    if v > j0: cand |= {int(v), int(v) + 1}
    return all(f(j) >= 0 for j in cand if j >= j0)
for e in E:
    if not (isinstance(e, list) and all(isint(x) for x in e) and len(e) <= 3): bad('element')
    if not nonneg_all(lambda j, e=e: ev(e, j), 2): bad(f'element {e} negative somewhere')
    if not nonneg_all(lambda j, e=e: U(j) - ev(e, j), max(2, degU)): bad(f'element {e} above U somewhere')
sup = set()
for s in C['solutions']:
    z = s['z']
    if not (isint(z) and 0 <= z < len(E)): bad('z')
    for m, i in s['parts']:
        if not (isint(i) and 0 <= i < len(E) and isinstance(m, list) and len(m) <= 2 and all(isint(x) for x in m)): bad('part')
        if not nonneg_all(lambda j, m=m: ev(m, j), 1): bad('negative multiplicity')
    tot = lambda j, s=s: sum(ev(m, j) for m, _ in s['parts'])
    if any(tot(j) != kj(j) for j in (0, 1)): bad('multiplicities do not sum to k')
    idv = lambda j, s=s: sum(ev(m, j) * ev(E[i], j) for m, i in s['parts']) + g - B * ev(E[z], j)
    if any(idv(j) != 0 for j in range(4)): bad('not an identity')
    sup.add(frozenset([i for _, i in s['parts']] + [z]))
a, b = C['zero'], C['gg']
if not (isint(a) and isint(b) and 0 <= a < len(E) and 0 <= b < len(E)): bad('zero/gg')
if g % B or any(ev(E[a], j) != 0 for j in range(3)) or any(ev(E[b], j) != g // B for j in range(3)): bad('0 and g/b elements')
if frozenset((a, b)) not in sup: bad('the solution k*0 + g = b*(g/b) is missing')
want = {frozenset(3 * i + q for q in range(1, R + 1)) for i in range(len(E))}
want |= {frozenset(-(3 * i + q) for i in t) for t in sup for q in range(1, R + 1)} | {frozenset([3 * a + 1]), frozenset([3 * b + 2])}
have = set(); nv = None
for line in open(sys.argv[2]):
    p = line.split()
    if not p or p[0] == 'c': continue
    if p[0] == 'p': nv = int(p[2]); continue
    have.add(frozenset(int(x) for x in p[:-1]))
if nv != 3 * len(E): bad('variable count')
if have != want: bad(f'CNF differs from the certificate: {len(have - want)} extra, {len(want - have)} missing clauses')
print('SECOND CHECK OK', f'k={k[0]}+{k[1]}j, j>={j0}, g={g}, b={B}, elements={len(E)}, supports={len(sup)}, clauses={len(have)}')
