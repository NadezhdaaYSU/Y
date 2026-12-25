#!/usr/bin/env python3
"""Independent checker for 'rado-symbolic-1' certificates. Shares no code with the search.

Claim checked, for r = 3 colours, k = k(j) = k0 + k1*j, U(k) = top(k)/top_den with 'top' a polynomial in k
(default k^2+3k+3, top_den default 1), coefficient B = the certificate's 'b' (default 1), all integers j >= j0:
  every 3-colouring of the integers [0, g*U(k)] has a monochromatic solution of u1+...+uk + g = B*u0.
(g*top(k(j)) must have every coefficient in j divisible by top_den, so that g*U is an integer for every j.)
A certificate lists polynomials in j (integer coefficients, constant term first) and polynomial solutions.
Checked here with exact integers: (1) 0 <= e(j) <= g*U(k(j)) for all j >= j0, every element e;
(2) every solution: multiplicities m(j) >= 0 for j >= j0, sum of multiplicities = k(j) and
    sum m*e + g = B*z, as identities of polynomials;
(3) B divides g and the solution k*0 + g = B*(g/B) is present, so 0 and g/B differ in colour; by renaming colours, 0 is 1 and g/B is 2;
(4) the CNF "3-colour the elements with no monochromatic listed solution, 0 -> 1, g/B -> 2" is written by this
    program and must be refuted: the LRAT proof is checked by Y's lrat_check (outside this program).
usage: check_cert.py CERT.json OUT.cnf     exit 0 = parts (1)-(3) hold and the CNF is written"""
import sys, json
def add(p, q): n = max(len(p), len(q)); return [(p[i] if i < len(p) else 0) + (q[i] if i < len(q) else 0) for i in range(n)]
def mul(p, q):
    r = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q): r[i + j] += a * b
    return r
def norm(p):
    p = list(p)
    while p and p[-1] == 0: p.pop()
    return p
def shift(p, s):                       # p(t + s)
    out = []
    for c in reversed(p): out = add(mul(out, [s, 1]), [c]) if out else [c]
    return out
def nonneg_from(p, j0):                # p(j) >= 0 for every integer j >= j0 (complete test for our use, sound always)
    for s in range(j0, j0 + 1000):
        q = shift(p, s)
        if q and q[0] < 0: return False                       # q[0] = p(s)
        if all(c >= 0 for c in q): return True                # nonnegative coefficients: fine from s on
    return False
def need(ok, msg):
    if not ok: print('REFUSED:', msg); sys.exit(1)
C = json.load(open(sys.argv[1]))
need(C['format'] == 'rado-symbolic-1' and C['colours'] in (2, 3), 'format')   # 2 colours added Dec 25: variables keep the stride 3
R = C['colours']
ints = lambda x: isinstance(x, int) and not isinstance(x, bool)
k, g, j0, E = C['k'], C['g'], C['j0'], C['elements']
need(len(k) == 2 and all(map(ints, k)) and ints(g) and g >= 1 and ints(j0) and j0 >= 0 and k[1] >= 0 and k[0] + k[1] * j0 >= 2, 'header')
T = C.get('top', [3, 3, 1])                     # U/g = top(k)/top_den, top a polynomial in k, constant first (default k^2+3k+3)
D, B = C.get('top_den', 1), C.get('b', 1)
need(isinstance(T, list) and all(map(ints, T)) and ints(D) and D >= 1 and ints(B) and B >= 1, 'top, top_den, b')
kp, topj = [1], [0]
for cf in T: topj = add(topj, [cf * x for x in kp]); kp = mul(kp, k)
top = [g * x for x in topj]
need(all(x % D == 0 for x in top), 'g*top(k(j)) is not divisible by top_den coefficientwise'); top = [x // D for x in top]
for e in E:
    need(all(map(ints, e)), 'coefficients')
    need(nonneg_from(e, j0), f'element {e} below 0'); need(nonneg_from(add(top, [-x for x in e]), j0), f'element {e} above the top')
sup, first = set(), False
for s in C['solutions']:
    tot, val = [0], [g]
    for m, i in s['parts']:
        need(all(map(ints, m)) and ints(i) and 0 <= i < len(E), 'part'); need(nonneg_from(m, j0), f'negative multiplicity {m}')
        tot = add(tot, m); val = add(val, mul(m, E[i]))
    z = s['z']; need(ints(z) and 0 <= z < len(E), 'z')
    need(norm(tot) == norm(k), f'multiplicities sum to {tot}, not k'); need(norm(val) == norm([B * x for x in E[z]]), 'the solution is not an identity')
    sup.add(tuple(sorted({i for _, i in s['parts']} | {z})))
a, b = C['zero'], C['gg']
need(ints(a) and ints(b) and 0 <= a < len(E) and 0 <= b < len(E), 'zero, gg')
need(g % B == 0 and norm(E[a]) == [] and norm(E[b]) == [g // B] and tuple(sorted((a, b))) in sup, 'the solution 0,...,0,g/B')
cl = [[3 * i + q for q in range(1, R + 1)] for i in range(len(E))] + [[-(3 * i + q) for i in t] for t in sorted(sup) for q in range(1, R + 1)]
cl += [[3 * a + 1], [3 * b + 2]]
with open(sys.argv[2], 'w') as f:
    f.write(f'p cnf {3 * len(E)} {len(cl)}\n'); f.writelines(' '.join(map(str, c)) + ' 0\n' for c in cl)
print('IDENTITIES OK', f'k={k[0]}+{k[1]}j j>={j0} (k>={k[0]+k[1]*j0}) g={g} b={B} U/g=({T})/{D} elements={len(E)} solutions={len(sup)}')
