"""Builds a certificate from a pool.cpp instance (UNTRUSTED; tools/param/check_cert.py and check_cert_b.py re-check everything).
usage: mkcert.py DIR/xTAG OUT.json SECONDS TOP TOPDEN      (reads DIR/xTAG.meta; TOP = U/g numerator in k, highest first, e.g. 1,2,8)"""
import sys, json, time, random, os
from pysat.solvers import Solver
def shrink(n, sups, must, r, tl, seed=1):
    """element-minimal then support-minimal core; sups: list of frozenset of element ids"""
    rng = random.Random(seed); t0 = time.time(); N = n * r
    s = Solver(name='glucose4'); act = lambda i: N + 1 + i; sel = lambda j: N + n + 1 + j
    for i in range(n): s.add_clause([i*r+q+1 for q in range(r)] + [-act(i)])
    for j, t in enumerate(sups):
        for q in range(r): s.add_clause([-(i*r+q+1) for i in t] + [-sel(j)])
    s.add_clause([must[0]*r+1]); s.add_clause([must[1]*r+2])
    def core(E, S):
        if s.solve(assumptions=[act(i) for i in E] + [sel(j) for j in S]): return None
        c = s.get_core(); return [x-N-1 for x in c if x <= N+n], [x-N-n-1 for x in c if x > N+n]
    allS = list(range(len(sups))); c = core(list(range(n)), allS); assert c, 'satisfiable'
    E = c[0]
    for _ in range(10):
        rng.shuffle(E); c = core(E, allS)
        if len(c[0]) < len(E): E = c[0]
    need = set()
    while time.time() - t0 < tl:
        cand = [i for i in E if i not in need]
        if not cand: break
        e = rng.choice(cand); c = core([i for i in E if i != e], allS)
        if c is None: need.add(e)
        else: E = c[0]; need &= set(E)
    S = core(E, allS)[1]
    for _ in range(10):
        rng.shuffle(S); c = core(E, S)
        if len(c[1]) < len(S): S = c[1]
    need = set()
    while time.time() - t0 < 2 * tl:
        cand = [j for j in S if j not in need]
        if not cand: break
        e = rng.choice(cand); c = core(E, [j for j in S if j != e])
        if c is None: need.add(e)
        else: S = c[1]; need &= set(S)
    return S

stem, out, tl = sys.argv[1], sys.argv[2], float(sys.argv[3])
top = [int(x) for x in sys.argv[4].split(',')][::-1]; tden = int(sys.argv[5])
polys, sups, info = [], [], []
for l in open(stem + '.meta'):
    p = l.split()
    if p[0] == 'class': M, I, g, B, j0 = map(int, p[1:6])
    elif p[0] == 'e': polys.append([int(p[4]), int(p[3]), int(p[2])])          # constant term first
    else:
        bar = p.index('|'); es = [int(x) for x in p[1:bar]]
        ms = [[int(x.split(':')[1]), int(x.split(':')[0])] for x in p[bar + 1:]]   # m0 + m1 j, constant first
        sups.append(frozenset(es)); info.append((list(zip(ms, es[:-1])), es[-1]))
zero = polys.index([0, 0, 0]); gb = polys.index([g // B, 0, 0])
if frozenset((zero, gb)) not in sups: sups.append(frozenset((zero, gb))); info.append(([([I, M], zero)], gb))
S = shrink(len(polys), sups, (zero, gb), 3, tl)
z = sups.index(frozenset((zero, gb)))
if z not in S: S.append(z)
used = sorted({i for j in S for i in sups[j]} | {zero, gb}); re = {o: i for i, o in enumerate(used)}
cert = dict(format='rado-symbolic-1', equation='u1+...+uk+g=b*u0', colours=3, k=[I, M], g=g, b=B, j0=j0, top=top, top_den=tden,
            elements=[polys[i] for i in used], zero=re[zero], gg=re[gb],
            solutions=[dict(parts=[[m, re[e]] for m, e in info[j][0]], z=re[info[j][1]]) for j in sorted(S)], note=f'class k = {M}j+{I}')
json.dump(cert, open(out, 'w')); print(out, 'elements', len(used), 'solutions', len(cert['solutions']))
