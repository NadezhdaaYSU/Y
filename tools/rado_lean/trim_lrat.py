#!/usr/bin/env python3
"""Keeps only the clauses of F that an LRAT proof uses as hints, and renumbers the proof to match.
The trimmed formula is a subset of F, so a refutation of it refutes F; Y's lrat_check must verify the new pair.
usage: trim_lrat.py F.cnf P.lrat OUT.cnf OUT.lrat"""
import sys
cnf, prf, ocnf, oprf = sys.argv[1:5]
head, clauses = None, []
for line in open(cnf):
    if line.startswith('c') or not line.strip(): continue
    if line.startswith('p'): head = line.split(); continue
    clauses.append(line.strip())
m = len(clauses); lines = [l.split() for l in open(prf) if l.strip()]
used = set()
for t in lines:
    if len(t) > 1 and t[1] == 'd': continue
    z = t.index('0', 1)
    for h in t[z + 1:-1]:
        h = int(h)
        if h < 0: sys.exit('RAT hint: not handled')
        if h <= m: used.add(h)
keep = sorted(used); new = {o: i + 1 for i, o in enumerate(keep)}; mp = len(keep)
def nid(o): return new[o] if o <= m else o - m + mp
out = []
for t in lines:
    i = int(t[0])
    if len(t) > 1 and t[1] == 'd':
        ids = [nid(int(x)) for x in t[2:-1] if int(x) > m or int(x) in new]
        if ids: out.append(f"{nid(i) if i > m else mp} d {' '.join(map(str, ids))} 0")
        continue
    z = t.index('0', 1)
    out.append(' '.join([str(nid(i))] + t[1:z + 1] + [str(nid(int(h))) for h in t[z + 1:-1]] + ['0']))
with open(ocnf, 'w') as f:
    f.write(f'p cnf {head[2]} {mp}\n'); f.writelines(clauses[o - 1] + '\n' for o in keep)
open(oprf, 'w').write('\n'.join(out) + '\n')
print(f'kept {mp} of {m} clauses')
