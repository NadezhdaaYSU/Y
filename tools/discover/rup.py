#!/usr/bin/env python3
"""Second, independent LRAT checker (RUP + deletions only), about 40 lines, for small proofs.
usage: rup.py F.cnf P.lrat    prints VERIFIED / REFUSED"""
import sys
def bad(m): print('REFUSED', m); sys.exit(1)
db = {}; n = 0
for l in open(sys.argv[1]):
    if l[0] in 'pc': continue
    t = list(map(int, l.split())); assert t[-1] == 0; n += 1; db[n] = tuple(t[:-1])
last = n; done = False
for l in open(sys.argv[2]):
    t = l.split()
    if not t: continue
    if t[1] == 'd':
        for x in t[2:-1]: db.pop(int(x), None)
        continue
    t = list(map(int, t)); i = t.index(0, 1); cid, cl, hints = t[0], t[1:i], t[i+1:-1]
    if cid <= last: bad('ids must increase')
    true = {-x for x in cl}; ok = any(-x in true for x in true)
    for h in hints:
        if h < 0 or h not in db: bad(f'hint {h}')
        free = [x for x in db[h] if -x not in true]
        if not free: ok = True; break
        if len(set(free)) > 1: bad(f'clause {cid}: hint {h} not unit')
        true.add(free[0])
    if not ok: bad(f'clause {cid} has no conflict')
    db[cid] = tuple(cl); last = cid
    if not cl: done = True
print('VERIFIED' if done else 'REFUSED no empty clause')
