#!/usr/bin/env python3
"""Search helper (UNTRUSTED): shrink a pool instance to the supports that a refutation by Y's cdcl uses.
usage: core.py STEM [seconds]   reads STEM.cnf, STEM.cnf.rank, STEM.meta; writes STEM.core.meta (same format, fewer t lines).
Exit 1 if cdcl does not refute STEM.cnf in time. The original clauses kept are those the empty clause depends on through
the proof's hints, so the kept supports are still refuted (core.py is not trusted anyway: the certificate is checked)."""
import os, sys, subprocess, resource, array
def lim(): resource.setrlimit(resource.RLIMIT_AS, (8 << 30, 8 << 30))   # 8 GB: never starve the other runs
HERE = os.path.dirname(os.path.abspath(__file__))
YBIN = os.environ.get('Y_SOLVER_BIN', os.path.join(HERE, '..', '..', 'bin'))
stem = sys.argv[1]; tl = int(sys.argv[2]) if len(sys.argv) > 2 else 3600
try:
    r = subprocess.run([os.path.join(YBIN, 'cdcl'), stem + '.cnf', stem + '.lrat'], capture_output=True, text=True,
                       preexec_fn=lim, timeout=tl)
except subprocess.TimeoutExpired: print('cdcl ran out of time'); sys.exit(1)
if r.returncode != 20: print('not refuted:', r.stdout.strip()[:60]); sys.exit(1)
with open(stem + '.cnf') as f: nv, nc = map(int, f.readline().split()[2:4])
n = nv // 3
# keep the original clauses that the empty clause depends on, traced back through the hints: the solver's own
# simplifications (eliminated variables, deleted clauses) write many lemmas the refutation never uses
hints, empty = {}, None
for l in open(stem + '.lrat'):
    p = l.split()
    if len(p) < 2 or p[1] == 'd': continue
    z = p.index('0', 1); cid = int(p[0])
    hints[cid] = [int(x) for x in p[z + 1:-1]]
    if z == 1: empty = cid
if empty is None: print('the proof has no empty clause'); sys.exit(1)
used, todo, seen = set(), [empty], {empty}
while todo:
    for h in hints[todo.pop()]:
        h = abs(h)
        if h in seen: continue
        seen.add(h)
        if h <= nc:
            if h > n: used.add(h)
        elif h in hints: todo.append(h)
del hints
# clause n + 3r + q + 1 of the CNF says "support r is not all colour q"; STEM.cnf.rank (from pool.cpp) gives support r's
# place among the t lines of the meta file: keep those lines (a wrong line would only make the certificate fail its checks)
T = (nc - n) // 3                                       # supports; the last 0 to 2 clauses are units
rank = array.array(next(c for c in 'IL' if array.array(c).itemsize == 4)); rank.frombytes(open(stem + '.cnf.rank', 'rb').read())
if sys.byteorder != 'little': rank.byteswap()
if len(rank) != T: print('the rank file does not match the CNF'); sys.exit(1)
need = {rank[q] for q in ((c - 1 - n) // 3 for c in used) if q < T}
del rank
last, r = max(need, default=-1), -1
with open(stem + '.meta') as f, open(stem + '.core.meta', 'w') as o:
    for l in f:
        if not l.startswith('t '): o.write(l); continue
        r += 1
        if r in need: o.write(l)
        if r == last: break                             # nothing but t lines follows
if r != last: print('the meta file does not match the CNF'); sys.exit(1)
print('supports -> used by the refutation', len(need))
