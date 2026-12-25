"""Builds a certificate from a pool.cpp instance (UNTRUSTED; tools/param/check_cert.py and check_cert_b.py re-check everything).
usage: mkcert.py DIR/xTAG OUT.json TOP TOPDEN      (reads DIR/xTAG.meta; TOP = U/g numerator in k, highest first, e.g. 1,2,8)"""
import sys, json, os, subprocess, tempfile
YBIN = os.environ.get('Y_SOLVER_BIN', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'bin'))
def shrink(n, sups, must, r):
    """few elements, then few supports, that still have no r-colouring with must[0] in colour 0 and must[1] in colour 1:
    the numbers of the supports kept (tools/discover/shrink.ysu). sups: list of frozenset of element ids"""
    with tempfile.TemporaryDirectory() as d:
        with open(f'{d}/in', 'w') as f:
            f.write(f'{n} {r} {len(sups)} {must[0]} {must[1]}\n'); f.writelines(' '.join(map(str, [len(t), *sorted(t)])) + '\n' for t in sups)
        r = subprocess.run([f'{YBIN}/shrink', f'{d}/in', f'{d}/out'], capture_output=True, text=True)
        if r.returncode != 0: sys.exit(f'shrink: exit {r.returncode}: {r.stdout.strip()}')
        return [int(l) for l in open(f'{d}/out')]

stem, out = sys.argv[1], sys.argv[2]
top = [int(x) for x in sys.argv[3].split(',')][::-1]; tden = int(sys.argv[4])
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
S = shrink(len(polys), sups, (zero, gb), 3)
z = sups.index(frozenset((zero, gb)))
if z not in S: S.append(z)
used = sorted({i for j in S for i in sups[j]} | {zero, gb}); re = {o: i for i, o in enumerate(used)}
cert = dict(format='rado-symbolic-1', equation='u1+...+uk+g=b*u0', colours=3, k=[I, M], g=g, b=B, j0=j0, top=top, top_den=tden,
            elements=[polys[i] for i in used], zero=re[zero], gg=re[gb],
            solutions=[dict(parts=[[m, re[e]] for m, e in info[j][0]], z=re[info[j][1]]) for j in sorted(S)], note=f'class k = {M}j+{I}')
json.dump(cert, open(out, 'w')); print(out, 'elements', len(used), 'solutions', len(cert['solutions']))
