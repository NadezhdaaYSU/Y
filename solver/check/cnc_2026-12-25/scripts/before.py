"""Checked cube-and-conquer without stitching.
before.py F.cnf cubes.txt WORK [--solver cdcl|cadical] [--jobs J] [--limit S]
Every cube c: solve F&c, check the LRAT proof with Y's lrat_check against F&c, delete it.
Then F + {-c for all cubes} is refuted and that proof checked too: so F is unsatisfiable.
Trusted: lrat_check, and this driver writing F&c and the cover file. Refuted closed cubes are checked like the others."""
import sys, os, time, subprocess, hashlib, json
from concurrent.futures import ThreadPoolExecutor
F, cubes, W = sys.argv[1:4]; opt = lambda n, d: sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
solver, J, limit = opt('--solver', 'cadical'), int(opt('--jobs', 4)), float(opt('--limit', 1e9)); os.makedirs(W, exist_ok=True)
L = open(F).read().split('\n'); h = next(i for i, l in enumerate(L) if l.startswith('p')); nv, nc = map(int, L[h].split()[2:4])
body = '\n'.join(l for l in L[h+1:] if l) + '\n'; C = [list(map(int, l.split()))[:-1] for l in open(cubes)]; B = os.environ['YBIN'] + '/'
def refute(tag, extra):
    cnf, prf = f'{W}/{tag}.cnf', f'{W}/{tag}.lrat'
    with open(cnf, 'w') as f: f.write(f'p cnf {nv} {nc+len(extra)}\n' + body + ''.join(' '.join(map(str, c)) + ' 0\n' for c in extra))
    t = time.time()
    cmd = [B + 'cdcl', cnf, prf] if solver == 'cdcl' else ['cadical', '-q', '--unsat', '--lrat', '--no-binary', cnf, prf]
    r = subprocess.run(cmd, stdout=subprocess.PIPE); t1 = time.time()
    if r.returncode != 20: return tag, r.returncode, t1 - t, 0, 0, False
    v = subprocess.run([B + 'lrat_check', cnf, prf], stdout=subprocess.PIPE, text=True).stdout.split('\n'); ok = 's VERIFIED' in v
    size = os.path.getsize(prf); os.remove(prf); os.remove(cnf); return tag, 20, t1 - t, time.time() - t1, size, ok
t0 = time.time(); res = []; stop = False
with ThreadPoolExecutor(J) as ex:
    futs = []
    def job(i):
        if stop or time.time() - t0 > limit: return None
        return refute(f'c{i}', [[l] for l in C[i]])
    for i, r in enumerate(ex.map(job, range(len(C)))):
        if r is None: continue
        res.append(r)
        if not r[5]: print('PROBLEM', r, C[i], flush=True); stop = True
        if (i + 1) % max(1, len(C) // 10) == 0: print(f'  {i+1}/{len(C)} {time.time()-t0:.0f}s', flush=True)
done = len(res) == len(C) and all(r[5] for r in res)
cov = refute('cover', [[-l for l in c] for c in C]) if done else None
S = [r[2] for r in res]
print(json.dumps(dict(F=F, sha256=hashlib.sha256(open(F, 'rb').read()).hexdigest()[:16], solver=solver, cubes=len(C), solved=len(res), verdict='UNSAT, every proof checked' if done and cov[5] else 'INCOMPLETE',
  solve_cpu=round(sum(S), 1), max_cube=round(max(S), 2), check_cpu=round(sum(r[3] for r in res), 1), proof_MB=round(sum(r[4] for r in res) / 1e6, 1), wall=round(time.time() - t0, 1))), flush=True)
