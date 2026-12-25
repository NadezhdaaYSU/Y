#!/usr/bin/env python3
"""Engine step 8, general coefficient b (3 colours): parametric certificates for a family a = 1, coefficient b, with
U(k)/g = top(k)/den, for every residue class k = M j + I with its own g. Uses pool.cpp (search; built by discover.py,
or name the program in Y_POOL), core.py (keeps the solutions a refutation by Y's cdcl uses), mkcert.py (minimises with shrink.ysu), then
the independent checks: tools/param/check_cert.py, Y's cdcl, Y's lrat_check, rup.py and tools/param/check_cert_b.py.
A class counts only when all five agree. Prints which k each class covers.
usage: allk2.py OUTDIR b M top den CLASSES [KMIN]
   top: U/g numerator in k, highest first (1,2,8); den: its denominator (8); CLASSES: I:g:k0,... (k0 = first k searched)"""
import sys, os, json, subprocess, time, resource
def _lim6(): resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))   # keep the search program under 6 GB
HERE = os.path.dirname(os.path.abspath(__file__)); PARAM = os.path.join(HERE, '..', 'param')
YB = os.environ.get('Y_SOLVER_BIN', os.path.join(HERE, '..', '..', 'bin')); POOL = os.environ.get('Y_POOL', os.path.join(YB, 'pool'))
out, B, M = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
top = [int(x) for x in sys.argv[4].split(',')]; den = int(sys.argv[5])
classes = [tuple(map(int, c.split(':'))) for c in sys.argv[6].split(',')]
os.makedirs(out, exist_ok=True)
def topj(I, g):                     # g*top(M j + I)/den as A j^2 + B j + C
    t = top[::-1] + [0] * (3 - len(top))                     # constant first
    A = g * t[2] * M * M; Bj = g * (2 * t[2] * M * I + t[1] * M); C = g * (t[2] * I * I + t[1] * I + t[0])
    assert A % den == 0 and Bj % den == 0 and C % den == 0, (I, g)
    return A // den, Bj // den, C // den
def offs(q): return {2: [0, 1], 3: [-1, 0, 1], 4: [-1, 0, 1, 2], 6: [-2, -1, 0, 1, 2, 3]}[q]
P2 = ['0:1:1', '0:1:2', '0:1:3'] + [f'1:{q}:{t}:{o}' for q in (2, 3, 4, 6) for t in (-1, 0, 1) for o in offs(q)]
P3 = ['0:1:1,0:1:1', '0:1:1,0:1:2'] + [f'0:1:1,1:{q}:0:{o}' for q in (2, 3, 4) for o in offs(q)] + \
     [f'1:4:0:{o},1:4:0:{o}' for o in offs(4)] + [f'1:3:0:{o},1:3:0:{o}' for o in offs(3)]
SCHEDULE = [  # (ad, af, bd, bmin, bmax, cmin, cmax, partitions): k^2 coefficients a/ad with a up to af * ad * (k^2 coefficient of g*U/g)
    (4, 1, 2, -2, 8, -6, 6, P2 + P3),
    (16, 1, 4, -2, 6, -6, 6, P2 + P3),
    (4, 1, 6, -2, 8, -8, 8, P2 + P3),
    (4, 1, 2, -2, 10, -10, 10, P2 + P3),
    (8, 1, 6, -2, 10, -10, 10, P2 + P3)]
if os.environ.get('SETTING'):                       # ad,af,bd,bmin,bmax,cmin,cmax[,extra partitions separated by spaces]
    v = os.environ['SETTING'].split(';'); nums = list(map(int, v[0].split(',')))
    base = P2 if os.environ.get('PSET') == 'P2' else P2 + P3
    SCHEDULE = [tuple(nums) + ((base + (v[1].split() if len(v) > 1 else [])),)]
elif os.environ.get('SCHED'): SCHEDULE = [SCHEDULE[int(i)] for i in os.environ['SCHED'].split(',')]
if os.environ.get('PARTS'):                         # exactly these partitions, in place of the setting's own
    SCHEDULE = [x[:7] + (os.environ['PARTS'].split(),) for x in SCHEDULE]
log = open(f'{out}/log.txt', 'a')
def say(s): print(s, flush=True); log.write(s + '\n'); log.flush()
say(f'allk2 b={B} M={M} U/g=({top})/{den} classes {classes}  [{time.ctime()}]')
done = {}
for I, g, k0 in classes:
    TJ = topj(I, g); env = dict(os.environ, TOPJ=','.join(map(str, TJ)))
    for n, (ad, af, bd, bmin, bmax, cmin, cmax, parts) in enumerate(SCHEDULE):
        stem = f'{out}/x{I}s{n}'; t0 = time.time()
        r = subprocess.run([POOL, str(M), str(I), str(g), str(B), str(k0), str(ad), str(-(-af * ad * g * top[0] // den)), str(bd), str(bmin), str(bmax),
                            str(cmin), str(cmax), stem + '.cnf', stem + '.meta'] + parts, env=env, capture_output=True, text=True, timeout=3600, preexec_fn=_lim6)
        info = r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ''
        c = subprocess.run([sys.executable, f'{HERE}/core.py', stem], capture_output=True, text=True, timeout=7200)
        if c.returncode != 0:
            say(f'class {I} (g={g}) setting {n}: {info}; pool not refuted ({round(time.time() - t0)} s)')
            for e in ('.cnf', '.meta', '.lrat', '.cnf.rank'):
                if os.path.exists(stem + e): os.remove(stem + e)
            continue
        say(f'class {I} (g={g}) setting {n}: {info}; refuted, {c.stdout.strip()} ({round(time.time() - t0)} s)')
        for e in ('.cnf', '.meta', '.lrat', '.cnf.rank'): os.remove(stem + e)
        cj = f'{out}/class{I}.json'
        subprocess.run([sys.executable, f'{HERE}/mkcert.py', stem + '.core', cj, sys.argv[4], str(den)], capture_output=True, timeout=1800, check=True)
        C = json.load(open(cj)); j0 = C['j0']
        for jj in range(0, C['j0'] + 1):                       # lowest start that the checker accepts
            json.dump(dict(C, j0=jj), open(cj, 'w'))
            if subprocess.run([sys.executable, '-I', f'{PARAM}/check_cert.py', cj, f'{out}/class{I}.cnf'], capture_output=True).returncode == 0: j0 = jj; break
        json.dump(dict(C, j0=j0), open(cj, 'w'))
        a = subprocess.run([sys.executable, '-I', f'{PARAM}/check_cert.py', cj, f'{out}/class{I}.cnf'], capture_output=True, text=True)
        code = subprocess.run([f'{YB}/cdcl', f'{out}/class{I}.cnf', f'{out}/class{I}.lrat'], capture_output=True).returncode
        v1 = 's VERIFIED' in subprocess.run([f'{YB}/lrat_check', f'{out}/class{I}.cnf', f'{out}/class{I}.lrat'], capture_output=True, text=True).stdout
        v2 = subprocess.run([sys.executable, '-I', f'{HERE}/rup.py', f'{out}/class{I}.cnf', f'{out}/class{I}.lrat'], capture_output=True, text=True).stdout.startswith('VERIFIED')
        b2 = subprocess.run([sys.executable, '-I', f'{PARAM}/check_cert_b.py', cj, f'{out}/class{I}.cnf'], capture_output=True, text=True)
        say(f'  class {I}: {a.stdout.strip()} | second checker {b2.returncode == 0} | cdcl {code} | lrat_check {v1} | rup {v2}')
        if a.returncode == 0 and b2.returncode == 0 and code == 20 and v1 and v2: done[I] = (I + M * j0, g)
        break
say('classes certified: ' + ', '.join(f'k = {I} mod {M}, k >= {v[0]} (g = {v[1]})' for I, v in sorted(done.items())))
