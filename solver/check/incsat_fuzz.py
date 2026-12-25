#!/usr/bin/env python3
"""Random add-and-solve sequences for solver/incsat.ysu, against another solver.

    incsat_fuzz.py INCSAT SECONDS SEED [JOBS]

Each script mixes clauses with solve calls under random assumptions. Checked: every model against every clause so far and
every assumption; every `unsatisfiable` against python-sat's CaDiCaL on the same clauses and assumptions; its `f` line, a
subset of the assumptions that CaDiCaL also refutes with the clauses; and that a refutation without assumptions
stays. Needs python-sat (pip install python-sat). Exit 0 when every answer agrees."""
import sys, os, random, subprocess, tempfile, time
from multiprocessing import Pool
from pysat.solvers import Cadical195

def clause(rng, vs, lens):
    c = [rng.choice(vs) * rng.choice((-1, 1)) for _ in range(rng.choice(lens))]
    return c

def script(rng):
    """(nv, items): an item is ('c', clause) or ('a', assumptions)."""
    kind = rng.randrange(10); items = []
    if kind <= 2:                                                  # small, any clause, empty and repeated literals too
        nv = rng.randint(1, 12); vs = range(1, nv + 1)
        for _ in range(rng.randint(1, 60)):
            if rng.random() < 0.35: items.append(('a', clause(rng, vs, (0, 1, 2, 3, 5))))
            else: items.append(('c', clause(rng, vs, (0,) if rng.random() < 0.003 else (1, 2, 2, 3, 3, 3, 4, 6))))
    elif kind <= 4:                                                # random 3-SAT growing through its threshold
        nv = rng.randint(20, 130 if kind == 3 else 60); vs = range(1, nv + 1); m = int(nv * rng.uniform(3.5, 4.6)); at = sorted(rng.sample(range(m), min(m, rng.randint(3, 40))))
        for i in range(m):
            c = [v * rng.choice((-1, 1)) for v in rng.sample(vs, 3)]; items.append(('c', c))
            if at and i == at[0]:
                at.pop(0); items.append(('a', [v * rng.choice((-1, 1)) for v in rng.sample(vs, rng.choice((0, 0, 1, 3, 8)))]))
        items += [('a', [v * rng.choice((-1, 1)) for v in rng.sample(vs, rng.choice((1, 2, 4, 6)))]) for _ in range(10)] + [('a', [])]
    elif kind == 5:                                                # colourings with solution clauses, the use this solver was made for
        r = rng.choice((2, 3)); n = rng.randint(8, 60 if r == 3 else 40); nv = n * r; k = rng.randint(2, 4); c0 = rng.randint(0, 4); b = rng.randint(1, 2)
        var = lambda x, q: (x - 1) * r + q + 1
        for x in range(1, n + 1):
            items.append(('c', [var(x, q) for q in range(r)]))
            for q in range(r):
                for p in range(q): items.append(('c', [-var(x, p), -var(x, q)]))
        items.append(('c', [var(1, 0)])); sols = []
        for x in range(1, n + 1):
            for y in range(1, n + 1):
                s = x + (k - 1) * y + c0
                if s % b == 0 and 1 <= s // b <= n: sols.append((x, y, s // b))
        rng.shuffle(sols)
        for i, t in enumerate(sols):
            for q in range(r): items.append(('c', [-var(v, q) for v in t]))
            if rng.random() < 12 / len(sols): items.append(('a', [var(rng.randint(1, n), rng.randrange(r)) for _ in range(rng.choice((0, 0, 1, 2)))]))
        items.append(('a', []))
    elif kind == 6:                                                # selectors: every clause switched on by an assumption
        nv0 = rng.randint(5, 40); m = rng.randint(10, 5 * nv0); nv = nv0 + m; vs = range(1, nv0 + 1)
        for i in range(m): items.append(('c', clause(rng, vs, (1, 2, 3, 3, 3)) + [-(nv0 + 1 + i)]))
        for _ in range(rng.randint(1, 25)):
            on = [i for i in range(m) if rng.random() < rng.choice((0.3, 0.8, 0.95))]; rng.shuffle(on); items.append(('a', [nv0 + 1 + i for i in on]))
    elif kind == 7:                                                # parity equations with a planted solution: satisfiable after many conflicts
        nv = rng.randint(24, 58); w = rng.choice((3, 4, 5)); hid = [rng.randrange(2) for _ in range(nv + 1)]
        for i in range(nv + rng.randint(-3, 1)):
            t = rng.sample(range(1, nv + 1), w); odd = sum(hid[v] for v in t) % 2
            for m in range(1 << w):
                if bin(m).count('1') % 2 != odd: items.append(('c', [-v if m >> j & 1 else v for j, v in enumerate(t)]))
            if i > nv - 4: items.append(('a', [v if hid[v] else -v for v in rng.sample(range(1, nv + 1), rng.randint(0, 3))]))
        items += [('a', [v * rng.choice((-1, 1)) for v in rng.sample(range(1, nv + 1), rng.randint(0, 3))]) for _ in range(3)]
    elif kind == 8:                                                # clauses that planted solutions satisfy, then each of those assumed whole
        nv = rng.randint(25, 45); vs = range(1, nv + 1); hid = [[v * rng.choice((-1, 1)) for v in vs] for _ in range(rng.randint(2, 14))]
        while len(items) < nv * 10:
            c = [v * rng.choice((-1, 1)) for v in rng.sample(vs, 4)]
            if all(any(h[abs(x) - 1] == x for x in c) for h in hid): items.append(('c', c))
        items += [('a', [v * rng.choice((-1, 1)) for v in rng.sample(vs, rng.randint(0, 5))]) for _ in range(30)] + [('a', h) for h in hid]
    else:                                                          # pigeonhole with some clauses held back: many conflicts, deletion
        h = rng.randint(4, 7); p = h + 1; nv = p * h; v = lambda i, j: i * h + j + 1
        cl = [[v(i, j) for j in range(h)] for i in range(p)] + [[-v(i, j), -v(l, j)] for j in range(h) for i in range(p) for l in range(i)]
        rng.shuffle(cl); held = cl[:rng.randint(0, 4)]
        items += [('c', c) for c in cl[len(held):]] + [('a', [])]
        for c in held: items += [('a', [rng.choice((-1, 1)) * rng.randint(1, nv) for _ in range(rng.randint(0, 3))]), ('c', c)]
        items += [('a', []), ('a', [1])]
    return nv, items

def text(nv, items): return f'p inccnf {nv}\n' + ''.join(('a ' if t == 'a' else '') + ' '.join(map(str, c)) + ' 0\n' if c or t == 'a' else '0\n' for t, c in items)

def check(nv, items, said):
    """None, or what is wrong with incsat's answers."""
    ls = said.split('\n'); ref = Cadical195(); clauses = []; at = 0; dead = False; n = [0, 0]
    for t, c in items:
        if t == 'c':
            clauses.append(c)
            if c: ref.add_clause(c)
            else: dead = True
            continue
        ans, val = ls[at], [int(x) for x in ls[at + 1].split()[1:]]; at += 2
        if val[-1] != 0: return 'a line without its 0'
        val = val[:-1]; truth = not dead and ref.solve(assumptions=c)
        if ans == 's SATISFIABLE':
            n[0] += 1; M = set(val)
            if sorted(map(abs, val)) != list(range(1, nv + 1)): return 'not one value for each variable'
            if not all(x in M for x in c): return 'an assumption is false in the model'
            if not all(any(x in M for x in cl) for cl in clauses): return 'a clause is false in the model'
            if not truth: return 'the other solver says unsatisfiable'
        elif ans == 's UNSATISFIABLE':
            n[1] += 1
            if truth: return 'the other solver says satisfiable'
            if not set(val) <= set(c): return 'a failed literal that was not assumed'
            if not dead and ref.solve(assumptions=val): return 'the failed literals are not refuted'
        else: return f'answer {ans!r}'
    if ls[at:] != ['']: return 'more answers than calls'
    return n

def job(a):
    exe, seconds, seed = a; rng = random.Random(seed); t0 = time.time(); done = calls = unsat = confl = most = 0
    with tempfile.TemporaryDirectory() as d:
        while time.time() - t0 < seconds:
            nv, items = script(rng); f = f'{d}/s.icnf'; open(f, 'w').write(text(nv, items))
            r = subprocess.run([exe, f, f'{d}/o'], capture_output=True, text=True)
            res = check(nv, items, open(f'{d}/o').read()) if r.returncode == 0 else f'exit {r.returncode}: {r.stdout}'
            if isinstance(res, str):
                bad = f'incsat_fail_{seed}_{done}.icnf'; open(bad, 'w').write(text(nv, items)); return f'seed {seed}: {res}; script kept in {bad}'
            done += 1; calls += sum(res); unsat += res[1]; x = int(r.stdout.split(' conflicts ')[1].split()[0]); confl += x; most = max(most, x)
    return done, calls, unsat, confl, most

if __name__ == '__main__':
    exe, seconds, seed = os.path.abspath(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]); jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    with Pool(jobs) as p: rs = p.map(job, [(exe, seconds, seed + i) for i in range(jobs)])
    bad = [r for r in rs if isinstance(r, str)]
    for b in bad: print(b)
    ok = [r for r in rs if not isinstance(r, str)]
    print(f'{sum(r[0] for r in ok)} scripts, {sum(r[1] for r in ok)} calls ({sum(r[2] for r in ok)} unsatisfiable), {sum(r[3] for r in ok)} conflicts, '
          f'at most {max([r[4] for r in ok] + [0])} in one script: ' + ('every answer agrees' if not bad else 'WRONG ANSWERS'))
    sys.exit(1 if bad else 0)
