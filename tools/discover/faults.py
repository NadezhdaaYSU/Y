#!/usr/bin/env python3
"""Planted faults at every checking step of the discovery engine: each must be refused.

    tools/discover/faults.py OUT      (OUT: a finished run of discover.py with at least one proved k and one certificate)

Every fault is made in a fresh copy of OUT and checked with the engine's own final check (discover.verify), which reads
everything from the files; the certificate faults are also given to each certificate checker alone, and the fit fault to
the fit. Prints one line per fault and exits 0 only if every fault is refused and the untouched copy passes."""
import sys, os, json, shutil, tempfile, copy, subprocess
from fractions import Fraction
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import discover, rado
PARAM = os.path.join(HERE, '..', 'param')
src = os.path.abspath(sys.argv[1])
run = json.load(open(f'{src}/run.json')); S = json.load(open(f'{src}/summary.json'))
os.environ.setdefault('Y_SOLVER_BIN', os.path.abspath(os.path.join(HERE, '..', '..', 'bin')))
a, b, r = run['a'], run['b'], run['r']
results, failed = [], []

def load(d):
    def moved(x): return os.path.abspath(x).replace(src, d)        # paths in OUT's records, made to point into the copy
    recs = {}
    for rc in json.load(open(f'{d}/perk_results.json')):
        rc = copy.deepcopy(rc)
        if isinstance(rc.get('upper'), dict) and 'cnf' in rc['upper']: rc['upper']['cnf'] = moved(rc['upper']['cnf'])
        recs[rc['k']] = rc
    certs = {int(I): dict(c, file=moved(c['file'])) for I, c in S['class_certificates'].items()}
    return recs, certs

def case(name, tamper, want):
    """copy OUT, tamper with the copy, and run the final check on it; want: the failure that must be reported."""
    d = tempfile.mkdtemp(prefix='faults_'); shutil.rmtree(d); shutil.copytree(src, d)
    try:
        recs, certs = load(d)
        tamper(d, recs, certs)
        bad = discover.verify(d, recs, certs, a, b, r, lambda s: None)
        ok = (want in bad) if want else not bad
        results.append(f'{name:58s} {"refused (" + ", ".join(bad) + ")" if bad else "accepted"}')
        if not ok: failed.append(name)
    finally:
        shutil.rmtree(d, ignore_errors=True)

recs0, certs0 = load(src)
k = max(k for k, rc in recs0.items() if str(rc.get('status', '')).startswith('PROVED'))
I = min(certs0)
case('nothing changed', lambda d, R, C: None, None)

def lines(p): return open(p).read().splitlines()
def write(p, ls): open(p, 'w').write('\n'.join(ls) + '\n')

# step 4 of the per-k proof: the clauses of Q(g, U) and their LRAT proof
def not_a_solution(d, R, C):
    cnf = R[k]['upper']['cnf']; ls = lines(cnf)
    i = next(i for i, l in enumerate(ls) if l.startswith('-') and len(l.split()) >= 4)
    vs = [int(x) for x in ls[i].split()[:-1]]; vs[0] = vs[0] - 3 if vs[0] < -3 else vs[0] + 3 * (-1 if vs[0] < 0 else 1)
    ls[i] = ' '.join(map(str, vs)) + ' 0'; write(cnf, ls)
case(f'k = {k}: a clause of Q that is no solution', not_a_solution, f'k = {k}')
def drop_hint(d, R, C):
    p = R[k]['upper']['cnf'][:-4] + '.lrat'; ls = lines(p)
    i = max(i for i, l in enumerate(ls) if ' d ' not in l and len(l.split()) > 3)
    t = ls[i].split(); z = t.index('0', 1); del t[z + 1]; ls[i] = ' '.join(t); write(p, ls)
case(f'k = {k}: a hint dropped from the LRAT proof', drop_hint, f'k = {k}')
def flip_lit(d, R, C):
    p = R[k]['upper']['cnf'][:-4] + '.lrat'; ls = lines(p)
    i = next(i for i, l in enumerate(ls) if ' d ' not in l and l.split()[1] != '0')
    t = ls[i].split(); t[1] = str(-int(t[1])); ls[i] = ' '.join(t); write(p, ls)
case(f'k = {k}: a literal of a lemma flipped', flip_lit, f'k = {k}')
def no_proof(d, R, C): write(R[k]['upper']['cnf'][:-4] + '.lrat', [])
case(f'k = {k}: an empty proof', no_proof, f'k = {k}')
def other_unit(d, R, C):
    cnf = R[k]['upper']['cnf']; ls = lines(cnf); i = ls.index('1 0'); ls[i] = '2 0'; write(cnf, ls)
case(f'k = {k}: 0 fixed to another colour', other_unit, f'k = {k}')
# step 5: the colouring of the reals in cells
def mono_cells(d, R, C): R[k]['lower']['cells'] = '0' * len(R[k]['lower']['cells'])
case(f'k = {k}: every cell one colour', mono_cells, f'k = {k}')
def short_cells(d, R, C): R[k]['lower']['cells'] = R[k]['lower']['cells'][:-1]
case(f'k = {k}: one cell too few', short_cells, f'k = {k}')
# step 2: a colouring mod m for an infinite case
ki = next((kk for kk, rc in recs0.items() if rc.get('infinite')), None)
if ki is not None:
    ci = next(iter(recs0[ki]['infinite']))
    def mono_res(d, R, C): R[ki]['infinite'][ci]['colouring'] = [0] * len(R[ki]['infinite'][ci]['colouring'])
    case(f'k = {ki}, c = {ci}: the colouring mod m one colour', mono_res, f'k = {ki}, c = {ci}')
# step 3: the class certificate, its CNF and its proof
def cert_fault(f):
    def t(d, R, C):
        X = json.load(open(C[I]['file'])); f(X); json.dump(X, open(C[I]['file'], 'w'))
    return t
FAULTS = [('an element\'s constant + 1', lambda X: X['elements'][-1].__setitem__(0, X['elements'][-1][0] + 1)),
          ('b changed', lambda X: X.__setitem__('b', X.get('b', 1) + 2)),
          ('top_den doubled', lambda X: X.__setitem__('top_den', X.get('top_den', 1) * 2)),
          ('g + 2', lambda X: X.__setitem__('g', X['g'] + 2)),
          ('a multiplicity + 1', lambda X: X['solutions'][-1]['parts'][0][0].__setitem__(0, X['solutions'][-1]['parts'][0][0][0] + 1)),
          ('j0 lowered below the checked start', lambda X: X.__setitem__('j0', -1)),
          ('one solution removed', lambda X: X['solutions'].pop(len(X['solutions']) // 2)),
          ('top constant - 1', lambda X: X.__setitem__('top', [X.get('top', [3, 3, 1])[0] - 1] + X.get('top', [3, 3, 1])[1:]))]
for name, f in FAULTS:
    case(f'class {I}: {name}', cert_fault(f), f'class {I}')
    # and each certificate checker alone (the CNF is the one the untouched certificate gives)
    X = json.load(open(certs0[I]['file'])); f(X); tmp = tempfile.mkdtemp(prefix='faults_')
    json.dump(X, open(f'{tmp}/c.json', 'w')); cnf = os.path.join(os.path.dirname(certs0[I]['file']), f'class{I}.cnf')
    one = subprocess.run([sys.executable, '-I', f'{PARAM}/check_cert.py', f'{tmp}/c.json', f'{tmp}/x.cnf'], capture_output=True, text=True)
    two = subprocess.run([sys.executable, '-I', f'{PARAM}/check_cert_b.py', f'{tmp}/c.json', cnf], capture_output=True, text=True)
    same = one.returncode == 0 and open(f'{tmp}/x.cnf').read() == open(cnf).read()
    results.append(f'    check_cert.py {"accepts, same CNF" if same else ("accepts, another CNF" if one.returncode == 0 else "refuses")}; '
                   f'check_cert_b.py {"accepts" if two.returncode == 0 else "refuses"}')
    if two.returncode == 0 or same: failed.append(f'class {I}: {name} (one checker alone)')
    shutil.rmtree(tmp)
def cnf_clause(d, R, C):
    p = os.path.join(os.path.dirname(C[I]['file']), f'class{I}.cnf'); ls = lines(p); del ls[len(ls) // 2]; write(p, ls)
case(f'class {I}: a clause removed from its CNF', cnf_clause, f'class {I}')
def cert_proof(d, R, C):
    p = os.path.join(os.path.dirname(C[I]['file']), f'class{I}.lrat'); ls = lines(p)
    i = next(i for i, l in enumerate(ls) if ' d ' not in l); t = ls[i].split(); z = t.index('0', 1); del t[z + 1]; ls[i] = ' '.join(t); write(p, ls)
case(f'class {I}: a hint dropped from its proof', cert_proof, f'class {I}')
# the fit: a held-out value one off must be refused
V = {int(kk): Fraction(v['U_over_g']) for kk, v in S['per_k_proved'].items()}
ks = sorted(V); cf = rado.fit([(x, V[x]) for x in ks[:-1]])
pred = sum(c * Fraction(ks[-1]) ** e for e, c in enumerate(cf)) if cf else None
ok = cf is not None and pred == V[ks[-1]] and pred != V[ks[-1]] + 1
results.append(f'{"the held-out value one off":58s} {"refused (the fit predicts " + str(pred) + ")" if ok else "ACCEPTED"}')
if not ok: failed.append('fit')
print('\n'.join(results))
print('every fault refused' if not failed else 'NOT REFUSED: ' + ', '.join(failed))
sys.exit(1 if failed else 0)
