#!/usr/bin/env python3
"""build.py WORK [--bin DIR] [--jobs J] [--only R3 B2 B2full Lower Lower2] [--no-replay]

Builds the Rado theorems of proofs/lean/Rado/ and checks them with Lean 4.36.0 (`lean` and `leanchecker` on the PATH; Lean
core only, no Mathlib). The class theorems they import are generated, large, and not in the repository; for each one this:
  1. takes its certificate (tools/param/certs, solver/check/discover_2026-12-25/a1b2r3/certificates), or, for the single k of
     B2full, has the engine refute that k's formula and writes a certificate with constant polynomials (one_k_cert.py);
  2. has check_cert.py check it and write its CNF, cdcl refute the CNF, and lrat_check check the proof;
  3. turns the proof into Lean (tools/lrat_to_lean.py), with lean_gate.py's own text check and its own reading of the CNF;
  4. writes the class theorem (class_theorem.py) and has Lean check all of it.
Then the joined theorems. Accepted only if every theorem named in `#print axioms` uses propext, Classical.choice and
Quot.sound and nothing else, and leanchecker replays every module in a fresh kernel. Exit 0 only then.
Everything generated goes to WORK. DIR (default bin/): cdcl, lrat_check, rado_search. Class A1 needs about 5 GB."""
import sys, os, re, subprocess, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..', '..'); LEAN = os.path.join(ROOT, 'proofs', 'lean')
sys.path[:0] = [os.path.join(ROOT, 'tools'), os.path.join(ROOT, 'tools', 'discover')]
import lean_gate, rado

args = sys.argv[1:]
def opt(name, default):
    if name not in args: return default
    i = args.index(name); v = args[i + 1]; del args[i:i + 2]; return v
BIN = os.path.abspath(opt('--bin', os.path.join(ROOT, 'bin'))); JOBS = int(opt('--jobs', '2'))
REPLAY = '--no-replay' not in args; args = [a for a in args if a != '--no-replay']
ONLY = args[args.index('--only') + 1:] if '--only' in args else ['R3', 'B2', 'B2full', 'Lower', 'Lower2']
WORK = os.path.abspath(args[0]); B = f'{WORK}/build'; rado.YBIN = BIN
V2 = lambda k: (k * k + 2 * k + 8, 8)                                   # U/g of x1 + ... + xk + c = 2y
R3 = {'K2': 'k02', **{f'A{i}': f'class{i}' for i in range(6)}}
B2 = {**{f'E{i}': f'class{i}' for i in (0, 2, 4, 6, 10)}, **{f'O{i}': f'class{i}' for i in (1, 3, 7, 9)}}
ONE = {4: 4, 5: 24, 6: 4, 7: 8, 8: 6, 11: 24, 17: 24, 20: 6, 32: 6}      # k: g, the single k of B2full

class Refused(Exception): pass
def run(cmd, cwd=None, ok=(0,)):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env={**os.environ, 'LEAN_PATH': B})
    if r.returncode not in ok: raise Refused(f'{" ".join(map(str, cmd))[-120:]}: exit {r.returncode}: {(r.stdout + r.stderr)[-400:]}')
    return r.stdout + r.stderr
def lean(module, src):
    """compiles src as `module` and checks the axioms of each theorem that the file prints"""
    os.makedirs(os.path.dirname(f'{B}/{module.replace(".", "/")}'), exist_ok=True)
    out = run(['lean', '-o', f'{B}/{module.replace(".", "/")}.olean', os.path.basename(src)], cwd=os.path.dirname(src))
    for name, used in re.findall(r"'([^']+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])", out):
        ax = {a.strip() for a in used[used.index('[') + 1:-1].split(',')} if '[' in used else set()
        if ax - lean_gate.ALLOWED_AXIOMS: raise Refused(f'{module}: {name} uses {ax - lean_gate.ALLOWED_AXIOMS}')
    if len(re.findall(r'^#print axioms', open(src).read(), re.M)) != len(re.findall(r"depends? on a", out)): raise Refused(f'{module}: axioms not printed')
    if 'sorry' in out: raise Refused(f'{module}: sorry')
    return module

def one_k(k, d):
    """a certificate for one k of x1 + ... + xk + c = 2y, from the engine's refutation"""
    g = ONE[k]; n, den = V2(k); U = g * n // den; assert U * den == g * n
    up = rado.upper(1, 2, k, g, U, 3, d)
    if not up.get('ok'): raise Refused(f'k = {k}: {up}')
    q = up['cnf'][:-4]
    run([sys.executable, f'{HERE}/trim_lrat.py', q + '.cnf', q + '.lrat', f'{d}/t.cnf', f'{d}/t.lrat'])
    if 's VERIFIED' not in run([f'{BIN}/lrat_check', f'{d}/t.cnf', f'{d}/t.lrat']): raise Refused(f'k = {k}: the trimmed proof')
    run([sys.executable, f'{HERE}/one_k_cert.py', f'{d}/t.cnf', '2', str(k), str(g), str(U), f'{d}/cert.json'])
    return f'{d}/cert.json', f'{d}/t.cnf', f'{d}/t.lrat'

def item(T):
    """the class theorem Rado.J<T>, and its gate modules G<T>.{Proof,Expected,Check}"""
    t0 = time.time(); d = f'{WORK}/{T}'; os.makedirs(f'{d}/G{T}', exist_ok=True)
    if T.startswith('P'): cert, cnf, lrat = one_k(int(T[3:]), d)
    else:
        cert = os.path.join(ROOT, 'tools/param/certs' if T in R3 else 'solver/check/discover_2026-12-25/a1b2r3/certificates', {**R3, **B2}[T] + '.json')
        cnf, lrat = f'{d}/x.cnf', f'{d}/x.lrat'
        run([sys.executable, '-I', f'{ROOT}/tools/param/check_cert.py', cert, cnf])
        run([f'{BIN}/cdcl', cnf, lrat], ok=(20,))
        if 's VERIFIED' not in run([f'{BIN}/lrat_check', cnf, lrat]): raise Refused(f'{T}: lrat_check')
    run([sys.executable, f'{ROOT}/tools/lrat_to_lean.py', cnf, lrat, f'{d}/Proof.lean'])
    proof = open(f'{d}/Proof.lean').read(); lean_gate.text_check(proof, 'YCert.Lrat')
    expected, check, _ = lean_gate.expected_cnf(cnf)
    deeper = lambda s: s.replace('set_option autoImplicit false', 'set_option autoImplicit false\nset_option maxRecDepth 1000000\nset_option maxHeartbeats 0', 1)
    for name, text in (('Proof', proof), ('Expected', deeper(expected)), ('Check', deeper(check))):      # names of their own, to join them
        text = re.sub(r'^(namespace|end) (YUnsat|YGate)$', rf'\1 \2{T}', text, flags=re.M)
        text = text.replace('import Gen.', f'import G{T}.').replace('YUnsat.', f'YUnsat{T}.').replace('YGate.', f'YGate{T}.')
        open(f'{d}/G{T}/{name}.lean', 'w').write(text); lean(f'G{T}.{name}', f'{d}/G{T}/{name}.lean')
    run([sys.executable, f'{HERE}/class_theorem.py', cert, f'{d}/G{T}/Expected.lean', f'J{T}', T, f'{d}/J{T}.lean'])
    lean(f'Rado.J{T}', f'{d}/J{T}.lean')
    print(f'{T}: ok, {time.time() - t0:.0f} s', flush=True)
    return [f'G{T}.Proof', f'G{T}.Expected', f'G{T}.Check', f'Rado.J{T}']

def main():
    os.makedirs(WORK, exist_ok=True); version = run(['lean', '--version'])
    want = open(f'{LEAN}/lean-toolchain').read().strip().split(':v')[1]
    if f'version {want}' not in version: raise Refused(f'lean {want} wanted: {version}')
    mods = [lean('YCert.Lrat', f'{LEAN}/YCert/Lrat.lean')]
    mods += [lean(f'Rado.{m}', f'{LEAN}/Rado/{m}.lean') for m in ('Poly', 'Cert', 'Lower', 'Lower1', 'Lower2', 'Infinite')]
    items = [T for t, group in (('R3', R3), ('B2', B2), ('B2full', [f'P2K{k}' for k in ONE])) for T in group if t in ONLY]
    if 'B2full' in ONLY and 'B2' not in ONLY: items = list(B2) + items
    with ThreadPoolExecutor(JOBS) as ex: mods += [m for ms in ex.map(item, items) for m in ms]
    for m in ('R3', 'B2', 'B2full'):
        if m in ONLY or (m == 'B2' and 'B2full' in ONLY): mods.append(lean(f'Rado.{m}', f'{LEAN}/Rado/{m}.lean')); print(f'Rado.{m}: ok', flush=True)
    if REPLAY:
        with ThreadPoolExecutor(JOBS) as ex: list(ex.map(lambda m: run(['leanchecker', m]), mods))
        print(f'leanchecker: {len(mods)} modules replayed')
    print('ALL ACCEPTED: only propext, Classical.choice, Quot.sound')

if __name__ == '__main__':
    try: main()
    except (Refused, lean_gate.Fail) as e: print('REFUSED:', e); sys.exit(1)
