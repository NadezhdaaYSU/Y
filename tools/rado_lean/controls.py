#!/usr/bin/env python3
"""controls.py WORK: after build.py WORK, seven changed copies that Lean must refuse: a certificate with one element changed, one
hint changed, a smaller N, another class of k, a weaker condition on c, and the two lower bounds with a claim that is false.
Each change is made alone in a copy of class 10 mod 12 of x1 + ... + xk + c = 2y (JE10) or of Lower.lean and Lower2.lean.
Exit 0 only if the unchanged files pass and every changed one is refused."""
import sys, os, re, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); WORK = os.path.abspath(sys.argv[1]); LEAN = os.path.join(HERE, '..', '..', 'proofs', 'lean', 'Rado')
E10 = open(f'{WORK}/E10/JE10.lean').read(); LOWER, LOWER2 = (open(f'{LEAN}/{m}.lean').read() for m in ('Lower', 'Lower2'))

def lean(text):
    os.makedirs(f'{WORK}/controls', exist_ok=True); open(f'{WORK}/controls/T.lean', 'w').write(text)
    r = subprocess.run(['lean', 'T.lean'], cwd=f'{WORK}/controls', capture_output=True, text=True, env={**os.environ, 'LEAN_PATH': f'{WORK}/build'})
    return r.returncode == 0, next((l for l in (r.stdout + r.stderr).splitlines() if 'error' in l), '')
def once(text, a, b):
    if text.count(a) < 1: sys.exit(f'not found: {a}')
    return text.replace(a, b, 1)
def hint(text):
    m = re.search(r'def hints : List Nat := \[([^\]]*)\]', text); h = m[1].split(', '); i = len(h) - 1 - h[::-1].index('4'); h[i] = '3'
    return text[:m.start(1)] + ', '.join(h) + text[m.end(1):]
CASES = [
    ('one element changed', once(E10, '[6, 6, 0]', '[5, 6, 0]')),
    ('one hint changed', hint(E10)),
    ('a smaller N', once(E10, 'MonoE χ kk (1 + (', 'MonoE χ kk (0 + (')),
    ('another class of k', once(E10, '(hk : kk % 12 = 10)', '(hk : kk % 12 = 4)')),
    ('a weaker condition on c', once(E10, '(hg : (4 : Int) ∣', '(hg : (2 : Int) ∣')),
    ('three colours, a longer interval than the colouring has', once(LOWER, 'kn N c b := by\n  rintro', 'kn (N + 1) c b := by\n  rintro')),
    ('two colours, a longer interval than the colouring has', once(LOWER2, 'kn N c b := by', 'kn (N + 1) c b := by')),
]
bad = 0
for name, text in [('class 10 mod 12', E10), ('Lower', LOWER), ('Lower2', LOWER2)]:
    ok, _ = lean(text); bad += not ok; print(f'{name}, unchanged: {"passes" if ok else "REFUSED"}', flush=True)
for name, text in CASES:
    ok, why = lean(text); bad += ok; print(f'{name}: {"PASSES" if ok else "refused"} {why[:110]}', flush=True)
sys.exit(1 if bad else 0)
