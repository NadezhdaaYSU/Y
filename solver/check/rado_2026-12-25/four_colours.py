#!/usr/bin/env python3
"""four_colours.py K WORK [--bin DIR] [--jobs J] [--cubes N]: the four-colour values of docs/rado_numbers.md again, K = 3, 4, 5, 6
or 8: x1 + ... + xk + c = y has R = 1 + (k - 1 + c)((k + 1)^4 - 1)/k for every c >= 0 that g divides, g = 2, 3, 4, 1, 1.

Upper bound: every 4-colouring of 0..gU, U = ((k + 1)^4 - 1)/k, has a solution of u1 + ... + uk + g = u0 in one colour. The
formula lists solutions by their sets of values: for K = 3, 4, 5 those with few different summands (made here), for K = 6 and 8
the ones an incremental search collected (four_colours_kK.txt.xz). Each set is checked here to hold a solution, and
solver/cnc.py refutes the formula in N pieces, every piece's proof checked by lrat_check. 0 and g get colours 1 and 2:
0 + ... + 0 + g = g, so they differ.
Lower bound: the colouring of [0, U) in unit cells that repeats the three-colour one around a new colour, checked exactly.
Exit 0 only if both pass. K = 8 takes hours. DIR (default bin/): cube, cdcl, lrat_check, rado_search."""
import sys, os, lzma, subprocess
from itertools import combinations

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..', '..', '..')
sys.path.insert(0, os.path.join(ROOT, 'tools', 'discover'))
import rado
R = 4; G = {3: 2, 4: 3, 5: 4, 6: 1, 8: 1}; SUMMANDS = {3: 3, 4: 2, 5: 2}; CUBES = {3: 64, 4: 200, 5: 300, 6: 600, 8: 300}

def listed(k, g, top, most):
    """the value sets of the solutions with at most `most` different summands, without those that hold a two-value one"""
    T = set()
    def go(least, left, total, used):
        if not left: T.add(frozenset(used | {total + g})); return
        for x in range(least, top + 1):
            if total + left * x + g > top: break                        # the other summands are at least x
            for m in ((left,) if len(used) == most - 1 else range(1, left + 1)):
                if total + m * x + g <= top: go(x + 1, left - m, total + m * x, used | {x})
    go(0, k, 0, frozenset())
    two = {t for t in T if len(t) == 2}
    return [t for t in T if len(t) == 2 or not any(frozenset(p) in two for p in combinations(t, 2))]

def main():
    args = sys.argv[1:]; opt = lambda n, d: args[args.index(n) + 1] if n in args else d
    k, work = int(args[0]), args[1]; g = G[k]; U = ((k + 1) ** R - 1) // k; top = g * U; os.makedirs(work, exist_ok=True)
    BIN = os.path.abspath(opt('--bin', os.path.join(ROOT, 'bin')))
    cells = [0]                                                         # U_1 = 1; U_(n+1) = (k + 1) U_n + 1
    for colour in range(1, R): cells = cells + [colour] * ((k - 1) * len(cells) + 1) + cells
    lower = len(cells) == U and rado.check_cells(dict(enumerate(cells)), 1, 1, k, R, 1, U)
    print(f'lower bound: a colouring of [0, {U}) with no solution in one colour: {lower}', flush=True)
    if k in SUMMANDS: sets = listed(k, g, top, SUMMANDS[k])
    else: sets = [frozenset(map(int, l.split())) for l in lzma.open(f'{HERE}/four_colours_k{k}.txt.xz', 'rt')]
    if not rado.check_sets(sets, 1, 1, k, g, 0, top): sys.exit('REFUSED: a set holds no solution')
    v = lambda i, q: i * R + q + 1; F = f'{work}/k{k}.cnf'
    with open(F, 'w') as f:
        f.write(f'p cnf {(top + 1) * R} {top + 1 + len(sets) * R + 2}\n')
        for i in range(top + 1): f.write(' '.join(str(v(i, q)) for q in range(R)) + ' 0\n')
        for t in sorted(sets, key=sorted):
            for q in range(R): f.write(' '.join(str(-v(i, q)) for i in sorted(t)) + ' 0\n')
        f.write(f'{v(0, 0)} 0\n{v(g, 1)} 0\n')
    print(f'upper bound: {len(sets)} sets of values, each with a solution, over 0..{top}', flush=True)
    upper = subprocess.run([sys.executable, f'{ROOT}/solver/cnc.py', F, f'{work}/k{k}', '--cubes', opt('--cubes', str(CUBES[k])),
                            '--jobs', opt('--jobs', '4'), '--bin', BIN, '--quiet']).returncode == 20
    print(f'k = {k}: R = 1 + {U} (k - 1 + c) for every c >= 0 with {g} | c: {"PASSES" if lower and upper else "FAILS"}')
    sys.exit(0 if lower and upper else 1)

if __name__ == '__main__': main()
