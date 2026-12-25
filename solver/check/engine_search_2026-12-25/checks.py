#!/usr/bin/env python3
"""checks.py [N]: rado.py's own checks of the search's answers (check_sets: a clause is a solution; violations_all: a
colouring has a solution in one colour; check_cells: a colouring of the reals in cells has none), against trying every
multiset, on N random small cases each (default 6000)."""
import sys, os, random, itertools
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'tools', 'discover'))
import rado

N = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
rng = random.Random(5); every = itertools.combinations_with_replacement

n = [0, 0]
for _ in range(N):
    a, b, k, g = rng.randint(1, 3), rng.randint(1, 5), rng.randint(1, 5), rng.randint(-9, 12)
    hi = rng.randint(3, 20); T = {rng.randint(0, hi + (rng.random() < .02)) for _ in range(rng.randint(1, 4))}
    if rng.random() < .6:                                   # often a solution, or one value off
        xs = rng.choices(range(hi + 1), k=k); y = (a * sum(xs) + g) // b
        if 0 <= y <= 60: T = set(xs) | {y}; hi = max(hi, y)
    want = max(T) <= hi and any(set(xs) | {y} == T and a * sum(xs) + g == b * y for y in T for xs in every(sorted(T), k))
    if rado.check_sets([frozenset(T)], a, b, k, g, 0, hi) != want: sys.exit(f'check_sets {T} {(a, b, k, g, hi)}')
    n[want] += 1
print(f'check_sets: {n[1]} solutions, {n[0]} not, all as by trying every multiset')

n = [0, 0]
for _ in range(N):
    a, b, k, g = rng.randint(1, 3), rng.randint(1, 6), rng.randint(1, 4), rng.randint(-20, 12)
    lo = rng.randint(0, 1); hi = lo + rng.randint(1, 9); r = rng.randint(1, 4); w = rng.randint(2, 6)
    col = {x: rng.randrange(r) for x in range(lo, hi + 1)}
    if rng.random() < .5: col = {x: (x // w) % r for x in col}
    want = any(a * sum(xs) + g == b * y for c in range(r) for C in [[x for x in col if col[x] == c]]
               for xs in every(C, k) for y in C)
    if rado.violations_all(col, a, b, k, g, lo, hi, r) != want: sys.exit(f'violations_all {col} {(a, b, k, g)}')
    n[want] += 1
print(f'violations_all: {n[1]} with a solution in one colour, {n[0]} without, all as by trying every multiset')

n = [0, 0]
for _ in range(N):
    a, b, k, q, r = rng.randint(1, 3), rng.randint(1, 8), rng.randint(1, 4), rng.randint(1, 9), rng.randint(1, 4)
    w = rng.randint(1, 10); col = {i: rng.randrange(r) for i in range(w)}
    if rng.random() < .6: v = rng.randint(1, 4); col = {i: (i // v) % r for i in col}
    want = not any(a * sum(xs) + q < b * (j + 1) and b * j < a * (sum(xs) + k) + q for c in range(r)
                   for C in [[i for i in col if col[i] == c]] for xs in every(C, k) for j in C)
    if rado.check_cells(col, a, b, k, r, q, w) != want: sys.exit(f'check_cells {col} {(a, b, k, q, r)}')
    n[want] += 1
print(f'check_cells: {n[1]} with no solution in one colour, {n[0]} with one, all as by trying every multiset')
