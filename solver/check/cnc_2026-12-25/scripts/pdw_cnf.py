#!/usr/bin/env python3
"""CNF for: does {1..n} have a palindromic 2-colouring with no 3-AP in colour 0
and no t-AP in colour 1?  (Ahmed-Kullmann-Snevily 2014, pdw(2;3,t)).

Variable i (1..ceil(n/2)) is the colour of positions i and n+1-i; true = colour 1.
Each AP of length 3 gives the clause OR x (not all colour 0); each AP of
length t gives OR -x (not all colour 1). Folded sets are de-duplicated;
with --reduce, sets that contain another set of the same kind are dropped
(this keeps the formula equivalent: a superset clause is implied).
Usage: pdw_cnf.py n t out.cnf [--reduce]
"""
import sys

def fold(n, v):
    return min(v, n + 1 - v)

def ap_sets(n, k):
    out = set()
    for d in range(1, (n - 1) // (k - 1) + 1 if k > 1 else 1):
        for a in range(1, n - (k - 1) * d + 1):
            out.add(frozenset(fold(n, a + j * d) for j in range(k)))
    return out

def reduce_sets(sets):
    # drop strict supersets (subsumed clauses)
    by_len = sorted(sets, key=len)
    kept = []
    for s in by_len:
        if not any(k <= s for k in kept):
            kept.append(s)
    return kept

def build(n, t, reduce=False):
    pos = ap_sets(n, 3)
    neg = ap_sets(n, t)
    if reduce:
        pos, neg = reduce_sets(pos), reduce_sets(neg)
    clauses = [sorted(s) for s in sorted(pos, key=lambda s: (len(s), sorted(s)))]
    clauses += [[-v for v in sorted(s)] for s in sorted(neg, key=lambda s: (len(s), sorted(s)))]
    return (n + 1) // 2, clauses

def main():
    n, t, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    nv, cls = build(n, t, '--reduce' in sys.argv)
    with open(out, 'w') as f:
        f.write(f"p cnf {nv} {len(cls)}\n")
        for c in cls:
            f.write(" ".join(map(str, c)) + " 0\n")

if __name__ == '__main__':
    main()
