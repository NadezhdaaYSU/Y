#!/usr/bin/env python3
"""precision_census.py CHECKER_DIR PROGRAM.ysu CERT [PROGRAM.ysu CERT ...]:
checks each certificate with tools/ycert_check.py (imported from
CHECKER_DIR, unchanged) while counting, for every comparison `decide` makes,
the precision at which it was settled (64, 128, ... bits), and prints the
counts per certificate and in total. A certificate that fails is reported
as failed. Nothing of the checker is changed: `decide` is wrapped, and the
wrapper calls the original."""
import sys
from collections import Counter

sys.path.insert(0, sys.argv[1])
import ycert_check as Y

total = Counter()
current = Counter()
original = Y.decide


def counting(test, what):
    reached = []

    def wrapped(p):
        reached.append(p)
        return test(p)

    r = original(wrapped, what)
    current[reached[-1]] += 1
    return r


Y.decide = counting
args = sys.argv[2:]
failed = 0
for prog, cert in zip(args[0::2], args[1::2]):
    current.clear()
    try:
        name, leaves, nodes = Y.check(open(prog).read(), cert)
        status = f"OK {name}, {leaves} leaves"
    except Y.Bad as e:
        status = f"REJECTED: {e}"
        failed += 1
    total.update(current)
    print(f"{cert}: {status}; comparisons settled at " + (", ".join(f"{p} bits: {n}" for p, n in sorted(current.items())) or "none"))
print("total: " + ", ".join(f"{p} bits: {n}" for p, n in sorted(total.items())) + f"; certificates failed: {failed}")
sys.exit(1 if failed else 0)
