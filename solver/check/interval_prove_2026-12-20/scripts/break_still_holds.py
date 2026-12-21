#!/usr/bin/env python3
"""break_still_holds.py CHECKER OLD NEW: for a break of tools/ycert_check.py
that replaces the text OLD with NEW in pi's or atan's code (breaks C5 and
C7), writes the broken checker to a temporary folder, imports it, and asks
mpmath (40,000 bits) whether its atan(1/5), atan(1/239) and pi enclosures
still hold the true values at every precision P from 8 to 399 and at 1,000,
5,000 and 16,384 bits, each with a fresh cache (so pi is computed at exactly
P, where an error at the last bit shows most). Prints how many miss and the
least margin of each low and high end in units of 2^-P. A break whose
enclosures all hold changes no answer of the checker; no test can see it."""
import os
import sys
import tempfile

import mpmath

mpmath.mp.prec = 40000
checker, old, new = sys.argv[1], sys.argv[2].encode().decode("unicode_escape"), sys.argv[3].encode().decode("unicode_escape")
text = open(checker).read()
assert text.count(old) == 1, "the text to break does not occur exactly once"
d = tempfile.mkdtemp()
with open(os.path.join(d, "ycert_check.py"), "w") as f:
    f.write(text.replace(old, new))
sys.path.insert(0, d)
import ycert_check as Y  # noqa: E402

truth = {"atan(1/5)": mpmath.atan(mpmath.mpf(1) / 5), "atan(1/239)": mpmath.atan(mpmath.mpf(1) / 239), "pi": mpmath.pi}
miss = {k: 0 for k in truth}
lo_margin = {k: float("inf") for k in truth}
hi_margin = {k: float("inf") for k in truth}
precisions = list(range(8, 400)) + [1000, 5000, 16384]
for P in precisions:
    Y._PI[:] = [0, 0, 0]
    got = {"atan(1/5)": Y.atan_inv_fixed(5, P), "atan(1/239)": Y.atan_inv_fixed(239, P), "pi": Y.pi_fixed(P)}
    for k, (lo, hi) in got.items():
        lo_u = (truth[k] - mpmath.mpf(lo) / 2**P) * 2**P
        hi_u = (mpmath.mpf(hi) / 2**P - truth[k]) * 2**P
        if lo_u < 0 or hi_u < 0:
            miss[k] += 1
        lo_margin[k] = min(lo_margin[k], float(lo_u))
        hi_margin[k] = min(hi_margin[k], float(hi_u))
print(f"{len(precisions)} precisions, each with a fresh cache")
for k in truth:
    print(f"{k}: misses {miss[k]}, least margin of the low end {lo_margin[k]:.2f} and of the high end {hi_margin[k]:.2f} units of 2^-P")
sys.exit(1 if any(miss.values()) else 0)
