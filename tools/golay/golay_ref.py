"""Reference counts of binary Golay pairs, in plain Python, independent of Y.

A Golay pair of length n is two sequences a, b of +1 and -1 with
N_a(s) + N_b(s) = 0 for every shift s = 1 .. n-1, where
N_a(s) = sum over i of a[i] * a[i+s].

Two independent methods:

* `brute(n)`: every sequence of length n, its autocorrelations, and a count of
  the ordered pairs whose autocorrelations cancel (a lookup of -N_a among all
  N_b). Nothing is pruned, so it checks the rules the search relies on.
  Feasible up to n = 22 or so.
* `dfs(n, quad)`: positions fixed from both ends inwards; after the outer k
  positions of a and b are fixed, the shift n - k is fully known and must
  cancel. With `quad`, each step only tries the 8 of 16 sign choices where
  a[i] a[n-1-i] b[i] b[n-1-i] = -1 (proved in quad_rule below).

Both count ordered pairs (a, b). With a[0] = b[0] = +1 fixed the count is a
quarter of the total, since negating a or b keeps a Golay pair.

The checksum is the one the Y search computes, so the two can be compared
pair by pair rather than only by count: each pair (with a[0] = b[0] = +1) is
written as four integers (see `words`), mixed into 64 bits, its low 20 bits
cleared and 1 added, and the results summed modulo 2^64. The low 20 bits of
the sum are the count (fewer than 2^20 pairs at every length here), the rest
a checksum of which pairs they are.

quad_rule: for a Golay pair of even length n, write a[i] = (-1)^x[i] and
b[i] = (-1)^y[i]. N_a(s) = (n-s) - 2 * #{i : x[i] != x[i+s]}, so the
condition at shift s says that the number of unequal neighbours at distance
s, in a and b together, is n - s. Modulo 2, #{i : x[i] != x[i+s]} is the
sum of x[i] + x[i+s] over i, which is the sum of x over the first s and the
last s positions (the middle ones are counted twice). So for each s
f(s) = sum_{i<s} (x[i]+y[i]) + sum_{i>=n-s} (x[i]+y[i]) = n - s (mod 2).
f(1) = x[0]+y[0]+x[n-1]+y[n-1] = n - 1 = 1 (mod 2) since n is even, and
f(s) - f(s-1) = x[s-1]+y[s-1]+x[n-s]+y[n-s] = 1 (mod 2). So every
quad x[i]+y[i]+x[n-1-i]+y[n-1-i] is odd: a[i] a[n-1-i] b[i] b[n-1-i] = -1.
The script also checks this on every pair `brute` finds.
"""

import sys
from collections import Counter

import numpy as np

M64 = (1 << 64) - 1
LOW = (1 << 20) - 1


def mix(z):
    z &= M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def words(a, b):
    """(Fa, Ra, Fb, Rb): bit i of Fa is 1 when a[i] = -1 for i < n/2, bit t of
    Ra is 1 when a[n/2 + t] = -1; the same for b. This is how the Y search
    holds a finished pair."""
    n = len(a)
    h = n // 2
    fa = sum(1 << i for i in range(h) if a[i] < 0)
    ra = sum(1 << t for t in range(h) if a[h + t] < 0)
    fb = sum(1 << i for i in range(h) if b[i] < 0)
    rb = sum(1 << t for t in range(h) if b[h + t] < 0)
    return fa, ra, fb, rb


def pair_value(a, b):
    fa, ra, fb, rb = words(a, b)
    hsh = mix(fa ^ mix(ra ^ mix(fb ^ mix(rb))))
    return ((hsh & ~LOW) + 1) & M64


def autocorr(seq):
    n = len(seq)
    return tuple(sum(seq[i] * seq[i + s] for i in range(n - s)) for s in range(1, n))


def is_golay(a, b):
    return all(x + y == 0 for x, y in zip(autocorr(a), autocorr(b)))


def brute(n):
    """All ordered pairs, the packed sum over those with a[0] = b[0] = +1, and
    the pairs themselves when there are few. No pruning."""
    if n == 1:
        return 4, None, []
    idx = np.arange(1 << n, dtype=np.int64)
    bits = ((idx[:, None] >> np.arange(n)) & 1).astype(np.int8)
    seqs = (1 - 2 * bits).astype(np.int16)
    ac = np.stack([np.sum(seqs[:, : n - s] * seqs[:, s:], axis=1) for s in range(1, n)], axis=1)
    keys = Counter(map(bytes, ac.astype(np.int16)))
    total = 0
    for key, cnt in keys.items():
        neg = (-np.frombuffer(key, dtype=np.int16)).astype(np.int16).tobytes()
        total += cnt * keys.get(neg, 0)
    pairs = []
    if total <= 400000:
        by_key = {}
        for i, key in enumerate(map(bytes, ac.astype(np.int16))):
            by_key.setdefault(key, []).append(i)
        for key, ia in by_key.items():
            neg = (-np.frombuffer(key, dtype=np.int16)).astype(np.int16).tobytes()
            for i in ia:
                for j in by_key.get(neg, []):
                    pairs.append((tuple(int(v) for v in seqs[i]), tuple(int(v) for v in seqs[j])))
        assert len(pairs) == total
    packed = 0
    for a, b in pairs:
        if a[0] == 1 and b[0] == 1:
            packed = (packed + pair_value(a, b)) & M64
    return total, packed, pairs


def dfs(n, quad=True, fix_first=True):
    """Outside-in search. Returns (count, packed). With fix_first, a[0] =
    b[0] = +1 and the count is that of those pairs only."""
    assert n >= 2 and n % 2 == 0
    h = n // 2
    a = [0] * n
    b = [0] * n
    count = 0
    packed = 0

    def shift_ok(s):
        return sum(a[i] * a[i + s] + b[i] * b[i + s] for i in range(n - s)) == 0

    def go(k):
        nonlocal count, packed
        if k == h:
            if all(shift_ok(s) for s in range(1, h)):
                count += 1
                packed = (packed + pair_value(a, b)) & M64
            return
        i, j = k, n - 1 - k
        for xa in (1, -1):
            for xb in (1, -1):
                for ya in (1, -1):
                    for yb in (1, -1):
                        if fix_first and k == 0 and (xa != 1 or ya != 1):
                            continue
                        if quad and xa * xb * ya * yb != -1:
                            continue
                        a[i], a[j], b[i], b[j] = xa, xb, ya, yb
                        if shift_ok(n - 1 - k):
                            go(k + 1)
        a[i] = a[j] = b[i] = b[j] = 0

    go(0)
    return count, packed


def main():
    nmax_brute = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    nmax_dfs = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    print("n brute_pairs brute_packed dfs_quad_x4 dfs_noquad_x4 dfs_packed quads_ok")
    for n in range(2, max(nmax_brute, nmax_dfs) + 1, 2):
        row = [str(n)]
        bt = bp = None
        if n <= nmax_brute:
            bt, bp, pairs = brute(n)
            quads = all(a[i] * a[n - 1 - i] * b[i] * b[n - 1 - i] == -1 for a, b in pairs for i in range(n))
            gol = all(is_golay(a, b) for a, b in pairs[:2000])
            assert gol
            row += [str(bt), "%016x" % bp]
        else:
            quads = None
            row += ["-", "-"]
        if n <= nmax_dfs:
            cq, pq = dfs(n, quad=True)
            row.append(str(4 * cq))
            if n <= 12:
                cn, pn = dfs(n, quad=False)
                assert (cn, pn) == (cq, pq), (n, cn, cq)
                row.append(str(4 * cn))
            else:
                row.append("-")
            row.append("%016x" % pq)
            if bt is not None:
                assert bt == 4 * cq and bp == pq, (n, bt, 4 * cq, bp, pq)
        else:
            row += ["-", "-", "-"]
        row.append(str(quads))
        print(" ".join(row), flush=True)


if __name__ == "__main__":
    main()
