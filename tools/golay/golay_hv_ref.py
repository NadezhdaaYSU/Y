"""A second, independent count for golay_hv.ysu, in plain Python.

    golay_hv_ref.py N [N ...]

For each length N this runs the method of Borwein and Ferguson (2004) the way
their paper does it, not the way golay_hv.ysu does: for every word H (all 2^m
of them, no symmetry used) it builds the n-1 parity equations in V as rows over
GF(2), solves them by Gaussian elimination, and for every solution V builds the
sign equations (the shift conditions modulo 4, linear over GF(2) in the sign
bits), solves those, and tests every solution exactly. Every pair it accepts is
also written out as two sequences and tested from the definition when N <= 26.

It prints the number of ordered Golay pairs, the number of those with
h_0 = 0, v_0 = 1, s_0 = +1 (it checks the first is 8 times the second, the
symmetry golay_hv.ysu relies on), and the packed sum golay_hv.ysu computes over
the second set: the sum of (mix(H ^ mix(V ^ mix(S))) with low 32 bits cleared)
+ 1, modulo 2^64. Words as in golay_hv.ysu: bit i of H is h_i, of V is v_i,
of S is 1 when s_i = -1.
"""
import itertools
import sys
import time

from golay_ref import mix, brute

M64 = (1 << 64) - 1


def terms(n):
    """For each shift k = 1 .. n-1: its straight pairs (i, i+k) and crossed pairs (i, j), i < j, i+j = n-1-k."""
    m = n // 2
    out = []
    for k in range(1, n):
        st = [(i, i + k) for i in range(m - k)]
        cr = [(i, n - 1 - k - i) for i in range(m) if i < n - 1 - k - i < m]
        out.append((st, cr))
    return out


def solve(rows, nvar):
    """Rows (mask, constant) over GF(2). None if inconsistent, else every solution as a bit mask."""
    piv = {}
    for mask, c in rows:
        for p, (pm, pc) in piv.items():
            if mask >> p & 1:
                mask ^= pm
                c ^= pc
        if mask == 0:
            if c:
                return None
            continue
        p = mask.bit_length() - 1
        for q in list(piv):
            qm, qc = piv[q]
            if qm >> p & 1:
                piv[q] = (qm ^ mask, qc ^ c)
        piv[p] = (mask, c)
    free = [v for v in range(nvar) if v not in piv]
    sols = []
    for bits in itertools.product((0, 1), repeat=len(free)):
        x = 0
        for v, b in zip(free, bits):
            x |= b << v
        for p, (pm, pc) in piv.items():
            x |= (pc ^ (bin(pm & x & ~(1 << p)).count("1") & 1)) << p
        sols.append(x)
    return sols


def sequences(n, h, v, s):
    a = [0] * n
    b = [0] * n
    for i in range(n // 2):
        q = [[s[i], s[i]], [s[i], s[i]]]
        q[v[i]][0 if h[i] else 1] = -s[i]
        a[i], a[n - 1 - i] = q[0]
        b[i], b[n - 1 - i] = q[1]
    return a, b


def is_golay(a, b):
    n = len(a)
    return all(sum(a[i] * a[i + k] + b[i] * b[i + k] for i in range(n - k)) == 0 for k in range(1, n))


def count(n):
    m = n // 2
    T = terms(n)
    total = 0
    canon = 0
    packed = 0
    for hw in range(1 << m):
        h = [(hw >> i) & 1 for i in range(m)]
        rows = []
        for st, cr in T:
            mask = c = 0
            for i, j in st:
                if h[i] == h[j]:
                    c ^= 1
                    mask ^= (1 << i) ^ (1 << j)
            for i, j in cr:
                if h[i] != h[j]:
                    c ^= 1
                    mask ^= (1 << i) ^ (1 << j)
            rows.append((mask, c))
        vsols = solve(rows, m)
        if vsols is None:
            continue
        for vw in vsols:
            v = [(vw >> i) & 1 for i in range(m)]
            nonzero = []
            srows = []
            for st, cr in T:
                tk = [(i, j) for i, j in st if h[i] == h[j] and v[i] == v[j]]
                tk += [(i, j) for i, j in cr if h[i] != h[j] and v[i] == v[j]]
                if len(tk) % 2:
                    raise AssertionError("a V solution with an odd shift")
                mask = 0
                for i, j in tk:
                    mask ^= (1 << i) ^ (1 << j)
                # sum of s_i s_j = 0  =>  (mod 4)  pairs with unequal signs = |T|/2 (mod 2)
                srows.append((mask, (len(tk) // 2) & 1))
                nonzero.append(tk)
            ssols = solve(srows, m)
            if ssols is None:
                continue
            for sw in ssols:
                s = [-1 if (sw >> i) & 1 else 1 for i in range(m)]
                if all(2 * sum(1 for i, j in tk if s[i] != s[j]) == len(tk) for tk in nonzero):
                    total += 1
                    if n <= 26:
                        a, b = sequences(n, h, v, s)
                        if not is_golay(a, b):
                            raise AssertionError(f"accepted a non-pair at n={n}")
                    if h[0] == 0 and v[0] == 1 and s[0] == 1:
                        canon += 1
                        hsh = mix(hw ^ mix(vw ^ mix(sw)))
                        packed = (packed + (hsh & ~((1 << 32) - 1) & M64) + 1) & M64
    return total, canon, packed


def main():
    for n in (int(x) for x in sys.argv[1:]):
        if n < 4 or n % 2:
            raise SystemExit("even lengths from 4")
        t = time.time()
        total, canon, packed = count(n)
        if total != 8 * canon:
            raise SystemExit(f"n={n}: {total} pairs is not 8 x {canon}")
        if n <= 16:
            ordered = brute(n)[0]
            if ordered != total:
                raise SystemExit(f"n={n}: brute force finds {ordered}, this finds {total}")
        print(f"{n:4d} {total:8d} {canon:7d} {packed:016x} {time.time() - t:8.1f} s", flush=True)


if __name__ == "__main__":
    main()
