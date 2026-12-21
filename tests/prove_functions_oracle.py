#!/usr/bin/env python3
"""The mpmath oracle of tests/prove_functions.rs. Two modes:

    prove_functions_oracle.py floors < LINES
        each line `FUNC X K` (FUNC exp, log, sin, cos, tan or pi; X a
        decimal, ignored for pi; K a whole number): prints F = floor(FUNC(X) *
        2^K) and F + 1, from mpmath at 2,000 bits (K + 200 for a larger K),
        one line each: F * 2^-K is
        just below the value and (F + 1) * 2^-K just above it. The test calls
        this only for values that are irrational, so neither is a tie.

    prove_functions_oracle.py enclosures CHECKER_DIR N SEED
        imports tools/ycert_check.py from CHECKER_DIR and checks its own
        enclosures (log_bounds, sin_cos_bounds, pi_bounds) on N random
        rationals (any size from 2^-1100 to 2^200, near 1, near multiples of
        pi/2) at precisions 64 to 512: each must hold mpmath's value, and be
        at least p - 8 bits narrow (relative for sin, cos and log near 1,
        against max(1, |value|) for log). Then pi, ln 2, atan(1/5),
        atan(1/239), atanh(1/3) and atanh(1/7) at every precision from 8 to
        399 bits and at 1,000 and 5,000, each with an empty cache: each must
        hold mpmath's value. Prints one summary line; exit status 1 on any
        failure.

    prove_functions_oracle.py quarter K
        A = ceil(pi/2 * 2^K) * 2^-K, just above pi/2: prints A as a dyadic
        (`Mp-K`), A as an exact decimal, H = ceil(sin(A) * 2^J) * 2^-J with
        J = 2K + 40 (at least sin A and below 1), and floor(sin(2) * 2^60)
        and floor(sin(1) * 2^60) as dyadics, one per line.

mpmath is the oracle; nothing here is shared with the compiler.
"""
import random
import sys
from fractions import Fraction

import mpmath

mpmath.mp.prec = 2000


def value(func, x):
    if func == "pi":
        return mpmath.pi
    xm = mpmath.mpf(Fraction(x).numerator) / Fraction(x).denominator
    return {"exp": mpmath.exp, "log": mpmath.log, "sin": mpmath.sin,
            "cos": mpmath.cos, "tan": mpmath.tan}[func](xm)


def floors():
    sys.set_int_max_str_digits(0)  # F has about K * 0.3 digits
    for line in sys.stdin:
        w = line.split()
        if not w:
            continue
        func, x, k = w[0], w[1], int(w[2])
        mpmath.mp.prec = max(2000, k + 200)
        f = int(mpmath.floor(value(func, x) * mpmath.mpf(2) ** k))
        print(f, f + 1)


def enclosures(checker_dir, n, seed):
    sys.path.insert(0, checker_dir)
    import ycert_check as Y

    random.seed(seed)
    bad, worst = [], {}

    def mp(q):
        return mpmath.mpf(q.numerator) / q.denominator

    def check(name, x, enc, true, p, scale):
        lo, hi = enc
        if not (mp(lo) <= true <= mp(hi)):
            bad.append(f"{name}({x}) at {p} bits: [{float(lo)}, {float(hi)}] misses {mpmath.nstr(true, 20)}")
            return
        w = mp(hi - lo)
        bits = float(-mpmath.log(w / scale, 2)) if w > 0 else 1e9
        worst[name] = min(worst.get(name, 1e9), bits - p)
        if bits < p - 8:
            bad.append(f"{name}({x}) at {p} bits: only {bits:.1f} bits narrow")

    def rnd():
        k = random.random()
        if k < 0.3:
            return Fraction(random.randint(-10**6, 10**6), random.randint(1, 10**6))
        if k < 0.5:
            return Fraction(random.randint(1, 2**53)) * Fraction(2) ** random.randint(-1100, 60) * random.choice([1, -1])
        if k < 0.7:
            return Fraction(random.randint(-2**200, 2**200), 2 ** random.randint(0, 400))
        if k < 0.85:
            return 1 + Fraction(random.choice([1, -1]), 2 ** random.randint(1, 300))
        # Near k pi/2: 355/226 is pi/2 to 7 digits.
        return random.randint(1, 300000) * Fraction(355, 226) + Fraction(random.randint(-10, 10), 2 ** random.randint(20, 80))

    for _ in range(n):
        x = rnd()
        p = random.choice([64, 128, 256, 512])
        xm = mp(x)
        if x > 0:
            t = mpmath.log(xm)
            check("log", x, Y.log_bounds(x, p), t, p, max(abs(t), 1) if abs(x - 1) > Fraction(1, 2) else abs(t))
        sc = Y.sin_cos_bounds(x, p)
        if sc is None:
            bad.append(f"sin_cos_bounds({x}, {p}) gave None")
            continue
        s, c = mpmath.sin(xm), mpmath.cos(xm)
        check("sin", x, sc[0], s, p, abs(s))
        check("cos", x, sc[1], c, p, abs(c))
    for p in [64, 128, 1000, 5000]:
        check("pi", None, Y.pi_bounds(p), mpmath.pi, p, mpmath.pi)
    # The constants with an empty cache, so each is computed at exactly the
    # precision asked, where an error in its last units is not shifted away
    # (the cache keeps a value at a higher precision and rounds it down).
    mpmath.mp.prec = 6000
    truth = {"pi": mpmath.pi, "ln2": mpmath.log(2), "atan(1/5)": mpmath.atan(mpmath.mpf(1) / 5),
             "atan(1/239)": mpmath.atan(mpmath.mpf(1) / 239), "atanh(1/3)": mpmath.atanh(mpmath.mpf(1) / 3),
             "atanh(1/7)": mpmath.atanh(mpmath.mpf(1) / 7)}
    for P in list(range(8, 400)) + [1000, 5000]:
        Y._PI[:] = [0, 0, 0]
        Y._LN2[:] = [0, 0, 0]
        got = {"pi": Y.pi_fixed(P), "ln2": Y.ln2_fixed(P), "atan(1/5)": Y.atan_inv_fixed(5, P),
               "atan(1/239)": Y.atan_inv_fixed(239, P), "atanh(1/3)": Y.atanh_fixed(Fraction(1, 3), P),
               "atanh(1/7)": Y.atanh_fixed(Fraction(1, 7), P)}
        for k, (lo, hi) in got.items():
            if not (mpmath.mpf(lo) / 2**P <= truth[k] <= mpmath.mpf(hi) / 2**P):
                bad.append(f"{k} at {P} bits with an empty cache: [{lo}, {hi}] * 2^-{P} misses it")
    print(f"cases {n} failures {len(bad)} least bits beyond p "
          + " ".join(f"{k} {v:.1f}" for k, v in sorted(worst.items())))
    for b in bad[:20]:
        print(b)
    sys.exit(1 if bad else 0)


def quarter(k):
    from decimal import Decimal, getcontext
    m = int(mpmath.ceil(mpmath.pi / 2 * mpmath.mpf(2) ** k))
    a = Fraction(m, 2**k)
    assert mpmath.mpf(m) / mpmath.mpf(2) ** k > mpmath.pi / 2
    getcontext().prec = 2 * k + 50
    dec = Decimal(m) / (Decimal(2) ** k)  # exact: 2^-k has k decimal digits
    assert Fraction(dec) == a
    j = 2 * k + 40
    s = mpmath.sin(mpmath.mpf(m) / mpmath.mpf(2) ** k)
    h = int(mpmath.ceil(s * mpmath.mpf(2) ** j))
    assert h < 2**j, "sin A is too close to 1 for this J"
    print(f"{m}p-{k}")
    print(format(dec, "f"))
    print(f"{h}p-{j}")
    print(f"{int(mpmath.floor(mpmath.sin(2) * mpmath.mpf(2) ** 60))}p-60")
    print(f"{int(mpmath.floor(mpmath.sin(1) * mpmath.mpf(2) ** 60))}p-60")


if __name__ == "__main__":
    if sys.argv[1:2] == ["floors"]:
        floors()
    elif sys.argv[1:2] == ["enclosures"] and len(sys.argv) == 5:
        enclosures(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif sys.argv[1:2] == ["quarter"] and len(sys.argv) == 3:
        quarter(int(sys.argv[2]))
    else:
        print(__doc__)
        sys.exit(2)
