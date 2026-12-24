#!/usr/bin/env python3
"""Reference results for Y's float functions (manual 8.5), from mpmath.

    oracle.py            check tests/fixtures/float_math_oracle.txt (exit 1 if it differs)
    oracle.py --write    write it

One line per call: FUNCTION WIDTH ARGUMENT... RESULT, the bits in hexadecimal.
Each result is the exact real value rounded once, to nearest with ties to
even, subnormal results included; a NaN is 7ff8000000000000 or 7fc00000.
The special values follow C's Annex F.

exp, log, sin, cos and pow are evaluated at 300 bits and rounded only if
every value within 2^-250 of the result, relatively, rounds alike; if not,
at twice the precision, up to 9600 bits. A pow still undecided there is a
halfway case, and its exact value is computed with integers and checked. sqrt and
fma are computed exactly with integers.

`tests/float_math.rs` runs the table through every backend.
"""
import math
import pathlib
import struct
import sys
from fractions import Fraction

import mpmath

ROOT = pathlib.Path(__file__).resolve().parents[2]
TABLE = ROOT / "tests" / "fixtures" / "float_math_oracle.txt"

# (precision, least exponent of a unit, largest finite, exponent of infinity)
FORMATS = {64: (53, -1074, 0x7FEFFFFFFFFFFFFF, 0x7FF0000000000000), 32: (24, -149, 0x7F7FFFFF, 0x7F800000)}
NAN = {64: 0x7FF8000000000000, 32: 0x7FC00000}

# Arguments the 128-bit path does not decide and, taken alone, would round the
# wrong way, found by running 12.53 billion calls; the last two of exp and of
# pow, whose results are subnormal, by a search among those alone
# (docs/verification/float_math_2026-12-24).
HARD = {
    "exp": "bf86309526559df2 bf16d8623b77a232 be3c00cb9d8815fe be82a827a4a14062 c0832198ed067b0c bef7d4346d3084e1 "
           "407d259beed9525a becf14ad8d45659a be5842e45799387c 4079a4b2d2e845d4 4082ddb6542ee051 407bc763d4e4e7a0 "
           "be7d0f0eeca35211 c083807097c9cda2 c08624371bd455cc c08633e4cfa76ca2",
    "log": "3fefffffffff6d00 3feffdacba4cf5ae 3fefffffffff5100 3ff00000000004a0 3ff0000000005b80 3fefffffffffde80 "
           "3ff0000000000006 3fefffffffffc580 3fefffffffffd280 3ff00000000019c0 3fefffffffff2d00 3ff0000000006680 "
           "3ff0000000001640",
    "sin": "3feb0b3c7d894990 6f78c8f257f197be 3ff4be6f0e14ad88 60970fb54f10851a 5981a98710fa33e2",
    "cos": "3f126e8d003c5582 4044ab002e2263e6 4080206bf3769b8a 5544b7d90fbed572 40229b736432c0d8 3fc287ebb7142296",
    "pow": "3fea0e93db399896,c096aa481addc47e 40083821d7842d0a,c07d26867ad3a0b9 20ae46015e9ee562,3ffc6e4916d68736 "
           "7c695991384e88bc,bfd7f7916a11f757 339cfbf358a828b6,c0126198a5cdc878 401657b5657b1282,405010fb4f08b39d "
           "402dc058dbb149a9,c057e6c1cc992eca 2485392df9cff6fe,3fd2fb274e6275dc 55f3765500a44536,3ff192e1bb953de3 "
           "3fc728b5cb5bef1a,3fec764db7187b8e 3fbd0f117d45b5d3,40745cc946a64320 3f1a4c7b619d470c,405347cde3af9d0b",
}


class Bits:
    """splitmix64: the same words on every Python."""

    def __init__(self, seed):
        self.s = seed

    def word(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) % 2**64
        z = self.s
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 % 2**64
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB % 2**64
        return z ^ (z >> 31)

    def below(self, n):
        return self.word() % n


def split(w, bits):
    """The bits `w` as ('nan',), ('inf', sign) or ('num', sign, mantissa, exponent)."""
    p, low, _, inf = FORMATS[bits]
    sign, a = w >> (bits - 1), w & (2 ** (bits - 1) - 1)
    if a > inf:
        return ("nan",)
    if a == inf:
        return ("inf", sign)
    e, m = a >> (p - 1), a & (2 ** (p - 1) - 1)
    return ("num", sign, m if e == 0 else m + 2 ** (p - 1), low if e == 0 else low + e - 1)


def exact(w, bits):
    _, sign, m, e = split(w, bits)
    return Fraction(-m if sign else m) * Fraction(2) ** e


def is_nan(w, bits):
    return split(w, bits)[0] == "nan"


def is_inf(w, bits):
    return split(w, bits)[0] == "inf"


def negative(w, bits):
    return w >> (bits - 1) == 1


def round_dyadic(sign, m, e, sticky, bits):
    """(m + s) 2^e, 0 <= s < 1 and s > 0 if `sticky`, rounded to nearest even."""
    p, low, _, inf = FORMATS[bits]
    top = sign << (bits - 1)
    if m == 0:
        return top
    if sticky:
        m, e = 2 * m + 1, e - 1
    unit = max(m.bit_length() + e - p, low)
    if unit > e:
        shift = unit - e
        q, r = m >> shift, m & (2**shift - 1)
        half = 1 << (shift - 1)
        if r > half or (r == half and q & 1):
            q += 1
    else:
        q = m << (e - unit)
    # q 2^unit, q <= 2^p
    if q == 2**p:
        q, unit = q >> 1, unit + 1
    if q.bit_length() + unit > {64: 1024, 32: 128}[bits]:
        return top | inf
    if q < 2 ** (p - 1):
        return top | q
    return top | ((unit - low + 1) << (p - 1)) | (q - 2 ** (p - 1))


def round_fraction(v, bits, zero_sign=0):
    if v == 0:
        return zero_sign << (bits - 1)
    a = abs(v)
    shift = max(0, 1300 - (a.numerator.bit_length() - a.denominator.bit_length()))
    q, r = divmod(a.numerator << shift, a.denominator)
    return round_dyadic(int(v < 0), q, -shift, r != 0, bits)


def round_real(f, bits):
    """`f()` is a real function's value at mpmath's precision: rounded, or None
    when 9600 bits do not decide it."""
    prec = 300
    while prec <= 9600:
        with mpmath.workprec(prec):
            v = f()
            ends = []
            for side in (-1, 1):
                # An underflow or overflow of mpmath cannot happen: its exponents are unbounded.
                w = v * (1 + side * mpmath.ldexp(1, 50 - prec))
                s, m, e, _ = w._mpf_
                ends.append(round_dyadic(s, int(m), int(e), False, bits))
        if ends[0] == ends[1]:
            return ends[0]
        prec *= 2
    return None


def whole_kind(w, bits):
    """0 when the number is no integer, 1 an odd one, 2 an even one."""
    v = exact(w, bits)
    return 0 if v.denominator != 1 else (1 if v.numerator & 1 else 2)


def pow_(x, y, bits):
    one = {64: 0x3FF0000000000000, 32: 0x3F800000}[bits]
    inf = FORMATS[bits][3]
    mag = 2 ** (bits - 1) - 1
    if x == one or y & mag == 0:
        return one
    if is_nan(x, bits) or is_nan(y, bits):
        return NAN[bits]
    if is_inf(y, bits):
        if x & mag == one:
            return one
        grows = (x & mag > one) != negative(y, bits)
        return inf if grows else 0
    kind = whole_kind(y, bits)
    sign = (1 << (bits - 1)) if negative(x, bits) and kind == 1 else 0
    if x & mag == 0 or is_inf(x, bits):
        big = is_inf(x, bits) != negative(y, bits)
        return sign | (inf if big else 0)
    if negative(x, bits) and kind == 0:
        return NAN[bits]
    if x & mag == one:
        return sign | one
    a, b = abs(exact(x, bits)), exact(y, bits)
    # A power of two in reach of no format: decided without computing it.
    with mpmath.workprec(300):
        size = mpmath.log(mpmath.mpf(a.numerator) / a.denominator, 2) * b.numerator / b.denominator
        if size > 2000:
            return sign | inf
        if size < -2000:
            return sign

    def value():
        base = mpmath.mpf(a.numerator) / a.denominator
        return base ** (mpmath.mpf(b.numerator) / b.denominator)

    r = round_real(value, bits)
    if r is None:
        r = pow_exact(a, b, value, bits)
    return sign | r


def pow_exact(a, b, value, bits):
    """a^b, known to 9600 bits to lie on a halfway point: its exact value."""
    with mpmath.workprec(400):
        near = value()
        s, m, e, _ = (mpmath.nint(mpmath.ldexp(near, 70 - mpmath.frexp(near)[1])))._mpf_
        v = Fraction(int(m)) * Fraction(2) ** (int(e) - 70 + mpmath.frexp(near)[1])
    # v^(denominator) = a^(numerator): then v is the power itself.
    n, d = b.numerator, b.denominator
    left, right = v**d, a ** abs(n)
    if n < 0:
        right = 1 / right
    if left != right:
        raise SystemExit(f"pow {a} {b}: undecided at 9600 bits and not exact")
    return round_fraction(v, bits)


def unary(name, x, bits):
    inf, mag = FORMATS[bits][3], 2 ** (bits - 1) - 1
    one = {64: 0x3FF0000000000000, 32: 0x3F800000}[bits]
    if is_nan(x, bits):
        return NAN[bits]
    if name == "sqrt":
        if x & mag == 0:
            return x
        if negative(x, bits):
            return NAN[bits]
        if is_inf(x, bits):
            return x
        _, _, m, e = split(x, bits)
        shift = 200 + (e & 1)
        r = math.isqrt(m << shift)
        return round_dyadic(0, r, (e - shift) // 2, r * r != m << shift, bits)
    if name == "exp":
        if is_inf(x, bits):
            return 0 if negative(x, bits) else inf
        if x & mag == 0:
            return one
        if abs(exact(x, bits)) > 1000:
            return 0 if negative(x, bits) else inf
    if name == "log":
        if x & mag == 0:
            return inf | (1 << (bits - 1))
        if negative(x, bits):
            return NAN[bits]
        if is_inf(x, bits):
            return inf
        if x == one:
            return 0
    if name in ("sin", "cos"):
        if is_inf(x, bits):
            return NAN[bits]
        if x & mag == 0:
            return x if name == "sin" else one
    v = exact(x, bits)
    f = getattr(mpmath, name)
    r = round_real(lambda: f(mpmath.mpf(v.numerator) / v.denominator), bits)
    if r is None:
        raise SystemExit(f"{name} {x:x}: undecided at 9600 bits")
    return r


def fma(x, y, z, bits):
    inf, mag = FORMATS[bits][3], 2 ** (bits - 1) - 1
    if any(is_nan(w, bits) for w in (x, y, z)):
        return NAN[bits]
    sign = (x ^ y) >> (bits - 1)
    if is_inf(x, bits) or is_inf(y, bits):
        if x & mag == 0 or y & mag == 0 or (is_inf(z, bits) and negative(z, bits) != (sign == 1)):
            return NAN[bits]
        return inf | (sign << (bits - 1))
    if is_inf(z, bits):
        return z
    zero = 1 if sign == 1 and negative(z, bits) else 0
    return round_fraction(exact(x, bits) * exact(y, bits) + exact(z, bits), bits, zero)


def bits_of(v, bits):
    """The float nearest to the Python float `v`, as bits."""
    if bits == 64:
        return struct.unpack("<Q", struct.pack("<d", v))[0]
    if v == 0 or math.isinf(v) or math.isnan(v):
        return struct.unpack("<I", struct.pack("<f", v))[0]
    return round_fraction(Fraction(v), 32)


def specials(bits):
    p, _, top, inf = FORMATS[bits]
    sign = 1 << (bits - 1)
    one = bits_of(1.0, bits)
    least_normal = 1 << (p - 1)
    out = [0, 1, 2, least_normal - 1, least_normal, least_normal + 1, one - 1, one, one + 1, top - 1, top, inf]
    out += [bits_of(v, bits) for v in (0.5, 1.5, 2.0, 3.0, 10.0, 100.5)]
    return [w for a in out for w in (a, a | sign)] + [NAN[bits], NAN[bits] | sign | 1, inf | 1]


def scaled(r, lo, hi, bits):
    """A random number of either sign, from 2^lo to 2^(hi + 1)."""
    return bits_of(math.ldexp(1 + r.below(2**52) / 2**52, lo + r.below(hi - lo + 1)) * (1 - 2 * r.below(2)), bits)


def arguments():
    r = Bits(20261225)
    calls = []

    def add(name, bits, *args):
        calls.append((name, bits, *args))

    for bits in (64, 32):
        p, low, _, inf = FORMATS[bits]
        wide = 1000 if bits == 64 else 120
        any_float = lambda: r.word() >> (64 - bits)
        for name in ("sqrt", "exp", "log", "sin", "cos"):
            for w in specials(bits):
                add(name, bits, w)
            for _ in range(40):
                add(name, bits, any_float())
        for _ in range(120):
            add("sqrt", bits, scaled(r, low, wide, bits) & (2 ** (bits - 1) - 1))
            add("sqrt", bits, r.below(1 << (p - 1)))
        # exp: its range, its ends, results below the least normal number
        ends = (709.782712893384, -745.1332191019411, -744.4400719213812, -708.3964185322641) if bits == 64 else (
            88.72283905206835, -103.97207708399179, -103.27892990343184, -87.33654475055312)
        for e in ends:
            for k in range(-3, 4):
                add("exp", bits, bits_of(e, bits) + k)
        for _ in range(150):
            add("exp", bits, scaled(r, -p - 3, 9 if bits == 64 else 6, bits))
        for _ in range(60):
            low_end, high_end = (ends[1], ends[3])
            add("exp", bits, bits_of(low_end + (high_end - low_end) * r.below(10**9) / 10**9, bits))
        # log: near 1, subnormal, everywhere
        for _ in range(150):
            add("log", bits, bits_of(1.0, bits) + r.below(1 << r.below(p - 2)) * (1 - 2 * r.below(2)))
            add("log", bits, scaled(r, low, wide, bits) & (2 ** (bits - 1) - 1))
        for _ in range(40):
            add("log", bits, 1 + r.below(1 << r.below(p - 1)))
        # sin, cos: small, around multiples of pi/2, huge
        for name in ("sin", "cos"):
            for _ in range(100):
                add(name, bits, scaled(r, -30, 12, bits))
                add(name, bits, scaled(r, 12, 1023 if bits == 64 else 127, bits))
            for _ in range(100):
                k = 1 + r.below(1 << r.below(40))
                add(name, bits, bits_of(k * math.pi / 2, bits) + r.below(3) - 1)
        if bits == 64:
            # The F64 nearest to a multiple of pi/2, 6381956970095103 * 2^797.
            for name in ("sin", "cos"):
                add(name, 64, bits_of(6381956970095103.0 * 2.0**797, 64))
        # pow: the special values against each other, then results in range,
        # exact and halfway ones, near 1 and huge exponents
        few = [w for w in specials(bits) if (w & (2 ** (bits - 1) - 1)) not in (2, bits_of(100.5, bits), inf | 1)]
        for x in few:
            for y in few:
                add("pow", bits, x, y)
        whole = lambda n: bits_of(float(n), bits)
        for x, y in ((3, 34), (10, 23), (5, 23), (7, 19), (-3, 33), (-3, 34), (2, -1074), (2, -1075), (2, 1023), (2, 1024),
                     (3, 15), (5, 10), (10, 10), (2, -149), (2, -150), (2, 127), (2, 128), (-2, 127), (-2, -149)):
            add("pow", bits, whole(x), whole(y))
        half = p // 2 + 1
        for _ in range(60):
            # Squares and fourth powers of short numbers, whose roots are exact or halfway.
            n = 1 + 2 * r.below(1 << (half - 1))
            add("pow", bits, whole(n), whole(2))
            add("pow", bits, bits_of(float(n), bits), bits_of(0.5 * (1 + 2 * r.below(3)), bits))
            q = 1 + 2 * r.below(1 << (p // 4))
            add("pow", bits, whole(q**4), bits_of((1 + 2 * r.below(6)) / 4, bits))
        for _ in range(250):
            x = scaled(r, -wide, wide, bits) & (2 ** (bits - 1) - 1)
            size = math.log2(float(exact(x, bits)))
            reach = {64: 2200, 32: 300}[bits] * (r.below(10**9) / 10**9 - 0.5)
            add("pow", bits, x, bits_of(reach / size, bits) if size else whole(3))
            near = bits_of(1.0, bits) + (1 + r.below(1 << r.below(p - 3))) * (1 - 2 * r.below(2))
            size = math.log2(float(exact(near, bits)))
            add("pow", bits, near, bits_of(reach / size, bits))
        # fma: random bits, exact cancellation, a halfway product decided by the sum, subnormal results
        for x in few:
            add("fma", bits, x, few[r.below(len(few))], few[r.below(len(few))])
            add("fma", bits, few[r.below(len(few))], x, few[r.below(len(few))])
        for _ in range(100):
            x, y = scaled(r, -20, 20, bits), scaled(r, -20, 20, bits)
            product = round_fraction(-exact(x, bits) * exact(y, bits), bits)
            add("fma", bits, x, y, product)
            add("fma", bits, x, y, product ^ r.below(8))
            add("fma", bits, x, y, scaled(r, -60, 60, bits))
            add("fma", bits, any_float(), any_float(), any_float())
            add("fma", bits, scaled(r, low // 2, low // 2 + 12, bits), scaled(r, low // 2 - 6, low // 2 + 12, bits), r.below(1 << (p - 1)))
    for name, text in HARD.items():
        for item in text.split():
            add(name, 64, *(int(w, 16) for w in item.split(",")))
    seen = set()
    return [c for c in calls if not (c in seen or seen.add(c))]


def result(name, bits, *args):
    if name == "fma":
        return fma(*args, bits)
    if name == "pow":
        return pow_(*args, bits)
    return unary(name, *args, bits)


def table():
    lines = [
        "# Written by tools/float_math/oracle.py, which checks it too. FUNCTION WIDTH ARGUMENT... RESULT",
    ]
    for name, bits, *args in arguments():
        words = " ".join(f"{w:0{bits // 4}x}" for w in (*args, result(name, bits, *args)))
        lines.append(f"{name} {bits} {words}")
    return "\n".join(lines) + "\n"


def main():
    text = table()
    if "--write" in sys.argv[1:]:
        TABLE.parent.mkdir(parents=True, exist_ok=True)
        TABLE.write_text(text)
        print(f"{text.count(chr(10)) - 1} results written")
        return 0
    if not TABLE.exists() or TABLE.read_text() != text:
        print(f"{TABLE.relative_to(ROOT)} is not what this script writes")
        return 1
    print(f"{text.count(chr(10)) - 1} results, as this script writes them")
    return 0


if __name__ == "__main__":
    sys.exit(main())
