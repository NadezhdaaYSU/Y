//! `pi()`, `sin`, `cos`, `tan`, `log` and `exp` on intervals, written once
//! for both backends with the operations of [`Builder`] (`ops` has the rest).
//!
//! **What each result holds.** The true value of the function at every real
//! of the operand, always; for one point, an interval a few units in the last
//! place wide (not the tightest: that would need correctly rounded
//! functions). How:
//!
//! * every step is an interval operation whose ends are rounded outward, so
//!   no rounding error is ever lost;
//! * the series are cut after a fixed number of terms, and the part left out
//!   is added as `[-E, E]`, with `E` the next term's size (sin, cos, whose
//!   terms alternate and shrink), or a geometric bound on the whole rest
//!   (log, exp), computed from the actual operand, rounded up;
//! * the reduction to a small argument (`x - k pi/2`, `x - k ln 2`, a power
//!   of two) is itself done in interval arithmetic, with `pi/2` and `ln 2`
//!   held as parts whose sum's error is an interval;
//! * a function that is not monotone takes its peaks and dips into account:
//!   if the operand may hold a point where sin or cos is 1 (or -1), the high
//!   (low) end is 1 (-1); "may" errs only toward holding one.
//!
//! **The domains.** `log` of an interval reaching 0 or below is NaI (log is
//! defined only above 0; as with `sqrt`, no part of the operand is dropped).
//! `tan` of an interval that may hold a pole (an odd multiple of pi/2) is
//! NaI. `sin`, `cos` of an operand with an infinite end or one beyond 2^50
//! are `[-1, 1]`, `tan` NaI. `exp` overflows to `[MAX, +inf]` and underflows
//! to `[0, least subnormal]`. NaI and the empty set give NaI and the empty
//! set (`ops::finish`).
//!
//! **The checks.** A reduced argument outside the range its series bound was
//! worked out for gives `[-1, 1]` (sin, cos) or NaI (tan, log, exp): it cannot
//! happen (the reductions keep `|r|` below the bound), and if it did the
//! answer would still claim nothing false. `tests/interval_functions.rs`
//! checks every result against values worked out to 600 bits (1,200 for
//! `|x|` above 2^30) by `tests/interval_functions_oracle.py` (mpmath),
//! written separately.
use super::ops::{self, Builder, Cmp, Iv, Op};

// ───────────────────────────── constants ─────────────────────────────
//
// Each pair is the F64 just below and just above the real it names (worked
// out to 600 bits; `tests/interval_functions_oracle.py constants` checks
// them). The parts of pi/2 and ln 2 have few significant bits, so that
// their products with the integers that reduce an argument are exact.

/// pi.
pub const PI: (u64, u64) = (0x400921FB54442D18, 0x400921FB54442D19);
/// 2/pi.
const TWO_OVER_PI: (u64, u64) = (0x3FE45F306DC9C882, 0x3FE45F306DC9C883);
/// pi/2 = C1 + C2 + C3 + C4 + C5: C1 to C4 with at most 27 significant
/// bits each (each the rest so far, rounded to 27 bits), C5 the rest (an
/// interval). 108 bits are exact, so `k * C5`'s width, `|k| 2^-161`, stays
/// far below the reduced argument of any F64 up to 2^50.
const PIO2_PARTS: [u64; 4] = [0x3FF921FB54000000, 0x3E110B4610000000, 0x3C5A626330000000, 0x3A945C06E0000000];
const PIO2_REST: (u64, u64) = (0x38CCD129024E088A, 0x38CCD129024E088B);
/// 1/ln 2 and ln 2 = LN2_HI (32 significant bits) + LN2_LO (an interval).
const INV_LN2: (u64, u64) = (0x3FF71547652B82FE, 0x3FF71547652B82FF);
const LN2_HI: u64 = 0x3FE62E42FEE00000;
const LN2_LO: (u64, u64) = (0x3DEA39EF35793C76, 0x3DEA39EF35793C77);

/// sin r: terms through r^21 (j = 0..=10 in r * sum (-1)^j r^2j/(2j+1)!);
/// the first left out, |r|^23/23!, is below 2.6e-21 for |r| <= 1.2.
const SIN_TERMS: u32 = 11;
/// cos r: terms through r^20 (j = 0..=10 in sum (-1)^j r^2j/(2j)!); the
/// first left out, |r|^22/22!, is below 5e-20 for |r| <= 1.2.
const COS_TERMS: u32 = 11;
/// The largest |r| the sin and cos bounds are used for. k is the integer
/// nearest `t`, `x * 2/pi` rounded down with 2/pi rounded down, so
/// `|k - x 2/pi| < 1/2 + |x| 2^-53 + ulp(t)`: below 0.5 + 2^-52 for
/// |x| < 1 (|r| <= pi/4 = 0.785...), below 0.75 for |x| <= 2^50 (|r| < 1.18).
/// For |r| <= 1.2 the terms of both series alternate and shrink
/// (r^2 < (2j+2)(2j+3)), so the first one left out bounds the rest.
const TRIG_R_MAX: f64 = 1.2;
/// sin, cos and tan reduce `x * 2/pi` to an integer: beyond this `|x|` the
/// integer could not be held exactly.
const TRIG_X_MAX: f64 = 1125899906842624.0; // 2^50
/// log m = 2 atanh z, z = (m - 1)/(m + 1): terms z^1 .. z^23.
const LOG_TERMS: u32 = 12;
/// |z| for m in [1/sqrt 2, sqrt 2] is at most 0.1716; the bound uses 0.172.
const LOG_Z_MAX: f64 = 0.172;
/// m is halved when above this (any value near sqrt 2 keeps |z| <= 0.172).
const SQRT2: f64 = 1.4142135623730951;
/// exp r: terms r^0 .. r^16.
const EXP_TERMS: u32 = 17;
/// |r| = |x - k ln 2| is at most ln 2 / 2 = 0.3466 (k nearest x / ln 2).
const EXP_R_MAX: f64 = 0.35;
/// Above this, exp x > MAX (ln MAX = 709.7827...); below `EXP_X_MIN`,
/// exp x < 2^-1074 (ln 2^-1075 = -745.13...).
const EXP_X_MAX: f64 = 709.8;
const EXP_X_MIN: f64 = -745.2;

fn f(bits: u64) -> f64 {
    f64::from_bits(bits)
}

/// The F64s just below and just above `num / den` (both > 0), exactly:
/// `num * 2^s` divided by `den` gives a quotient of 53 bits and a remainder.
pub fn ratio_bounds(num: u128, den: u128) -> (f64, f64) {
    assert!(num > 0 && den > 0);
    // Powers of two in `den` scale the result exactly (it stays normal).
    let tz = den.trailing_zeros() as i32;
    if tz > 0 {
        let (lo, hi) = ratio_bounds(num, den >> tz);
        let scale = 2f64.powi(-tz);
        assert!((lo * scale).is_normal(), "ratio_bounds: {num}/{den} below the normal range");
        return (lo * scale, hi * scale);
    }
    let bits = |v: u128| 128 - v.leading_zeros() as i32;
    let mut s = 53 - (bits(num) - bits(den));
    loop {
        assert!(s >= 0 && bits(num) + s <= 127, "ratio_bounds: {num}/{den} out of range");
        let q = (num << s) / den;
        if q >= 1 << 53 {
            s -= 1;
        } else if q < 1 << 52 {
            s += 1;
        } else {
            let r = (num << s) % den;
            let scale = 2f64.powi(-s);
            let lo = q as f64 * scale;
            let hi = (q + u128::from(r != 0)) as f64 * scale;
            return (lo, hi);
        }
    }
}

/// `(-1)^j / d` as an interval of F64 constants.
fn coef<B: Builder>(b: &B, sign: bool, d: u128) -> Iv {
    let (lo, hi) = ratio_bounds(1, d);
    if sign {
        (b.f64c(-hi), b.f64c(-lo))
    } else {
        (b.f64c(lo), b.f64c(hi))
    }
}

fn factorial(n: u32) -> u128 {
    (1..=u128::from(n)).product()
}

fn konst<B: Builder>(b: &B, p: (u64, u64)) -> Iv {
    (b.f64c(f(p.0)), b.f64c(f(p.1)))
}

fn point(x: &str) -> Iv {
    (x.to_string(), x.to_string())
}

fn add<B: Builder>(b: &mut B, x: &Iv, y: &Iv) -> Iv {
    ops::add_fast(b, x, y)
}
fn sub<B: Builder>(b: &mut B, x: &Iv, y: &Iv) -> Iv {
    ops::sub_fast(b, x, y)
}
fn mul<B: Builder>(b: &mut B, x: &Iv, y: &Iv) -> Iv {
    ops::mul_fast_products(b, x, y)
}
fn neg<B: Builder>(b: &mut B, x: &Iv) -> Iv {
    (b.neg(&x.1), b.neg(&x.0))
}
fn min<B: Builder>(b: &mut B, x: &str, y: &str) -> String {
    let c = b.cmp(Cmp::Lt, x, y);
    b.sel(&c, x, y)
}
fn max<B: Builder>(b: &mut B, x: &str, y: &str) -> String {
    let c = b.cmp(Cmp::Gt, x, y);
    b.sel(&c, x, y)
}
fn sel_iv<B: Builder>(b: &mut B, p: &str, x: &Iv, y: &Iv) -> Iv {
    (b.sel(p, &x.0, &y.0), b.sel(p, &x.1, &y.1))
}
/// `x` with its ends widened by `e >= 0` (rounded outward).
fn widen<B: Builder>(b: &mut B, x: &Iv, e: &str) -> Iv {
    (b.round(Op::Sub, false, &x.0, e), b.round(Op::Add, true, &x.1, e))
}
/// The larger magnitude of the ends of a finite interval.
fn mag<B: Builder>(b: &mut B, x: &Iv) -> String {
    let a = b.abs(&x.0);
    let c = b.abs(&x.1);
    max(b, &a, &c)
}
/// `m^n` rounded up, for `m >= 0` (binary powering, each product rounded up).
fn pow_up<B: Builder>(b: &mut B, m: &str, n: u32) -> String {
    let mut r: Option<String> = None;
    let mut base = m.to_string();
    let mut e = n;
    while e > 0 {
        if e & 1 == 1 {
            r = Some(match r {
                Some(r) => b.round(Op::Mul, true, &r, &base),
                None => base.clone(),
            });
        }
        e >>= 1;
        if e > 0 {
            base = b.round(Op::Mul, true, &base, &base);
        }
    }
    r.expect("n >= 1")
}
/// `|x|` is finite and at most `limit` (false for NaN).
fn within<B: Builder>(b: &mut B, x: &str, limit: f64) -> String {
    let a = b.abs(x);
    let l = b.f64c(limit);
    b.cmp(Cmp::Le, &a, &l)
}
/// `x` where `p` holds, else `alt` (a finite stand-in, so that a NaN or an
/// infinity never reaches the arithmetic; the result is replaced anyway).
fn or_else<B: Builder>(b: &mut B, p: &str, x: &str, alt: f64) -> String {
    let a = b.f64c(alt);
    b.sel(p, x, &a)
}
/// `floor(t)` from the nearest integer (exact for `|t| < 2^52`).
fn floor<B: Builder>(b: &mut B, t: &str) -> String {
    let r = b.rint(t);
    let above = b.cmp(Cmp::Gt, &r, t);
    let one = b.f64c(1.0);
    let r1 = b.round(Op::Sub, false, &r, &one);
    b.sel(&above, &r1, &r)
}

// ───────────────────────────── sin, cos, tan ─────────────────────────────

/// The polynomial `sum c_j w^j` with interval coefficients, by Horner's rule.
fn horner<B: Builder>(b: &mut B, w: &Iv, coefs: &[Iv]) -> Iv {
    let mut t = coefs[coefs.len() - 1].clone();
    for c in coefs[..coefs.len() - 1].iter().rev() {
        let p = mul(b, w, &t);
        t = add(b, c, &p);
    }
    t
}

/// sin r for `|r| <= TRIG_R_MAX`: `r * S(r^2)` and the next term's bound
/// `|r|^23 / 23!` (see `TRIG_R_MAX` for why it bounds the rest).
fn sin_small<B: Builder>(b: &mut B, r: &Iv, s: &Iv, m: &str) -> Iv {
    let coefs: Vec<Iv> = (0..SIN_TERMS).map(|j| coef(b, j % 2 == 1, factorial(2 * j + 1))).collect();
    let p = horner(b, s, &coefs);
    let y = mul(b, r, &p);
    let next = 2 * SIN_TERMS + 1;
    let pw = pow_up(b, m, next);
    let c = b.f64c(ratio_bounds(1, factorial(next)).1);
    let e = b.round(Op::Mul, true, &pw, &c);
    widen(b, &y, &e)
}

/// cos r for `|r| <= TRIG_R_MAX`: `C(r^2)` and the next term's bound
/// `|r|^22 / 22!`.
fn cos_small<B: Builder>(b: &mut B, s: &Iv, m: &str) -> Iv {
    let coefs: Vec<Iv> = (0..COS_TERMS).map(|j| coef(b, j % 2 == 1, factorial(2 * j))).collect();
    let y = horner(b, s, &coefs);
    let next = 2 * COS_TERMS;
    let pw = pow_up(b, m, next);
    let c = b.f64c(ratio_bounds(1, factorial(next)).1);
    let e = b.round(Op::Mul, true, &pw, &c);
    widen(b, &y, &e)
}

/// What `sin_cos_point` gives for one point.
struct Point {
    sin: Iv,
    cos: Iv,
    /// The reduced argument was within the series' range.
    ok: String,
    /// The integer nearest `x * 2/pi` (or near it), and `r = x - k pi/2`.
    k: String,
    r: Iv,
}

/// sin x and cos x at a finite point `x` with `|x| <= TRIG_X_MAX`.
fn sin_cos_point<B: Builder>(b: &mut B, x: &str) -> Point {
    // k: an integer near x * 2/pi (any integer is right; this one keeps
    // |r| below TRIG_R_MAX, which the range check below confirms). |k| < 2^50.
    let t = b.round(Op::Mul, false, x, &b.f64c(f(TWO_OVER_PI.0)));
    let k = b.rint(&t);
    // k = kh + kl, kh = 2^26 rint(k 2^-26): kh / 2^26 has at most 24
    // significant bits and |kl| <= 2^25, so each product with a 27-bit part
    // is exact (at most 53 bits). Each is still rounded down and up.
    let s = b.f64c(2f64.powi(-26));
    let q = b.round(Op::Mul, false, &k, &s);
    let q = b.rint(&q);
    let kh = b.round(Op::Mul, false, &q, &b.f64c(2f64.powi(26)));
    let kl = b.round(Op::Sub, false, &k, &kh);
    // r = x - kh C1 - kl C1 - kh C2 - ... - kl C4 - k C5, in interval
    // arithmetic; in this order every difference is exact unless it is
    // itself near the size of r (then it is rounded once, outward).
    let mut r = point(x);
    for c in PIO2_PARTS {
        let c = b.f64c(f(c));
        for piece in [&kh, &kl] {
            let p = (b.round(Op::Mul, false, piece, &c), b.round(Op::Mul, true, piece, &c));
            r = sub(b, &r, &p);
        }
    }
    let rest = konst(b, PIO2_REST);
    let kr = mul(b, &point(&k), &rest);
    let r = sub(b, &r, &kr);
    let m = mag(b, &r);
    let ok = within(b, &m, TRIG_R_MAX);
    let s = ops::square_fast(b, &r);
    let sr = sin_small(b, &r, &s, &m);
    let cr = cos_small(b, &s, &m);
    // The quadrant: q = k - 4 rint(k / 4), one of -2, -1, 0, 1, 2 (k mod 4).
    let quarter = b.f64c(0.25);
    let k4 = b.round(Op::Mul, false, &k, &quarter);
    let n4 = b.rint(&k4);
    let four = b.f64c(4.0);
    let m4 = b.round(Op::Mul, false, &n4, &four);
    let q = b.round(Op::Sub, false, &k, &m4);
    let one = b.f64c(1.0);
    let mone = b.f64c(-1.0);
    let q1 = b.cmp(Cmp::Eq, &q, &one);
    let q3 = b.cmp(Cmp::Eq, &q, &mone);
    let qa = b.abs(&q);
    let two = b.f64c(2.0);
    let q2 = b.cmp(Cmp::Eq, &qa, &two);
    let (ns, nc) = (neg(b, &sr), neg(b, &cr));
    // sin x: S, C, -S, -C; cos x: C, -S, -C, S for q = 0, 1, 2, 3.
    let a = sel_iv(b, &q1, &cr, &sr);
    let a = sel_iv(b, &q2, &ns, &a);
    let sin = sel_iv(b, &q3, &nc, &a);
    let c = sel_iv(b, &q1, &ns, &cr);
    let c = sel_iv(b, &q2, &nc, &c);
    let cos = sel_iv(b, &q3, &sr, &c);
    Point { sin, cos, ok, k, r }
}

/// Whether the integers `nl..=nh` hold one congruent to `j` modulo 4: the
/// least at or above `nl` is `nl + ((j - nl) mod 4)`. Every step is exact
/// (integers below 2^52).
fn may_hold<B: Builder>(b: &mut B, nl: &str, nh: &str, j: f64) -> String {
    let jj = b.f64c(j);
    let d = b.round(Op::Sub, false, &jj, nl);
    let quarter = b.f64c(0.25);
    let t = b.round(Op::Mul, false, &d, &quarter);
    let fl = floor(b, &t);
    let four = b.f64c(4.0);
    let f4 = b.round(Op::Mul, false, &fl, &four);
    let rem = b.round(Op::Sub, false, &d, &f4);
    let m = b.round(Op::Add, false, nl, &rem);
    b.cmp(Cmp::Le, &m, nh)
}

/// What sin, cos and tan share: each end's sin and cos (or stand-ins), the
/// integers the operand may reach as `x * 2/pi` runs over it, and whether
/// the operand can be reduced.
struct Trig {
    lo: (Iv, Iv),
    hi: (Iv, Iv),
    /// At most the least integer at or above `xl * 2/pi`, and at least the
    /// greatest at or below `xh * 2/pi`: an end's `x * 2/pi` is `k + r 2/pi`
    /// with `|r 2/pi| < 1`, so the sign of `r` decides it, and an `r`
    /// enclosure holding 0 gives the side that claims more.
    nl: String,
    nh: String,
    /// Both ends finite, within `TRIG_X_MAX`, and each reduced in range.
    ok: String,
}

fn trig<B: Builder>(b: &mut B, x: &Iv) -> Trig {
    let okl = within(b, &x.0, TRIG_X_MAX);
    let okh = within(b, &x.1, TRIG_X_MAX);
    let xl = or_else(b, &okl, &x.0, 0.0);
    let xh = or_else(b, &okh, &x.1, 0.0);
    let pl = sin_cos_point(b, &xl);
    let ph = sin_cos_point(b, &xh);
    let (z, one) = (b.f64c(0.0), b.f64c(1.0));
    let above = b.cmp(Cmp::Gt, &pl.r.0, &z);
    let k1 = b.round(Op::Add, false, &pl.k, &one);
    let nl = b.sel(&above, &k1, &pl.k);
    let below = b.cmp(Cmp::Lt, &ph.r.1, &z);
    let k1 = b.round(Op::Sub, false, &ph.k, &one);
    let nh = b.sel(&below, &k1, &ph.k);
    let a = b.and(&okl, &okh);
    let c = b.and(&pl.ok, &ph.ok);
    let ok = b.and(&a, &c);
    Trig { lo: (pl.sin, pl.cos), hi: (ph.sin, ph.cos), nl, nh, ok }
}

/// The interval of `v` over the operand, from its values at the ends, its
/// peaks (`up`, where it is 1) and dips (`down`, where it is -1).
fn wave<B: Builder>(b: &mut B, x: &Iv, t: &Trig, at_lo: &Iv, at_hi: &Iv, up: f64, down: f64) -> Iv {
    let l = min(b, &at_lo.0, &at_hi.0);
    let h = max(b, &at_lo.1, &at_hi.1);
    let peak = may_hold(b, &t.nl, &t.nh, up);
    let dip = may_hold(b, &t.nl, &t.nh, down);
    let (one, mone) = (b.f64c(1.0), b.f64c(-1.0));
    let h = b.sel(&peak, &one, &h);
    let l = b.sel(&dip, &mone, &l);
    let h = min(b, &h, &one);
    let l = max(b, &l, &mone);
    let l = b.sel(&t.ok, &l, &mone);
    let h = b.sel(&t.ok, &h, &one);
    ops::finish_pub(b, &[&x.0], &l, &h, None)
}

/// sin over the operand: 1 at `x * 2/pi` = 1 (mod 4), -1 at 3 (mod 4).
pub fn sin<B: Builder>(b: &mut B, x: &Iv) -> Iv {
    let t = trig(b, x);
    let (a, c) = (t.lo.0.clone(), t.hi.0.clone());
    wave(b, x, &t, &a, &c, 1.0, 3.0)
}

/// cos over the operand: 1 at `x * 2/pi` = 0 (mod 4), -1 at 2 (mod 4).
pub fn cos<B: Builder>(b: &mut B, x: &Iv) -> Iv {
    let t = trig(b, x);
    let (a, c) = (t.lo.1.clone(), t.hi.1.clone());
    wave(b, x, &t, &a, &c, 0.0, 2.0)
}

/// tan over the operand: increasing between its poles (`x * 2/pi` odd), so
/// `[tan xl, tan xh]` when no pole may lie between; NaI if one may.
pub fn tan<B: Builder>(b: &mut B, x: &Iv) -> Iv {
    let t = trig(b, x);
    let a = ops::div_fast(b, &t.lo.0, &t.lo.1);
    let c = ops::div_fast(b, &t.hi.0, &t.hi.1);
    let z = b.f64c(0.0);
    // A cos enclosure holding 0 (x within rounding of a pole) has no answer.
    let hz = |b: &mut B, v: &Iv| {
        let p = b.cmp(Cmp::Le, &v.0, &z);
        let q = b.cmp(Cmp::Ge, &v.1, &z);
        b.and(&p, &q)
    };
    let zl = hz(b, &t.lo.1);
    let zh = hz(b, &t.hi.1);
    let p1 = may_hold(b, &t.nl, &t.nh, 1.0);
    let p3 = may_hold(b, &t.nl, &t.nh, 3.0);
    let pole = b.or(&p1, &p3);
    let z2 = b.or(&zl, &zh);
    let bad1 = b.or(&pole, &z2);
    let nok = b.not(&t.ok);
    let bad = b.or(&bad1, &nok);
    ops::finish_pub(b, &[&x.0], &a.0, &c.1, Some(&bad))
}

// ───────────────────────────── log ─────────────────────────────

/// log x at a finite point `x > 0`, and a predicate that `|z|` was within the
/// series' range.
fn log_point<B: Builder>(b: &mut B, x: &str) -> (Iv, String) {
    // x = m 2^e exactly: a subnormal is first scaled by 2^54, then powers of
    // two are taken out (each multiplication by one is exact here).
    let tiny = b.f64c(f64::MIN_POSITIVE);
    let subn = b.cmp(Cmp::Lt, x, &tiny);
    let s54 = b.f64c(2f64.powi(54));
    let xs = b.round(Op::Mul, false, x, &s54);
    let mut m = b.sel(&subn, &xs, x);
    let (m54, zero) = (b.f64c(-54.0), b.f64c(0.0));
    let mut e = b.sel(&subn, &m54, &zero);
    for p in [512, 256, 128, 64, 32, 16, 8, 4, 2, 1] {
        let big = b.cmp(Cmp::Ge, &m, &b.f64c(2f64.powi(p)));
        let ms = b.round(Op::Mul, false, &m, &b.f64c(2f64.powi(-p)));
        m = b.sel(&big, &ms, &m);
        let es = b.round(Op::Add, false, &e, &b.f64c(f64::from(p)));
        e = b.sel(&big, &es, &e);
    }
    for p in [512, 256, 128, 64, 32, 16, 8, 4, 2, 1] {
        let small = b.cmp(Cmp::Lt, &m, &b.f64c(2f64.powi(-p)));
        let ms = b.round(Op::Mul, false, &m, &b.f64c(2f64.powi(p)));
        m = b.sel(&small, &ms, &m);
        let es = b.round(Op::Sub, false, &e, &b.f64c(f64::from(p)));
        e = b.sel(&small, &es, &e);
    }
    // Now 1/2 <= m < 2; then 1 <= m < 2; then 1/sqrt 2 <= m <= sqrt 2.
    let one = b.f64c(1.0);
    let below = b.cmp(Cmp::Lt, &m, &one);
    let two = b.f64c(2.0);
    let m2 = b.round(Op::Mul, false, &m, &two);
    m = b.sel(&below, &m2, &m);
    let e1 = b.round(Op::Sub, false, &e, &one);
    e = b.sel(&below, &e1, &e);
    let above = b.cmp(Cmp::Gt, &m, &b.f64c(SQRT2));
    let half = b.f64c(0.5);
    let mh = b.round(Op::Mul, false, &m, &half);
    m = b.sel(&above, &mh, &m);
    let e2 = b.round(Op::Add, false, &e, &one);
    e = b.sel(&above, &e2, &e);
    // z = (m - 1)/(m + 1); log m = 2 (z + z^3/3 + ... + z^23/23) + R, with
    // |R| <= 2 |z|^25 / (25 (1 - z^2)).
    let num = sub(b, &point(&m), &point(&one));
    let den = add(b, &point(&m), &point(&one));
    let z = ops::div_fast(b, &num, &den);
    let w = ops::square_fast(b, &z);
    let coefs: Vec<Iv> = (0..LOG_TERMS).map(|j| coef(b, false, u128::from(2 * j + 1))).collect();
    let p = horner(b, &w, &coefs);
    let y = mul(b, &z, &p);
    let mz = mag(b, &z);
    let ok = within(b, &mz, LOG_Z_MAX);
    let next = 2 * LOG_TERMS + 1;
    let pw = pow_up(b, &mz, next);
    // 2 / (next (1 - 0.172^2)) < 2.07 / next.
    let k = b.f64c(ratio_bounds(207, 100 * u128::from(next)).1);
    let e_r = b.round(Op::Mul, true, &pw, &k);
    let two_y = (b.round(Op::Mul, false, &y.0, &two), b.round(Op::Mul, true, &y.1, &two));
    let two_y = widen(b, &two_y, &e_r);
    // + e ln 2, with e LN2_HI exact.
    let hi = b.f64c(f(LN2_HI));
    let ehi = (b.round(Op::Mul, false, &e, &hi), b.round(Op::Mul, true, &e, &hi));
    let lo = konst(b, LN2_LO);
    let elo = mul(b, &point(&e), &lo);
    let s = add(b, &two_y, &elo);
    (add(b, &ehi, &s), ok)
}

/// log over the operand, increasing: `[log xl, log xh]`; NaI if the operand
/// reaches 0 or below; `+inf` high end for an infinite one.
pub fn log<B: Builder>(b: &mut B, x: &Iv) -> Iv {
    let z = b.f64c(0.0);
    let pos = b.cmp(Cmp::Gt, &x.0, &z);
    let bad = b.not(&pos);
    let fl = within(b, &x.0, f64::MAX);
    let fh = within(b, &x.1, f64::MAX);
    let okl = b.and(&pos, &fl);
    let xl = or_else(b, &okl, &x.0, 1.0);
    let hpos = b.cmp(Cmp::Gt, &x.1, &z);
    let okh = b.and(&hpos, &fh);
    let xh = or_else(b, &okh, &x.1, 1.0);
    let (ll, rl) = log_point(b, &xl);
    let (lh, rh) = log_point(b, &xh);
    let inf = b.f64c(f64::INFINITY);
    let hinf = b.cmp(Cmp::Eq, &x.1, &inf);
    let h = b.sel(&hinf, &inf, &lh.1);
    let r = b.and(&rl, &rh);
    let nr = b.not(&r);
    let bad = b.or(&bad, &nr);
    ops::finish_pub(b, &[&x.0], &ll.0, &h, Some(&bad))
}

// ───────────────────────────── exp ─────────────────────────────

/// exp x at a finite point `EXP_X_MIN <= x <= EXP_X_MAX`, and a predicate
/// that `|r|` was within the series' range.
fn exp_point<B: Builder>(b: &mut B, x: &str) -> (Iv, String) {
    let t = b.round(Op::Mul, false, x, &b.f64c(f(INV_LN2.0)));
    let k = b.rint(&t);
    let hi = b.f64c(f(LN2_HI));
    let khi = (b.round(Op::Mul, false, &k, &hi), b.round(Op::Mul, true, &k, &hi));
    let lo = konst(b, LN2_LO);
    let klo = mul(b, &point(&k), &lo);
    let r1 = sub(b, &point(x), &khi);
    let r = sub(b, &r1, &klo);
    let m = mag(b, &r);
    let ok = within(b, &m, EXP_R_MAX);
    let coefs: Vec<Iv> = (0..EXP_TERMS).map(|j| coef(b, false, factorial(j))).collect();
    let p = horner(b, &r, &coefs);
    // The rest: sum_{j >= 17} |r|^j / j! <= e^|r| |r|^17 / 17! < 1.42 |r|^17 / 17!.
    let pw = pow_up(b, &m, EXP_TERMS);
    let c = b.f64c(ratio_bounds(142, 100 * factorial(EXP_TERMS)).1);
    let e = b.round(Op::Mul, true, &pw, &c);
    let mut y = widen(b, &p, &e);
    // y * 2^k: one multiplication per binary digit of |k| (k <= 1024 and
    // k >= -1075 here), each end rounded its own way, so an overflow or a
    // subnormal result is still enclosed.
    let mut kk = k;
    for p in [512, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1] {
        let pv = b.f64c(f64::from(p));
        let up = b.cmp(Cmp::Ge, &kk, &pv);
        let sc = b.f64c(2f64.powi(p));
        let yl = b.round(Op::Mul, false, &y.0, &sc);
        let yh = b.round(Op::Mul, true, &y.1, &sc);
        y = (b.sel(&up, &yl, &y.0), b.sel(&up, &yh, &y.1));
        let k1 = b.round(Op::Sub, false, &kk, &pv);
        kk = b.sel(&up, &k1, &kk);
        let npv = b.f64c(-f64::from(p));
        let down = b.cmp(Cmp::Le, &kk, &npv);
        let sc = b.f64c(2f64.powi(-p));
        let yl = b.round(Op::Mul, false, &y.0, &sc);
        let yh = b.round(Op::Mul, true, &y.1, &sc);
        y = (b.sel(&down, &yl, &y.0), b.sel(&down, &yh, &y.1));
        let k2 = b.round(Op::Add, false, &kk, &pv);
        kk = b.sel(&down, &k2, &kk);
    }
    (y, ok)
}

/// exp at one end: `[MAX, +inf]` above `EXP_X_MAX`, `[0, 2^-1074]` below
/// `EXP_X_MIN`, `[0, 0]` at -inf, `[+inf, +inf]` at +inf (for a high end).
fn exp_end<B: Builder>(b: &mut B, x: &str) -> (Iv, String) {
    let (xmax, xmin) = (b.f64c(EXP_X_MAX), b.f64c(EXP_X_MIN));
    let over = b.cmp(Cmp::Gt, x, &xmax);
    let under = b.cmp(Cmp::Lt, x, &xmin);
    let either = b.or(&over, &under);
    let inside = b.not(&either);
    let ord = b.ordered(x, x);
    let usable = b.and(&inside, &ord);
    let xc = or_else(b, &usable, x, 0.0);
    let (y, ok) = exp_point(b, &xc);
    let (mx, inf, z, tiny) = (b.f64c(f64::MAX), b.f64c(f64::INFINITY), b.f64c(0.0), b.f64c(f64::from_bits(1)));
    let l = b.sel(&over, &mx, &y.0);
    let h = b.sel(&over, &inf, &y.1);
    let l = b.sel(&under, &z, &l);
    let h = b.sel(&under, &tiny, &h);
    // +inf is "over"; -inf is "under", whose high end 2^-1074 holds exp of
    // any real below EXP_X_MIN (a low end of -inf only needs l = 0).
    let ok = b.or(&ok, &either);
    ((l, h), ok)
}

/// exp over the operand, increasing: `[exp xl, exp xh]`.
pub fn exp<B: Builder>(b: &mut B, x: &Iv) -> Iv {
    let (el, rl) = exp_end(b, &x.0);
    let (eh, rh) = exp_end(b, &x.1);
    let z = b.f64c(0.0);
    let l = max(b, &el.0, &z);
    let r = b.and(&rl, &rh);
    let bad = b.not(&r);
    ops::finish_pub(b, &[&x.0], &l, &eh.1, Some(&bad))
}

/// `pi()`: the F64s just below and just above pi.
pub fn pi<B: Builder>(b: &mut B) -> Iv {
    konst(b, PI)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `lo <= num/den <= hi`, `hi` the next F64 above `lo` or equal to it, by
    /// exact integer arithmetic: `v = m 2^e` against `num/den`.
    fn check(num: u128, den: u128) {
        let (lo, hi) = ratio_bounds(num, den);
        let below = |v: f64| {
            // v <= num/den  <=>  m den <= num 2^-e  (e < 0 here).
            let (m, e) = parts(v);
            assert!(e < 0);
            m * den <= num << (-e)
        };
        let above = |v: f64| {
            let (m, e) = parts(v);
            m * den >= num << (-e)
        };
        assert!(below(lo), "{num}/{den}: lo {lo:e} above");
        assert!(above(hi), "{num}/{den}: hi {hi:e} below");
        assert!(hi == lo || hi == f64::from_bits(lo.to_bits() + 1), "{num}/{den}: not adjacent");
        if hi == lo {
            assert!(below(hi) && above(lo));
        }
    }

    /// `v = m 2^e` with `m` the 53-bit significand.
    fn parts(v: f64) -> (u128, i32) {
        let bits = v.to_bits();
        let exp = ((bits >> 52) & 0x7FF) as i32;
        let frac = u128::from(bits & ((1 << 52) - 1));
        (frac | (1 << 52), exp - 1075)
    }

    #[test]
    fn every_series_constant_brackets_its_rational() {
        for n in 0..=23u32 {
            check(1, factorial(n));
        }
        for j in 0..30u128 {
            check(1, 2 * j + 1);
        }
        check(207, 100 * 25);
        check(142, 100 * factorial(17));
        check(1, 4);
        check(1, 3);
    }
}
