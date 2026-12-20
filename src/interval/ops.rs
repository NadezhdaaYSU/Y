//! The interval operations, written once for both backends that lower them.
//!
//! Each backend implements [`Builder`] with its own instructions: the LLVM
//! backend with AVX-512 rounding intrinsics inside helper functions
//! (`llvm_emitter/interval.rs`), the PTX backend with `add.rm.f64` and the
//! like in the kernel's own registers (`ptx_emitter/interval.rs`). The rules
//! are `crate::interval`'s; `tests/interval_oracle.py` checks every result
//! against exact rationals, independently of this file.
//!
//! An interval is a pair of value names `(lo, hi)`. Predicates are the
//! backend's boolean values; every comparison here is ordered (false when an
//! operand is NaN) except [`Cmp::Uno`].
use super::{NAI_BITS, TRI_FALSE, TRI_TRUE, TRI_UNKNOWN};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    /// Either operand is NaN.
    Uno,
}

pub trait Builder {
    /// `a op b` rounded down (`up` false) or up.
    fn round(&mut self, op: Op, up: bool, a: &str, b: &str) -> String;
    /// `sqrt(a)` rounded down or up.
    fn sqrt(&mut self, up: bool, a: &str) -> String;
    fn cmp(&mut self, c: Cmp, a: &str, b: &str) -> String;
    /// `p ? a : b` on F64 values.
    fn sel(&mut self, p: &str, a: &str, b: &str) -> String;
    /// `p ? a : b` on Tribool values.
    fn sel_tri(&mut self, p: &str, a: &str, b: &str) -> String;
    fn and(&mut self, a: &str, b: &str) -> String;
    fn or(&mut self, a: &str, b: &str) -> String;
    fn not(&mut self, a: &str) -> String;
    fn neg(&mut self, a: &str) -> String;
    fn abs(&mut self, a: &str) -> String;
    /// `a + b` rounded to nearest (for `mid` only).
    fn add_rn(&mut self, a: &str, b: &str) -> String;
    /// `a / 2` rounded to nearest (for `mid` only).
    fn half_rn(&mut self, a: &str) -> String;
    /// The integer nearest `a`, ties to even: exact, no rounding mode
    /// involved (`interval::elementary` reduces arguments with it).
    fn rint(&mut self, a: &str) -> String;
    /// An F64 constant as an operand.
    fn f64c(&self, v: f64) -> String;
    /// A Tribool constant as an operand.
    fn tric(&self, v: u32) -> String;

    // The tests of the fast paths, each with a default from the operations
    // above. A backend may compute them another way with the same result
    // (the PTX backend uses integer instructions on the bits, which do not
    // take the GPU's slow F64 unit).

    /// `x` is neither infinite nor NaN.
    fn finite(&mut self, x: &str) -> String {
        let a = self.abs(x);
        let i = self.f64c(f64::INFINITY);
        self.cmp(Cmp::Lt, &a, &i)
    }
    /// `x >= 0`, for an `x` that is not NaN and not -0 (a stored end).
    fn nonneg(&mut self, x: &str) -> String {
        let z = self.f64c(0.0);
        self.cmp(Cmp::Ge, x, &z)
    }
    /// `x <= 0`, for an `x` that is not NaN.
    fn nonpos(&mut self, x: &str) -> String {
        let z = self.f64c(0.0);
        self.cmp(Cmp::Le, x, &z)
    }
    /// Neither `l` nor `h` is NaN.
    fn ordered(&mut self, l: &str, h: &str) -> String {
        let u = self.cmp(Cmp::Uno, l, h);
        self.not(&u)
    }
    /// +0 for either zero, `x` otherwise.
    fn fix(&mut self, x: &str) -> String {
        let z = self.f64c(0.0);
        let c = self.cmp(Cmp::Eq, x, &z);
        self.sel(&c, &z, x)
    }
}

pub type Iv = (String, String);

fn inf<B: Builder>(b: &B) -> String {
    b.f64c(f64::INFINITY)
}
fn ninf<B: Builder>(b: &B) -> String {
    b.f64c(f64::NEG_INFINITY)
}
fn nan<B: Builder>(b: &B) -> String {
    b.f64c(f64::from_bits(NAI_BITS))
}
fn zero<B: Builder>(b: &B) -> String {
    b.f64c(0.0)
}

fn min<B: Builder>(b: &mut B, x: &str, y: &str) -> String {
    let c = b.cmp(Cmp::Lt, x, y);
    b.sel(&c, x, y)
}
fn max<B: Builder>(b: &mut B, x: &str, y: &str) -> String {
    let c = b.cmp(Cmp::Gt, x, y);
    b.sel(&c, x, y)
}
fn fix<B: Builder>(b: &mut B, x: &str) -> String {
    b.fix(x)
}
fn is_nai<B: Builder>(b: &mut B, lo: &str) -> String {
    b.cmp(Cmp::Uno, lo, lo)
}
fn is_empty<B: Builder>(b: &mut B, lo: &str) -> String {
    let i = inf(b);
    b.cmp(Cmp::Eq, lo, &i)
}

/// The result of an operation on the operands whose low ends are `los`:
/// NaI if one is NaI; else the empty set if one is empty; else NaI if `bad`;
/// else `[l, h]` with zero ends made +0.
fn finish<B: Builder>(b: &mut B, los: &[&str], l: &str, h: &str, bad: Option<&str>) -> Iv {
    let mut nai: Option<String> = None;
    let mut emp: Option<String> = None;
    for lo in los {
        let n = is_nai(b, lo);
        nai = Some(match nai {
            Some(p) => b.or(&p, &n),
            None => n,
        });
        let e = is_empty(b, lo);
        emp = Some(match emp {
            Some(p) => b.or(&p, &e),
            None => e,
        });
    }
    let (mut l, mut h) = (fix(b, l), fix(b, h));
    let (nanv, infv, ninfv) = (nan(b), inf(b), ninf(b));
    if let Some(p) = bad {
        l = b.sel(p, &nanv, &l);
        h = b.sel(p, &nanv, &h);
    }
    if let Some(e) = emp {
        l = b.sel(&e, &infv, &l);
        h = b.sel(&e, &ninfv, &h);
    }
    if let Some(n) = nai {
        l = b.sel(&n, &nanv, &l);
        h = b.sel(&n, &nanv, &h);
    }
    (l, h)
}

/// [`finish`] for `interval::elementary`.
pub fn finish_pub<B: Builder>(b: &mut B, los: &[&str], l: &str, h: &str, bad: Option<&str>) -> Iv {
    finish(b, los, l, h, bad)
}

/// `interval(a, b)`: NaI unless `a <= b`, `a < +inf` and `b > -inf`.
/// `[a, h]` is an interval exactly when `h - a` rounded up is at least 0
/// (one comparison, where `a <= h`, `a < +inf` and `h > -inf` are three):
/// with no NaN and no infinity the difference has the sign of the real one
/// (a difference below the least normal F64 is exact, FTZ being off, so a
/// negative one does not round up to 0) and is +0 only for `a = h`; an
/// infinite end gives +inf for `a = -inf` or `h = +inf` alone, else -inf or
/// NaN; a NaN end gives NaN.
pub fn make<B: Builder>(b: &mut B, a: &str, h: &str) -> Iv {
    let d = b.round(Op::Sub, true, h, a);
    let z = zero(b);
    let ok = b.cmp(Cmp::Ge, &d, &z);
    let (fa, fh) = (fix(b, a), fix(b, h));
    let nanv = nan(b);
    (b.sel(&ok, &fa, &nanv), b.sel(&ok, &fh, &nanv))
}

pub fn add<B: Builder>(b: &mut B, x: &Iv, y: &Iv) -> Iv {
    let l = b.round(Op::Add, false, &x.0, &y.0);
    let h = b.round(Op::Add, true, &x.1, &y.1);
    finish(b, &[&x.0, &y.0], &l, &h, None)
}

pub fn sub<B: Builder>(b: &mut B, x: &Iv, y: &Iv) -> Iv {
    let l = b.round(Op::Sub, false, &x.0, &y.1);
    let h = b.round(Op::Sub, true, &x.1, &y.0);
    finish(b, &[&x.0, &y.0], &l, &h, None)
}

pub fn neg<B: Builder>(b: &mut B, x: &Iv) -> Iv {
    let l = b.neg(&x.1);
    let h = b.neg(&x.0);
    finish(b, &[&x.0], &l, &h, None)
}

/// The least of the four end products rounded down, the greatest rounded
/// up; a NaN product (only 0 times an infinity, the operands holding no NaN
/// when the result is used) counts as 0.
pub fn mul<B: Builder>(b: &mut B, x: &Iv, y: &Iv) -> Iv {
    let z = zero(b);
    let mut down = Vec::new();
    let mut up = Vec::new();
    for (p, q) in [(&x.0, &y.0), (&x.0, &y.1), (&x.1, &y.0), (&x.1, &y.1)] {
        for (up_dir, out) in [(false, &mut down), (true, &mut up)] {
            let r = b.round(Op::Mul, up_dir, p, q);
            let u = b.cmp(Cmp::Uno, &r, &r);
            out.push(b.sel(&u, &z, &r));
        }
    }
    let m1 = min(b, &down[0], &down[1]);
    let m2 = min(b, &down[2], &down[3]);
    let l = min(b, &m1, &m2);
    let n1 = max(b, &up[0], &up[1]);
    let n2 = max(b, &up[2], &up[3]);
    let h = max(b, &n1, &n2);
    finish(b, &[&x.0, &y.0], &l, &h, None)
}

/// NaI for a divisor holding 0; for a divisor below 0, `(-x) / (-y)`.
pub fn div<B: Builder>(b: &mut B, x: &Iv, y: &Iv) -> Iv {
    let z = zero(b);
    let negd = b.cmp(Cmp::Lt, &y.1, &z);
    let (nxl, nxh, nyl, nyh) = (b.neg(&x.1), b.neg(&x.0), b.neg(&y.1), b.neg(&y.0));
    let al = b.sel(&negd, &nxl, &x.0);
    let ah = b.sel(&negd, &nxh, &x.1);
    let bl = b.sel(&negd, &nyl, &y.0);
    let bh = b.sel(&negd, &nyh, &y.1);
    let cl = b.cmp(Cmp::Ge, &al, &z);
    let dl = b.sel(&cl, &bh, &bl);
    let l = b.round(Op::Div, false, &al, &dl);
    let ch = b.cmp(Cmp::Ge, &ah, &z);
    let dh = b.sel(&ch, &bl, &bh);
    let h = b.round(Op::Div, true, &ah, &dh);
    let z1 = b.cmp(Cmp::Le, &y.0, &z);
    let z2 = b.cmp(Cmp::Ge, &y.1, &z);
    let holds_zero = b.and(&z1, &z2);
    finish(b, &[&x.0, &y.0], &l, &h, Some(&holds_zero))
}

/// NaI if the interval reaches below 0.
pub fn sqrt<B: Builder>(b: &mut B, x: &Iv) -> Iv {
    let z = zero(b);
    let below = b.cmp(Cmp::Lt, &x.0, &z);
    let l = b.sqrt(false, &x.0);
    let h = b.sqrt(true, &x.1);
    finish(b, &[&x.0], &l, &h, Some(&below))
}

/// `abs` (`square` false) or `square` (true), by the signs of the ends.
pub fn abs_or_square<B: Builder>(b: &mut B, x: &Iv, square: bool) -> Iv {
    let z = zero(b);
    let pos = b.cmp(Cmp::Ge, &x.0, &z);
    let negv = b.cmp(Cmp::Le, &x.1, &z);
    let nxl = b.neg(&x.1);
    let nxh = b.neg(&x.0);
    let m = max(b, &nxh, &x.1);
    let (l, h) = if square {
        let a = b.sel(&negv, &x.1, &z);
        let al = b.sel(&pos, &x.0, &a);
        let c = b.sel(&negv, &x.0, &m);
        let ah = b.sel(&pos, &x.1, &c);
        (b.round(Op::Mul, false, &al, &al), b.round(Op::Mul, true, &ah, &ah))
    } else {
        let a = b.sel(&negv, &nxl, &z);
        let c = b.sel(&negv, &nxh, &m);
        (b.sel(&pos, &x.0, &a), b.sel(&pos, &x.1, &c))
    };
    finish(b, &[&x.0], &l, &h, None)
}

/// `min` and `max` end by end.
pub fn min_max<B: Builder>(b: &mut B, x: &Iv, y: &Iv, is_max: bool) -> Iv {
    let (l, h) = if is_max {
        (max(b, &x.0, &y.0), max(b, &x.1, &y.1))
    } else {
        (min(b, &x.0, &y.0), min(b, &x.1, &y.1))
    };
    finish(b, &[&x.0, &y.0], &l, &h, None)
}

/// NaI if either is NaI, else `[l, h]` with zero ends made +0.
fn nai_or<B: Builder>(b: &mut B, x: &Iv, y: &Iv, l: &str, h: &str) -> Iv {
    let nx = is_nai(b, &x.0);
    let ny = is_nai(b, &y.0);
    let n = b.or(&nx, &ny);
    let (l, h) = (fix(b, l), fix(b, h));
    let nanv = nan(b);
    (b.sel(&n, &nanv, &l), b.sel(&n, &nanv, &h))
}

/// The empty set's ends, `[+inf, -inf]`, make it `hull`'s identity.
pub fn hull<B: Builder>(b: &mut B, x: &Iv, y: &Iv) -> Iv {
    let l = min(b, &x.0, &y.0);
    let h = max(b, &x.1, &y.1);
    nai_or(b, x, y, &l, &h)
}

/// The empty set if the ends cross.
pub fn intersect<B: Builder>(b: &mut B, x: &Iv, y: &Iv) -> Iv {
    let l = max(b, &x.0, &y.0);
    let h = min(b, &x.1, &y.1);
    let apart = b.cmp(Cmp::Gt, &l, &h);
    let (i, ni) = (inf(b), ninf(b));
    let l = b.sel(&apart, &i, &l);
    let h = b.sel(&apart, &ni, &h);
    nai_or(b, x, y, &l, &h)
}

/// `ru(hi - lo)`; NaN for NaI and the empty set.
pub fn width<B: Builder>(b: &mut B, x: &Iv) -> String {
    let n = is_nai(b, &x.0);
    let e = is_empty(b, &x.0);
    let bad = b.or(&n, &e);
    let w = b.round(Op::Sub, true, &x.1, &x.0);
    let nanv = nan(b);
    b.sel(&bad, &nanv, &w)
}

/// `(lo + hi) / 2` rounded to nearest, `lo / 2 + hi / 2` if `lo + hi`
/// overflows; 0 for `[-inf, +inf]`, -MAX or +MAX for one infinite end; NaN
/// for NaI and the empty set.
pub fn mid<B: Builder>(b: &mut B, x: &Iv) -> String {
    let n = is_nai(b, &x.0);
    let e = is_empty(b, &x.0);
    let bad = b.or(&n, &e);
    let (i, ni) = (inf(b), ninf(b));
    let linf = b.cmp(Cmp::Eq, &x.0, &ni);
    let hinf = b.cmp(Cmp::Eq, &x.1, &i);
    let s = b.add_rn(&x.0, &x.1);
    let sl = b.cmp(Cmp::Lt, &s, &i);
    let sg = b.cmp(Cmp::Gt, &s, &ni);
    let finite = b.and(&sl, &sg);
    let m1 = b.half_rn(&s);
    let hl = b.half_rn(&x.0);
    let hh = b.half_rn(&x.1);
    let m2 = b.add_rn(&hl, &hh);
    let m = b.sel(&finite, &m1, &m2);
    let (mx, nmx) = (b.f64c(f64::MAX), b.f64c(-f64::MAX));
    let a = b.sel(&hinf, &mx, &m);
    let c = b.sel(&linf, &nmx, &a);
    let both = b.and(&linf, &hinf);
    let z = zero(b);
    let d = b.sel(&both, &z, &c);
    let nanv = nan(b);
    b.sel(&bad, &nanv, &d)
}

/// True if `t`, false if `f`, unknown otherwise or if `bad`.
fn tri<B: Builder>(b: &mut B, t: &str, f: &str, bad: &str) -> String {
    let (tt, ff, uu) = (b.tric(TRI_TRUE), b.tric(TRI_FALSE), b.tric(TRI_UNKNOWN));
    let a = b.sel_tri(f, &ff, &uu);
    let c = b.sel_tri(t, &tt, &a);
    b.sel_tri(bad, &uu, &c)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rel {
    Lt,
    Le,
    Eq,
    Ne,
}

/// `x < y`, `x <= y`, `x == y`, `x != y` between unknown reals of `x` and
/// `y` (`x > y` is `y < x`): unknown for NaI and the empty set.
pub fn compare<B: Builder>(b: &mut B, x: &Iv, y: &Iv, rel: Rel) -> String {
    let nx = is_nai(b, &x.0);
    let ny = is_nai(b, &y.0);
    let ex = is_empty(b, &x.0);
    let ey = is_empty(b, &y.0);
    let b1 = b.or(&nx, &ny);
    let b2 = b.or(&ex, &ey);
    let bad = b.or(&b1, &b2);
    match rel {
        Rel::Lt => {
            let t = b.cmp(Cmp::Lt, &x.1, &y.0);
            let f = b.cmp(Cmp::Ge, &x.0, &y.1);
            tri(b, &t, &f, &bad)
        }
        Rel::Le => {
            let t = b.cmp(Cmp::Le, &x.1, &y.0);
            let f = b.cmp(Cmp::Gt, &x.0, &y.1);
            tri(b, &t, &f, &bad)
        }
        Rel::Eq | Rel::Ne => {
            let a = b.cmp(Cmp::Eq, &x.0, &x.1);
            let c = b.cmp(Cmp::Eq, &x.1, &y.0);
            let d = b.cmp(Cmp::Eq, &y.0, &y.1);
            let ac = b.and(&a, &c);
            let same = b.and(&ac, &d);
            let d1 = b.cmp(Cmp::Lt, &x.1, &y.0);
            let d2 = b.cmp(Cmp::Lt, &y.1, &x.0);
            let apart = b.or(&d1, &d2);
            if rel == Rel::Eq {
                tri(b, &same, &apart, &bad)
            } else {
                tri(b, &apart, &same, &bad)
            }
        }
    }
}

/// `contains(x, v)`, with `[l, h]` the value's ends: `l == h == v` for an
/// F64, a literal's ends rounded outward. Unknown for NaI or a NaN; false for
/// an infinite value and for the empty set.
pub fn contains<B: Builder>(b: &mut B, x: &Iv, l: &str, h: &str) -> String {
    let n = is_nai(b, &x.0);
    let u = b.cmp(Cmp::Uno, l, l);
    let bad = b.or(&n, &u);
    let point = b.cmp(Cmp::Eq, l, h);
    let a = b.abs(l);
    let i = inf(b);
    let isinf = b.cmp(Cmp::Eq, &a, &i);
    let infinite = b.and(&point, &isinf);
    let i1 = b.cmp(Cmp::Le, &x.0, l);
    let i2 = b.cmp(Cmp::Le, h, &x.1);
    let i3 = b.and(&i1, &i2);
    let finite = b.not(&infinite);
    let inside = b.and(&i3, &finite);
    let outside = b.not(&inside);
    tri(b, &inside, &outside, &bad)
}

/// `subset(x, y)`: the empty set's ends make it a subset of anything.
pub fn subset<B: Builder>(b: &mut B, x: &Iv, y: &Iv) -> String {
    let nx = is_nai(b, &x.0);
    let ny = is_nai(b, &y.0);
    let bad = b.or(&nx, &ny);
    let i1 = b.cmp(Cmp::Le, &y.0, &x.0);
    let i2 = b.cmp(Cmp::Le, &x.1, &y.1);
    let inside = b.and(&i1, &i2);
    let outside = b.not(&inside);
    tri(b, &inside, &outside, &bad)
}

/// `pow(x, n)` once the four powerings are done: `rdl`, `rul` are `|xl|^n`
/// rounded down and up, `rdh`, `ruh` the same for `|xh|`, and `n_odd`,
/// `n_zero`, `n_neg` describe `n`.
#[allow(clippy::too_many_arguments)]
pub fn pow_finish<B: Builder>(
    b: &mut B,
    x: &Iv,
    rdl: &str,
    rul: &str,
    rdh: &str,
    ruh: &str,
    n_odd: &str,
    n_zero: &str,
    n_neg: &str,
) -> Iv {
    let z = zero(b);
    let pos = b.cmp(Cmp::Ge, &x.0, &z);
    let negv = b.cmp(Cmp::Le, &x.1, &z);
    let nul = b.neg(rul);
    let ndh = b.neg(rdh);
    // Both ends <= 0: odd [-up|xl|, -down|xh|], even [down|xh|, up|xl|].
    let ngl = b.sel(n_odd, &nul, rdh);
    let ngh = b.sel(n_odd, &ndh, rul);
    // Straddling 0: odd [-up|xl|, up xh], even [0, max(up|xl|, up|xh|)].
    let m = max(b, rul, ruh);
    let stl = b.sel(n_odd, &nul, &z);
    let sth = b.sel(n_odd, ruh, &m);
    let l1 = b.sel(&negv, &ngl, &stl);
    let h1 = b.sel(&negv, &ngh, &sth);
    let l2 = b.sel(&pos, rdl, &l1);
    let h2 = b.sel(&pos, ruh, &h1);
    let one = b.f64c(1.0);
    let l3 = b.sel(n_zero, &one, &l2);
    let h3 = b.sel(n_zero, &one, &h2);
    finish(b, &[&x.0], &l3, &h3, Some(n_neg))
}

// ───────────────────────────── the fast paths ─────────────────────────────
//
// Most operands are ordinary intervals, for which the checks of `finish`
// change nothing but the sign of a zero end. So each backend computes an
// operation's `_fast` result where a test holds, and the full operation
// above elsewhere; wherever the test holds the two give the same bits
// (`tests/interval.rs` checks every case of every backend against the exact
// oracle; its cases reach both paths of every operation). A test may fail
// on operands where the fast result would have been right: that only costs
// time. Each backend picks the tests that are cheap for it:
//
// * the LLVM backend, one floating-point comparison per operation (several
//   tests joined by `and` became flag and mask moves that tied each loop
//   pass to the one before): for `+`, `-`, `-x` and `sqrt`, no NaN in the
//   fast result ([`Builder::ordered`]: a NaI operand gives a NaN, and the
//   empty set either a NaN or exactly `[+inf, -inf]`, the empty set); for
//   `*`, finite ends ([`mul_finite_ok`]) and all four products
//   ([`mul_fast_products`]); for `/`, [`div_finite_ok`]; for `square`,
//   [`valid`];
// * the PTX backend, integer tests on the bits (the GPU's F64 unit is many
//   times slower than its integer one): finite ends ([`fast_ok`],
//   [`div_fast_ok`], [`sqrt_fast_ok`]), and `*` by the signs of the ends
//   ([`mul_fast_signs`]), which rounds four products where all four ends
//   take eight.
//
// Stored ends are never -0, which the sign tests below rely on.

/// A value that is NaN unless every end in `ends` is finite, to fold several
/// tests into one comparison: `s`, the sum of the ends rounded up, is +inf,
/// -inf or NaN if an end is infinite or NaN, and `s - s` is NaN exactly when
/// `s` is, else +0. A sum of finite ends can overflow to +inf: the value is
/// then NaN and the full operation runs, which is only slower.
pub fn finite_or_nan<B: Builder>(b: &mut B, ends: &[&str]) -> String {
    let mut s = ends[0].to_string();
    for e in &ends[1..] {
        s = b.round(Op::Add, true, &s, e);
    }
    b.round(Op::Sub, true, &s, &s)
}

/// `x * y`'s test as one comparison: every end finite. Then both operands
/// are ordinary intervals and no product is 0 times an infinity.
pub fn mul_finite_ok<B: Builder>(b: &mut B, x: &Iv, y: &Iv) -> String {
    let t = finite_or_nan(b, &[&x.0, &x.1, &y.0, &y.1]);
    b.ordered(&t, &t)
}

/// `x / y`'s test as one comparison: `y.0 * y.1` rounded down is above 0
/// (both ends of the divisor nonzero and of one sign; an underflow to 0
/// fails the test) and every end finite: `t` is +0 or NaN, and adding it
/// keeps the product or makes it NaN.
pub fn div_finite_ok<B: Builder>(b: &mut B, x: &Iv, y: &Iv) -> String {
    let t = finite_or_nan(b, &[&x.0, &x.1, &y.0, &y.1]);
    let g = b.round(Op::Mul, false, &y.0, &y.1);
    let u = b.round(Op::Add, true, &g, &t);
    let z = zero(b);
    b.cmp(Cmp::Gt, &u, &z)
}

/// `lo <= hi`: not NaI and not the empty set. [`square_fast`] needs no more:
/// its products are of an end with itself or of 0 with 0, never 0 times an
/// infinity.
pub fn valid<B: Builder>(b: &mut B, x: &Iv) -> String {
    b.cmp(Cmp::Le, &x.0, &x.1)
}

/// Every end in `ends` is finite.
pub fn fast_ok<B: Builder>(b: &mut B, ends: &[&str]) -> String {
    let mut ok: Option<String> = None;
    for e in ends {
        let f = b.finite(e);
        ok = Some(match ok {
            Some(p) => b.and(&p, &f),
            None => f,
        });
    }
    ok.expect("at least one end")
}

/// `x / y`'s test: finite ends and a divisor that does not hold 0.
pub fn div_fast_ok<B: Builder>(b: &mut B, x: &Iv, y: &Iv) -> String {
    let f = fast_ok(b, &[&x.0, &x.1, &y.0, &y.1]);
    let z1 = b.nonpos(&y.0);
    let z2 = b.nonneg(&y.1);
    let holds = b.and(&z1, &z2);
    let apart = b.not(&holds);
    b.and(&f, &apart)
}

/// `sqrt(x)`'s test: finite ends and a low end at least 0.
pub fn sqrt_fast_ok<B: Builder>(b: &mut B, x: &Iv) -> String {
    let f = fast_ok(b, &[&x.0, &x.1]);
    let p = b.nonneg(&x.0);
    b.and(&f, &p)
}

/// A sum rounded up is -0 only for -0 + -0, and no stored end is -0; a sum
/// rounded down is -0 when it is exactly 0.
pub fn add_fast<B: Builder>(b: &mut B, x: &Iv, y: &Iv) -> Iv {
    let l = b.round(Op::Add, false, &x.0, &y.0);
    let h = b.round(Op::Add, true, &x.1, &y.1);
    (b.fix(&l), h)
}

pub fn sub_fast<B: Builder>(b: &mut B, x: &Iv, y: &Iv) -> Iv {
    let l = b.round(Op::Sub, false, &x.0, &y.1);
    let h = b.round(Op::Sub, true, &x.1, &y.0);
    (b.fix(&l), h)
}

pub fn neg_fast<B: Builder>(b: &mut B, x: &Iv) -> Iv {
    let l = b.neg(&x.1);
    let h = b.neg(&x.0);
    (b.fix(&l), b.fix(&h))
}

/// `x * y` for finite ends, by their signs: `x = [a, b]` is P if `a >= 0`,
/// else N if `b <= 0`, else M (`a < 0 < b`); likewise `y = [c, d]`. Each
/// sign case has one end product that is least and one that is greatest,
/// except M times M (`min(a d, b c)`, `max(a c, b d)`), so two products are
/// rounded down and two up, the second pair repeating the first outside M
/// times M. Rounding is monotone, so the least product rounded down is the
/// least of the four rounded down: the bits of `mul`.
pub fn mul_fast_signs<B: Builder>(b: &mut B, x: &Iv, y: &Iv) -> Iv {
    let (xa, xb, yc, yd) = (&x.0, &x.1, &y.0, &y.1);
    let xp = b.nonneg(xa);
    let xn0 = b.nonpos(xb);
    let yp = b.nonneg(yc);
    let yn0 = b.nonpos(yd);
    let nxp = b.not(&xp);
    let nyp = b.not(&yp);
    let xm = {
        let t = b.not(&xn0);
        b.and(&nxp, &t)
    };
    let yn = b.and(&nyp, &yn0);
    let ym = {
        let t = b.not(&yn0);
        b.and(&nyp, &t)
    };
    let mm = b.and(&xm, &ym);
    // Low end: (a, c) PP; (b, c) PN, PM, MN; (b, d) NN; (a, d) NP, NM, MP,
    // and MM with (b, c).
    let l1b = {
        let u = b.and(&xp, &nyp);
        let v = b.and(&nxp, &yn);
        b.or(&u, &v)
    };
    let l2c = {
        let v = b.and(&xm, &yn);
        b.or(&xp, &v)
    };
    let l1 = b.sel(&l1b, xb, xa);
    let l2 = b.sel(&l2c, yc, yd);
    let l3 = b.sel(&mm, xb, &l1);
    let l4 = b.sel(&mm, yc, &l2);
    // High end: (b, d) PP, PM, MP; (a, d) PN; (b, c) NP; (a, c) NN, NM, MN,
    // and MM with (b, d).
    let h1b = {
        let nyn = b.not(&yn);
        let u = b.and(&xp, &nyn);
        let v = b.and(&nxp, &yp);
        b.or(&u, &v)
    };
    let h2d = {
        let v = b.and(&xm, &yp);
        b.or(&xp, &v)
    };
    let h1 = b.sel(&h1b, xb, xa);
    let h2 = b.sel(&h2d, yd, yc);
    let h3 = b.sel(&mm, xb, &h1);
    let h4 = b.sel(&mm, yd, &h2);
    let p1 = b.round(Op::Mul, false, &l1, &l2);
    let p2 = b.round(Op::Mul, false, &l3, &l4);
    let q1 = b.round(Op::Mul, true, &h1, &h2);
    let q2 = b.round(Op::Mul, true, &h3, &h4);
    let l = min(b, &p1, &p2);
    let h = max(b, &q1, &q2);
    (b.fix(&l), b.fix(&h))
}

/// `x * y` for finite ends from all four end products, each rounded down
/// and up: `mul`'s products, least and greatest, without its checks.
pub fn mul_fast_products<B: Builder>(b: &mut B, x: &Iv, y: &Iv) -> Iv {
    let mut down = Vec::new();
    let mut up = Vec::new();
    for (p, q) in [(&x.0, &y.0), (&x.0, &y.1), (&x.1, &y.0), (&x.1, &y.1)] {
        down.push(b.round(Op::Mul, false, p, q));
        up.push(b.round(Op::Mul, true, p, q));
    }
    let m1 = min(b, &down[0], &down[1]);
    let m2 = min(b, &down[2], &down[3]);
    let l = min(b, &m1, &m2);
    let n1 = max(b, &up[0], &up[1]);
    let n2 = max(b, &up[2], &up[3]);
    let h = max(b, &n1, &n2);
    (b.fix(&l), b.fix(&h))
}

/// `div` without `finish`. `y.1 < 0` is `!nonneg(y.1)` here: the divisor
/// does not hold 0, so `y.1` is not 0. `al` or `ah` can be -0 (the negation
/// of a +0 end), for which the two tests may differ; either divisor then
/// gives a zero quotient, made +0.
pub fn div_fast<B: Builder>(b: &mut B, x: &Iv, y: &Iv) -> Iv {
    let pd = b.nonneg(&y.1);
    let negd = b.not(&pd);
    let (nxl, nxh, nyl, nyh) = (b.neg(&x.1), b.neg(&x.0), b.neg(&y.1), b.neg(&y.0));
    let al = b.sel(&negd, &nxl, &x.0);
    let ah = b.sel(&negd, &nxh, &x.1);
    let bl = b.sel(&negd, &nyl, &y.0);
    let bh = b.sel(&negd, &nyh, &y.1);
    let cl = b.nonneg(&al);
    let dl = b.sel(&cl, &bh, &bl);
    let l = b.round(Op::Div, false, &al, &dl);
    let ch = b.nonneg(&ah);
    let dh = b.sel(&ch, &bl, &bh);
    let h = b.round(Op::Div, true, &ah, &dh);
    (b.fix(&l), b.fix(&h))
}

/// The square root of a stored end is never -0.
pub fn sqrt_fast<B: Builder>(b: &mut B, x: &Iv) -> Iv {
    (b.sqrt(false, &x.0), b.sqrt(true, &x.1))
}

/// Both ends are products of a number with itself, so neither is -0.
pub fn square_fast<B: Builder>(b: &mut B, x: &Iv) -> Iv {
    let z = zero(b);
    let pos = b.nonneg(&x.0);
    let negv = b.nonpos(&x.1);
    let nxh = b.neg(&x.0);
    let m = max(b, &nxh, &x.1);
    let a = b.sel(&negv, &x.1, &z);
    let al = b.sel(&pos, &x.0, &a);
    let c = b.sel(&negv, &x.0, &m);
    let ah = b.sel(&pos, &x.1, &c);
    (b.round(Op::Mul, false, &al, &al), b.round(Op::Mul, true, &ah, &ah))
}
