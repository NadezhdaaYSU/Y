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
    /// An F64 constant as an operand.
    fn f64c(&self, v: f64) -> String;
    /// A Tribool constant as an operand.
    fn tric(&self, v: u32) -> String;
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
/// +0 for either zero.
fn fix<B: Builder>(b: &mut B, x: &str) -> String {
    let z = zero(b);
    let c = b.cmp(Cmp::Eq, x, &z);
    b.sel(&c, &z, x)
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

/// `interval(a, b)`: NaI unless `a <= b`, `a < +inf` and `b > -inf`.
pub fn make<B: Builder>(b: &mut B, a: &str, h: &str) -> Iv {
    let (i, ni) = (inf(b), ninf(b));
    let le = b.cmp(Cmp::Le, a, h);
    let lf = b.cmp(Cmp::Lt, a, &i);
    let hf = b.cmp(Cmp::Gt, h, &ni);
    let ok1 = b.and(&le, &lf);
    let ok = b.and(&ok1, &hf);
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
