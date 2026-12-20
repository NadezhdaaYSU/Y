//! `Interval` and `Tribool`: what the front end and both backends share.
//!
//! An `Interval` is a pair of F64 ends, `[lo, hi]`, standing for every real
//! number `x` with `lo <= x <= hi`. Every operation rounds its low end down
//! and its high end up, so the true real result of the operation on any reals
//! inside its operands lies inside the result. Each end is the exact result
//! rounded once (the tightest such interval) for `+ - * /`, `sqrt`, `square`,
//! `abs`, `min`, `max`, `hull`, `intersect`; `pow` rounds once per product of
//! a fixed order and is not tightest in general (`pow` below); `pi()`,
//! `sin`, `cos`, `tan`, `log` and `exp` hold the true values and are a few
//! units in the last place wide for one point (`elementary`).
//!
//! The values of the type, held in the two F64s:
//!
//! * a non-empty interval: `lo <= hi`, `lo` is not +inf, `hi` is not -inf,
//!   neither is NaN, and an end that is zero is +0 (never -0);
//! * the empty set: `lo = +inf`, `hi = -inf`;
//! * "not an interval" (NaI, invalid): both ends NaN (`0x7FF8000000000000`).
//!   It comes from `interval(a, b)` with a NaN end or `a > b`, `sqrt` of an
//!   interval reaching below 0, a divisor holding 0, and `pow` with `n < 0`.
//!   It never narrows to an interval again: every operation on it gives NaI,
//!   every comparison `unknown`.
//!
//! An operation with a NaI operand gives NaI; otherwise one with an empty
//! operand gives the empty set (`hull` excepted: the empty set is its
//! identity). The rules, which the emitters (`llvm_emitter/interval.rs`,
//! `ptx_emitter/interval.rs`) follow and `tests/interval_oracle.py` checks
//! with exact rationals, written separately from them:
//!
//! * `x + y = [rd(xl + yl), ru(xh + yh)]`, `x - y = [rd(xl - yh), ru(xh - yl)]`,
//!   `-x = [-xh, -xl]`;
//! * `x * y`: the least of the four end products rounded down, the greatest
//!   rounded up, a product of 0 and an infinity being 0;
//! * `x / y`: NaI if `yl <= 0 <= yh`; for `yl > 0`,
//!   `lo = rd(xl / (xl >= 0 ? yh : yl))`, `hi = ru(xh / (xh >= 0 ? yl : yh))`;
//!   for `yh < 0` it is `(-x) / (-y)`;
//! * `sqrt(x)`: NaI if `xl < 0`, else `[rd(sqrt xl), ru(sqrt xh)]`;
//! * `abs`, `square` by the sign of the ends (`square` of `[-2, 3]` is `[0, 9]`);
//! * `pow(x, n)`, `n` an I32: NaI if `n < 0`, `[1, 1]` if `n = 0`; else on
//!   the magnitudes of the ends by binary powering (`r = 1; b = m;` while
//!   `n > 0`: if `n` is odd `r = R(r * b)`; `n >>= 1`; if `n > 0`
//!   `b = R(b * b)`), `R` rounding down for the low end and up for the high;
//! * `min`, `max` end by end; `hull`, `intersect` (empty if they do not meet);
//! * `lo(x)`, `hi(x)`: the ends as stored; `width(x) = ru(hi - lo)`; `mid(x)`:
//!   `(lo + hi) / 2` rounded to nearest, `lo / 2 + hi / 2` if `lo + hi`
//!   overflows, 0 for `[-inf, +inf]`, -MAX or +MAX for one infinite end; both
//!   NaN for NaI and the empty set;
//! * comparisons, between unknown reals `a` in `x` and `b` in `y`: `true` if
//!   the relation holds for every pair, `false` if for none, else `unknown`
//!   (also for NaI and the empty set). `x == y` is `true` only for two equal
//!   single points;
//! * `contains(x, v)`: `unknown` for NaI or a NaN `v`, `false` for an infinite
//!   `v` or the empty set; `subset(x, y)`: `unknown` if either is NaI.
//!
//! A literal is rounded outward from the decimal as written, not from the F64
//! nearest it: `interval(0.1, 0.1)` and `x + 0.1` hold the real 0.1
//! ([`literal_bounds`]).
pub mod elementary;
pub mod series;
pub mod ops;

use crate::ast::{Expr, UnaryOp};
use std::cmp::Ordering;

pub const INTERVAL: &str = "Interval";
pub const TRIBOOL: &str = "Tribool";

/// The bits of NaI's ends.
pub const NAI_BITS: u64 = 0x7FF8_0000_0000_0000;

/// A `Tribool` is held as an integer: these three values only.
pub const TRI_FALSE: u32 = 0;
pub const TRI_TRUE: u32 = 1;
pub const TRI_UNKNOWN: u32 = 2;

/// The built-ins on intervals: `(parameter types, result type)`. `F64` means
/// an F64 value or a literal; a literal is rounded outward (`interval`'s low
/// end down, its high end up). A program's own function of the same name is
/// called instead, as for every built-in.
pub fn builtin_signature(name: &str) -> Option<(&'static [&'static str], &'static str)> {
    Some(match name {
        "interval" => (&["F64", "F64"], INTERVAL),
        "entire" | "empty" => (&[], INTERVAL),
        "lo" | "hi" | "width" | "mid" => (&[INTERVAL], "F64"),
        "sqrt" | "abs" | "square" => (&[INTERVAL], INTERVAL),
        "pow" => (&[INTERVAL, "I32"], INTERVAL),
        "sin" | "cos" | "tan" | "log" | "exp" => (&[INTERVAL], INTERVAL),
        "pi" => (&[], INTERVAL),
        "min" | "max" | "hull" | "intersect" => (&[INTERVAL, INTERVAL], INTERVAL),
        "contains" => (&[INTERVAL, "F64"], TRIBOOL),
        "subset" => (&[INTERVAL, INTERVAL], TRIBOOL),
        "is_valid" | "is_empty" => (&[INTERVAL], "bool"),
        "certainly" | "possibly" => (&[TRIBOOL], "bool"),
        _ => return None,
    })
}

/// Whether the `Debug` text of a piece of a program can hold an interval:
/// it names the type `Interval` or `Tribool`, or calls `interval`, `entire`,
/// `empty` or `pi` (a program's own function of that name excepted). Every
/// interval value starts at one of these; every Tribool at an interval or
/// the type's name.
pub fn debug_text_uses_intervals(text: &str, user_fns: &std::collections::HashSet<String>) -> bool {
    [INTERVAL, TRIBOOL]
        .iter()
        .any(|t| text.contains(&format!("Primitive({t:?}, ")) || text.contains(&format!("Ident({t:?}, ")))
        || ["interval", "entire", "empty", "pi"]
            .iter()
            .any(|n| !user_fns.contains(*n) && text.contains(&format!("func: Ident({n:?}, ")))
}

/// The first function or kernel of `prog` that uses intervals, by name.
pub fn first_use(prog: &crate::ast::Program) -> Option<String> {
    use crate::ast::Item;
    fn names(items: &[Item], out: &mut std::collections::HashSet<String>) {
        for item in items {
            match item {
                Item::Func(f) => {
                    out.insert(f.name.clone());
                }
                Item::Module(m) => names(&m.items, out),
                _ => {}
            }
        }
    }
    fn find(items: &[Item], fns: &std::collections::HashSet<String>) -> Option<String> {
        for item in items {
            let (name, text) = match item {
                Item::Func(f) => (format!("function `{}`", f.name), format!("{f:?}")),
                Item::Kernel(k) => (format!("kernel `{}`", k.name), format!("{k:?}")),
                Item::Impl(i) => ("an `impl` block".to_string(), format!("{i:?}")),
                Item::Module(m) => match find(&m.items, fns) {
                    Some(n) => return Some(n),
                    None => continue,
                },
                _ => continue,
            };
            if debug_text_uses_intervals(&text, fns) {
                return Some(name);
            }
        }
        None
    }
    let mut fns = std::collections::HashSet::new();
    names(&prog.items, &mut fns);
    find(&prog.items, &fns)
}

/// The refusal of a backend that has no intervals.
pub fn backend_refusal(flag: &str, site: &str) -> String {
    format!(
        "{site} uses `Interval` or `Tribool`, and {flag} has no interval arithmetic. Intervals \
         are lowered by the LLVM backend (the default, --emit-llvm and --jit, on a CPU with \
         AVX-512) and by --emit-ptx."
    )
}

/// Functions refused on an interval by name: Y has no enclosure of them
/// (the C library's are not correctly rounded, so no end of their result
/// could be rounded outward exactly).
pub const REFUSED_FUNCTIONS: &[&str] = &[
    "exp2", "expm1", "log2", "log10", "log1p", "asin", "acos", "atan", "atan2", "sinh", "cosh",
    "tanh", "asinh", "acosh", "atanh", "cbrt", "hypot", "erf", "erfc", "tgamma", "lgamma", "fmod",
    "floor", "ceil", "round", "trunc",
];

pub fn refused_function_message(name: &str) -> String {
    format!(
        "`{name}` is not defined on an Interval: Y has no enclosure of it, and the C library's \
         `{name}` is not correctly rounded, so neither end of its result could be rounded outward \
         exactly. On intervals Y has `+ - * /`, unary `-`, sqrt, abs, square, pow(x, n), min, max, \
         hull, intersect, sin, cos, tan, log, exp and pi()."
    )
}

/// The next F64 above `x` (`x` not NaN); +inf stays +inf, -0 and +0 go to
/// the least subnormal.
pub fn next_up(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    if x == 0.0 {
        return f64::from_bits(1);
    }
    let b = x.to_bits();
    f64::from_bits(if x > 0.0 { b + 1 } else { b - 1 })
}

/// The next F64 below `x` (`x` not NaN).
pub fn next_down(x: f64) -> f64 {
    -next_up(-x)
}

/// +0 for either zero, `x` otherwise.
pub fn plus_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

/// The literal's ends: the decimal (or integer) it spells, rounded down and
/// rounded up to F64s, with a zero end +0. `None` if `expr` is not a literal
/// (a possibly negated integer or float literal); `Some(Err)` for a float
/// literal whose decimal is not known (none the parser makes).
pub fn literal_bounds(expr: &Expr) -> Option<Result<(f64, f64), String>> {
    Some(match expr {
        Expr::IntLit(n, _) => Ok(int_bounds(*n)),
        Expr::FloatLit(v, _, Some(order)) => {
            // The decimal is >= 0 (a sign is a unary minus) and `v` is its
            // nearest F64, so it lies between `v`'s neighbours.
            let lo = if *order == Ordering::Less { next_down(*v) } else { *v };
            let hi = if *order == Ordering::Greater { next_up(*v) } else { *v };
            Ok((plus_zero(lo), plus_zero(hi)))
        }
        Expr::FloatLit(v, _, None) => Err(format!(
            "the literal {v} has no recorded decimal, so it cannot be rounded outward"
        )),
        Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } => match literal_bounds(operand)? {
            Ok((lo, hi)) => Ok((plus_zero(-hi), plus_zero(-lo))),
            Err(e) => Err(e),
        },
        _ => return None,
    })
}

fn int_bounds(n: i64) -> (f64, f64) {
    let v = n as f64; // nearest, ties to even
    // `v` is a whole number of magnitude at most 2^63, so it fits an i128.
    match (v as i128).cmp(&(n as i128)) {
        Ordering::Equal => (plus_zero(v), plus_zero(v)),
        Ordering::Greater => (next_down(v), v),
        Ordering::Less => (v, next_up(v)),
    }
}

/// How the decimal `lexeme` (`digits` or `digits.digits`, the lexer's float
/// form) compares with the finite, non-negative F64 `value`: exact, with
/// arbitrary-precision integers. `None` for any other spelling.
pub fn decimal_cmp_f64(lexeme: &str, value: f64) -> Option<Ordering> {
    if !value.is_finite() || value < 0.0 {
        return None;
    }
    let (int_part, frac_part) = match lexeme.split_once('.') {
        Some((i, f)) => (i, f),
        None => (lexeme, ""),
    };
    if int_part.is_empty() || !int_part.bytes().all(|b| b.is_ascii_digit())
        || !frac_part.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    // The decimal is N / 10^k.
    let mut n: Vec<u32> = vec![0];
    for d in int_part.bytes().chain(frac_part.bytes()) {
        mul_small(&mut n, 10, (d - b'0') as u32);
    }
    let k = frac_part.len();
    // The F64 is m * 2^e.
    let bits = value.to_bits();
    let field = ((bits >> 52) & 0x7FF) as i64;
    let frac = bits & ((1u64 << 52) - 1);
    let (m, e) = if field == 0 { (frac, -1074i64) } else { (frac | (1u64 << 52), field - 1075) };
    // Compare N * 2^max(-e, 0) with m * 10^k * 2^max(e, 0).
    let mut rhs: Vec<u32> = vec![m as u32, (m >> 32) as u32];
    for _ in 0..k {
        mul_small(&mut rhs, 10, 0);
    }
    if e < 0 {
        shl(&mut n, (-e) as usize);
    } else {
        shl(&mut rhs, e as usize);
    }
    Some(cmp(&n, &rhs))
}

fn mul_small(a: &mut Vec<u32>, m: u32, add: u32) {
    let mut carry = add as u64;
    for limb in a.iter_mut() {
        let t = (*limb as u64) * (m as u64) + carry;
        *limb = t as u32;
        carry = t >> 32;
    }
    if carry > 0 {
        a.push(carry as u32);
    }
}

fn shl(a: &mut Vec<u32>, s: usize) {
    let (words, bits) = (s / 32, (s % 32) as u32);
    if bits > 0 {
        let mut carry = 0u32;
        for limb in a.iter_mut() {
            let next = *limb >> (32 - bits);
            *limb = (*limb << bits) | carry;
            carry = next;
        }
        if carry > 0 {
            a.push(carry);
        }
    }
    a.splice(0..0, std::iter::repeat_n(0u32, words));
}

fn cmp(a: &[u32], b: &[u32]) -> Ordering {
    let top = |v: &[u32]| v.iter().rposition(|&x| x != 0).map_or(0, |i| i + 1);
    let (la, lb) = (top(a), top(b));
    if la != lb {
        return la.cmp(&lb);
    }
    for i in (0..la).rev() {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
    }
    Ordering::Equal
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lit(text: &str) -> (f64, f64) {
        let v: f64 = text.parse().unwrap();
        let e = Expr::FloatLit(v, crate::ast::Span { line: 1, col: 1 }, decimal_cmp_f64(text, v));
        literal_bounds(&e).unwrap().unwrap()
    }

    #[test]
    fn decimal_literals_round_outward_from_the_decimal() {
        // 0.1 is between two F64s; its nearest (0x3FB999999999999A) is above it.
        assert_eq!(decimal_cmp_f64("0.1", 0.1), Some(Ordering::Less));
        assert_eq!(lit("0.1"), (f64::from_bits(0x3FB9999999999999), f64::from_bits(0x3FB999999999999A)));
        // 0.5, 2.0 and 3 are F64s: a point.
        assert_eq!(lit("0.5"), (0.5, 0.5));
        assert_eq!(lit("2.0"), (2.0, 2.0));
        assert_eq!(decimal_cmp_f64("3", 3.0), Some(Ordering::Equal));
        // The exact decimal of the F64 nearest 0.1 is that F64.
        let exact = "0.1000000000000000055511151231257827021181583404541015625";
        assert_eq!(decimal_cmp_f64(exact, 0.1), Some(Ordering::Equal));
        assert_eq!(lit(exact), (0.1, 0.1));
        // One digit more is above it.
        let above = "0.10000000000000000555111512312578270211815834045410156251";
        assert_eq!(decimal_cmp_f64(above, 0.1), Some(Ordering::Greater));
        // Below the least subnormal: nearest is 0, the decimal is above it.
        let tiny = format!("0.{}1", "0".repeat(400));
        let v: f64 = tiny.parse().unwrap();
        assert_eq!(v, 0.0);
        assert_eq!(lit(&tiny), (0.0, f64::from_bits(1)));
        // Just above MAX rounds to MAX; its upper end is +inf.
        let big = format!("{:.0}.5", f64::MAX); // MAX's exact decimal, plus 1/2
        let v: f64 = big.parse().unwrap();
        assert_eq!(v, f64::MAX);
        assert_eq!(decimal_cmp_f64(&big, v), Some(Ordering::Greater));
        assert_eq!(lit(&big), (f64::MAX, f64::INFINITY));
        let below = "17976931348623157".to_string() + &"0".repeat(292);
        assert_eq!(decimal_cmp_f64(&below, f64::MAX), Some(Ordering::Less));
        assert_eq!(decimal_cmp_f64("1e5", 1e5), None);
    }

    #[test]
    fn negated_and_integer_literals() {
        let span = crate::ast::Span { line: 1, col: 1 };
        let neg = Expr::UnaryOp {
            op: UnaryOp::Neg,
            operand: Box::new(Expr::FloatLit(0.1, span.clone(), Some(Ordering::Less))),
            span: span.clone(),
        };
        assert_eq!(literal_bounds(&neg).unwrap().unwrap(),
                   (-f64::from_bits(0x3FB999999999999A), -f64::from_bits(0x3FB9999999999999)));
        let zero = Expr::UnaryOp { op: UnaryOp::Neg, operand: Box::new(Expr::IntLit(0, span.clone())), span: span.clone() };
        let (lo, hi) = literal_bounds(&zero).unwrap().unwrap();
        assert_eq!((lo.to_bits(), hi.to_bits()), (0, 0));
        // 2^53 + 1 is not an F64: between 2^53 and 2^53 + 2.
        let n = (1i64 << 53) + 1;
        assert_eq!(literal_bounds(&Expr::IntLit(n, span.clone())).unwrap().unwrap(),
                   (9007199254740992.0, 9007199254740994.0));
        assert_eq!(literal_bounds(&Expr::IntLit(i64::MAX, span.clone())).unwrap().unwrap(),
                   (next_down(9223372036854775808.0), 9223372036854775808.0));
        assert_eq!(literal_bounds(&Expr::IntLit(i64::MIN, span)).unwrap().unwrap(),
                   (-9223372036854775808.0, -9223372036854775808.0));
    }
}
