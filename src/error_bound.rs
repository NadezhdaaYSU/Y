//! `@error_bound(abs = E, rel = R)`: a bound on a float function's rounding
//! error, proved for the instructions each backend emits.
//!
//! ```ysu
//! @error_bound(abs = 3e-13)
//! fn doppler(@bounds(-100, 100) u: F64, @bounds(20, 20000) v: F64, @bounds(-30, 50) t: F64) -> F64 {
//!     let t1: F64 = 331.4 + 0.6 * t;
//!     return (-t1 * v) / ((t1 + u) * (t1 + u));
//! }
//! ```
//!
//! The function's exact value is its body read over the reals: every
//! operation exact, every literal the decimal written, a cast the identity.
//! Its computed value is what the instructions a backend emits give for
//! floats in the box of the parameters' `@bounds`. The bound says that for
//! every such input the two differ by at most `E` (`abs`), or by at most
//! `R` times the exact value's magnitude (`rel`).
//!
//! **What a backend emits.** Each backend lowers the body by its own rules:
//! on the LLVM backend a float literal is an F64 and an operation with one
//! is carried out in F64 (an F32 `x * 0.1 + y` is three F64 operations and a
//! rounding to F32); on the PTX backend a literal takes the other operand's
//! type, a source-level `a * b + c` is one `fma.rn`, and an F32 `/` is
//! `div.approx.f32`. [`model`] builds the computation each backend should
//! emit, as a graph of instructions; [`read_llvm`] and [`read_ptx`] read the
//! same graph back from the code the backend did emit; [`check`] requires
//! the two to be the same graph before proving anything, so the proof is
//! about the emitted instructions, and a change to a backend's lowering
//! makes the bound refused until the model follows it.
//!
//! **The error model.** Every IEEE operation rounds to nearest: for a real
//! result `z` with `|z|` at most the largest finite float,
//! `|round(z) - z| <= u |z| + eta`, with `u` half an ulp of 1 (2^-24 for F32,
//! 2^-53 for F64) and `eta` half the least subnormal (2^-150, 2^-1075), which
//! covers subnormal results. Widening F32 to F64 is exact; narrowing rounds
//! like an operation. A fused multiply-add rounds once. `div.approx.f32` is
//! within 2 ulp for a divisor of magnitude in [2^-126, 2^126] (PTX ISA 9.5,
//! `div`: "For `|b|` in [2^-126, 2^126], the maximum `ulp` error is 2.");
//! above 2^126 it returns 0 (NaN for an infinite dividend) and below 2^-126
//! the ISA gives no figure, so the divisor is required to stay inside it.
//! The ISA does not state how `ptxas` rounds a decimal constant to F32, so
//! inside an inlined function the PTX backend writes each F32
//! constant as its exact bits (`0f3DCCCCCD`), and a decimal constant there
//! is refused. No other approximate instruction (`rcp.approx`,
//! `ex2.approx`, ...) is emitted for a function in this subset; one that
//! appeared would not match the model, and the bound would be refused.
//!
//! Every multiply that is not fused has an error term that includes 0, so
//! the bound also holds if an optimizer (clang, `ptxas`) contracts a multiply
//! and an add into one rounding. The LLVM backend's function checks on entry
//! that MXCSR rounds to nearest with no flush to zero; the PTX instructions
//! state their rounding.
//!
//! **The proof.** For each instruction `k` the analysis writes, as
//! expressions of the parameters, the exact value `v_k` and a bound `e_k` on
//! `|computed_k - v_k|`:
//!
//! - `a +- b`: `p = e_a + e_b`, `e = p + u (|v| + p) + eta`;
//! - `a * b`: `p = |v_a| e_b + |v_b| e_a + e_a e_b`, then as for `+`;
//! - `a / b`: `p = (e_a |v_b| + |v_a| e_b) / (|v_b| (|v_b| - e_b))`, which
//!   needs `|v_b| - e_b > 0`, then as for `+`;
//! - `fma(a, b, c)`: `p` of the product plus `e_c`, then one rounding;
//! - `div.approx.f32`: `p` of the quotient, then
//!   `e = p + 3 * 2^-23 (|v| + p) + 3 * 2^-149`: the ISA's 2 ulp, measured
//!   from the exact quotient or from its rounding, and in the ulp of either
//!   it or the result (the ISA does not say which; CUDA's documents measure
//!   from the rounding), is at most 2.5 ulp of the exact quotient plus a
//!   little, and 3 covers every reading.
//!
//! Each holds for every input where its conditions hold: no result can
//! overflow (`|v| + p` at most the largest float), no divisor can reach 0.
//! The statement `max(e_root - E, conditions...) <= 0` over the box is then
//! proved by the box-splitting prover of `prove` blocks (`crate::prove`):
//! interval arithmetic on pieces of the box, split until every piece is
//! decided. A statement not proved refuses the build for that backend,
//! naming what was not proved and where.

use crate::ast::{BinaryOp, Expr, FuncDecl, ProveDecl, ProveExpr, ProveRel, Span, Stmt, Type, UnaryOp};
use std::collections::HashMap;

/// The backends that prove error bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Llvm,
    Ptx,
}

impl Backend {
    pub fn label(self) -> &'static str {
        match self {
            Backend::Llvm => "the LLVM backend (native, --emit-llvm, --jit)",
            Backend::Ptx => "the PTX backend",
        }
    }
    fn short(self) -> &'static str {
        match self {
            Backend::Llvm => "llvm",
            Backend::Ptx => "ptx",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prec {
    F32,
    F64,
}

impl Prec {
    fn of_name(n: &str) -> Option<Prec> {
        match n {
            "F32" => Some(Prec::F32),
            "F64" => Some(Prec::F64),
            _ => None,
        }
    }
    pub fn of_type(t: &Type) -> Option<Prec> {
        match t {
            Type::Primitive(n, _) | Type::Ident(n, _) => Prec::of_name(n),
            _ => None,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Prec::F32 => "F32",
            Prec::F64 => "F64",
        }
    }
    /// `u = 2^-unit`: half the distance from 1 to the next float.
    fn unit(self) -> u32 {
        match self {
            Prec::F32 => 24,
            Prec::F64 => 53,
        }
    }
    /// `eta = 2^-half_sub`: half the least subnormal.
    fn half_sub(self) -> u32 {
        match self {
            Prec::F32 => 150,
            Prec::F64 => 1075,
        }
    }
    /// The largest finite float, as an F64.
    fn max(self) -> f64 {
        match self {
            Prec::F32 => f32::MAX as f64,
            Prec::F64 => f64::MAX,
        }
    }
}

/// One instruction of the computation. Operands are earlier nodes.
#[derive(Clone, Debug, PartialEq)]
pub enum Node {
    /// Parameter `i`, an exact float.
    Input(usize),
    /// A constant. `values` are the F64 bits of the floats the instruction
    /// may hold (one; or, for a decimal PTX converts to F32, the two F32
    /// beside its F64), `dec` the decimal the source wrote (`None` when read
    /// back from emitted code, which does not carry it).
    Const { prec: Prec, values: Vec<u64>, dec: Option<String> },
    Neg(usize),
    /// F32 to F64, exact.
    Ext(usize),
    /// F64 to F32, rounded to nearest.
    Trunc(usize),
    Add(Prec, usize, usize),
    Sub(Prec, usize, usize),
    Mul(Prec, usize, usize),
    /// Correctly rounded division.
    Div(Prec, usize, usize),
    /// PTX `div.approx.f32`.
    DivApprox(usize, usize),
    /// `a * b + c`, rounded once.
    Fma(Prec, usize, usize, usize),
}

/// A computation: its parameters, its instructions in order (each after its
/// operands), the source line of each, and the result.
#[derive(Clone, Debug)]
pub struct Graph {
    pub params: Vec<(String, Prec)>,
    pub nodes: Vec<Node>,
    pub lines: Vec<usize>,
    pub root: usize,
}

impl Graph {
    fn new(params: Vec<(String, Prec)>) -> Graph {
        let mut g = Graph { params, nodes: Vec::new(), lines: Vec::new(), root: 0 };
        for i in 0..g.params.len() {
            g.nodes.push(Node::Input(i));
            g.lines.push(0);
        }
        g
    }

    /// Adds `n`. A negated constant becomes the negative constant, and a
    /// constant widened or rounded becomes the constant it gives (round to
    /// nearest, as at run time), so a backend that folds either matches.
    fn push(&mut self, n: Node, line: usize) -> usize {
        let n = match n {
            Node::Ext(a) | Node::Trunc(a) if matches!(&self.nodes[a], Node::Const { values, .. } if values.len() == 1) => {
                let Node::Const { values, dec, .. } = &self.nodes[a] else { unreachable!() };
                let v = f64::from_bits(values[0]);
                let (prec, v) = match n {
                    Node::Ext(_) => (Prec::F64, v),
                    _ => (Prec::F32, (v as f32) as f64),
                };
                if v.is_finite() {
                    Node::Const { prec, values: vec![v.to_bits()], dec: dec.clone() }
                } else {
                    n
                }
            }
            Node::Neg(a) => match &self.nodes[a] {
                Node::Const { prec, values, dec } => Node::Const {
                    prec: *prec,
                    values: values.iter().map(|b| b ^ (1u64 << 63)).collect(),
                    dec: dec.as_ref().map(|d| negate_decimal(d)),
                },
                _ => Node::Neg(a),
            },
            other => other,
        };
        self.nodes.push(n);
        self.lines.push(line);
        self.nodes.len() - 1
    }

    pub fn prec(&self, k: usize) -> Prec {
        match &self.nodes[k] {
            Node::Input(i) => self.params[*i].1,
            Node::Const { prec, .. } => *prec,
            Node::Neg(a) => self.prec(*a),
            Node::Ext(_) => Prec::F64,
            Node::Trunc(_) | Node::DivApprox(..) => Prec::F32,
            Node::Add(p, ..) | Node::Sub(p, ..) | Node::Mul(p, ..) | Node::Div(p, ..) | Node::Fma(p, ..) => *p,
        }
    }

    /// `x` as a float of precision `to`.
    fn convert(&mut self, x: usize, to: Prec, line: usize) -> usize {
        match (self.prec(x), to) {
            (Prec::F32, Prec::F64) => self.push(Node::Ext(x), line),
            (Prec::F64, Prec::F32) => self.push(Node::Trunc(x), line),
            _ => x,
        }
    }

    fn describe(&self, k: usize) -> String {
        let what = match &self.nodes[k] {
            Node::Input(i) => return format!("the parameter `{}`", self.params[*i].0),
            Node::Const { values, .. } => {
                let v: Vec<String> = values.iter().map(|b| format!("{:?}", f64::from_bits(*b))).collect();
                return format!("the constant {}", v.join(" or "));
            }
            Node::Neg(_) => "a negation".to_string(),
            Node::Ext(_) => "a widening to F64".to_string(),
            Node::Trunc(_) => "a rounding to F32".to_string(),
            Node::Add(p, ..) => format!("an {} `+`", p.name()),
            Node::Sub(p, ..) => format!("an {} `-`", p.name()),
            Node::Mul(p, ..) => format!("an {} `*`", p.name()),
            Node::Div(p, ..) => format!("an {} `/` (correctly rounded)", p.name()),
            Node::DivApprox(..) => "an F32 `/` by div.approx.f32".to_string(),
            Node::Fma(p, ..) => format!("an {} fused multiply-add", p.name()),
        };
        let line = self.lines[k];
        if line > 0 {
            format!("{what} (line {line})")
        } else {
            what
        }
    }
}

// ───────────────────────────── exact decimals ─────────────────────────────

/// `-d` for a decimal `d`.
fn negate_decimal(d: &str) -> String {
    match d.strip_prefix('-') {
        Some(rest) => rest.to_string(),
        None if d == "0" => d.to_string(),
        None => format!("-{d}"),
    }
}

/// A decimal written `digits`, `digits.digits`, either followed by an
/// exponent (`e-15`, `E3`), as a plain decimal with no exponent, no leading
/// zeros before the point and no trailing zeros after it (`0.000000000000001`
/// for `1e-15`). `None` for any other spelling.
pub fn plain_decimal(text: &str) -> Option<String> {
    let (mant, exp) = match text.find(['e', 'E']) {
        Some(i) => (&text[..i], Some(&text[i + 1..])),
        None => (text, None),
    };
    let (ip, fp) = mant.split_once('.').unwrap_or((mant, ""));
    if ip.is_empty() || !ip.bytes().all(|b| b.is_ascii_digit()) || !fp.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if mant.contains('.') && fp.is_empty() {
        return None;
    }
    let shift: i64 = match exp {
        None => 0,
        Some(e) => {
            let digits = e.strip_prefix(['+', '-']).unwrap_or(e);
            if digits.is_empty() || digits.len() > 6 || !digits.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            e.parse().ok()?
        }
    };
    let digits = format!("{ip}{fp}");
    // The point sits after `point` digits.
    let point = ip.len() as i64 + shift;
    let (int, frac) = if point <= 0 {
        ("0".to_string(), format!("{}{}", "0".repeat((-point) as usize), digits))
    } else if point as usize >= digits.len() {
        (format!("{}{}", digits, "0".repeat(point as usize - digits.len())), String::new())
    } else {
        (digits[..point as usize].to_string(), digits[point as usize..].to_string())
    };
    let int = int.trim_start_matches('0');
    let int = if int.is_empty() { "0" } else { int };
    let frac = frac.trim_end_matches('0');
    Some(if frac.is_empty() { int.to_string() } else { format!("{int}.{frac}") })
}

/// The exact decimal of a finite F64 (every float is a dyadic rational, so
/// its decimal expansion ends). Zero of either sign is `0`.
pub fn exact_decimal(x: f64) -> String {
    assert!(x.is_finite(), "exact_decimal of {x}");
    if x == 0.0 {
        return "0".to_string();
    }
    let bits = x.abs().to_bits();
    let be = (bits >> 52) as i64;
    let frac = bits & ((1u64 << 52) - 1);
    let (m, e) = if be == 0 { (frac, -1074) } else { (frac | (1u64 << 52), be - 1075) };
    // m * 2^e in base 10^9, least significant limb first.
    const B: u64 = 1_000_000_000;
    let mut limbs = vec![m % B, (m / B) % B, m / (B * B)];
    let mul = |limbs: &mut Vec<u64>, k: u64| {
        let mut carry = 0;
        for l in limbs.iter_mut() {
            let v = *l * k + carry;
            *l = v % B;
            carry = v / B;
        }
        while carry > 0 {
            limbs.push(carry % B);
            carry /= B;
        }
    };
    let (k, times) = if e >= 0 { (2, e) } else { (5, -e) };
    for _ in 0..times {
        mul(&mut limbs, k);
    }
    while limbs.len() > 1 && *limbs.last().unwrap() == 0 {
        limbs.pop();
    }
    let mut s = limbs.last().unwrap().to_string();
    for l in limbs.iter().rev().skip(1) {
        s.push_str(&format!("{l:09}"));
    }
    let body = if e >= 0 {
        s
    } else {
        let places = (-e) as usize;
        if s.len() <= places {
            s = format!("{}{}", "0".repeat(places - s.len() + 1), s);
        }
        let (i, f) = s.split_at(s.len() - places);
        let f = f.trim_end_matches('0');
        if f.is_empty() {
            i.to_string()
        } else {
            format!("{i}.{f}")
        }
    };
    if x < 0.0 {
        format!("-{body}")
    } else {
        body
    }
}

/// `|a - b|` for two plain decimals (an optional `-`, digits, an optional
/// `.` and digits), exactly, as a plain decimal.
pub fn abs_decimal_diff(a: &str, b: &str) -> String {
    // Each as (negative, digits of the value times 10^n), n the longer
    // fraction.
    let split = |s: &str| -> (bool, String, String) {
        let (neg, d) = match s.strip_prefix('-') {
            Some(d) => (true, d),
            None => (false, s),
        };
        let (i, f) = d.split_once('.').unwrap_or((d, ""));
        (neg, i.to_string(), f.to_string())
    };
    let (na, ia, fa) = split(a);
    let (nb, ib, fb) = split(b);
    let n = fa.len().max(fb.len());
    let digits = |i: &str, f: &str| -> Vec<u8> {
        // Most significant first, without leading zeros.
        let all = format!("{i}{f:0<n$}");
        let t = all.trim_start_matches('0');
        t.bytes().map(|c| c - b'0').collect()
    };
    let (x, y) = (digits(&ia, &fa), digits(&ib, &fb));
    let cmp = |x: &[u8], y: &[u8]| x.len().cmp(&y.len()).then_with(|| x.cmp(y));
    // Least significant first for the arithmetic.
    let add = |x: &[u8], y: &[u8]| -> Vec<u8> {
        let (mut out, mut carry) = (Vec::new(), 0u8);
        for k in 0..x.len().max(y.len()) {
            let d = x.iter().rev().nth(k).copied().unwrap_or(0) + y.iter().rev().nth(k).copied().unwrap_or(0) + carry;
            out.push(d % 10);
            carry = d / 10;
        }
        if carry > 0 {
            out.push(carry);
        }
        out
    };
    let sub = |x: &[u8], y: &[u8]| -> Vec<u8> {
        // x >= y.
        let (mut out, mut borrow) = (Vec::new(), 0i8);
        for k in 0..x.len() {
            let mut d = x.iter().rev().nth(k).copied().unwrap_or(0) as i8 - y.iter().rev().nth(k).copied().unwrap_or(0) as i8 - borrow;
            borrow = 0;
            if d < 0 {
                d += 10;
                borrow = 1;
            }
            out.push(d as u8);
        }
        out
    };
    let low_first = if na != nb && !(x.is_empty() || y.is_empty()) {
        add(&x, &y)
    } else if cmp(&x, &y) == std::cmp::Ordering::Less {
        sub(&y, &x)
    } else {
        sub(&x, &y)
    };
    let mut text: String = low_first.iter().rev().map(|d| (b'0' + d) as char).collect();
    if text.len() <= n {
        text = format!("{}{text}", "0".repeat(n + 1 - text.len()));
    }
    let (i, f) = text.split_at(text.len() - n);
    let i = i.trim_start_matches('0');
    let i = if i.is_empty() { "0" } else { i };
    let f = f.trim_end_matches('0');
    if f.is_empty() { i.to_string() } else { format!("{i}.{f}") }
}

/// The least float of precision `p` at or above the decimal `dec`, and the
/// greatest at or below it: a float `x` is in `[lo, hi]` exactly when it is
/// in the real interval the decimals state.
pub fn float_bounds(p: Prec, lo: &str, hi: &str) -> Option<(f64, f64)> {
    let up = |d: &str| -> Option<f64> {
        let c: f64 = d.parse().ok()?;
        let c = if crate::prove::decimal_cmp(&exact_decimal(c), d) == std::cmp::Ordering::Less { c.next_up() } else { c };
        Some(match p {
            Prec::F64 => c,
            Prec::F32 => {
                let r = c as f32;
                (if (r as f64) < c { r.next_up() } else { r }) as f64
            }
        })
    };
    let down = |d: &str| -> Option<f64> {
        let c: f64 = d.parse().ok()?;
        let c = if crate::prove::decimal_cmp(&exact_decimal(c), d) == std::cmp::Ordering::Greater { c.next_down() } else { c };
        Some(match p {
            Prec::F64 => c,
            Prec::F32 => {
                let r = c as f32;
                (if (r as f64) > c { r.next_down() } else { r }) as f64
            }
        })
    };
    let (a, b) = (up(lo)?, down(hi)?);
    (a.is_finite() && b.is_finite() && a <= b).then_some((a, b))
}

// ───────────────────────────── the model ─────────────────────────────

/// The literal decimals of `f`, by position, as the parser recorded them.
fn literal_map(f: &FuncDecl) -> HashMap<(usize, usize), String> {
    f.error_bound
        .as_ref()
        .map(|a| a.literals.iter().map(|(l, c, t)| ((*l, *c), t.clone())).collect())
        .unwrap_or_default()
}

/// A `@bounds` end: a literal, possibly negated, as an exact decimal.
fn bound_text(e: &Expr, lits: &HashMap<(usize, usize), String>) -> Option<String> {
    match e {
        Expr::IntLit(v, _) => Some(v.to_string()),
        Expr::FloatLit(_, span, _) => lits.get(&(span.line, span.col)).and_then(|t| plain_decimal(t)),
        Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } => bound_text(operand, lits).map(|t| negate_decimal(&t)),
        _ => None,
    }
}

/// Each parameter of `f` with its precision and its `@bounds` as decimals.
pub fn parameters(f: &FuncDecl) -> Result<Vec<(String, Prec, String, String)>, String> {
    let lits = literal_map(f);
    let head = |m: String| format!("Line {}: @error_bound on `{}`: {m}", f.span.line, f.name);
    let attr = f.error_bound.as_ref().expect("a function with @error_bound");
    let mut out = Vec::new();
    for p in &f.params {
        let Some(prec) = Prec::of_type(&p.ty) else {
            return Err(head(format!(
                "parameter `{}` is not F32 or F64; a function with an error bound takes floats only",
                p.name
            )));
        };
        let Some((_, b)) = attr.bounds.iter().find(|(n, _)| n == &p.name) else {
            return Err(head(format!(
                "parameter `{}` has no `@bounds(lo, hi)`; the bound is proved over the box the \
                 parameters' bounds give, so each needs one",
                p.name
            )));
        };
        let (Some(lo), Some(hi)) = (bound_text(&b.min, &lits), bound_text(&b.max, &lits)) else {
            return Err(head(format!(
                "the `@bounds` of `{}` must be two number literals (such as `-1` and `2.5`)",
                p.name
            )));
        };
        if crate::prove::decimal_cmp(&lo, &hi) == std::cmp::Ordering::Greater {
            return Err(head(format!("the `@bounds({lo}, {hi})` of `{}` is empty", p.name)));
        }
        if float_bounds(prec, &lo, &hi).is_none() {
            return Err(head(format!(
                "no {} lies in the `@bounds({lo}, {hi})` of `{}`, or an end is outside its range",
                prec.name(),
                p.name
            )));
        }
        out.push((p.name.clone(), prec, lo, hi));
    }
    Ok(out)
}

/// A value while it is lowered for PTX: a node, or a literal whose type its
/// use decides (it is an F32 register unless it meets an F64, where it is
/// re-materialised as the exact F64).
#[derive(Clone)]
enum Val {
    Node(usize),
    Lit { v: f64, dec: String, line: usize },
}

struct Lower<'a> {
    g: Graph,
    env: HashMap<String, usize>,
    lits: HashMap<(usize, usize), String>,
    backend: Backend,
    f: &'a FuncDecl,
}

const SUBSET: &str = "a function with an error bound may hold only `let NAME: F32 = ...;` or \
                      `let NAME: F64 = ...;` and a final `return ...;`, over its parameters, \
                      earlier lets, float literals, `+`, `-`, `*`, `/`, unary `-` and `as F32` / \
                      `as F64`";

impl<'a> Lower<'a> {
    fn refuse(&self, line: usize, what: String) -> String {
        format!("Line {line}: @error_bound on `{}`: {what} ({SUBSET})", self.f.name)
    }

    fn lit(&self, e: &Expr) -> Result<(f64, String), String> {
        match e {
            Expr::FloatLit(v, span, _) => {
                let dec = self.lits.get(&(span.line, span.col)).and_then(|t| plain_decimal(t)).ok_or_else(|| {
                    self.refuse(span.line, "a float literal whose digits were not recorded".to_string())
                })?;
                Ok((*v, dec))
            }
            _ => unreachable!(),
        }
    }

    fn prec_of(&self, v: &Val) -> Prec {
        match v {
            Val::Node(k) => self.g.prec(*k),
            Val::Lit { .. } => Prec::F32,
        }
    }

    /// `v` as a node of precision `to`.
    fn mat(&mut self, v: Val, to: Prec) -> Result<usize, String> {
        match v {
            Val::Node(k) => {
                let line = self.g.lines[k];
                Ok(self.g.convert(k, to, line))
            }
            Val::Lit { v, dec, line } => {
                // In an inlined function the PTX backend writes an F32 literal
                // as the exact F32 nearest its F64 (`0f...`), and an F64 one
                // as its F64 (`0d...`).
                let values = match to {
                    Prec::F64 => vec![v.to_bits()],
                    Prec::F32 => {
                        let r = v as f32;
                        if !r.is_finite() {
                            return Err(self.refuse(line, format!("the literal {dec} is outside F32's range")));
                        }
                        vec![(r as f64).to_bits()]
                    }
                };
                Ok(self.g.push(Node::Const { prec: to, values, dec: Some(dec) }, line))
            }
        }
    }

    fn lower(&mut self, e: &Expr) -> Result<Val, String> {
        let line = e.span().line;
        match e {
            Expr::FloatLit(..) => {
                let (v, dec) = self.lit(e)?;
                match self.backend {
                    Backend::Llvm => Ok(Val::Node(self.g.push(
                        Node::Const { prec: Prec::F64, values: vec![v.to_bits()], dec: Some(dec) },
                        line,
                    ))),
                    Backend::Ptx => Ok(Val::Lit { v, dec, line }),
                }
            }
            Expr::IntLit(v, _) => Err(self.refuse(
                line,
                format!("the integer literal {v}; write it as a float literal ({v}.0)"),
            )),
            Expr::Ident(n, _) => self
                .env
                .get(n)
                .map(|k| Val::Node(*k))
                .ok_or_else(|| self.refuse(line, format!("`{n}` is neither a parameter nor an earlier let"))),
            Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } => match self.lower(operand)? {
                Val::Lit { v, dec, line } => Ok(Val::Lit { v: -v, dec: negate_decimal(&dec), line }),
                Val::Node(k) => Ok(Val::Node(self.g.push(Node::Neg(k), line))),
            },
            Expr::Cast { expr, ty, .. } => {
                let Some(to) = Prec::of_type(ty) else {
                    return Err(self.refuse(line, "a cast to a type other than F32 or F64".to_string()));
                };
                match self.lower(expr)? {
                    Val::Lit { .. } => Err(self.refuse(line, "a cast of a literal".to_string())),
                    Val::Node(k) => Ok(Val::Node(self.g.convert(k, to, line))),
                }
            }
            Expr::BinaryOp { left, op, right, .. } => {
                let sym = match op {
                    BinaryOp::Add => '+',
                    BinaryOp::Sub => '-',
                    BinaryOp::Mul => '*',
                    BinaryOp::Div => '/',
                    other => return Err(self.refuse(line, format!("the operator {other:?}"))),
                };
                if self.backend == Backend::Ptx && matches!(sym, '+' | '-') {
                    if let Some(v) = self.fma(left, right, sym == '-', line)? {
                        return Ok(v);
                    }
                }
                let a = self.lower(left)?;
                let b = self.lower(right)?;
                if matches!((&a, &b), (Val::Lit { .. }, Val::Lit { .. })) {
                    return Err(self.refuse(line, "an operation on two literals; write its value as one literal".to_string()));
                }
                let t = match (self.prec_of(&a), self.prec_of(&b)) {
                    (Prec::F64, _) | (_, Prec::F64) => Prec::F64,
                    _ => Prec::F32,
                };
                // On LLVM a literal is already an F64 node; on PTX one meeting
                // an F64 is the exact F64, else an F32.
                let a = self.mat(a, t)?;
                let b = self.mat(b, t)?;
                let n = match (sym, self.backend, t) {
                    ('+', ..) => Node::Add(t, a, b),
                    ('-', ..) => Node::Sub(t, a, b),
                    ('*', ..) => Node::Mul(t, a, b),
                    (_, Backend::Ptx, Prec::F32) => Node::DivApprox(a, b),
                    _ => Node::Div(t, a, b),
                };
                Ok(Val::Node(self.g.push(n, line)))
            }
            Expr::Call { func, .. } => {
                let name = match &**func {
                    Expr::Ident(n, _) => n.clone(),
                    _ => "a function".to_string(),
                };
                Err(self.refuse(line, format!("a call (`{name}(...)`)")))
            }
            other => Err(self.refuse(line, format!("this expression ({})", expr_kind(other)))),
        }
    }

    /// PTX fuses a source-level `a * b + c`, `c + a * b`, `a * b - c` and
    /// `c - a * b` (the multiply a direct operand, the left one first) into
    /// one `fma.rn` in the promoted type, negating the addend or the first
    /// factor for a subtraction (`PtxEmitter::try_emit_fma`).
    fn fma(&mut self, left: &Expr, right: &Expr, sub: bool, line: usize) -> Result<Option<Val>, String> {
        let (a, b, c, mul_first) = match (left, right) {
            (Expr::BinaryOp { op: BinaryOp::Mul, left: a, right: b, .. }, _) => (a, b, right, true),
            (_, Expr::BinaryOp { op: BinaryOp::Mul, left: a, right: b, .. }) => (a, b, left, false),
            _ => return Ok(None),
        };
        let (va, vb, vc) = (self.lower(a)?, self.lower(b)?, self.lower(c)?);
        if matches!((&va, &vb), (Val::Lit { .. }, Val::Lit { .. })) {
            return Err(self.refuse(line, "a product of two literals; write its value as one literal".to_string()));
        }
        let wide = |p: Prec, q: Prec| if p == Prec::F64 || q == Prec::F64 { Prec::F64 } else { Prec::F32 };
        let t = wide(wide(self.prec_of(&va), self.prec_of(&vb)), self.prec_of(&vc));
        let mut a = self.mat(va, t)?;
        let b = self.mat(vb, t)?;
        let mut c = self.mat(vc, t)?;
        if sub {
            if mul_first {
                c = self.g.push(Node::Neg(c), line);
            } else {
                a = self.g.push(Node::Neg(a), line);
            }
        }
        Ok(Some(Val::Node(self.g.push(Node::Fma(t, a, b, c), line))))
    }
}

fn expr_kind(e: &Expr) -> &'static str {
    match e {
        Expr::Index { .. } => "an index",
        Expr::MemberAccess { .. } => "a field",
        Expr::BoolLit(..) => "a boolean",
        Expr::StringLit(..) => "a string",
        Expr::UnaryOp { .. } => "a unary operator other than `-`",
        _ => "an expression of another kind",
    }
}

/// The computation `backend` should emit for `f`, or the reason `f` is not
/// in the subset the error analysis covers.
pub fn model(f: &FuncDecl, backend: Backend) -> Result<Graph, String> {
    let params = parameters(f)?;
    let head = |line: usize, m: String| format!("Line {line}: @error_bound on `{}`: {m}", f.name);
    let Some(ret) = f.ret_ty.as_ref().and_then(Prec::of_type) else {
        return Err(head(f.span.line, "the function must return F32 or F64".to_string()));
    };
    let mut l = Lower {
        g: Graph::new(params.iter().map(|(n, p, ..)| (n.clone(), *p)).collect()),
        env: params.iter().enumerate().map(|(i, (n, ..))| (n.clone(), i)).collect(),
        lits: literal_map(f),
        backend,
        f,
    };
    let stmts = &f.body.stmts;
    let Some((last, lets)) = stmts.split_last() else {
        return Err(head(f.span.line, format!("the body is empty ({SUBSET})")));
    };
    for s in lets {
        match s {
            Stmt::Let { name, ty: Some(ty), init: Some(init), cache_policy: None, zero_drift: None, bounds: None, vec_facts: None, span } => {
                let Some(t) = Prec::of_type(ty) else {
                    return Err(l.refuse(span.line, format!("`let {name}` is not F32 or F64")));
                };
                if l.env.contains_key(name) {
                    return Err(l.refuse(span.line, format!("`let {name}` names a value defined above")));
                }
                let v = l.lower(init)?;
                let k = l.mat(v, t)?;
                l.env.insert(name.clone(), k);
            }
            Stmt::Let { name, ty: None, span, .. } => {
                return Err(l.refuse(span.line, format!("`let {name}` has no type; write `let {name}: F32` or `let {name}: F64`")))
            }
            Stmt::Let { name, span, .. } => {
                return Err(l.refuse(span.line, format!("`let {name}` with an attribute or no value")))
            }
            other => return Err(l.refuse(other.span().line, format!("a statement of another kind ({})", stmt_kind(other)))),
        }
    }
    let Stmt::Return(Some(e), span) = last else {
        return Err(l.refuse(last.span().line, "the last statement must be `return ...;`".to_string()));
    };
    let v = l.lower(e)?;
    if matches!(v, Val::Lit { .. }) {
        return Err(l.refuse(span.line, "the result is a literal; nothing is computed".to_string()));
    }
    let r = l.mat(v, ret)?;
    l.g.root = r;
    Ok(l.g)
}

fn stmt_kind(s: &Stmt) -> &'static str {
    match s {
        Stmt::If { .. } => "`if`",
        Stmt::While { .. } => "`while`",
        Stmt::For { .. } => "`for`",
        Stmt::Assign { .. } => "an assignment",
        Stmt::Return(..) => "a `return` before the last statement",
        Stmt::Expr(..) => "an expression statement",
        _ => "not a `let` or `return`",
    }
}

// ───────────────────────────── the emitted code ─────────────────────────────

/// The helpers that stop the program, which an LLVM function with an error
/// bound may call on a path that ends in `unreachable`.
const LLVM_STOPS: [&str; 2] = ["@__y_eb_bounds_fail(", "@__y_eb_check_fpenv("];

/// The graph the LLVM function `text` (one `define ... { ... }`, as the LLVM
/// backend emitted it) computes. Its parameters are `params`, in order.
///
/// The function must be straight-line: blocks in order, each conditional
/// branch going to the next block or to a block that only calls a helper
/// that stops the program and is `unreachable`. Every other instruction must
/// be one the model knows. Before its `ret` the function must have called
/// `@__y_eb_check_fpenv` and, for each parameter `i`, branched on to the next
/// block only when `fcmp oge` with `bounds[i].0` and `fcmp ole` with
/// `bounds[i].1` both hold (each exactly that float).
pub fn read_llvm(text: &str, params: &[(String, Prec)], bounds: &[(f64, f64)]) -> Result<Graph, String> {
    let bad = |line: &str, why: &str| format!("the emitted LLVM line `{}` {why}", line.trim());
    // The lines, without debug locations and debug records.
    let mut lines: Vec<String> = Vec::new();
    for raw in text.lines() {
        let mut l = raw.trim().to_string();
        if let Some(i) = l.find(", !dbg !") {
            l.truncate(i);
        }
        if l.is_empty() || l.starts_with(';') || l.starts_with("#dbg_") || l.starts_with("call void @llvm.dbg.") {
            continue;
        }
        lines.push(l);
    }
    // Blocks: (label, lines). The entry block's label is "entry".
    let mut blocks: Vec<(String, Vec<String>)> = Vec::new();
    let mut seen_define = false;
    for l in &lines {
        if l.starts_with("define ") {
            if seen_define {
                return Err(bad(l, "starts a second function"));
            }
            seen_define = true;
            continue;
        }
        if l == "}" {
            break;
        }
        if l.ends_with(':') && !l.contains(' ') {
            blocks.push((l.trim_end_matches(':').to_string(), Vec::new()));
            continue;
        }
        match blocks.last_mut() {
            Some(b) => b.1.push(l.clone()),
            None => return Err(bad(l, "comes before the entry block")),
        }
    }
    let is_stop = |b: &(String, Vec<String>)| {
        b.1.len() == 2
            && LLVM_STOPS.iter().any(|h| b.1[0].starts_with(&format!("call void {h}")))
            && b.1[1] == "unreachable"
    };
    let stops: std::collections::HashSet<String> = blocks.iter().filter(|b| is_stop(b)).map(|b| b.0.clone()).collect();
    let order: Vec<&(String, Vec<String>)> = blocks.iter().filter(|b| !is_stop(b)).collect();

    let mut g = Graph::new(params.to_vec());
    let mut regs: HashMap<String, usize> = HashMap::new();
    let mut slots: HashMap<String, usize> = HashMap::new();
    for (i, (n, _)) in params.iter().enumerate() {
        regs.insert(format!("%{n}.arg"), i);
    }
    let ty = |t: &str| match t.trim_end_matches(',') {
        "float" => Some(Prec::F32),
        "double" => Some(Prec::F64),
        _ => None,
    };
    let operand = |g: &mut Graph, regs: &HashMap<String, usize>, w: &str, p: Prec| -> Result<usize, String> {
        let w = w.trim_end_matches(',');
        if let Some(k) = regs.get(w) {
            if g.prec(*k) != p {
                return Err(format!("uses `{w}`, an {}, as an {}", g.prec(*k).name(), p.name()));
            }
            return Ok(*k);
        }
        if let Some(hex) = w.strip_prefix("0x") {
            if let (16, Ok(b)) = (hex.len(), u64::from_str_radix(hex, 16)) {
                let v = f64::from_bits(b);
                if !v.is_finite() || (p == Prec::F32 && (v as f32) as f64 != v) {
                    return Err(format!("has the constant {w}, which is not a finite {}", p.name()));
                }
                return Ok(g.push(Node::Const { prec: p, values: vec![b], dec: None }, 0));
            }
        }
        Err(format!("uses `{w}`, which is not a value this function computed"))
    };
    // The `@bounds` checks: each compare's (parameter, low end?) facts, the
    // facts a branch has established, and the floating-point environment's.
    let mut facts: HashMap<String, Vec<(usize, bool)>> = HashMap::new();
    let mut held = vec![(false, false); params.len()];
    let mut fpenv = false;
    let mut root = None;
    for (bi, (_, body)) in order.iter().enumerate() {
        let next = order.get(bi + 1).map(|b| format!("%{}", b.0));
        for (li, line) in body.iter().enumerate() {
            let line = line.as_str();
            if root.is_some() {
                return Err(bad(line, "follows the `ret`"));
            }
            let words: Vec<&str> = line.split_whitespace().collect();
            let last = li + 1 == body.len();
            match words.as_slice() {
                [r, "=", "alloca", ..] if r.starts_with('%') => {}
                ["store", t, v, "ptr", slot] if ty(t).is_some() => {
                    let k = operand(&mut g, &regs, v, ty(t).unwrap()).map_err(|e| bad(line, &e))?;
                    slots.insert(slot.to_string(), k);
                }
                [r, "=", "load", t, "ptr", slot] if ty(t).is_some() => {
                    let p = ty(t).unwrap();
                    let k = *slots.get(*slot).ok_or_else(|| bad(line, "reads a slot nothing was stored to"))?;
                    if g.prec(k) != p {
                        return Err(bad(line, "reads a slot of another type"));
                    }
                    regs.insert(r.to_string(), k);
                }
                [r, "=", op @ ("fadd" | "fsub" | "fmul" | "fdiv"), t, a, b] => {
                    let p = ty(t).ok_or_else(|| bad(line, "is not on F32 or F64"))?;
                    let a = operand(&mut g, &regs, a, p).map_err(|e| bad(line, &e))?;
                    let b = operand(&mut g, &regs, b, p).map_err(|e| bad(line, &e))?;
                    let n = match *op {
                        "fadd" => Node::Add(p, a, b),
                        "fsub" => Node::Sub(p, a, b),
                        "fmul" => Node::Mul(p, a, b),
                        _ => Node::Div(p, a, b),
                    };
                    regs.insert(r.to_string(), g.push(n, 0));
                }
                [r, "=", "fneg", t, a] => {
                    let p = ty(t).ok_or_else(|| bad(line, "is not on F32 or F64"))?;
                    let a = operand(&mut g, &regs, a, p).map_err(|e| bad(line, &e))?;
                    regs.insert(r.to_string(), g.push(Node::Neg(a), 0));
                }
                [r, "=", "fpext", "float", a, "to", "double"] => {
                    let a = operand(&mut g, &regs, a, Prec::F32).map_err(|e| bad(line, &e))?;
                    regs.insert(r.to_string(), g.push(Node::Ext(a), 0));
                }
                [r, "=", "fptrunc", "double", a, "to", "float"] => {
                    let a = operand(&mut g, &regs, a, Prec::F64).map_err(|e| bad(line, &e))?;
                    regs.insert(r.to_string(), g.push(Node::Trunc(a), 0));
                }
                // The parameters' `@bounds` checks: `x >= lo` and `x <= hi`
                // (ordered, so a NaN fails both), their conjunction, and a
                // branch that goes on only when it holds.
                [r, "=", "fcmp", pred @ ("oge" | "ole"), t, x, c] if r.starts_with('%') && ty(t).is_some() => {
                    let p = ty(t).unwrap();
                    let x = x.trim_end_matches(',');
                    let Some(i) = params.iter().position(|(n, q)| *q == p && x == format!("%{n}.arg")) else {
                        return Err(bad(line, "compares something other than a parameter as it was passed"));
                    };
                    let low = *pred == "oge";
                    let want = if low { bounds[i].0 } else { bounds[i].1 };
                    let ok = c.strip_prefix("0x").and_then(|h| u64::from_str_radix(h, 16).ok()) == Some(want.to_bits());
                    if !ok {
                        return Err(bad(
                            line,
                            &format!("compares `{}` with a number other than its @bounds end {:?}", params[i].0, want),
                        ));
                    }
                    facts.insert(r.to_string(), vec![(i, low)]);
                }
                [r, "=", "and", "i1", a, b] if r.starts_with('%') => {
                    let (a, b) = (a.trim_end_matches(','), *b);
                    let (Some(fa), Some(fb)) = (facts.get(a), facts.get(b)) else {
                        return Err(bad(line, "joins values that are not @bounds checks"));
                    };
                    let joined = fa.iter().chain(fb).copied().collect();
                    facts.insert(r.to_string(), joined);
                }
                ["call", "void", callee, ..] if LLVM_STOPS[1..].iter().any(|h| callee.starts_with(h)) => {
                    fpenv = true;
                }
                ["br", "i1", c, "label", a, "label", b] if last => {
                    let (c, a, b) = (c.trim_end_matches(','), a.trim_end_matches(','), *b);
                    let to_stop = |x: &str| stops.contains(x.trim_start_matches('%'));
                    let to_next = |x: &str| next.as_deref() == Some(x);
                    if !(to_next(a) && to_stop(b)) {
                        return Err(bad(line, "branches other than on to the next block when it holds and to a stop when not"));
                    }
                    let Some(fs) = facts.get(c) else {
                        return Err(bad(line, "branches on a value that is not a @bounds check"));
                    };
                    for (i, low) in fs {
                        if *low {
                            held[*i].0 = true;
                        } else {
                            held[*i].1 = true;
                        }
                    }
                }
                ["br", "label", a] if last && next.as_deref() == Some(*a) => {}
                ["ret", t, v] if last => {
                    if !fpenv {
                        return Err(bad(line, "returns before the check of the floating-point environment"));
                    }
                    if let Some(i) = held.iter().position(|h| !(h.0 && h.1)) {
                        return Err(bad(line, &format!("returns before `{}` is checked against both ends of its @bounds", params[i].0)));
                    }
                    let p = ty(t).ok_or_else(|| bad(line, "returns no F32 or F64"))?;
                    root = Some(operand(&mut g, &regs, v, p).map_err(|e| bad(line, &e))?);
                }
                _ => return Err(bad(line, "is not an instruction the error model covers")),
            }
        }
    }
    g.root = root.ok_or_else(|| "the emitted LLVM function has no `ret`".to_string())?;
    Ok(g)
}

/// The marker the PTX backend writes before an inlined function's body.
pub const PTX_BEGIN: &str = "// [Y ERROR BOUND] begin";
/// The marker after it.
pub const PTX_END: &str = "// [Y ERROR BOUND] end";

/// The graph an inlined function computes, from its PTX between the
/// markers: `// [Y ERROR BOUND] begin NAME %r0 %r1 ...` (each parameter's
/// register) and `// [Y ERROR BOUND] end NAME %rk` (the result's). Right
/// after the begin marker come the `@bounds` checks: for each parameter `i`,
/// `setp.ltu` with `bounds[i].0` and `setp.gtu` with `bounds[i].1` (each
/// exactly that float; unordered, so a NaN traps), each followed by
/// `@%p trap;`.
pub fn read_ptx(text: &str, params: &[(String, Prec)], bounds: &[(f64, f64)]) -> Result<Graph, String> {
    let mut g = Graph::new(params.to_vec());
    let bad = |line: &str, why: &str| format!("the emitted PTX line `{}` {why}", line.trim());
    let mut regs: HashMap<String, usize> = HashMap::new();
    let mut root = None;
    let mut begun = false;
    let ty = |s: &str| match s {
        "f32" => Some(Prec::F32),
        "f64" => Some(Prec::F64),
        _ => None,
    };
    // The `@bounds` checks: each predicate's (parameter, low end?), the ends
    // a trap has established, and whether the checks are over.
    let mut preds: HashMap<String, (usize, bool)> = HashMap::new();
    let mut held = vec![(false, false); params.len()];
    let mut checking = true;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix(PTX_BEGIN) {
            let words: Vec<&str> = rest.split_whitespace().collect();
            if begun || words.len() != params.len() + 1 {
                return Err(bad(line, "is not the one begin marker naming every parameter's register"));
            }
            for (i, r) in words[1..].iter().enumerate() {
                regs.insert(r.to_string(), i);
            }
            begun = true;
            continue;
        }
        if let Some(rest) = line.strip_prefix(PTX_END) {
            if let Some(i) = held.iter().position(|h| !(h.0 && h.1)) {
                return Err(bad(line, &format!("comes before `{}` is checked against both ends of its @bounds", params[i].0)));
            }
            let words: Vec<&str> = rest.split_whitespace().collect();
            let r = words.get(1).ok_or_else(|| bad(line, "names no result register"))?;
            root = Some(*regs.get(*r).ok_or_else(|| bad(line, "names a register nothing set"))?);
            break;
        }
        if !begun {
            continue;
        }
        if line.starts_with("//") || line.starts_with(".loc") || line.starts_with("$L__") {
            continue;
        }
        let body = line.split("//").next().unwrap().trim().trim_end_matches(';');
        let (opcode, args) = match body.split_once(char::is_whitespace) {
            Some((o, a)) => (o, a.split(',').map(str::trim).collect::<Vec<_>>()),
            None => (body, Vec::new()),
        };
        let parts: Vec<&str> = opcode.split('.').collect();
        if checking {
            match (parts.as_slice(), args.as_slice()) {
                (["setp", cmp @ ("ltu" | "gtu"), t], [pr, x, c]) if ty(t).is_some() => {
                    let p = ty(t).unwrap();
                    let Some(i) = regs.get(*x).copied().filter(|i| *i < params.len() && params[*i].1 == p) else {
                        return Err(bad(line, "compares something other than a parameter's register"));
                    };
                    let low = *cmp == "ltu";
                    let want = if low { bounds[i].0 } else { bounds[i].1 };
                    let bits = match p {
                        Prec::F32 => c
                            .strip_prefix("0f")
                            .and_then(|h| u32::from_str_radix(h, 16).ok())
                            .map(|b| (f32::from_bits(b) as f64).to_bits()),
                        Prec::F64 => c.strip_prefix("0d").and_then(|h| u64::from_str_radix(h, 16).ok()),
                    };
                    if bits != Some(want.to_bits()) {
                        return Err(bad(
                            line,
                            &format!("compares `{}` with a number other than its @bounds end {:?}", params[i].0, want),
                        ));
                    }
                    preds.insert(pr.to_string(), (i, low));
                    continue;
                }
                _ => {}
            }
            // `@%p trap`: the guard reads as the opcode, `trap` as its argument.
            if let Some(pr) = opcode.strip_prefix('@') {
                if args.as_slice() == ["trap"] {
                    let Some((i, low)) = preds.remove(pr) else {
                        return Err(bad(line, "traps on a predicate that is not a @bounds check"));
                    };
                    if low {
                        held[i].0 = true;
                    } else {
                        held[i].1 = true;
                    }
                    continue;
                }
            }
            if let Some(i) = held.iter().position(|h| !(h.0 && h.1)) {
                return Err(bad(line, &format!("comes before `{}` is checked against both ends of its @bounds", params[i].0)));
            }
            checking = false;
        }
        let get = |regs: &HashMap<String, usize>, g: &Graph, r: &str, p: Prec| -> Result<usize, String> {
            let k = *regs.get(r).ok_or_else(|| format!("reads `{r}`, which nothing in the function set"))?;
            if g.prec(k) != p {
                return Err(format!("reads `{r}`, an {}, as an {}", g.prec(k).name(), p.name()));
            }
            Ok(k)
        };
        let node = match (parts.as_slice(), args.as_slice()) {
            (["mov", t], [d, src]) if ty(t).is_some() => {
                let p = ty(t).unwrap();
                if src.starts_with('%') {
                    let k = get(&regs, &g, src, p).map_err(|e| bad(line, &e))?;
                    regs.insert(d.to_string(), k);
                    continue;
                }
                let values = if let Some(h) = src.strip_prefix("0d").or_else(|| src.strip_prefix("0D")) {
                    if p != Prec::F64 {
                        return Err(bad(line, "moves an F64 constant into an F32"));
                    }
                    vec![u64::from_str_radix(h, 16).map_err(|_| bad(line, "has a malformed constant"))?]
                } else if let Some(h) = src.strip_prefix("0f").or_else(|| src.strip_prefix("0F")) {
                    if p != Prec::F32 {
                        return Err(bad(line, "moves an F32 constant into an F64"));
                    }
                    let b = u32::from_str_radix(h, 16).map_err(|_| bad(line, "has a malformed constant"))?;
                    vec![(f32::from_bits(b) as f64).to_bits()]
                } else {
                    // `ptxas` reads a decimal as an F64 and converts it to an
                    // F32 with a rounding the PTX ISA does not state.
                    return Err(bad(line, "has a decimal constant, whose rounding the PTX ISA does not state"));
                };
                Node::Const { prec: p, values, dec: None }
            }
            (["add", t] | ["add", "rn", t], [_, a, b]) if ty(t).is_some() => {
                let p = ty(t).unwrap();
                Node::Add(p, get(&regs, &g, a, p).map_err(|e| bad(line, &e))?, get(&regs, &g, b, p).map_err(|e| bad(line, &e))?)
            }
            (["sub", t] | ["sub", "rn", t], [_, a, b]) if ty(t).is_some() => {
                let p = ty(t).unwrap();
                Node::Sub(p, get(&regs, &g, a, p).map_err(|e| bad(line, &e))?, get(&regs, &g, b, p).map_err(|e| bad(line, &e))?)
            }
            (["mul", "rn", t], [_, a, b]) if ty(t).is_some() => {
                let p = ty(t).unwrap();
                Node::Mul(p, get(&regs, &g, a, p).map_err(|e| bad(line, &e))?, get(&regs, &g, b, p).map_err(|e| bad(line, &e))?)
            }
            (["fma", "rn", t], [_, a, b, c]) if ty(t).is_some() => {
                let p = ty(t).unwrap();
                Node::Fma(
                    p,
                    get(&regs, &g, a, p).map_err(|e| bad(line, &e))?,
                    get(&regs, &g, b, p).map_err(|e| bad(line, &e))?,
                    get(&regs, &g, c, p).map_err(|e| bad(line, &e))?,
                )
            }
            (["div", "approx", "f32"], [_, a, b]) => Node::DivApprox(
                get(&regs, &g, a, Prec::F32).map_err(|e| bad(line, &e))?,
                get(&regs, &g, b, Prec::F32).map_err(|e| bad(line, &e))?,
            ),
            (["div", "rn", t], [_, a, b]) if ty(t).is_some() => {
                let p = ty(t).unwrap();
                Node::Div(p, get(&regs, &g, a, p).map_err(|e| bad(line, &e))?, get(&regs, &g, b, p).map_err(|e| bad(line, &e))?)
            }
            (["neg", t], [_, a]) if ty(t).is_some() => {
                let p = ty(t).unwrap();
                Node::Neg(get(&regs, &g, a, p).map_err(|e| bad(line, &e))?)
            }
            (["cvt", "f64", "f32"], [_, a]) => Node::Ext(get(&regs, &g, a, Prec::F32).map_err(|e| bad(line, &e))?),
            (["cvt", "rn", "f32", "f64"], [_, a]) => Node::Trunc(get(&regs, &g, a, Prec::F64).map_err(|e| bad(line, &e))?),
            _ => return Err(bad(line, "is not an instruction the error model covers")),
        };
        let d = args.first().ok_or_else(|| bad(line, "has no destination"))?;
        let k = g.push(node, 0);
        regs.insert(d.to_string(), k);
    }
    if !begun {
        return Err("the PTX has no begin marker for the function".to_string());
    }
    g.root = root.ok_or_else(|| "the PTX has no end marker for the function".to_string())?;
    Ok(g)
}

/// Whether `emitted` computes what `model` does, node for node from the
/// result back; `Err` describes the first difference.
pub fn same(model: &Graph, emitted: &Graph) -> Result<(), String> {
    fn go(m: &Graph, e: &Graph, a: usize, b: usize, memo: &mut HashMap<(usize, usize), bool>) -> Result<(), String> {
        if memo.get(&(a, b)) == Some(&true) {
            return Ok(());
        }
        let differ = || format!("the model has {} where the backend emitted {}", m.describe(a), e.describe(b));
        let ok = match (&m.nodes[a], &e.nodes[b]) {
            (Node::Input(i), Node::Input(j)) => i == j,
            (Node::Const { prec: p, values: v, .. }, Node::Const { prec: q, values: w, .. }) => {
                let (mut v, mut w) = (v.clone(), w.clone());
                v.sort();
                w.sort();
                p == q && v == w
            }
            (Node::Neg(x), Node::Neg(y)) | (Node::Ext(x), Node::Ext(y)) | (Node::Trunc(x), Node::Trunc(y)) => {
                go(m, e, *x, *y, memo)?;
                true
            }
            (Node::Add(p, x1, x2), Node::Add(q, y1, y2))
            | (Node::Sub(p, x1, x2), Node::Sub(q, y1, y2))
            | (Node::Mul(p, x1, x2), Node::Mul(q, y1, y2))
            | (Node::Div(p, x1, x2), Node::Div(q, y1, y2)) => {
                if p != q {
                    return Err(differ());
                }
                go(m, e, *x1, *y1, memo)?;
                go(m, e, *x2, *y2, memo)?;
                true
            }
            (Node::DivApprox(x1, x2), Node::DivApprox(y1, y2)) => {
                go(m, e, *x1, *y1, memo)?;
                go(m, e, *x2, *y2, memo)?;
                true
            }
            (Node::Fma(p, x1, x2, x3), Node::Fma(q, y1, y2, y3)) => {
                if p != q {
                    return Err(differ());
                }
                go(m, e, *x1, *y1, memo)?;
                go(m, e, *x2, *y2, memo)?;
                go(m, e, *x3, *y3, memo)?;
                true
            }
            _ => false,
        };
        if !ok {
            return Err(differ());
        }
        memo.insert((a, b), true);
        Ok(())
    }
    go(model, emitted, model.root, emitted.root, &mut HashMap::new())
}

// ───────────────────────────── the statement ─────────────────────────────

/// What a term of the statement says, for a message.
struct Term {
    what: String,
    expr: ProveExpr,
}

fn sp() -> Span {
    Span { line: 0, col: 0 }
}
fn num(s: &str) -> ProveExpr {
    match s.strip_prefix('-') {
        Some(d) => ProveExpr::Neg(Box::new(ProveExpr::Num(real_text(d), sp()))),
        None => ProveExpr::Num(real_text(s), sp()),
    }
}

/// A decimal as a Y literal: a whole number too long for an I64 literal
/// gets `.0`, which makes it a float literal with the same value.
fn real_text(s: &str) -> String {
    let digits = s.strip_prefix('-').unwrap_or(s);
    if !digits.contains('.') && digits.len() > 18 {
        format!("{s}.0")
    } else {
        s.to_string()
    }
}
fn nm(s: &str) -> ProveExpr {
    ProveExpr::Name(s.to_string(), sp())
}
fn bin(op: char, a: ProveExpr, b: ProveExpr) -> ProveExpr {
    ProveExpr::Bin(op, Box::new(a), Box::new(b))
}
fn call(f: &str, args: Vec<ProveExpr>) -> ProveExpr {
    ProveExpr::Call(f.to_string(), args, sp())
}
fn abs(a: ProveExpr) -> ProveExpr {
    call("abs", vec![a])
}
/// `2^-n`, exactly.
fn two_to_minus(n: u32) -> ProveExpr {
    call("pow", vec![num("0.5"), num(&n.to_string())])
}
fn add_opt(a: Option<ProveExpr>, b: Option<ProveExpr>) -> Option<ProveExpr> {
    match (a, b) {
        (Some(a), Some(b)) => Some(bin('+', a, b)),
        (a, None) => a,
        (None, b) => b,
    }
}
fn mul_opt(a: ProveExpr, b: Option<ProveExpr>) -> Option<ProveExpr> {
    b.map(|b| bin('*', a, b))
}

/// The statement that proves `bound` for graph `g` with parameters `params`
/// (name, precision, low end, high end): `max(terms) <= 0` over the box, with
/// each term's meaning.
fn statement(
    g: &Graph,
    params: &[(String, Prec, String, String)],
    abs_bound: Option<&str>,
    rel_bound: Option<&str>,
    name: &str,
    line: usize,
) -> (ProveDecl, Vec<Term>) {
    // A prefix no parameter starts with.
    let mut prefix = "y_eb_".to_string();
    while params.iter().any(|(n, ..)| n.starts_with(&prefix)) {
        prefix.insert(0, 'y');
    }
    let mut lets: Vec<(String, ProveExpr)> = Vec::new();
    let mut terms: Vec<Term> = Vec::new();
    // Per node: the name of its exact value, and of its error bound (None:
    // exactly 0).
    let mut v: Vec<String> = Vec::new();
    let mut e: Vec<Option<String>> = Vec::new();
    let define = |lets: &mut Vec<(String, ProveExpr)>, n: String, x: ProveExpr| {
        lets.push((n.clone(), x));
        n
    };
    for (k, node) in g.nodes.iter().enumerate() {
        let vn = format!("{prefix}v{k}");
        let en = format!("{prefix}e{k}");
        let ev = |j: usize| -> Option<ProveExpr> { e[j].as_ref().map(|s| nm(s)) };
        let vv = |j: usize| nm(&v[j]);
        let at = if g.lines[k] > 0 { format!(" at line {}", g.lines[k]) } else { String::new() };
        // The exact value, and the error of the operation's exact result on
        // the computed operands before it is rounded (`pre`), for the
        // operations that round.
        let (value, err): (ProveExpr, Option<ProveExpr>) = match node {
            Node::Input(i) => (nm(&params[*i].0), None),
            Node::Const { values, dec, .. } => {
                let d = dec.clone().expect("a model's constant has its decimal");
                let mut err: Option<ProveExpr> = None;
                for b in values {
                    let c = exact_decimal(f64::from_bits(*b));
                    if crate::prove::decimal_cmp(&c, &d) == std::cmp::Ordering::Equal {
                        continue;
                    }
                    // Exactly, so the prover rounds the difference once
                    // rather than each decimal.
                    let t = num(&abs_decimal_diff(&c, &d));
                    err = Some(match err {
                        None => t,
                        Some(x) => call("max", vec![x, t]),
                    });
                }
                (num(&d), err)
            }
            Node::Neg(a) => (ProveExpr::Neg(Box::new(vv(*a))), ev(*a)),
            Node::Ext(a) => (vv(*a), ev(*a)),
            Node::Trunc(a) | Node::Add(_, a, _) | Node::Sub(_, a, _) | Node::Mul(_, a, _) | Node::Div(_, a, _)
            | Node::DivApprox(a, _) | Node::Fma(_, a, ..) => {
                let p = g.prec(k);
                let (value, pre, what) = match node {
                    Node::Trunc(_) => (vv(*a), ev(*a), "the rounding to F32"),
                    Node::Add(_, _, b) => (bin('+', vv(*a), vv(*b)), add_opt(ev(*a), ev(*b)), "the `+`"),
                    Node::Sub(_, _, b) => (bin('-', vv(*a), vv(*b)), add_opt(ev(*a), ev(*b)), "the `-`"),
                    Node::Mul(_, _, b) => {
                        let p = add_opt(
                            add_opt(mul_opt(abs(vv(*a)), ev(*b)), mul_opt(abs(vv(*b)), ev(*a))),
                            ev(*a).and_then(|x| mul_opt(x, ev(*b))),
                        );
                        (bin('*', vv(*a), vv(*b)), p, "the `*`")
                    }
                    Node::Fma(_, _, b, c) => {
                        let p = add_opt(
                            add_opt(
                                add_opt(mul_opt(abs(vv(*a)), ev(*b)), mul_opt(abs(vv(*b)), ev(*a))),
                                ev(*a).and_then(|x| mul_opt(x, ev(*b))),
                            ),
                            ev(*c),
                        );
                        (bin('+', bin('*', vv(*a), vv(*b)), vv(*c)), p, "the fused multiply-add")
                    }
                    Node::Div(_, _, b) | Node::DivApprox(_, b) => {
                        let approx = matches!(node, Node::DivApprox(..));
                        // The divisor's computed value keeps away from 0
                        // (and, for div.approx.f32, inside [2^-126, 2^126]).
                        let room = match ev(*b) {
                            Some(eb) => bin('-', abs(vv(*b)), eb),
                            None => abs(vv(*b)),
                        };
                        let least = if approx { two_to_minus(126) } else { two_to_minus(1074) };
                        terms.push(Term {
                            what: if approx {
                                format!("the divisor of `/`{at} keeps a magnitude of at least 2^-126, where div.approx.f32 is within 2 ulp")
                            } else {
                                format!("the divisor of `/`{at} keeps away from 0")
                            },
                            expr: bin('-', least, room.clone()),
                        });
                        if approx {
                            let most = match ev(*b) {
                                Some(eb) => bin('+', abs(vv(*b)), eb),
                                None => abs(vv(*b)),
                            };
                            terms.push(Term {
                                what: format!("the divisor of `/`{at} keeps a magnitude of at most 2^126, where div.approx.f32 is within 2 ulp"),
                                expr: bin('-', most, call("pow", vec![num("2"), num("126")])),
                            });
                        }
                        let top = add_opt(mul_opt(abs(vv(*b)), ev(*a)), mul_opt(abs(vv(*a)), ev(*b)));
                        let p = top.map(|t| bin('/', t, bin('*', abs(vv(*b)), room)));
                        (bin('/', vv(*a), vv(*b)), p, "the `/`")
                    }
                    _ => unreachable!(),
                };
                let vname = define(&mut lets, vn.clone(), value);
                let pre_name = pre.map(|x| define(&mut lets, format!("{prefix}p{k}"), x));
                let mag = match &pre_name {
                    Some(pn) => bin('+', abs(nm(&vname)), nm(pn)),
                    None => abs(nm(&vname)),
                };
                let (rel, floor, limit) = match node {
                    // 2 ulp, read the widest way (see the module comment).
                    Node::DivApprox(..) => (
                        bin('*', num("3"), two_to_minus(23)),
                        bin('*', num("3"), two_to_minus(149)),
                        call("pow", vec![num("2"), num("127")]),
                    ),
                    _ => (two_to_minus(p.unit()), two_to_minus(p.half_sub()), num(&exact_decimal(p.max()))),
                };
                terms.push(Term {
                    what: format!("{what}{at} cannot overflow {}", if matches!(node, Node::DivApprox(..)) { "2^127".to_string() } else { format!("{}'s largest value", p.name()) }),
                    expr: bin('-', mag.clone(), limit),
                });
                let err = bin('+', bin('*', rel, mag), floor);
                let err = match &pre_name {
                    Some(pn) => bin('+', nm(pn), err),
                    None => err,
                };
                v.push(vname);
                e.push(Some(define(&mut lets, en, err)));
                continue;
            }
        };
        v.push(define(&mut lets, vn, value));
        e.push(err.map(|x| define(&mut lets, en, x)));
    }
    let r = g.root;
    let er = e[r].as_ref().map(|s| nm(s)).unwrap_or_else(|| num("0"));
    if let Some(a) = abs_bound {
        terms.insert(0, Term { what: format!("the bound abs = {a}"), expr: bin('-', er.clone(), num(a)) });
    }
    if let Some(rb) = rel_bound {
        let at = if abs_bound.is_some() { 1 } else { 0 };
        terms.insert(
            at,
            Term { what: format!("the bound rel = {rb}"), expr: bin('-', er, bin('*', num(rb), abs(nm(&v[r])))) },
        );
    }
    let mut lhs = terms[0].expr.clone();
    for t in &terms[1..] {
        lhs = call("max", vec![lhs, t.expr.clone()]);
    }
    let decl = ProveDecl {
        name: name.to_string(),
        vars: params.iter().map(|(n, _, lo, hi)| (n.clone(), real_text(lo), real_text(hi))).collect(),
        lets,
        lhs,
        rel: ProveRel::Le,
        rhs: num("0"),
        span: Span { line, col: 1 },
        end_line: line,
    };
    (decl, terms)
}

// ───────────────────────────── other backends ─────────────────────────────

/// The first function with `@error_bound` (`Line N: function `f``), for a
/// backend that refuses them.
pub fn first_use(prog: &crate::ast::Program) -> Option<String> {
    fn find(items: &[crate::ast::Item]) -> Option<String> {
        for item in items {
            match item {
                crate::ast::Item::Func(f) if f.error_bound.is_some() => {
                    return Some(format!("Line {}: function `{}`", f.span.line, f.name))
                }
                crate::ast::Item::Module(m) => {
                    if let Some(s) = find(&m.items) {
                        return Some(s);
                    }
                }
                _ => {}
            }
        }
        None
    }
    find(&prog.items)
}

/// Why `flag` refuses a function with `@error_bound`.
pub fn backend_refusal(flag: &str, site: &str) -> String {
    format!(
        "{site} has @error_bound, and {flag} does not prove error bounds. They are proved for the \
         code of the LLVM backend (the default, --emit-llvm and --jit) and of --emit-ptx (each \
         call from a kernel)."
    )
}

// ───────────────────────────── the proof ─────────────────────────────

/// A proved bound.
#[derive(Debug, Clone)]
pub struct Proved {
    pub function: String,
    pub backend: Backend,
    pub pieces: u64,
    pub leaves: u64,
    pub seconds: f64,
    pub what: String,
    /// The Gappa script written with `--emit-gappa`.
    pub gappa: Option<std::path::PathBuf>,
}

// ───────────────────────────── Gappa ─────────────────────────────

/// With `--emit-gappa`: the program's path without its extension; each
/// proved bound writes `<stem>.<function>.<llvm|ptx>.g`.
static GAPPA: std::sync::Mutex<Option<std::path::PathBuf>> = std::sync::Mutex::new(None);

/// Write a Gappa script beside the program for each bound proved after
/// this call (`--emit-gappa`), or stop writing them (`None`).
pub fn set_gappa(stem: Option<std::path::PathBuf>) {
    *GAPPA.lock().unwrap_or_else(|e| e.into_inner()) = stem;
}

/// `x` (finite) as Gappa's exact binary literal `MbE` (M * 2^E).
fn gappa_number(x: f64) -> String {
    if x == 0.0 {
        return "0".to_string();
    }
    let bits = x.abs().to_bits();
    let be = (bits >> 52) as i64;
    let frac = bits & ((1u64 << 52) - 1);
    let (mut m, mut e) = if be == 0 { (frac, -1074) } else { (frac | (1u64 << 52), be - 1075) };
    let z = m.trailing_zeros();
    m >>= z;
    e += z as i64;
    format!("{}{m}b{e}", if x < 0.0 { "-" } else { "" })
}

/// A Gappa script stating `f`'s `@error_bound` for the computation the
/// error model gives for `backend` (the one `conforms` checks against the
/// emitted code): Gappa proves it, or not, by its own rules for IEEE
/// rounding, independently of Y's error formulas and prover.
pub fn gappa_script(f: &FuncDecl, backend: Backend) -> Result<String, String> {
    use std::fmt::Write as _;
    let attr = f.error_bound.as_ref().expect("a function with @error_bound");
    let params = parameters(f)?;
    let g = model(f, backend)?;
    let r = |p: Prec| if p == Prec::F32 { "r32" } else { "r64" };
    let mut s = String::new();
    let _ = writeln!(s, "# @error_bound on `{}` (line {}), {}.", f.name, f.span.line, backend.label());
    let _ = writeln!(s, "# n_k: what instruction k computes, as Y's error model reads the emitted code;");
    let _ = writeln!(s, "# m_k: its exact value (each literal the decimal written). Gappa's formats");
    let _ = writeln!(s, "# have no largest value: Y proves separately that no result overflows.");
    let _ = writeln!(s, "@r64 = float<ieee_64, ne>;\n@r32 = float<ieee_32, ne>;");
    let mut hyps: Vec<String> = Vec::new();
    for (i, (name, p, lo, hi)) in params.iter().enumerate() {
        let _ = writeln!(s, "x{i} = {}(in_{name});  # parameter `{name}`, an {}", r(*p), p.name());
        hyps.push(format!("x{i} in [{lo}, {hi}]"));
    }
    // Each node's names for its computed and exact value; a parameter is
    // its own exact value, and an expression written before keeps its name
    // (Gappa warns when two names have one definition).
    let mut nn: Vec<String> = Vec::new();
    let mut mm: Vec<String> = Vec::new();
    let mut seen: HashMap<String, String> = HashMap::new();
    let mut approx: Vec<(usize, usize, String)> = Vec::new();
    for (k, node) in g.nodes.iter().enumerate() {
        if let Node::Input(i) = node {
            nn.push(format!("x{i}"));
            mm.push(format!("x{i}"));
            continue;
        }
        let (n, m) = match node {
            Node::Input(_) => unreachable!(),
            Node::Const { values, dec, .. } => {
                let d = dec.clone().expect("a model's constant has its decimal");
                let v = f64::from_bits(values[0]);
                // A literal its float holds exactly is one number.
                let n = gappa_number(v);
                let m = if crate::prove::decimal_cmp(&exact_decimal(v), &d) == std::cmp::Ordering::Equal { n.clone() } else { d };
                (n, m)
            }
            Node::Neg(a) => (format!("-{}", nn[*a]), format!("-{}", mm[*a])),
            Node::Ext(a) => (nn[*a].clone(), mm[*a].clone()),
            Node::Trunc(a) => (format!("r32({})", nn[*a]), mm[*a].clone()),
            Node::Add(p, a, b) => (format!("{}({} + {})", r(*p), nn[*a], nn[*b]), format!("{} + {}", mm[*a], mm[*b])),
            Node::Sub(p, a, b) => (format!("{}({} - {})", r(*p), nn[*a], nn[*b]), format!("{} - {}", mm[*a], mm[*b])),
            Node::Mul(p, a, b) => (format!("{}({} * {})", r(*p), nn[*a], nn[*b]), format!("{} * {}", mm[*a], mm[*b])),
            Node::Div(p, a, b) => (format!("{}({} / {})", r(*p), nn[*a], nn[*b]), format!("{} / {}", mm[*a], mm[*b])),
            Node::Fma(p, a, b, c) => (
                format!("{}({} * {} + {})", r(*p), nn[*a], nn[*b], nn[*c]),
                format!("{} * {} + {}", mm[*a], mm[*b], mm[*c]),
            ),
            Node::DivApprox(a, b) => {
                // The ISA's 2 ulp, taken as Y's error model takes it: within
                // 3 * 2^-23 of the exact quotient of the operands, times its
                // magnitude, plus 3 * 2^-149. The rewriting hint below tells
                // Gappa how the error splits.
                let qt = format!("{} / {}", nn[*a], nn[*b]);
                let q = match seen.get(&qt) {
                    Some(q) => q.clone(),
                    None => {
                        let q = format!("q{k}");
                        let _ = writeln!(s, "{q} = {qt};");
                        seen.insert(qt, q.clone());
                        q
                    }
                };
                hyps.push(format!("d{k} in [-3b-23, 3b-23]"));
                hyps.push(format!("f{k} in [-3b-149, 3b-149]"));
                let n = format!("{q} + {q} * d{k} + f{k}");
                approx.push((k, *b, q));
                (n, format!("{} / {}", mm[*a], mm[*b]))
            }
        };
        for (text, prefix, names) in [(n, "n", &mut nn), (m, "m", &mut mm)] {
            let bare = text.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                && text.starts_with(|c: char| c.is_ascii_alphabetic());
            let name = if bare {
                text
            } else if let Some(name) = seen.get(&text) {
                name.clone()
            } else {
                let name = format!("{prefix}{k}");
                let _ = writeln!(s, "{name} = {text};");
                seen.insert(text, name.clone());
                name
            };
            names.push(name);
        }
    }
    let root = g.root;
    let (nr, mr) = (&nn[root], &mm[root]);
    let mut goals = Vec::new();
    if let Some(a) = &attr.abs {
        goals.push(format!("|{nr} - {mr}| <= {a}"));
    }
    if let Some(rb) = &attr.rel {
        goals.push(format!("({nr} - {mr}) / {mr} in [-{rb}, {rb}]"));
    }
    let _ = writeln!(s, "{{ {} ->\n  {} }}", hyps.join(" /\\ "), goals.join(" /\\ "));
    // Gappa must prove the conditions of each rewriting: both divisors are
    // not 0.
    for (k, b, q) in approx {
        let _ = writeln!(
            s,
            "{} - {} -> ({q} - {}) + {q} * d{k} + f{k} {{ {} <> 0, {} <> 0 }};",
            nn[k], mm[k], mm[k], nn[b], mm[b]
        );
    }
    // A hint: Gappa splits the range of every parameter (the last first),
    // into at most 4,096 pieces in all where it needs to, which its bounds
    // near cancellations and quotients often need. (Of the three forms tried
    // on the tests' functions, this one proved all of them fastest.) Past 12
    // parameters only the last 12 are split, in two.
    let n = params.len();
    let parts = match n {
        0 => 0,
        1 => 256,
        2 => 32,
        3 => 16,
        4 => 8,
        // The most parts p with p^n at most 4,096, and at least 2.
        _ => (2..=8u32).rev().find(|p| (*p as f64).powi(n as i32) <= 4096.0).unwrap_or(2),
    };
    if parts > 0 {
        let vars: Vec<String> = (0..n).rev().take(12).map(|i| format!("x{i} in {parts}")).collect();
        let _ = writeln!(s, "$ {};", vars.join(", "));
    }
    Ok(s)
}

/// The `--prove-...=` options of this compile (`set_options`).
static OPTIONS: std::sync::Mutex<Option<crate::prove::Options>> = std::sync::Mutex::new(None);

/// The limits, threads and split rule of `--prove-depth=`, `--prove-boxes=`,
/// `--prove-seconds=`, `--prove-threads=` and `--prove-split=`, for the
/// error bounds proved after this call.
pub fn set_options(o: &crate::prove::Options) {
    *OPTIONS.lock().unwrap_or_else(|e| e.into_inner()) = Some(*o);
}

/// The prover's options for an error bound: those of `set_options` (a prove
/// block's defaults if none), on the CPU, with no Lean file.
fn options() -> crate::prove::Options {
    let mut o = OPTIONS.lock().unwrap_or_else(|e| e.into_inner()).unwrap_or_default();
    o.devices = Some(crate::prove::Devices::Cpu);
    o.lean = false;
    o
}

/// Runs the prover on `d` on a thread of its own: it compiles a Y program
/// with the CPU JIT, and the compiler's per-thread state must not be the
/// state of the compile that asked.
fn run(d: ProveDecl, o: crate::prove::Options) -> Result<crate::prove::Proof, String> {
    std::thread::Builder::new()
        .name("y-error-bound".into())
        .stack_size(64 << 20)
        .spawn(move || {
            let p = crate::prove::plan(&d)?;
            crate::prove::prove(&p, &o)
        })
        .map_err(|e| format!("the prover's thread could not start: {e}"))?
        .join()
        .map_err(|_| "the prover stopped with a panic".to_string())?
}

impl Proved {
    /// One line for the compiler's output.
    pub fn report(&self) -> String {
        let gappa = self.gappa.as_ref().map_or(String::new(), |p| format!("; Gappa script {}", p.display()));
        format!(
            "@error_bound on `{}` proved for {}: {} ({} pieces, {:.3} s){gappa}",
            self.function,
            self.backend.label(),
            self.what,
            self.pieces,
            self.seconds
        )
    }
}

fn not_proved(f: &FuncDecl, backend: Backend) -> String {
    format!("Line {}: @error_bound on `{}` is not proved for {}", f.span.line, f.name, backend.label())
}

/// Whether `emitted` (the LLVM function, or the PTX of one inlined call) is
/// the computation the error model gives for `f` on `backend`.
pub fn conforms(f: &FuncDecl, backend: Backend, emitted: &str) -> Result<(), String> {
    let head = not_proved(f, backend);
    let params = parameters(f)?;
    let m = model(f, backend)?;
    let ps: Vec<(String, Prec)> = params.iter().map(|(n, p, ..)| (n.clone(), *p)).collect();
    let mut bounds = Vec::new();
    for (n, p, lo, hi) in &params {
        let b = float_bounds(*p, lo, hi)
            .ok_or_else(|| format!("{head}: the `@bounds({lo}, {hi})` of `{n}` holds no {}", p.name()))?;
        bounds.push(b);
    }
    let e = match backend {
        Backend::Llvm => read_llvm(emitted, &ps, &bounds),
        Backend::Ptx => read_ptx(emitted, &ps, &bounds),
    }
    .map_err(|why| format!("{head}: the error model does not cover the emitted code: {why}"))?;
    same(&m, &e).map_err(|why| format!("{head}: the emitted code is not the computation the error model describes: {why}"))
}

/// Proves `f`'s `@error_bound` for the computation the error model gives
/// for `backend` (which `conforms` checks against the emitted code).
pub fn prove_bound(f: &FuncDecl, backend: Backend) -> Result<Proved, String> {
    let attr = f.error_bound.as_ref().expect("a function with @error_bound");
    let head = not_proved(f, backend);
    let params = parameters(f)?;
    let m = model(f, backend)?;
    let name = format!("{}_{}", f.name, backend.short());
    let (decl, terms) = statement(&m, &params, attr.abs.as_deref(), attr.rel.as_deref(), &name, f.span.line);
    let what = [
        attr.abs.as_ref().map(|a| format!("|computed - exact| <= {a}")),
        attr.rel.as_ref().map(|r| format!("|computed - exact| <= {r} |exact|")),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>()
    .join(" and ");
    match run(decl.clone(), options()) {
        Ok(p) => {
            let stem = GAPPA.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let gappa = match stem {
                None => None,
                Some(stem) => {
                    let path = std::path::PathBuf::from(format!("{}.{}.{}.g", stem.display(), f.name, backend.short()));
                    let text = gappa_script(f, backend)?;
                    std::fs::write(&path, text)
                        .map_err(|e| format!("{head}: proved, but the Gappa script could not be written to {}: {e}", path.display()))?;
                    Some(path)
                }
            };
            Ok(Proved { function: f.name.clone(), backend, pieces: p.boxes, leaves: p.leaves, seconds: p.seconds, what, gappa })
        }
        Err(whole) => {
            let reason = |m: &str| -> String {
                let r = m.split_once(": not proved").map_or(m, |x| x.1).trim_start_matches(':').trim();
                r.replace(
                    "the statement is false. At every point of the piece",
                    "the bound the analysis gives fails on the whole piece (the error itself may not)",
                )
                .replace("lhs - rhs", "the condition's value")
            };
            // Which conditions fail on their own, each with smaller limits.
            let mut o = options();
            o.limits.boxes = o.limits.boxes.min(200_000);
            o.limits.seconds = o.limits.seconds.min(10.0);
            let mut failed = Vec::new();
            for t in &terms {
                let mut d = decl.clone();
                d.lhs = t.expr.clone();
                if let Err(why) = run(d, o) {
                    failed.push(format!("{}: {}", t.what, reason(&why)));
                }
            }
            if failed.is_empty() {
                Err(format!("{head}: {}", reason(&whole)))
            } else {
                Err(format!("{head}: not proved: {}", failed.join("\n  and: ")))
            }
        }
    }
}

/// `conforms`, then `prove_bound`.
pub fn check(f: &FuncDecl, backend: Backend, emitted: &str) -> Result<Proved, String> {
    conforms(f, backend, emitted)?;
    prove_bound(f, backend)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimals_are_exact() {
        assert_eq!(exact_decimal(0.5), "0.5");
        assert_eq!(exact_decimal(-3.0), "-3");
        assert_eq!(exact_decimal(0.1), "0.1000000000000000055511151231257827021181583404541015625");
        assert_eq!(exact_decimal(f64::from_bits(1)).len(), 2 + 1074);
        assert_eq!(exact_decimal(1024.0), "1024");
        assert_eq!(plain_decimal("1e-15").as_deref(), Some("0.000000000000001"));
        assert_eq!(plain_decimal("2.50E3").as_deref(), Some("2500"));
        assert_eq!(plain_decimal("0.0100").as_deref(), Some("0.01"));
        assert_eq!(plain_decimal("007").as_deref(), Some("7"));
        assert_eq!(plain_decimal("1.").as_deref(), None);
        assert_eq!(plain_decimal("e5").as_deref(), None);
        assert_eq!(
            abs_decimal_diff("0.1000000000000000055511151231257827021181583404541015625", "0.1"),
            "0.0000000000000000055511151231257827021181583404541015625"
        );
        assert_eq!(abs_decimal_diff("0.1", "0.1000000000000000055511151231257827021181583404541015625"), "0.0000000000000000055511151231257827021181583404541015625");
        assert_eq!(abs_decimal_diff("-331.4", "-331.39999999999997726263245567679405212402343750"), "0.0000000000000227373675443232059478759765625");
        assert_eq!(abs_decimal_diff("-2.5", "1.25"), "3.75");
        assert_eq!(abs_decimal_diff("1000", "999.999"), "0.001");
        assert_eq!(abs_decimal_diff("0", "-0.5"), "0.5");
        assert_eq!(abs_decimal_diff("7", "7"), "0");
        assert_eq!(plain_decimal("1e").as_deref(), None);
    }

    /// Each operation's error formula covers the worst case for operands with
    /// errors of any size. The statement's formulas for one operation are
    /// evaluated at chosen operand values and errors and compared with the
    /// largest error found by trying every operand at both ends of its error,
    /// a different method from the formula's. The values are dyadic, so every
    /// step is exact in F64. On inputs a function can reach, the second-order
    /// terms (`e_a e_b`, `|b| - e_b` in a divisor, `|v| + p` in a rounding)
    /// are far below a bound's other terms, so no measured error shows them;
    /// here each is a large part of the worst case.
    #[test]
    fn each_error_formula_covers_its_worst_case_operands() {
        use crate::ast::ProveExpr as X;
        fn eval(x: &X, env: &HashMap<String, f64>) -> f64 {
            match x {
                X::Name(n, _) => *env.get(n).unwrap_or_else(|| panic!("no value for {n}")),
                X::Num(s, _) => s.parse().unwrap(),
                X::Neg(a) => -eval(a, env),
                X::Bin(op, a, b) => {
                    let (a, b) = (eval(a, env), eval(b, env));
                    match op {
                        '+' => a + b,
                        '-' => a - b,
                        '*' => a * b,
                        '/' => a / b,
                        _ => panic!("operator {op}"),
                    }
                }
                X::Call(f, args, _) => {
                    let v: Vec<f64> = args.iter().map(|a| eval(a, env)).collect();
                    match f.as_str() {
                        "abs" => v[0].abs(),
                        "max" => v[0].max(v[1]),
                        "pow" => v[0].powi(v[1] as i32),
                        _ => panic!("function {f}"),
                    }
                }
            }
        }
        // (operation, the parameters' precision, each operand's value and
        // error bound)
        let cases: &[(&str, Prec, [(f64, f64); 3])] = &[
            ("+", Prec::F64, [(1.5, 0.25), (-0.75, 0.5), (0.0, 0.0)]),
            ("-", Prec::F32, [(1.5, 0.25), (-0.75, 0.5), (0.0, 0.0)]),
            ("*", Prec::F64, [(1.5, 0.5), (-0.75, 0.25), (0.0, 0.0)]),
            ("*", Prec::F32, [(-1.5, 0.5), (-0.75, 0.25), (0.0, 0.0)]),
            ("/", Prec::F64, [(1.5, 0.5), (0.75, 0.25), (0.0, 0.0)]),
            ("/", Prec::F32, [(-1.5, 0.5), (-0.75, 0.25), (0.0, 0.0)]),
            ("fma", Prec::F64, [(1.5, 0.5), (-0.75, 0.25), (0.5, 0.125)]),
            ("fma", Prec::F32, [(1.5, 0.5), (0.75, 0.25), (-0.5, 0.125)]),
            ("trunc", Prec::F64, [(1.5, 0.25), (0.0, 0.0), (0.0, 0.0)]),
            ("div.approx", Prec::F32, [(1.5, 0.5), (0.75, 0.25), (0.0, 0.0)]),
        ];
        for (what, prec, ops) in cases {
            // Three rounded sums of parameters, so each operand has an
            // error; then the operation on them.
            let names: Vec<(String, Prec)> = (0..6).map(|i| (format!("x{i}"), *prec)).collect();
            let params: Vec<(String, Prec, String, String)> =
                names.iter().map(|(n, p)| (n.clone(), *p, "-1".to_string(), "1".to_string())).collect();
            let mut g = Graph::new(names);
            let a = g.push(Node::Add(*prec, 0, 1), 1);
            let b = g.push(Node::Add(*prec, 2, 3), 1);
            let c = g.push(Node::Add(*prec, 4, 5), 1);
            let node = match *what {
                "+" => Node::Add(*prec, a, b),
                "-" => Node::Sub(*prec, a, b),
                "*" => Node::Mul(*prec, a, b),
                "/" => Node::Div(*prec, a, b),
                "fma" => Node::Fma(*prec, a, b, c),
                "trunc" => Node::Trunc(a),
                "div.approx" => Node::DivApprox(a, b),
                _ => unreachable!(),
            };
            let k = g.push(node, 2);
            g.root = k;
            let (decl, _) = statement(&g, &params, Some("1"), None, "t", 1);
            let let_of = |n: String| decl.lets.iter().find(|(m, _)| *m == n).unwrap_or_else(|| panic!("no let {n}")).1.clone();
            let mut env = HashMap::new();
            for (j, (v, e)) in [a, b, c].iter().zip(ops.iter()) {
                env.insert(format!("y_eb_v{j}"), *v);
                env.insert(format!("y_eb_e{j}"), *e);
            }
            // The error of the exact operation on the computed operands.
            let f = |x: f64, y: f64, z: f64| match *what {
                "+" => x + y,
                "-" => x - y,
                "*" => x * y,
                "/" | "div.approx" => x / y,
                "fma" => x * y + z,
                _ => x,
            };
            let [(va, ea), (vb, eb), (vc, ec)] = *ops;
            let mut worst: f64 = 0.0;
            for s in 0..8 {
                let sign = |i: u32| if s >> i & 1 == 1 { 1.0 } else { -1.0 };
                let d = f(va + sign(0) * ea, vb + sign(1) * eb, vc + sign(2) * ec) - f(va, vb, vc);
                worst = worst.max(d.abs());
            }
            let p = eval(&let_of(format!("y_eb_p{k}")), &env);
            assert!(worst > 0.0 && p >= worst, "{what} ({prec:?}): the formula gives {p}, an operand at the ends of its error {worst}");
            // The rounding after it: a computed exact result `z` within `p`
            // of `v` rounds to within `rel |z|` of `z`, and `|z|` reaches
            // `|v| + p`. F32's `rel` is coarse enough to see the `p` in it
            // exactly in F64; for F64 only the first-order term is checked.
            let (pv, vv) = (1.0, if g.prec(k) == Prec::F32 { 0.5 } else { 536870912.0 });
            env.insert(format!("y_eb_p{k}"), pv);
            env.insert(format!("y_eb_v{k}"), vv);
            let e = eval(&let_of(format!("y_eb_e{k}")), &env);
            let want = match (*what, g.prec(k)) {
                ("div.approx", _) => pv + 3.0 * 2f64.powi(-23) * (vv + pv),
                (_, Prec::F32) => pv + 2f64.powi(-24) * (vv + pv),
                _ => pv + 2f64.powi(-53) * vv,
            };
            assert!(e >= want, "{what} ({prec:?}): the rounding's bound is {e}, at least {want} is needed");
        }
    }

    #[test]
    fn float_bounds_hold_the_decimals() {
        let (lo, hi) = float_bounds(Prec::F32, "0.1", "0.2").unwrap();
        assert!(lo >= 0.1 && (((lo as f32).next_down()) as f64) < 0.1 && hi <= 0.2 && ((hi as f32).next_up() as f64) > 0.2);
        let (lo, hi) = float_bounds(Prec::F64, "-1", "2.5").unwrap();
        assert_eq!((lo, hi), (-1.0, 2.5));
    }
}
