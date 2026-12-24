//! `Interval` and `Tribool` in kernels (`crate::interval` has the rules,
//! `crate::interval::ops` the operations).
//!
//! An interval lives in two `.f64` registers (low end, high end), held in
//! `iv_vars` by name; a `Tribool` in one `.u32` register holding 0 (false),
//! 1 (true) or 2 (unknown), held in `tri_vars`. Neither is ever in
//! `variables`, so no scalar path can read one as a single register: an
//! interval or Tribool value anywhere but a `let`, an assignment or an
//! argument of an interval built-in is refused.
//!
//! **Rounding.** Each end is one instruction with its own rounding:
//! `add.rm.f64` for a low end, `add.rp.f64` for a high one, and likewise
//! `sub`, `mul`, `div` and `sqrt`. PTX's `.f64` arithmetic never flushes
//! subnormals (`.ftz` exists only for `.f32`), and ptxas does not contract an
//! instruction with an explicit rounding into a fused multiply-add. The two
//! plain operations of `mid` are written `add.rn.f64` and `mul.rn.f64` for
//! the same reason. Kernels cannot take or store intervals (the type checker
//! refuses them as parameters and as buffer elements): they enter as
//! `interval(lo, hi)` of F64 values and leave as `lo(x)`, `hi(x)`, `width`,
//! `mid` or a test. `sin`, `cos`, `tan`, `log` and `exp`
//! (`crate::interval::elementary`) are written into the kernel at each call,
//! about 1,200 to 1,700 instructions with no branches; they also use
//! `cvt.rni.f64.f64`, the nearest integer, which is exact.
use super::{PtxEmitter, ScalarTy};
use crate::ast::{BinaryOp, Expr, Item, KernelDecl, Program, Stmt, Type, UnaryOp};
use crate::float_math::Meaning;
use crate::interval::ops::{self, Builder, Cmp, Iv, Op, Rel};
use crate::interval::{builtin_signature, elementary, literal_bounds, INTERVAL, NAI_BITS, TRIBOOL};
use crate::sentinel::HardwareProfile;
use std::fmt::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Interval,
    Tribool,
}

impl Kind {
    fn of_name(name: &str) -> Option<Kind> {
        match name {
            INTERVAL => Some(Kind::Interval),
            TRIBOOL => Some(Kind::Tribool),
            _ => None,
        }
    }
}

/// The operations of `ops`, written into the kernel's own instructions.
struct P<'a> {
    e: &'a mut PtxEmitter,
}

impl P<'_> {
    fn f64(&mut self, text: impl FnOnce(&str) -> String) -> String {
        let d = self.e.alloc_ty(ScalarTy::F64);
        let line = text(&d);
        writeln!(self.e.ptx_buffer, "    {line};").unwrap();
        d
    }
    fn pred(&mut self, text: impl FnOnce(&str) -> String) -> String {
        let p = self.e.alloc_pred();
        let line = text(&p);
        writeln!(self.e.ptx_buffer, "    {line};").unwrap();
        p
    }
    /// The bits of an F64 register in a `.b64` register (a move, which
    /// ptxas removes: both live in the same 64-bit registers). Every operand
    /// of the fast paths' tests is a register: constants are moved into one
    /// first (`iv_const`).
    fn bits(&mut self, x: &str) -> String {
        let r = self.e.alloc_ty(ScalarTy::U64);
        writeln!(self.e.ptx_buffer, "    mov.b64 {r}, {x};").unwrap();
        r
    }
}

impl Builder for P<'_> {
    fn round(&mut self, op: Op, up: bool, a: &str, b: &str) -> String {
        let name = match op {
            Op::Add => "add",
            Op::Sub => "sub",
            Op::Mul => "mul",
            Op::Div => "div",
        };
        let rnd = if up { "rp" } else { "rm" };
        self.f64(|d| format!("{name}.{rnd}.f64 {d}, {a}, {b}"))
    }
    fn sqrt(&mut self, up: bool, a: &str) -> String {
        let rnd = if up { "rp" } else { "rm" };
        self.f64(|d| format!("sqrt.{rnd}.f64 {d}, {a}"))
    }
    fn cmp(&mut self, c: Cmp, a: &str, b: &str) -> String {
        let op = match c {
            Cmp::Lt => "lt",
            Cmp::Le => "le",
            Cmp::Gt => "gt",
            Cmp::Ge => "ge",
            Cmp::Eq => "eq",
            Cmp::Uno => "nan",
        };
        self.pred(|p| format!("setp.{op}.f64 {p}, {a}, {b}"))
    }
    fn sel(&mut self, p: &str, a: &str, b: &str) -> String {
        self.f64(|d| format!("selp.f64 {d}, {a}, {b}, {p}"))
    }
    fn sel_tri(&mut self, p: &str, a: &str, b: &str) -> String {
        let d = self.e.alloc_ty(ScalarTy::U32);
        writeln!(self.e.ptx_buffer, "    selp.u32 {d}, {a}, {b}, {p};").unwrap();
        d
    }
    fn and(&mut self, a: &str, b: &str) -> String {
        self.pred(|p| format!("and.pred {p}, {a}, {b}"))
    }
    fn or(&mut self, a: &str, b: &str) -> String {
        self.pred(|p| format!("or.pred {p}, {a}, {b}"))
    }
    fn not(&mut self, a: &str) -> String {
        self.pred(|p| format!("not.pred {p}, {a}"))
    }
    fn neg(&mut self, a: &str) -> String {
        self.f64(|d| format!("neg.f64 {d}, {a}"))
    }
    fn abs(&mut self, a: &str) -> String {
        self.f64(|d| format!("abs.f64 {d}, {a}"))
    }
    fn add_rn(&mut self, a: &str, b: &str) -> String {
        self.f64(|d| format!("add.rn.f64 {d}, {a}, {b}"))
    }
    /// `a * 0.5` is `a / 2` exactly, so both round to the same F64.
    fn half_rn(&mut self, a: &str) -> String {
        self.f64(|d| format!("mul.rn.f64 {d}, {a}, 0d3FE0000000000000"))
    }
    /// `cvt.rni`: the nearest integer, ties to even, exactly.
    fn rint(&mut self, a: &str) -> String {
        self.f64(|d| format!("cvt.rni.f64.f64 {d}, {a}"))
    }
    fn f64c(&self, v: f64) -> String {
        PtxEmitter::ptx_f64(v)
    }
    fn tric(&self, v: u32) -> String {
        v.to_string()
    }
    // The fast paths' tests on the bits, with integer instructions: the
    // GPU's F64 unit is many times slower than its integer one.
    /// `|x|`'s bits below +inf's.
    fn finite(&mut self, x: &str) -> String {
        let r = self.bits(x);
        let a = self.e.alloc_ty(ScalarTy::U64);
        writeln!(self.e.ptx_buffer, "    and.b64 {a}, {r}, 0x7FFFFFFFFFFFFFFF;").unwrap();
        self.pred(|p| format!("setp.lt.u64 {p}, {a}, 0x7FF0000000000000"))
    }
    /// The sign bit clear: `x >= 0` for an `x` that is not NaN and not -0.
    fn nonneg(&mut self, x: &str) -> String {
        let r = self.bits(x);
        self.pred(|p| format!("setp.ge.s64 {p}, {r}, 0"))
    }
    /// The sign bit set, or +0: `x <= 0` for an `x` that is not NaN.
    fn nonpos(&mut self, x: &str) -> String {
        let r = self.bits(x);
        self.pred(|p| format!("setp.le.s64 {p}, {r}, 0"))
    }
    /// -0's bits replaced by +0's.
    fn fix(&mut self, x: &str) -> String {
        let r = self.bits(x);
        let c = self.pred(|p| format!("setp.eq.b64 {p}, {r}, 0x8000000000000000"));
        self.f64(|d| format!("selp.f64 {d}, 0d0000000000000000, {x}, {c}"))
    }
}

/// The names of the program's functions: a call of one of them is not the
/// interval built-in of that name.
pub(super) fn function_names(prog: &Program) -> std::collections::HashSet<String> {
    fn walk(items: &[Item], out: &mut std::collections::HashSet<String>) {
        for item in items {
            match item {
                Item::Func(f) => {
                    out.insert(f.name.clone());
                }
                Item::Module(m) => walk(&m.items, out),
                _ => {}
            }
        }
    }
    let mut out = std::collections::HashSet::new();
    walk(&prog.items, &mut out);
    out
}

/// Whether `kernel` can hold an interval at all
/// (`crate::interval::debug_text_uses_intervals`). Every other kernel is
/// emitted exactly as before.
pub(super) fn kernel_uses_intervals(kernel: &KernelDecl, user_fns: &std::collections::HashSet<String>) -> bool {
    crate::interval::debug_text_uses_intervals(&format!("{:?}", kernel.body), user_fns)
}

impl PtxEmitter {
    fn iv_ops(&mut self) -> P<'_> {
        P { e: self }
    }

    /// The interval built-in a call names, if it is one (`sqrt` of a number
    /// is the float function, `crate::float_math`).
    fn iv_builtin<'a>(&self, func: &'a Expr, args: &[Expr]) -> Option<(&'a str, &'static str)> {
        let Expr::Ident(name, _) = func else { return None };
        if self.iv_user_fns.contains(name) || self.float_meaning(name, args).is_some_and(|m| m != Ok(Meaning::Interval)) {
            return None;
        }
        builtin_signature(name).map(|(_, r)| (name.as_str(), r))
    }

    /// `Interval` or `Tribool`, if that is the type of `expr`'s value.
    pub(super) fn iv_kind(&self, expr: &Expr) -> Option<Kind> {
        match expr {
            Expr::Ident(name, _) => {
                if self.iv_vars.contains_key(name) {
                    Some(Kind::Interval)
                } else if self.tri_vars.contains_key(name) {
                    Some(Kind::Tribool)
                } else {
                    None
                }
            }
            Expr::Call { func, args, .. } => self.iv_builtin(func, args).and_then(|(_, r)| Kind::of_name(r)),
            Expr::BinaryOp { left, op, right, .. } => {
                let has = self.iv_kind(left) == Some(Kind::Interval) || self.iv_kind(right) == Some(Kind::Interval);
                match op {
                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div if has => Some(Kind::Interval),
                    BinaryOp::Eq | BinaryOp::NotEq | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
                        if has =>
                    {
                        Some(Kind::Tribool)
                    }
                    _ => None,
                }
            }
            Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } => {
                (self.iv_kind(operand) == Some(Kind::Interval)).then_some(Kind::Interval)
            }
            _ => None,
        }
    }

    fn iv_refuse(&mut self, line: usize, what: &str) {
        self.emit_errors.push(format!("[PTX] line {line}: {what}"));
    }

    /// Registers holding NaI, after a refusal: the module is not emitted.
    fn iv_nai(&mut self) -> Iv {
        let nan = Self::ptx_f64(f64::from_bits(NAI_BITS));
        let l = self.alloc_ty(ScalarTy::F64);
        let h = self.alloc_ty(ScalarTy::F64);
        writeln!(self.ptx_buffer, "    mov.f64 {l}, {nan};\n    mov.f64 {h}, {nan};").unwrap();
        (l, h)
    }

    fn iv_const(&mut self, v: f64) -> String {
        let r = self.alloc_ty(ScalarTy::F64);
        writeln!(self.ptx_buffer, "    mov.f64 {r}, {};", Self::ptx_f64(v)).unwrap();
        r
    }

    /// An F64 argument as a register: a literal exactly, anything else only
    /// if it was computed as an F64.
    fn iv_f64_arg(&mut self, expr: &Expr, hw: &HardwareProfile) -> Option<String> {
        let r = self.emit_expr(expr, None, hw);
        if r.is_empty() {
            return None;
        }
        if self.ty_of(&r) == ScalarTy::F64 {
            return Some(r);
        }
        if self.unowned_float_lit(&r).is_some() {
            return Some(self.emit_convert(&r, ScalarTy::F64));
        }
        self.iv_refuse(
            expr.span().line,
            "an interval built-in needs an F64 here, and this value was computed in another type",
        );
        None
    }

    /// `expr` as an interval: two registers.
    fn iv_value(&mut self, expr: &Expr, hw: &HardwareProfile) -> Iv {
        let line = expr.span().line;
        match literal_bounds(expr) {
            Some(Ok((l, h))) => return (self.iv_const(l), self.iv_const(h)),
            Some(Err(e)) => {
                self.iv_refuse(line, &e);
                return self.iv_nai();
            }
            None => {}
        }
        match expr {
            Expr::Ident(name, _) if self.iv_vars.contains_key(name) => self.iv_vars[name].clone(),
            Expr::Call { func, args, .. } => {
                let Some((name, _)) = self.iv_builtin(func, args) else {
                    self.iv_refuse(line, "this call does not give an Interval in a kernel");
                    return self.iv_nai();
                };
                let name = name.to_string();
                match name.as_str() {
                    "interval" => {
                        let mut ends = Vec::new();
                        for (i, a) in args.iter().enumerate() {
                            let r = match literal_bounds(a) {
                                Some(Ok((l, h))) => Some(self.iv_const(if i == 0 { l } else { h })),
                                Some(Err(e)) => {
                                    self.iv_refuse(line, &e);
                                    None
                                }
                                None => self.iv_f64_arg(a, hw),
                            };
                            match r {
                                Some(r) => ends.push(r),
                                None => return self.iv_nai(),
                            }
                        }
                        ops::make(&mut self.iv_ops(), &ends[0], &ends[1])
                    }
                    "entire" => (self.iv_const(f64::NEG_INFINITY), self.iv_const(f64::INFINITY)),
                    "empty" => (self.iv_const(f64::INFINITY), self.iv_const(f64::NEG_INFINITY)),
                    "sqrt" | "abs" | "square" => {
                        let x = self.iv_value(&args[0], hw);
                        match name.as_str() {
                            "sqrt" => self.iv_fast_path(
                                |p| ops::sqrt_fast_ok(p, &x),
                                |p| ops::sqrt_fast(p, &x),
                                |p| ops::sqrt(p, &x),
                            ),
                            "abs" => ops::abs_or_square(&mut self.iv_ops(), &x, false),
                            _ => self.iv_fast_path(
                                |p| ops::fast_ok(p, &[&x.0, &x.1]),
                                |p| ops::square_fast(p, &x),
                                |p| ops::abs_or_square(p, &x, true),
                            ),
                        }
                    }
                    "sin" | "cos" | "tan" | "log" | "exp" => {
                        let x = self.iv_value(&args[0], hw);
                        writeln!(self.ptx_buffer, "    // {name}(x) on an interval (src/interval/elementary.rs)").unwrap();
                        let mut p = self.iv_ops();
                        match name.as_str() {
                            "sin" => elementary::sin(&mut p, &x),
                            "cos" => elementary::cos(&mut p, &x),
                            "tan" => elementary::tan(&mut p, &x),
                            "log" => elementary::log(&mut p, &x),
                            _ => elementary::exp(&mut p, &x),
                        }
                    }
                    "pi" => {
                        let (l, h) = elementary::PI;
                        (self.iv_const(f64::from_bits(l)), self.iv_const(f64::from_bits(h)))
                    }
                    "pow" => {
                        let x = self.iv_value(&args[0], hw);
                        let n = self.emit_expr(&args[1], None, hw);
                        if n.is_empty() {
                            return self.iv_nai();
                        }
                        let n = self.emit_convert(&n, ScalarTy::I32);
                        self.iv_pow(&x, &n)
                    }
                    "min" | "max" | "hull" | "intersect" => {
                        let x = self.iv_value(&args[0], hw);
                        let y = self.iv_value(&args[1], hw);
                        let mut p = self.iv_ops();
                        match name.as_str() {
                            "min" => ops::min_max(&mut p, &x, &y, false),
                            "max" => ops::min_max(&mut p, &x, &y, true),
                            "hull" => ops::hull(&mut p, &x, &y),
                            _ => ops::intersect(&mut p, &x, &y),
                        }
                    }
                    other => {
                        self.iv_refuse(line, &format!("`{other}` does not give an Interval"));
                        self.iv_nai()
                    }
                }
            }
            Expr::BinaryOp { left, op, right, .. } => {
                if !matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div) {
                    self.iv_refuse(line, "this operator does not give an Interval");
                    return self.iv_nai();
                }
                let x = self.iv_value(left, hw);
                let y = self.iv_value(right, hw);
                let finite = |p: &mut P| ops::fast_ok(p, &[&x.0, &x.1, &y.0, &y.1]);
                match op {
                    BinaryOp::Add => self.iv_fast_path(finite, |p| ops::add_fast(p, &x, &y), |p| ops::add(p, &x, &y)),
                    BinaryOp::Sub => self.iv_fast_path(finite, |p| ops::sub_fast(p, &x, &y), |p| ops::sub(p, &x, &y)),
                    BinaryOp::Mul => {
                        self.iv_fast_path(finite, |p| ops::mul_fast_signs(p, &x, &y), |p| ops::mul(p, &x, &y))
                    }
                    _ => self.iv_fast_path(
                        |p| ops::div_fast_ok(p, &x, &y),
                        |p| ops::div_fast(p, &x, &y),
                        |p| ops::div(p, &x, &y),
                    ),
                }
            }
            Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } => {
                let x = self.iv_value(operand, hw);
                self.iv_fast_path(
                    |p| ops::fast_ok(p, &[&x.0, &x.1]),
                    |p| ops::neg_fast(p, &x),
                    |p| ops::neg(p, &x),
                )
            }
            _ => {
                self.iv_refuse(line, "this expression has no Interval lowering in a kernel");
                self.iv_nai()
            }
        }
    }

    /// An operation with a fast path (`ops`, "the fast paths"): where `ok`
    /// holds the kernel runs `fast`, elsewhere the full operation `full`;
    /// both leave the ends in the same two registers.
    fn iv_fast_path(
        &mut self,
        ok: impl FnOnce(&mut P) -> String,
        fast: impl FnOnce(&mut P) -> Iv,
        full: impl FnOnce(&mut P) -> Iv,
    ) -> Iv {
        let p = ok(&mut self.iv_ops());
        let slow = self.alloc_label("IV_FULL");
        let done = self.alloc_label("IV_DONE");
        let (rl, rh) = (self.alloc_ty(ScalarTy::F64), self.alloc_ty(ScalarTy::F64));
        writeln!(self.ptx_buffer, "    @!{p} bra {slow};").unwrap();
        let f = fast(&mut self.iv_ops());
        writeln!(self.ptx_buffer, "    mov.f64 {rl}, {};\n    mov.f64 {rh}, {};\n    bra {done};\n{slow}:", f.0, f.1).unwrap();
        let g = full(&mut self.iv_ops());
        writeln!(self.ptx_buffer, "    mov.f64 {rl}, {};\n    mov.f64 {rh}, {};\n{done}:", g.0, g.1).unwrap();
        (rl, rh)
    }

    /// `pow(x, n)`: four binary powerings at once, of `|xl|` and `|xh|`, each
    /// rounded down and up, then `ops::pow_finish`.
    fn iv_pow(&mut self, x: &Iv, n: &str) -> Iv {
        let one = Self::ptx_f64(1.0);
        let e = self.alloc_ty(ScalarTy::I32);
        writeln!(self.ptx_buffer, "    // pow(x, n) on an interval").unwrap();
        writeln!(self.ptx_buffer, "    mov.s32 {e}, {n};").unwrap();
        // r: the running products, b: the running squares; d down, u up;
        // l of |xl|, h of |xh|.
        let mut r = Vec::new();
        let mut b = Vec::new();
        for end in [&x.0, &x.0, &x.1, &x.1] {
            let rr = self.alloc_ty(ScalarTy::F64);
            let bb = self.alloc_ty(ScalarTy::F64);
            writeln!(self.ptx_buffer, "    mov.f64 {rr}, {one};\n    abs.f64 {bb}, {end};").unwrap();
            r.push(rr);
            b.push(bb);
        }
        let top = self.alloc_label("IV_POW");
        let done = self.alloc_label("IV_POW_DONE");
        let (go, bit, odd, more) = (self.alloc_pred(), self.alloc_ty(ScalarTy::I32), self.alloc_pred(), self.alloc_pred());
        writeln!(self.ptx_buffer, "{top}:").unwrap();
        writeln!(self.ptx_buffer, "    setp.le.s32 {go}, {e}, 0;\n    @{go} bra {done};").unwrap();
        writeln!(self.ptx_buffer, "    and.b32 {bit}, {e}, 1;\n    setp.ne.s32 {odd}, {bit}, 0;").unwrap();
        for i in 0..4 {
            let rnd = if i % 2 == 0 { "rm" } else { "rp" };
            let t = self.alloc_ty(ScalarTy::F64);
            writeln!(self.ptx_buffer, "    mul.{rnd}.f64 {t}, {}, {};", r[i], b[i]).unwrap();
            writeln!(self.ptx_buffer, "    selp.f64 {}, {t}, {}, {odd};", r[i], r[i]).unwrap();
        }
        writeln!(self.ptx_buffer, "    shr.s32 {e}, {e}, 1;\n    setp.ne.s32 {more}, {e}, 0;").unwrap();
        for (i, bi) in b.iter().enumerate() {
            let rnd = if i % 2 == 0 { "rm" } else { "rp" };
            let t = self.alloc_ty(ScalarTy::F64);
            writeln!(self.ptx_buffer, "    mul.{rnd}.f64 {t}, {bi}, {bi};").unwrap();
            writeln!(self.ptx_buffer, "    selp.f64 {bi}, {t}, {bi}, {more};").unwrap();
        }
        writeln!(self.ptx_buffer, "    bra {top};\n{done}:").unwrap();
        let (nb, n_odd, n_zero, n_neg) = (self.alloc_ty(ScalarTy::I32), self.alloc_pred(), self.alloc_pred(), self.alloc_pred());
        writeln!(
            self.ptx_buffer,
            "    and.b32 {nb}, {n}, 1;\n    setp.ne.s32 {n_odd}, {nb}, 0;\n    \
             setp.eq.s32 {n_zero}, {n}, 0;\n    setp.lt.s32 {n_neg}, {n}, 0;"
        )
        .unwrap();
        ops::pow_finish(&mut self.iv_ops(), x, &r[0], &r[1], &r[2], &r[3], &n_odd, &n_zero, &n_neg)
    }

    /// `expr` as a Tribool: one `.u32` register.
    fn tri_value(&mut self, expr: &Expr, hw: &HardwareProfile) -> String {
        let line = expr.span().line;
        match expr {
            Expr::Ident(name, _) if self.tri_vars.contains_key(name) => self.tri_vars[name].clone(),
            Expr::BinaryOp { left, op, right, .. } => {
                let (rel, swap) = match op {
                    BinaryOp::Lt => (Rel::Lt, false),
                    BinaryOp::Le => (Rel::Le, false),
                    BinaryOp::Gt => (Rel::Lt, true),
                    BinaryOp::Ge => (Rel::Le, true),
                    BinaryOp::Eq => (Rel::Eq, false),
                    BinaryOp::NotEq => (Rel::Ne, false),
                    _ => {
                        self.iv_refuse(line, "this operator does not give a Tribool");
                        return "2".into();
                    }
                };
                let x = self.iv_value(left, hw);
                let y = self.iv_value(right, hw);
                let (a, b) = if swap { (y, x) } else { (x, y) };
                ops::compare(&mut self.iv_ops(), &a, &b, rel)
            }
            Expr::Call { func, args, .. } => match self.iv_builtin(func, args).map(|(n, _)| n.to_string()).as_deref() {
                Some("contains") => {
                    let x = self.iv_value(&args[0], hw);
                    let (l, h) = match literal_bounds(&args[1]) {
                        Some(Ok((l, h))) => (self.iv_const(l), self.iv_const(h)),
                        Some(Err(e)) => {
                            self.iv_refuse(line, &e);
                            return "2".into();
                        }
                        None => match self.iv_f64_arg(&args[1], hw) {
                            Some(v) => (v.clone(), v),
                            None => return "2".into(),
                        },
                    };
                    ops::contains(&mut self.iv_ops(), &x, &l, &h)
                }
                Some("subset") => {
                    let x = self.iv_value(&args[0], hw);
                    let y = self.iv_value(&args[1], hw);
                    ops::subset(&mut self.iv_ops(), &x, &y)
                }
                _ => {
                    self.iv_refuse(line, "this call does not give a Tribool in a kernel");
                    "2".into()
                }
            },
            _ => {
                self.iv_refuse(line, "this expression has no Tribool lowering in a kernel");
                "2".into()
            }
        }
    }

    /// `emit_expr`'s hook: an interval built-in that gives a scalar, lowered;
    /// an interval or Tribool value where one register is wanted, refused;
    /// `None` for anything else.
    pub(super) fn emit_interval_expr(&mut self, expr: &Expr, hw: &HardwareProfile) -> Option<String> {
        if !self.iv_active {
            return None;
        }
        if let Some(k) = self.iv_kind(expr) {
            let what = if k == Kind::Interval { "an Interval" } else { "a Tribool" };
            self.iv_refuse(
                expr.span().line,
                &format!(
                    "{what} value is used where one register is wanted; in a kernel it can only be \
                     bound by `let`, assigned, or passed to an interval built-in"
                ),
            );
            return Some(String::new());
        }
        let Expr::Call { func, args, .. } = expr else { return None };
        let (name, _) = self.iv_builtin(func, args)?;
        let name = name.to_string();
        Some(match name.as_str() {
            "lo" | "hi" => {
                let x = self.iv_value(&args[0], hw);
                // A copy: the interval's registers change when it is assigned.
                let out = self.alloc_ty(ScalarTy::F64);
                let end = if name == "lo" { x.0 } else { x.1 };
                writeln!(self.ptx_buffer, "    mov.f64 {out}, {end};").unwrap();
                out
            }
            "width" => {
                let x = self.iv_value(&args[0], hw);
                ops::width(&mut self.iv_ops(), &x)
            }
            "mid" => {
                let x = self.iv_value(&args[0], hw);
                ops::mid(&mut self.iv_ops(), &x)
            }
            "is_valid" | "is_empty" => {
                let x = self.iv_value(&args[0], hw);
                let p = self.alloc_pred();
                if name == "is_valid" {
                    writeln!(self.ptx_buffer, "    setp.num.f64 {p}, {}, {};", x.0, x.0).unwrap();
                } else {
                    writeln!(self.ptx_buffer, "    setp.eq.f64 {p}, {}, {};", x.0, Self::ptx_f64(f64::INFINITY)).unwrap();
                }
                let out = self.alloc_ty(ScalarTy::U32);
                writeln!(self.ptx_buffer, "    selp.u32 {out}, 1, 0, {p};").unwrap();
                out
            }
            "certainly" | "possibly" => {
                let c = self.tri_value(&args[0], hw);
                let p = self.alloc_pred();
                let (cmp, v) = if name == "certainly" { ("eq", 1) } else { ("ne", 0) };
                writeln!(self.ptx_buffer, "    setp.{cmp}.u32 {p}, {c}, {v};").unwrap();
                let out = self.alloc_ty(ScalarTy::U32);
                writeln!(self.ptx_buffer, "    selp.u32 {out}, 1, 0, {p};").unwrap();
                out
            }
            _ => return None,
        })
    }

    fn iv_bind(&mut self, name: &str, x: &Iv) {
        let l = self.alloc_ty(ScalarTy::F64);
        let h = self.alloc_ty(ScalarTy::F64);
        writeln!(self.ptx_buffer, "    mov.f64 {l}, {};\n    mov.f64 {h}, {};", x.0, x.1).unwrap();
        self.iv_vars.insert(name.to_string(), (l, h));
    }

    fn tri_bind(&mut self, name: &str, t: &str) {
        let r = self.alloc_ty(ScalarTy::U32);
        writeln!(self.ptx_buffer, "    mov.u32 {r}, {t};").unwrap();
        self.tri_vars.insert(name.to_string(), r);
    }

    /// `emit_stmt_inner`'s hook: a `let` of an interval or Tribool, and an
    /// assignment to one. `true` if it lowered `stmt`.
    pub(super) fn emit_interval_stmt(&mut self, stmt: &Stmt, hw: &HardwareProfile) -> bool {
        if !self.iv_active {
            return false;
        }
        match stmt {
            Stmt::Let { name, ty, init, span, .. } => {
                let declared = match ty {
                    Some(Type::Primitive(n, _)) | Some(Type::Ident(n, _)) => Kind::of_name(n),
                    _ => None,
                };
                let kind = match (declared, init) {
                    (Some(k), _) => k,
                    (None, Some(e)) => match self.iv_kind(e) {
                        Some(k) => k,
                        None => return false,
                    },
                    (None, None) => return false,
                };
                let Some(e) = init.as_ref().filter(|e| !matches!(e, Expr::ZeroInit(_))) else {
                    self.iv_refuse(span.line, &format!("`let {name}` of an interval or Tribool needs a value"));
                    return true;
                };
                match kind {
                    Kind::Interval => {
                        let x = self.iv_value(e, hw);
                        self.iv_bind(name, &x);
                    }
                    Kind::Tribool => {
                        let t = self.tri_value(e, hw);
                        self.tri_bind(name, &t);
                    }
                }
                true
            }
            Stmt::Assign { target: Expr::Ident(name, _), value, .. } if self.iv_vars.contains_key(name) => {
                let x = self.iv_value(value, hw);
                let (l, h) = self.iv_vars[name].clone();
                writeln!(self.ptx_buffer, "    mov.f64 {l}, {};\n    mov.f64 {h}, {};", x.0, x.1).unwrap();
                true
            }
            Stmt::Assign { target: Expr::Ident(name, _), value, .. } if self.tri_vars.contains_key(name) => {
                let t = self.tri_value(value, hw);
                let r = self.tri_vars[name].clone();
                writeln!(self.ptx_buffer, "    mov.u32 {r}, {t};").unwrap();
                true
            }
            Stmt::CompoundAssign { target: target @ Expr::Ident(name, _), op, value, span }
                if self.iv_vars.contains_key(name) || self.tri_vars.contains_key(name) =>
            {
                if self.tri_vars.contains_key(name) {
                    self.iv_refuse(span.line, "a Tribool has no compound assignment");
                    return true;
                }
                let sum = Expr::BinaryOp {
                    op: op.clone(),
                    left: Box::new(target.clone()),
                    right: Box::new(value.clone()),
                    span: span.clone(),
                };
                let x = self.iv_value(&sum, hw);
                let (l, h) = self.iv_vars[name].clone();
                writeln!(self.ptx_buffer, "    mov.f64 {l}, {};\n    mov.f64 {h}, {};", x.0, x.1).unwrap();
                true
            }
            _ => false,
        }
    }
}
