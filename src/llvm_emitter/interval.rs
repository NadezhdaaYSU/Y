//! `Interval` and `Tribool` on the LLVM backend and the JIT
//! (`crate::interval` has the rules).
//!
//! An interval is the first-class aggregate `{ double, double }` (low end,
//! high end); a `Tribool` is an `i8` holding 0 (false), 1 (true) or
//! 2 (unknown). Each operation is a call to a helper defined at the end of
//! the module (`alwaysinline`, so it is inlined at every level, -O0 included).
//! `+`, `-`, `*`, `/`, `-x`, `sqrt` and `square` have a fast path for
//! ordinary operands and call the full operation, kept out of line, for the
//! others (`ops`, "the fast paths"). `sin`, `cos`, `tan`, `log` and `exp`
//! are one helper each (`__y_iv_sin`, ...), kept out of line and emitted only
//! when called (`crate::interval::elementary`); they also round to the
//! nearest integer, with `llvm.roundeven.f64`, which no rounding mode
//! changes.
//!
//! **Rounding.** Each end is computed by one AVX-512 instruction that carries
//! its own rounding: `vaddsd {rd-sae}` for a low end, `{ru-sae}` for a high
//! one (the intrinsics `llvm.x86.avx512.mask.{add,sub,mul,div}.sd.round` and
//! `llvm.x86.avx512.mask.sqrt.sd` with rounding 9 or 10). Why this and not
//! the others:
//!
//! * there is no rounding mode to set and restore, so the optimizer cannot
//!   move an operation across a mode change, nor fold one assuming round to
//!   nearest: LLVM folds none of these intrinsics, constants included;
//! * LLVM's constrained intrinsics (`llvm.experimental.constrained.fadd` with
//!   `round.downward`) do not set the mode: they tell the optimizer what it
//!   already is, so each operation would need `llvm.set.rounding` around it,
//!   and every float operation of the function would have to be constrained;
//! * rounding to nearest and stepping one ulp outward is sound but not
//!   tightest: `1 + 1` would give `[2 - ulp, 2 + ulp]`.
//!
//! The cost is that it needs AVX-512 (`avx512f`): a host without it is
//! refused by name (`interval_requires_avx512`), and a module emitted with
//! `--emit-llvm` and run on a CPU without it stops with SIGILL.
//!
//! **The floating-point state.** The embedded rounding replaces only the
//! rounding field of MXCSR: flush-to-zero (FTZ) and denormals-are-zero (DAZ)
//! still apply, and would turn a subnormal high end into 0, below the true
//! value. A process can have them set (a library built with `-ffast-math`
//! sets them when it loads, in a Python process running the JIT, say). So
//! every function that computes on intervals first reads MXCSR and stops the
//! program, with its line, if FTZ, DAZ or a rounding other than to nearest
//! (which `mid`'s plain operations assume) is set.
use super::LlvmEmitter;
use crate::ast::{BinaryOp, Expr, UnaryOp};
use crate::float_math::Meaning;
use crate::interval::ops::{self, Builder, Cmp, Iv, Op, Rel};
use crate::interval::{builtin_signature, literal_bounds, INTERVAL, TRIBOOL};
use crate::interval::elementary;
use std::fmt::Write;

pub(super) const IV: &str = "{ double, double }";
pub(super) const TRI: &str = "i8";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Interval,
    Tribool,
}

impl Kind {
    pub(super) fn of_name(name: &str) -> Option<Kind> {
        match name {
            INTERVAL => Some(Kind::Interval),
            TRIBOOL => Some(Kind::Tribool),
            _ => None,
        }
    }
    pub(super) fn llvm(self) -> &'static str {
        match self {
            Kind::Interval => IV,
            Kind::Tribool => TRI,
        }
    }
    /// What a function returns when its body ends without a `return`: the
    /// value that claims nothing.
    pub(super) fn claims_nothing(self) -> &'static str {
        match self {
            Kind::Interval => "{ double 0x7FF8000000000000, double 0x7FF8000000000000 }",
            Kind::Tribool => "2",
        }
    }
}

const INF: &str = "0x7FF0000000000000";
const NINF: &str = "0xFFF0000000000000";

fn hex(v: f64) -> String {
    format!("0x{:016X}", v.to_bits())
}

/// One helper's body, in SSA form: `crate::interval::ops` writes it.
struct F {
    body: String,
    n: u32,
}

impl F {
    fn new() -> Self {
        F { body: String::new(), n: 0 }
    }
    fn v(&mut self, rhs: String) -> String {
        self.n += 1;
        let t = format!("%v{}", self.n);
        writeln!(self.body, "  {t} = {rhs}").unwrap();
        t
    }
    fn ext(&mut self, agg: &str, i: u32) -> String {
        self.v(format!("extractvalue {IV} {agg}, {i}"))
    }
    fn ends(&mut self, agg: &str) -> Iv {
        (self.ext(agg, 0), self.ext(agg, 1))
    }
    fn pair(&mut self, x: &Iv) -> String {
        let a = self.v(format!("insertvalue {IV} undef, double {}, 0", x.0));
        self.v(format!("insertvalue {IV} {a}, double {}, 1", x.1))
    }
}

impl Builder for F {
    fn round(&mut self, op: Op, up: bool, a: &str, b: &str) -> String {
        let name = match op {
            Op::Add => "add",
            Op::Sub => "sub",
            Op::Mul => "mul",
            Op::Div => "div",
        };
        let dir = if up { "u" } else { "d" };
        self.v(format!("call double @__y_r{dir}_{name}(double {a}, double {b})"))
    }
    fn sqrt(&mut self, up: bool, a: &str) -> String {
        let dir = if up { "u" } else { "d" };
        self.v(format!("call double @__y_r{dir}_sqrt(double {a})"))
    }
    fn cmp(&mut self, c: Cmp, a: &str, b: &str) -> String {
        let pred = match c {
            Cmp::Lt => "olt",
            Cmp::Le => "ole",
            Cmp::Gt => "ogt",
            Cmp::Ge => "oge",
            Cmp::Eq => "oeq",
            Cmp::Uno => "uno",
        };
        self.v(format!("fcmp {pred} double {a}, {b}"))
    }
    fn sel(&mut self, p: &str, a: &str, b: &str) -> String {
        self.v(format!("select i1 {p}, double {a}, double {b}"))
    }
    fn sel_tri(&mut self, p: &str, a: &str, b: &str) -> String {
        self.v(format!("select i1 {p}, i8 {a}, i8 {b}"))
    }
    fn and(&mut self, a: &str, b: &str) -> String {
        self.v(format!("and i1 {a}, {b}"))
    }
    fn or(&mut self, a: &str, b: &str) -> String {
        self.v(format!("or i1 {a}, {b}"))
    }
    fn not(&mut self, a: &str) -> String {
        self.v(format!("xor i1 {a}, true"))
    }
    fn neg(&mut self, a: &str) -> String {
        self.v(format!("fneg double {a}"))
    }
    fn abs(&mut self, a: &str) -> String {
        self.v(format!("call double @llvm.fabs.f64(double {a})"))
    }
    fn add_rn(&mut self, a: &str, b: &str) -> String {
        self.v(format!("fadd double {a}, {b}"))
    }
    fn half_rn(&mut self, a: &str) -> String {
        self.v(format!("fdiv double {a}, 2.0"))
    }
    /// `roundeven` is exact: the optimizer may fold it, never change it.
    fn rint(&mut self, a: &str) -> String {
        self.v(format!("call double @llvm.roundeven.f64(double {a})"))
    }
    fn f64c(&self, v: f64) -> String {
        hex(v)
    }
    fn tric(&self, v: u32) -> String {
        v.to_string()
    }
    /// `x + 0` rounded up: exactly `x`, except -0 + +0, which is +0 in
    /// every rounding but down. One instruction, where the compare and
    /// select of the default are two.
    fn fix(&mut self, x: &str) -> String {
        let z = self.f64c(0.0);
        self.round(Op::Add, true, x, &z)
    }
}

fn define(out: &mut String, sig: &str, f: F, ret: &str) {
    writeln!(out, "define internal {sig} alwaysinline #0 {{\nentry:\n{}  ret {ret}\n}}\n", f.body).unwrap();
}

/// A helper of one interval giving an interval.
fn unary(out: &mut String, name: &str, op: impl FnOnce(&mut F, &Iv) -> Iv) {
    let mut f = F::new();
    let x = f.ends("%x");
    let r = op(&mut f, &x);
    let r = f.pair(&r);
    define(out, &format!("{IV} @__y_iv_{name}({IV} %x)"), f, &format!("{IV} {r}"));
}

/// A helper of two intervals giving an interval.
fn binary(out: &mut String, name: &str, op: impl FnOnce(&mut F, &Iv, &Iv) -> Iv) {
    let mut f = F::new();
    let x = f.ends("%x");
    let y = f.ends("%y");
    let r = op(&mut f, &x, &y);
    let r = f.pair(&r);
    define(out, &format!("{IV} @__y_iv_{name}({IV} %x, {IV} %y)"), f, &format!("{IV} {r}"));
}

/// An operation with a fast path: `@__y_iv_{name}` computes `fast`, a
/// result and a test that it is the full operation's (expected to hold),
/// and returns that result, else calls `@__y_iv_{name}_full`, the full
/// operation, kept out of line (`noinline cold`) so that each use carries
/// only the fast path and a call. `args` are the interval parameters. The
/// fast path's operations have no side effect, so computing them before the
/// test is the same as after it.
fn with_fast_path(
    out: &mut String,
    name: &str,
    args: &[&str],
    full: impl FnOnce(&mut F, &[Iv]) -> Iv,
    fast: impl FnOnce(&mut F, &[Iv]) -> (Iv, String),
) {
    let params = args.iter().map(|a| format!("{IV} {a}")).collect::<Vec<_>>().join(", ");
    let mut f = F::new();
    let xs: Vec<Iv> = args.iter().map(|a| f.ends(a)).collect();
    let r = full(&mut f, &xs);
    let r = f.pair(&r);
    writeln!(out, "define internal {IV} @__y_iv_{name}_full({params}) noinline cold #0 {{\nentry:\n{}  ret {IV} {r}\n}}\n", f.body)
        .unwrap();
    let mut f = F::new();
    let xs: Vec<Iv> = args.iter().map(|a| f.ends(a)).collect();
    let (r, p) = fast(&mut f, &xs);
    let r = f.pair(&r);
    let likely = f.v(format!("call i1 @llvm.expect.i1(i1 {p}, i1 true)"));
    writeln!(
        out,
        "define internal {IV} @__y_iv_{name}({params}) alwaysinline #0 {{\nentry:\n{}  br i1 {likely}, label %fast, label %slow\n\
         fast:\n  ret {IV} {r}\nslow:\n  %full = call {IV} @__y_iv_{name}_full({params})\n  ret {IV} %full\n}}\n",
        f.body
    )
    .unwrap();
}

fn binary_fast(out: &mut String, name: &str, full: fn(&mut F, &Iv, &Iv) -> Iv, fast: fn(&mut F, &Iv, &Iv) -> (Iv, String)) {
    with_fast_path(out, name, &["%x", "%y"], |f, v| full(f, &v[0], &v[1]), |f, v| fast(f, &v[0], &v[1]));
}

fn unary_fast(out: &mut String, name: &str, full: fn(&mut F, &Iv) -> Iv, fast: fn(&mut F, &Iv) -> (Iv, String)) {
    with_fast_path(out, name, &["%x"], |f, v| full(f, &v[0]), |f, v| fast(f, &v[0]));
}

/// A result with no NaN end: enough for `+`, `-`, `-x` and `sqrt`
/// (`ops`, "the fast paths").
fn no_nan(f: &mut F, r: Iv) -> (Iv, String) {
    let p = f.ordered(&r.0, &r.1);
    (r, p)
}

/// The interval functions: `sin`, `cos`, `tan`, `log` and `exp`.
pub(super) const FUNCTIONS: [&str; 5] = ["sin", "cos", "tan", "log", "exp"];

/// One interval function's helper, kept out of line (`noinline`): each is
/// about 1,000 to 1,400 instructions (`crate::interval::elementary`),
/// which inlining at every call would repeat.
fn function_helper(name: &str) -> String {
    let mut f = F::new();
    let x = f.ends("%x");
    let r = match name {
        "sin" => elementary::sin(&mut f, &x),
        "cos" => elementary::cos(&mut f, &x),
        "tan" => elementary::tan(&mut f, &x),
        "log" => elementary::log(&mut f, &x),
        "exp" => elementary::exp(&mut f, &x),
        other => unreachable!("not an interval function: {other}"),
    };
    let r = f.pair(&r);
    format!("define internal {IV} @__y_iv_{name}({IV} %x) noinline #0 {{\nentry:\n{}  ret {IV} {r}\n}}\n\n", f.body)
}

/// Every helper, the intrinsics they call, and the stop message.
fn helpers() -> String {
    let mut out = String::from("\n; Interval arithmetic (src/llvm_emitter/interval.rs, src/interval/ops.rs)\n");
    for op in ["add", "sub", "mul", "div"] {
        writeln!(out, "declare <2 x double> @llvm.x86.avx512.mask.{op}.sd.round(<2 x double>, <2 x double>, <2 x double>, i8, i32 immarg)").unwrap();
    }
    out.push_str("declare <2 x double> @llvm.x86.avx512.mask.sqrt.sd(<2 x double>, <2 x double>, <2 x double>, i8, i32 immarg)\n");
    out.push_str("declare void @llvm.x86.sse.stmxcsr(ptr)\n\n");
    // 9 = toward -inf, 10 = toward +inf, each with exceptions suppressed.
    for (dir, mode) in [("d", 9), ("u", 10)] {
        for op in ["add", "sub", "mul", "div"] {
            writeln!(
                out,
                "define internal double @__y_r{dir}_{op}(double %a, double %b) alwaysinline #0 {{\nentry:\n  \
                 %va = insertelement <2 x double> poison, double %a, i64 0\n  \
                 %vb = insertelement <2 x double> poison, double %b, i64 0\n  \
                 %r = call <2 x double> @llvm.x86.avx512.mask.{op}.sd.round(<2 x double> %va, <2 x double> %vb, <2 x double> %va, i8 -1, i32 {mode})\n  \
                 %x = extractelement <2 x double> %r, i64 0\n  ret double %x\n}}\n"
            )
            .unwrap();
        }
        writeln!(
            out,
            "define internal double @__y_r{dir}_sqrt(double %a) alwaysinline #0 {{\nentry:\n  \
             %va = insertelement <2 x double> poison, double %a, i64 0\n  \
             %r = call <2 x double> @llvm.x86.avx512.mask.sqrt.sd(<2 x double> %va, <2 x double> %va, <2 x double> %va, i8 -1, i32 {mode})\n  \
             %x = extractelement <2 x double> %r, i64 0\n  ret double %x\n}}\n"
        )
        .unwrap();
    }

    let mut f = F::new();
    let r = ops::make(&mut f, "%a", "%b");
    let r = f.pair(&r);
    define(&mut out, &format!("{IV} @__y_iv_make(double %a, double %b)"), f, &format!("{IV} {r}"));

    out.push_str("declare i1 @llvm.expect.i1(i1, i1)\n\n");
    binary_fast(&mut out, "add", ops::add, |f, x, y| {
        let r = ops::add_fast(f, x, y);
        no_nan(f, r)
    });
    binary_fast(&mut out, "sub", ops::sub, |f, x, y| {
        let r = ops::sub_fast(f, x, y);
        no_nan(f, r)
    });
    binary_fast(&mut out, "mul", ops::mul, |f, x, y| {
        let p = ops::mul_finite_ok(f, x, y);
        (ops::mul_fast_products(f, x, y), p)
    });
    binary_fast(&mut out, "div", ops::div, |f, x, y| {
        let p = ops::div_finite_ok(f, x, y);
        (ops::div_fast(f, x, y), p)
    });
    unary_fast(&mut out, "neg", ops::neg, |f, x| {
        let r = ops::neg_fast(f, x);
        no_nan(f, r)
    });
    unary_fast(&mut out, "sqrt", ops::sqrt, |f, x| {
        let r = ops::sqrt_fast(f, x);
        no_nan(f, r)
    });
    unary(&mut out, "abs", |f, x| ops::abs_or_square(f, x, false));
    unary_fast(&mut out, "square", |f, x| ops::abs_or_square(f, x, true), |f, x| {
        let p = ops::valid(f, x);
        (ops::square_fast(f, x), p)
    });
    binary(&mut out, "min", |f, x, y| ops::min_max(f, x, y, false));
    binary(&mut out, "max", |f, x, y| ops::min_max(f, x, y, true));
    binary(&mut out, "hull", ops::hull);
    binary(&mut out, "intersect", ops::intersect);

    for (name, op) in [("width", ops::width::<F> as fn(&mut F, &Iv) -> String), ("mid", ops::mid::<F>)] {
        let mut f = F::new();
        let x = f.ends("%x");
        let r = op(&mut f, &x);
        define(&mut out, &format!("double @__y_iv_{name}({IV} %x)"), f, &format!("double {r}"));
    }

    // Comparisons; `>` and `>=` swap the operands.
    for (name, rel) in [("lt", Rel::Lt), ("le", Rel::Le), ("eq", Rel::Eq), ("ne", Rel::Ne)] {
        let mut f = F::new();
        let x = f.ends("%x");
        let y = f.ends("%y");
        let r = ops::compare(&mut f, &x, &y, rel);
        define(&mut out, &format!("i8 @__y_iv_{name}({IV} %x, {IV} %y)"), f, &format!("i8 {r}"));
    }

    let mut f = F::new();
    let x = f.ends("%x");
    let r = ops::contains(&mut f, &x, "%l", "%h");
    define(&mut out, &format!("i8 @__y_iv_contains({IV} %x, double %l, double %h)"), f, &format!("i8 {r}"));

    let mut f = F::new();
    let x = f.ends("%x");
    let y = f.ends("%y");
    let r = ops::subset(&mut f, &x, &y);
    define(&mut out, &format!("i8 @__y_iv_subset({IV} %x, {IV} %y)"), f, &format!("i8 {r}"));

    // pow: the loop here, the signs and special cases in `ops::pow_finish`.
    let mut f = F::new();
    let x = ("%xl".to_string(), "%xh".to_string());
    let nbit = f.v("and i32 %n, 1".into());
    let n_odd = f.v(format!("icmp ne i32 {nbit}, 0"));
    let n_zero = f.v("icmp eq i32 %n, 0".into());
    let n_neg = f.v("icmp slt i32 %n, 0".into());
    let r = ops::pow_finish(&mut f, &x, "%rdl", "%rul", "%rdh", "%ruh", &n_odd, &n_zero, &n_neg);
    let r = f.pair(&r);
    write!(out, "{POW_LOOP}{}  ret {IV} {r}\n}}\n", f.body).unwrap();
    out.push_str(FPENV_HELPERS);
    out
}

/// `pow(x, n)`'s four binary powerings at once, of `|xl|` and `|xh|`, each
/// rounded down and rounded up (`crate::interval`'s order of products).
const POW_LOOP: &str = "
define internal { double, double } @__y_iv_pow({ double, double } %x, i32 %n) alwaysinline #0 {
entry:
  %xl = extractvalue { double, double } %x, 0
  %xh = extractvalue { double, double } %x, 1
  %al = call double @llvm.fabs.f64(double %xl)
  %ah = call double @llvm.fabs.f64(double %xh)
  br label %loop
loop:
  %e = phi i32 [ %n, %entry ], [ %e2, %body ]
  %rdl = phi double [ 1.0, %entry ], [ %rdl2, %body ]
  %bdl = phi double [ %al, %entry ], [ %bdl2, %body ]
  %rul = phi double [ 1.0, %entry ], [ %rul2, %body ]
  %bul = phi double [ %al, %entry ], [ %bul2, %body ]
  %rdh = phi double [ 1.0, %entry ], [ %rdh2, %body ]
  %bdh = phi double [ %ah, %entry ], [ %bdh2, %body ]
  %ruh = phi double [ 1.0, %entry ], [ %ruh2, %body ]
  %buh = phi double [ %ah, %entry ], [ %buh2, %body ]
  %go = icmp sgt i32 %e, 0
  br i1 %go, label %body, label %done
body:
  %bit = and i32 %e, 1
  %odd = icmp ne i32 %bit, 0
  %pdl = call double @__y_rd_mul(double %rdl, double %bdl)
  %pul = call double @__y_ru_mul(double %rul, double %bul)
  %pdh = call double @__y_rd_mul(double %rdh, double %bdh)
  %puh = call double @__y_ru_mul(double %ruh, double %buh)
  %rdl2 = select i1 %odd, double %pdl, double %rdl
  %rul2 = select i1 %odd, double %pul, double %rul
  %rdh2 = select i1 %odd, double %pdh, double %rdh
  %ruh2 = select i1 %odd, double %puh, double %ruh
  %e2 = lshr i32 %e, 1
  %more = icmp ne i32 %e2, 0
  %sdl = call double @__y_rd_mul(double %bdl, double %bdl)
  %sul = call double @__y_ru_mul(double %bul, double %bul)
  %sdh = call double @__y_rd_mul(double %bdh, double %bdh)
  %suh = call double @__y_ru_mul(double %buh, double %buh)
  %bdl2 = select i1 %more, double %sdl, double %bdl
  %bul2 = select i1 %more, double %sul, double %bul
  %bdh2 = select i1 %more, double %sdh, double %bdh
  %buh2 = select i1 %more, double %suh, double %buh
  br label %loop
done:
";

/// The check every function computing on intervals makes first: MXCSR's
/// flush-to-zero (bit 15), denormals-are-zero (bit 6) and rounding (bits 13
/// and 14) must all be clear.
const FPENV_HELPERS: &str = "
define internal void @__y_iv_check_fpenv(i32 %line) alwaysinline #0 {
entry:
  %m = alloca i32, align 4
  call void @llvm.x86.sse.stmxcsr(ptr %m)
  %v = load volatile i32, ptr %m, align 4
  %b = and i32 %v, 57408
  %bad = icmp ne i32 %b, 0
  br i1 %bad, label %stop, label %ok
stop:
  call void @__y_iv_fpenv_stop(i32 %line, i32 %v)
  unreachable
ok:
  ret void
}

define internal void @__y_iv_fpenv_stop(i32 %line, i32 %m) cold noreturn noinline {
entry:
  %p = call i32 (ptr, ...) @printf(ptr @.y_iv_fpenv, i32 %line, i32 %m)
  call void @exit(i32 1)
  unreachable
}
";

const FPENV_MESSAGE: &str = "Y: line %d: the CPU's floating-point control register (MXCSR %#x) flushes subnormal numbers to zero or rounds other than to nearest, so interval ends would be wrong\n";

impl LlvmEmitter {
    /// A function of this module, not a built-in of that name.
    fn iv_user_fn(&self, name: &str) -> bool {
        self.fn_llvm_params.contains_key(name)
    }

    /// The interval built-in a call names, if it is one here (`sqrt` of a
    /// number is the float function, `crate::float_math`).
    fn iv_builtin(&self, func: &Expr, args: &[Expr]) -> Option<(String, &'static str)> {
        let name = self.emit_call_target(func);
        if self.iv_user_fn(&name) || self.float_meaning(&name, args).is_some_and(|m| m != Ok(Meaning::Interval)) {
            return None;
        }
        builtin_signature(&name).map(|(_, r)| (name, r))
    }

    /// `Interval` or `Tribool`, if that is the type of `expr`'s value.
    pub(super) fn iv_kind(&self, expr: &Expr) -> Option<Kind> {
        match expr {
            Expr::Ident(name, _) => self.locals_ast_type.get(name).and_then(|n| Kind::of_name(n)),
            Expr::Call { func, args, .. } => {
                let name = self.emit_call_target(func);
                if self.iv_user_fn(&name) {
                    return self.fn_ast_returns.get(&name).and_then(|n| Kind::of_name(n));
                }
                self.iv_builtin(func, args).and_then(|(_, r)| Kind::of_name(r))
            }
            Expr::BinaryOp { left, op, right, .. } => {
                let has = self.iv_kind(left) == Some(Kind::Interval) || self.iv_kind(right) == Some(Kind::Interval);
                match op {
                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div if has => Some(Kind::Interval),
                    BinaryOp::Eq | BinaryOp::NotEq | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
                        if has => Some(Kind::Tribool),
                    _ => None,
                }
            }
            Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } => {
                (self.iv_kind(operand) == Some(Kind::Interval)).then_some(Kind::Interval)
            }
            _ => None,
        }
    }

    /// `infer_type`'s answer for interval expressions and the built-ins.
    pub(super) fn interval_infer_type(&self, expr: &Expr) -> Option<String> {
        if let Some(k) = self.iv_kind(expr) {
            return Some(k.llvm().into());
        }
        if let Expr::Call { func, args, .. } = expr {
            return match self.iv_builtin(func, args)?.1 {
                "F64" => Some("double".into()),
                "bool" => Some("i1".into()),
                _ => None,
            };
        }
        None
    }

    /// `infer_ast_type`'s answer, likewise.
    pub(super) fn interval_infer_ast_type(&self, expr: &Expr) -> Option<String> {
        if let Some(k) = self.iv_kind(expr) {
            return Some(if k == Kind::Interval { INTERVAL } else { TRIBOOL }.into());
        }
        if let Expr::Call { func, args, .. } = expr {
            return self.iv_builtin(func, args).map(|(_, r)| r.to_string());
        }
        None
    }

    /// The lowering of an interval expression, a Tribool, or a built-in on
    /// them; `None` for anything else, which `emit_expr` lowers as before.
    pub(super) fn emit_interval_expr(&mut self, expr: &Expr) -> Option<String> {
        if self.iv_raw_call {
            // The call itself, not its interval meaning (`iv_user_call`).
            self.iv_raw_call = false;
            return None;
        }
        match self.iv_kind(expr) {
            Some(Kind::Interval) => return Some(self.iv_value(expr)),
            Some(Kind::Tribool) => return Some(self.tri_value(expr)),
            None => {}
        }
        let Expr::Call { func, args, span } = expr else { return None };
        let (name, _) = self.iv_builtin(func, args)?;
        let line = span.line;
        Some(match name.as_str() {
            "lo" | "hi" => {
                let x = self.iv_value(&args[0]);
                let out = self.fresh_tmp();
                let i = if name == "lo" { 0 } else { 1 };
                writeln!(self.output, "  {out} = extractvalue {IV} {x}, {i}").unwrap();
                out
            }
            "width" | "mid" => {
                let x = self.iv_value(&args[0]);
                self.iv_call(&name, "double", &[format!("{IV} {x}")], line)
            }
            "is_valid" | "is_empty" => {
                let x = self.iv_value(&args[0]);
                let lo = self.fresh_tmp();
                writeln!(self.output, "  {lo} = extractvalue {IV} {x}, 0").unwrap();
                let out = self.fresh_tmp();
                if name == "is_valid" {
                    writeln!(self.output, "  {out} = fcmp ord double {lo}, {lo}").unwrap();
                } else {
                    writeln!(self.output, "  {out} = fcmp oeq double {lo}, {INF}").unwrap();
                }
                out
            }
            "certainly" | "possibly" => {
                let c = self.tri_value(&args[0]);
                let out = self.fresh_tmp();
                let (pred, v) = if name == "certainly" { ("eq", 1) } else { ("ne", 0) };
                writeln!(self.output, "  {out} = icmp {pred} i8 {c}, {v}").unwrap();
                out
            }
            _ => return None,
        })
    }

    fn iv_refuse(&mut self, line: usize, what: &str) -> String {
        self.emit_errors.push(format!("[LLVM host backend] line {line}: {what}"));
        Kind::Interval.claims_nothing().into()
    }

    /// A call of a helper: marks the function as computing on intervals.
    fn iv_call(&mut self, helper: &str, ret: &str, args: &[String], _line: usize) -> String {
        self.needs_interval = true;
        self.iv_used_in_fn = true;
        let out = self.fresh_tmp();
        writeln!(self.output, "  {out} = call {ret} @__y_iv_{helper}({})", args.join(", ")).unwrap();
        out
    }

    /// A call of a function of this program that returns an interval or a
    /// Tribool, lowered as an ordinary call.
    fn iv_user_call(&mut self, expr: &Expr) -> String {
        self.iv_raw_call = true;
        let v = self.emit_expr(expr, None, None);
        self.iv_raw_call = false;
        v
    }

    /// `expr` as an interval value (`{ double, double }`).
    pub(super) fn iv_value(&mut self, expr: &Expr) -> String {
        let line = expr.span().line;
        match literal_bounds(expr) {
            Some(Ok((l, h))) => {
                self.needs_interval = true;
                return format!("{{ double {}, double {} }}", hex(l), hex(h));
            }
            Some(Err(e)) => return self.iv_refuse(line, &e),
            None => {}
        }
        match expr {
            Expr::Ident(name, _) if self.iv_kind(expr) == Some(Kind::Interval) => {
                self.needs_interval = true;
                self.emit_load(&format!("%{name}"), IV)
            }
            Expr::Call { func, args, .. } => {
                let target = self.emit_call_target(func);
                if self.iv_user_fn(&target) {
                    if self.fn_ast_returns.get(&target).map(String::as_str) == Some(INTERVAL) {
                        self.needs_interval = true;
                        return self.iv_user_call(expr);
                    }
                    return self.iv_refuse(line, &format!("`{target}` does not return an Interval"));
                }
                match target.as_str() {
                    "interval" => {
                        let lo = match literal_bounds(&args[0]) {
                            Some(Ok((l, _))) => hex(l),
                            Some(Err(e)) => return self.iv_refuse(line, &e),
                            None => self.emit_expr(&args[0], None, Some("double".into())),
                        };
                        let hi = match literal_bounds(&args[1]) {
                            Some(Ok((_, h))) => hex(h),
                            Some(Err(e)) => return self.iv_refuse(line, &e),
                            None => self.emit_expr(&args[1], None, Some("double".into())),
                        };
                        self.iv_call("make", IV, &[format!("double {lo}"), format!("double {hi}")], line)
                    }
                    "entire" => {
                        self.needs_interval = true;
                        format!("{{ double {NINF}, double {INF} }}")
                    }
                    "empty" => {
                        self.needs_interval = true;
                        format!("{{ double {INF}, double {NINF} }}")
                    }
                    "sqrt" | "abs" | "square" => {
                        let x = self.iv_value(&args[0]);
                        self.iv_call(&target, IV, &[format!("{IV} {x}")], line)
                    }
                    name if FUNCTIONS.contains(&name) => {
                        let name = FUNCTIONS.iter().copied().find(|f| *f == name).unwrap();
                        let x = self.iv_value(&args[0]);
                        self.iv_functions.insert(name);
                        self.iv_call(name, IV, &[format!("{IV} {x}")], line)
                    }
                    "pi" => {
                        self.needs_interval = true;
                        let (l, h) = elementary::PI;
                        format!("{{ double 0x{l:016X}, double 0x{h:016X} }}")
                    }
                    "pow" => {
                        let x = self.iv_value(&args[0]);
                        let n = self.emit_expr(&args[1], None, Some("i32".into()));
                        self.iv_call("pow", IV, &[format!("{IV} {x}"), format!("i32 {n}")], line)
                    }
                    "min" | "max" | "hull" | "intersect" => {
                        let x = self.iv_value(&args[0]);
                        let y = self.iv_value(&args[1]);
                        self.iv_call(&target, IV, &[format!("{IV} {x}"), format!("{IV} {y}")], line)
                    }
                    other => self.iv_refuse(line, &format!("`{other}` does not give an Interval")),
                }
            }
            Expr::BinaryOp { left, op, right, .. } => {
                let helper = match op {
                    BinaryOp::Add => "add",
                    BinaryOp::Sub => "sub",
                    BinaryOp::Mul => "mul",
                    BinaryOp::Div => "div",
                    _ => return self.iv_refuse(line, "this operator does not give an Interval"),
                };
                let x = self.iv_value(left);
                let y = self.iv_value(right);
                self.iv_call(helper, IV, &[format!("{IV} {x}"), format!("{IV} {y}")], line)
            }
            Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } => {
                let x = self.iv_value(operand);
                self.iv_call("neg", IV, &[format!("{IV} {x}")], line)
            }
            _ => self.iv_refuse(line, "this expression has no Interval lowering"),
        }
    }

    /// `expr` as a Tribool (`i8`: 0 false, 1 true, 2 unknown).
    pub(super) fn tri_value(&mut self, expr: &Expr) -> String {
        let line = expr.span().line;
        match expr {
            Expr::Ident(name, _) if self.iv_kind(expr) == Some(Kind::Tribool) => {
                self.emit_load(&format!("%{name}"), TRI)
            }
            Expr::BinaryOp { left, op, right, .. } => {
                let (helper, swap) = match op {
                    BinaryOp::Lt => ("lt", false),
                    BinaryOp::Le => ("le", false),
                    BinaryOp::Gt => ("lt", true),
                    BinaryOp::Ge => ("le", true),
                    BinaryOp::Eq => ("eq", false),
                    BinaryOp::NotEq => ("ne", false),
                    _ => {
                        self.iv_refuse(line, "this operator does not give a Tribool");
                        return "2".into();
                    }
                };
                let x = self.iv_value(left);
                let y = self.iv_value(right);
                let (a, b) = if swap { (y, x) } else { (x, y) };
                self.iv_call(helper, TRI, &[format!("{IV} {a}"), format!("{IV} {b}")], line)
            }
            Expr::Call { func, args, .. } => {
                let target = self.emit_call_target(func);
                if self.iv_user_fn(&target) {
                    if self.fn_ast_returns.get(&target).map(String::as_str) == Some(TRIBOOL) {
                        return self.iv_user_call(expr);
                    }
                    self.iv_refuse(line, &format!("`{target}` does not return a Tribool"));
                    return "2".into();
                }
                match target.as_str() {
                    "contains" => {
                        let x = self.iv_value(&args[0]);
                        let (l, h) = match literal_bounds(&args[1]) {
                            Some(Ok((l, h))) => (hex(l), hex(h)),
                            Some(Err(e)) => {
                                self.iv_refuse(line, &e);
                                return "2".into();
                            }
                            None => {
                                let v = self.emit_expr(&args[1], None, Some("double".into()));
                                (v.clone(), v)
                            }
                        };
                        self.iv_call("contains", TRI, &[format!("{IV} {x}"), format!("double {l}"), format!("double {h}")], line)
                    }
                    "subset" => {
                        let x = self.iv_value(&args[0]);
                        let y = self.iv_value(&args[1]);
                        self.iv_call("subset", TRI, &[format!("{IV} {x}"), format!("{IV} {y}")], line)
                    }
                    other => {
                        self.iv_refuse(line, &format!("`{other}` does not give a Tribool"));
                        "2".into()
                    }
                }
            }
            _ => {
                self.iv_refuse(line, "this expression has no Tribool lowering");
                "2".into()
            }
        }
    }

    /// `expr` as a value of `kind`.
    pub(super) fn iv_kind_value(&mut self, expr: &Expr, kind: Kind) -> String {
        match kind {
            Kind::Interval => self.iv_value(expr),
            Kind::Tribool => self.tri_value(expr),
        }
    }

    /// `target op= value` on an interval.
    pub(super) fn iv_compound(&mut self, target: &Expr, op: &BinaryOp, value: &Expr) -> String {
        let line = target.span().line;
        let helper = match op {
            BinaryOp::Add => "add",
            BinaryOp::Sub => "sub",
            BinaryOp::Mul => "mul",
            BinaryOp::Div => "div",
            _ => return self.iv_refuse(line, "this compound assignment is not defined on intervals"),
        };
        let x = self.iv_value(target);
        let y = self.iv_value(value);
        self.iv_call(helper, IV, &[format!("{IV} {x}"), format!("{IV} {y}")], line)
    }

    /// At the end of a function: if it computed on intervals, check the
    /// floating-point state on entry (`FPENV_HELPERS`).
    pub(super) fn iv_finish_function(&mut self, entry_offset: usize, line: usize) {
        if !self.iv_used_in_fn {
            return;
        }
        self.iv_used_in_fn = false;
        self.output.insert_str(entry_offset, &format!("  call void @__y_iv_check_fpenv(i32 {line})\n"));
    }

    /// The helpers, at the end of the module, if any were used.
    pub(super) fn iv_finish_module(&mut self) {
        if !self.needs_interval {
            return;
        }
        if !self.host_avx512 {
            self.emit_errors.push(
                "[LLVM host backend] `Interval` arithmetic on the CPU uses AVX-512's per-instruction \
                 rounding (`vaddsd {rd-sae}` ...), and this host has no AVX-512 (or --portable was \
                 given). Run it as a GPU kernel (--emit-ptx), or on a CPU with AVX-512."
                    .into(),
            );
        }
        writeln!(
            self.output,
            "@.y_iv_fpenv = private unnamed_addr constant [{} x i8] c\"{}\\00\"",
            FPENV_MESSAGE.len() + 1,
            crate::cpu_gemm::llvm_escape(FPENV_MESSAGE)
        )
        .unwrap();
        if !self.output.contains("declare double @llvm.fabs.f64(") {
            self.output.push_str("declare double @llvm.fabs.f64(double)\n");
        }
        self.output.push_str(&helpers());
        if !self.iv_functions.is_empty() {
            if !self.output.contains("declare double @llvm.roundeven.f64(") {
                self.output.push_str("declare double @llvm.roundeven.f64(double)\n\n");
            }
            for name in std::mem::take(&mut self.iv_functions) {
                self.output.push_str(&function_helper(name));
            }
        }
    }
}
