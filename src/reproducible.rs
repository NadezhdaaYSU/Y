//! `@reproducible`: a function or kernel whose result is the same bits on
//! every backend, GPU, launch shape and run, or a program refused by name
//! (manual 20.12).
//!
//! This module decides what such a function may contain. It accepts a short
//! list of forms and refuses everything else, naming it, so a construct this
//! list does not know is refused rather than assumed safe:
//!
//! - integers of the eight types, computed by the one rule of
//!   `crate::int_rules` (every backend follows it since Stage 5);
//! - `F32` and `F64` values with `+ - * /`, unary `-`, comparisons and `as`;
//!   each operation rounds once to nearest in its operands' type. A float
//!   literal beside a float operand takes that operand's type (its nearest
//!   value there). The backends compute exactly that inside a
//!   `@reproducible` function: the LLVM backend does not widen an `F32`
//!   operation beside a literal to `F64`, and the PTX backend does not fuse
//!   `a * b + c` into one `fma` and divides `F32` with `div.rn`, not
//!   `div.approx`;
//! - `Bool`, `&&`, `||`, `!`, `if`, `while`, `for`, `break`, `return`,
//!   `@safe` blocks, typed and untyped `let`s, assignment;
//! - calls of other `@reproducible` functions (never itself, directly or
//!   through others), `print_int`, `print_f32`, `print_f64`, `println` of a
//!   string, the four bit-reinterpretation built-ins, the population counts,
//!   `mul_hi_u64`, `clz_u64`, and the float functions whose every result is
//!   the exact one rounded once (`crate::float_math`): `sqrt`, `fma`, `exp`,
//!   `log`, `sin`, `cos` and `pow`;
//! - in a kernel: `global_thread_id()`, buffers (`GlobalMemory<T>`
//!   parameters, each with `@min_len(n)`), `@ZeroDrift` accumulators and
//!   `drift_add_to`.
//!
//! A NaN that leaves a `@reproducible` function (its return value, a store
//! to a buffer, `f32_to_bits` or `f64_to_bits`) is the one quiet NaN
//! `0x7FC00000` / `0x7FF8000000000000` on every backend: the NaN a CPU makes
//! and the one a GPU makes differ in their sign and payload bits.
//!
//! A kernel's result is the elements it writes. Each thread reads its
//! position only through `global_thread_id()` (the block and grid shape are
//! refused), writes a buffer only at an index that is a `let` bound to
//! `global_thread_id()` and never assigned, and reads a buffer it writes only
//! there, so no element depends on another thread or on how the launch was
//! divided; every index is checked against the buffer's `@min_len` when the
//! kernel runs. Two parameters must be two buffers (the `--record` launcher
//! allocates each one).

use crate::ast::*;
use crate::int_rules::{self, IntTy, Operand};
use std::collections::{HashMap, HashSet};

/// The first `@reproducible` item, for the backends that refuse them.
pub fn first_use(prog: &Program) -> Option<String> {
    fn find(items: &[Item]) -> Option<String> {
        for item in items {
            match item {
                Item::Func(f) if f.reproducible.is_some() => {
                    return Some(format!("Line {}: function `{}`", f.span.line, f.name))
                }
                Item::Kernel(k) if k.reproducible.is_some() => {
                    return Some(format!("Line {}: kernel `{}`", k.span.line, k.name))
                }
                Item::Module(m) => {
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

/// Why `flag` refuses a `@reproducible` function.
pub fn backend_refusal(flag: &str, site: &str) -> String {
    format!(
        "{site} is @reproducible, and {flag} does not compile @reproducible code. It is compiled \
         by the LLVM backend (the default, --emit-llvm and --jit) and by --emit-ptx, which give \
         it the same bits."
    )
}

/// The top-level `@reproducible` functions, by name.
pub fn functions(prog: &Program) -> HashMap<String, FuncDecl> {
    prog.items
        .iter()
        .filter_map(|i| match i {
            Item::Func(f) if f.reproducible.is_some() => Some((f.name.clone(), f.clone())),
            _ => None,
        })
        .collect()
}

/// A float type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fw {
    F32,
    F64,
}

impl Fw {
    pub fn name(self) -> &'static str {
        match self {
            Fw::F32 => "F32",
            Fw::F64 => "F64",
        }
    }
}

/// A value's type in `@reproducible` code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    Int(IntTy),
    Float(Fw),
    Bool,
}

impl Ty {
    pub fn name(self) -> &'static str {
        match self {
            Ty::Int(t) => t.name(),
            Ty::Float(f) => f.name(),
            Ty::Bool => "Bool",
        }
    }

    /// A scalar type written in the source.
    pub fn of(t: &Type) -> Option<Ty> {
        let n = match t {
            Type::Primitive(n, _) | Type::Ident(n, _) => n.as_str(),
            _ => return None,
        };
        match n {
            "F32" | "f32" => Some(Ty::Float(Fw::F32)),
            "F64" | "f64" => Some(Ty::Float(Fw::F64)),
            "Bool" | "bool" => Some(Ty::Bool),
            _ => IntTy::named(n).map(Ty::Int),
        }
    }
}

/// The element type of a `GlobalMemory<T>` parameter.
pub fn buffer_elem(t: &Type) -> Option<Ty> {
    match t {
        Type::Generic { base, args, .. } if base == "GlobalMemory" && args.len() == 1 => match &args[0] {
            GenericArg::Type(t) => Ty::of(t),
            _ => None,
        },
        _ => None,
    }
}

/// How a buffer's length is stated: `@min_len(n)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MinLen {
    Literal(u64),
    Param(String),
}

/// What the PTX backend and the `--record` launcher need to know about a
/// `@reproducible` kernel's buffers.
#[derive(Clone, Debug, Default)]
pub struct KernelFacts {
    /// Each buffer parameter: its element type and `@min_len`.
    pub buffers: Vec<(String, Ty, MinLen)>,
    /// Buffers the kernel stores to (`B[i] = ...`).
    pub written: HashSet<String>,
    /// The accumulator and output buffers of `drift_add_to`.
    pub drift: HashSet<String>,
}

impl KernelFacts {
    pub fn min_len(&self, name: &str) -> Option<&MinLen> {
        self.buffers.iter().find(|b| b.0 == name).map(|b| &b.2)
    }
}

/// The buffers of a kernel (its `@min_len`s, what it writes), without
/// checking anything else. `None` if a buffer parameter has no `@min_len`
/// that names a literal or a scalar parameter (`check` refuses that).
pub fn kernel_facts(k: &KernelDecl) -> Option<KernelFacts> {
    let mut facts = KernelFacts::default();
    for p in &k.params {
        if let Some(elem) = buffer_elem(&p.ty) {
            let m = p.vec_facts.as_ref().and_then(|f| f.min_len.as_deref())?;
            let ml = match m {
                Expr::IntLit(v, _) if *v >= 0 => MinLen::Literal(*v as u64),
                Expr::Ident(n, _) => MinLen::Param(n.clone()),
                _ => return None,
            };
            facts.buffers.push((p.name.clone(), elem, ml));
        }
    }
    let mut written = HashSet::new();
    let mut drift = HashSet::new();
    walk_block(&k.body, &mut |s| match s {
        Stmt::Assign { target: Expr::Index { base, .. }, .. }
        | Stmt::CompoundAssign { target: Expr::Index { base, .. }, .. } => {
            if let Expr::Ident(n, _) = &**base {
                written.insert(n.clone());
            }
        }
        Stmt::Expr(Expr::Call { func, args, .. }) => {
            if matches!(&**func, Expr::Ident(n, _) if n == "drift_add_to") {
                for a in args.iter().take(2) {
                    if let Expr::Ident(n, _) = a {
                        drift.insert(n.clone());
                    }
                }
            }
        }
        _ => {}
    });
    facts.written = written;
    facts.drift = drift;
    Some(facts)
}

/// Calls `f` on every statement of `b`, nested blocks included.
fn walk_block(b: &Block, f: &mut impl FnMut(&Stmt)) {
    for s in &b.stmts {
        f(s);
        match s {
            Stmt::For { body, .. } | Stmt::While { body, .. } => walk_block(body, f),
            Stmt::If { then_block, else_block, .. } => {
                walk_block(then_block, f);
                if let Some(e) = else_block {
                    walk_block(e, f);
                }
            }
            Stmt::SafeBlock(b, _) | Stmt::GhostBlock(b, _) | Stmt::Chisel(b, _) => walk_block(b, f),
            Stmt::ClockDomainBlock { body, .. } | Stmt::HintBlock { body, .. } => walk_block(body, f),
            _ => {}
        }
    }
}

/// Calls `f` on every call's callee name in `e`.
fn calls_in_expr(e: &Expr, f: &mut impl FnMut(&str, &Span)) {
    match e {
        Expr::Call { func, args, span } => {
            if let Expr::Ident(n, _) = &**func {
                f(n, span);
            }
            calls_in_expr(func, f);
            for a in args {
                calls_in_expr(a, f);
            }
        }
        Expr::GenericCall { func, args, .. } => {
            calls_in_expr(func, f);
            for a in args {
                calls_in_expr(a, f);
            }
        }
        Expr::Index { base, index, .. } => {
            calls_in_expr(base, f);
            calls_in_expr(index, f);
        }
        Expr::MemberAccess { base, .. } => calls_in_expr(base, f),
        Expr::BinaryOp { left, right, .. } => {
            calls_in_expr(left, f);
            calls_in_expr(right, f);
        }
        Expr::UnaryOp { operand, .. } => calls_in_expr(operand, f),
        Expr::Cast { expr, .. } => calls_in_expr(expr, f),
        Expr::StructLit { fields, .. } => {
            for (_, v) in fields {
                calls_in_expr(v, f);
            }
        }
        Expr::BlockExpr(b, _) => calls_in_block(b, f),
        _ => {}
    }
}

pub(crate) fn calls_in_block(b: &Block, f: &mut impl FnMut(&str, &Span)) {
    for s in &b.stmts {
        match s {
            Stmt::Let { init: Some(e), .. } | Stmt::Expr(e) | Stmt::Return(Some(e), _) => calls_in_expr(e, f),
            Stmt::Assign { target, value, .. } | Stmt::CompoundAssign { target, value, .. } => {
                calls_in_expr(target, f);
                calls_in_expr(value, f);
            }
            Stmt::For { start, end, step, body, .. } => {
                calls_in_expr(start, f);
                calls_in_expr(end, f);
                if let Some(s) = step {
                    calls_in_expr(s, f);
                }
                calls_in_block(body, f);
            }
            Stmt::While { condition, body, .. } => {
                calls_in_expr(condition, f);
                calls_in_block(body, f);
            }
            Stmt::If { condition, then_block, else_block, .. } => {
                calls_in_expr(condition, f);
                calls_in_block(then_block, f);
                if let Some(e) = else_block {
                    calls_in_block(e, f);
                }
            }
            Stmt::Match { scrutinee, arms, .. } => {
                calls_in_expr(scrutinee, f);
                for a in arms {
                    calls_in_expr(&a.body, f);
                }
            }
            Stmt::SafeBlock(b, _) | Stmt::GhostBlock(b, _) | Stmt::Chisel(b, _) => calls_in_block(b, f),
            Stmt::ClockDomainBlock { body, .. } | Stmt::HintBlock { body, .. } => calls_in_block(body, f),
            _ => {}
        }
    }
}

/// The `@reproducible` functions a kernel's code reaches, directly or
/// through other `@reproducible` functions.
fn reached_from_kernels(prog: &Program, fns: &HashMap<String, FuncDecl>) -> HashSet<String> {
    let mut seen = HashSet::new();
    let mut todo: Vec<String> = Vec::new();
    for item in &prog.items {
        if let Item::Kernel(k) = item {
            calls_in_block(&k.body, &mut |n, _| {
                if fns.contains_key(n) {
                    todo.push(n.to_string());
                }
            });
        }
    }
    while let Some(n) = todo.pop() {
        if !seen.insert(n.clone()) {
            continue;
        }
        calls_in_block(&fns[&n].body, &mut |c, _| {
            if fns.contains_key(c) {
                todo.push(c.to_string());
            }
        });
    }
    seen
}

/// Why each built-in that is not accepted is refused, where there is more to
/// say than that it is not on the list.
fn refusal_reason(name: &str) -> &'static str {
    match name {
        "thread_idx" | "thread_id" | "thread_idx_x" | "thread_idx_y" | "thread_idx_z" | "block_idx_x"
        | "block_idx_y" | "block_idx_z" | "block_dim_x" | "block_dim_y" | "block_dim_z" | "grid_dim_x"
        | "grid_dim_y" | "grid_dim_z" | "lane_id" | "warp_id" | "block_arange" => {
            "it depends on how the launch is divided into blocks; a thread's position is global_thread_id()"
        }
        "atomic_add" | "atomic_max" | "atomic_min" | "atomic_cas" | "atomic_exch" | "drift_add_at" | "drift_finish"
        | "drift_close" | "drift_convert" => {
            "the order the threads reach it changes from run to run"
        }
        "warp_reduce_sum" | "warp_reduce_max" | "shfl_sync_bfly" | "shfl_sync_bfly_b32" | "shfl_sync_idx"
        | "barrier_sync" | "membar" | "shared_alloc_u32" | "shared_load_v4" => {
            "it exchanges values between threads, so a result depends on the launch shape"
        }
        "tan" | "tanh" | "exp2" | "log2" | "rsqrt" | "erf" => {
            "Y has no version of it that gives the same bits everywhere; it has sqrt, fma, exp, log, sin, cos and pow"
        }
        "sqrtf" | "math_sqrt" => "write `sqrt`, which takes an F32 or an F64 and gives the same bits everywhere",
        "min" | "max" | "abs" => "write it with `if`, so every backend compares the same way",
        "print" | "printf" | "read_file" | "write_file" | "read" | "exit" => {
            "it reads or writes outside the program, which the run record does not capture"
        }
        _ => "it is not one of the forms @reproducible accepts",
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum V {
    T(Ty),
    IntLit(i64),
    FloatLit(f64),
    Str,
    Void,
    /// Already refused; nothing more is said about it.
    Bad,
}

#[derive(Clone, Debug)]
struct Local {
    ty: Ty,
    /// A `let` bound to `global_thread_id()`.
    tid: bool,
    /// A `@ZeroDrift` accumulator.
    drift: bool,
    /// May not be assigned (a thread index, a `@min_len` parameter).
    fixed: bool,
    /// An array of `ty`s: a local `[T; N]` or a `&[T; N]` / `&mut [T; N]`
    /// parameter.
    arr: Option<Arr>,
}

/// A local array or an array parameter: `len` elements.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Arr {
    len: u64,
    /// Its elements may be stored to: a local array, or a `&mut` parameter.
    mutable: bool,
    /// A parameter (passed on by its name), not a local (passed as `&a` or
    /// `&mut a`).
    param: bool,
}

/// The longest array @reproducible code declares, in elements.
pub const MAX_ARRAY_LEN: u64 = 4096;

/// `[T; N]`: `None` when `t` is not an array type, else its element type
/// and length, or why @reproducible code does not hold it. The element is
/// an I32, U32, I64 or U64, and the length an integer literal from 1 to
/// `MAX_ARRAY_LEN`.
pub fn array_type(t: &Type) -> Option<Result<(IntTy, u64), String>> {
    let Type::Array { element, size, .. } = t else { return None };
    let elem = match Ty::of(element) {
        Some(Ty::Int(i)) if i.bits == 32 || i.bits == 64 => i,
        _ => return Some(Err("a local array of GPU or @reproducible code holds I32, U32, I64 or U64".into())),
    };
    match &**size {
        Expr::IntLit(n, _) if *n >= 1 && (*n as u64) <= MAX_ARRAY_LEN => Some(Ok((elem, *n as u64))),
        _ => Some(Err(format!(
            "a local array of GPU or @reproducible code has a length that is an integer literal from 1 to {MAX_ARRAY_LEN}"
        ))),
    }
}

/// A `&[T; N]` or `&mut [T; N]` parameter type: its element, length and
/// whether it is `&mut`, or why @reproducible code does not take it.
pub fn array_param_type(t: &Type) -> Option<Result<(IntTy, u64, bool), String>> {
    let Type::Reference { mutable, inner, .. } = t else { return None };
    match array_type(inner)? {
        Ok((e, n)) => Some(Ok((e, n, *mutable))),
        Err(why) => Some(Err(why)),
    }
}

struct Ctx<'a> {
    fns: &'a HashMap<String, FuncDecl>,
    /// Every top-level function's name.
    user_fns: &'a HashSet<String>,
    from_kernel: &'a HashSet<String>,
    errors: Vec<String>,
    /// "function `f`" or "kernel `k`".
    what: String,
    scopes: Vec<HashMap<String, Local>>,
    /// In a kernel: its buffers (element type) and facts.
    buffers: HashMap<String, Ty>,
    facts: Option<KernelFacts>,
    kernel: bool,
    /// The function may print (it is not reached from a kernel).
    may_print: bool,
    ret: Option<Ty>,
    /// Names of refused `let`s.
    refused: HashSet<String>,
}

impl<'a> Ctx<'a> {
    fn err(&mut self, line: usize, msg: String) {
        self.errors.push(format!("Line {line}: in @reproducible {}: {msg}", self.what));
    }

    fn lookup(&self, n: &str) -> Option<&Local> {
        self.scopes.iter().rev().find_map(|s| s.get(n))
    }

    fn bind(&mut self, n: &str, l: Local) {
        self.scopes.last_mut().unwrap().insert(n.to_string(), l);
    }

    /// `v` is usable where a `want` is expected: the same type, or a literal
    /// that is a value of it.
    fn fits(&mut self, v: V, want: Ty, line: usize, what: &str) {
        match (v, want) {
            (V::Bad, _) => {}
            (V::T(t), w) if t == w => {}
            (V::IntLit(x), Ty::Int(t)) => {
                if (x as i128) < t.min() || (x as i128) > t.max() {
                    self.err(line, format!("{what}: the literal {x} is not a {}", t.name()));
                }
            }
            (V::FloatLit(_), Ty::Float(_)) => {}
            (got, w) => {
                let g = match got {
                    V::T(t) => t.name().to_string(),
                    V::IntLit(_) => "an integer literal".into(),
                    V::FloatLit(_) => "a float literal".into(),
                    V::Str => "a string".into(),
                    V::Void => "no value".into(),
                    V::Bad => unreachable!(),
                };
                self.err(line, format!("{what} is {g} where a {} is expected; convert it with `as`", w.name()));
            }
        }
    }

    /// The type of a value that must be one (not a literal alone).
    fn concrete(&mut self, v: V, line: usize, what: &str) -> Option<Ty> {
        match v {
            V::T(t) => Some(t),
            V::IntLit(x) => Some(Ty::Int(int_rules::literal_type(x))),
            V::FloatLit(_) => {
                self.err(line, format!("{what} is a float literal on its own; give it a type, F32 or F64"));
                None
            }
            V::Str => {
                self.err(line, format!("{what} is a string, which only `println` takes"));
                None
            }
            V::Void => {
                self.err(line, format!("{what} has no value"));
                None
            }
            V::Bad => None,
        }
    }

    fn check_block(&mut self, b: &Block) {
        self.scopes.push(HashMap::new());
        for s in &b.stmts {
            self.check_stmt(s);
        }
        self.scopes.pop();
    }

    fn check_stmt(&mut self, s: &Stmt) {
        self.check_stmt_inner(s);
        // A refused `let` binds nothing; its name is remembered, so that a
        // use of it is not refused a second time as an unknown name.
        if let Stmt::Let { name, .. } = s {
            if self.scopes.last().is_some_and(|sc| !sc.contains_key(name)) {
                self.refused.insert(name.clone());
            }
        }
    }

    fn check_stmt_inner(&mut self, s: &Stmt) {
        let line = s.span().line;
        match s {
            Stmt::Let { name, ty, init, cache_policy, zero_drift, bounds, vec_facts, .. } => {
                if cache_policy.is_some() {
                    self.err(line, "`@cache_policy` is not part of @reproducible".into());
                }
                if vec_facts.is_some() {
                    self.err(line, "`@min_len` and `@elems` on a `let` are not part of @reproducible".into());
                }
                if bounds.is_some() && zero_drift.is_none() {
                    self.err(line, "`@bounds` on a `let` is not part of @reproducible".into());
                }
                // `let a: [T; N] = {};`, every element zero.
                if let Some(arr) = ty.as_ref().and_then(array_type) {
                    let (elem, len) = match arr {
                        Ok(a) => a,
                        Err(why) => {
                            self.err(line, format!("`{name}`: {why}"));
                            return;
                        }
                    };
                    if zero_drift.is_some() {
                        self.err(line, format!("`@ZeroDrift` on the array `{name}`"));
                        return;
                    }
                    if !matches!(init, Some(Expr::ZeroInit(_))) {
                        self.err(line, format!(
                            "the array `{name}` starts as `{{}}`, every element zero; no other start is part of @reproducible"
                        ));
                        return;
                    }
                    self.bind(name, Local {
                        ty: Ty::Int(elem),
                        tid: false,
                        drift: false,
                        fixed: false,
                        arr: Some(Arr { len, mutable: true, param: false }),
                    });
                    return;
                }
                let declared = match ty {
                    Some(t) => match Ty::of(t) {
                        Some(t) => Some(t),
                        None => {
                            self.err(line, format!("`{name}` has a type @reproducible does not accept (integers, F32, F64 and Bool only)"));
                            return;
                        }
                    },
                    None => None,
                };
                let Some(init) = init else {
                    self.err(line, format!("`{name}` has no value; give it one where it is declared"));
                    return;
                };
                if zero_drift.is_some() {
                    if !self.kernel {
                        self.err(line, format!("`@ZeroDrift` on `{name}`: in @reproducible code it is accepted in a kernel only"));
                        return;
                    }
                    let Some(t) = declared else {
                        self.err(line, format!("the @ZeroDrift accumulator `{name}` needs a type"));
                        return;
                    };
                    let v = self.check_expr(init);
                    self.fits(v, t, line, &format!("the start of `{name}`"));
                    self.bind(name, Local { ty: t, tid: false, drift: true, fixed: false, arr: None });
                    return;
                }
                // `let i: I32 = global_thread_id();` is a thread index.
                let is_tid = matches!(init, Expr::Call { func, args, .. }
                    if args.is_empty() && matches!(&**func, Expr::Ident(n, _) if n == "global_thread_id"));
                let v = self.check_expr(init);
                let t = match declared {
                    Some(t) => {
                        self.fits(v, t, line, &format!("the value of `{name}`"));
                        t
                    }
                    None => match self.concrete(v, line, &format!("the value of `{name}`")) {
                        Some(t) => t,
                        None => return,
                    },
                };
                // A thread index is an I32: `fits` above refuses any other
                // declared type for global_thread_id()'s I32.
                self.bind(name, Local { ty: t, tid: is_tid, drift: false, fixed: is_tid, arr: None });
            }
            Stmt::Assign { target, value, .. } => self.check_assign(target, None, value, line),
            Stmt::CompoundAssign { target, op, value, .. } => self.check_assign(target, Some(op), value, line),
            Stmt::Expr(e) => match e {
                Expr::Call { .. } => {
                    let _ = self.check_call(e, true);
                }
                _ => self.err(line, "an expression whose value is not used".into()),
            },
            Stmt::Return(e, _) => {
                if self.kernel {
                    if e.is_some() {
                        self.err(line, "a kernel returns no value".into());
                    }
                    return;
                }
                match (e, self.ret) {
                    (Some(e), Some(t)) => {
                        let v = self.check_expr(e);
                        self.fits(v, t, line, "the returned value");
                    }
                    (None, None) => {}
                    (Some(_), None) => self.err(line, "a value is returned from a function that returns none".into()),
                    (None, Some(t)) => self.err(line, format!("`return;` in a function that returns a {}", t.name())),
                }
            }
            Stmt::If { condition, then_block, else_block, .. } => {
                let v = self.check_expr(condition);
                self.fits(v, Ty::Bool, line, "the condition");
                self.check_block(then_block);
                if let Some(e) = else_block {
                    self.check_block(e);
                }
            }
            Stmt::While { condition, body, .. } => {
                let v = self.check_expr(condition);
                self.fits(v, Ty::Bool, line, "the condition");
                self.check_block(body);
            }
            Stmt::For { loop_var, start, end, step, body, tile, prefetch_stride, .. } => {
                if tile.is_some() || prefetch_stride.is_some() {
                    self.err(line, "`@tile` and `@prefetch_stride` are not part of @reproducible".into());
                }
                let a = self.check_expr(start);
                let b = self.check_expr(end);
                let mut ty = None;
                for (v, what) in [(a, "the loop's start"), (b, "the loop's end")] {
                    match v {
                        V::T(Ty::Int(t)) => ty = Some(t),
                        V::IntLit(_) | V::Bad => {}
                        _ => self.err(line, format!("{what} is not an integer")),
                    }
                }
                if let Some(st) = step {
                    match st {
                        Expr::IntLit(v, _) if *v >= 1 => {}
                        _ => self.err(line, "the loop's step is not an integer literal of at least 1".into()),
                    }
                }
                // Both ends literals: the loop variable is an I32 or I64 by
                // the larger one, as `let` would type it.
                let t = ty.unwrap_or_else(|| {
                    let lit = |v: V| if let V::IntLit(x) = v { int_rules::literal_type(x) } else { IntTy::I32 };
                    if lit(a).bits == 64 || lit(b).bits == 64 { IntTy::I64 } else { IntTy::I32 }
                });
                if !matches!(t, IntTy { bits: 32 | 64, signed: true }) {
                    self.err(line, format!("the loop counts in {}; @reproducible loops count in I32 or I64", t.name()));
                }
                self.scopes.push(HashMap::new());
                self.bind(loop_var, Local { ty: Ty::Int(t), tid: false, drift: false, fixed: true, arr: None });
                self.check_block(body);
                self.scopes.pop();
            }
            Stmt::Break { .. } => {}
            Stmt::SafeBlock(b, _) => self.check_block(b),
            Stmt::Match { .. } => self.err(line, "`match` is not part of @reproducible".into()),
            Stmt::Chisel(..) => self.err(line, "a `chisel` block is not part of @reproducible: its instructions are the backend's own".into()),
            Stmt::GhostBlock(..) => self.err(line, "a `@ghost` block is not part of @reproducible".into()),
            Stmt::ClockDomainBlock { .. } => self.err(line, "a `@clock_domain` block is not part of @reproducible".into()),
            Stmt::HintBlock { .. } => self.err(line, "a `@hint` block is not part of @reproducible".into()),
            Stmt::CompileTimeAssert { .. } => self.err(line, "`static_assert` is not part of @reproducible".into()),
            Stmt::TypeAlias { .. } => self.err(line, "a type alias is not part of @reproducible".into()),
        }
    }

    fn check_assign(&mut self, target: &Expr, op: Option<&BinaryOp>, value: &Expr, line: usize) {
        match target {
            Expr::Ident(n, _) => {
                let Some(l) = self.lookup(n).cloned() else {
                    if self.refused.contains(n) {
                        return;
                    }
                    if self.buffers.contains_key(n) {
                        self.err(line, format!("the buffer `{n}` is assigned; store to its elements"));
                    } else {
                        self.err(line, format!("`{n}` is not a local or a parameter"));
                    }
                    return;
                };
                if l.arr.is_some() {
                    self.err(line, format!("the array `{n}` is assigned as a whole; store to its elements, `{n}[i] = v`"));
                    return;
                }
                if l.fixed {
                    self.err(line, format!("`{n}` is assigned; a thread index, a loop variable and a `@min_len` parameter never change"));
                    return;
                }
                let v = self.check_expr(value);
                if l.drift {
                    if !matches!(op, Some(BinaryOp::Add | BinaryOp::Sub)) {
                        self.err(line, format!("the @ZeroDrift accumulator `{n}` takes `+=` and `-=` only"));
                    }
                    self.fits(v, l.ty, line, &format!("what is added to `{n}`"));
                    return;
                }
                if let Some(op) = op {
                    let r = self.binary(V::T(l.ty), op, v, line);
                    if let V::T(t) = r {
                        if t != l.ty {
                            self.err(line, format!("`{n} {}= ...` computes a {} and `{n}` is a {}", op_text(op), t.name(), l.ty.name()));
                        }
                    }
                } else {
                    self.fits(v, l.ty, line, &format!("the value assigned to `{n}`"));
                }
            }
            Expr::Index { base, index, .. } => {
                let Expr::Ident(b, _) = &**base else {
                    self.err(line, "a store to something other than a buffer parameter or an array".into());
                    return;
                };
                if let Some(l) = self.lookup(b).cloned() {
                    let Some(a) = l.arr else {
                        self.err(line, format!("`{b}[...]` is stored to, and `{b}` is not an array or a buffer"));
                        return;
                    };
                    if !a.mutable {
                        self.err(line, format!("`{b}` is a `&` array; its elements are stored to through `&mut` only"));
                        return;
                    }
                    self.check_array_index(index, line);
                    let v = self.check_expr(value);
                    if let Some(op) = op {
                        let r = self.binary(V::T(l.ty), op, v, line);
                        if let V::T(t) = r {
                            if t != l.ty {
                                self.err(line, format!("`{b}[...] {}= ...` computes a {} and `{b}` holds {}", op_text(op), t.name(), l.ty.name()));
                            }
                        }
                    } else {
                        self.fits(v, l.ty, line, &format!("the value stored to `{b}`"));
                    }
                    return;
                }
                if self.refused.contains(b) {
                    return;
                }
                let Some(elem) = self.buffers.get(b).copied() else {
                    self.err(line, format!("`{b}` is not a buffer parameter; @reproducible stores only to buffers"));
                    return;
                };
                if self.facts.as_ref().is_some_and(|f| f.drift.contains(b)) {
                    self.err(line, format!("`{b}` is drift_add_to's; nothing else stores to it"));
                }
                self.check_own_index(b, index, line, "stored to");
                let v = self.check_expr(value);
                if let Some(op) = op {
                    let r = self.binary(V::T(elem), op, v, line);
                    if let V::T(t) = r {
                        if t != elem {
                            self.err(line, format!("`{b}[...] {}= ...` computes a {} and `{b}` holds {}", op_text(op), t.name(), elem.name()));
                        }
                    }
                } else {
                    self.fits(v, elem, line, &format!("the value stored to `{b}`"));
                }
            }
            _ => self.err(line, "an assignment to something other than a local or a buffer element".into()),
        }
    }

    /// A buffer the kernel writes is indexed only by a thread index.
    fn check_own_index(&mut self, b: &str, index: &Expr, line: usize, how: &str) {
        let ok = matches!(index, Expr::Ident(n, _) if self.lookup(n).is_some_and(|l| l.tid));
        if !ok {
            self.err(line, format!(
                "`{b}` is {how} at an index other than this thread's own: in a kernel a buffer the kernel writes is \
                 read and written only at `i`, a `let i = global_thread_id();`, so no thread reads or writes \
                 another's element"
            ));
        }
        let v = self.check_expr(index);
        if !matches!(v, V::T(Ty::Int(_)) | V::IntLit(_) | V::Bad) {
            self.err(line, "an index that is not an integer".into());
        }
    }

    /// An index into a local array: an integer. Each backend checks at run
    /// time that it lies in 0 to the length - 1 and stops the program if not.
    fn check_array_index(&mut self, index: &Expr, line: usize) {
        let v = self.check_expr(index);
        if !matches!(v, V::T(Ty::Int(_)) | V::IntLit(_) | V::Bad) {
            self.err(line, "an index that is not an integer".into());
        }
    }

    /// The argument for an array parameter `pname` of `fname`: `&a` (or
    /// `&mut a` for a `&mut` parameter) of a local array `a`, or an array
    /// parameter passed on by its name, with the same element type and
    /// length; a `&mut` parameter takes only what may be stored to.
    #[allow(clippy::too_many_arguments)]
    fn check_array_arg(&mut self, a: &Expr, elem: IntTy, len: u64, mutable: bool, pname: &str, fname: &str, line: usize) {
        let what = format!("the argument for `{pname}` of `{fname}`");
        let want = format!("{}[{}; {len}]", if mutable { "&mut " } else { "&" }, elem.name());
        let (src, written_ref) = match a {
            Expr::UnaryOp { op: UnaryOp::Ref { mutable: m }, operand, .. } => match &**operand {
                Expr::Ident(n, _) => (n, Some(*m)),
                _ => {
                    self.err(line, format!("{what} is a reference to something other than an array's name"));
                    return;
                }
            },
            Expr::Ident(n, _) => (n, None),
            _ => {
                self.err(line, format!("{what} is a {want}: `&a` or `&mut a` of a local array, or an array parameter"));
                return;
            }
        };
        let Some(l) = self.lookup(src).cloned() else {
            if !self.refused.contains(src) {
                self.err(line, format!("{what}: `{src}` is not a local or a parameter"));
            }
            return;
        };
        let Some(arr) = l.arr else {
            self.err(line, format!("{what} is a {want}, and `{src}` is not an array"));
            return;
        };
        if l.ty != Ty::Int(elem) || arr.len != len {
            self.err(line, format!("{what} is a {want}, and `{src}` holds {} {}", arr.len, l.ty.name()));
            return;
        }
        match (arr.param, written_ref) {
            (false, None) => {
                self.err(line, format!("{what}: pass the array `{src}` as `{}{src}`", if mutable { "&mut " } else { "&" }));
                return;
            }
            (true, Some(_)) => {
                self.err(line, format!("{what}: `{src}` is already a reference; pass it on as `{src}`"));
                return;
            }
            (false, Some(m)) if m != mutable => {
                self.err(line, format!("{what} is a {want}; write `{}{src}`", if mutable { "&mut " } else { "&" }));
                return;
            }
            _ => {}
        }
        if mutable && !arr.mutable {
            self.err(line, format!("{what} is a {want}, and `{src}` is a `&` array, whose elements are not stored to"));
        }
    }

    fn check_expr(&mut self, e: &Expr) -> V {
        let line = e.span().line;
        match e {
            Expr::IntLit(v, _) => V::IntLit(*v),
            Expr::FloatLit(v, ..) => V::FloatLit(*v),
            Expr::BoolLit(..) => V::T(Ty::Bool),
            Expr::StringLit(..) => V::Str,
            Expr::Ident(n, _) => match self.lookup(n) {
                Some(l) if l.arr.is_some() => {
                    self.err(line, format!(
                        "the array `{n}` is used as a value; read its elements, `{n}[i]`, or pass it to a function with `&{n}` or `&mut {n}`"
                    ));
                    V::Bad
                }
                Some(l) => V::T(l.ty),
                None => {
                    if self.refused.contains(n) {
                        return V::Bad;
                    }
                    if self.buffers.contains_key(n) {
                        self.err(line, format!("the buffer `{n}` is used as a value; read its elements"));
                    } else {
                        self.err(line, format!("`{n}` is not a local or a parameter (a `const` or global is not part of @reproducible)"));
                    }
                    V::Bad
                }
            },
            Expr::BinaryOp { left, op, right, .. } => {
                let l = self.check_expr(left);
                let r = self.check_expr(right);
                self.binary(l, op, r, line)
            }
            Expr::UnaryOp { op, operand, .. } => {
                let v = self.check_expr(operand);
                match op {
                    UnaryOp::Neg => match v {
                        V::IntLit(x) => V::IntLit(x.wrapping_neg()),
                        V::FloatLit(x) => V::FloatLit(-x),
                        V::T(Ty::Int(_)) | V::T(Ty::Float(_)) | V::Bad => v,
                        _ => {
                            self.err(line, "unary `-` of something that is not a number".into());
                            V::Bad
                        }
                    },
                    UnaryOp::Not => {
                        self.fits(v, Ty::Bool, line, "the operand of `!`");
                        V::T(Ty::Bool)
                    }
                    UnaryOp::Ref { .. } | UnaryOp::Deref => {
                        self.err(line, "a reference other than an array passed to a function (`f(&a)` or `f(&mut a)`) is not part of @reproducible".into());
                        V::Bad
                    }
                }
            }
            Expr::Cast { expr, ty, .. } => {
                let v = self.check_expr(expr);
                let Some(t) = Ty::of(ty) else {
                    self.err(line, "a cast to a type @reproducible does not accept".into());
                    return V::Bad;
                };
                match v {
                    V::IntLit(_) | V::FloatLit(_) => {
                        self.err(line, format!("a literal cast with `as`; write the {} literal itself, or give it a typed `let`", t.name()));
                        V::Bad
                    }
                    V::T(Ty::Bool) => {
                        self.err(line, "a Bool cast with `as`".into());
                        V::Bad
                    }
                    V::T(_) if t == Ty::Bool => {
                        self.err(line, "a cast to Bool".into());
                        V::Bad
                    }
                    V::T(_) => V::T(t),
                    V::Bad => V::Bad,
                    _ => {
                        self.err(line, "a cast of something that is not a number".into());
                        V::Bad
                    }
                }
            }
            Expr::Index { base, index, .. } => {
                let Expr::Ident(b, _) = &**base else {
                    self.err(line, "an index into something other than a buffer parameter or an array".into());
                    return V::Bad;
                };
                if let Some(l) = self.lookup(b).cloned() {
                    if l.arr.is_none() {
                        self.err(line, format!("`{b}[...]`: `{b}` is not an array or a buffer"));
                        return V::Bad;
                    }
                    self.check_array_index(index, line);
                    return V::T(l.ty);
                }
                if self.refused.contains(b) {
                    return V::Bad;
                }
                let Some(elem) = self.buffers.get(b).copied() else {
                    self.err(line, format!("`{b}[...]`: `{b}` is not a local array or a buffer (vectors are not part of @reproducible)"));
                    return V::Bad;
                };
                let (written, drift) = match &self.facts {
                    Some(f) => (f.written.contains(b), f.drift.contains(b)),
                    None => (false, false),
                };
                if drift {
                    self.err(line, format!("`{b}` is drift_add_to's; nothing else reads it"));
                }
                if written {
                    self.check_own_index(b, index, line, "read");
                } else {
                    let v = self.check_expr(index);
                    if !matches!(v, V::T(Ty::Int(_)) | V::IntLit(_) | V::Bad) {
                        self.err(line, "an index that is not an integer".into());
                    }
                }
                V::T(elem)
            }
            Expr::Call { .. } => self.check_call(e, false),
            Expr::CharLit(..) => {
                self.err(line, "a character literal is not part of @reproducible".into());
                V::Bad
            }
            Expr::GenericCall { .. } => {
                self.err(line, "a generic call is not part of @reproducible".into());
                V::Bad
            }
            Expr::MemberAccess { .. } | Expr::SelfLit(..) | Expr::StructLit { .. } => {
                self.err(line, "structs and methods are not part of @reproducible".into());
                V::Bad
            }
            Expr::Path { namespace, member, .. } => {
                self.err(line, format!("`{namespace}::{member}` is not part of @reproducible"));
                V::Bad
            }
            Expr::BlockExpr(..) => {
                self.err(line, "a block used as a value is not part of @reproducible".into());
                V::Bad
            }
            Expr::ZeroInit(..) => {
                self.err(line, "`ZeroInit` is not part of @reproducible".into());
                V::Bad
            }
        }
    }

    fn binary(&mut self, l: V, op: &BinaryOp, r: V, line: usize) -> V {
        if l == V::Bad || r == V::Bad {
            return V::Bad;
        }
        let ops = op_text(op);
        match op {
            BinaryOp::And | BinaryOp::Or => {
                self.fits(l, Ty::Bool, line, &format!("the left operand of `{ops}`"));
                self.fits(r, Ty::Bool, line, &format!("the right operand of `{ops}`"));
                return V::T(Ty::Bool);
            }
            _ => {}
        }
        let is_cmp = matches!(op, BinaryOp::Eq | BinaryOp::NotEq | BinaryOp::Lt | BinaryOp::Gt | BinaryOp::Le | BinaryOp::Ge);
        let float = |v: V| matches!(v, V::T(Ty::Float(_)) | V::FloatLit(_));
        let int = |v: V| matches!(v, V::T(Ty::Int(_)) | V::IntLit(_));
        if l == V::T(Ty::Bool) || r == V::T(Ty::Bool) {
            if is_cmp && matches!(op, BinaryOp::Eq | BinaryOp::NotEq) && l == r {
                return V::T(Ty::Bool);
            }
            self.err(line, format!("`{ops}` of a Bool"));
            return V::Bad;
        }
        if !(float(l) || int(l)) || !(float(r) || int(r)) {
            self.err(line, format!("an operand of `{ops}` is not a number"));
            return V::Bad;
        }
        if float(l) || float(r) {
            if int(l) || int(r) {
                self.err(line, format!("`{ops}` of an integer and a float; convert one with `as` (or write `2.0`, not `2`)"));
                return V::Bad;
            }
            let w = match (l, r) {
                (V::T(Ty::Float(a)), V::T(Ty::Float(b))) => {
                    if a != b {
                        self.err(line, format!("`{ops}` of an F32 and an F64; convert one with `as`"));
                        return V::Bad;
                    }
                    a
                }
                (V::T(Ty::Float(a)), V::FloatLit(_)) | (V::FloatLit(_), V::T(Ty::Float(a))) => a,
                _ => {
                    self.err(line, format!("`{ops}` of two float literals; write their value as one literal"));
                    return V::Bad;
                }
            };
            return match op {
                BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => V::T(Ty::Float(w)),
                _ if is_cmp => V::T(Ty::Bool),
                _ => {
                    self.err(line, format!("`{ops}` of a float"));
                    V::Bad
                }
            };
        }
        let operand = |v: V| match v {
            V::IntLit(x) => Operand::Literal(x),
            V::T(Ty::Int(t)) => Operand::Typed(t),
            _ => unreachable!(),
        };
        let shift = matches!(op, BinaryOp::Shl | BinaryOp::Shr);
        let t = int_rules::operation_type(shift, operand(l), operand(r));
        if is_cmp {
            V::T(Ty::Bool)
        } else {
            V::T(Ty::Int(t))
        }
    }

    /// The argument `a`, whose value is `v`, of a float function; `None` for
    /// one already refused.
    fn float_arg(a: &Expr, v: V) -> Option<crate::float_math::Arg> {
        use crate::float_math::{literal_arg, Arg};
        Some(match (literal_arg(a), v) {
            (Some(l), _) => l,
            (None, V::Bad) => return None,
            (None, V::T(Ty::Float(t))) => Arg::Float(t),
            (None, V::T(t)) => Arg::Other(format!("`{}`", t.name())),
            (None, _) => Arg::Other("something that is not a number".into()),
        })
    }

    /// `sqrt`, `fma`, `exp`, `log`, `sin`, `cos` and `pow`
    /// (`crate::float_math`): correctly rounded on every backend, so the
    /// same bits. Intervals are not `@reproducible` types.
    fn check_float_call(&mut self, name: &str, args: &[Expr], line: usize) -> V {
        use crate::float_math::{meaning, Meaning};
        let mut kinds = Vec::new();
        for a in args {
            let v = self.check_expr(a);
            match Self::float_arg(a, v) {
                Some(k) => kinds.push(k),
                None => return V::Bad,
            }
        }
        match meaning(name, &kinds) {
            Ok(Meaning::Float(t)) => V::T(Ty::Float(t)),
            Ok(_) => {
                self.err(line, format!("`{name}` of a literal; give it a typed `let` first"));
                V::Bad
            }
            Err(why) => {
                self.err(line, why.replace(", an F64 or an Interval, got", " or an F64, got"));
                V::Bad
            }
        }
    }

    /// A call; `statement` when its value is not used.
    fn check_call(&mut self, e: &Expr, statement: bool) -> V {
        let Expr::Call { func, args, span } = e else { unreachable!() };
        let line = span.line;
        let Expr::Ident(name, _) = &**func else {
            self.err(line, "a call of something other than a function's name".into());
            return V::Bad;
        };
        let nargs = args.len();
        let arity = |c: &mut Self, n: usize| {
            if nargs != n {
                c.err(line, format!("`{name}` takes {n} argument(s), and {nargs} were given"));
                false
            } else {
                true
            }
        };
        if let Some(f) = self.fns.get(name).cloned() {
            if !arity(self, f.params.len()) {
                return V::Bad;
            }
            for (a, p) in args.iter().zip(&f.params) {
                if let Some(Ok((e, len, mutable))) = array_param_type(&p.ty) {
                    self.check_array_arg(a, e, len, mutable, &p.name, name, line);
                    continue;
                }
                let v = self.check_expr(a);
                if let Some(t) = Ty::of(&p.ty) {
                    self.fits(v, t, line, &format!("the argument for `{}` of `{name}`", p.name));
                }
            }
            return match f.ret_ty.as_ref().and_then(Ty::of) {
                Some(t) => V::T(t),
                None => {
                    if !statement {
                        self.err(line, format!("`{name}` returns no value"));
                        V::Bad
                    } else {
                        V::Void
                    }
                }
            };
        }
        match name.as_str() {
            "print_int" | "println" | "print_f32" | "print_f64" => {
                if self.kernel || !self.may_print {
                    self.err(line, format!(
                        "`{name}` in code a kernel runs: GPU threads print in an order that changes from run to run"
                    ));
                    return V::Bad;
                }
                if !arity(self, 1) {
                    return V::Bad;
                }
                let v = self.check_expr(&args[0]);
                if crate::float_math::print_type(name).is_some() {
                    let arg = Self::float_arg(&args[0], v);
                    if let Some(why) = arg.and_then(|a| crate::float_math::print_refusal(name, &[a])) {
                        self.err(line, why);
                    }
                } else if name == "println" {
                    if v != V::Str {
                        self.err(line, "`println` takes a string literal".into());
                    }
                } else if !matches!(v, V::T(Ty::Int(_)) | V::IntLit(_) | V::Bad) {
                    self.err(line, "`print_int` takes an integer (`print_f32` and `print_f64` print a float)".into());
                }
                V::Void
            }
            "f32_to_bits" | "f64_to_bits" | "f32_from_bits" | "f64_from_bits" => {
                if !arity(self, 1) {
                    return V::Bad;
                }
                let v = self.check_expr(&args[0]);
                let (arg, ret) = match name.as_str() {
                    "f32_to_bits" => (Ty::Float(Fw::F32), Ty::Int(IntTy::U32)),
                    "f64_to_bits" => (Ty::Float(Fw::F64), Ty::Int(IntTy::U64)),
                    "f32_from_bits" => (Ty::Int(IntTy::U32), Ty::Float(Fw::F32)),
                    _ => (Ty::Int(IntTy::U64), Ty::Float(Fw::F64)),
                };
                if matches!(v, V::FloatLit(_)) {
                    self.err(line, format!("`{name}` of a literal; give it a typed `let` first"));
                    return V::Bad;
                }
                self.fits(v, arg, line, &format!("the argument of `{name}`"));
                V::T(ret)
            }
            "popcount_u32" | "popcount_u64" => {
                if !arity(self, 1) {
                    return V::Bad;
                }
                let v = self.check_expr(&args[0]);
                let t = if name == "popcount_u32" { Ty::Int(IntTy::U32) } else { Ty::Int(IntTy::U64) };
                if matches!(v, V::IntLit(_)) {
                    self.err(line, format!("`{name}` of a literal; give it a typed `let` first"));
                    return V::Bad;
                }
                self.fits(v, t, line, &format!("the argument of `{name}`"));
                V::T(t)
            }
            // The checker lets only the math library call these two.
            crate::float_math::UNDECIDED => {
                if !statement || !arity(self, 0) {
                    return V::Bad;
                }
                V::Void
            }
            crate::float_math::PUTS => {
                if !statement || !arity(self, 1) {
                    return V::Bad;
                }
                self.check_array_arg(&args[0], IntTy::U64, crate::float_math::TEXT_WORDS, false, "text", name, line);
                V::Void
            }
            "mul_hi_u64" | "clz_u64" => {
                if !arity(self, crate::intrinsics::word_op(name).unwrap_or(0)) {
                    return V::Bad;
                }
                let t = Ty::Int(IntTy::U64);
                for a in args {
                    let v = self.check_expr(a);
                    if matches!(v, V::IntLit(_)) {
                        self.err(line, format!("`{name}` of a literal; give it a typed `let` first"));
                        return V::Bad;
                    }
                    self.fits(v, t, line, &format!("an argument of `{name}`"));
                }
                V::T(t)
            }
            _ if crate::float_math::arity(name).is_some() => self.check_float_call(name, args, line),
            "global_thread_id" => {
                if !self.kernel {
                    self.err(line, "global_thread_id() outside a kernel".into());
                    return V::Bad;
                }
                arity(self, 0);
                V::T(Ty::Int(IntTy::I32))
            }
            "drift_add_to" => {
                if !self.kernel {
                    self.err(line, "drift_add_to outside a kernel".into());
                    return V::Bad;
                }
                if !statement || !arity(self, 3) {
                    if !statement {
                        self.err(line, "drift_add_to is a statement".into());
                    }
                    return V::Bad;
                }
                let elem = |c: &Self, a: &Expr| match a {
                    Expr::Ident(n, _) => c.buffers.get(n).copied().map(|t| (n.clone(), t)),
                    _ => None,
                };
                let acc = elem(self, &args[0]);
                let out = elem(self, &args[1]);
                match (acc, out) {
                    (Some((an, Ty::Int(IntTy::I64))), Some((on, ot))) => {
                        let ml = |c: &Self, n: &str| c.facts.as_ref().and_then(|f| f.min_len(n).cloned());
                        if !matches!(ml(self, &an), Some(MinLen::Literal(v)) if v >= 3) {
                            self.err(line, format!("drift_add_to's accumulator `{an}` needs `@min_len(3)` (a literal of at least 3): it holds three words"));
                        }
                        if !matches!(ml(self, &on), Some(MinLen::Literal(v)) if v >= 1) {
                            self.err(line, format!("drift_add_to's output `{on}` needs `@min_len(1)` (a literal of at least 1)"));
                        }
                        if !matches!(ot, Ty::Float(Fw::F32) | Ty::Int(IntTy::I64)) {
                            self.err(line, format!("drift_add_to's output `{on}` holds {}; it takes F32 or I64", ot.name()));
                        }
                    }
                    _ => self.err(line, "drift_add_to takes a GlobalMemory<I64> accumulator and an output buffer parameter".into()),
                }
                match &args[2] {
                    Expr::Ident(n, _) if self.lookup(n).is_some_and(|l| l.drift) => {}
                    _ => self.err(line, "drift_add_to's third argument is a @ZeroDrift accumulator".into()),
                }
                V::Void
            }
            _ => {
                if self.user_fns.contains(name.as_str()) {
                    self.err(line, format!(
                        "`{name}` is not @reproducible; a @reproducible function calls only @reproducible functions"
                    ));
                } else {
                    self.err(line, format!("`{name}` is refused: {}", refusal_reason(name)));
                }
                V::Bad
            }
        }
    }
}

fn op_text(op: &BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "+",
        BinaryOp::Sub => "-",
        BinaryOp::Mul => "*",
        BinaryOp::Div => "/",
        BinaryOp::Mod => "%",
        BinaryOp::Eq => "==",
        BinaryOp::NotEq => "!=",
        BinaryOp::Lt => "<",
        BinaryOp::Gt => ">",
        BinaryOp::Le => "<=",
        BinaryOp::Ge => ">=",
        BinaryOp::And => "&&",
        BinaryOp::Or => "||",
        BinaryOp::BitAnd => "&",
        BinaryOp::BitOr => "|",
        BinaryOp::BitXor => "^",
        BinaryOp::Shl => "<<",
        BinaryOp::Shr => ">>",
    }
}

/// Every reason the program's `@reproducible` items are refused; empty when
/// none is.
pub fn check(prog: &Program) -> Vec<String> {
    let fns = functions(prog);
    let mut errors = Vec::new();
    fn in_modules(items: &[Item], errors: &mut Vec<String>) {
        for i in items {
            if let Item::Module(m) = i {
                if let Some(site) = first_use(&Program { items: m.items.clone() }) {
                    errors.push(format!("{site} is @reproducible inside a module; @reproducible applies to top-level items"));
                }
                in_modules(&m.items, errors);
            }
        }
    }
    in_modules(&prog.items, &mut errors);
    if fns.is_empty() && !prog.items.iter().any(|i| matches!(i, Item::Kernel(k) if k.reproducible.is_some())) {
        return errors;
    }
    let from_kernel = reached_from_kernels(prog, &fns);
    let user_fns: HashSet<String> = prog
        .items
        .iter()
        .filter_map(|i| match i {
            Item::Func(f) => Some(f.name.clone()),
            _ => None,
        })
        .collect();

    // A call cycle: the GPU inlines each call, and a stack's depth limit is
    // the machine's and the run's, so recursion is refused.
    let mut graph: HashMap<String, Vec<(String, usize)>> = HashMap::new();
    for (n, f) in &fns {
        let mut out = Vec::new();
        calls_in_block(&f.body, &mut |c, s| {
            if fns.contains_key(c) {
                out.push((c.to_string(), s.line));
            }
        });
        graph.insert(n.clone(), out);
    }
    let mut names: Vec<&String> = fns.keys().collect();
    names.sort();
    for n in &names {
        // Is `n` reachable from itself?
        let mut seen = HashSet::new();
        let mut todo: Vec<String> = graph[*n].iter().map(|c| c.0.clone()).collect();
        while let Some(c) = todo.pop() {
            if &c == *n {
                errors.push(format!(
                    "Line {}: @reproducible function `{n}` calls itself, directly or through another function; \
                     recursion is refused (how deep a stack may go is the machine's and the run's, and the GPU \
                     inlines every call)",
                    fns[*n].span.line
                ));
                break;
            }
            if seen.insert(c.clone()) {
                todo.extend(graph[&c].iter().map(|x| x.0.clone()));
            }
        }
    }

    for n in names {
        let f = &fns[n];
        let mut c = Ctx {
            fns: &fns,
            user_fns: &user_fns,
            from_kernel: &from_kernel,
            errors: Vec::new(),
            what: format!("function `{n}`"),
            scopes: vec![HashMap::new()],
            buffers: HashMap::new(),
            facts: None,
            kernel: false,
            may_print: !from_kernel.contains(n),
            ret: None,
            refused: HashSet::new(),
        };
        let line = f.span.line;
        if f.error_bound.is_some() {
            c.err(line, "@reproducible and @error_bound together: each fixes how the function's floats are computed".into());
        }
        if f.tile.is_some() || f.is_ptx_emit || f.is_hdl_emit || f.is_ghost {
            c.err(line, "@tile, @ptx_emit, @hdl_emit and @ghost are not part of @reproducible".into());
        }
        for p in &f.params {
            match (Ty::of(&p.ty), array_param_type(&p.ty)) {
                (Some(t), _) => c.bind(&p.name, Local { ty: t, tid: false, drift: false, fixed: false, arr: None }),
                (None, Some(Ok((e, len, mutable)))) => c.bind(
                    &p.name,
                    Local { ty: Ty::Int(e), tid: false, drift: false, fixed: false, arr: Some(Arr { len, mutable, param: true }) },
                ),
                (None, Some(Err(why))) => c.err(p.span.line, format!("parameter `{}`: {why}", p.name)),
                (None, None) => c.err(p.span.line, format!(
                    "parameter `{}` has a type @reproducible does not accept (integers, F32, F64, Bool, and `&[T; N]` or `&mut [T; N]` arrays of integers)",
                    p.name
                )),
            }
            if p.bounds.is_some() || p.vec_facts.is_some() {
                c.err(p.span.line, format!("facts on parameter `{}` are not part of @reproducible", p.name));
            }
        }
        match &f.ret_ty {
            Some(t) => match Ty::of(t) {
                Some(t) => c.ret = Some(t),
                None => c.err(line, "the return type is not one @reproducible accepts (integers, F32, F64 and Bool)".into()),
            },
            None => {}
        }
        if n == "main" && !matches!(c.ret, None | Some(Ty::Int(IntTy::I32)) | Some(Ty::Int(IntTy::I64))) {
            c.err(line, "`main` returns I32, I64 or nothing".into());
        }
        let _ = c.from_kernel;
        c.check_block(&f.body);
        errors.extend(c.errors);
    }

    for item in &prog.items {
        let Item::Kernel(k) = item else { continue };
        if k.reproducible.is_none() {
            continue;
        }
        let facts = kernel_facts(k);
        let mut c = Ctx {
            fns: &fns,
            user_fns: &user_fns,
            from_kernel: &from_kernel,
            errors: Vec::new(),
            what: format!("kernel `{}`", k.name),
            scopes: vec![HashMap::new()],
            buffers: HashMap::new(),
            facts: facts.clone(),
            kernel: true,
            may_print: false,
            ret: None,
            refused: HashSet::new(),
        };
        if k.tile.is_some() {
            c.err(k.span.line, "@tile is not part of @reproducible".into());
        }
        let scalar_names: HashSet<String> = k
            .params
            .iter()
            .filter(|p| matches!(Ty::of(&p.ty), Some(Ty::Int(_))))
            .map(|p| p.name.clone())
            .collect();
        let mut min_len_params = HashSet::new();
        for p in &k.params {
            let line = p.span.line;
            if let Some(elem) = buffer_elem(&p.ty) {
                if !matches!(elem, Ty::Int(IntTy { bits: 32 | 64, .. }) | Ty::Float(_)) {
                    c.err(line, format!("buffer `{}` holds {}; @reproducible buffers hold I32, I64, U32, U64, F32 or F64", p.name, elem.name()));
                }
                let facts = p.vec_facts.as_ref();
                if facts.is_some_and(|f| f.elems.is_some()) {
                    c.err(line, format!("`@elems` on buffer `{}` is not part of @reproducible", p.name));
                }
                match facts.and_then(|f| f.min_len.as_deref()) {
                    Some(Expr::IntLit(v, _)) if (0..=MAX_MIN_LEN).contains(v) => {}
                    Some(Expr::IntLit(v, _)) => c.err(line, format!(
                        "the `@min_len` of buffer `{}` is {v}; a @reproducible kernel takes lengths from 0 to 2^48", p.name
                    )),
                    Some(Expr::Ident(n, _)) if scalar_names.contains(n) => {
                        min_len_params.insert(n.clone());
                    }
                    Some(_) => c.err(line, format!(
                        "the `@min_len` of buffer `{}` is a literal or an integer parameter of the kernel", p.name
                    )),
                    None => c.err(line, format!(
                        "buffer `{}` has no `@min_len(n)`; a @reproducible kernel checks every index into a buffer against it",
                        p.name
                    )),
                }
                c.buffers.insert(p.name.clone(), elem);
            } else {
                match Ty::of(&p.ty) {
                    Some(Ty::Int(t)) if t.bits >= 32 => {}
                    Some(Ty::Float(_)) => {}
                    _ => c.err(line, format!(
                        "parameter `{}` has a type a @reproducible kernel does not accept (GlobalMemory buffers, I32, I64, U32, U64, F32, F64)",
                        p.name
                    )),
                }
            }
        }
        for p in &k.params {
            if let Some(t) = Ty::of(&p.ty) {
                let fixed = min_len_params.contains(&p.name);
                c.bind(&p.name, Local { ty: t, tid: false, drift: false, fixed, arr: None });
            }
        }
        c.check_block(&k.body);
        errors.extend(c.errors);
    }
    errors
}

/// `e` is a float literal, or one negated.
pub fn is_float_literal(e: &Expr) -> bool {
    match e {
        Expr::FloatLit(..) => true,
        Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } => is_float_literal(operand),
        _ => false,
    }
}

/// `f` may compute with floats: a float type or literal, a cast to a float,
/// a bit reinterpretation, or a call of a function (which may return one).
/// Such a function checks the floating-point environment on entry.
pub fn uses_floats(f: &FuncDecl) -> bool {
    let float_ty = |t: &Type| matches!(Ty::of(t), Some(Ty::Float(_)));
    if f.params.iter().any(|p| float_ty(&p.ty)) || f.ret_ty.as_ref().is_some_and(float_ty) {
        return true;
    }
    let mut found = false;
    walk_block(&f.body, &mut |s| {
        if let Stmt::Let { ty: Some(t), .. } = s {
            if float_ty(t) {
                found = true;
            }
        }
    });
    fn expr_has(e: &Expr, found: &mut bool) {
        match e {
            Expr::FloatLit(..) => *found = true,
            Expr::Cast { expr, ty, .. } => {
                if matches!(Ty::of(ty), Some(Ty::Float(_))) {
                    *found = true;
                }
                expr_has(expr, found);
            }
            Expr::Call { func, args, .. } => {
                if let Expr::Ident(n, _) = &**func {
                    if !matches!(n.as_str(), "print_int" | "println" | "global_thread_id") {
                        *found = true;
                    }
                }
                for a in args {
                    expr_has(a, found);
                }
            }
            Expr::BinaryOp { left, right, .. } => {
                expr_has(left, found);
                expr_has(right, found);
            }
            Expr::UnaryOp { operand, .. } => expr_has(operand, found),
            Expr::Index { base, index, .. } => {
                expr_has(base, found);
                expr_has(index, found);
            }
            _ => {}
        }
    }
    fn block_has(b: &Block, found: &mut bool) {
        for s in &b.stmts {
            match s {
                Stmt::Let { init: Some(e), .. } | Stmt::Expr(e) | Stmt::Return(Some(e), _) => expr_has(e, found),
                Stmt::Assign { target, value, .. } | Stmt::CompoundAssign { target, value, .. } => {
                    expr_has(target, found);
                    expr_has(value, found);
                }
                Stmt::For { start, end, body, .. } => {
                    expr_has(start, found);
                    expr_has(end, found);
                    block_has(body, found);
                }
                Stmt::While { condition, body, .. } => {
                    expr_has(condition, found);
                    block_has(body, found);
                }
                Stmt::If { condition, then_block, else_block, .. } => {
                    expr_has(condition, found);
                    block_has(then_block, found);
                    if let Some(e) = else_block {
                        block_has(e, found);
                    }
                }
                Stmt::SafeBlock(b, _) => block_has(b, found),
                _ => {}
            }
        }
    }
    block_has(&f.body, &mut found);
    found
}

/// The emitted LLVM function of a `@reproducible` function, read back: its
/// instructions are among those whose result LLVM defines exactly (integer
/// and memory operations, the four IEEE float operations without
/// fast-math flags, comparisons, conversions), and it calls only Y's own
/// helpers, `printf`/`exit` (printing and stopping), the MXCSR read and
/// other functions of the module. Anything else (an `fma`, a math library
/// call, `frem`, an atomic, inline assembly, a fast-math flag) refuses the
/// program: an emitter path this module does not know about cannot slip
/// such an instruction into code that promises the same bits everywhere.
pub fn check_llvm(name: &str, text: &str, module_fns: &HashSet<String>) -> Result<(), String> {
    const OPS: &[&str] = &[
        "alloca", "load", "store", "getelementptr", "add", "sub", "mul", "sdiv", "udiv", "srem", "urem", "and",
        "or", "xor", "shl", "lshr", "ashr", "icmp", "fcmp", "fadd", "fsub", "fmul", "fdiv", "fneg", "sitofp",
        "uitofp", "fptosi", "fptoui", "fptrunc", "fpext", "trunc", "zext", "sext", "bitcast", "select", "br",
        "ret", "call", "unreachable", "phi", "switch", "freeze", "ptrtoint", "inttoptr",
    ];
    const FLAGS: &[&str] = &["fast", "contract", "reassoc", "afn", "nnan", "ninf", "nsz", "arcp"];
    // `llvm.ctpop` is a population count, an exact integer result
    // (`popcount_u32` / `popcount_u64`); `llvm.memset` sets a local array to
    // zero (`let a: [U64; 64] = {};`).
    const CALLS: &[&str] = &["printf", "exit", "fflush", "llvm.x86.sse.stmxcsr", "print_int", "println", "ystr_new",
                             "llvm.ctpop.i32", "llvm.ctpop.i64", "llvm.memset.p0.i64",
                             // `clz_u64`, and `sqrt`, which IEEE 754 rounds correctly.
                             "llvm.ctlz.i64", "llvm.sqrt.f32", "llvm.sqrt.f64"];
    let bad = |line: &str, why: &str| {
        Err(format!(
            "[LLVM backend] the code emitted for @reproducible function `{name}` holds `{}`: {why}. \
             This is a fault of the compiler, not of the program; the program is refused rather than \
             compiled to code that may differ between machines.",
            line.trim()
        ))
    };
    for raw in text.lines() {
        let line = raw.split(" ; ").next().unwrap_or(raw).trim();
        if line.is_empty() || line.starts_with(';') || line.starts_with("define ") || line == "}" || line.ends_with(':') {
            continue;
        }
        if line.starts_with('!') || line.starts_with("#dbg") {
            continue;
        }
        let rhs = match line.split_once(" = ") {
            Some((lhs, rhs)) if lhs.starts_with('%') => rhs,
            _ => line,
        };
        let mut words = rhs.split_whitespace();
        let mut op = words.next().unwrap_or("");
        if matches!(op, "tail" | "musttail" | "notail") {
            op = words.next().unwrap_or("");
        }
        if !OPS.contains(&op) {
            return bad(line, "an instruction outside those whose result LLVM defines exactly");
        }
        if matches!(op, "fadd" | "fsub" | "fmul" | "fdiv" | "fneg" | "fcmp" | "call" | "select" | "phi") {
            let after: Vec<&str> = rhs.split_whitespace().skip(1).take(8).collect();
            if after.iter().any(|w| FLAGS.contains(w)) {
                return bad(line, "a fast-math flag, which lets LLVM change the result");
            }
        }
        if op == "call" {
            if rhs.contains(" asm ") {
                return bad(line, "inline assembly");
            }
            let Some(at) = rhs.find(" @") else {
                return bad(line, "a call through a pointer");
            };
            let callee: String = rhs[at + 2..].chars().take_while(|c| *c != '(').collect();
            // `fma` rounds correctly too, where the program wrote it;
            // `llvm.fmuladd`, which may round twice, is refused.
            let asked_fma = matches!(callee.as_str(), "llvm.fma.f32" | "llvm.fma.f64")
                && raw.trim_end().ends_with(crate::float_math::FMA_MARK);
            let ok = asked_fma
                || callee.starts_with("__y_")
                || callee.starts_with("llvm.dbg.")
                || callee.starts_with("llvm.lifetime.")
                || CALLS.contains(&callee.as_str())
                || module_fns.contains(&callee)
                || callee.strip_suffix(".rp").is_some_and(|f| module_fns.contains(f));
            if !ok {
                return bad(line, "a call of a function whose result the backends do not agree on");
            }
        }
    }
    Ok(())
}

/// The largest `@min_len` a `@reproducible` kernel takes, 2^48 elements:
/// above every GPU's memory, and small enough that a length times an
/// element's size and an address plus that never overflow 64 bits.
pub const MAX_MIN_LEN: i64 = 1 << 48;

/// The PTX comments around a `@reproducible` function inlined into a kernel,
/// each followed by the function's name.
pub const PTX_FN_BEGIN: &str = "// [Y reproducible] begin";
pub const PTX_FN_END: &str = "// [Y reproducible] end";

/// Whether kernel `k` calls one of `fns`.
pub fn calls_any(k: &KernelDecl, fns: &HashMap<String, FuncDecl>) -> bool {
    let mut found = false;
    calls_in_block(&k.body, &mut |c, _| {
        if fns.contains_key(c) {
            found = true;
        }
    });
    found
}

/// The emitted PTX of a `@reproducible` kernel, or of a `@reproducible`
/// function inlined into a kernel, read back: each instruction is one whose
/// result the PTX ISA defines exactly on every GPU. Integer, memory and
/// control instructions; float `add`, `sub`, `mul` and `div` only with
/// `.rn` (one rounding to nearest, which `ptxas` does not fuse), and
/// `sqrt.rn`; `fma.rn` where the program called `fma` (it carries a mark);
/// `neg`, comparisons, `selp`, `mov` and conversions rounding to nearest or toward
/// zero. A thread's own local memory (its arrays) is accepted: a load gives
/// what that thread stored last. Refused: `.approx`, `.ftz`, `.sat`, an `fma`
/// the program did not write, float `mad`, the special functions, float
/// atomics, shared memory, calls of anything but Y's stops and its math
/// library (read back too), `trap` (a stop with no message), and special
/// registers that change from run to run (`%clock`, `%globaltimer`,
/// `%smid`, `%laneid` and the like). The
/// exact grid sum of `drift_add_to` needs 64-bit integer atomics, `shfl`,
/// `bar.sync` and `membar.gl`, which are accepted.
pub fn check_ptx(what: &str, text: &str) -> Result<(), String> {
    const SPECIAL: &[&str] = &[
        "%clock", "%globaltimer", "%smid", "%nsmid", "%warpid", "%nwarpid", "%laneid", "%lanemask", "%pm",
        "%envreg", "%dynamic_smem", "%total_smem", "%gridid", "%cluster",
    ];
    let bad = |line: &str, why: &str| {
        Err(format!(
            "[PTX backend] the code emitted for @reproducible {what} holds `{}`: {why}. This is a fault of \
             the compiler, not of the program; the program is refused rather than compiled to code that may \
             differ between GPUs.",
            line.trim()
        ))
    };
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty()
            || line.starts_with("//")
            || line.starts_with('.')
            || line == "{"
            || line == "}"
            || line == ")"
            || (line.ends_with(':') && !line.contains(' '))
        {
            continue;
        }
        let ins = match line.strip_prefix('@') {
            Some(rest) => rest.split_once(' ').map_or("", |(_, i)| i).trim(),
            None => line,
        };
        let asked_fma = ins.ends_with(crate::float_math::FMA_MARK);
        let ins = ins.split("//").next().unwrap_or(ins).trim().trim_end_matches(';');
        let (op, operands) = ins.split_once(char::is_whitespace).unwrap_or((ins, ""));
        if let Some(s) = SPECIAL.iter().find(|s| operands.contains(*s)) {
            return bad(line, &format!("the special register {s}, which changes from run to run"));
        }
        let parts: Vec<&str> = op.split('.').collect();
        let float = parts.iter().any(|p| matches!(*p, "f16" | "f16x2" | "bf16" | "bf16x2" | "f32" | "f64" | "tf32"));
        if let Some(q) = parts.iter().find(|p| matches!(**p, "approx" | "ftz" | "sat" | "full" | "relu")) {
            return bad(line, &format!("`.{q}`, which changes the result from what IEEE rounding gives"));
        }
        let ok = match parts[0] {
            "add" | "sub" | "mul" | "div" | "sqrt" if float => parts.len() == 3 && parts[1] == "rn",
            "fma" => asked_fma && parts.len() == 3 && parts[1] == "rn",
            "add" | "sub" | "mul" | "div" | "addc" | "rem" | "mad" | "min" | "max" | "abs" | "clz" | "popc" | "bfe"
            | "bfi" | "brev" => !float,
            // No `trap`: every check of a `@reproducible` kernel is a Y stop
            // that says why (CUDA_ERROR_ASSERT); a `trap` ends the launch
            // with no word, as a fault of the machine does.
            "neg" | "and" | "or" | "xor" | "not" | "shl" | "shr" | "selp" | "setp" | "mov" | "cvta" | "bra"
            | "ret" | "exit" => true,
            "cvt" => parts.iter().skip(1).all(|p| {
                matches!(*p, "rn" | "rzi" | "f32" | "f64" | "s32" | "u32" | "s64" | "u64" | "s16" | "u16" | "s8" | "u8")
            }),
            "ld" => matches!(parts.get(1), Some(&"param") | Some(&"global") | Some(&"local"))
                || (parts.get(1) == Some(&"volatile") && parts.get(2) == Some(&"global")),
            "st" => matches!(parts.get(1), Some(&"param") | Some(&"global") | Some(&"local"))
                || (parts.get(1) == Some(&"volatile") && parts.get(2) == Some(&"global")),
            "atom" | "red" => !float && parts.get(1) == Some(&"global") && parts.get(2) == Some(&"add"),
            "membar" => op == "membar.gl",
            "bar" => op == "bar.sync",
            "shfl" => op == "shfl.sync.bfly.b32",
            // A stop, or a function of Y's math library, whose own body is
            // read back too. Its print functions print, and nothing else of
            // `@reproducible` code in a kernel does.
            "call" => match operands.trim_start().split_once("),") {
                Some((ret, rest)) if ret.starts_with('(') => rest.split(',').next().is_some_and(|c| {
                    crate::ptx_emitter::float_math::is_module_function(c.trim()) && !c.trim().starts_with("__y_print_")
                }),
                _ => operands.split(',').next().is_some_and(|c| {
                    c.trim().starts_with("__y_stop")
                        || (c.trim() == "__y_print_text" && what.starts_with("function `__y_print_f"))
                }),
            },
            _ => false,
        };
        if !ok {
            return bad(line, "an instruction outside those whose result every GPU computes alike");
        }
    }
    Ok(())
}
