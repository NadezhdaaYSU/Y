//! A fuzzer for the proofs that remove run-time checks (2026-12-11).
//!
//! The type checker proves array, vector and `@bounds` facts and the LLVM
//! backend then emits no check for them. A wrong proof is a read or write
//! outside an array that nothing stops: the program carries on with whatever
//! was there. The 2026-12-11 fix to a `for` loop's range (`for_loop_ranges.rs`)
//! was one such fault, found by hand; this looks for others.
//!
//! Each generated program P is set next to its twin M, which differs only in
//! what the checker can see: every index, every `@bounds` `let`'s initializer,
//! every `@min_len` vector's length, every value stored into an `@elems`
//! vector and every argument for a parameter with `@bounds` goes through
//! `y_id_*`, a function returning its argument, and every function of M is
//! `@unsafe`. Nothing of M can be proved, so every one of those checks is made
//! when M runs (its table is read to make sure: no index of M may be proved).
//! The two compute the same values, so they must print the same things and
//! stop at the same place. If M stops at a check while P runs on, P left out
//! a check that a run reaches with a value outside: a proof was wrong.
//!
//! Generated programs mix strict and `@unsafe` functions, `I32`, `I64`,
//! `U32`, `U8` and `I16` values, casts, every integer operator (nine in ten
//! divisors and shift amounts are kept where every value is defined; the
//! tenth is any value, and a divisor of 0, MIN / -1 or an amount outside the
//! width stops P and M at the same check), `if`s,
//! `for` loops with any header (a step back, a step that wraps, a bound of
//! another type), `while` loops, `break` (Y has no `continue`), calls to
//! earlier functions, `@bounds` `let`s and parameters,
//! arrays, and vectors with `@min_len` and `@elems`. Every loop carries a
//! guard that leaves it after 64 iterations, so a program ends quickly
//! whatever its header says. Lines of P and M match one for one, so a stop is
//! reported at the same line in both.
//!
//! `PF_N` (programs, default 120), `PF_SEED` (first seed, default 1),
//! `PF_JOBS` (programs at a time, default 4), `PF_Y` (the compiler, default
//! this build's) and `PF_KEEP` (a folder: each finding's files are copied
//! there) set a longer run.
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[path = "common/pinned.rs"]
mod pinned;

#[path = "common/one_thread_launch.rs"]
mod one_thread_launch;

#[path = "common/verification.rs"]
mod verification;

// ------------------------------------------------------------------ random

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    fn pct(&mut self, p: u64) -> bool {
        self.below(100) < p
    }
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.below((hi - lo + 1) as u64) as i64
    }
    fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
        xs[self.below(xs.len() as u64) as usize]
    }
}

// ------------------------------------------------------------------ the IR

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ty {
    I32,
    I64,
    U32,
    /// Narrow types: no cast may produce one (§20.4), but values of them
    /// are declared, computed with and cast from.
    U8,
    I16,
}

const ALL_TYS: [Ty; 5] = [Ty::I32, Ty::I64, Ty::U32, Ty::U8, Ty::I16];

impl Ty {
    fn name(self) -> &'static str {
        match self {
            Ty::I32 => "I32",
            Ty::I64 => "I64",
            Ty::U32 => "U32",
            Ty::U8 => "U8",
            Ty::I16 => "I16",
        }
    }
    fn min(self) -> i64 {
        match self {
            Ty::I32 => i32::MIN as i64,
            Ty::I64 => i64::MIN,
            Ty::U32 | Ty::U8 => 0,
            Ty::I16 => i16::MIN as i64,
        }
    }
    fn max(self) -> i64 {
        match self {
            Ty::I32 => i32::MAX as i64,
            Ty::I64 => i64::MAX,
            Ty::U32 => u32::MAX as i64,
            Ty::U8 => 255,
            Ty::I16 => i16::MAX as i64,
        }
    }
    fn bits(self) -> i64 {
        match self {
            Ty::I64 => 64,
            Ty::I32 | Ty::U32 => 32,
            Ty::I16 => 16,
            Ty::U8 => 8,
        }
    }
    fn narrow(self) -> bool {
        matches!(self, Ty::U8 | Ty::I16)
    }
    fn id(self) -> &'static str {
        match self {
            Ty::I32 => "y_id_i32",
            Ty::I64 => "y_id_i64",
            Ty::U32 => "y_id_u32",
            Ty::U8 => "y_id_u8",
            Ty::I16 => "y_id_i16",
        }
    }
}

#[derive(Clone, Debug)]
enum E {
    Lit(i64, Ty),
    Var(String, Ty),
    Bin(&'static str, Box<E>, Box<E>),
    Cast(Box<E>, Ty),
    /// An element of an array or a vector (`I32`).
    Read(String, Box<E>),
}

impl E {
    fn ty(&self) -> Ty {
        match self {
            E::Lit(_, t) | E::Var(_, t) | E::Cast(_, t) => *t,
            E::Bin(_, a, _) => a.ty(),
            E::Read(..) => Ty::I32,
        }
    }
    /// Whether it names a variable or an element: a cast of a literal alone
    /// is refused (§20.4).
    fn has_name(&self) -> bool {
        match self {
            E::Lit(..) => false,
            E::Var(..) | E::Read(..) => true,
            E::Bin(_, a, b) => a.has_name() || b.has_name(),
            E::Cast(e, _) => e.has_name(),
        }
    }
}

#[derive(Clone, Debug)]
enum C {
    Cmp(&'static str, E, E),
    And(Box<C>, Box<C>),
    Or(Box<C>, Box<C>),
}

#[derive(Clone, Debug)]
enum S {
    Let { name: String, ty: Ty, mutable: bool, bounds: Option<(i64, i64)>, init: E },
    Assign { name: String, op: &'static str, val: E, bounded: bool },
    Store { base: String, idx: E, val: E, elems: bool },
    Push { base: String, val: E, elems: bool },
    /// `s = s + e`, so that what was read is printed.
    Acc(E),
    If { cond: C, then: Vec<S>, els: Vec<S> },
    /// `pre`: the `let`s naming header values that are not a name or a
    /// literal of at least 0 (a header takes only those: `parse_loop_bound_expr`).
    For { n: usize, pre: Vec<S>, start: E, end: E, step: Option<E>, inv: bool, body: Vec<S> },
    While { n: usize, limit: i64, inv: bool, body: Vec<S> },
    /// `if c { break; }` (Y has no `continue`).
    Jump { cond: C },
    Arr { name: String, len: i64 },
    /// `s = s + g(args)`, a function made before this one; each argument
    /// for a parameter with `@bounds` is hidden in M.
    Call { callee: String, args: Vec<(E, bool)> },
    Vector { name: String, min_len: Option<E>, elems: Option<(i64, i64)>, len: E, fill: E },
}

#[derive(Clone, Debug)]
struct F {
    name: String,
    unsafe_: bool,
    params: Vec<(String, Ty, Option<(i64, i64)>)>,
    body: Vec<S>,
}

#[derive(Clone, Debug)]
struct Prog {
    fns: Vec<F>,
    calls: Vec<(usize, Vec<i64>)>,
}

// ------------------------------------------------------------------ rendering

fn lit(v: i64, t: Ty) -> String {
    if v >= 0 {
        v.to_string()
    } else if v == i64::MIN {
        "(-9223372036854775807 - 1)".into()
    } else if t == Ty::I32 && v == i32::MIN as i64 {
        "(-2147483647 - 1)".into()
    } else {
        format!("(-{})", -v)
    }
}

fn r(e: &E, m: bool) -> String {
    match e {
        E::Lit(v, t) => lit(*v, *t),
        E::Var(n, _) => n.clone(),
        E::Bin(op, a, b) => format!("({} {} {})", r(a, m), op, r(b, m)),
        E::Cast(x, t) => format!("({} as {})", r(x, m), t.name()),
        E::Read(base, i) => format!("{}[{}]", base, hide_index(i, m)),
    }
}

/// `e` as written in P; in M, through the identity function of its type.
fn hide(e: &E, m: bool) -> String {
    if m {
        format!("{}({})", e.ty().id(), r(e, m))
    } else {
        r(e, m)
    }
}

/// An index as written in P; in M, hidden. The LLVM backend computes an 8-
/// or 16-bit operator beside a literal in 32 bits (`p0 << 6` with `p0: I16 =
/// 32767` is 2097088), and P indexes with that value, where `y_id_i16` would
/// cut it to -64. So such an index goes through `y_id_i64` as an `I64`,
/// which keeps the value as computed (seed 309139, 2026-12-12). One of
/// literals alone cannot be cast (`as` refuses a literal), and is small: an
/// index form masks, divides or takes the remainder of it.
fn hide_index(e: &E, m: bool) -> String {
    if m && e.ty().narrow() && matches!(e, E::Bin(..)) && e.has_name() {
        format!("y_id_i64(({} as I64))", r(e, m))
    } else {
        hide(e, m)
    }
}

fn rc(c: &C, m: bool) -> String {
    match c {
        C::Cmp(op, a, b) => format!("({} {} {})", r(a, m), op, r(b, m)),
        C::And(a, b) => format!("({} && {})", rc(a, m), rc(b, m)),
        C::Or(a, b) => format!("({} || {})", rc(a, m), rc(b, m)),
    }
}

/// Which statement each line of the program belongs to: statements are
/// numbered in the order `rs` writes them, which is the order `repair` walks.
#[derive(Default)]
struct Lines {
    next: usize,
    /// (statement, first line, last line) of the lines a statement writes
    /// itself, not those of the statements inside it.
    own: Vec<(usize, usize, usize)>,
    /// (function, first line, last line).
    fns: Vec<(usize, usize, usize)>,
}

impl Lines {
    fn own(&mut self, k: usize, first: usize, out: &str) {
        self.own.push((k, first, nlines(out)));
    }
    fn statement_at(&self, line: usize) -> Option<usize> {
        self.own.iter().find(|(_, a, b)| *a <= line && line <= *b).map(|(k, _, _)| *k)
    }
    fn function_at(&self, line: usize) -> Option<usize> {
        self.fns.iter().find(|(_, a, b)| *a <= line && line <= *b).map(|(k, _, _)| *k)
    }
}

fn nlines(out: &str) -> usize {
    out.bytes().filter(|b| *b == b'\n').count()
}

fn rs(s: &S, m: bool, ind: usize, out: &mut String, cx: &mut Lines) {
    let p = "    ".repeat(ind);
    let k = cx.next;
    cx.next += 1;
    let mut first = nlines(out) + 1;
    match s {
        S::Let { name, ty, mutable, bounds, init } => {
            let b = bounds.map(|(lo, hi)| format!("@bounds({lo}, {hi}) ")).unwrap_or_default();
            let v = if bounds.is_some() { hide(init, m) } else { r(init, m) };
            let mt = if *mutable { "mut " } else { "" };
            writeln!(out, "{p}{b}let {mt}{name}: {} = {v};", ty.name()).unwrap();
            cx.own(k, first, out);
        }
        S::Assign { name, op, val, bounded } => {
            let v = if *bounded { hide(val, m) } else { r(val, m) };
            writeln!(out, "{p}{name} {op}= {v};").unwrap();
            cx.own(k, first, out);
        }
        S::Store { base, idx, val, elems } => {
            let v = if *elems { hide(val, m) } else { r(val, m) };
            writeln!(out, "{p}{base}[{}] = {v};", hide_index(idx, m)).unwrap();
            cx.own(k, first, out);
        }
        S::Push { base, val, elems } => {
            let v = if *elems { hide(val, m) } else { r(val, m) };
            writeln!(out, "{p}{base}.push({v});").unwrap();
            cx.own(k, first, out);
        }
        S::Acc(e) => {
            let v = if e.ty() == Ty::I64 { r(e, m) } else { format!("({} as I64)", r(e, m)) };
            writeln!(out, "{p}s = s + {v};").unwrap();
            cx.own(k, first, out);
        }
        S::If { cond, then, els } => {
            writeln!(out, "{p}if {} {{", rc(cond, m)).unwrap();
            cx.own(k, first, out);
            for s in then {
                rs(s, m, ind + 1, out, cx);
            }
            if !els.is_empty() {
                writeln!(out, "{p}}} else {{").unwrap();
                for s in els {
                    rs(s, m, ind + 1, out, cx);
                }
            }
            writeln!(out, "{p}}}").unwrap();
        }
        S::For { n, pre, start, end, step, inv, body } => {
            for s in pre {
                rs(s, m, ind, out, cx);
            }
            first = nlines(out) + 1;
            writeln!(out, "{p}let mut t{n}: I32 = 0;").unwrap();
            writeln!(out, "{p}{}", if *inv { "@invariant(true)" } else { "// no invariant" }).unwrap();
            let st = step.as_ref().map(|s| format!(" step {}", r(s, m))).unwrap_or_default();
            writeln!(out, "{p}for j{n} in {}..{}{st} {{", r(start, m), r(end, m)).unwrap();
            writeln!(out, "{p}    t{n} = t{n} + 1;").unwrap();
            writeln!(out, "{p}    if t{n} > 64 {{").unwrap();
            writeln!(out, "{p}        break;").unwrap();
            writeln!(out, "{p}    }}").unwrap();
            cx.own(k, first, out);
            for s in body {
                rs(s, m, ind + 1, out, cx);
            }
            writeln!(out, "{p}}}").unwrap();
        }
        S::While { n, limit, inv, body } => {
            writeln!(out, "{p}let mut w{n}: I32 = 0;").unwrap();
            writeln!(out, "{p}{}", if *inv { "@invariant(true)" } else { "// no invariant" }).unwrap();
            writeln!(out, "{p}while w{n} < {limit} {{").unwrap();
            writeln!(out, "{p}    w{n} = w{n} + 1;").unwrap();
            cx.own(k, first, out);
            for s in body {
                rs(s, m, ind + 1, out, cx);
            }
            writeln!(out, "{p}}}").unwrap();
        }
        S::Jump { cond } => {
            writeln!(out, "{p}if {} {{", rc(cond, m)).unwrap();
            writeln!(out, "{p}    break;").unwrap();
            writeln!(out, "{p}}}").unwrap();
            cx.own(k, first, out);
        }
        S::Arr { name, len } => {
            writeln!(out, "{p}let {name}: [I32; {len}] = {{}};").unwrap();
            cx.own(k, first, out);
        }
        S::Call { callee, args } => {
            let a: Vec<String> = args.iter().map(|(e, b)| if *b { hide(e, m) } else { r(e, m) }).collect();
            writeln!(out, "{p}s = s + {callee}({});", a.join(", ")).unwrap();
            cx.own(k, first, out);
        }
        S::Vector { name, min_len, elems, len, fill } => {
            let mut facts = String::new();
            if let Some(ml) = min_len {
                write!(facts, "@min_len({}) ", r(ml, false)).unwrap();
            }
            if let Some((lo, hi)) = elems {
                write!(facts, "@elems({lo}, {hi}) ").unwrap();
            }
            let l = if min_len.is_some() { hide(len, m) } else { r(len, m) };
            // `Vec::filled`'s value must be PROVED inside `@elems` (it is
            // never checked when the program runs), so it stays visible.
            let f = r(fill, m);
            writeln!(out, "{p}{facts}let {name}: Vec<I32> = Vec::filled({l}, {f});").unwrap();
            cx.own(k, first, out);
        }
    }
}

/// The program (`m == false`) or its twin (`m == true`); line for line alike.
fn render(p: &Prog, m: bool) -> String {
    render_lines(p, m).0
}

fn render_lines(p: &Prog, m: bool) -> (String, Lines) {
    let mut cx = Lines::default();
    let mut out = String::new();
    for t in ALL_TYS {
        writeln!(out, "@unsafe\nfn {}(x: {}) -> {} {{\n    return x;\n}}\n", t.id(), t.name(), t.name()).unwrap();
    }
    for (fi, f) in p.fns.iter().enumerate() {
        let first = nlines(&out) + 1;
        writeln!(out, "{}", if f.unsafe_ || m { "@unsafe" } else { "// strict" }).unwrap();
        let params: Vec<String> = f
            .params
            .iter()
            .map(|(n, t, b)| match b {
                Some((lo, hi)) => format!("@bounds({lo}, {hi}) {n}: {}", t.name()),
                None => format!("{n}: {}", t.name()),
            })
            .collect();
        writeln!(out, "fn {}({}) -> I64 {{", f.name, params.join(", ")).unwrap();
        writeln!(out, "    let mut s: I64 = 0;").unwrap();
        for s in &f.body {
            rs(s, m, 1, &mut out, &mut cx);
        }
        writeln!(out, "    return s;\n}}\n").unwrap();
        cx.fns.push((fi, first, nlines(&out)));
    }
    writeln!(out, "{}", if m { "@unsafe" } else { "// strict" }).unwrap();
    writeln!(out, "fn main() -> I32 {{").unwrap();
    writeln!(out, "    let sel: I64 = args_len();").unwrap();
    for (c, (k, args)) in p.calls.iter().enumerate() {
        let f = &p.fns[*k];
        let a: Vec<String> = args
            .iter()
            .zip(&f.params)
            .map(|(v, (_, t, b))| {
                let e = E::Lit(*v, *t);
                if b.is_some() {
                    hide(&e, m)
                } else {
                    r(&e, m)
                }
            })
            .collect();
        writeln!(out, "    if sel == {c} {{").unwrap();
        writeln!(out, "        print_int({}({}));", f.name, a.join(", ")).unwrap();
        writeln!(out, "        println(\"\");").unwrap();
        writeln!(out, "    }}").unwrap();
    }
    writeln!(out, "    return 0;\n}}").unwrap();
    (out, cx)
}

/// The largest `2^k - 1` that indexes `n` elements.
fn mask_for(n: i64) -> i64 {
    let mut m = 1i64;
    while m * 2 <= n {
        m *= 2;
    }
    m - 1
}

/// Every array read in `e` masked to its array's length.
fn mask(e: &mut E, lens: &BTreeMap<String, i64>) {
    match e {
        E::Read(base, i) => {
            mask(i, lens);
            if let Some(n) = lens.get(base) {
                let inner = std::mem::replace(&mut **i, E::Lit(0, Ty::I32));
                let t = inner.ty();
                **i = E::Bin("&", Box::new(inner), Box::new(E::Lit(mask_for(*n), t)));
            }
        }
        E::Bin(_, a, b) => {
            mask(a, lens);
            mask(b, lens);
        }
        E::Cast(x, _) => mask(x, lens),
        E::Lit(..) | E::Var(..) => {}
    }
}

fn mask_c(c: &mut C, lens: &BTreeMap<String, i64>) {
    match c {
        C::Cmp(_, a, b) => {
            mask(a, lens);
            mask(b, lens);
        }
        C::And(a, b) | C::Or(a, b) => {
            mask_c(a, lens);
            mask_c(b, lens);
        }
    }
}

fn fix(s: &mut S, k: &mut usize, bad: &std::collections::BTreeSet<usize>, lens: &BTreeMap<String, i64>) {
    let hit = bad.contains(k);
    *k += 1;
    match s {
        S::Let { init: e, .. } | S::Assign { val: e, .. } | S::Push { val: e, .. } | S::Acc(e) => {
            if hit {
                mask(e, lens)
            }
        }
        S::Store { base, idx, val, .. } => {
            if hit {
                mask(idx, lens);
                mask(val, lens);
                if let Some(n) = lens.get(base) {
                    let inner = std::mem::replace(idx, E::Lit(0, Ty::I32));
                    let t = inner.ty();
                    *idx = E::Bin("&", Box::new(inner), Box::new(E::Lit(mask_for(*n), t)));
                }
            }
        }
        S::Vector { len, fill, .. } => {
            if hit {
                mask(len, lens);
                mask(fill, lens);
            }
        }
        S::If { cond, then, els } => {
            if hit {
                mask_c(cond, lens);
            }
            for s in then.iter_mut().chain(els.iter_mut()) {
                fix(s, k, bad, lens);
            }
        }
        S::Jump { cond } => {
            if hit {
                mask_c(cond, lens);
            }
        }
        S::For { pre, body, .. } => {
            for s in pre.iter_mut().chain(body.iter_mut()) {
                fix(s, k, bad, lens);
            }
        }
        S::While { body, .. } => {
            for s in body {
                fix(s, k, bad, lens);
            }
        }
        S::Arr { .. } => {}
        S::Call { args, .. } => {
            if hit {
                for (e, _) in args {
                    mask(e, lens);
                }
            }
        }
    }
}

/// Mask the array indexes of the statements numbered in `bad`: a strict
/// function the checker refused for an index it could not prove.
fn repair(p: &mut Prog, bad: &std::collections::BTreeSet<usize>) {
    let mut k = 0;
    for f in &mut p.fns {
        let lens: BTreeMap<String, i64> = f
            .body
            .iter()
            .filter_map(|s| match s {
                S::Arr { name, len } => Some((name.clone(), *len)),
                _ => None,
            })
            .collect();
        for s in &mut f.body {
            fix(s, &mut k, bad, &lens);
        }
    }
}

// ------------------------------------------------------------------ generation

const EDGE_I32: &[i64] = &[
    0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 255, 256, 1000, 65535, 65536, 1 << 30, 2147483640,
    2147483646, 2147483647, -1, -2, -3, -8, -9, -256, -(1 << 30), -2147483647, -2147483648,
];
const EDGE_I64: &[i64] = &[
    2147483647, 2147483648, 2147483649, -2147483648, -2147483649, 4294967295, 4294967296,
    4294967301, 6442450949, -8589934587, 1 << 40, -(1 << 40), i64::MAX, i64::MIN, i64::MAX - 1,
];
const EDGE_U32: &[i64] =
    &[0, 1, 2, 7, 8, 15, 16, 255, 256, 65535, 2147483647, 2147483648, 2147483653, 3000000000, 4294967294, 4294967295];
const OPS: &[&str] = &["+", "-", "*", "&", "|", "^", "/", "%", "<<", ">>", "+", "-", "&"];
const CMPS: &[&str] = &["<", "<=", ">", ">=", "==", "!="];
const LENS: &[i64] = &[1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 32, 256];

#[derive(Clone)]
struct V {
    name: String,
    ty: Ty,
    mutable: bool,
    bounded: bool,
    /// What the generator knows of its value, to aim indexes; not an oracle.
    hint: Option<(i64, i64)>,
}

#[derive(Clone)]
struct Coll {
    name: String,
    len: i64,
    elems: Option<(i64, i64)>,
    vec: bool,
}

struct G {
    rng: Rng,
    vars: Vec<V>,
    colls: Vec<Coll>,
    n: usize,
    loops: usize,
    depth: usize,
    safe: bool,
    budget: i64,
    /// The functions made so far: name, and each parameter's type and bounds.
    sigs: Vec<(String, Vec<(Ty, Option<(i64, i64)>)>)>,
}

impl G {
    fn fresh(&mut self) -> usize {
        self.n += 1;
        self.n
    }

    fn ty(&mut self) -> Ty {
        match self.rng.below(20) {
            0..=10 => Ty::I32,
            11..=14 => Ty::I64,
            15..=17 => Ty::U32,
            18 => Ty::U8,
            _ => Ty::I16,
        }
    }

    fn lit_of(&mut self, t: Ty) -> i64 {
        if self.rng.pct(60) {
            let lo = if matches!(t, Ty::U32 | Ty::U8) { 0 } else { -4 };
            return self.rng.range(lo, 20);
        }
        let v = match t {
            Ty::U8 => self.rng.pick(&[0, 1, 7, 8, 127, 128, 200, 254, 255]),
            Ty::I16 => self.rng.pick(&[-32768, -32767, -256, -1, 0, 1, 255, 256, 1000, 32766, 32767]),
            Ty::I32 => self.rng.pick(EDGE_I32),
            Ty::U32 => self.rng.pick(EDGE_U32),
            Ty::I64 => {
                if self.rng.pct(50) {
                    self.rng.pick(EDGE_I64)
                } else {
                    self.rng.pick(EDGE_I32)
                }
            }
        };
        v.clamp(t.min(), t.max())
    }

    fn var_as(&mut self, v: &V, t: Ty) -> E {
        let e = E::Var(v.name.clone(), v.ty);
        if v.ty == t {
            e
        } else if t.narrow() {
            // No cast produces a narrow type (§20.4).
            let v = self.lit_of(t);
            E::Lit(v, t)
        } else {
            E::Cast(Box::new(e), t)
        }
    }

    fn leaf(&mut self, t: Ty) -> E {
        let k = self.rng.below(100);
        if k < 45 && !self.vars.is_empty() {
            let same: Vec<V> = self.vars.iter().filter(|v| v.ty == t).cloned().collect();
            let v = if !same.is_empty() && self.rng.pct(75) {
                same[self.rng.below(same.len() as u64) as usize].clone()
            } else {
                self.vars[self.rng.below(self.vars.len() as u64) as usize].clone()
            };
            return self.var_as(&v, t);
        }
        if k < 75 || self.colls.is_empty() || self.depth > 3 {
            let v = self.lit_of(t);
            return E::Lit(v, t);
        }
        let c = self.colls[self.rng.below(self.colls.len() as u64) as usize].clone();
        if t.narrow() {
            let v = self.lit_of(t);
            return E::Lit(v, t);
        }
        let read = self.read(&c);
        if t == Ty::I32 {
            read
        } else {
            E::Cast(Box::new(read), t)
        }
    }

    fn read(&mut self, c: &Coll) -> E {
        self.depth += 1;
        let i = self.index(c);
        self.depth -= 1;
        E::Read(c.name.clone(), Box::new(i))
    }

    fn expr(&mut self, t: Ty, d: usize) -> E {
        if d == 0 || self.rng.pct(30) {
            return self.leaf(t);
        }
        if self.rng.pct(12) && !t.narrow() {
            let from = self.ty();
            let inner = self.expr(from, d - 1);
            if inner.has_name() && from != t {
                return E::Cast(Box::new(inner), t);
            }
            return self.leaf(t);
        }
        let op = self.rng.pick(OPS);
        let a = self.expr(t, d - 1);
        let b = match op {
            // One in ten divisors and amounts is any value: a divisor of 0,
            // MIN / -1 and an amount outside the width stop the program
            // (since 2026-12-12), so P and M must stop at the same check.
            "/" | "%" => {
                if self.rng.pct(70) {
                    E::Lit(self.rng.pick(&[1, 2, 3, 4, 5, 7, 8, 16, 17, 256]), t)
                } else if self.rng.pct(67) {
                    let x = self.expr(t, d - 1);
                    E::Bin("+", Box::new(E::Bin("&", Box::new(x), Box::new(E::Lit(7, t)))), Box::new(E::Lit(1, t)))
                } else {
                    self.expr(t, d - 1)
                }
            }
            "<<" | ">>" => {
                if self.rng.pct(70) {
                    E::Lit(self.rng.range(0, t.bits() - 1), t)
                } else if self.rng.pct(67) {
                    let x = self.expr(t, d - 1);
                    E::Bin("&", Box::new(x), Box::new(E::Lit(t.bits() - 1, t)))
                } else {
                    self.expr(t, d - 1)
                }
            }
            _ => self.expr(t, d - 1),
        };
        // An expression of literals alone is typed by Y as an `I32` (or by
        // its value), not as `t`: the twin's `y_id_*` would then read it at
        // another type. One literal of `t` stands in for it.
        if !a.has_name() && !b.has_name() {
            return E::Lit(self.lit_of(t), t);
        }
        E::Bin(op, Box::new(a), Box::new(b))
    }

    /// An index for `c`, aimed near its length: most are provable in range,
    /// some are one off, some are anything.
    fn index(&mut self, c: &Coll) -> E {
        let n = c.len.max(1);
        let t = if self.rng.pct(70) { Ty::I32 } else { self.ty() };
        let k = self.rng.below(100);
        let edge = !self.rng.pct(90);
        let near: Vec<V> = self
            .vars
            .iter()
            .filter(|v| v.hint.is_some_and(|(lo, hi)| if edge { lo >= -1 && hi <= n } else { lo >= 0 && hi < n }))
            .cloned()
            .collect();
        if k < 30 && !near.is_empty() && self.rng.pct(95) {
            let v = near[self.rng.below(near.len() as u64) as usize].clone();
            return E::Var(v.name.clone(), v.ty);
        }
        if k < 30 && !self.vars.is_empty() && self.rng.pct(10) {
            let v = self.vars[self.rng.below(self.vars.len() as u64) as usize].clone();
            return E::Var(v.name.clone(), v.ty);
        }
        if k < 45 && !near.is_empty() {
            let v = near[self.rng.below(near.len() as u64) as usize].clone();
            let off = E::Lit(self.rng.range(0, 1), v.ty);
            let op = if self.rng.pct(50) { "+" } else { "-" };
            return E::Bin(op, Box::new(E::Var(v.name.clone(), v.ty)), Box::new(off));
        }
        let x = self.expr(t, 2);
        let masked = |x: E, m: i64| E::Bin("&", Box::new(x), Box::new(E::Lit(m, t)));
        // Most forms land inside when the program runs, so that a call goes
        // on past them; a few do not, to exercise the checks themselves.
        let m = mask_for(n);
        let wild = !self.rng.pct(88);
        match k {
            // (also the variable forms above when no variable fits)
            0..=62 => masked(x, if wild { m * 2 + 1 } else { m }),
            63..=70 => {
                let d = if wild { self.rng.pick(&[n + 1, (n - 1).max(1)]) } else { n };
                let x = if self.rng.pct(60) { masked(x, 1023) } else { x };
                E::Bin("%", Box::new(x), Box::new(E::Lit(d, t)))
            }
            71..=77 => {
                let sh = self.rng.range(1, 8);
                let x = masked(x, if wild { 255 } else { ((m + 1) << sh) - 1 });
                E::Bin(">>", Box::new(x), Box::new(E::Lit(sh, t)))
            }
            78..=85 => {
                if wild {
                    E::Lit(self.rng.pick(&[-1, n]), Ty::I32)
                } else {
                    E::Lit(self.rng.range(0, n - 1), Ty::I32)
                }
            }
            86..=95 => {
                let d = self.rng.pick(&[2, 3, 4, 8, 256]);
                let x = if wild { masked(x, 255) } else { masked(x, (m + 1) * d - 1) };
                E::Bin("/", Box::new(x), Box::new(E::Lit(d, t)))
            }
            _ => x,
        }
    }

    fn cond(&mut self, d: usize) -> C {
        let t = self.ty();
        let a = if self.rng.pct(50) { self.leaf(t) } else { self.expr(t, 2) };
        let b = if self.rng.pct(60) { E::Lit(self.lit_of(t), t) } else { self.expr(t, 1) };
        let base = C::Cmp(self.rng.pick(CMPS), a, b);
        if d > 0 && self.rng.pct(15) {
            return C::And(Box::new(base), Box::new(self.cond(d - 1)));
        }
        if d > 0 && self.rng.pct(8) {
            return C::Or(Box::new(base), Box::new(self.cond(d - 1)));
        }
        base
    }

    fn block(&mut self, count: i64) -> Vec<S> {
        let keep = self.vars.len();
        let mut out = Vec::new();
        for _ in 0..count {
            if self.budget <= 0 {
                break;
            }
            self.budget -= 1;
            let s = self.stmt();
            out.push(s);
        }
        self.vars.truncate(keep);
        out
    }

    fn store_value(&mut self, c: &Coll) -> E {
        match c.elems {
            Some((lo, hi)) if self.rng.pct(50) => E::Lit(self.rng.range(lo, hi), Ty::I32),
            Some((lo, hi)) if self.rng.pct(80) => {
                let x = self.expr(Ty::I32, 2);
                let m = E::Bin("&", Box::new(x), Box::new(E::Lit(mask_for(hi - lo + 1), Ty::I32)));
                E::Bin("+", Box::new(m), Box::new(E::Lit(lo, Ty::I32)))
            }
            _ => self.expr(Ty::I32, 2),
        }
    }

    fn stmt(&mut self) -> S {
        let k = self.rng.below(100);
        let nested = self.depth_ok();
        match k {
            0..=15 => self.let_stmt(),
            16..=25 => {
                let muts: Vec<V> = self.vars.iter().filter(|v| v.mutable).cloned().collect();
                if muts.is_empty() {
                    return self.let_stmt();
                }
                let v = muts[self.rng.below(muts.len() as u64) as usize].clone();
                let op = self.rng.pick(&["", "", "+", "-"]);
                let val = if v.bounded && self.rng.pct(60) {
                    let (lo, hi) = v.hint.unwrap();
                    E::Lit(self.rng.range(lo, hi), v.ty)
                } else {
                    self.expr(v.ty, 2)
                };
                let op = if v.bounded { "" } else { op };
                S::Assign { name: v.name.clone(), op, val, bounded: v.bounded }
            }
            26..=47 => self.acc(),
            48..=57 if !self.colls.is_empty() => {
                let c = self.colls[self.rng.below(self.colls.len() as u64) as usize].clone();
                let idx = self.index(&c);
                let val = self.store_value(&c);
                S::Store { base: c.name.clone(), idx, val, elems: c.elems.is_some() }
            }
            58..=60 if self.colls.iter().any(|c| c.vec) => {
                let vs: Vec<Coll> = self.colls.iter().filter(|c| c.vec).cloned().collect();
                let c = vs[self.rng.below(vs.len() as u64) as usize].clone();
                let val = self.store_value(&c);
                S::Push { base: c.name.clone(), val, elems: c.elems.is_some() }
            }
            61..=70 if nested => {
                let cond = self.cond(1);
                self.depth += 1;
                let n = self.rng.range(1, 4);
                let then = self.block(n);
                let els = if self.rng.pct(40) {
                    let n = self.rng.range(1, 3);
                    self.block(n)
                } else {
                    Vec::new()
                };
                self.depth -= 1;
                S::If { cond, then, els }
            }
            71..=83 if nested && self.loops < 3 => self.for_stmt(),
            84..=87 if nested && self.loops < 3 => {
                let n = self.fresh();
                let limit = self.rng.range(0, 12);
                let inv = self.safe || self.rng.pct(50);
                self.vars.push(V { name: format!("w{n}"), ty: Ty::I32, mutable: false, bounded: false, hint: Some((1, limit)) });
                self.loops += 1;
                self.depth += 1;
                let c = self.rng.range(1, 5);
                let body = self.block(c);
                self.depth -= 1;
                self.loops -= 1;
                self.vars.pop();
                S::While { n, limit, inv, body }
            }
            88..=92 if self.loops > 0 => {
                let cond = self.cond(0);
                S::Jump { cond }
            }
            93..=97 if !self.sigs.is_empty() => self.call(),
            _ => self.acc(),
        }
    }

    fn call(&mut self) -> S {
        let (callee, params) = self.sigs[self.rng.below(self.sigs.len() as u64) as usize].clone();
        let mut args = Vec::new();
        for (t, b) in params {
            let e = match b {
                Some((lo, hi)) if self.rng.pct(85) => {
                    let x = self.expr(Ty::I32, 2);
                    let m = E::Bin("&", Box::new(x), Box::new(E::Lit(mask_for(hi - lo + 1), Ty::I32)));
                    E::Bin("+", Box::new(m), Box::new(E::Lit(lo, Ty::I32)))
                }
                Some((lo, hi)) if self.rng.pct(66) => E::Lit(self.rng.range(lo, hi), Ty::I32),
                _ => self.expr(t, 2),
            };
            args.push((e, b.is_some()));
        }
        S::Call { callee, args }
    }

    fn depth_ok(&self) -> bool {
        self.depth < 4
    }

    fn acc(&mut self) -> S {
        let t = self.ty();
        let e = if !self.colls.is_empty() && self.rng.pct(65) {
            let c = self.colls[self.rng.below(self.colls.len() as u64) as usize].clone();
            let read = self.read(&c);
            if self.rng.pct(30) {
                let other = self.expr(Ty::I32, 1);
                E::Bin(self.rng.pick(&["+", "^", "-"]), Box::new(read), Box::new(other))
            } else {
                read
            }
        } else {
            self.expr(t, 2)
        };
        if e.has_name() {
            S::Acc(e)
        } else {
            S::Acc(E::Var("s".into(), Ty::I64))
        }
    }

    fn let_stmt(&mut self) -> S {
        let n = self.fresh();
        let name = format!("x{n}");
        let bounded = self.rng.pct(30);
        let ty = if bounded { Ty::I32 } else { self.ty() };
        let mutable = self.rng.pct(45);
        let bounds = if bounded {
            let lo = self.rng.range(-1, 3);
            Some((lo, lo + self.rng.range(0, 15)))
        } else {
            None
        };
        let init = match bounds {
            Some((lo, hi)) if self.rng.pct(85) => {
                let mut mask = 1i64;
                while mask * 2 <= hi - lo + 1 {
                    mask *= 2;
                }
                let x = self.expr(Ty::I32, 2);
                let masked = E::Bin("&", Box::new(x), Box::new(E::Lit(mask - 1, Ty::I32)));
                E::Bin("+", Box::new(masked), Box::new(E::Lit(lo, Ty::I32)))
            }
            _ => self.expr(ty, 3),
        };
        self.vars.push(V { name: name.clone(), ty, mutable, bounded, hint: bounds });
        S::Let { name, ty, mutable, bounds, init }
    }

    fn header(&mut self, lo: i64, hi: i64, pre: &mut Vec<S>) -> E {
        let k = self.rng.below(100);
        let e = if k < 55 {
            E::Lit(self.rng.range(lo, hi), Ty::I32)
        } else if k < 72 && !self.vars.is_empty() {
            let v = self.vars[self.rng.below(self.vars.len() as u64) as usize].clone();
            E::Var(v.name.clone(), v.ty)
        } else if k < 80 {
            E::Lit(self.rng.pick(EDGE_I32), Ty::I32)
        } else {
            let t = self.ty();
            self.expr(t, 1)
        };
        self.named(e, pre)
    }

    /// `e` itself where a loop header takes it, else a `let` of it.
    fn named(&mut self, e: E, pre: &mut Vec<S>) -> E {
        match e {
            E::Lit(v, _) if v >= 0 => e,
            E::Var(..) => e,
            _ => {
                let n = self.fresh();
                let (name, ty) = (format!("h{n}"), e.ty());
                pre.push(S::Let { name: name.clone(), ty, mutable: false, bounds: None, init: e });
                self.vars.push(V { name: name.clone(), ty, mutable: false, bounded: false, hint: None });
                E::Var(name, ty)
            }
        }
    }

    fn for_stmt(&mut self) -> S {
        let n = self.fresh();
        let mut pre = Vec::new();
        let start = self.header(-2, 6, &mut pre);
        let end = self.header(0, 12, &mut pre);
        let k = self.rng.below(100);
        let step = match k {
            0..=59 => None,
            60..=77 => Some(E::Lit(self.rng.range(1, 4), Ty::I32)),
            78..=83 => Some(E::Lit(self.rng.pick(&[-1, -2, -3]), Ty::I32)),
            84..=87 => Some(E::Lit(self.rng.pick(&[2147483640, 2147483641, 1073741824, 2147483647]), Ty::I32)),
            _ => {
                let t = self.ty();
                if !self.vars.is_empty() && self.rng.pct(60) {
                    let v = self.vars[self.rng.below(self.vars.len() as u64) as usize].clone();
                    Some(E::Var(v.name.clone(), v.ty))
                } else {
                    Some(self.expr(t, 1))
                }
            }
        };
        let step = step.map(|s| self.named(s, &mut pre));
        let positive = match &step {
            None => true,
            Some(E::Lit(s, _)) => *s >= 1 && *s <= 4,
            _ => false,
        };
        let lit = |e: &E, pre: &[S]| match e {
            E::Lit(v, _) => Some(*v),
            E::Var(n, _) => pre.iter().find_map(|s| match s {
                S::Let { name, init: E::Lit(v, _), .. } if name == n => Some(*v),
                _ => None,
            }),
            _ => None,
        };
        // The range the header names, whatever the step: an index aimed at
        // it is what a programmer writes, and what a wrong range proves.
        let _ = positive;
        let hint = match (lit(&start, &pre), lit(&end, &pre)) {
            (Some(a), Some(b)) if a < b => Some((a, b - 1)),
            _ => None,
        };
        let inv = self.safe || self.rng.pct(50);
        self.vars.push(V { name: format!("j{n}"), ty: Ty::I32, mutable: false, bounded: false, hint });
        self.loops += 1;
        self.depth += 1;
        let c = self.rng.range(1, 6);
        let body = self.block(c);
        self.depth -= 1;
        self.loops -= 1;
        self.vars.pop();
        S::For { n, pre, start, end, step, inv, body }
    }

    fn function(&mut self, k: usize) -> F {
        self.safe = self.rng.pct(50);
        self.vars.clear();
        self.colls.clear();
        self.loops = 0;
        self.depth = 0;
        self.budget = self.rng.range(8, 30);
        let mut params = Vec::new();
        for j in 0..self.rng.range(1, 3) {
            let ty = self.ty();
            let b = if ty == Ty::I32 && self.rng.pct(45) {
                let lo = self.rng.range(-1, 3);
                Some((lo, lo + self.rng.range(0, 12)))
            } else {
                None
            };
            let name = format!("p{j}");
            self.vars.push(V { name: name.clone(), ty, mutable: false, bounded: false, hint: b });
            params.push((name, ty, b));
        }
        let mut body = Vec::new();
        for _ in 0..self.rng.range(1, 2) {
            let n = self.fresh();
            let len = self.rng.pick(LENS);
            let name = format!("a{n}");
            body.push(S::Arr { name: name.clone(), len });
            for j in 0..len.min(6) {
                let v = self.rng.range(-3, 40);
                body.push(S::Store { base: name.clone(), idx: E::Lit(j, Ty::I32), val: E::Lit(v, Ty::I32), elems: false });
            }
            self.colls.push(Coll { name, len, elems: None, vec: false });
        }
        for _ in 0..self.rng.range(0, 2) {
            let n = self.fresh();
            let name = format!("v{n}");
            let kind = self.rng.below(100);
            let with_min = kind < 70;
            let with_elems = kind >= 50;
            let bounded_param: Vec<(String, i64, i64)> = params
                .iter()
                .filter_map(|(n, _, b)| b.and_then(|(lo, hi)| (lo >= 0).then(|| (n.clone(), lo, hi))))
                .collect();
            let (min_len, len, guess) = if with_min && !bounded_param.is_empty() && self.rng.pct(35) {
                let (p, lo, _) = bounded_param[self.rng.below(bounded_param.len() as u64) as usize].clone();
                let c = self.rng.range(1, 4);
                let more = if self.rng.pct(95) { self.rng.range(0, 2) } else { -1 };
                let pv = || Box::new(E::Var(p.clone(), Ty::I32));
                let ml = E::Bin("+", pv(), Box::new(E::Lit(c, Ty::I32)));
                let len = E::Bin("+", pv(), Box::new(E::Lit(c + more, Ty::I32)));
                (Some(ml), len, lo + c)
            } else {
                let m = self.rng.range(1, 10);
                let more = if self.rng.pct(95) { self.rng.range(0, 2) } else { -1 };
                (with_min.then(|| E::Lit(m, Ty::I32)), E::Lit(m + more, Ty::I32), m)
            };
            let elems = with_elems.then(|| {
                let lo = self.rng.range(-2, 3);
                (lo, lo + self.rng.range(0, 10))
            });
            let fill = match elems {
                Some((lo, hi)) if self.rng.pct(90) => E::Lit(self.rng.range(lo, hi), Ty::I32),
                _ => E::Lit(self.rng.range(-3, 20), Ty::I32),
            };
            body.push(S::Vector { name: name.clone(), min_len, elems, len, fill });
            self.colls.push(Coll { name, len: guess, elems, vec: true });
        }
        let c = self.budget;
        body.extend(self.block(c));
        self.sigs.push((format!("g{k}"), params.iter().map(|(_, t, b)| (*t, *b)).collect()));
        F { name: format!("g{k}"), unsafe_: !self.safe, params, body }
    }
}

fn generate(seed: u64) -> Prog {
    let mut g = G {
        rng: Rng::new(seed),
        vars: Vec::new(),
        colls: Vec::new(),
        n: 0,
        loops: 0,
        depth: 0,
        safe: false,
        budget: 0,
        sigs: Vec::new(),
    };
    let nf = g.rng.range(1, 3) as usize;
    let fns: Vec<F> = (0..nf).map(|k| g.function(k)).collect();
    let mut calls = Vec::new();
    for (k, f) in fns.iter().enumerate() {
        for _ in 0..g.rng.range(1, 3) {
            let args = f
                .params
                .iter()
                .map(|(_, t, b)| match b {
                    Some((lo, hi)) if g.rng.pct(97) => g.rng.range(*lo, *hi),
                    Some((lo, hi)) => g.rng.pick(&[*lo - 1, *hi + 1]),
                    None => g.lit_of(*t),
                })
                .collect();
            calls.push((k, args));
        }
    }
    Prog { fns, calls }
}

// ------------------------------------------------------------------ running

struct Run {
    code: Option<i32>,
    out: String,
    timed_out: bool,
}

/// Run `cmd` with its output in `log`, for at most `secs` seconds.
fn run(cmd: &mut Command, log: &Path, secs: u64) -> Run {
    let file = std::fs::File::create(log).unwrap();
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(file.try_clone().unwrap())
        .stderr(file)
        .spawn()
        .expect("start a process");
    let start = Instant::now();
    let (code, timed_out) = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break (st.code(), false);
        }
        if start.elapsed() > Duration::from_secs(secs) {
            let _ = child.kill();
            let _ = child.wait();
            break (None, true);
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    let out = String::from_utf8_lossy(&std::fs::read(log).unwrap_or_default()).into_owned();
    Run { code, out, timed_out }
}

/// The line a Y check stopped the program with, if it was stopped by one.
fn stop_line(r: &Run) -> Option<String> {
    if r.code != Some(1) {
        return None;
    }
    r.out
        .lines()
        .rev()
        .find(|l| l.starts_with("Y: line ") || l.starts_with("Index out of bounds panic"))
        .map(str::to_string)
}

fn stop_kind(l: &str) -> String {
    if l.starts_with("Index out of bounds") {
        "array index".into()
    } else if l.contains("outside a Vec") {
        "vector index".into()
    } else if l.contains("lies outside @bounds") {
        "@bounds let".into()
    } else if l.contains("@elems or @bounds") {
        "@elems or parameter".into()
    } else if l.contains("@min_len") {
        "@min_len".into()
    } else if l.ends_with("division by zero") {
        "division by zero".into()
    } else if l.contains(" -1 does not fit in ") {
        "MIN / -1".into()
    } else if l.contains("shift amount") {
        "shift amount".into()
    } else {
        l.chars().take(60).collect()
    }
}

fn same_fact_message(a: &str, b: &str) -> bool {
    let rest = |s: &str| s.split_once(": ").and_then(|(_, r)| r.split_once(": ")).map(|(_, r)| r.to_string());
    a.ends_with("the range its @elems or @bounds states") && rest(a).is_some() && rest(a) == rest(b)
}

fn before_stop(r: &Run) -> String {
    match stop_line(r) {
        Some(l) => r.out[..r.out.rfind(&l).unwrap()].to_string(),
        None => r.out.clone(),
    }
}

/// Count the facts of a guarantees table: (kind, status) -> how many.
fn census(table: &str) -> BTreeMap<String, usize> {
    let mut out = BTreeMap::new();
    for f in table.split("{\"item\": ").skip(1) {
        let field = |k: &str| {
            let key = format!("\"{k}\": \"");
            f.find(&key).map(|i| {
                let s = &f[i + key.len()..];
                s[..s.find('"').unwrap_or(0)].to_string()
            })
        };
        if let (Some(kind), Some(status)) = (field("kind"), field("status")) {
            *out.entry(format!("{kind} {status}")).or_insert(0) += 1;
        }
    }
    out
}

/// The LLVM backend's first `[!] [LLVM host backend]` line, made generic.
fn backend_refusal(text: &str) -> String {
    let line = text.lines().find(|l| l.contains("[LLVM host backend]")).unwrap_or("(no backend line)");
    refusal(&format!("[Error] {}", line.split("[LLVM host backend]").nth(1).unwrap_or(line)))
}

/// The first error the compiler gave, with numbers and names made generic.
fn refusal(text: &str) -> String {
    let clean: String = text.replace("\u{1b}[1;31m", "").replace("\u{1b}[0m", "").replace("\u{1b}[1;32m", "");
    let line = clean
        .lines()
        .find(|l| l.contains("[Error]") || l.contains("error:") || l.contains("refused"))
        .map(str::to_string)
        .unwrap_or_else(|| format!("(no error line) {}", clean.lines().rev().take(3).collect::<Vec<_>>().join(" | ")))
        .trim()
        .to_string();
    let mut out = String::new();
    let mut last_digit = false;
    for ch in line.chars() {
        if ch.is_ascii_digit() {
            if !last_digit {
                out.push('N');
            }
            last_digit = true;
        } else {
            out.push(ch);
            last_digit = false;
        }
    }
    out.chars().take(220).collect()
}

#[derive(Default)]
struct Tally {
    programs: usize,
    refused: BTreeMap<String, usize>,
    compared: usize,
    /// Calls run (each in P and M), and those a check stopped in both.
    calls: usize,
    stopped_both: usize,
    /// What stopped the compared programs that both stopped.
    stops: BTreeMap<String, usize>,
    facts: BTreeMap<String, usize>,
    findings: Vec<String>,
}

enum Verdict {
    Refused(String),
    Same { stops: Vec<Option<String>> },
    Finding(String),
}

/// Build and run P and M for `seed` in `dir`.
fn check(y: &Path, seed: u64, dir: &Path, tally: &Mutex<Tally>) -> Verdict {
    let mut prog = generate(seed);
    let y_run = |args: &[&str], log: &str| {
        let mut c = Command::new(y);
        c.args(args).current_dir(dir);
        run(&mut c, &dir.join(log), 120)
    };
    // A strict function's index the checker cannot prove refuses the program:
    // mask those (at most five rounds), so that the rest of it is compared.
    let mut tries = 0;
    loop {
        let (p_src, lines) = render_lines(&prog, false);
        std::fs::write(dir.join("p.ysu"), &p_src).unwrap();
        let g = y_run(&["p.ysu", "--emit-guarantees", "-o", "p.json"], "p_table.log");
        if g.code == Some(0) {
            break;
        }
        let text = g.out.replace("\u{1b}[1;31m", "").replace("\u{1b}[0m", "");
        // Any other refusal inside a strict function makes it `@unsafe`.
        let mut bad = std::collections::BTreeSet::new();
        let mut loosen = std::collections::BTreeSet::new();
        let mut other = false;
        for l in text.lines().filter(|l| l.contains("[Error]")) {
            let line = l.split("Line ").nth(1).and_then(|r| r.split(':').next()).and_then(|n| n.parse::<usize>().ok());
            let index = l.contains("[Strict Safety]") && l.contains("index");
            match (line.and_then(|n| lines.statement_at(n)), line.and_then(|n| lines.function_at(n))) {
                (Some(k), _) if index => {
                    bad.insert(k);
                }
                (_, Some(f)) if !prog.fns[f].unsafe_ => {
                    loosen.insert(f);
                }
                _ => other = true,
            }
        }
        tries += 1;
        if other || (bad.is_empty() && loosen.is_empty()) || tries > 5 {
            if let Some(k) = std::env::var_os("PF_KEEP_REFUSED") {
                let to = PathBuf::from(k).join(format!("seed_{seed}"));
                std::fs::create_dir_all(&to).unwrap();
                let _ = std::fs::copy(dir.join("p.ysu"), to.join("p.ysu"));
                let _ = std::fs::copy(dir.join("p_table.log"), to.join("p_table.log"));
            }
            return Verdict::Refused(refusal(&g.out));
        }
        repair(&mut prog, &bad);
        for f in loosen {
            prog.fns[f].unsafe_ = true;
        }
    }
    std::fs::write(dir.join("m.ysu"), render(&prog, true)).unwrap();
    let table = std::fs::read_to_string(dir.join("p.json")).unwrap_or_default();
    let facts = census(&table);
    let b = y_run(&["p.ysu", "-o", "p.bin"], "p_build.log");
    if b.code != Some(0) || !dir.join("p.bin").exists() {
        // The LLVM backend refuses some forms the checker passes (a cast of an
        // operand it cannot type, a shift by the value's width): refused, by name.
        return Verdict::Refused(format!("backend: {}", backend_refusal(&b.out)));
    }
    let mt = y_run(&["m.ysu", "--emit-guarantees", "-o", "m.json"], "m_table.log");
    let mb = y_run(&["m.ysu", "-o", "m.bin"], "m_build.log");
    if mt.code != Some(0) || mb.code != Some(0) || !dir.join("m.bin").exists() {
        return Verdict::Finding(format!("HARNESS: the twin did not build: {}", refusal(&format!("{}{}", mt.out, mb.out))));
    }
    let m_facts = census(&std::fs::read_to_string(dir.join("m.json")).unwrap_or_default());
    // Nothing of M may rest on a proof: no index proved, and no `@bounds`
    // `let` checked when compiling (its initializer is hidden). A vector's
    // facts may be `checked`: `Vec::filled`'s value must be proved, so it
    // is not hidden.
    let proved_in_m: usize = m_facts
        .iter()
        .filter(|(k, _)| k.as_str() == "index proved" || k.starts_with("bounds ") && k.as_str() != "bounds run-time")
        .map(|(_, n)| n)
        .sum();
    if proved_in_m > 0 {
        return Verdict::Finding(format!("HARNESS: the twin has proved facts: {m_facts:?}"));
    }
    {
        let mut t = tally.lock().unwrap();
        for (k, n) in &facts {
            *t.facts.entry(k.clone()).or_insert(0) += n;
        }
    }
    // `main` makes call `c` when the program is given `c` arguments, so a
    // call that stops does not keep the ones after it from running.
    let mut stops = Vec::new();
    for c in 0..prog.calls.len() {
        let args = vec!["x"; c];
        let p = run(Command::new(dir.join("p.bin")).args(&args), &dir.join(format!("p{c}.out")), 10);
        let m = run(Command::new(dir.join("m.bin")).args(&args), &dir.join(format!("m{c}.out")), 10);
        match compare(&p, &m) {
            Ok(stop) => stops.push(stop),
            Err(what) => return Verdict::Finding(format!("call {c}: {what}")),
        }
    }
    Verdict::Same { stops }
}

/// What P and M did on one call: `Ok` with what stopped them, if anything,
/// when they did the same; `Err` with the difference.
fn compare(p: &Run, m: &Run) -> Result<Option<String>, String> {
    match (p.timed_out, m.timed_out) {
        (true, true) => return Ok(Some("time out".into())),
        (true, false) | (false, true) => {
            return Err(format!("DIFFERENT: only {} ran past 10 s", if p.timed_out { "P" } else { "M" }))
        }
        _ => {}
    }
    let (sp, sm) = (stop_line(p), stop_line(m));
    match (&sp, &sm) {
        (None, None) if p.code == m.code && p.out == m.out => Ok(None),
        (None, None) => Err(format!("DIFFERENT: P exited {:?} and M {:?}, and printed differently", p.code, m.code)),
        (None, Some(l)) => Err(format!("UNSOUND: M stopped at a check P does not have ({l}); P exited {:?}", p.code)),
        (Some(l), None) => Err(format!("HARNESS: P stopped ({l}) and M did not")),
        (Some(a), Some(b)) if before_stop(p) != before_stop(m) => {
            Err(format!("DIFFERENT: both stopped ({a} / {b}) after printing different things"))
        }
        // A parameter's fact is checked at the call when its arguments are
        // plain (P), and on entry when one is a call (M): one message, two lines.
        (Some(a), Some(b)) if a != b && !same_fact_message(a, b) => {
            Err(format!("STOPPED ELSEWHERE: P at `{a}`, M at `{b}`"))
        }
        _ => Ok(sp.map(|l| stop_kind(&l))),
    }
}

fn env_num(k: &str, d: u64) -> u64 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn fuzz(y: &Path, first: u64, count: u64, jobs: u64, keep: Option<PathBuf>) -> Tally {
    let tally = Mutex::new(Tally::default());
    let next = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..jobs {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed) as u64;
                if i >= count {
                    break;
                }
                let seed = first + i;
                let dir = pinned::pinned_scratch(&format!("pf{seed}"), pinned::SM_PINNED);
                let v = check(y, seed, &dir, &tally);
                let mut t = tally.lock().unwrap();
                t.programs += 1;
                let mut kept = false;
                match v {
                    Verdict::Refused(why) => *t.refused.entry(why).or_insert(0) += 1,
                    Verdict::Same { stops } => {
                        t.compared += 1;
                        for st in stops {
                            t.calls += 1;
                            if let Some(k) = st {
                                t.stopped_both += 1;
                                *t.stops.entry(k).or_insert(0) += 1;
                            }
                        }
                    }
                    Verdict::Finding(what) => {
                        t.compared += 1;
                        if let Some(k) = &keep {
                            let to = k.join(format!("seed_{seed}"));
                            std::fs::create_dir_all(&to).unwrap();
                            for e in std::fs::read_dir(&dir).unwrap().flatten() {
                                let name = e.file_name().to_string_lossy().into_owned();
                                if name.ends_with(".ysu") || name.ends_with(".out") || name.ends_with(".json") {
                                    let _ = std::fs::copy(e.path(), to.join(&name));
                                }
                            }
                            std::fs::write(to.join("verdict.txt"), format!("{what}\n")).unwrap();
                            kept = true;
                        }
                        t.findings.push(format!("seed {seed}: {what}"));
                    }
                }
                drop(t);
                let _ = kept;
                if let Some(all) = std::env::var_os("PF_KEEP_ALL") {
                    let to = PathBuf::from(all).join(format!("seed_{seed}"));
                    std::fs::create_dir_all(&to).unwrap();
                    for e in std::fs::read_dir(&dir).unwrap().flatten() {
                        let name = e.file_name().to_string_lossy().into_owned();
                        if name.ends_with(".ysu") || name.ends_with(".out") || name.ends_with(".json") {
                            let _ = std::fs::copy(e.path(), to.join(&name));
                        }
                    }
                }
                let _ = std::fs::remove_dir_all(&dir);
            });
        }
    });
    tally.into_inner().unwrap()
}

fn report(t: &Tally) -> String {
    let mut s = String::new();
    writeln!(
        s,
        "programs {}, compared {}: {} calls, {} stopped by the same check in both",
        t.programs, t.compared, t.calls, t.stopped_both
    )
    .unwrap();
    writeln!(s, "what stopped them: {:?}", t.stops).unwrap();
    writeln!(s, "facts of the compared programs: {:?}", t.facts).unwrap();
    let mut refused: Vec<_> = t.refused.iter().collect();
    refused.sort_by(|a, b| b.1.cmp(a.1));
    writeln!(s, "refused {}:", refused.iter().map(|(_, n)| **n).sum::<usize>()).unwrap();
    for (why, n) in refused.iter().take(15) {
        writeln!(s, "  {n:5}  {why}").unwrap();
    }
    writeln!(s, "findings {}:", t.findings.len()).unwrap();
    for f in &t.findings {
        writeln!(s, "  {f}").unwrap();
    }
    s
}

#[test]
fn proved_checks_hold_when_the_program_runs() {
    if !verification::clang_host() {
        return;
    }
    let y = std::env::var_os("PF_Y").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_Y")));
    let count = env_num("PF_N", 120);
    let first = env_num("PF_SEED", 1);
    let jobs = env_num("PF_JOBS", 4);
    let keep = std::env::var_os("PF_KEEP").map(PathBuf::from);
    let t = fuzz(&y, first, count, jobs, keep);
    let text = report(&t);
    eprintln!("{text}");
    assert!(t.findings.is_empty(), "{text}");
    // A run that compares nothing passes whatever the compiler does.
    let proved: usize = t.facts.iter().filter(|(k, _)| k.starts_with("index proved")).map(|(_, n)| n).sum();
    assert!(t.compared * 2 >= t.programs as usize, "fewer than half the programs were compared:\n{text}");
    assert!(proved >= t.compared, "fewer proved indexes than programs compared:\n{text}");
    // A run that never divides by 0 or shifts too far leaves those checks
    // untested (about one call in twenty stops at each, in both P and M).
    if t.compared >= 100 {
        for kind in ["division by zero", "shift amount"] {
            assert!(t.stops.get(kind).is_some_and(|&n| n > 0), "no call stopped at `{kind}`:\n{text}");
        }
    }
}

/// `PF_SEED=n cargo test --test proof_fuzz -- --ignored --nocapture`:
/// print the program of seed n (`PF_TWIN=1`: its twin).
#[test]
#[ignore]
fn print_one_program() {
    println!("{}", render(&generate(env_num("PF_SEED", 1)), env_num("PF_TWIN", 0) == 1));
}

/// The oracle itself, on made-up runs: each kind of difference is named,
/// and the two that are not differences pass.
#[test]
fn the_comparison_names_each_difference() {
    let r = |code: Option<i32>, out: &str| Run { code, out: out.into(), timed_out: false };
    let stop = "Index out of bounds panic: index -1, array size 4\n";
    let fails = |p: Run, m: Run, kind: &str| {
        let got = compare(&p, &m);
        assert!(got.as_ref().is_err_and(|e| e.starts_with(kind)), "{kind}: {got:?}");
    };
    assert_eq!(compare(&r(Some(0), "5\n"), &r(Some(0), "5\n")), Ok(None));
    assert_eq!(compare(&r(Some(1), &format!("5\n{stop}")), &r(Some(1), &format!("5\n{stop}"))), Ok(Some("array index".into())));
    fails(r(Some(0), "5\n"), r(Some(1), &format!("5\n{stop}")), "UNSOUND");
    // P dies of a signal, or prints garbage and ends, where M stops
    fails(r(None, ""), r(Some(1), stop), "UNSOUND");
    fails(r(Some(0), "5\n"), r(Some(0), "6\n"), "DIFFERENT");
    fails(r(Some(0), "5\n"), r(Some(3), "5\n"), "DIFFERENT");
    fails(r(Some(1), &format!("4\n{stop}")), r(Some(1), &format!("5\n{stop}")), "DIFFERENT");
    fails(r(Some(1), stop), r(Some(0), ""), "HARNESS");
    fails(r(Some(1), "Y: line 3: index 9 is outside a Vec of length 4\n"), r(Some(1), stop), "STOPPED ELSEWHERE");
    // A parameter's fact: checked at the call in P, on entry in M.
    let fact = |l: u32| format!("Y: line {l}: 12 is outside [0, 9], the range its @elems or @bounds states\n");
    assert_eq!(compare(&r(Some(1), &fact(40)), &r(Some(1), &fact(7))), Ok(Some("@elems or parameter".into())));
    fails(r(Some(1), &fact(40)), r(Some(1), "Y: line 7: 13 is outside [0, 9], the range its @elems or @bounds states\n"), "STOPPED ELSEWHERE");
    let mut slow = r(None, "");
    slow.timed_out = true;
    fails(slow, r(Some(0), ""), "DIFFERENT");
}

/// Every index of a twin goes through `y_id_*`, and P and M have the same
/// lines, so a stop names the same line in both.
/// An `I16` shifted by a literal is computed in 32 bits, so M must not pass
/// it through `y_id_i16` (seed 309139 stopped P at index 2097088 and M at
/// -64, the same value cut to 16 bits).
#[test]
fn the_twin_keeps_a_narrow_index_as_computed() {
    let e = E::Bin("<<", Box::new(E::Var("p0".into(), Ty::I16)), Box::new(E::Lit(6, Ty::I16)));
    assert_eq!(hide_index(&e, false), "(p0 << 6)");
    assert_eq!(hide_index(&e, true), "y_id_i64(((p0 << 6) as I64))");
    let v = E::Var("p0".into(), Ty::I16);
    assert_eq!(hide_index(&v, true), "y_id_i16(p0)");
    let lits = E::Bin("&", Box::new(E::Lit(200, Ty::U8)), Box::new(E::Lit(7, Ty::U8)));
    assert_eq!(hide_index(&lits, true), "y_id_u8((200 & 7))");
    if !verification::clang_host() {
        return;
    }
    let dir = pinned::pinned_scratch("pf_twin_narrow", pinned::SM_PINNED);
    let tally = Mutex::new(Tally::default());
    match check(Path::new(env!("CARGO_BIN_EXE_Y")), 309139, &dir, &tally) {
        Verdict::Same { stops } => assert!(stops.iter().any(Option::is_some), "seed 309139 no longer stops"),
        Verdict::Refused(why) => panic!("seed 309139 refused: {why}"),
        Verdict::Finding(what) => panic!("seed 309139: {what}"),
    }
}

#[test]
fn the_twin_hides_every_index() {
    for seed in 1..80 {
        let p = generate(seed);
        let m = render(&p, true);
        for (i, _) in m.match_indices('[') {
            let rest = &m[i + 1..];
            assert!(
                rest.starts_with("I32; ") || rest.starts_with("y_id_"),
                "seed {seed}: an index M does not hide: {}",
                &m[i.saturating_sub(40)..(i + 40).min(m.len())]
            );
        }
        assert_eq!(render(&p, false).lines().count(), m.lines().count(), "seed {seed}");
        // P only defines them.
        assert_eq!(render(&p, false).matches("y_id_").count(), ALL_TYS.len(), "seed {seed}");
    }
}

// ================================================ the cross-backend differential
//
// One random program, run by every backend: the LLVM backend's native
// program, the CPU JIT (`--jit`), `--emit-cpu`'s Rust built by rustc, and a
// PTX kernel launched on the GPU in a process of its own (a stop poisons the
// CUDA context). Each must print the same bytes and stop at the same line
// with the same message as `xb_run`, an interpreter written here from the
// manual's rule (20.1), which shares nothing with the compiler.
//
// A program is one body: `let mut` values of every integer type, `=`, `+=`,
// `-=`, `*=`, `/=`, every integer operator, casts, negation, literals at the
// edges of each type (in an operation, beside an unsigned value of at most
// 32 bits, a literal that fits is read in its type), `if`/`else` on
// comparisons joined by `&&` and `||` (which do not evaluate their right
// side when the left decides), `while` loops with `@invariant(true)` and a
// counter, `break` (not where the program runs on the GPU too: the PTX
// backend refuses it by name), and `print_int` / `println`. Seven in ten divisors and
// amounts are literals the checks skip; the rest can be 0, -1 or outside the
// width, so about one program in three stops. Programs with an odd seed use
// only 32- and 64-bit values and run on the GPU too; even seeds add the 8-
// and 16-bit types (no backend computes those on the GPU: a PTX register
// holds 32 or 64 bits, and the PTX backend refuses an 8- or 16-bit value).
//
// `XB_N` (programs, default 200), `XB_SEED` (first seed, default 1),
// `XB_JOBS` (default 4), `XB_Y` (the compiler, default this build's) and
// `XB_KEEP` (a folder: each difference's files are copied there).

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct XT {
    bits: u32,
    signed: bool,
}

const XI8: XT = XT { bits: 8, signed: true };
const XI16: XT = XT { bits: 16, signed: true };
const XI32: XT = XT { bits: 32, signed: true };
const XI64: XT = XT { bits: 64, signed: true };
const XU8: XT = XT { bits: 8, signed: false };
const XU16: XT = XT { bits: 16, signed: false };
const XU32: XT = XT { bits: 32, signed: false };
const XU64: XT = XT { bits: 64, signed: false };

impl XT {
    fn name(self) -> String {
        format!("{}{}", if self.signed { "I" } else { "U" }, self.bits)
    }
    fn lo(self) -> i128 {
        if self.signed { -(1i128 << (self.bits - 1)) } else { 0 }
    }
    fn hi(self) -> i128 {
        if self.signed { (1i128 << (self.bits - 1)) - 1 } else { (1i128 << self.bits) - 1 }
    }
}

/// `v` as a value of `t`: its low `t.bits` bits, read in `t`'s signedness.
/// Every conversion of the manual is this (`as`, a `let`, an assignment,
/// an operand extended to the operation's width by its own signedness).
fn xwrap(v: i128, t: XT) -> i128 {
    let m = 1i128 << t.bits;
    let low = v.rem_euclid(m);
    if t.signed && low >= m / 2 { low - m } else { low }
}

#[derive(Clone, Debug)]
enum XE {
    /// A literal as written (at least 0).
    Lit(i64),
    /// `(-e)`.
    Neg(Box<XE>),
    Var(usize),
    Bin(&'static str, Box<XE>, Box<XE>),
    Cast(Box<XE>, XT),
}

#[derive(Clone, Debug)]
enum XC {
    Cmp(&'static str, XE, XE),
    And(Box<XC>, Box<XC>),
    Or(Box<XC>, Box<XC>),
}

#[derive(Clone, Debug)]
enum XS {
    Set(usize, XE),
    Op(usize, &'static str, XE),
    Print(XE),
    Newline,
    If(XC, Vec<XS>, Vec<XS>),
    /// The counter's variable, the limit, the body.
    While(usize, i64, Vec<XS>),
    Break(XC),
}

struct XProg {
    tys: Vec<XT>,
    body: Vec<XS>,
    wide: bool,
}

// ------------------------------------------------ the manual's rule

/// The type of a literal on its own (20.1): `I32` when it fits, else `I64`.
fn xlit_ty(v: i64) -> XT {
    if i32::try_from(v).is_ok() { XI32 } else { XI64 }
}

/// An operand: its type, and its value when it is a literal as written.
fn xoperand(e: &XE, tys: &[XT]) -> (XT, Option<i64>) {
    match e {
        XE::Lit(v) => (xlit_ty(*v), Some(*v)),
        _ => (xty(e, tys), None),
    }
}

/// The type `a OP b` computes in, from the manual: beside an unsigned
/// value of at most 32 bits, a literal that fits it is read in its type
/// (not for a shift); otherwise the wider width, signed for a shift when
/// the left operand is, and for any other operator unless an unsigned
/// operand is at least as wide as the other.
fn xop_ty(shift: bool, a: (XT, Option<i64>), b: (XT, Option<i64>)) -> XT {
    if !shift {
        for (x, y) in [(a, b), (b, a)] {
            if let ((t, None), (_, Some(v))) = (x, y) {
                if !t.signed && t.bits <= 32 && v >= 0 && (v as i128) <= t.hi() {
                    return t;
                }
            }
        }
    }
    let (ta, tb) = (a.0, b.0);
    let bits = ta.bits.max(tb.bits);
    let signed = if shift {
        ta.signed
    } else if ta.signed == tb.signed {
        ta.signed
    } else {
        let unsigned_bits = if ta.signed { tb.bits } else { ta.bits };
        let signed_bits = if ta.signed { ta.bits } else { tb.bits };
        unsigned_bits < signed_bits
    };
    XT { bits, signed }
}

fn xty(e: &XE, tys: &[XT]) -> XT {
    match e {
        XE::Lit(v) => xlit_ty(*v),
        XE::Neg(x) => xty(x, tys),
        XE::Var(i) => tys[*i],
        XE::Bin(op, a, b) => xop_ty(matches!(*op, "<<" | ">>"), xoperand(a, tys), xoperand(b, tys)),
        XE::Cast(_, t) => *t,
    }
}

/// `a OP b` on values already computed, or the message the program stops
/// with.
fn xapply(op: &str, a: (XT, Option<i64>), b: (XT, Option<i64>), va: i128, vb: i128, line: usize) -> Result<i128, String> {
    let shift = matches!(op, "<<" | ">>");
    let t = xop_ty(shift, a, b);
    let (x, y) = (xwrap(va, t), xwrap(vb, t));
    Ok(match op {
        "+" => xwrap(x + y, t),
        "-" => xwrap(x - y, t),
        // Two U64 values multiply past i128's range, and a debug build
        // stops on that; the product mod 2^128 has the same low 64 bits.
        "*" => xwrap(x.wrapping_mul(y), t),
        "&" => xwrap(x & y, t),
        "|" => xwrap(x | y, t),
        "^" => xwrap(x ^ y, t),
        "/" | "%" => {
            if y == 0 {
                return Err(format!("Y: line {line}: division by zero\n"));
            }
            if t.signed && x == t.lo() && y == -1 {
                return Err(format!("Y: line {line}: {} {op} -1 does not fit in {} bits\n", t.lo(), t.bits));
            }
            // Rust's `/` and `%` on integers truncate toward 0.
            if op == "/" { x / y } else { x % y }
        }
        "<<" | ">>" => {
            let amount = y.rem_euclid(1i128 << t.bits);
            if amount >= t.bits as i128 {
                // Named as written: `vb` read as an I64.
                return Err(format!(
                    "Y: line {line}: shift amount {} is outside 0 to {}\n",
                    xwrap(vb, XI64),
                    t.bits - 1
                ));
            }
            if op == "<<" {
                xwrap(x.rem_euclid(1i128 << t.bits) << amount, t)
            } else {
                x >> amount
            }
        }
        _ => unreachable!("{op}"),
    })
}

fn xeval(e: &XE, tys: &[XT], vals: &[i128], line: usize) -> Result<i128, String> {
    Ok(match e {
        XE::Lit(v) => *v as i128,
        XE::Neg(x) => xwrap(-xeval(x, tys, vals, line)?, xty(x, tys)),
        XE::Var(i) => vals[*i],
        XE::Bin(op, a, b) => {
            let va = xeval(a, tys, vals, line)?;
            let vb = xeval(b, tys, vals, line)?;
            xapply(op, xoperand(a, tys), xoperand(b, tys), va, vb, line)?
        }
        XE::Cast(x, t) => xwrap(xeval(x, tys, vals, line)?, *t),
    })
}

fn xcond(c: &XC, tys: &[XT], vals: &[i128], line: usize) -> Result<bool, String> {
    Ok(match c {
        XC::Cmp(op, a, b) => {
            let va = xeval(a, tys, vals, line)?;
            let vb = xeval(b, tys, vals, line)?;
            let t = xop_ty(false, xoperand(a, tys), xoperand(b, tys));
            let (x, y) = (xwrap(va, t), xwrap(vb, t));
            match *op {
                "<" => x < y,
                "<=" => x <= y,
                ">" => x > y,
                ">=" => x >= y,
                "==" => x == y,
                _ => x != y,
            }
        }
        XC::And(a, b) => xcond(a, tys, vals, line)? && xcond(b, tys, vals, line)?,
        XC::Or(a, b) => xcond(a, tys, vals, line)? || xcond(b, tys, vals, line)?,
    })
}

/// How many statements `body` writes, those inside included.
fn count_xs(body: &[XS]) -> usize {
    body.iter()
        .map(|s| match s {
            XS::If(_, a, b) => 1 + count_xs(a) + count_xs(b),
            XS::While(_, _, b) => 1 + count_xs(b),
            _ => 1,
        })
        .sum()
}

/// Runs `body`, whose first statement is number `at` in the order
/// `xb_render` writes them (`lines` holds each one's line). `Ok(true)` when
/// a `break` left the loop; `Err` with the message a stop prints.
fn run_xs(body: &[XS], p: &XProg, lines: &[usize], at: &mut usize, vals: &mut Vec<i128>, out: &mut String) -> Result<bool, String> {
    let tys = &p.tys;
    let mut k = 0;
    while k < body.len() {
        let s = &body[k];
        k += 1;
        let line = lines[*at];
        *at += 1;
        match s {
            XS::Set(i, e) => vals[*i] = xwrap(xeval(e, tys, vals, line)?, tys[*i]),
            XS::Op(i, op, e) => {
                let v = xeval(e, tys, vals, line)?;
                let r = xapply(op, (tys[*i], None), xoperand(e, tys), vals[*i], v, line)?;
                vals[*i] = xwrap(r, tys[*i]);
            }
            XS::Print(e) => {
                let v = xeval(e, tys, vals, line)?;
                write!(out, "{}", xwrap(v, XI64)).unwrap();
            }
            XS::Newline => out.push('\n'),
            XS::If(c, a, b) => {
                let take = xcond(c, tys, vals, line)?;
                let (start_a, start_b) = (*at, *at + count_xs(a));
                let after = start_b + count_xs(b);
                let broke = if take {
                    *at = start_a;
                    run_xs(a, p, lines, at, vals, out)?
                } else {
                    *at = start_b;
                    run_xs(b, p, lines, at, vals, out)?
                };
                *at = after;
                if broke {
                    return Ok(true);
                }
            }
            XS::While(i, limit, b) => {
                vals[*i] = 0;
                let start = *at;
                let after = start + count_xs(b);
                while vals[*i] < *limit as i128 {
                    vals[*i] += 1;
                    *at = start;
                    if run_xs(b, p, lines, at, vals, out)? {
                        break;
                    }
                }
                *at = after;
            }
            XS::Break(c) => {
                if xcond(c, tys, vals, line)? {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// What the program prints, its stop message included, and whether it
/// stops.
fn xb_run(p: &XProg) -> (String, bool) {
    let (_, lines) = xb_render(p, false);
    let mut vals = vec![0i128; p.tys.len()];
    let mut out = String::new();
    match run_xs(&p.body, p, &lines, &mut 0, &mut vals, &mut out) {
        Ok(_) => (out, false),
        Err(stop) => {
            out.push_str(&stop);
            (out, true)
        }
    }
}

// ------------------------------------------------ rendering

fn xe(e: &XE) -> String {
    match e {
        XE::Lit(v) => v.to_string(),
        XE::Neg(x) => format!("(-{})", xe(x)),
        XE::Var(i) => format!("v{i}"),
        XE::Bin(op, a, b) => format!("({} {op} {})", xe(a), xe(b)),
        XE::Cast(x, t) => format!("({} as {})", xe(x), t.name()),
    }
}

fn xc(c: &XC) -> String {
    match c {
        XC::Cmp(op, a, b) => format!("({} {op} {})", xe(a), xe(b)),
        XC::And(a, b) => format!("({} && {})", xc(a), xc(b)),
        XC::Or(a, b) => format!("({} || {})", xc(a), xc(b)),
    }
}

fn xs(s: &XS, p: &XProg, ind: usize, out: &mut String, lines: &mut Vec<usize>) {
    let pad = "    ".repeat(ind);
    lines.push(nlines(out) + 1);
    match s {
        XS::Set(i, e) => writeln!(out, "{pad}v{i} = {};", xe(e)).unwrap(),
        XS::Op(i, op, e) => writeln!(out, "{pad}v{i} {op}= {};", xe(e)).unwrap(),
        XS::Print(e) => {
            // `print_int` takes no `U64` (one of 2^63 or more would print
            // negative); the program says how it is read.
            if xty(e, &p.tys) == XU64 {
                writeln!(out, "{pad}print_int(({} as I64));", xe(e)).unwrap()
            } else {
                writeln!(out, "{pad}print_int({});", xe(e)).unwrap()
            }
        }
        XS::Newline => writeln!(out, "{pad}println(\"\");").unwrap(),
        XS::If(c, a, b) => {
            writeln!(out, "{pad}if {} {{", xc(c)).unwrap();
            for s in a {
                xs(s, p, ind + 1, out, lines);
            }
            if !b.is_empty() {
                writeln!(out, "{pad}}} else {{").unwrap();
                for s in b {
                    xs(s, p, ind + 1, out, lines);
                }
            }
            writeln!(out, "{pad}}}").unwrap();
        }
        XS::While(i, limit, b) => {
            // The counter's own lines carry no check.
            writeln!(out, "{pad}v{i} = 0;\n{pad}@invariant(true)\n{pad}while v{i} < {limit} {{\n{pad}    v{i} = v{i} + 1;").unwrap();
            for s in b {
                xs(s, p, ind + 1, out, lines);
            }
            writeln!(out, "{pad}}}").unwrap();
        }
        XS::Break(c) => writeln!(out, "{pad}if {} {{\n{pad}    break;\n{pad}}}", xc(c)).unwrap(),
    }
}

/// The program as a host `main` (`kernel == false`) or as a kernel `k`,
/// line for line alike, and each statement's line in the order written.
fn xb_render(p: &XProg, kernel: bool) -> (String, Vec<usize>) {
    let mut out = String::new();
    let mut lines = Vec::new();
    writeln!(out, "{}", if kernel { "kernel k() {" } else { "fn main() -> I32 {" }).unwrap();
    // Every variable is declared first, at 0, so a loop counter or a value
    // set in one branch is in scope everywhere after.
    for (i, t) in p.tys.iter().enumerate() {
        writeln!(out, "    let mut v{i}: {} = 0;", t.name()).unwrap();
    }
    for s in &p.body {
        xs(s, p, 1, &mut out, &mut lines);
    }
    if !kernel {
        writeln!(out, "    return 0;").unwrap();
    }
    writeln!(out, "}}").unwrap();
    (out, lines)
}

// ------------------------------------------------ generating

const XEDGE: &[i64] = &[
    0, 1, 2, 3, 5, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256, 32767, 32768, 65535, 65536, 2147483647,
    2147483648, 4294967295, 4294967296, 9223372036854775807,
];
const XOPS: &[&str] = &["+", "-", "*", "&", "|", "^", "/", "%", "<<", ">>", "+", "-", "*"];
const XCMPS: &[&str] = &["<", "<=", ">", ">=", "==", "!="];

struct XG {
    rng: Rng,
    tys: Vec<XT>,
    /// Variables a statement may read and set (not loop counters).
    free: Vec<usize>,
    loops: usize,
    in_loop: bool,
    wide: bool,
}

impl XG {
    fn ty(&mut self) -> XT {
        if self.wide {
            self.rng.pick(&[XI32, XI32, XI64, XU32, XU64])
        } else {
            self.rng.pick(&[XI32, XI64, XU32, XU64, XI8, XI16, XU8, XU16])
        }
    }

    fn lit(&mut self) -> XE {
        let v = if self.rng.pct(50) { self.rng.range(0, 20) } else { self.rng.pick(XEDGE) };
        if self.rng.pct(25) && v > 0 { XE::Neg(Box::new(XE::Lit(v))) } else { XE::Lit(v) }
    }

    fn var(&mut self) -> XE {
        XE::Var(self.rng.pick(&self.free.clone()))
    }

    fn has_var(e: &XE) -> bool {
        match e {
            XE::Lit(_) => false,
            XE::Var(_) => true,
            XE::Neg(x) | XE::Cast(x, _) => Self::has_var(x),
            XE::Bin(_, a, b) => Self::has_var(a) || Self::has_var(b),
        }
    }

    fn expr(&mut self, d: usize) -> XE {
        if d == 0 || self.rng.pct(25) {
            return if self.rng.pct(60) { self.var() } else { self.lit() };
        }
        match self.rng.below(100) {
            0..=9 => {
                let x = self.expr(d - 1);
                if !Self::has_var(&x) {
                    return self.var();
                }
                let t = self.rng.pick(&[XI32, XI64, XU32, XU64]);
                XE::Cast(Box::new(x), t)
            }
            10..=14 => {
                let x = self.var();
                XE::Neg(Box::new(x))
            }
            _ => {
                let op = self.rng.pick(XOPS);
                let a = self.expr(d - 1);
                let b = match op {
                    "/" | "%" => {
                        if self.rng.pct(70) {
                            XE::Lit(self.rng.pick(&[1, 2, 3, 5, 7, 16, 256, 65536, 4294967296]))
                        } else if self.rng.pct(25) {
                            XE::Neg(Box::new(XE::Lit(1)))
                        } else if self.rng.pct(50) {
                            XE::Bin("|", Box::new(self.expr(d - 1)), Box::new(XE::Lit(1)))
                        } else {
                            self.expr(d - 1)
                        }
                    }
                    "<<" | ">>" => {
                        if self.rng.pct(70) {
                            XE::Lit(self.rng.range(0, 31))
                        } else if self.rng.pct(50) {
                            XE::Bin("&", Box::new(self.expr(d - 1)), Box::new(XE::Lit(self.rng.pick(&[7, 15, 31, 63]))))
                        } else {
                            self.expr(d - 1)
                        }
                    }
                    _ => self.expr(d - 1),
                };
                // Two literals alone are not an operation on a value.
                if !Self::has_var(&a) && !Self::has_var(&b) {
                    return XE::Bin(op, Box::new(self.var()), Box::new(b));
                }
                XE::Bin(op, Box::new(a), Box::new(b))
            }
        }
    }

    fn cond(&mut self, d: usize) -> XC {
        if d > 0 && self.rng.pct(25) {
            let (a, b) = (self.cond(d - 1), self.cond(d - 1));
            return if self.rng.pct(50) { XC::And(Box::new(a), Box::new(b)) } else { XC::Or(Box::new(a), Box::new(b)) };
        }
        let op = self.rng.pick(XCMPS);
        let a = self.expr(2);
        let b = if self.rng.pct(50) { self.lit() } else { self.expr(2) };
        XC::Cmp(op, a, b)
    }

    fn block(&mut self, n: usize, depth: usize) -> Vec<XS> {
        let mut out = Vec::new();
        for _ in 0..n {
            out.extend(self.stmt(depth));
        }
        out
    }

    fn stmt(&mut self, depth: usize) -> Vec<XS> {
        let target = |g: &mut XG| g.rng.pick(&g.free.clone());
        match self.rng.below(100) {
            // The least value of a signed type, which `/ -1` and `% -1`
            // cannot divide (`(-9223372036854775807 - 1)` for an `I64`).
            0..=7 if !self.free.iter().all(|&i| !self.tys[i].signed) => {
                let signed: Vec<usize> = self.free.iter().copied().filter(|&i| self.tys[i].signed).collect();
                let i = self.rng.pick(&signed);
                let least = -(self.tys[i].lo());
                let e = if least > i64::MAX as i128 {
                    XE::Bin("-", Box::new(XE::Neg(Box::new(XE::Lit(i64::MAX)))), Box::new(XE::Lit(1)))
                } else {
                    XE::Neg(Box::new(XE::Lit(least as i64)))
                };
                vec![XS::Set(i, e)]
            }
            0..=19 => {
                let i = target(self);
                vec![XS::Set(i, self.expr(3))]
            }
            20..=34 => {
                let i = target(self);
                let op = self.rng.pick(&["+", "-", "*", "/", "+"]);
                let e = if op == "/" && self.rng.pct(70) {
                    XE::Lit(self.rng.pick(&[1, 2, 3, 7, 256, 65536]))
                } else if op == "/" && self.rng.pct(60) {
                    XE::Neg(Box::new(XE::Lit(1)))
                } else {
                    self.expr(2)
                };
                vec![XS::Op(i, op, e)]
            }
            35..=64 => vec![XS::Print(self.expr(3)), XS::Newline],
            65..=77 if depth < 2 => {
                let c = self.cond(1);
                let (na, nb) = (self.rng.range(1, 3) as usize, self.rng.range(0, 2) as usize);
                let a = self.block(na, depth + 1);
                let b = self.block(nb, depth + 1);
                vec![XS::If(c, a, b)]
            }
            78..=87 if depth < 2 && self.loops < 3 => {
                self.loops += 1;
                let i = self.tys.len();
                self.tys.push(XI32);
                let limit = self.rng.range(1, 4);
                let was = std::mem::replace(&mut self.in_loop, true);
                let n = self.rng.range(2, 4) as usize;
                let body = self.block(n, depth + 1);
                self.in_loop = was;
                vec![XS::While(i, limit, body)]
            }
            // The PTX backend refuses `break` by name (it keeps no stack of
            // loop exits), so only the programs it does not run have one.
            88..=92 if self.in_loop && !self.wide => vec![XS::Break(self.cond(1))],
            _ => vec![XS::Print(self.expr(2)), XS::Newline],
        }
    }
}

fn xb_generate(seed: u64) -> XProg {
    let wide = seed % 2 == 1;
    let mut g = XG { rng: Rng::new(seed ^ 0x5EED_0F_B0C5), tys: Vec::new(), free: Vec::new(), loops: 0, in_loop: false, wide };
    let n = g.rng.range(3, 6) as usize;
    let mut body = Vec::new();
    // Each value starts at a literal of any type, which `=` converts.
    for i in 0..n {
        let t = g.ty();
        g.tys.push(t);
        g.free.push(i);
        let e = g.lit();
        body.push(XS::Set(i, e));
    }
    let k = g.rng.range(6, 14) as usize;
    body.extend(g.block(k, 0));
    XProg { tys: g.tys, body, wide }
}

// ------------------------------------------------ running every backend

struct XOut {
    code: Option<i32>,
    out: String,
    err: String,
}

fn xrun(cmd: &mut Command, dir: &Path, tag: &str, secs: u64) -> XOut {
    let o = std::fs::File::create(dir.join(format!("{tag}.out"))).unwrap();
    let e = std::fs::File::create(dir.join(format!("{tag}.err"))).unwrap();
    let mut child = cmd.current_dir(dir).stdin(Stdio::null()).stdout(o).stderr(e).spawn().expect("start a process");
    let start = Instant::now();
    let code = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break st.code();
        }
        if start.elapsed() > Duration::from_secs(secs) {
            let _ = child.kill();
            let _ = child.wait();
            break Some(-999);
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    let read = |ext: &str| String::from_utf8_lossy(&std::fs::read(dir.join(format!("{tag}.{ext}"))).unwrap_or_default()).into_owned();
    XOut { code, out: read("out"), err: read("err") }
}

/// The GPU arm runs each kernel as one thread in a child process
/// (`common/one_thread_launch.rs`): exit 3 is a Y stop.
fn xb_launcher() -> Option<PathBuf> {
    one_thread_launch::launcher()
}

#[derive(Default)]
struct XTally {
    programs: usize,
    /// Programs every backend ran (no refusal).
    compared: usize,
    gpu_runs: usize,
    stopped: usize,
    stops: BTreeMap<String, usize>,
    /// (backend, what) for each program that differed from the oracle.
    diffs: Vec<(u64, String, String)>,
    refused: BTreeMap<String, usize>,
    refused_seeds: Vec<u64>,
}

/// What one backend did, against the oracle's text: `None` when the same.
fn xb_differs(expected: &str, stops: bool, got: &XOut, stop_code: i32) -> Option<String> {
    if got.code == Some(-999) {
        return Some("ran past its time limit".into());
    }
    let want = if stops { Some(stop_code) } else { Some(0) };
    if got.out == expected && got.code == want {
        return None;
    }
    let first = expected
        .lines()
        .zip(got.out.lines())
        .position(|(a, b)| a != b)
        .unwrap_or(expected.lines().count().min(got.out.lines().count()));
    let at = |s: &str| s.lines().nth(first).unwrap_or("<end>").to_string();
    Some(format!(
        "exit {:?} (expected {:?}); output line {}: expected `{}`, got `{}`{}",
        got.code,
        want,
        first + 1,
        at(expected),
        at(&got.out),
        if got.err.trim().is_empty() { String::new() } else { format!("; stderr `{}`", got.err.lines().last().unwrap_or("").trim()) }
    ))
}

fn xb_check(y: &Path, seed: u64, dir: &Path, gpu: Option<&Path>, tally: &Mutex<XTally>) {
    let p = xb_generate(seed);
    let (host, _) = xb_render(&p, false);
    std::fs::write(dir.join("x.ysu"), &host).unwrap();
    let (expected, stops) = xb_run(&p);
    let mut diffs: Vec<(String, String)> = Vec::new();
    let mut refused: Vec<String> = Vec::new();
    let y_cmd = |args: &[&str]| {
        let mut c = Command::new(y);
        c.args(args);
        c
    };
    let compile = xrun(&mut y_cmd(&["x.ysu", "-o", "x.bin"]), dir, "build", 120);
    if compile.code != Some(0) || !dir.join("x.bin").exists() {
        refused.push(format!("LLVM: {}", refusal(&format!("{}{}", compile.out, compile.err))));
    } else {
        let r = xrun(&mut Command::new(dir.join("x.bin")), dir, "native", 20);
        if let Some(d) = xb_differs(&expected, stops, &r, 1) {
            diffs.push(("native".into(), d));
        }
        let mut j = xrun(&mut y_cmd(&["x.ysu", "--jit"]), dir, "jit", 60);
        let marker = "Running main...\n";
        match j.out.find(marker) {
            Some(i) => {
                j.out = j.out[i + marker.len()..].to_string();
                if let Some(d) = xb_differs(&expected, stops, &j, 1) {
                    diffs.push(("jit".into(), d));
                }
            }
            None => diffs.push(("jit".into(), format!("did not run main: {}", refusal(&format!("{}{}", j.out, j.err))))),
        }
    }
    let rs = xrun(&mut y_cmd(&["x.ysu", "--emit-cpu", "-o", "x.rs"]), dir, "emit_cpu", 120);
    if rs.code != Some(0) || !dir.join("x.rs").exists() {
        refused.push(format!("--emit-cpu: {}", refusal(&format!("{}{}", rs.out, rs.err))));
    } else {
        let built = xrun(
            Command::new("rustc").args(["--edition", "2021", "-O", "-A", "warnings", "-o", "x_rs", "x.rs"]),
            dir,
            "rustc",
            120,
        );
        if built.code != Some(0) {
            let first = built.err.lines().find(|l| l.starts_with("error")).unwrap_or("").to_string();
            diffs.push(("emit-cpu".into(), format!("rustc refused the emitted Rust: {first}")));
        } else {
            let r = xrun(&mut Command::new(dir.join("x_rs")), dir, "emit_cpu_run", 20);
            if let Some(d) = xb_differs(&expected, stops, &r, 1) {
                diffs.push(("emit-cpu".into(), d));
            }
        }
    }
    let mut ran_gpu = false;
    if let (true, Some(launcher)) = (p.wide, gpu) {
        let (kernel, _) = xb_render(&p, true);
        std::fs::write(dir.join("k.ysu"), &kernel).unwrap();
        let c = xrun(&mut y_cmd(&["k.ysu", "--emit-ptx", "-o", "k.ptx"]), dir, "ptx_build", 120);
        if c.code != Some(0) || !dir.join("k.ptx").exists() {
            refused.push(format!("PTX: {}", refusal(&format!("{}{}", c.out, c.err))));
        } else {
            ran_gpu = true;
            let r = xrun(Command::new(launcher).arg("k.ptx").arg("k"), dir, "gpu", 30);
            if let Some(d) = xb_differs(&expected, stops, &r, 3) {
                diffs.push(("gpu".into(), d));
            }
        }
    }
    let mut t = tally.lock().unwrap();
    t.programs += 1;
    if ran_gpu {
        t.gpu_runs += 1;
    }
    for r in &refused {
        *t.refused.entry(r.clone()).or_insert(0) += 1;
        t.refused_seeds.push(seed);
    }
    if refused.is_empty() {
        t.compared += 1;
        if stops {
            t.stopped += 1;
            let last = expected.lines().last().unwrap_or("");
            *t.stops.entry(stop_kind(last)).or_insert(0) += 1;
        }
    }
    for (b, d) in &diffs {
        t.diffs.push((seed, b.clone(), d.clone()));
    }
    drop(t);
    if !diffs.is_empty() {
        if let Some(k) = std::env::var_os("XB_KEEP") {
            let to = PathBuf::from(k).join(format!("seed_{seed}"));
            std::fs::create_dir_all(&to).unwrap();
            for e in std::fs::read_dir(dir).unwrap().flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if name.ends_with(".ysu") || name.ends_with(".out") || name.ends_with(".err") || name.ends_with(".rs") {
                    let _ = std::fs::copy(e.path(), to.join(&name));
                }
            }
            std::fs::write(to.join("expected.txt"), &expected).unwrap();
            let lines: Vec<String> = diffs.iter().map(|(b, d)| format!("{b}: {d}")).collect();
            std::fs::write(to.join("verdict.txt"), lines.join("\n") + "\n").unwrap();
        }
    }
}

fn xb_fuzz(y: &Path, first: u64, count: u64, jobs: u64, gpu: Option<PathBuf>) -> XTally {
    let tally = Mutex::new(XTally::default());
    let next = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..jobs {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed) as u64;
                if i >= count {
                    break;
                }
                let seed = first + i;
                let dir = pinned::pinned_scratch(&format!("xb{seed}"), pinned::SM_PINNED);
                xb_check(y, seed, &dir, gpu.as_deref(), &tally);
                let _ = std::fs::remove_dir_all(&dir);
            });
        }
    });
    tally.into_inner().unwrap()
}

fn xb_report(t: &XTally) -> String {
    let mut s = String::new();
    writeln!(
        s,
        "programs {}, run by every backend {} ({} on the GPU too), {} of them stopped",
        t.programs, t.compared, t.gpu_runs, t.stopped
    )
    .unwrap();
    writeln!(s, "stops: {:?}", t.stops).unwrap();
    writeln!(s, "refused {} (seeds {:?}):", t.refused.values().sum::<usize>(), t.refused_seeds).unwrap();
    for (why, n) in &t.refused {
        writeln!(s, "  {n:5}  {why}").unwrap();
    }
    let mut by: BTreeMap<&str, usize> = BTreeMap::new();
    for (_, b, _) in &t.diffs {
        *by.entry(b.as_str()).or_insert(0) += 1;
    }
    writeln!(s, "differences from the oracle {} ({:?}):", t.diffs.len(), by).unwrap();
    for (seed, b, d) in &t.diffs {
        writeln!(s, "  seed {seed} {b}: {d}").unwrap();
    }
    s
}

#[test]
fn every_backend_prints_and_stops_alike() {
    if !verification::clang_host() {
        return;
    }
    if !verification::prerequisite_available(
        Command::new("rustc").arg("--version").output().is_ok_and(|o| o.status.success()),
        "rustc, which builds --emit-cpu's Rust",
    ) {
        return;
    }
    let gpu = xb_launcher();
    let have_gpu = verification::prerequisite_available(gpu.is_some(), "an NVIDIA GPU, which runs the PTX arm");
    let y = std::env::var_os("XB_Y").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_Y")));
    let t = xb_fuzz(&y, env_num("XB_SEED", 1), env_num("XB_N", 200), env_num("XB_JOBS", 4), gpu);
    let text = xb_report(&t);
    eprintln!("{text}");
    assert!(t.diffs.is_empty(), "{text}");
    assert!(t.refused.is_empty(), "{text}");
    // A run that compares nothing, or never stops, passes whatever the
    // backends do.
    assert!(t.compared == t.programs && t.compared >= 10, "{text}");
    if t.compared >= 40 {
        assert!(t.stopped * 10 >= t.compared, "fewer than one program in ten stopped:\n{text}");
        // A run of the default size or more stops in each way at least once:
        // a backend that never reaches one kind of stop is compared on none.
        if t.compared >= 200 {
            for kind in ["division by zero", "MIN / -1", "shift amount"] {
                assert!(t.stops.get(kind).is_some_and(|&n| n > 0), "no program stopped with `{kind}`:\n{text}");
            }
        }
        if have_gpu {
            assert!(t.gpu_runs * 3 >= t.compared, "fewer than a third ran on the GPU:\n{text}");
        }
    }
}

/// `XB_SEED=n cargo test --test proof_fuzz -- --ignored --nocapture
/// print_one_differential`: the host program of seed n, then what the
/// oracle prints.
#[test]
#[ignore]
fn print_one_differential() {
    let p = xb_generate(env_num("XB_SEED", 1));
    println!("{}", xb_render(&p, false).0);
    let (out, stops) = xb_run(&p);
    println!("--- the oracle ({}):\n{out}", if stops { "stops" } else { "ends" });
}
