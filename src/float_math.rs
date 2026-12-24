//! The float functions on `F32` and `F64` (manual 8.5): `sqrt`, `fma`,
//! `exp`, `log`, `sin`, `cos` and `pow`.
//!
//! Each result is the exact real result rounded once, to nearest with ties
//! to even, in the type of the call. That fixes every bit, so the CPU and the
//! GPU give the same ones. How:
//!
//! * `sqrt` and `fma` are one instruction on each backend, which IEEE 754
//!   requires to round correctly (`sqrtsd` / `vfmadd`, or the C library's
//!   `fma` on a CPU without one; PTX `sqrt.rn` and `fma.rn`);
//! * the others are Y functions, `stdlib/math.ysu`, that compute on the bits
//!   of the operands with integer arithmetic only ([`closure`]). No float
//!   instruction runs, so no rounding mode, flush-to-zero flag, contraction
//!   or math library can change a result.
//!
//! A call computes in the type its arguments share. An `Interval` argument
//! makes it the interval function of that name instead (`crate::interval`),
//! and a program's own function of the name is called before either.
//!
//! `print_f64` and `print_f32` (manual 8.6) print the shortest decimal text
//! that reads back as the same number, the one Rust's `{}` prints. The
//! library writes it with exact integer arithmetic, so it is the same on
//! every backend; `--emit-cpu` prints Rust, which has it already.
use crate::ast::{BinaryOp, Expr, FuncDecl, Item, UnaryOp};
use crate::reproducible::{is_float_literal, Fw};

/// Behind a backend's refusal of the older F32 square roots, which have no
/// lowering there.
pub fn old_name_hint(name: &str) -> &'static str {
    match name {
        "sqrtf" | "math_sqrt" => " For a square root write `sqrt(x)`, which takes an F32 or an F64.",
        _ => "",
    }
}

/// How many arguments the float function `name` takes; `None` if there is no
/// such function.
pub fn arity(name: &str) -> Option<usize> {
    Some(match name {
        "sqrt" | "exp" | "log" | "sin" | "cos" => 1,
        "pow" => 2,
        "fma" => 3,
        _ => return None,
    })
}

/// Whether `name` is computed by the library in `stdlib/math.ysu`, not by
/// one instruction.
pub fn in_library(name: &str) -> bool {
    matches!(name, "exp" | "log" | "sin" | "cos" | "pow")
}

/// The library's own built-in: the program stops because 320 bits after the
/// point did not decide how to round a result (no argument is known that
/// does this). Only `stdlib/math.ysu` may call it.
pub const UNDECIDED: &str = "__y_math_undecided";
/// What the stop prints, on every backend.
pub const UNDECIDED_MESSAGE: &str =
    "Y: exp, log, sin, cos or pow could not decide how to round a result; please report the program\n";

/// The library's other built-in: prints the characters in its argument, a
/// `[U64; TEXT_WORDS]` holding eight a word, the lowest byte first, up to the
/// first zero byte, and flushes. Only `stdlib/math.ysu` may call it.
pub const PUTS: &str = "__y_math_puts";
/// The longest text, of a negative F64 below 1e-307, has 327 characters.
pub const TEXT_WORDS: u64 = 48;

/// Ends the line of an `fma` the program asked for by name, after each
/// backend's comment sign. The read-back of `@reproducible` code takes an
/// `fma` only with it: one that an emitter made of a product and a sum would
/// drop a rounding the program wrote.
pub const FMA_MARK: &str = "[Y fma]";

/// Whether `name` is a built-in of the library's own, which only
/// `stdlib/math.ysu` may call.
pub fn is_library_builtin(name: &str) -> bool {
    matches!(name, UNDECIDED | PUTS)
}

/// What a call's rules need to know of one argument.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Arg {
    Float(Fw),
    /// A float literal, possibly negated: it takes the other arguments' type.
    Literal,
    /// An integer literal, possibly negated.
    IntLiteral(i64),
    /// Arithmetic on literals only.
    LiteralArithmetic,
    Interval,
    /// Its type is not known here (the checker does not type a buffer's
    /// element); the backend, which does, decides.
    Unknown,
    /// Any other type, by name.
    Other(String),
}

impl Arg {
    /// The argument a value of the type named `t` is.
    pub fn of_type_name(t: &str) -> Arg {
        match t {
            "F32" | "f32" => Arg::Float(Fw::F32),
            "F64" | "f64" => Arg::Float(Fw::F64),
            crate::interval::INTERVAL => Arg::Interval,
            _ => Arg::Other(format!("`{t}`")),
        }
    }

    fn is_literal(&self) -> bool {
        matches!(self, Arg::Literal | Arg::IntLiteral(_) | Arg::LiteralArithmetic)
    }
}

/// `e` as an argument, when it is made of literals only.
pub fn literal_arg(e: &Expr) -> Option<Arg> {
    fn only_literals(e: &Expr) -> bool {
        match e {
            Expr::IntLit(..) | Expr::FloatLit(..) => true,
            Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } => only_literals(operand),
            Expr::BinaryOp { left, right, .. } => only_literals(left) && only_literals(right),
            _ => false,
        }
    }
    fn integer(e: &Expr) -> Option<i64> {
        match e {
            Expr::IntLit(v, _) => Some(*v),
            Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } => integer(operand).map(|v| v.wrapping_neg()),
            _ => None,
        }
    }
    if is_float_literal(e) {
        return Some(Arg::Literal);
    }
    if let Some(v) = integer(e) {
        return Some(Arg::IntLiteral(v));
    }
    only_literals(e).then_some(Arg::LiteralArithmetic)
}

/// `e` as an argument: `-x` and arithmetic have their operands' type, a
/// literal beside a typed operand counting for nothing, and `leaf` types
/// everything else. A mixture of types is `Unknown`: the checker reports it,
/// and no backend guesses one.
pub fn arg_type(e: &Expr, leaf: &dyn Fn(&Expr) -> Arg) -> Arg {
    if let Some(l) = literal_arg(e) {
        return l;
    }
    match e {
        Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } => arg_type(operand, leaf),
        Expr::BinaryOp { op: BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div, left, right, .. } => {
            match (arg_type(left, leaf), arg_type(right, leaf)) {
                (Arg::Interval, _) | (_, Arg::Interval) => Arg::Interval,
                (l, r) if l == r || r.is_literal() => l,
                (l, r) if l.is_literal() => r,
                _ => Arg::Unknown,
            }
        }
        _ => leaf(e),
    }
}

/// What a call of a float function computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Meaning {
    /// The interval built-in of the same name.
    Interval,
    Float(Fw),
    /// Not known here: an argument's type is not.
    Open,
}

/// What a call of `name` with these arguments computes, or why it is
/// refused. It is the interval built-in when an argument is an `Interval`;
/// when no argument has a type (`sqrt(2.0)`), too, if there is one of the
/// name: that was the meaning before the float functions existed.
pub fn meaning(name: &str, args: &[Arg]) -> Result<Meaning, String> {
    let n = arity(name).unwrap_or(0);
    let interval = crate::interval::builtin_signature(name).is_some();
    if interval {
        // `pow` of an interval takes an integer second argument.
        let typed = |a: &Arg| matches!(a, Arg::Float(_) | Arg::Unknown);
        if args.contains(&Arg::Interval)
            || (args.len() == n
                && args[0].is_literal()
                && !args.iter().any(typed)
                && !args[1..].iter().any(|a| matches!(a, Arg::Literal | Arg::LiteralArithmetic)))
        {
            return Ok(Meaning::Interval);
        }
    }
    if args.len() != n {
        return Err(format!("`{name}` takes {n} argument{}, got {}", if n == 1 { "" } else { "s" }, args.len()));
    }
    let takes = if interval { ", an F64 or an Interval" } else { " or an F64" };
    let mut ty: Option<(usize, Fw)> = None;
    let mut open = false;
    for (i, a) in args.iter().enumerate() {
        let k = i + 1;
        match a {
            Arg::Float(t) => match ty {
                Some((j, first)) if first != *t => {
                    return Err(format!(
                        "the arguments of `{name}` have one type: argument {} is {} and argument {k} is {}; convert \
                         one with `as`",
                        j + 1,
                        first.name(),
                        t.name()
                    ));
                }
                Some(_) => {}
                None => ty = Some((i, *t)),
            },
            Arg::Literal => {}
            Arg::IntLiteral(v) => {
                return Err(format!("argument {k} of `{name}` is an integer literal; write `{v}.0`"));
            }
            Arg::LiteralArithmetic => {
                return Err(format!("argument {k} of `{name}` {LITERAL_ARITHMETIC}"));
            }
            Arg::Unknown => open = true,
            Arg::Interval => {
                return Err(format!("argument {k} of `{name}` must be an F32{takes}, got `Interval`"));
            }
            Arg::Other(t) => {
                return Err(format!(
                    "argument {k} of `{name}` must be an F32{takes}, got {t} (convert a number with `as`)"
                ));
            }
        }
    }
    match ty {
        // Mixed with an argument of unknown type, the type is still this one:
        // the backend checks the other against it.
        Some((_, t)) => Ok(Meaning::Float(t)),
        None if open => Ok(Meaning::Open),
        None => Err(format!(
            "`{name}` of literals only: bind one to a typed `let x: F64 = ...;` (or `F32`) first. A bare literal \
             has no type of its own"
        )),
    }
}

const LITERAL_ARITHMETIC: &str =
    "is arithmetic on literals, which have no type of their own; bind it to a typed `let` first (`let c: F64 = ...;`)";

/// The type `print_f32` or `print_f64` prints; `None` for any other name.
pub fn print_type(name: &str) -> Option<Fw> {
    match name {
        "print_f32" => Some(Fw::F32),
        "print_f64" => Some(Fw::F64),
        _ => None,
    }
}

/// Why `print_f32` or `print_f64` does not print these arguments; `None` when
/// it does. An argument of unknown type passes the checker; the backend, which
/// knows it, asks again. A literal takes the type the call prints.
pub fn print_refusal(name: &str, args: &[Arg]) -> Option<String> {
    let t = print_type(name)?;
    let (other, prints_other) = if t == Fw::F32 { (Fw::F64, "print_f64") } else { (Fw::F32, "print_f32") };
    let (own, other) = (t.name(), other.name());
    let [a] = args else {
        return Some(format!("`{name}` takes one {own}, got {} arguments", args.len()));
    };
    Some(match a {
        Arg::Float(g) if *g == t => return None,
        Arg::Literal | Arg::Unknown => return None,
        Arg::Float(_) => format!("`{name}` takes an {own}, got an {other}; use `{prints_other}`"),
        Arg::IntLiteral(v) => format!("the argument of `{name}` is an integer literal; write `{v}.0`"),
        Arg::LiteralArithmetic => format!("the argument of `{name}` {LITERAL_ARITHMETIC}"),
        Arg::Interval => {
            format!("`{name}` takes an {own}, got an `Interval`; print its ends, `lo(x)` and `hi(x)`, which are F64")
        }
        Arg::Other(what) => format!("`{name}` takes an {own}, got {what} (convert a number with `as {own}`)"),
    })
}

/// The library's name for `name` in type `t`: `__y_exp_f64`.
pub fn symbol(name: &str, t: Fw) -> String {
    format!("__y_{name}_{}", if t == Fw::F32 { "f32" } else { "f64" })
}

const SOURCE: &str = include_str!("stdlib/math.ysu");

/// Added to every line of the library's source. The checker keeps what it
/// proved about an index by line and column, and the program's own lines
/// must never be read as the library's.
const LINE_SHIFT: usize = 1 << 24;

/// What the checker found about an index: safe, or the array's length.
type IndexFacts = (Vec<(usize, usize)>, Vec<((usize, usize), usize)>);

struct Library {
    /// In the order of the source, in which a function follows those it calls.
    functions: Vec<FuncDecl>,
    index_facts: IndexFacts,
}

/// The library, parsed and checked once. It is checked as a program is, on
/// a thread of its own: the checker keeps its facts per thread, and those of
/// the program being compiled must survive.
fn library() -> Result<&'static Library, String> {
    static LIBRARY: std::sync::OnceLock<Result<Library, String>> = std::sync::OnceLock::new();
    LIBRARY
        .get_or_init(|| {
            std::thread::Builder::new()
                .stack_size(64 << 20)
                .spawn(load)
                .map_err(|e| e.to_string())
                .and_then(|t| t.join().unwrap_or_else(|_| Err("the checker panicked".into())))
                .map_err(|e| format!("the compiler's own math library (stdlib/math.ysu) is not valid: {e}"))
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn load() -> Result<Library, String> {
    let mut tokens = crate::lexer::Lexer::new(SOURCE).tokenize();
    for t in &mut tokens {
        t.line += LINE_SHIFT;
    }
    let program = crate::parser::Parser::new(tokens).parse_program()?;
    let mut checker = crate::type_checker::TypeChecker::new();
    checker.math_library = true;
    checker.check_program(&program);
    if !checker.errors.is_empty() {
        return Err(checker.errors.join("; "));
    }
    let refused = crate::reproducible::check(&program);
    if !refused.is_empty() {
        return Err(refused.join("; "));
    }
    let mut functions: Vec<FuncDecl> = Vec::new();
    for item in program.items {
        match item {
            Item::Func(f) if f.reproducible.is_some() && f.name.starts_with("__y_") => functions.push(f),
            Item::Func(f) => return Err(format!("`{}` is not @reproducible or does not start with `__y_`", f.name)),
            _ => return Err("an item that is not a function".into()),
        }
    }
    let index_facts = (
        crate::type_checker::SAFE_INDICES.with(|s| s.borrow().iter().copied().collect()),
        crate::type_checker::INDEX_ARRAY_SIZES.with(|s| s.borrow().iter().map(|(k, v)| (*k, *v)).collect()),
    );
    Ok(Library { functions, index_facts })
}

/// The library functions that calls of `used` reach, each after those it
/// calls. This thread's checker facts gain the ones of the library.
pub fn closure(used: &[String]) -> Result<Vec<FuncDecl>, String> {
    let lib = library()?;
    let mut wanted: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut todo: Vec<String> = used.to_vec();
    while let Some(name) = todo.pop() {
        if !wanted.insert(name.clone()) {
            continue;
        }
        let f = lib
            .functions
            .iter()
            .find(|f| f.name == name)
            .ok_or_else(|| format!("the compiler's math library has no function `{name}`"))?;
        crate::reproducible::calls_in_block(&f.body, &mut |c, _| {
            if c.starts_with("__y_") && !is_library_builtin(c) {
                todo.push(c.to_string());
            }
        });
    }
    let (safe, sizes) = &lib.index_facts;
    crate::type_checker::SAFE_INDICES.with(|s| s.borrow_mut().extend(safe.iter().copied()));
    crate::type_checker::INDEX_ARRAY_SIZES.with(|s| s.borrow_mut().extend(sizes.iter().copied()));
    Ok(lib.functions.iter().filter(|f| wanted.contains(&f.name)).cloned().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_computes_in_the_one_type_its_arguments_share() {
        let (f, d, l, u) = (Arg::Float(Fw::F32), Arg::Float(Fw::F64), Arg::Literal, Arg::Unknown);
        let int = Arg::Other("`I32`".into());
        for (name, args, want) in [
            ("sqrt", vec![f.clone()], Meaning::Float(Fw::F32)),
            ("pow", vec![d.clone(), l.clone()], Meaning::Float(Fw::F64)),
            ("pow", vec![l.clone(), d.clone()], Meaning::Float(Fw::F64)),
            ("fma", vec![l.clone(), f.clone(), l.clone()], Meaning::Float(Fw::F32)),
            ("exp", vec![u.clone()], Meaning::Open),
            ("fma", vec![u.clone(), d.clone(), l.clone()], Meaning::Float(Fw::F64)),
            // The interval functions, as they were.
            ("exp", vec![Arg::Interval], Meaning::Interval),
            ("sqrt", vec![l.clone()], Meaning::Interval),
            ("sqrt", vec![Arg::IntLiteral(2)], Meaning::Interval),
            ("pow", vec![Arg::Interval, int.clone()], Meaning::Interval),
            ("pow", vec![l.clone(), int.clone()], Meaning::Interval),
            ("pow", vec![Arg::Interval, u.clone()], Meaning::Interval),
        ] {
            assert_eq!(meaning(name, &args), Ok(want), "{name} {args:?}");
        }
        for (name, args, needle) in [
            ("pow", vec![l.clone(), l.clone()], "`pow` of literals only"),
            ("fma", vec![l.clone(), l.clone(), l.clone()], "`fma` of literals only"),
            ("pow", vec![d.clone(), f], "argument 1 is F64 and argument 2 is F32"),
            ("pow", vec![d.clone(), Arg::IntLiteral(3)], "argument 2 of `pow` is an integer literal; write `3.0`"),
            ("pow", vec![d.clone(), int.clone()], "must be an F32, an F64 or an Interval, got `I32`"),
            ("pow", vec![d.clone(), Arg::LiteralArithmetic], "argument 2 of `pow` is arithmetic on literals"),
            ("exp", vec![int], "must be an F32, an F64 or an Interval, got `I32`"),
            ("fma", vec![d.clone(), Arg::Interval, d.clone()], "must be an F32 or an F64, got `Interval`"),
            ("exp", vec![], "`exp` takes 1 argument, got 0"),
            ("pow", vec![d], "`pow` takes 2 arguments, got 1"),
        ] {
            let e = meaning(name, &args).unwrap_err();
            assert!(e.contains(needle), "{name}: {e}");
        }
    }
}
