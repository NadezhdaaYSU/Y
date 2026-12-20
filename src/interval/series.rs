//! `series(k, n, first, ratio)`: an infinite sum on intervals, written as
//! ordinary Y right after parsing, so every backend runs it as it runs any
//! other interval code (and every check that reads the program sees it).
//!
//! The sum is `a_0 + a_1 + a_2 + ...` with `a_0 = first` and
//! `a_{j+1} = a_j * ratio`, where `ratio` is an `Interval` expression in `k`,
//! the index `j` of the term it multiplies (`k` is bound only there). The
//! result holds the sum of the first `n` terms (worked out by interval
//! arithmetic) plus `[-B, B]`, a bound on all the rest: `q`, the high end of
//! `|ratio|` with `k = [n, +inf]`, bounds `|a_{j+1} / a_j|` for every
//! `j >= n` (an interval evaluation holds the ratio for every real `k >= n`,
//! integers included), so the rest is at most `|a_n| (1 + q + q^2 + ...)`
//! = `|a_n| / (1 - q)`. The result is NaI if `q >= 1` or `q` is NaN (a sum
//! whose ratio is not shown to stay below 1 from term `n` on). An `n` of 0
//! or less adds no term and bounds the whole sum (`k = [n, +inf]` then
//! covers every index from 0).
//!
//! `let s: Interval = series(k, n, first, ratio);` becomes, with `p` a prefix
//! no program can write (`series.<N>.`):
//!
//! ```text
//! let p.n: I32 = n;
//! let p.t: Interval = first;                 // a_j
//! let p.s: Interval = interval(0.0, 0.0);    // a_0 + ... + a_{j-1}
//! let p.j: I32 = 0;
//! let p.k: Interval = interval(0.0, 0.0);
//! @invariant(p.j >= 0)
//! while p.j < p.n {
//!     p.s = p.s + p.t;
//!     p.k = interval(p.j as F64, p.j as F64);
//!     p.t = p.t * ratio[k := p.k];
//!     p.j = p.j + 1;
//! }
//! p.k = interval(p.n as F64, hi(entire()));
//! let p.q: F64 = hi(abs(ratio[k := p.k]));
//! let p.b: F64 = -1.0;                       // interval(1.0, -1.0) is NaI
//! if p.q < 1.0 {                              // false for NaN too
//!     p.b = hi(abs(p.t) / (interval(1.0, 1.0) - interval(p.q, p.q)));
//! }
//! let s: Interval = p.s + interval(-p.b, p.b);
//! ```
//!
//! `x = series(...)` assigns the same way; `return series(...)` returns
//! the same value. Anywhere else (inside a larger
//! expression, or inside another `series`) it is refused by name. A program
//! that defines its own `series` function is left alone.
use crate::ast::{BinaryOp, Block, Expr, Item, Program, Span, Stmt, Type, UnaryOp};

/// Rewrites every `series(...)` of `prog`; `Err` names the first misuse.
pub fn desugar(prog: &mut Program) -> Result<(), String> {
    if defines_series(&prog.items) {
        return Ok(());
    }
    let mut next = 0usize;
    for item in &mut prog.items {
        item_blocks(item, &mut next)?;
    }
    let text = format!("{:?}", prog.items);
    if let Some(line) = call_line(&text) {
        return Err(format!(
            "Line {line}: series(...) must be the whole value of a `let`, an assignment to a \
             variable or a `return` (as in `let s: Interval = series(k, 20, first, ratio);`); \
             bind it with `let` first"
        ));
    }
    Ok(())
}

fn defines_series(items: &[Item]) -> bool {
    items.iter().any(|item| match item {
        Item::Func(f) => f.name == "series",
        Item::Module(m) => defines_series(&m.items),
        _ => false,
    })
}

/// The line of the first `series(...)` call in a piece of `Debug` text.
fn call_line(text: &str) -> Option<usize> {
    let key = "func: Ident(\"series\", Span { line: ";
    let at = text.find(key)? + key.len();
    text[at..].split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
}

fn item_blocks(item: &mut Item, next: &mut usize) -> Result<(), String> {
    match item {
        Item::Func(f) => block(&mut f.body, next),
        Item::Kernel(k) => block(&mut k.body, next),
        Item::Impl(i) => {
            for m in &mut i.methods {
                block(&mut m.body, next)?;
            }
            Ok(())
        }
        Item::Module(m) => {
            for item in &mut m.items {
                item_blocks(item, next)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn block(b: &mut Block, next: &mut usize) -> Result<(), String> {
    let mut out = Vec::with_capacity(b.stmts.len());
    for mut stmt in std::mem::take(&mut b.stmts) {
        nested(&mut stmt, next)?;
        match series_use(&stmt)? {
            Some(use_) => out.extend(expand(use_, next)?),
            None => out.push(stmt),
        }
    }
    b.stmts = out;
    Ok(())
}

/// The blocks inside a statement.
fn nested(stmt: &mut Stmt, next: &mut usize) -> Result<(), String> {
    match stmt {
        Stmt::For { body, .. } | Stmt::While { body, .. } => block(body, next),
        Stmt::If { then_block, else_block, .. } => {
            block(then_block, next)?;
            if let Some(e) = else_block {
                block(e, next)?;
            }
            Ok(())
        }
        Stmt::Chisel(b, _) | Stmt::SafeBlock(b, _) | Stmt::GhostBlock(b, _) => block(b, next),
        Stmt::ClockDomainBlock { body, .. } | Stmt::HintBlock { body, .. } => block(body, next),
        _ => Ok(()),
    }
}

/// Where a `series(...)` result goes.
enum Target {
    Let(String),
    Assign(String),
    Return,
}

struct Use {
    target: Target,
    index: String,
    n: Expr,
    first: Expr,
    ratio: Expr,
    span: Span,
}

fn series_call(e: &Expr) -> Option<(&[Expr], &Span)> {
    match e {
        Expr::Call { func, args, span } if matches!(&**func, Expr::Ident(n, _) if n == "series") => Some((args, span)),
        _ => None,
    }
}

fn series_use(stmt: &Stmt) -> Result<Option<Use>, String> {
    let (target, value) = match stmt {
        Stmt::Let { name, ty, init: Some(e), .. } => {
            if series_call(e).is_none() {
                return Ok(None);
            }
            match ty {
                None => {}
                Some(Type::Primitive(t, _)) | Some(Type::Ident(t, _)) if t == "Interval" => {}
                Some(_) => {
                    return Err(format!(
                        "Line {}: series(...) gives an Interval; `let {name}` declares another type",
                        e.span().line
                    ))
                }
            }
            (Target::Let(name.clone()), e)
        }
        Stmt::Assign { target: Expr::Ident(name, _), value, .. } => (Target::Assign(name.clone()), value),
        Stmt::Return(Some(e), _) => (Target::Return, e),
        _ => return Ok(None),
    };
    let Some((args, span)) = series_call(value) else { return Ok(None) };
    let line = span.line;
    if args.len() != 4 {
        return Err(format!(
            "Line {line}: series takes 4 arguments, not {}: series(k, n, first, ratio), where `k` \
             names the index, `n` (an I32) the number of terms added before the rest is bounded, \
             `first` the first term and `ratio` the next term over this one",
            args.len()
        ));
    }
    let Expr::Ident(index, _) = &args[0] else {
        return Err(format!(
            "Line {line}: series's first argument names the index, as in \
             series(k, 20, x, x / (k + 1)); this one is not a name"
        ));
    };
    if args[1..].iter().any(|a| call_line(&format!("{a:?}")).is_some()) {
        return Err(format!(
            "Line {line}: series(...) inside series(...) is not supported; bind the inner one \
             with `let` first"
        ));
    }
    Ok(Some(Use {
        target,
        index: index.clone(),
        n: args[1].clone(),
        first: args[2].clone(),
        ratio: args[3].clone(),
        span: span.clone(),
    }))
}

/// `e` with every use of the variable `from` named `to`. A block inside the
/// ratio (it could declare its own `from`) is refused.
fn rename(e: &mut Expr, from: &str, to: &str, line: usize) -> Result<(), String> {
    match e {
        Expr::Ident(n, _) => {
            if n == from {
                *n = to.to_string();
            }
            Ok(())
        }
        Expr::IntLit(..)
        | Expr::FloatLit(..)
        | Expr::StringLit(..)
        | Expr::CharLit(..)
        | Expr::BoolLit(..)
        | Expr::SelfLit(_)
        | Expr::ZeroInit(_)
        | Expr::Path { .. } => Ok(()),
        // A call's name is a function, not the index.
        Expr::Call { args, .. } | Expr::GenericCall { args, .. } => {
            args.iter_mut().try_for_each(|a| rename(a, from, to, line))
        }
        Expr::Index { base, index, .. } => {
            rename(base, from, to, line)?;
            rename(index, from, to, line)
        }
        Expr::MemberAccess { base, .. } => rename(base, from, to, line),
        Expr::BinaryOp { left, right, .. } => {
            rename(left, from, to, line)?;
            rename(right, from, to, line)
        }
        Expr::UnaryOp { operand, .. } => rename(operand, from, to, line),
        Expr::StructLit { fields, .. } => fields.iter_mut().try_for_each(|(_, v)| rename(v, from, to, line)),
        Expr::Cast { expr, .. } => rename(expr, from, to, line),
        Expr::BlockExpr(..) => Err(format!(
            "Line {line}: a series ratio cannot hold a block; write it as one expression in the index"
        )),
    }
}

fn expand(u: Use, next: &mut usize) -> Result<Vec<Stmt>, String> {
    let s = u.span.clone();
    let line = s.line;
    let p = format!("series.{}.", *next);
    *next += 1;
    let name = |v: &str| format!("{p}{v}");
    let id = |v: &str| Expr::Ident(name(v), s.clone());
    // As the parser writes them: `I32` and `F64` are primitive types,
    // `Interval` a named one.
    let ty = |t: &str| {
        Some(if t == "Interval" { Type::Ident(t.to_string(), s.clone()) } else { Type::Primitive(t.to_string(), s.clone()) })
    };
    let int = |v: i64| Expr::IntLit(v, s.clone());
    let real = |v: f64, text: &str| {
        // A literal as the parser gives it: exact, so `Equal`.
        debug_assert!(text.parse::<f64>().unwrap() == v);
        Expr::FloatLit(v, s.clone(), Some(std::cmp::Ordering::Equal))
    };
    let call = |f: &str, args: Vec<Expr>| Expr::Call { func: Box::new(Expr::Ident(f.into(), s.clone())), args, span: s.clone() };
    let bin = |l: Expr, op: BinaryOp, r: Expr| Expr::BinaryOp { left: Box::new(l), op, right: Box::new(r), span: s.clone() };
    let as_f64 = |e: Expr| Expr::Cast { expr: Box::new(e), ty: Type::Primitive("F64".into(), s.clone()), span: s.clone() };
    let let_ = |n: String, t: &str, e: Expr| Stmt::Let {
        name: n,
        ty: ty(t),
        init: Some(e),
        cache_policy: None,
        zero_drift: None,
        bounds: None,
        vec_facts: None,
        span: s.clone(),
    };
    let assign = |n: String, e: Expr| Stmt::Assign { target: Expr::Ident(n, s.clone()), value: e, span: s.clone() };
    let point = |e: Expr| call("interval", vec![e.clone(), e]);
    let zero_iv = || call("interval", vec![real(0.0, "0.0"), real(0.0, "0.0")]);
    let mut ratio = u.ratio;
    rename(&mut ratio, &u.index, &name("k"), line)?;

    let mut out = vec![
        let_(name("n"), "I32", u.n),
        let_(name("t"), "Interval", u.first),
        let_(name("s"), "Interval", zero_iv()),
        let_(name("j"), "I32", int(0)),
        let_(name("k"), "Interval", zero_iv()),
    ];
    let body = Block {
        stmts: vec![
            assign(name("s"), bin(id("s"), BinaryOp::Add, id("t"))),
            assign(name("k"), point(as_f64(id("j")))),
            assign(name("t"), bin(id("t"), BinaryOp::Mul, ratio.clone())),
            assign(name("j"), bin(id("j"), BinaryOp::Add, int(1))),
        ],
        span: s.clone(),
    };
    out.push(Stmt::While {
        condition: Box::new(bin(id("j"), BinaryOp::Lt, id("n"))),
        body,
        invariant: Some(Box::new(bin(id("j"), BinaryOp::Ge, int(0)))),
        max_iterations: None,
        is_uniform_branch: false,
        span: s.clone(),
    });
    out.push(assign(name("k"), call("interval", vec![as_f64(id("n")), call("hi", vec![call("entire", vec![])])])));
    out.push(let_(name("q"), "F64", call("hi", vec![call("abs", vec![ratio])])));
    // b: -1 (which makes `interval(-b, b)` NaI) unless q < 1, a test that
    // is false for NaN as well.
    let minus_one = Expr::UnaryOp { op: UnaryOp::Neg, operand: Box::new(real(1.0, "1.0")), span: s.clone() };
    out.push(let_(name("b"), "F64", minus_one));
    let one_minus_q =
        bin(call("interval", vec![real(1.0, "1.0"), real(1.0, "1.0")]), BinaryOp::Sub, point(id("q")));
    let bound = call("hi", vec![bin(call("abs", vec![id("t")]), BinaryOp::Div, one_minus_q)]);
    out.push(Stmt::If {
        condition: Box::new(bin(id("q"), BinaryOp::Lt, real(1.0, "1.0"))),
        then_block: Block { stmts: vec![assign(name("b"), bound)], span: s.clone() },
        else_block: None,
        is_uniform_branch: false,
        span: s.clone(),
    });
    let neg_b = Expr::UnaryOp { op: UnaryOp::Neg, operand: Box::new(id("b")), span: s.clone() };
    let value = bin(id("s"), BinaryOp::Add, call("interval", vec![neg_b, id("b")]));
    match &u.target {
        Target::Let(n) => out.push(let_(n.clone(), "Interval", value)),
        Target::Assign(n) => out.push(assign(n.clone(), value)),
        Target::Return => out.push(Stmt::Return(Some(value), s.clone())),
    }
    Ok(out)
}
