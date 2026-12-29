//! `const N: I32 = 4;` outside a function (2026-12-29).
//!
//! The parser read it and the checker knew its type, and no backend had a
//! value for it: a function that used one ended in clang's "use of undefined
//! value `%N`", and kernels and circuits refused the name.
//!
//! Before anything else reads the program, each function, method and kernel
//! that names a constant gets it as its first statement, `let N: I32 = 4;`.
//! Every backend, the prover and the checker then treat it as what it is, a
//! variable with a known value and a declared type. A parameter or a variable
//! of the same name hides it, as it hides any outer name. `@reproducible`
//! code reads locals and parameters only, and still refuses a constant by name
//! (`reproducible.rs`).

use crate::ast::*;
use crate::generics::visit_block_exprs;
use std::collections::{BTreeMap, HashSet};

type Constants = BTreeMap<String, ConstDecl>;

/// Whether `prog` declares a constant at any depth.
pub fn has_constants(prog: &Program) -> bool {
    fn any(items: &[Item]) -> bool {
        items.iter().any(|i| match i {
            Item::Const(_) => true,
            Item::Module(m) => any(&m.items),
            _ => false,
        })
    }
    any(&prog.items)
}

/// Gives each body the constants it names. The declarations stay: a
/// `@static_assert` reads them.
pub fn expand(prog: &mut Program) -> Result<(), Vec<String>> {
    if !has_constants(prog) {
        return Ok(());
    }
    let mut errors = Vec::new();
    expand_items(&mut prog.items, &Constants::new(), &mut errors);
    if errors.is_empty() { Ok(()) } else { Err(errors) }
}

fn expand_items(items: &mut [Item], outer: &Constants, errors: &mut Vec<String>) {
    let mut known = outer.clone();
    for i in items.iter() {
        if let Item::Const(c) = i {
            known.insert(c.name.clone(), c.clone());
        }
    }
    for i in items {
        match i {
            Item::Func(f) if f.reproducible.is_none() => expand_body(&mut f.body, &f.params, &known, errors),
            Item::Kernel(k) if k.reproducible.is_none() => expand_body(&mut k.body, &k.params, &known, errors),
            Item::Impl(b) => {
                for m in &mut b.methods {
                    expand_body(&mut m.body, &m.params, &known, errors);
                }
            }
            Item::Module(m) => expand_items(&mut m.items, &known, errors),
            _ => {}
        }
    }
}

fn expand_body(body: &mut Block, params: &[Param], known: &Constants, errors: &mut Vec<String>) {
    let visible = |n: &String| known.contains_key(n) && !params.iter().any(|p| p.name == *n);
    let mut used: Vec<String> = Vec::new();
    let mut note = |e: &Expr| {
        if let Expr::Ident(n, _) = e {
            if visible(n) && !used.contains(n) {
                used.push(n.clone());
            }
        }
    };
    visit_block_exprs(body, &mut |e| note(e));
    let mut declared: HashSet<String> = HashSet::new();
    let mut stores: Vec<(String, usize)> = Vec::new();
    for_each_stmt_in(&body.stmts, &mut |s| match s {
        Stmt::Let { name, bounds, .. } => {
            declared.insert(name.clone());
            if let Some(b) = bounds {
                for e in [&b.min, &b.max] {
                    visit(e, &mut note);
                }
            }
        }
        Stmt::For { loop_var, .. } => {
            declared.insert(loop_var.clone());
        }
        Stmt::Match { arms, .. } => {
            for a in arms {
                match &a.pattern {
                    MatchPattern::Ident(n, _) => {
                        declared.insert(n.clone());
                    }
                    MatchPattern::EnumVariant { bindings, .. } => declared.extend(bindings.iter().cloned()),
                    MatchPattern::Literal(_) | MatchPattern::Wildcard(_) => {}
                }
            }
        }
        Stmt::Assign { target, span, .. } | Stmt::CompoundAssign { target, span, .. } => {
            stores.extend(root(target).map(|n| (n, span.line)));
        }
        _ => {}
    });
    visit_block_exprs(body, &mut |e| {
        if let Expr::UnaryOp { op: UnaryOp::Ref { mutable: true }, operand, span } = e {
            stores.extend(root(operand).map(|n| (n, span.line)));
        }
    });
    for (name, line) in stores {
        if visible(&name) && !declared.contains(&name) {
            errors.push(format!("Line {line}: `{name}` is a constant (line {}): it cannot be changed.", known[&name].span.line));
        }
    }
    let mut lets = Vec::new();
    for name in used {
        add(&name, known, &mut Vec::new(), &mut lets, errors);
    }
    body.stmts.splice(0..0, lets);
}

/// `let NAME: T = value;` onto `lets`, after the constants its value names.
fn add(name: &str, known: &Constants, open: &mut Vec<String>, lets: &mut Vec<Stmt>, errors: &mut Vec<String>) {
    if lets.iter().any(|s| matches!(s, Stmt::Let { name: n, .. } if n == name)) {
        return;
    }
    let c = &known[name];
    let mut refuse = |why: String| {
        let text = format!("Line {}: constant `{name}`: {why}.", c.span.line);
        if !errors.contains(&text) {
            errors.push(text);
        }
    };
    if open.iter().any(|n| n == name) {
        return refuse("its value needs the constant itself".into());
    }
    let mut needs = Vec::new();
    let mut other = false;
    visit(&c.value, &mut |e| match e {
        Expr::Ident(n, _) if known.contains_key(n) => needs.push(n.clone()),
        Expr::IntLit(..) | Expr::FloatLit(..) | Expr::BoolLit(..) | Expr::CharLit(..) | Expr::StringLit(..) => {}
        Expr::BinaryOp { .. } | Expr::Cast { .. } | Expr::UnaryOp { op: UnaryOp::Neg | UnaryOp::Not, .. } => {}
        _ => other = true,
    });
    if other {
        return refuse("a constant's value is made of literals, operators and other constants".into());
    }
    open.push(name.to_string());
    for n in needs {
        add(&n, known, open, lets, errors);
    }
    open.pop();
    lets.push(Stmt::Let {
        name: name.to_string(),
        ty: Some(c.ty.clone()),
        init: Some(c.value.clone()),
        cache_policy: None,
        zero_drift: None,
        bounds: None,
        vec_facts: None,
        span: c.span.clone(),
    });
}

/// The variable a place such as `N`, `N.f` or `N[i]` is in.
fn root(place: &Expr) -> Option<String> {
    match place {
        Expr::Ident(n, _) => Some(n.clone()),
        Expr::MemberAccess { base, .. } | Expr::Index { base, .. } => root(base),
        _ => None,
    }
}

/// `f` on `e` and every expression in it.
fn visit(e: &Expr, f: &mut dyn FnMut(&Expr)) {
    crate::generics::visit_expr(&mut e.clone(), &mut |e| f(e));
}
