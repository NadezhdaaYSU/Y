//! Generic functions by monomorphisation.
//!
//! `fn id<T>(x: T) -> T` is not compiled as it stands. Before any check or
//! backend sees the program, `monomorphize` writes one copy of the function
//! for each list of types it is called with (`id__I64`, `id__P`), with the
//! type parameters replaced in its parameters, its return type and its body,
//! renames each call to its copy, and takes the generic declaration out. So
//! the type checker, the invariant prover and every backend see ordinary
//! functions only, and each copy is checked on its own: a body that is wrong
//! for one type is refused for that type.
//!
//! A call's types come from its arguments, as the type checker types them
//! (`TypeChecker::check_generic_call`, run in a mode that only learns them),
//! or from the call itself, `id<I64>(5)`. A numeric literal argument whose
//! parameter is a bare type parameter binds nothing (it takes the type the
//! other arguments give), so `id(5)` is refused: the type it should have is
//! not written anywhere. A copy may call generic functions in turn; their
//! copies are made in the next round, until a round makes none.
//!
//! Refused by name: generic structs, enums and impl blocks, a generic method,
//! a generic function in a module, a type parameter that is never bound, a
//! call that binds one parameter to two types, and a chain of copies that
//! does not end (a function that calls itself with a bigger type).

use crate::ast::*;
use crate::type_checker::{SemanticType, TypeChecker};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Most rounds of copying: each round's copies may call generic functions
/// that the next round copies.
const MAX_ROUNDS: usize = 64;
/// Most copies in one program.
const MAX_COPIES: usize = 1024;
/// Deepest type a parameter may be bound to (`Vec<&Vec<...>>`, counted in
/// constructors), so that a function that calls itself with a bigger type
/// each time is refused rather than copied forever.
const MAX_DEPTH: usize = 12;

/// One call of a generic function, as the type checker saw it: the item it
/// is in (a function's name, or `Type_method`), the call's position, the
/// function, and the types its parameters are bound to.
#[derive(Debug, Clone, PartialEq)]
pub struct CallSite {
    pub item: String,
    pub line: usize,
    pub col: usize,
    pub func: String,
    pub types: Vec<Type>,
}

/// Whether the program declares a generic function, struct, enum or impl.
pub fn has_generics(prog: &Program) -> bool {
    fn any(items: &[Item]) -> bool {
        items.iter().any(|i| match i {
            Item::Func(f) => !f.generic_params.is_empty(),
            Item::Struct(s) => !s.generic_params.is_empty(),
            Item::Enum(e) => !e.generic_params.is_empty(),
            Item::Impl(imp) => !imp.generic_params.is_empty() || imp.methods.iter().any(|m| !m.generic_params.is_empty()),
            Item::Module(m) => any(&m.items),
            _ => false,
        })
    }
    any(&prog.items)
}

/// The first generic function left in `prog`, for a backend or check that
/// was handed a program `monomorphize` did not see: it refuses it by name.
pub fn unexpanded(prog: &Program) -> Option<String> {
    fn first(items: &[Item]) -> Option<String> {
        for i in items {
            match i {
                Item::Func(f) if !f.generic_params.is_empty() => {
                    return Some(format!(
                        "Line {}: `fn {}<{}>` is generic, and this entry point compiles a program whose generic \
                         functions were not expanded into one copy per type (crate::generics::monomorphize)",
                        f.span.line,
                        f.name,
                        names(&f.generic_params).join(", ")
                    ))
                }
                Item::Module(m) => {
                    if let Some(e) = first(&m.items) {
                        return Some(e);
                    }
                }
                _ => {}
            }
        }
        None
    }
    first(&prog.items)
}

fn names(ps: &[GenericParam]) -> Vec<String> {
    ps.iter().map(|p| p.name.clone()).collect()
}

/// The names a type parameter may not take: Y's own type names.
fn reserved_type_name(n: &str) -> bool {
    matches!(
        n,
        "I8" | "I16" | "I32" | "I64" | "U8" | "U16" | "U32" | "U64" | "F16" | "F32" | "F64" | "BF16" | "TF32" | "E4M3"
            | "bool" | "char" | "String" | "Field" | "usize" | "ptr" | "Vec" | "Option" | "Box" | "Interval" | "Tribool"
            | "GlobalMemory" | "SharedMemory" | "L2Memory" | "SmemLayout" | "Fragment" | "Transfer" | "BlockTile"
    )
}

/// Replaces every generic function of `prog` by its copies (see the module
/// comment). A program without one is left as it is. On an error nothing is
/// guaranteed about `prog`, which is not compiled.
///
/// First each body gets the constants it names (`crate::constants`): the
/// backends expect both, and every caller comes through here.
pub fn monomorphize(prog: &mut Program) -> Result<(), Vec<String>> {
    crate::constants::expand(prog)?;
    if !has_generics(prog) {
        return Ok(());
    }
    let mut errors = Vec::new();
    refuse_unsupported(&prog.items, false, &mut errors);
    let generic: BTreeMap<String, FuncDecl> = prog
        .items
        .iter()
        .filter_map(|i| match i {
            Item::Func(f) if !f.generic_params.is_empty() => Some((f.name.clone(), f.clone())),
            _ => None,
        })
        .collect();
    let mut struct_names: HashSet<String> = HashSet::new();
    for i in &prog.items {
        match i {
            Item::Struct(s) => {
                struct_names.insert(s.name.clone());
            }
            Item::Enum(e) => {
                struct_names.insert(e.name.clone());
            }
            _ => {}
        }
    }
    for f in generic.values() {
        let mut seen = HashSet::new();
        for p in &f.generic_params {
            if !seen.insert(p.name.clone()) {
                errors.push(format!("Line {}: `fn {}` names its type parameter `{}` twice.", p.span.line, f.name, p.name));
            } else if reserved_type_name(&p.name) || struct_names.contains(&p.name) {
                errors.push(format!(
                    "Line {}: `fn {}`'s type parameter `{}` is the name of a type; give it a name of its own.",
                    p.span.line, f.name, p.name
                ));
            }
        }
        // A parameter used as an array's length would be a number, not a type.
        let tparams = names(&f.generic_params);
        let mut lens = Vec::new();
        for p in &f.params {
            array_length_uses(&p.ty, &tparams, &mut lens);
        }
        if let Some(t) = &f.ret_ty {
            array_length_uses(t, &tparams, &mut lens);
        }
        for t in lens {
            errors.push(format!(
                "Line {}: `fn {}` uses its type parameter `{}` as an array's length; a type parameter stands for a type.",
                f.span.line, f.name, t
            ));
        }
    }
    if !errors.is_empty() {
        return Err(errors);
    }

    // Every name a copy may not take.
    let mut taken: HashSet<String> = HashSet::new();
    collect_item_names(&prog.items, &mut taken);

    let mut copies: HashMap<(String, Vec<String>), String> = HashMap::new();
    let mut shown: HashMap<String, String> = HashMap::new();
    for round in 0.. {
        if round == MAX_ROUNDS {
            return Err(vec![format!(
                "generic functions: copies were still being made after {MAX_ROUNDS} rounds (a generic function \
                 that calls one with a bigger type each time has no end of copies)"
            )]);
        }
        let mut checker = TypeChecker::new();
        checker.generic_fns = generic.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        checker.discovery = true;
        {
            let _quiet = crate::type_checker::DiscoveryGuard::new();
            checker.check_program(prog);
        }
        if !checker.generic_errors.is_empty() {
            let mut e = checker.generic_errors;
            e.dedup();
            return Err(e);
        }
        let mut sites: HashMap<(String, usize, usize), String> = HashMap::new();
        let mut new_items: Vec<(String, FuncDecl)> = Vec::new();
        for site in &checker.generic_calls {
            let decl = &generic[&site.func];
            for t in &site.types {
                if depth(t) > MAX_DEPTH {
                    return Err(vec![format!(
                        "Line {}: a call of `{}` binds a type parameter to a type {} constructors deep, more than \
                         {MAX_DEPTH} (a generic function that calls one with a bigger type each time has no end of copies)",
                        site.line,
                        site.func,
                        depth(t)
                    )]);
                }
            }
            let key = (site.func.clone(), site.types.iter().map(mangle).collect::<Vec<_>>());
            let name = match copies.get(&key) {
                Some(n) => n.clone(),
                None => {
                    if copies.len() == MAX_COPIES {
                        return Err(vec![format!(
                            "generic functions: more than {MAX_COPIES} copies (one per list of types a generic \
                             function is called with)"
                        )]);
                    }
                    let mut name = format!("{}__{}", site.func, key.1.join("__"));
                    let mut k = 2;
                    while taken.contains(&name) {
                        name = format!("{}__{}_{k}", site.func, key.1.join("__"));
                        k += 1;
                    }
                    taken.insert(name.clone());
                    copies.insert(key, name.clone());
                    shown.insert(
                        name.clone(),
                        format!("{}<{}>", site.func, site.types.iter().map(type_text).collect::<Vec<_>>().join(", ")),
                    );
                    let mut copy = instantiate(decl, &site.types, &name, copies.len());
                    copy.copy_of = Some(shown[&name].clone());
                    new_items.push((site.func.clone(), copy));
                    name
                }
            };
            let at = (site.item.clone(), site.line, site.col);
            match sites.get(&at) {
                Some(other) if *other != name => {
                    return Err(vec![format!(
                        "Line {}: one call of `{}` was typed two ways ({} and {}); the compiler does not know which \
                         copy it calls",
                        site.line, site.func, shown[other], shown[&name]
                    )])
                }
                _ => {
                    sites.insert(at, name);
                }
            }
        }
        rewrite_items(&mut prog.items, &generic, &sites);
        if new_items.is_empty() {
            break;
        }
        // Each copy goes just after its generic declaration, in the order made.
        for (from, f) in new_items {
            let at = prog
                .items
                .iter()
                .position(|i| matches!(i, Item::Func(g) if g.name == from && !g.generic_params.is_empty()))
                .expect("the generic declaration is still in the program");
            let mut end = at + 1;
            while end < prog.items.len()
                && matches!(&prog.items[end], Item::Func(g) if shown.get(&g.name).is_some_and(|s| s.starts_with(&format!("{from}<"))))
            {
                end += 1;
            }
            prog.items.insert(end, Item::Func(f));
        }
    }
    // A call left is one the checker could not type (it reported why, or the
    // call is in a place no function holds); refuse it rather than drop it.
    let mut left = Vec::new();
    leftover_calls(&prog.items, &generic, &mut left);
    if !left.is_empty() {
        return Err(left);
    }
    prog.items.retain(|i| !matches!(i, Item::Func(f) if !f.generic_params.is_empty()));
    Ok(())
}

fn refuse_unsupported(items: &[Item], in_module: bool, errors: &mut Vec<String>) {
    for i in items {
        match i {
            Item::Struct(s) if !s.generic_params.is_empty() => errors.push(format!(
                "Line {}: `struct {}<{}>`: generic structs are not implemented (no monomorphization of types); only \
                 functions take type parameters (manual §4).",
                s.span.line,
                s.name,
                names(&s.generic_params).join(", ")
            )),
            Item::Enum(e) if !e.generic_params.is_empty() => errors.push(format!(
                "Line {}: `enum {}<{}>`: generic enums are not implemented (no monomorphization of types); only \
                 functions take type parameters (manual §4).",
                e.span.line,
                e.name,
                names(&e.generic_params).join(", ")
            )),
            Item::Impl(imp) => {
                if !imp.generic_params.is_empty() {
                    errors.push(format!(
                        "Line {}: `impl<...> {}`: generic impl blocks are not implemented; only functions take type \
                         parameters (manual §4).",
                        imp.span.line, imp.target_type
                    ));
                }
                for m in &imp.methods {
                    if !m.generic_params.is_empty() {
                        errors.push(format!(
                            "Line {}: `fn {}::{}<{}>`: a method cannot take type parameters; write a generic function \
                             outside the impl block.",
                            m.span.line,
                            imp.target_type,
                            m.name,
                            names(&m.generic_params).join(", ")
                        ));
                    }
                }
            }
            Item::Func(f) if in_module && !f.generic_params.is_empty() => errors.push(format!(
                "Line {}: `fn {}<{}>` is in a module; a generic function must be at the top level.",
                f.span.line,
                f.name,
                names(&f.generic_params).join(", ")
            )),
            Item::Func(f) if !f.generic_params.is_empty() && f.error_bound.is_some() => errors.push(format!(
                "Line {}: `fn {}<{}>` has an `@error_bound`, which is proved for one float type and its parameters' \
                 `@bounds`; write the function for `F64` or `F32` (manual §4).",
                f.span.line,
                f.name,
                names(&f.generic_params).join(", ")
            )),
            Item::Module(m) => refuse_unsupported(&m.items, true, errors),
            _ => {}
        }
    }
}

fn collect_item_names(items: &[Item], out: &mut HashSet<String>) {
    for i in items {
        match i {
            Item::Func(f) => {
                out.insert(f.name.clone());
            }
            Item::Kernel(k) => {
                out.insert(k.name.clone());
            }
            Item::Struct(s) => {
                out.insert(s.name.clone());
            }
            Item::Enum(e) => {
                out.insert(e.name.clone());
                for v in &e.variants {
                    out.insert(format!("{}_{}", e.name, v.name));
                }
            }
            Item::Impl(imp) => {
                for m in &imp.methods {
                    out.insert(format!("{}_{}", imp.target_type, m.name));
                }
            }
            Item::Const(c) => {
                out.insert(c.name.clone());
            }
            Item::Module(m) => collect_item_names(&m.items, out),
            _ => {}
        }
    }
}

fn array_length_uses(t: &Type, tparams: &[String], out: &mut Vec<String>) {
    match t {
        Type::Array { element, size, .. } | Type::BlockTile { element, size, .. } => {
            if let Expr::Ident(n, _) = &**size {
                if tparams.contains(n) {
                    out.push(n.clone());
                }
            }
            array_length_uses(element, tparams, out);
        }
        Type::Reference { inner, .. } => array_length_uses(inner, tparams, out),
        Type::Func { params, ret, .. } => {
            for p in params {
                array_length_uses(p, tparams, out);
            }
            if let Some(r) = ret {
                array_length_uses(r, tparams, out);
            }
        }
        Type::Generic { args, .. } => {
            for a in args {
                if let GenericArg::Type(t) = a {
                    array_length_uses(t, tparams, out);
                }
            }
        }
        Type::Primitive(..) | Type::Ident(..) => {}
    }
}

/// How many constructors deep a type is (`I32` 0, `&Vec<I32>` 2).
fn depth(t: &Type) -> usize {
    match t {
        Type::Primitive(..) | Type::Ident(..) => 0,
        Type::Array { element, .. } | Type::BlockTile { element, .. } => 1 + depth(element),
        Type::Reference { inner, .. } => 1 + depth(inner),
        Type::Func { params, ret, .. } => {
            1 + params.iter().chain(ret.as_deref()).map(depth).max().unwrap_or(0)
        }
        Type::Generic { args, .. } => {
            1 + args.iter().map(|a| if let GenericArg::Type(t) = a { depth(t) } else { 0 }).max().unwrap_or(0)
        }
    }
}

/// A type as part of a copy's name: letters, digits and `_` only, so the
/// name is a symbol in LLVM IR and in Rust (`--emit-cpu`).
pub fn mangle(t: &Type) -> String {
    match t {
        Type::Primitive(n, _) | Type::Ident(n, _) => n.replace('.', "p"),
        Type::Reference { mutable: false, inner, .. } => format!("ref_{}", mangle(inner)),
        Type::Reference { mutable: true, inner, .. } => format!("mut_{}", mangle(inner)),
        Type::Array { element, size, .. } => match &**size {
            Expr::IntLit(n, _) => format!("arr{}_{}", n, mangle(element)),
            _ => format!("arr_{}", mangle(element)),
        },
        Type::BlockTile { element, .. } => format!("tile_{}", mangle(element)),
        Type::Func { params, ret, .. } => format!(
            "fn_{}_to_{}_end",
            params.iter().map(mangle).collect::<Vec<_>>().join("_"),
            ret.as_deref().map_or_else(|| "Void".to_string(), mangle)
        ),
        Type::Generic { base, args, .. } => {
            let parts: Vec<String> = args
                .iter()
                .map(|a| match a {
                    GenericArg::Type(t) => mangle(t),
                    GenericArg::Value(Expr::IntLit(n, _)) => n.to_string(),
                    _ => "x".to_string(),
                })
                .collect();
            format!("{}_of_{}_end", base, parts.join("_"))
        }
    }
}

/// The copy of `decl` for `types`, named `name`, the program's `number`th
/// (from 1), which its index expressions carry (`lexer::COPY_COL_BIT`).
fn instantiate(decl: &FuncDecl, types: &[Type], name: &str, number: usize) -> FuncDecl {
    let map: HashMap<String, Type> =
        decl.generic_params.iter().map(|p| p.name.clone()).zip(types.iter().cloned()).collect();
    let mut f = decl.clone();
    f.name = name.to_string();
    f.generic_params.clear();
    for p in &mut f.params {
        p.ty = subst_type(&p.ty, &map);
    }
    f.ret_ty = f.ret_ty.as_ref().map(|t| subst_type(t, &map));
    subst_block(&mut f.body, &map);
    visit_block_exprs(&mut f.body, &mut |e| {
        if let Expr::Index { span, .. } = e {
            span.col |= number << crate::lexer::COPY_COL_BIT;
        }
    });
    f
}

/// `t` with each type parameter in `map` replaced.
pub fn subst_type(t: &Type, map: &HashMap<String, Type>) -> Type {
    match t {
        Type::Ident(n, _) | Type::Primitive(n, _) => map.get(n).cloned().unwrap_or_else(|| t.clone()),
        Type::Array { element, size, span } => Type::Array {
            element: Box::new(subst_type(element, map)),
            size: size.clone(),
            span: span.clone(),
        },
        Type::BlockTile { element, size, span } => Type::BlockTile {
            element: Box::new(subst_type(element, map)),
            size: size.clone(),
            span: span.clone(),
        },
        Type::Func { params, ret, span } => Type::Func {
            params: params.iter().map(|p| subst_type(p, map)).collect(),
            ret: ret.as_ref().map(|r| Box::new(subst_type(r, map))),
            span: span.clone(),
        },
        Type::Reference { mutable, inner, span } => Type::Reference {
            mutable: *mutable,
            inner: Box::new(subst_type(inner, map)),
            span: span.clone(),
        },
        Type::Generic { base, args, span } => Type::Generic {
            base: base.clone(),
            args: args
                .iter()
                .map(|a| match a {
                    GenericArg::Type(t) => GenericArg::Type(subst_type(t, map)),
                    other => other.clone(),
                })
                .collect(),
            span: span.clone(),
        },
    }
}

fn subst_block(b: &mut Block, map: &HashMap<String, Type>) {
    for s in &mut b.stmts {
        subst_stmt(s, map);
    }
}

fn subst_stmt(s: &mut Stmt, map: &HashMap<String, Type>) {
    match s {
        Stmt::Let { ty, init, .. } => {
            if let Some(t) = ty {
                *t = subst_type(t, map);
            }
            if let Some(e) = init {
                subst_expr(e, map);
            }
        }
        Stmt::TypeAlias { ty, .. } => *ty = subst_type(ty, map),
        Stmt::For { start, end, step, body, invariant, .. } => {
            subst_expr(start, map);
            subst_expr(end, map);
            if let Some(e) = step {
                subst_expr(e, map);
            }
            if let Some(e) = invariant {
                subst_expr(e, map);
            }
            subst_block(body, map);
        }
        Stmt::Assign { target, value, .. } | Stmt::CompoundAssign { target, value, .. } => {
            subst_expr(target, map);
            subst_expr(value, map);
        }
        Stmt::Expr(e) => subst_expr(e, map),
        Stmt::Return(e, _) => {
            if let Some(e) = e {
                subst_expr(e, map);
            }
        }
        Stmt::Chisel(b, _) | Stmt::SafeBlock(b, _) | Stmt::GhostBlock(b, _) => subst_block(b, map),
        Stmt::If { condition, then_block, else_block, .. } => {
            subst_expr(condition, map);
            subst_block(then_block, map);
            if let Some(b) = else_block {
                subst_block(b, map);
            }
        }
        Stmt::While { condition, body, invariant, .. } => {
            subst_expr(condition, map);
            if let Some(e) = invariant {
                subst_expr(e, map);
            }
            subst_block(body, map);
        }
        Stmt::Break { .. } => {}
        Stmt::Match { scrutinee, arms, .. } => {
            subst_expr(scrutinee, map);
            for a in arms {
                if let MatchPattern::Literal(e) = &mut a.pattern {
                    subst_expr(e, map);
                }
                subst_expr(&mut a.body, map);
            }
        }
        Stmt::ClockDomainBlock { clock, body, .. } => {
            subst_expr(clock, map);
            subst_block(body, map);
        }
        Stmt::CompileTimeAssert { condition, .. } => subst_expr(condition, map),
        Stmt::HintBlock { body, .. } => subst_block(body, map),
    }
}

fn subst_expr(e: &mut Expr, map: &HashMap<String, Type>) {
    match e {
        Expr::Ident(..)
        | Expr::IntLit(..)
        | Expr::FloatLit(..)
        | Expr::StringLit(..)
        | Expr::CharLit(..)
        | Expr::BoolLit(..)
        | Expr::SelfLit(..)
        | Expr::ZeroInit(..)
        | Expr::Path { .. } => {}
        Expr::Call { func, args, .. } => {
            subst_expr(func, map);
            for a in args {
                subst_expr(a, map);
            }
        }
        Expr::GenericCall { func, generic_args, args, .. } => {
            subst_expr(func, map);
            for t in generic_args.iter_mut() {
                *t = subst_type(t, map);
            }
            for a in args {
                subst_expr(a, map);
            }
        }
        Expr::Index { base, index, .. } => {
            subst_expr(base, map);
            subst_expr(index, map);
        }
        Expr::MemberAccess { base, .. } => subst_expr(base, map),
        Expr::BinaryOp { left, right, .. } => {
            subst_expr(left, map);
            subst_expr(right, map);
        }
        Expr::UnaryOp { operand, .. } => subst_expr(operand, map),
        Expr::BlockExpr(b, _) => subst_block(b, map),
        Expr::StructLit { name, fields, .. } => {
            // `T { ... }` with T bound to a struct names that struct.
            if let Some(Type::Ident(n, _)) = map.get(name.as_str()) {
                *name = n.clone();
            }
            for (_, v) in fields {
                subst_expr(v, map);
            }
        }
        Expr::Cast { expr, ty, .. } => {
            subst_expr(expr, map);
            *ty = subst_type(ty, map);
        }
    }
}

/// Renames each call of a generic function that the checker typed to its copy.
fn rewrite_items(items: &mut [Item], generic: &BTreeMap<String, FuncDecl>, sites: &HashMap<(String, usize, usize), String>) {
    for i in items {
        match i {
            Item::Func(f) if f.generic_params.is_empty() => {
                let item = f.name.clone();
                rewrite_block(&mut f.body, &item, generic, sites);
            }
            Item::Kernel(k) => {
                let item = k.name.clone();
                rewrite_block(&mut k.body, &item, generic, sites);
            }
            Item::Impl(imp) => {
                for m in &mut imp.methods {
                    let item = format!("{}_{}", imp.target_type, m.name);
                    rewrite_block(&mut m.body, &item, generic, sites);
                }
            }
            Item::Module(m) => rewrite_items(&mut m.items, generic, sites),
            _ => {}
        }
    }
}

fn rewrite_block(b: &mut Block, item: &str, generic: &BTreeMap<String, FuncDecl>, sites: &HashMap<(String, usize, usize), String>) {
    visit_block_exprs(b, &mut |e| {
        let target = match e {
            Expr::Call { func, span, .. } | Expr::GenericCall { func, span, .. } => match &**func {
                Expr::Ident(n, _) if generic.contains_key(n) => sites.get(&(item.to_string(), span.line, span.col)).cloned(),
                _ => None,
            },
            _ => None,
        };
        if let Some(copy) = target {
            let (args, span, fspan) = match e {
                Expr::Call { args, span, func } | Expr::GenericCall { args, span, func, .. } => {
                    (std::mem::take(args), span.clone(), func.span())
                }
                _ => unreachable!(),
            };
            *e = Expr::Call { func: Box::new(Expr::Ident(copy, fspan)), args, span };
        }
    });
}

fn leftover_calls(items: &[Item], generic: &BTreeMap<String, FuncDecl>, out: &mut Vec<String>) {
    fn look(b: &Block, generic: &BTreeMap<String, FuncDecl>, out: &mut Vec<String>) {
        let mut b = b.clone();
        visit_block_exprs(&mut b, &mut |e| {
            if let Expr::Call { func, span, .. } | Expr::GenericCall { func, span, .. } = e {
                if let Expr::Ident(n, _) = &**func {
                    if generic.contains_key(n) {
                        out.push(format!(
                            "Line {}: this call of the generic function `{}` is in a place the type checker does \
                             not type (an `@invariant` condition is one), so no copy of `{}` was made for it; call \
                             a plain function there",
                            span.line, n, n
                        ));
                    }
                }
            }
        });
    }
    for i in items {
        match i {
            Item::Func(f) if f.generic_params.is_empty() => look(&f.body, generic, out),
            Item::Kernel(k) => look(&k.body, generic, out),
            Item::Impl(imp) => {
                for m in &imp.methods {
                    look(&m.body, generic, out);
                }
            }
            Item::Module(m) => leftover_calls(&m.items, generic, out),
            _ => {}
        }
    }
}

/// The first place `prog` has a function value (manual §4.7), for a backend
/// that has none: a parameter or result of a function type, or one of the
/// program's functions read as a value (where every function value starts).
/// Its line and what it is. A name the function binds (a parameter, `let`,
/// `for`, match arm or `@hint` output) is that binding's, not the function's
/// (`let double: I32 = 3;` beside `fn double`): it is skipped there, and a
/// function value under such a name is left to the backend's own refusal
/// of a name it does not know.
pub fn function_value_site(prog: &Program) -> Option<(usize, String)> {
    let fns: HashSet<String> =
        prog.items.iter().filter_map(|i| if let Item::Func(f) = i { Some(f.name.clone()) } else { None }).collect();
    let mut bodies: Vec<(&[Param], Option<&Type>, &Block)> = Vec::new();
    for item in &prog.items {
        match item {
            Item::Func(f) => bodies.push((&f.params, f.ret_ty.as_ref(), &f.body)),
            Item::Kernel(k) => bodies.push((&k.params, None, &k.body)),
            Item::Impl(imp) => {
                for m in &imp.methods {
                    bodies.push((&m.params, m.ret_ty.as_ref(), &m.body));
                }
            }
            _ => {}
        }
    }
    for (params, ret, body) in bodies {
        for p in params {
            if let Type::Func { span, .. } = &p.ty {
                return Some((span.line, format!("the parameter `{}` of type `{}`", p.name, type_text(&p.ty))));
            }
        }
        if let Some(t @ Type::Func { span, .. }) = ret {
            return Some((span.line, format!("a result of type `{}`", type_text(t))));
        }
        let mut body = body.clone();
        let mut bound: HashSet<String> = params.iter().map(|p| p.name.clone()).collect();
        bound_names(&body, &mut bound);
        visit_block_exprs(&mut body, &mut |e| {
            if let Expr::BlockExpr(b, _) = e {
                bound_names(b, &mut bound);
            }
        });
        let mut callees = HashSet::new();
        let mut found = None;
        visit_block_exprs(&mut body, &mut |e| match e {
            Expr::Call { func, .. } => {
                if let Expr::Ident(_, s) = &**func {
                    callees.insert((s.line, s.col));
                }
            }
            Expr::Ident(n, s)
                if found.is_none() && fns.contains(n) && !bound.contains(n) && !callees.contains(&(s.line, s.col)) =>
            {
                found = Some((s.line, format!("the function `{n}` read as a value")));
            }
            _ => {}
        });
        if found.is_some() {
            return found;
        }
    }
    None
}

/// The names the statements of `b` bind, nested blocks included (those in
/// expressions are the caller's to add).
fn bound_names(b: &Block, out: &mut HashSet<String>) {
    for s in &b.stmts {
        match s {
            Stmt::Let { name, .. } => {
                out.insert(name.clone());
            }
            Stmt::For { loop_var, body, .. } => {
                out.insert(loop_var.clone());
                bound_names(body, out);
            }
            Stmt::If { then_block, else_block, .. } => {
                bound_names(then_block, out);
                if let Some(e) = else_block {
                    bound_names(e, out);
                }
            }
            Stmt::While { body, .. } | Stmt::ClockDomainBlock { body, .. } => bound_names(body, out),
            Stmt::Chisel(body, _) | Stmt::SafeBlock(body, _) | Stmt::GhostBlock(body, _) => bound_names(body, out),
            Stmt::HintBlock { outputs, body, .. } => {
                out.extend(outputs.iter().cloned());
                bound_names(body, out);
            }
            Stmt::Match { arms, .. } => {
                for a in arms {
                    match &a.pattern {
                        MatchPattern::Ident(n, _) => {
                            out.insert(n.clone());
                        }
                        MatchPattern::EnumVariant { bindings, .. } => out.extend(bindings.iter().cloned()),
                        MatchPattern::Literal(_) | MatchPattern::Wildcard(_) => {}
                    }
                }
            }
            Stmt::TypeAlias { .. }
            | Stmt::Assign { .. }
            | Stmt::Expr(_)
            | Stmt::Return(..)
            | Stmt::Break { .. }
            | Stmt::CompoundAssign { .. }
            | Stmt::CompileTimeAssert { .. } => {}
        }
    }
}

/// Calls `f` on every expression of `b`, outermost first; an expression `f`
/// replaces is then walked in its new form.
pub(crate) fn visit_block_exprs(b: &mut Block, f: &mut dyn FnMut(&mut Expr)) {
    for s in &mut b.stmts {
        visit_stmt_exprs(s, f);
    }
}

fn visit_stmt_exprs(s: &mut Stmt, f: &mut dyn FnMut(&mut Expr)) {
    match s {
        Stmt::Let { init, .. } => {
            if let Some(e) = init {
                visit_expr(e, f);
            }
        }
        Stmt::TypeAlias { .. } | Stmt::Break { .. } => {}
        Stmt::For { start, end, step, body, invariant, .. } => {
            visit_expr(start, f);
            visit_expr(end, f);
            if let Some(e) = step {
                visit_expr(e, f);
            }
            if let Some(e) = invariant {
                visit_expr(e, f);
            }
            visit_block_exprs(body, f);
        }
        Stmt::Assign { target, value, .. } | Stmt::CompoundAssign { target, value, .. } => {
            visit_expr(target, f);
            visit_expr(value, f);
        }
        Stmt::Expr(e) => visit_expr(e, f),
        Stmt::Return(e, _) => {
            if let Some(e) = e {
                visit_expr(e, f);
            }
        }
        Stmt::Chisel(b, _) | Stmt::SafeBlock(b, _) | Stmt::GhostBlock(b, _) | Stmt::HintBlock { body: b, .. } => {
            visit_block_exprs(b, f)
        }
        Stmt::If { condition, then_block, else_block, .. } => {
            visit_expr(condition, f);
            visit_block_exprs(then_block, f);
            if let Some(b) = else_block {
                visit_block_exprs(b, f);
            }
        }
        Stmt::While { condition, body, invariant, .. } => {
            visit_expr(condition, f);
            if let Some(e) = invariant {
                visit_expr(e, f);
            }
            visit_block_exprs(body, f);
        }
        Stmt::Match { scrutinee, arms, .. } => {
            visit_expr(scrutinee, f);
            for a in arms {
                if let MatchPattern::Literal(e) = &mut a.pattern {
                    visit_expr(e, f);
                }
                visit_expr(&mut a.body, f);
            }
        }
        Stmt::ClockDomainBlock { clock, body, .. } => {
            visit_expr(clock, f);
            visit_block_exprs(body, f);
        }
        Stmt::CompileTimeAssert { condition, .. } => visit_expr(condition, f),
    }
}

pub(crate) fn visit_expr(e: &mut Expr, f: &mut dyn FnMut(&mut Expr)) {
    f(e);
    match e {
        Expr::Ident(..)
        | Expr::IntLit(..)
        | Expr::FloatLit(..)
        | Expr::StringLit(..)
        | Expr::CharLit(..)
        | Expr::BoolLit(..)
        | Expr::SelfLit(..)
        | Expr::ZeroInit(..)
        | Expr::Path { .. } => {}
        Expr::Call { func, args, .. } | Expr::GenericCall { func, args, .. } => {
            visit_expr(func, f);
            for a in args {
                visit_expr(a, f);
            }
        }
        Expr::Index { base, index, .. } => {
            visit_expr(base, f);
            visit_expr(index, f);
        }
        Expr::MemberAccess { base, .. } => visit_expr(base, f),
        Expr::BinaryOp { left, right, .. } => {
            visit_expr(left, f);
            visit_expr(right, f);
        }
        Expr::UnaryOp { operand, .. } => visit_expr(operand, f),
        Expr::BlockExpr(b, _) => visit_block_exprs(b, f),
        Expr::StructLit { fields, .. } => {
            for (_, v) in fields {
                visit_expr(v, f);
            }
        }
        Expr::Cast { expr, .. } => visit_expr(expr, f),
    }
}

/// The AST type that `resolve_type` reads back as `t`, if there is one: the
/// type a type parameter is bound to. The checker reads it back and refuses
/// the binding unless it gives `t` again.
pub fn ast_type_of(t: &SemanticType, span: &Span) -> Option<Type> {
    Some(match t {
        SemanticType::Primitive(n) => {
            let keyword = matches!(
                n.as_str(),
                "I8" | "I16" | "I32" | "I64" | "U8" | "U16" | "U32" | "U64" | "F16" | "F32" | "F64" | "BF16" | "E4M3" | "bool" | "String"
            ) || n.contains('.'); // a Q format, `Q16.16`
            if keyword {
                Type::Primitive(n.clone(), span.clone())
            } else {
                Type::Ident(n.clone(), span.clone())
            }
        }
        SemanticType::Vector(inner, alloc) if alloc == "Standard" => Type::Generic {
            base: "Vec".into(),
            args: vec![GenericArg::Type(ast_type_of(inner, span)?)],
            span: span.clone(),
        },
        SemanticType::Map(k, v) => Type::Generic {
            base: "HashMap".into(),
            args: vec![GenericArg::Type(ast_type_of(k, span)?), GenericArg::Type(ast_type_of(v, span)?)],
            span: span.clone(),
        },
        SemanticType::Array { element, size } => Type::Array {
            element: Box::new(ast_type_of(element, span)?),
            size: Box::new(Expr::IntLit(*size as i64, span.clone())),
            span: span.clone(),
        },
        SemanticType::Reference { inner, mutable } => Type::Reference {
            mutable: *mutable,
            inner: Box::new(ast_type_of(inner, span)?),
            span: span.clone(),
        },
        SemanticType::Func { params, ret } => Type::Func {
            params: params.iter().map(|p| ast_type_of(p, span)).collect::<Option<Vec<_>>>()?,
            ret: match &**ret {
                SemanticType::Void => None,
                r => Some(Box::new(ast_type_of(r, span)?)),
            },
            span: span.clone(),
        },
        _ => return None,
    })
}

/// A type as written: `I64`, `&mut Vec<P>`, `[U8; 4]`.
pub fn type_text(t: &Type) -> String {
    match t {
        Type::Primitive(n, _) | Type::Ident(n, _) => n.clone(),
        Type::Reference { mutable, inner, .. } => format!("&{}{}", if *mutable { "mut " } else { "" }, type_text(inner)),
        Type::Array { element, size, .. } => match &**size {
            Expr::IntLit(n, _) => format!("[{}; {}]", type_text(element), n),
            _ => format!("[{}; ...]", type_text(element)),
        },
        Type::BlockTile { element, .. } => format!("BlockTile<{}, ...>", type_text(element)),
        Type::Func { params, ret, .. } => {
            let ps = params.iter().map(type_text).collect::<Vec<_>>().join(", ");
            match ret {
                Some(r) => format!("fn({}) -> {}", ps, type_text(r)),
                None => format!("fn({})", ps),
            }
        }
        Type::Generic { base, args, .. } => {
            let parts: Vec<String> = args
                .iter()
                .map(|a| match a {
                    GenericArg::Type(t) => type_text(t),
                    GenericArg::Value(Expr::IntLit(n, _)) => n.to_string(),
                    _ => "...".to_string(),
                })
                .collect();
            format!("{}<{}>", base, parts.join(", "))
        }
    }
}

/// Binds the type parameters `names` that `pat`, a parameter's type, holds,
/// from `arg`, its argument's type. `Err` says why the two do not fit.
pub fn unify(pat: &Type, arg: &SemanticType, names: &[String], bound: &mut [Option<SemanticType>]) -> Result<(), String> {
    let mentions = |t: &Type| mentions_param(t, names);
    match pat {
        Type::Ident(n, _) | Type::Primitive(n, _) => {
            let Some(i) = names.iter().position(|m| m == n) else { return Ok(()) };
            if matches!(arg, SemanticType::Unknown | SemanticType::Void) {
                return Err(format!("the type of its argument for `{n}` is not known here"));
            }
            match &bound[i] {
                None => {
                    bound[i] = Some(arg.clone());
                    Ok(())
                }
                Some(b) if b == arg => Ok(()),
                Some(b) => Err(format!(
                    "`{n}` would be both {} and {}",
                    TypeChecker::type_name(b),
                    TypeChecker::type_name(arg)
                )),
            }
        }
        Type::Func { params, ret, .. } => match arg {
            SemanticType::Func { params: ap, ret: ar } if ap.len() == params.len() => {
                for (p, a) in params.iter().zip(ap) {
                    unify(p, a, names, bound)?;
                }
                match ret {
                    Some(r) => unify(r, ar, names, bound),
                    None => Ok(()),
                }
            }
            _ if mentions(pat) => Err(format!("a function value of type `{}` is expected", type_text(pat))),
            _ => Ok(()),
        },
        Type::Reference { inner, .. } => match arg {
            SemanticType::Reference { inner: a, .. } => unify(inner, a, names, bound),
            _ if mentions(pat) => Err(format!("a reference is expected for `{}`", type_text(pat))),
            _ => Ok(()),
        },
        Type::Generic { base, args, .. } if base == "Vec" && args.len() == 1 => match (arg, &args[0]) {
            (SemanticType::Vector(a, _), GenericArg::Type(p)) => unify(p, a, names, bound),
            _ if mentions(pat) => Err(format!("a vector is expected for `{}`", type_text(pat))),
            _ => Ok(()),
        },
        Type::Generic { base, args, .. } if base == "HashMap" && args.len() == 2 => match (arg, &args[0], &args[1]) {
            (SemanticType::Map(ak, av), GenericArg::Type(pk), GenericArg::Type(pv)) => {
                unify(pk, ak, names, bound)?;
                unify(pv, av, names, bound)
            }
            _ if mentions(pat) => Err(format!("a map is expected for `{}`", type_text(pat))),
            _ => Ok(()),
        },
        Type::Array { element, .. } => match arg {
            SemanticType::Array { element: a, .. } => unify(element, a, names, bound),
            _ if mentions(pat) => Err(format!("an array is expected for `{}`", type_text(pat))),
            _ => Ok(()),
        },
        _ if mentions(pat) => Err(format!(
            "a type parameter inside `{}` is not supported (only in `&T`, `&mut T`, `Vec<T>`, `HashMap<K, V>` and \
             `[T; N]`)",
            type_text(pat)
        )),
        _ => Ok(()),
    }
}

pub fn mentions_param(t: &Type, names: &[String]) -> bool {
    match t {
        Type::Ident(n, _) | Type::Primitive(n, _) => names.contains(n),
        Type::Array { element, .. } | Type::BlockTile { element, .. } => mentions_param(element, names),
        Type::Reference { inner, .. } => mentions_param(inner, names),
        Type::Func { params, ret, .. } => params.iter().chain(ret.as_deref()).any(|t| mentions_param(t, names)),
        Type::Generic { args, .. } => args.iter().any(|a| matches!(a, GenericArg::Type(t) if mentions_param(t, names))),
    }
}
