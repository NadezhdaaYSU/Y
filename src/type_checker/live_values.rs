//! Handles and references that would point at nothing (2026-12-29).
//!
//! A typed vector, a map, a reference and a function value are addresses.
//! Three things strict code could write gave one that names no live memory:
//!
//! * `let v: Vec<I32> = {};` is all zero bits, a null address: the first
//!   `push` or `len` crashed. The empty literal has a value only for a type
//!   whose zero bits are one.
//! * a function returning a `Vec` that ends without `return` gives the same
//!   null address (one returning a number gives 0, which is a number).
//! * `return &x;` of a local `x` is the address of the callee's own stack
//!   storage: the caller read whatever the next call left there. An array
//!   result was already refused for this reason (manual 5.1).

use super::*;

/// Whether control cannot leave `stmts` at their end.
fn never_ends(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| match s {
        Stmt::Return(..) => true,
        Stmt::If { then_block, else_block: Some(e), .. } => never_ends(&then_block.stmts) && never_ends(&e.stmts),
        Stmt::SafeBlock(b, _) | Stmt::GhostBlock(b, _) | Stmt::ClockDomainBlock { body: b, .. } => never_ends(&b.stmts),
        // `while true` is left by a `break` only.
        Stmt::While { condition, body, .. } => {
            matches!(&**condition, Expr::BoolLit(true, _)) && !breaks_out(&body.stmts)
        }
        // The C library's, which do not return.
        Stmt::Expr(Expr::Call { func, .. }) => matches!(&**func, Expr::Ident(n, _) if n == "exit" || n == "abort"),
        _ => false,
    })
}

/// Whether a `break` in `stmts` leaves the loop they are the body of.
fn breaks_out(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| match s {
        Stmt::Break { .. } => true,
        Stmt::If { then_block, else_block, .. } => {
            breaks_out(&then_block.stmts) || else_block.as_ref().is_some_and(|e| breaks_out(&e.stmts))
        }
        Stmt::SafeBlock(b, _) | Stmt::GhostBlock(b, _) | Stmt::ClockDomainBlock { body: b, .. } => breaks_out(&b.stmts),
        _ => false,
    })
}

impl TypeChecker {
    /// Why all zero bits are not a value of `ty`, as the end of a sentence,
    /// or `None` when they are one.
    pub(super) fn no_empty_value(&self, ty: &SemanticType) -> Option<String> {
        fn visit(tc: &TypeChecker, ty: &SemanticType, seen: &mut std::collections::HashSet<String>) -> Option<String> {
            match ty {
                SemanticType::Reference { .. } => {
                    Some(format!("a `{}` must name something that exists", TypeChecker::semantic_type_name(ty)))
                }
                SemanticType::Vector(..) if TypeChecker::typed_vec_elem(ty).is_some() => {
                    Some("an empty vector is `Vec::new()`".to_string())
                }
                SemanticType::Map(..) => Some("an empty map is `HashMap::new()`".to_string()),
                SemanticType::Func { .. } => Some("a function value must name a function".to_string()),
                SemanticType::Array { element, .. } => visit(tc, element, seen),
                SemanticType::Primitive(name) if seen.insert(name.clone()) => {
                    let mut fields: Vec<(&String, &SemanticType)> = tc.structs.get(name)?.iter().collect();
                    fields.sort_by(|a, b| a.0.cmp(b.0));
                    fields.into_iter().find_map(|(field, t)| {
                        visit(tc, t, seen).map(|why| format!("its field `{field}` has none: {why}"))
                    })
                }
                _ => None,
            }
        }
        visit(self, ty, &mut std::collections::HashSet::new())
    }

    /// `fn f() -> Vec<T>` whose end can be reached: the result would be a
    /// null handle.
    pub(super) fn check_end_is_not_reached(&mut self, f: &FuncDecl) {
        let Some(ret) = self.current_return_type.clone() else { return };
        if never_ends(&f.body.stmts) {
            return;
        }
        if let Some(why) = self.no_empty_value(&ret) {
            self.errors.push(format!(
                "Line {}: `{}` can reach its end without a `return`, and `{}` has no empty value to give back: {}.",
                crate::ast::last_line(&f.body).max(f.span.line),
                crate::lexical_scope::source_name(&f.name),
                Self::semantic_type_name(&ret),
                why
            ));
        }
    }

    /// The local of this function that the reference in `e`'s value may point
    /// into, if there is one: `&x`, a variable such a reference was stored in,
    /// a struct holding one, or a call given one that returns a reference. A
    /// parameter that is itself a reference points into the caller.
    fn borrowed_local(&self, e: &Expr) -> Option<String> {
        match e {
            Expr::UnaryOp { op: UnaryOp::Ref { .. }, operand, .. } => match &**operand {
                Expr::UnaryOp { op: UnaryOp::Deref, operand, .. } => self.borrowed_local(operand),
                place => {
                    let root = Self::root_ident(place)?;
                    match self.lookup_var(&root)? {
                        SemanticType::Reference { .. } => self.refs_into_locals.get(&root).cloned(),
                        SemanticType::Unknown | SemanticType::GlobalMemory(_) => None,
                        // A field reached through a reference field is not
                        // the local's own storage: `&h.r.a`, `h.r: &S`.
                        _ if self.passes_reference(place) => self.refs_into_locals.get(&root).cloned(),
                        _ => Some(root),
                    }
                }
            },
            Expr::Ident(..) | Expr::MemberAccess { .. } | Expr::Index { .. } => {
                let ty = self.known_expr_type(e)?;
                if !self.type_contains_reference(&ty) {
                    return None;
                }
                self.refs_into_locals.get(&Self::root_ident(e)?).cloned()
            }
            Expr::StructLit { fields, .. } => fields.iter().find_map(|(_, v)| self.borrowed_local(v)),
            Expr::Call { args, .. } | Expr::GenericCall { args, .. } => {
                let ty = self.known_expr_type(e)?;
                if !self.type_contains_reference(&ty) {
                    return None;
                }
                args.iter().find_map(|a| self.borrowed_local(a))
            }
            _ => None,
        }
    }

    /// Whether the path `place` goes through a field that is a reference.
    fn passes_reference(&self, place: &Expr) -> bool {
        match place {
            Expr::MemberAccess { base, .. } | Expr::Index { base, .. } => {
                matches!(self.known_expr_type(base), Some(SemanticType::Reference { .. })) || self.passes_reference(base)
            }
            _ => false,
        }
    }

    /// After `name = value` (a `let`, or a store into `name` or a field of
    /// it): `name` may hold a reference into a local from here on.
    pub(super) fn note_stored_reference(&mut self, name: &str, value: &Expr) {
        if let Some(local) = self.borrowed_local(value) {
            self.refs_into_locals.insert(name.to_string(), local);
        }
    }

    /// `h.r = &x;` with `h: &mut H` and `x` a local: the caller's struct
    /// would keep the address after `x`'s storage ends.
    pub(super) fn check_stored_reference(&mut self, target: &Expr, root: &str, value: &Expr, span: &Span) {
        let into_caller = !matches!(target, Expr::Ident(..))
            && matches!(self.lookup_var(root), Some(SemanticType::Reference { .. }))
            && !self.refs_into_locals.contains_key(root);
        if let (true, Some(local)) = (into_caller, self.borrowed_local(value)) {
            self.errors.push(format!(
                "Line {}: `{}` belongs to the caller, and the reference stored in it points into `{}`, a local of \
this function, whose storage ends when the function returns.",
                span.line,
                crate::lexical_scope::source_name(root),
                crate::lexical_scope::source_name(&local)
            ));
        }
    }

    /// `return e;`, `e` a reference (or holding one) into a local of this
    /// function, whose storage ends with the call.
    pub(super) fn check_returned_reference(&mut self, e: &Expr, span: &Span) {
        if let Some(local) = self.borrowed_local(e) {
            self.errors.push(format!(
                "Line {}: the returned reference points into `{}`, a local of this function, whose storage ends \
when the function returns. Return the value itself, or a reference into a `&` or `&mut` parameter.",
                span.line,
                crate::lexical_scope::source_name(&local)
            ));
        }
    }
}
