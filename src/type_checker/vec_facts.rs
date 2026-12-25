//! Range facts for typed vectors: `@min_len(e)` and `@elems(lo, hi)`, and
//! the index checks they let the LLVM backend leave out.
//!
//! A typed vector's index is compared with its length when the program runs
//! (`llvm_emitter::emit_vec_elem_ptr`). This module proves some of those
//! comparisons true for every run, and only those: an index it cannot prove
//! keeps its check.
//!
//! # What a fact says, and what keeps it true
//!
//! * `@min_len(e)`: the vector's length is at least `e`, from its `let` (or
//!   the function's entry, for a parameter) to the end of its scope. It is
//!   proved at the `let` (`Vec::filled(n, x)` with `n >= e`) or checked there
//!   when the program runs (`VEC_LEN_CHECKS`). Nothing may shrink the vector:
//!   `pop`, `clear` and `free` on it are refused, and so is passing it as
//!   `&mut` to a parameter without `@min_len`.
//! * `@elems(lo, hi)`: every element lies in `[lo, hi]`. Every element it can
//!   gain is checked: `Vec::filled`'s value must be proved in range, and each
//!   `push(x)` and `v[i] = x` is proved or checked when it runs
//!   (`VEC_ELEM_CHECKS`); `v[i] += x` is refused.
//! * Neither may be broken behind the fact's back, and a vector handle is
//!   shared when copied in Y (`let b = a;` names the same vector), so a
//!   vector with facts is never copied: its name may only be indexed, have a
//!   method called on it, or be passed by reference to a call
//!   (`vf_check_uses`). Passed as `&mut`, the parameter must keep the same
//!   facts (`vf_call`); passed as `&`, nothing can change it.
//! * `@bounds(lo, hi)` on a parameter: every call passes a value in range.
//!
//! The expressions `e`, `lo` and `hi` are linear in *atoms*: integer
//! bindings declared once in the function and never assigned, so a name in a
//! fact means one value wherever the fact is used. A binding fixed for the
//! rest of its block (never assigned after its `let`) gets the range of its
//! initializer, expanded into atoms (`SymbolEntry::sym`).
//!
//! # Parameters
//!
//! A function's parameter facts are proved at each call from the caller's
//! facts (`CALL_FACTS` says, per call, whether they were). The backend
//! checks the `@bounds` and `@min_len` of a call that did not prove them at
//! the call, when it can evaluate them there; a function it cannot see every
//! call of (one that can be called from outside the program, or one with a
//! call it could not check) checks them all on entry. An `@elems` on a
//! parameter cannot be checked at run time, so every call must prove it, and
//! the backend gives such a function internal linkage.
//!
//! # Machine arithmetic
//!
//! Y's integers wrap. A range is only formed for an expression whose every
//! operation provably stays inside its machine type, given the constant
//! ranges (`vf_atom_box`) of the atoms in it; otherwise the expression has
//! no range and nothing is proved from it.

use super::*;
use std::collections::{BTreeMap, HashSet};

/// `c + sum(k * atom)`, exact integers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Lin {
    pub(crate) c: i128,
    pub(crate) t: BTreeMap<String, i128>,
}

impl Lin {
    pub(crate) fn konst(c: i128) -> Lin {
        Lin { c, t: BTreeMap::new() }
    }

    fn atom(name: &str) -> Lin {
        let mut t = BTreeMap::new();
        t.insert(name.to_string(), 1);
        Lin { c: 0, t }
    }

    fn add(&self, o: &Lin) -> Option<Lin> {
        let mut r = self.clone();
        r.c = r.c.checked_add(o.c)?;
        for (n, k) in &o.t {
            let e = r.t.entry(n.clone()).or_insert(0);
            *e = e.checked_add(*k)?;
            if *e == 0 {
                r.t.remove(n);
            }
        }
        Some(r)
    }

    fn scale(&self, k: i128) -> Option<Lin> {
        if k == 0 {
            return Some(Lin::konst(0));
        }
        let mut r = Lin { c: self.c.checked_mul(k)?, t: BTreeMap::new() };
        for (n, v) in &self.t {
            r.t.insert(n.clone(), v.checked_mul(k)?);
        }
        Some(r)
    }

    fn sub(&self, o: &Lin) -> Option<Lin> {
        self.add(&o.scale(-1)?)
    }

    fn as_const(&self) -> Option<i128> {
        self.t.is_empty().then_some(self.c)
    }

    /// `floor(self / d)`, `d > 0`, when every coefficient is a multiple of
    /// `d`: then `self = d*T + c` with `T` an integer, and the floor is
    /// `T + floor(c / d)`.
    fn floor_div(&self, d: i128) -> Option<Lin> {
        if d <= 0 || self.t.values().any(|k| k % d != 0) {
            return None;
        }
        let mut r = Lin { c: self.c.div_euclid(d), t: BTreeMap::new() };
        for (n, k) in &self.t {
            r.t.insert(n.clone(), k / d);
        }
        Some(r)
    }

    /// `self mod 2`, when every coefficient is even.
    fn parity(&self) -> Option<i128> {
        if self.t.values().any(|k| k % 2 != 0) {
            return None;
        }
        Some(self.c.rem_euclid(2))
    }

    pub(crate) fn render(&self) -> String {
        let mut s = String::new();
        for (n, k) in &self.t {
            let shown = crate::lexical_scope::source_name(n);
            let term = match *k {
                1 => shown.to_string(),
                -1 => format!("-{}", shown),
                k => format!("{}*{}", k, shown),
            };
            if s.is_empty() {
                s = term;
            } else if let Some(rest) = term.strip_prefix('-') {
                s = format!("{} - {}", s, rest);
            } else {
                s = format!("{} + {}", s, term);
            }
        }
        match (s.is_empty(), self.c) {
            (true, c) => c.to_string(),
            (false, 0) => s,
            (false, c) if c < 0 => format!("{} - {}", s, -c),
            (false, c) => format!("{} + {}", s, c),
        }
    }
}

/// Every value of an expression lies in `[lo, hi]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SymRange {
    pub(crate) lo: Lin,
    pub(crate) hi: Lin,
}

impl SymRange {
    fn point(l: Lin) -> SymRange {
        SymRange { lo: l.clone(), hi: l }
    }
}

/// The facts a typed vector binding carries.
#[derive(Clone, Debug)]
pub(crate) struct VecFactInfo {
    /// The length is always at least this.
    pub(crate) min_len: Option<Lin>,
    /// Every element read lies in this (the widest the `@elems` bounds can be).
    pub(crate) read: Option<SymRange>,
    /// A value proved in this lies in `@elems` (its narrowest).
    pub(crate) write: Option<SymRange>,
    /// The `@elems` expressions as written, for messages.
    pub(crate) shown: String,
    /// The vector can be changed through this binding (a `let`, or a `&mut`
    /// parameter).
    pub(crate) mutable: bool,
}

/// The methods a vector with facts may have called on it.
const VEC_METHODS: [&str; 6] = ["push", "pop", "len", "clear", "reserve", "free"];

/// A statement or expression, for `walk_stmts`.
pub(crate) enum Node<'a> {
    S(&'a Stmt),
    E(&'a Expr),
}

/// Visit every statement and expression under `stmts`, parents first. The
/// matches are exhaustive, so a variant added later is a compile error here,
/// not a place the checks below cannot see.
pub(crate) fn walk_stmts<'a>(stmts: &'a [Stmt], f: &mut dyn FnMut(Node<'a>)) {
    for s in stmts {
        walk_stmt(s, f);
    }
}

fn walk_block<'a>(b: &'a Block, f: &mut dyn FnMut(Node<'a>)) {
    walk_stmts(&b.stmts, f);
}

fn walk_stmt<'a>(s: &'a Stmt, f: &mut dyn FnMut(Node<'a>)) {
    f(Node::S(s));
    match s {
        Stmt::Let { name: _, ty: _, init, cache_policy: _, zero_drift: _, bounds, vec_facts, span: _ } => {
            if let Some(e) = init {
                walk_expr(e, f);
            }
            if let Some(b) = bounds {
                walk_expr(&b.min, f);
                walk_expr(&b.max, f);
            }
            if let Some(v) = vec_facts {
                if let Some(e) = &v.min_len {
                    walk_expr(e, f);
                }
                if let Some((lo, hi)) = &v.elems {
                    walk_expr(lo, f);
                    walk_expr(hi, f);
                }
            }
        }
        Stmt::TypeAlias { .. } => {}
        Stmt::For { loop_var: _, start, end, step, body, invariant, is_uniform_branch: _, tile, prefetch_stride, span: _ } => {
            walk_expr(start, f);
            walk_expr(end, f);
            if let Some(e) = step {
                walk_expr(e, f);
            }
            if let Some(t) = tile {
                walk_expr(&t.block_m, f);
                walk_expr(&t.block_n, f);
                if let Some(k) = &t.block_k {
                    walk_expr(k, f);
                }
            }
            if let Some(p) = prefetch_stride {
                if let Some(e) = &p.stride {
                    walk_expr(e, f);
                }
            }
            if let Some(e) = invariant {
                walk_expr(e, f);
            }
            walk_block(body, f);
        }
        Stmt::Assign { target, value, span: _ } | Stmt::CompoundAssign { target, op: _, value, span: _ } => {
            walk_expr(target, f);
            walk_expr(value, f);
        }
        Stmt::Expr(e) => walk_expr(e, f),
        Stmt::Return(e, _) => {
            if let Some(e) = e {
                walk_expr(e, f);
            }
        }
        Stmt::Chisel(b, _) | Stmt::SafeBlock(b, _) | Stmt::GhostBlock(b, _) => walk_block(b, f),
        Stmt::If { condition, then_block, else_block, is_uniform_branch: _, span: _ } => {
            walk_expr(condition, f);
            walk_block(then_block, f);
            if let Some(b) = else_block {
                walk_block(b, f);
            }
        }
        Stmt::While { condition, body, invariant, max_iterations: _, is_uniform_branch: _, span: _ } => {
            walk_expr(condition, f);
            if let Some(e) = invariant {
                walk_expr(e, f);
            }
            walk_block(body, f);
        }
        Stmt::Break { .. } => {}
        Stmt::Match { scrutinee, arms, span: _ } => {
            walk_expr(scrutinee, f);
            for arm in arms {
                match &arm.pattern {
                    MatchPattern::Literal(e) => walk_expr(e, f),
                    MatchPattern::Ident(..) | MatchPattern::EnumVariant { .. } | MatchPattern::Wildcard(_) => {}
                }
                walk_expr(&arm.body, f);
            }
        }
        Stmt::ClockDomainBlock { clock, body, span: _ } => {
            walk_expr(clock, f);
            walk_block(body, f);
        }
        Stmt::CompileTimeAssert { condition, message: _, span: _ } => walk_expr(condition, f),
        Stmt::HintBlock { outputs: _, body, span: _ } => walk_block(body, f),
    }
}

fn walk_expr<'a>(e: &'a Expr, f: &mut dyn FnMut(Node<'a>)) {
    f(Node::E(e));
    match e {
        Expr::Ident(..)
        | Expr::IntLit(..)
        | Expr::FloatLit(..)
        | Expr::StringLit(..)
        | Expr::CharLit(..)
        | Expr::Path { .. }
        | Expr::BoolLit(..)
        | Expr::SelfLit(_)
        | Expr::ZeroInit(_) => {}
        Expr::Call { func, args, span: _ } | Expr::GenericCall { func, generic_args: _, args, span: _ } => {
            walk_expr(func, f);
            for a in args {
                walk_expr(a, f);
            }
        }
        Expr::Index { base, index, span: _ } => {
            walk_expr(base, f);
            walk_expr(index, f);
        }
        Expr::MemberAccess { base, member: _, span: _ } => walk_expr(base, f),
        Expr::BinaryOp { left, op: _, right, span: _ } => {
            walk_expr(left, f);
            walk_expr(right, f);
        }
        Expr::UnaryOp { op: _, operand, span: _ } => walk_expr(operand, f),
        Expr::BlockExpr(b, _) => walk_block(b, f),
        Expr::StructLit { name: _, fields, span: _ } => {
            for (_, v) in fields {
                walk_expr(v, f);
            }
        }
        Expr::Cast { expr, ty: _, span: _ } => walk_expr(expr, f),
    }
}

/// Whether `stmts` may assign `name` (or, with `mut_refs`, take
/// `&mut name`; or hide a write from this walk): every binding of the name
/// counts, shadowed or not. A vector passed as `&mut` keeps its binding (its
/// facts are `vf_call`'s), an integer may not.
pub(crate) fn may_assign(stmts: &[Stmt], name: &str, mut_refs: bool) -> bool {
    let mut hit = false;
    walk_stmts(stmts, &mut |n| match n {
        Node::S(Stmt::Assign { target: Expr::Ident(t, _), .. })
        | Node::S(Stmt::CompoundAssign { target: Expr::Ident(t, _), .. })
            if t == name =>
        {
            hit = true
        }
        Node::S(Stmt::HintBlock { outputs, .. }) if outputs.iter().any(|o| o == name) => hit = true,
        Node::S(Stmt::Chisel(..)) => hit = true,
        Node::E(Expr::UnaryOp { op: UnaryOp::Ref { mutable: true }, operand, .. })
            if mut_refs && matches!(&**operand, Expr::Ident(t, _) if t == name) =>
        {
            hit = true
        }
        _ => {}
    });
    hit
}

/// Whether `stmts` take the address of `name`, or of anything in it.
pub(crate) fn takes_address(stmts: &[Stmt], name: &str) -> bool {
    let mut hit = false;
    walk_stmts(stmts, &mut |n| {
        if let Node::E(Expr::UnaryOp { op: UnaryOp::Ref { .. }, operand, .. }) = n {
            hit |= TypeChecker::root_ident(operand).as_deref() == Some(name);
        }
    });
    hit
}

fn type_range(ty: &SmtInt) -> (i128, i128) {
    if ty.signed {
        (-(1i128 << (ty.bits - 1)), (1i128 << (ty.bits - 1)) - 1)
    } else {
        (0, (1i128 << ty.bits) - 1)
    }
}

/// The integer types an `@elems` vector may hold (a `U64` element can lie
/// outside the `i64` the checks compare in).
fn elems_type_ok(elem: &SemanticType) -> Option<SmtInt> {
    match elem {
        SemanticType::Primitive(p) if p != "U64" && p != "u64" => SmtInt::named(p),
        _ => None,
    }
}

impl TypeChecker {
    /// The constant range of atom `n`, for bounding a linear form. A range
    /// no value lies in bounds every form any way at all, so it is taken as
    /// no range: what it would prove is checked when the program runs.
    fn vf_atom_box(&self, n: &str) -> Option<(i128, i128)> {
        let b = match self.vf_param_box.get(n) {
            Some(b) => *b,
            None => {
                let iv = self.lookup_interval(n)?;
                (iv.min as i128, iv.max as i128)
            }
        };
        (b.0 <= b.1).then_some(b)
    }

    /// The first name in `e` whose range here holds no value, said for a
    /// fact. With every range sound the code here never runs, and a proof
    /// from that range would hold whatever it stated (`finish_index_facts`).
    pub(crate) fn empty_range_in(&self, e: &Expr) -> Option<String> {
        let mut found = None;
        walk_expr(e, &mut |n| {
            if let (None, Node::E(Expr::Ident(name, _))) = (&found, n) {
                if let Some(iv) = self.lookup_interval(name).filter(|iv| iv.min > iv.max) {
                    found = Some(format!(
                        "the range of `{}` here is [{}, {}]",
                        crate::lexical_scope::source_name(name),
                        iv.min,
                        iv.max
                    ));
                }
            }
        });
        found
    }

    /// The least value `l` can take.
    pub(crate) fn vf_box_lo(&self, l: &Lin) -> Option<i128> {
        let mut v = l.c;
        for (n, k) in &l.t {
            let (lo, hi) = self.vf_atom_box(n)?;
            v = v.checked_add(k.checked_mul(if *k > 0 { lo } else { hi })?)?;
        }
        Some(v)
    }

    /// The greatest value `l` can take.
    fn vf_box_hi(&self, l: &Lin) -> Option<i128> {
        let mut v = l.c;
        for (n, k) in &l.t {
            let (lo, hi) = self.vf_atom_box(n)?;
            v = v.checked_add(k.checked_mul(if *k > 0 { hi } else { lo })?)?;
        }
        Some(v)
    }

    /// `a >= b` for every value of the atoms.
    fn vf_ge(&self, a: &Lin, b: &Lin) -> bool {
        a.sub(b).and_then(|d| self.vf_box_lo(&d)).is_some_and(|v| v >= 0)
    }

    /// `r` lies inside `[lo, hi]` for every value of the atoms.
    fn vf_within(&self, r: &SymRange, lo: &Lin, hi: &Lin) -> bool {
        self.vf_ge(&r.lo, lo) && self.vf_ge(hi, &r.hi)
    }

    /// Every value of `r` fits `ty`.
    fn vf_fits(&self, r: &SymRange, ty: &SmtInt) -> bool {
        let (min, max) = type_range(ty);
        matches!((self.vf_box_lo(&r.lo), self.vf_box_hi(&r.hi)), (Some(lo), Some(hi)) if lo >= min && hi <= max)
    }

    /// The facts of the vector binding `name` names here.
    pub(crate) fn vf_vec(&self, name: &str) -> Option<&VecFactInfo> {
        let idx = self.find_var_scope_index(name)?;
        self.scopes[idx].symbols.get(name)?.vec_facts.as_ref()
    }

    fn vf_is_integer(ty: &SemanticType) -> bool {
        matches!(ty, SemanticType::Primitive(p) if Self::is_integer_primitive(p))
    }

    /// The range of `name`'s value here: its stored range, itself as an
    /// atom, or the constant interval the interval domain has for it.
    fn vf_sym_ident(&self, name: &str) -> Option<SymRange> {
        let idx = self.find_var_scope_index(name)?;
        let entry = self.scopes[idx].symbols.get(name)?;
        if !Self::vf_is_integer(&entry.ty) {
            return None;
        }
        if let Some(r) = &entry.sym {
            return Some(r.clone());
        }
        if idx > 0 && self.vf_atoms.contains(name) {
            return Some(SymRange::point(Lin::atom(name)));
        }
        // A range no value lies in bounds `name` any way at all: no range.
        let iv = entry.interval.filter(|iv| iv.min <= iv.max)?;
        Some(SymRange { lo: Lin::konst(iv.min as i128), hi: Lin::konst(iv.max as i128) })
    }

    /// The range of `e`'s value here, over atoms, or `None`.
    pub(crate) fn vf_sym(&self, e: &Expr) -> Option<SymRange> {
        self.vf_sym_in(e, None)
    }

    /// With `env`, `e` is a callee's parameter fact evaluated at a call:
    /// its names are the callee's parameters, given the arguments' ranges.
    /// The callee checked that these expressions cannot wrap
    /// (`vf_begin_function`), so no type is consulted.
    fn vf_sym_in(&self, e: &Expr, env: Option<&HashMap<String, SymRange>>) -> Option<SymRange> {
        let r = match e {
            Expr::IntLit(v, _) => return Some(SymRange::point(Lin::konst(*v as i128))),
            Expr::Ident(n, _) => {
                return match env {
                    Some(env) => env.get(n).cloned(),
                    None => self.vf_sym_ident(n),
                };
            }
            Expr::Index { base, .. } if env.is_none() => {
                let Expr::Ident(n, _) = &**base else { return None };
                return self.vf_vec(n)?.read.clone();
            }
            // `v.pop()` returns one of `v`'s elements.
            Expr::Call { func, args, .. } if env.is_none() && args.is_empty() => {
                let Expr::MemberAccess { base, member, .. } = &**func else { return None };
                let Expr::Ident(n, _) = &**base else { return None };
                if member != "pop" {
                    return None;
                }
                return self.vf_vec(n)?.read.clone();
            }
            Expr::Cast { expr, ty, .. } => {
                let target = match ty {
                    Type::Primitive(n, _) | Type::Ident(n, _) => SmtInt::named(n)?,
                    _ => return None,
                };
                let r = self.vf_sym_in(expr, env)?;
                if env.is_none() && !self.vf_fits(&r, &target) {
                    return None;
                }
                return Some(r);
            }
            Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } => {
                let r = self.vf_sym_in(operand, env)?;
                SymRange { lo: r.hi.scale(-1)?, hi: r.lo.scale(-1)? }
            }
            Expr::BinaryOp { left, op, right, .. } => {
                let l = self.vf_sym_in(left, env)?;
                let rr = self.vf_sym_in(right, env)?;
                let rk = rr.lo.as_const().filter(|k| rr.hi.as_const() == Some(*k));
                let lk = l.lo.as_const().filter(|k| l.hi.as_const() == Some(*k));
                let nonneg = |r: &SymRange| self.vf_box_lo(&r.lo).is_some_and(|v| v >= 0);
                match op {
                    BinaryOp::Add => SymRange { lo: l.lo.add(&rr.lo)?, hi: l.hi.add(&rr.hi)? },
                    BinaryOp::Sub => SymRange { lo: l.lo.sub(&rr.hi)?, hi: l.hi.sub(&rr.lo)? },
                    BinaryOp::Mul => {
                        let (x, k) = match (lk, rk) {
                            (_, Some(k)) => (&l, k),
                            (Some(k), None) => (&rr, k),
                            (None, None) => return None,
                        };
                        if k >= 0 {
                            SymRange { lo: x.lo.scale(k)?, hi: x.hi.scale(k)? }
                        } else {
                            SymRange { lo: x.hi.scale(k)?, hi: x.lo.scale(k)? }
                        }
                    }
                    // Truncating division is the floor for a non-negative
                    // dividend and a positive divisor.
                    BinaryOp::Div => {
                        let d = rk.filter(|d| *d > 0)?;
                        if !nonneg(&l) {
                            return None;
                        }
                        SymRange { lo: l.lo.floor_div(d)?, hi: l.hi.floor_div(d)? }
                    }
                    BinaryOp::Mod => {
                        let d = rk.filter(|d| *d > 0)?;
                        if !nonneg(&l) {
                            return None;
                        }
                        SymRange { lo: Lin::konst(0), hi: Lin::konst(d - 1) }
                    }
                    // `x >> k` of a non-negative `x` is `floor(x / 2^k)`,
                    // whichever shift the backend emits.
                    BinaryOp::Shr => {
                        let k = rk.filter(|k| (0..63).contains(k))?;
                        if !nonneg(&l) {
                            return None;
                        }
                        SymRange { lo: l.lo.floor_div(1 << k)?, hi: l.hi.floor_div(1 << k)? }
                    }
                    BinaryOp::Shl => {
                        let k = rk.filter(|k| (0..63).contains(k))?;
                        SymRange { lo: l.lo.scale(1 << k)?, hi: l.hi.scale(1 << k)? }
                    }
                    // `x ^ 1` is `x + 1` for an even `x` and `x - 1` for an
                    // odd one (two's complement keeps the parity): it is at
                    // least an even `lo`, and at most an odd `hi`.
                    BinaryOp::BitXor => {
                        let x = match (lk, rk) {
                            (_, Some(1)) => &l,
                            (Some(1), _) => &rr,
                            _ => return None,
                        };
                        let lo = if x.lo.parity() == Some(0) { x.lo.clone() } else { x.lo.add(&Lin::konst(-1))? };
                        let hi = if x.hi.parity() == Some(1) { x.hi.clone() } else { x.hi.add(&Lin::konst(1))? };
                        SymRange { lo, hi }
                    }
                    // `x & m`, `m >= 0`: in `[0, m]` for any `x`, and at most
                    // `x` for a non-negative one.
                    BinaryOp::BitAnd => {
                        let (x, m) = match (lk, rk) {
                            (_, Some(m)) if m >= 0 => (&l, m),
                            (Some(m), _) if m >= 0 => (&rr, m),
                            _ => return None,
                        };
                        if nonneg(x) && self.vf_box_hi(&x.hi).is_some_and(|h| h <= m) {
                            SymRange { lo: Lin::konst(0), hi: x.hi.clone() }
                        } else {
                            SymRange { lo: Lin::konst(0), hi: Lin::konst(m) }
                        }
                    }
                    _ => return None,
                }
            }
            _ => return None,
        };
        if env.is_some() {
            return Some(r);
        }
        // The operation must not wrap in the type the backend computes it in.
        // The same refusals as `eval_interval`: unsigned arithmetic, and a
        // 32-bit operation on an unsigned literal.
        let ty = self.smt_integer_type(e).ok()?;
        if !ty.signed || (ty.bits == 32 && Self::contains_unsigned_literal(e)) {
            return None;
        }
        if let Expr::BinaryOp { op: BinaryOp::Div | BinaryOp::Mod, left, right, .. } = e {
            self.smt_operand_types(left, right).ok()?;
        }
        self.vf_fits(&r, &ty).then_some(r)
    }

    // ── per function ─────────────────────────────────────────────

    /// Start of a function: find its atoms, install its parameters' facts,
    /// and check every use of a vector with facts and of a function with
    /// parameter facts. Called after the parameters are in scope.
    pub(crate) fn vf_begin_function(&mut self, f: &FuncDecl) {
        self.vf_atoms.clear();
        self.vf_param_box.clear();
        self.vf_let_fixed = false;
        self.vf_vec_fixed = false;

        let mut declared: HashMap<String, usize> = HashMap::new();
        let mut assigned: HashSet<String> = HashSet::new();
        let mut opaque = false;
        let mut fact_vecs: Vec<String> = Vec::new();
        for p in &f.params {
            *declared.entry(p.name.clone()).or_insert(0) += 1;
            if p.vec_facts.is_some() {
                fact_vecs.push(p.name.clone());
            }
        }
        walk_stmts(&f.body.stmts, &mut |n| match n {
            Node::S(Stmt::Let { name, vec_facts, .. }) => {
                *declared.entry(name.clone()).or_insert(0) += 1;
                if vec_facts.is_some() {
                    fact_vecs.push(name.clone());
                }
            }
            Node::S(Stmt::For { loop_var, .. }) => {
                *declared.entry(loop_var.clone()).or_insert(0) += 1;
                assigned.insert(loop_var.clone());
            }
            Node::S(Stmt::Match { arms, .. }) => {
                for arm in arms {
                    match &arm.pattern {
                        MatchPattern::Ident(n, _) => *declared.entry(n.clone()).or_insert(0) += 1,
                        MatchPattern::EnumVariant { bindings, .. } => {
                            for b in bindings {
                                *declared.entry(b.clone()).or_insert(0) += 1;
                            }
                        }
                        MatchPattern::Literal(_) | MatchPattern::Wildcard(_) => {}
                    }
                }
            }
            Node::S(Stmt::Assign { target: Expr::Ident(t, _), .. })
            | Node::S(Stmt::CompoundAssign { target: Expr::Ident(t, _), .. }) => {
                assigned.insert(t.clone());
            }
            Node::S(Stmt::HintBlock { outputs, .. }) => {
                opaque = true;
                assigned.extend(outputs.iter().cloned());
            }
            Node::S(Stmt::Chisel(..)) => opaque = true,
            Node::E(Expr::UnaryOp { op: UnaryOp::Ref { mutable: true }, operand, .. }) => {
                if let Expr::Ident(t, _) = &**operand {
                    assigned.insert(t.clone());
                }
            }
            _ => {}
        });
        if opaque && !fact_vecs.is_empty() {
            self.errors.push(format!(
                "Line {}: `{}` uses `@min_len`/`@elems` and contains a `chisel` or `@hint` block, \
                 whose writes these facts cannot follow.",
                f.span.line, f.name
            ));
        }
        if !opaque {
            for (n, c) in &declared {
                if *c == 1 && !assigned.contains(n) {
                    self.vf_atoms.insert(n.clone());
                }
            }
        }

        // Parameters: constant `@bounds` first (they bound the others).
        let has_param_facts = f.params.iter().any(|p| p.bounds.is_some() || p.vec_facts.is_some());
        if has_param_facts && !self.vf_fns.get(&f.name).is_some_and(|ps| ps == &f.params) {
            self.errors.push(format!(
                "Line {}: `@bounds`, `@min_len` and `@elems` on parameters are supported on \
                 top-level functions only, not on `{}`.",
                f.span.line, f.name
            ));
        }
        for p in &f.params {
            let Some(b) = &p.bounds else { continue };
            if assigned.contains(&p.name) {
                self.errors.push(format!(
                    "Line {}: parameter `{}` has `@bounds`, so it cannot be assigned in `{}`.",
                    p.span.line, p.name, f.name
                ));
                continue;
            }
            let ty = self.lookup_var(&p.name).cloned().unwrap_or(SemanticType::Unknown);
            let Some(ity) = (match &ty { SemanticType::Primitive(n) => SmtInt::named(n), _ => None }) else {
                self.errors.push(format!("Line {}: `@bounds` applies to an integer parameter.", p.span.line));
                continue;
            };
            let lo = self.vf_sym(&b.min).and_then(|r| r.lo.as_const().filter(|_| r.hi == r.lo));
            let hi = self.vf_sym(&b.max).and_then(|r| r.hi.as_const().filter(|_| r.hi == r.lo));
            if let (Some(lo), Some(hi)) = (lo, hi) {
                let (min, max) = type_range(&ity);
                if lo > hi || lo < min || hi > max {
                    self.errors.push(format!(
                        "Line {}: `@bounds({}, {})` on `{}` is empty or outside its type.",
                        p.span.line, lo, hi, p.name
                    ));
                    continue;
                }
                self.vf_param_box.insert(p.name.clone(), (lo, hi));
            }
        }
        for p in &f.params {
            let Some(b) = &p.bounds else { continue };
            if self.vf_param_box.contains_key(&p.name) || assigned.contains(&p.name) {
                continue;
            }
            match (self.vf_sym(&b.min), self.vf_sym(&b.max)) {
                // Empty for every value of the parameters in it: the body's
                // proofs would hold whatever they stated.
                (Some(lo), Some(hi)) if lo.lo.sub(&hi.hi).and_then(|d| self.vf_box_lo(&d)).is_some_and(|v| v >= 1) => {
                    self.errors.push(format!(
                        "Line {}: `@bounds({}, {})` on `{}` is empty: no value lies in it, so a proof \
                         from it would hold whatever it stated.",
                        p.span.line,
                        render(&b.min),
                        render(&b.max),
                        p.name
                    ))
                }
                (Some(lo), Some(hi)) => {
                    let r = SymRange { lo: lo.lo, hi: hi.hi };
                    self.vf_set_sym(&p.name, Some(r));
                }
                _ => self.errors.push(format!(
                    "Line {}: `@bounds({}, {})` on `{}`: each bound must be an integer expression \
                     of parameters with constant `@bounds` that cannot wrap.",
                    p.span.line,
                    render(&b.min),
                    render(&b.max),
                    p.name
                )),
            }
        }
        for p in &f.params {
            let Some(vf) = &p.vec_facts else { continue };
            let ty = self.lookup_var(&p.name).cloned().unwrap_or(SemanticType::Unknown);
            let mutable = match &ty {
                SemanticType::Reference { mutable, inner } if Self::typed_vec_elem(inner).is_some() => *mutable,
                _ => {
                    self.errors.push(format!(
                        "Line {}: `@min_len`/`@elems` apply to a `&Vec<T>` or `&mut Vec<T>` parameter, not `{}`.",
                        p.span.line, p.name
                    ));
                    continue;
                }
            };
            if let Some(info) = self.vf_facts_info(vf, &ty, mutable, &p.span) {
                self.vf_set_vec(&p.name, Some(info));
            }
        }

        self.vf_check_uses(&f.body.stmts, &fact_vecs);
    }

    fn vf_set_sym(&mut self, name: &str, r: Option<SymRange>) {
        if let Some(entry) = self.scopes.last_mut().and_then(|s| s.symbols.get_mut(name)) {
            entry.sym = r;
        }
    }

    fn vf_set_vec(&mut self, name: &str, v: Option<VecFactInfo>) {
        if let Some(entry) = self.scopes.last_mut().and_then(|s| s.symbols.get_mut(name)) {
            entry.vec_facts = v;
        }
    }

    /// The facts `vf` states, evaluated where the vector is declared.
    fn vf_facts_info(&mut self, vf: &VecFactsAttr, ty: &SemanticType, mutable: bool, span: &Span) -> Option<VecFactInfo> {
        let elem = Self::typed_vec_elem(ty)?;
        let min_len = match &vf.min_len {
            None => None,
            Some(e) => match self.vf_sym(e) {
                Some(r) if self.vf_box_lo(&r.lo).is_some() => Some(r.lo),
                _ => {
                    self.errors.push(format!(
                        "Line {}: `@min_len({})`: the length must be an integer expression of \
                         constants and of bindings declared once and never assigned, with known \
                         ranges, that cannot wrap.",
                        span.line,
                        render(e)
                    ));
                    return None;
                }
            },
        };
        let (read, write, shown) = match &vf.elems {
            None => (None, None, String::new()),
            Some((lo, hi)) => {
                let Some(ety) = elems_type_ok(&elem) else {
                    self.errors.push(format!(
                        "Line {}: `@elems` applies to a vector of I8, I16, I32, I64, U8, U16 or U32.",
                        span.line
                    ));
                    return None;
                };
                let (Some(l), Some(h)) = (self.vf_sym(lo), self.vf_sym(hi)) else {
                    self.errors.push(format!(
                        "Line {}: `@elems({}, {})`: each bound must be an integer expression of \
                         constants and of bindings declared once and never assigned, with known \
                         ranges, that cannot wrap.",
                        span.line,
                        render(lo),
                        render(hi)
                    ));
                    return None;
                };
                // No value lies in a range empty for every value of the
                // names in it, so a read's range would prove anything.
                if l.lo.sub(&h.hi).and_then(|d| self.vf_box_lo(&d)).is_some_and(|v| v >= 1) {
                    self.errors.push(format!(
                        "Line {}: `@elems({}, {})` is empty: no value lies in it, so a proof from it \
                         would hold whatever it stated.",
                        span.line,
                        render(lo),
                        render(hi)
                    ));
                    return None;
                }
                let read = SymRange { lo: l.lo.clone(), hi: h.hi.clone() };
                let write = SymRange { lo: l.hi.clone(), hi: h.lo.clone() };
                // A value proved in range must also fit the element, so the
                // store keeps it.
                if !self.vf_fits(&write, &ety) && self.vf_ge(&write.hi, &write.lo) {
                    self.errors.push(format!(
                        "Line {}: `@elems({}, {})` reaches outside the element type.",
                        span.line,
                        render(lo),
                        render(hi)
                    ));
                    return None;
                }
                (Some(read), Some(write), format!("[{}, {}]", render(lo), render(hi)))
            }
        };
        Some(VecFactInfo { min_len, read, write, shown, mutable })
    }

    /// Every use of a vector with facts is a use that cannot copy its handle,
    /// and every use of a function with parameter facts is a call.
    fn vf_check_uses(&mut self, stmts: &[Stmt], fact_vecs: &[String]) {
        if fact_vecs.is_empty() && self.vf_fact_fns.is_empty() {
            return;
        }
        let vecs: HashSet<&str> = fact_vecs.iter().map(|s| s.as_str()).collect();
        let fns = self.vf_fact_fns.clone();
        let mut seen: Vec<(String, Span)> = Vec::new();
        let mut allowed: HashSet<(usize, usize)> = HashSet::new();
        walk_stmts(stmts, &mut |n| {
            let Node::E(e) = n else { return };
            match e {
                Expr::Ident(name, span) if vecs.contains(name.as_str()) || fns.contains(name) => {
                    seen.push((name.clone(), span.clone()));
                }
                Expr::Index { base, .. } => {
                    if let Expr::Ident(_, s) = &**base {
                        allowed.insert((s.line, s.col));
                    }
                }
                Expr::Call { func, args, .. } => {
                    match &**func {
                        Expr::MemberAccess { base, member, .. } if VEC_METHODS.contains(&member.as_str()) => {
                            if let Expr::Ident(_, s) = &**base {
                                allowed.insert((s.line, s.col));
                            }
                        }
                        Expr::Ident(name, s) if fns.contains(name) => {
                            allowed.insert((s.line, s.col));
                        }
                        _ => {}
                    }
                    // Passed to a call, the vector itself or `&`/`&mut` of
                    // it: `vf_call` decides whether the parameter keeps the
                    // facts.
                    for a in args {
                        match a {
                            Expr::Ident(n, s) if vecs.contains(n.as_str()) => {
                                allowed.insert((s.line, s.col));
                            }
                            Expr::UnaryOp { op: UnaryOp::Ref { .. }, operand, .. } => {
                                if let Expr::Ident(n, s) = &**operand {
                                    if vecs.contains(n.as_str()) {
                                        allowed.insert((s.line, s.col));
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        });
        for (name, span) in seen {
            if allowed.contains(&(span.line, span.col)) {
                continue;
            }
            if fns.contains(&name) && !vecs.contains(name.as_str()) {
                self.errors.push(format!(
                    "Line {}: `{}` has parameter facts, so it can only be called directly.",
                    span.line, name
                ));
            } else {
                self.errors.push(format!(
                    "Line {}: `{}` carries `@min_len`/`@elems`, so it can only be indexed, have a \
                     method called on it, or be passed by reference to a call: a copy of a vector \
                     names the same vector, and could change it unchecked.",
                    span.line, name
                ));
            }
        }
    }

    // ── let ──────────────────────────────────────────────────────

    /// Before a `let` declares `name`: the initializer's range and the
    /// facts, evaluated where the initializer is (`let x = x + 1;` reads the
    /// outer `x`).
    pub(crate) fn vf_let_pre(
        &mut self,
        name: &str,
        ty: Option<&Type>,
        init: Option<&Expr>,
        vec_facts: Option<&VecFactsAttr>,
        span: &Span,
    ) -> (Option<SymRange>, Option<VecFactInfo>) {
        let fixed = std::mem::take(&mut self.vf_let_fixed);
        let vec_fixed = std::mem::take(&mut self.vf_vec_fixed);
        let resolved = ty.map(|t| self.resolve_type(t));
        let init_sym = if fixed { init.and_then(|e| self.vf_sym(e)) } else { None };
        // Stored converted to the declared type: only a range that fits it
        // survives the conversion.
        let init_sym = match (init_sym, &resolved) {
            (Some(r), Some(SemanticType::Primitive(p))) => match SmtInt::named(p) {
                Some(t) if self.vf_fits(&r, &t) => Some(r),
                _ => None,
            },
            (r, _) => r,
        };
        let Some(vf) = vec_facts else { return (init_sym, None) };
        let Some(vty) = resolved.filter(|t| Self::typed_vec_elem(t).is_some() && !matches!(t, SemanticType::Reference { .. })) else {
            self.errors.push(format!(
                "Line {}: `@min_len`/`@elems` apply to a typed vector, `let {}: Vec<T> = ...;`.",
                span.line, name
            ));
            return (init_sym, None);
        };
        if !vec_fixed {
            self.errors.push(format!(
                "Line {}: `{}` carries `@min_len`/`@elems`, so it cannot be assigned after its `let`.",
                span.line, name
            ));
            return (init_sym, None);
        }
        let mut info = self.vf_facts_info(vf, &vty, true, span);
        // A new vector: `Vec::new()` (empty) or `Vec::filled(n, x)`.
        let filled = match init {
            Some(Expr::Call { func, args, .. }) => match (&**func, args.as_slice()) {
                (Expr::Path { namespace, member, .. }, []) if namespace == "Vec" && member == "new" => Some(None),
                (Expr::Path { namespace, member, .. }, [n, x]) if namespace == "Vec" && member == "filled" => {
                    Some(Some((n, x)))
                }
                _ => None,
            },
            _ => None,
        };
        let Some(filled) = filled else {
            self.errors.push(format!(
                "Line {}: `{}` carries `@min_len`/`@elems`, so it must start as a new vector \
                 (`Vec::new()` or `Vec::filled(n, x)`): any other vector may be named elsewhere too.",
                span.line, name
            ));
            return (init_sym, None);
        };
        if let Some(i) = info.as_mut() {
            let what = format!("@min_len/@elems on `{}`", name);
            if let Some(m) = &i.min_len {
                let len = match filled {
                    None => Some(Lin::konst(0)),
                    Some((n, _)) => self.vf_sym(n).map(|r| r.lo),
                };
                let proved = len.as_ref().is_some_and(|l| self.vf_ge(l, m))
                    && vf.min_len.as_ref().is_some_and(|e| self.vf_sym(e).is_some_and(|r| len.as_ref().is_some_and(|l| self.vf_ge(l, &r.hi))));
                if proved {
                    self.fact("vec_facts", Status::Checked, span, span.line, what.clone(),
                        format!("the length is at least {}: the vector starts with that many elements, and nothing shrinks it", m.render()), 0);
                } else {
                    VEC_LEN_CHECKS.with(|s| s.borrow_mut().insert((span.line, span.col)));
                    self.fact("vec_facts", Status::RunTime, span, span.line, what.clone(),
                        "the length is checked against @min_len after the `let` when the program runs, and nothing shrinks it after".to_string(), 0);
                }
            }
            if let (Some(w), Some((_, x))) = (&i.write, filled) {
                if !self.vf_sym(x).is_some_and(|r| self.vf_within(&r, &w.lo, &w.hi)) {
                    self.errors.push(format!(
                        "Line {}: `Vec::filled`'s value must be proved inside `@elems{}`.",
                        span.line, i.shown
                    ));
                }
            }
        }
        (init_sym, info)
    }

    /// After the `let` declared `name` (in the current frame): record what
    /// `vf_let_pre` found, replacing whatever an earlier binding of the name
    /// in this frame left.
    pub(crate) fn vf_let_post(&mut self, name: &str, pre: (Option<SymRange>, Option<VecFactInfo>)) {
        self.vf_set_sym(name, pre.0);
        self.vf_set_vec(name, pre.1);
    }

    // ── uses ─────────────────────────────────────────────────────

    /// An index into typed vector `base`: proved in bounds, or not.
    /// Returns the proof's description.
    pub(crate) fn vf_index(&mut self, base: &Expr, index: &Expr, span: &Span) -> Option<String> {
        let Expr::Ident(name, _) = base else { return None };
        let m = self.vf_vec(name)?.min_len.clone()?;
        let r = self.vf_sym(index)?;
        let last = m.add(&Lin::konst(-1))?;
        if self.vf_ge(&r.lo, &Lin::konst(0)) && self.vf_ge(&last, &r.hi) {
            VEC_PROVED.with(|s| s.borrow_mut().insert((span.line, span.col)));
            Some(format!(
                "in bounds: the index lies in [{}, {}] and `{}` has at least {} elements, so no \
                 run-time check is emitted",
                r.lo.render(),
                r.hi.render(),
                crate::lexical_scope::source_name(name),
                m.render()
            ))
        } else {
            None
        }
    }

    /// `v.push(x)` (`key` the method's position) or `v[i] = x` (`key` the
    /// index's): a value stored into a vector with `@elems`.
    pub(crate) fn vf_store(&mut self, name: &str, value: &Expr, key: &Span) {
        let Some(info) = self.vf_vec(name).cloned() else { return };
        let Some(w) = &info.write else { return };
        let what = format!("`{}` keeps @elems{}", crate::lexical_scope::source_name(name), info.shown);
        if self.vf_sym(value).is_some_and(|r| self.vf_within(&r, &w.lo, &w.hi)) {
            self.fact("vec_facts", Status::Checked, key, key.line, what,
                "the value stored here is proved inside @elems".to_string(), 0);
        } else {
            VEC_ELEM_CHECKS.with(|s| s.borrow_mut().insert((key.line, key.col)));
            self.fact("vec_facts", Status::RunTime, key, key.line, what,
                "the value stored here is checked against @elems when the program runs".to_string(), 0);
        }
    }

    /// `v.pop()`, `v.clear()`, `v.free()` on a vector with `@min_len`.
    pub(crate) fn vf_method(&mut self, name: &str, member: &str, span: &Span) {
        let Some(info) = self.vf_vec(name) else { return };
        if info.min_len.is_some() && matches!(member, "pop" | "clear" | "free") {
            self.errors.push(format!(
                "Line {}: `{}` carries `@min_len`, so `{}` (which shrinks it) is refused.",
                span.line,
                crate::lexical_scope::source_name(name),
                member
            ));
        }
    }

    /// `v[i] op= x` on a vector with `@elems`.
    pub(crate) fn vf_compound_store(&mut self, target: &Expr, span: &Span) {
        if let Expr::Index { base, .. } = target {
            if let Expr::Ident(name, _) = &**base {
                if self.vf_vec(name).is_some_and(|i| i.write.is_some()) {
                    self.errors.push(format!(
                        "Line {}: `{}` carries `@elems`; write `v[i] = v[i] op x`, whose value is checked.",
                        span.line,
                        crate::lexical_scope::source_name(name)
                    ));
                }
            }
        }
    }

    /// Any call but a typed vector's method (`check_vec_method` and
    /// `vf_method` see those).
    pub(crate) fn vf_call_hook(&mut self, func: &Expr, args: &[Expr], span: &Span) {
        if let Expr::MemberAccess { base, .. } = func {
            if let Expr::Ident(n, _) = &**base {
                if self.lookup_var(n).is_some_and(|t| Self::typed_vec_elem(t).is_some()) {
                    return;
                }
            }
        }
        let fname = match func {
            Expr::Ident(n, _) => n.clone(),
            other => render(other),
        };
        self.vf_call(&fname, args, span);
    }

    /// A call `fname(args)`: the facts of each argument that is a vector with
    /// facts, and of each parameter with facts.
    pub(crate) fn vf_call(&mut self, fname: &str, args: &[Expr], span: &Span) {
        let params = self.vf_fns.get(fname).cloned();
        // The argument's vector binding and how it is passed.
        enum Pass {
            Shared,
            Mutable,
        }
        let vec_arg = |a: &Expr, tc: &TypeChecker| -> Option<(String, Pass)> {
            match a {
                Expr::Ident(n, _) => {
                    let ty = tc.lookup_var(n)?;
                    Self::typed_vec_elem(ty)?;
                    let mutable = match ty {
                        SemanticType::Reference { mutable, .. } => *mutable,
                        _ => true,
                    };
                    Some((n.clone(), if mutable { Pass::Mutable } else { Pass::Shared }))
                }
                Expr::UnaryOp { op: UnaryOp::Ref { mutable }, operand, .. } => match &**operand {
                    Expr::Ident(n, _) => {
                        Self::typed_vec_elem(tc.lookup_var(n)?)?;
                        Some((n.clone(), if *mutable { Pass::Mutable } else { Pass::Shared }))
                    }
                    _ => None,
                },
                _ => None,
            }
        };
        let mut mutable_args: Vec<String> = Vec::new();
        let mut all_args: Vec<String> = Vec::new();
        for a in args {
            if let Some((n, pass)) = vec_arg(a, self) {
                if self.vf_vec(&n).is_some() {
                    if matches!(pass, Pass::Mutable) {
                        mutable_args.push(n.clone());
                    }
                    all_args.push(n);
                }
            }
        }
        for n in &mutable_args {
            if all_args.iter().filter(|m| *m == n).count() > 1 {
                self.errors.push(format!(
                    "Line {}: `{}` carries facts and is passed twice to one call, once as `&mut`.",
                    span.line,
                    crate::lexical_scope::source_name(n)
                ));
            }
        }

        let Some(params) = params else {
            // A builtin or a function this module does not know: a vector
            // with facts may only be passed by shared reference.
            for a in args {
                if let Some((n, pass)) = vec_arg(a, self) {
                    let direct = matches!(a, Expr::Ident(..));
                    if self.vf_vec(&n).is_some() && (matches!(pass, Pass::Mutable) || direct) {
                        self.errors.push(format!(
                            "Line {}: `{}` carries facts, so it can only be passed to `{}` as `&{}`.",
                            span.line,
                            crate::lexical_scope::source_name(&n),
                            fname,
                            crate::lexical_scope::source_name(&n)
                        ));
                    }
                }
            }
            return;
        };
        if params.len() != args.len() {
            return; // the arity error is the type checker's
        }

        // The callee's parameters, as the arguments' ranges.
        let mut env: HashMap<String, SymRange> = HashMap::new();
        for (p, a) in params.iter().zip(args) {
            if let Some(r) = self.vf_sym(a) {
                env.insert(p.name.clone(), r);
            }
        }
        let mut unproven: HashSet<String> = HashSet::new();
        for (p, a) in params.iter().zip(args) {
            if let Some(b) = &p.bounds {
                let ok = match (self.vf_sym(a), self.vf_sym_in(&b.min, Some(&env)), self.vf_sym_in(&b.max, Some(&env))) {
                    (Some(r), Some(lo), Some(hi)) => self.vf_within(&r, &lo.hi, &hi.lo),
                    _ => false,
                };
                if !ok {
                    unproven.insert(p.name.clone());
                }
            }
            let arg = vec_arg(a, self);
            let caller = arg.as_ref().and_then(|(n, _)| self.vf_vec(n).cloned());
            let shown = arg.as_ref().map(|(n, _)| crate::lexical_scope::source_name(n).to_string()).unwrap_or_default();
            let param_mutable = matches!(self.resolve_type(&p.ty), SemanticType::Reference { mutable: true, .. });
            let direct = matches!(a, Expr::Ident(..));
            match (&p.vec_facts, &caller) {
                (None, None) => {}
                (None, Some(c)) => {
                    // Without facts on the parameter: only a shared one.
                    if param_mutable || (direct && !matches!(self.resolve_type(&p.ty), SemanticType::Reference { .. })) {
                        let _ = c;
                        self.errors.push(format!(
                            "Line {}: `{}` carries facts; `{}`'s parameter `{}` does not, so it may change it unchecked.",
                            span.line, shown, fname, p.name
                        ));
                    }
                }
                (Some(_), None) => {
                    self.errors.push(format!(
                        "Line {}: `{}`'s parameter `{}` has `@min_len`/`@elems`: pass a vector that carries them.",
                        span.line, fname, p.name
                    ));
                }
                (Some(pf), Some(c)) => {
                    if c.mutable != param_mutable && param_mutable {
                        // The type checker refuses `&` for `&mut`.
                        continue;
                    }
                    // `@elems`: the callee reads what the caller stored, and
                    // a `&mut` callee stores what the caller will read.
                    if let Some((plo, phi)) = &pf.elems {
                        let (lo, hi) = (self.vf_sym_in(plo, Some(&env)), self.vf_sym_in(phi, Some(&env)));
                        let reads = match (&c.read, &lo, &hi) {
                            (Some(r), Some(lo), Some(hi)) => self.vf_within(r, &lo.hi, &hi.lo),
                            _ => false,
                        };
                        let writes = !param_mutable
                            || match (&c.write, &lo, &hi) {
                                (Some(w), Some(lo), Some(hi)) => self.vf_ge(&lo.lo, &w.lo) && self.vf_ge(&w.hi, &hi.hi),
                                _ => false,
                            };
                        if !(reads && writes) {
                            self.errors.push(format!(
                                "Line {}: `{}`'s elements{} are not proved to fit `{}`'s `@elems({}, {})`{}.",
                                span.line,
                                shown,
                                if c.shown.is_empty() { " (no @elems)".to_string() } else { format!(" {}", c.shown) },
                                p.name,
                                render(plo),
                                render(phi),
                                if param_mutable { ", in both directions (it is `&mut`)" } else { "" }
                            ));
                        }
                    } else if param_mutable && c.write.is_some() {
                        self.errors.push(format!(
                            "Line {}: `{}` carries `@elems`; `{}`'s `&mut` parameter `{}` must carry the same.",
                            span.line, shown, fname, p.name
                        ));
                    }
                    if param_mutable && c.min_len.is_some() && pf.min_len.is_none() {
                        self.errors.push(format!(
                            "Line {}: `{}` carries `@min_len`; `{}`'s `&mut` parameter `{}` must carry one too.",
                            span.line, shown, fname, p.name
                        ));
                    }
                    if let Some(e) = &pf.min_len {
                        let ok = match (&c.min_len, self.vf_sym_in(e, Some(&env))) {
                            (Some(m), Some(r)) => self.vf_ge(m, &r.hi),
                            _ => false,
                        };
                        if !ok {
                            unproven.insert(p.name.clone());
                        }
                    }
                }
            }
        }
        if self.vf_fact_fns.contains(fname) {
            // A call checked twice proved a fact only if every check did.
            CALL_FACTS.with(|s| {
                let mut s = s.borrow_mut();
                let e = s.entry((span.line, span.col)).or_insert_with(|| (fname.to_string(), Some(HashSet::new())));
                if e.0 != fname {
                    e.1 = None;
                }
                if let Some(set) = &mut e.1 {
                    set.extend(unproven);
                }
            });
        }
    }
}
