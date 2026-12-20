//! The kernel barrier check (`verify_kernel_coherence`): a read and a write of
//! one buffer that no `barrier::sync()` orders.
//!
//! It follows control flow. The accesses made since the last barrier on some
//! path reach each point: the two sides of a branch are joined, and a loop is
//! run to a fixed point, so the accesses after a loop's last barrier meet the
//! next pass's accesses before its first one. A barrier is called redundant
//! only when no write comes before it (since the previous barrier, on any
//! path) and, with it taken away, no access before it meets one after it.
//!
//! It checks per buffer, not per address: it cannot see whether each thread
//! touches only its own elements, so a hazard on a buffer it follows by its
//! allocation (`shared_alloc_u32`, `SharedMemory::alloc`, a `SharedMemory<T>`
//! or `GlobalMemory<T>` parameter or local, and copies and offsets of them) is
//! a warning naming both lines. A hazard on a kernel parameter the checker
//! types as a `ptr`, a `[T; N]` or a `SmemLayout` tile is refused, as before.

use super::{SemanticType, TypeChecker};
use crate::ast::*;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// The key of a shared access whose allocation the check cannot name.
const MAY_ALIAS: &str = "*shared-memory-may-alias*";

/// Built-ins that write the buffer given as their first argument. An atomic
/// is a write: an atomic and a plain read of one buffer that no barrier
/// orders are a hazard (two atomics are not, as no two writes are paired).
const FIRST_ARG_WRITERS: &[&str] = &[
    "store",
    "store_v4",
    "st_global_v4_f32",
    "GlobalMemory::store_v4",
    "GlobalMemory::st_v4",
    "BlockTile::store",
    "tile_store",
    "block_tile_store",
    "block_ptr2d_store",
    "block_ptr2d_store_v4",
    "block_ptr3d_store",
    "block_ptr3d_store_v4",
    "atomic_add",
    "atomic_max",
];

/// More passes than any loop nest needs to reach its fixed point; past it the
/// kernel is refused rather than half checked.
const PASS_LIMIT: usize = 64;

/// How a hazard on a buffer is reported.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    /// A kernel parameter typed `ptr`, `[T; N]` or `SmemLayout`: refused.
    Typed,
    /// A `shared_alloc_u32` address, or one the check cannot name.
    Raw,
    /// A `SharedMemory::alloc` result or a `SharedMemory<T>` value.
    Shared,
    /// A `GlobalMemory<T>` value.
    Global,
}

fn class(key: &str) -> Class {
    if key == MAY_ALIAS || key.starts_with("shared_alloc_u32@") {
        Class::Raw
    } else if key.starts_with("global:") {
        Class::Global
    } else if key.starts_with("shared:") || key.starts_with("SharedMemory::alloc@") {
        Class::Shared
    } else {
        Class::Typed
    }
}

/// The name a message gives a buffer.
fn label(key: &str) -> &str {
    key.strip_prefix("global:")
        .or_else(|| key.strip_prefix("shared:"))
        .unwrap_or(key)
}

/// Whether accesses under the two keys can touch the same memory. An address
/// the check cannot name is shared memory (`shared_store_v4` and
/// `shared_load_v4` take only those), so it meets every buffer but a global one.
fn keys_meet(a: &str, b: &str) -> bool {
    a == b
        || (a == MAY_ALIAS && class(b) != Class::Global)
        || (b == MAY_ALIAS && class(a) != Class::Global)
}

pub(super) fn is_shared_resource(ty: &SemanticType) -> bool {
    match ty {
        SemanticType::Array { .. } => true,
        SemanticType::SharedMemoryTile { .. } => true,
        SemanticType::GlobalMemory(_) => true,
        SemanticType::Primitive(name) => name == "ptr",
        _ => false,
    }
}

/// What a name in a kernel stands for.
#[derive(Clone, PartialEq, Eq, Debug)]
enum Binding {
    /// A `shared_alloc_u32` address: the allocation's key, or `MAY_ALIAS`.
    /// `shared_store_v4` and `shared_load_v4` access memory through it.
    Address(String),
    /// A buffer accessed by element (`X[i]`, `load`, `store`, ...): the key of
    /// every buffer it can be (more than one after a branch or a loop).
    Buffer(BTreeSet<String>),
    /// A local that is neither; it hides a parameter of the same name.
    Local,
}

fn one(key: String) -> Binding {
    Binding::Buffer(BTreeSet::from([key]))
}

fn join_binding(a: Option<&Binding>, b: Option<&Binding>) -> Binding {
    let local = Binding::Local;
    let (a, b) = (a.unwrap_or(&local), b.unwrap_or(&local));
    match (a, b) {
        _ if a == b => a.clone(),
        (Binding::Buffer(x), Binding::Buffer(y)) => Binding::Buffer(x.union(y).cloned().collect()),
        // A buffer on one path and something else on the other: any buffer.
        (Binding::Buffer(x), _) | (_, Binding::Buffer(x)) => {
            let mut keys = x.clone();
            keys.insert(MAY_ALIAS.into());
            Binding::Buffer(keys)
        }
        // Two addresses, or an address and a plain value: any allocation.
        _ => Binding::Address(MAY_ALIAS.into()),
    }
}

/// One read or write of a buffer.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct Access {
    line: usize,
    col: usize,
    key: String,
    write: bool,
}

#[derive(Clone, PartialEq, Debug)]
struct State {
    /// The accesses since the last barrier on some path here; `None` where
    /// no path reaches (after a `return` or a `break`).
    open: Option<BTreeSet<Access>>,
    bindings: HashMap<String, Binding>,
}

fn join(a: State, b: State) -> State {
    match (a.open, b.open) {
        (None, open) => State { open, bindings: b.bindings },
        (open, None) => State { open, bindings: a.bindings },
        (Some(x), Some(y)) => {
            let mut bindings = HashMap::new();
            for name in a.bindings.keys().chain(b.bindings.keys()) {
                if !bindings.contains_key(name) {
                    bindings.insert(name.clone(), join_binding(a.bindings.get(name), b.bindings.get(name)));
                }
            }
            State { open: Some(x.union(&y).cloned().collect()), bindings }
        }
    }
}

struct Analyzer<'a> {
    checker: &'a TypeChecker,
    state: State,
    /// For each block being walked, the bindings its `let`s hide.
    scopes: Vec<HashMap<String, Option<Binding>>>,
    /// The states that reach a `break` of each enclosing loop.
    breaks: Vec<Vec<State>>,
    /// A barrier treated as absent (the redundancy check).
    ignored: Option<(usize, usize)>,
    /// Each (read, write) pair of one buffer that no barrier orders.
    pairs: BTreeSet<(Access, Access)>,
    /// Each barrier reached, and whether a write was open at it.
    barriers: BTreeMap<(usize, usize), bool>,
    /// The accesses open at the ignored barrier, and whether one of them
    /// met an access after it.
    crossed: BTreeSet<Access>,
    crossing: bool,
    converged: bool,
}

impl<'a> Analyzer<'a> {
    fn run(checker: &'a TypeChecker, kernel: &KernelDecl, ignored: Option<(usize, usize)>) -> Self {
        let mut bindings = HashMap::new();
        for param in &kernel.params {
            if let Type::Generic { base, .. } = &param.ty {
                match base.as_str() {
                    "GlobalMemory" => {
                        bindings.insert(param.name.clone(), one(format!("global:{}", param.name)));
                    }
                    "SharedMemory" => {
                        bindings.insert(param.name.clone(), one(format!("shared:{}", param.name)));
                    }
                    _ => {}
                }
            }
        }
        let mut analyzer = Analyzer {
            checker,
            state: State { open: Some(BTreeSet::new()), bindings },
            scopes: Vec::new(),
            breaks: Vec::new(),
            ignored,
            pairs: BTreeSet::new(),
            barriers: BTreeMap::new(),
            crossed: BTreeSet::new(),
            crossing: false,
            converged: true,
        };
        analyzer.block(&kernel.body);
        analyzer
    }

    /// A parameter the checker types as a `ptr`, a `[T; N]` or a tile (the
    /// checker's scope holds only the kernel's parameters by now; every local
    /// is in `bindings`).
    fn typed_param(&self, name: &str) -> bool {
        !self.state.bindings.contains_key(name)
            && self.checker.lookup_var(name).map_or(false, is_shared_resource)
    }

    fn record(&mut self, key: String, write: bool, span: &Span) {
        let Some(open) = self.state.open.as_mut() else { return };
        let access = Access { line: span.line, col: span.col, key, write };
        for other in open.iter() {
            // A read and a write on one line are one statement's update, as before.
            if other.line != access.line && other.write != access.write && keys_meet(&other.key, &access.key) {
                let pair = if access.write {
                    (other.clone(), access.clone())
                } else {
                    (access.clone(), other.clone())
                };
                self.pairs.insert(pair);
                self.crossing |= self.crossed.contains(other);
            }
        }
        open.insert(access);
    }

    fn bind(&mut self, name: &str, binding: Binding, declaration: bool) {
        if declaration {
            let previous = self.state.bindings.get(name).cloned();
            if let Some(scope) = self.scopes.last_mut() {
                scope.entry(name.to_string()).or_insert(previous);
            }
        }
        self.state.bindings.insert(name.to_string(), binding);
    }

    /// What a value names: an address, a buffer, or nothing (`None`).
    fn binding_of(&self, expr: &Expr) -> Option<Binding> {
        match expr {
            Expr::Ident(name, _) => match self.state.bindings.get(name) {
                Some(Binding::Local) => None,
                Some(binding) => Some(binding.clone()),
                None if self.typed_param(name) => Some(one(name.clone())),
                None => None,
            },
            Expr::Cast { expr, .. } => self.binding_of(expr),
            Expr::BinaryOp { left, right, .. } => self.binding_of(left).or_else(|| self.binding_of(right)),
            Expr::Call { func, span, .. } if matches!(&**func, Expr::Ident(n, _) if n == "shared_alloc_u32") => {
                Some(Binding::Address(format!("shared_alloc_u32@{}:{}", span.line, span.col)))
            }
            Expr::GenericCall { func, span, .. } if is_shared_alloc(func) => {
                Some(one(format!("SharedMemory::alloc@{}:{}", span.line, span.col)))
            }
            _ => None,
        }
    }

    /// The buffers an expression in an access position names.
    fn buffer_keys(&self, expr: &Expr) -> Option<BTreeSet<String>> {
        match self.binding_of(expr)? {
            Binding::Buffer(keys) => Some(keys),
            _ => None,
        }
    }

    /// A read or write of the buffer `expr` names, or of whatever it reads.
    fn access(&mut self, expr: &Expr, write: bool) {
        if self.buffer_keys(expr).is_none() {
            return self.collect(expr, write);
        }
        match expr {
            Expr::Cast { expr: inner, .. } => self.access(inner, write),
            // An offset from a buffer: the buffer is accessed, the offset read.
            Expr::BinaryOp { left, right, .. } => {
                if self.buffer_keys(left).is_some() {
                    self.access(left, write);
                    self.collect(right, false);
                } else {
                    self.collect(left, false);
                    self.access(right, write);
                }
            }
            _ => {
                let span = expr.span();
                for key in self.buffer_keys(expr).unwrap_or_default() {
                    self.record(key, write, &span);
                }
            }
        }
    }

    fn shared_access_key(&self, expr: &Expr) -> String {
        match self.binding_of(expr) {
            Some(Binding::Address(key)) => key,
            _ => MAY_ALIAS.into(),
        }
    }

    fn collect(&mut self, expr: &Expr, write: bool) {
        match expr {
            // A bare name is an access only for a typed parameter (as before);
            // a followed buffer is accessed where it is indexed or passed.
            Expr::Ident(name, span) => {
                if self.typed_param(name) {
                    self.record(name.clone(), write, span);
                }
            }
            Expr::Index { base, index, .. } => {
                self.access(base, write);
                self.collect(index, false);
            }
            Expr::MemberAccess { base, .. } => self.collect(base, write),
            Expr::BinaryOp { left, right, .. } => {
                self.collect(left, false);
                self.collect(right, false);
            }
            Expr::UnaryOp { operand, .. } => self.collect(operand, write),
            // A conversion reads its operand.
            Expr::Cast { expr: operand, .. } => self.collect(operand, false),
            Expr::Call { func, args, span } => self.call(func, args, span),
            Expr::GenericCall { func, args, .. } => {
                if !is_shared_alloc(func) {
                    self.collect(func, false);
                }
                for arg in args {
                    self.access(arg, false);
                }
            }
            Expr::StructLit { fields, .. } => {
                for (_, field) in fields {
                    self.collect(field, false);
                }
            }
            Expr::BlockExpr(block, _) => self.block(block),
            _ => {}
        }
    }

    fn call(&mut self, func: &Expr, args: &[Expr], span: &Span) {
        let name = match func {
            Expr::Ident(name, _) => name.clone(),
            Expr::Path { namespace, member, .. } => format!("{namespace}::{member}"),
            _ => {
                self.collect(func, false);
                for arg in args {
                    self.access(arg, false);
                }
                return;
            }
        };
        match name.as_str() {
            "cp_async" if args.len() >= 2 => {
                self.access(&args[0], false);
                self.access(&args[1], true);
                for arg in &args[2..] {
                    self.access(arg, false);
                }
            }
            "shared_store_v4" | "shared_load_v4" if !args.is_empty() => {
                let write = name == "shared_store_v4";
                if self.buffer_keys(&args[0]).is_some() {
                    self.access(&args[0], write);
                } else {
                    let key = self.shared_access_key(&args[0]);
                    self.record(key, write, span);
                }
                for arg in &args[1..] {
                    self.access(arg, false);
                }
            }
            n if FIRST_ARG_WRITERS.contains(&n) && !args.is_empty() => {
                self.access(&args[0], true);
                for arg in &args[1..] {
                    self.access(arg, false);
                }
            }
            _ => {
                for arg in args {
                    self.access(arg, false);
                }
            }
        }
    }

    fn block(&mut self, block: &Block) {
        self.scopes.push(HashMap::new());
        for stmt in &block.stmts {
            self.stmt(stmt);
        }
        if let Some(hidden) = self.scopes.pop() {
            for (name, previous) in hidden {
                match previous {
                    Some(binding) => self.state.bindings.insert(name, binding),
                    None => self.state.bindings.remove(&name),
                };
            }
        }
    }

    fn barrier(&mut self, span: &Span) {
        let at = (span.line, span.col);
        if self.ignored == Some(at) {
            if let Some(open) = &self.state.open {
                self.crossed.extend(open.iter().cloned());
            }
            return;
        }
        if let Some(open) = &self.state.open {
            let wrote = open.iter().any(|access| access.write);
            *self.barriers.entry(at).or_insert(false) |= wrote;
            self.state.open = Some(BTreeSet::new());
        }
    }

    /// A loop whose body runs any number of times: the body is walked from
    /// the join of the entry and the end of the previous pass until that
    /// join stops growing.
    fn run_loop(&mut self, condition: Option<&Expr>, body: &Block) {
        let entry = self.state.clone();
        self.breaks.push(Vec::new());
        let mut head = entry.clone();
        let mut fixed = false;
        for _ in 0..PASS_LIMIT {
            self.state = head.clone();
            if let Some(condition) = condition {
                self.collect(condition, false);
            }
            self.block(body);
            let next = join(entry.clone(), self.state.clone());
            if next == head {
                fixed = true;
                break;
            }
            head = next;
        }
        if !fixed {
            self.converged = false;
        }
        self.state = head;
        if let Some(condition) = condition {
            self.collect(condition, false);
        }
        for mut state in self.breaks.pop().unwrap_or_default() {
            // Names declared inside the loop end with it.
            state.bindings.retain(|name, _| self.state.bindings.contains_key(name));
            self.state = join(self.state.clone(), state);
        }
    }

    fn stmt(&mut self, stmt: &Stmt) {
        if self.state.open.is_none() {
            return; // no path reaches it
        }
        match stmt {
            Stmt::Let { name, ty, init, span, .. } => {
                if let Some(init) = init {
                    self.collect(init, false);
                }
                let binding = init
                    .as_ref()
                    .and_then(|init| self.binding_of(init))
                    .or_else(|| declared_buffer(ty.as_ref(), name, span))
                    .unwrap_or(Binding::Local);
                self.bind(name, binding, true);
            }
            Stmt::Assign { target, value, .. } => {
                self.collect(value, false);
                self.collect(target, true);
                if let Expr::Ident(name, _) = target {
                    let binding = match (self.binding_of(value), self.state.bindings.get(name)) {
                        (Some(binding), _) => Some(binding),
                        // A buffer given a value the check cannot name: any buffer.
                        (None, Some(Binding::Buffer(_))) => Some(one(MAY_ALIAS.into())),
                        (None, Some(_)) => Some(Binding::Local),
                        (None, None) => None,
                    };
                    if let Some(binding) = binding {
                        self.bind(name, binding, false);
                    }
                }
            }
            // `x[i] += v` reads and writes `x[i]` (it was read only).
            Stmt::CompoundAssign { target, value, .. } => {
                self.collect(target, false);
                self.collect(value, false);
                self.collect(target, true);
            }
            Stmt::Expr(expr) => {
                if is_barrier(expr) {
                    self.barrier(&expr.span());
                } else {
                    self.collect(expr, false);
                }
            }
            Stmt::For { loop_var, start, end, step, body, .. } => {
                self.collect(start, false);
                self.collect(end, false);
                if let Some(step) = step {
                    self.collect(step, false);
                }
                self.scopes.push(HashMap::new());
                self.bind(loop_var, Binding::Local, true);
                self.run_loop(None, body);
                if let Some(hidden) = self.scopes.pop() {
                    for (name, previous) in hidden {
                        match previous {
                            Some(binding) => self.state.bindings.insert(name, binding),
                            None => self.state.bindings.remove(&name),
                        };
                    }
                }
            }
            Stmt::While { condition, body, .. } => self.run_loop(Some(condition), body),
            Stmt::If { condition, then_block, else_block, .. } => {
                self.collect(condition, false);
                let entry = self.state.clone();
                self.block(then_block);
                let after_then = std::mem::replace(&mut self.state, entry);
                if let Some(else_block) = else_block {
                    self.block(else_block);
                }
                self.state = join(after_then, self.state.clone());
            }
            Stmt::Match { scrutinee, arms, .. } => {
                self.collect(scrutinee, false);
                let entry = self.state.clone();
                // No arm may match: the entry goes on too.
                let mut out = entry.clone();
                for arm in arms {
                    self.state = entry.clone();
                    self.collect(&arm.body, false);
                    out = join(out, self.state.clone());
                }
                self.state = out;
            }
            Stmt::Return(value, _) => {
                if let Some(value) = value {
                    self.collect(value, false);
                }
                self.state.open = None;
            }
            Stmt::Break { .. } => {
                let state = self.state.clone();
                if let Some(breaks) = self.breaks.last_mut() {
                    breaks.push(state);
                }
                self.state.open = None;
            }
            Stmt::SafeBlock(block, _)
            | Stmt::Chisel(block, _)
            | Stmt::GhostBlock(block, _)
            | Stmt::HintBlock { body: block, .. } => self.block(block),
            Stmt::ClockDomainBlock { clock, body, .. } => {
                self.collect(clock, false);
                self.block(body);
            }
            Stmt::CompileTimeAssert { condition, .. } => self.collect(condition, false),
            Stmt::TypeAlias { .. } => {}
        }
    }
}

fn is_shared_alloc(func: &Expr) -> bool {
    matches!(func, Expr::Path { namespace, member, .. } if namespace == "SharedMemory" && member == "alloc")
}

fn is_barrier(expr: &Expr) -> bool {
    match expr {
        Expr::Path { namespace, member, .. } => namespace == "barrier" && member == "sync",
        Expr::Call { func, .. } => match &**func {
            Expr::Path { namespace, member, .. } => namespace == "barrier" && member == "sync",
            Expr::Ident(name, _) => name == "membar" || name == "barrier_sync",
            _ => false,
        },
        _ => false,
    }
}

/// The pairs split into groups that share no access, in the order of their
/// first access.
fn groups(pairs: &BTreeSet<(Access, Access)>) -> Vec<Vec<(Access, Access)>> {
    let accesses: Vec<&Access> = pairs
        .iter()
        .flat_map(|(r, w)| [r, w])
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let index = |a: &Access| accesses.binary_search(&a).unwrap_or(0);
    let mut parent: Vec<usize> = (0..accesses.len()).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for (r, w) in pairs {
        let (a, b) = (root(&mut parent, index(r)), root(&mut parent, index(w)));
        parent[a.max(b)] = a.min(b);
    }
    let mut by_root: BTreeMap<usize, Vec<(Access, Access)>> = BTreeMap::new();
    for pair in pairs {
        let at = root(&mut parent, index(&pair.0));
        by_root.entry(at).or_default().push(pair.clone());
    }
    by_root.into_values().collect()
}

/// A local declared as a buffer whose value the check cannot name.
fn declared_buffer(ty: Option<&Type>, name: &str, span: &Span) -> Option<Binding> {
    let Some(Type::Generic { base, .. }) = ty else { return None };
    let at = format!("{}@{}:{}", name, span.line, span.col);
    match base.as_str() {
        "GlobalMemory" => Some(one(format!("global:{at}"))),
        "SharedMemory" | "SmemLayout" => Some(one(format!("shared:{at}"))),
        _ => None,
    }
}

impl TypeChecker {
    pub(super) fn verify_kernel_coherence(&mut self, kernel: &KernelDecl) {
        let found = Analyzer::run(self, kernel, None);
        if !found.converged {
            self.errors.push(format!(
                "Line {}: [Coherence Hazard] the barrier check of kernel `{}` did not reach a fixed point in {} passes over a loop; the kernel is refused rather than half checked.",
                kernel.span.line, kernel.name, PASS_LIMIT
            ));
            return;
        }
        // A barrier is redundant when no write is open at it (a write
        // before it may be ordered before another write after it, which
        // this check does not pair) and, with it taken away, no access open
        // at it meets one after it.
        let mut redundant = Vec::new();
        for (&at, &wrote) in &found.barriers {
            if !wrote {
                let without = Analyzer::run(self, kernel, Some(at));
                if without.converged && !without.crossing {
                    redundant.push(at.0);
                }
            }
        }

        // One message for each group of accesses that meet one another (the
        // pairs that share an access, such as every read and every write of
        // one in-place update), naming one pair: a refused one first (a
        // hazard on a typed buffer is not reported as the weaker raw-handle
        // one), then the earliest read with the write to its own buffer,
        // then the earliest write.
        for group in groups(&found.pairs) {
            let refused = |(r, w): &(Access, Access)| r.key == w.key && class(&r.key) == Class::Typed;
            let Some((read, write)) = group
                .iter()
                .min_by_key(|pair| {
                    let (r, w) = pair;
                    (!refused(pair), r.line, r.col, w.key != r.key, w.line, w.col, w.key.clone())
                })
                .cloned()
            else {
                continue;
            };
            let second_line = std::cmp::max(read.line, write.line);
            let untracked = read.key == MAY_ALIAS || write.key == MAY_ALIAS;
            let name = if untracked { "an untracked shared-memory handle" } else { label(&read.key) };
            let lines: BTreeSet<usize> = group
                .iter()
                .flat_map(|(r, w)| [r.line, w.line])
                .collect();
            let more = match group.len() - 1 {
                0 => String::new(),
                n => format!(
                    ", nor are {} more pair{} among lines {}",
                    n,
                    if n == 1 { "" } else { "s" },
                    lines.iter().map(|l| l.to_string()).collect::<Vec<_>>().join(", ")
                ),
            };
            if refused(&(read.clone(), write.clone())) {
                self.errors.push(format!(
                    "Line {}: [Coherence Hazard] Read-After-Write (or Write-After-Read) hazard detected on shared/global memory `{}`. Accesses at line {} and line {} are not separated by a `barrier::sync()`{}.",
                    second_line, name, read.line, write.line, more
                ));
                continue;
            }
            let warning = if !untracked && class(&read.key) == Class::Global {
                format!(
                    "Line {}: [Coherence Hazard] possible Read-After-Write (or Write-After-Read) hazard on global memory `{}`: accesses at line {} and line {} are not separated by a `barrier::sync()`{}. Not refused: this check is per buffer and cannot see whether each thread touches only its own elements, and a barrier orders only the threads of one block.",
                    second_line, name, read.line, write.line, more
                )
            } else {
                format!(
                    "Line {}: [Coherence Hazard] possible Read-After-Write (or Write-After-Read) hazard on shared memory `{}`: accesses at line {} and line {} are not separated by a `barrier::sync()`{}. Not refused: this check is per buffer and cannot see whether each thread touches only its own elements.",
                    second_line, name, read.line, write.line, more
                )
            };
            println!("    [Warning] {}", warning);
            self.warnings.push(warning);
        }

        for line in redundant {
            let warning = format!(
                "Line {}: [Barrier Optimization] Redundant barrier synchronization. No write comes before it since the previous barrier, and no read before it meets a write after it.",
                line
            );
            println!("    [Warning] {}", warning);
            self.warnings.push(warning);
        }
    }
}
