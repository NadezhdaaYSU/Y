// ============================================================
//  Y  —  Semantic Type Checker
//  type_checker.rs
//
//  The core brain of Y's safety guarantees.
//  Traverses AST, enforces Fragment roles (A vs B vs C),
//  manages linear memory obligations, and runs the
//  0-Bank-Conflict math prover.
// ============================================================


use crate::ast::*;
use crate::bank_conflict::{BankConflictProver, SmemLayout as ProverLayout, SwizzlePattern};
use crate::guarantees::{render, Assumption, Fact, Guarantees, ItemRange, Status};
use crate::linear_tracker::LinearTracker;
use std::collections::HashMap;
use std::process::{Command, Stdio};
use std::io::Write;

thread_local! {
    /// Set while `crate::generics` runs the checker only to learn what each
    /// call of a generic function binds its type parameters to: no solver
    /// runs (`run_z3` declines) and nothing is printed (`say!`).
    static DISCOVERY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn in_discovery() -> bool {
    DISCOVERY.with(|d| d.get())
}

/// Holds the discovery mode on (see `DISCOVERY`) until it is dropped.
pub(crate) struct DiscoveryGuard;

impl DiscoveryGuard {
    pub(crate) fn new() -> Self {
        DISCOVERY.with(|d| d.set(true));
        DiscoveryGuard
    }
}

impl Drop for DiscoveryGuard {
    fn drop(&mut self) {
        DISCOVERY.with(|d| d.set(false));
    }
}

/// `println!`, except while the checker only works out generic calls.
macro_rules! say {
    ($($t:tt)*) => {
        if !$crate::type_checker::in_discovery() {
            println!($($t)*);
        }
    };
}

mod equality;
mod live_values;
mod vec_facts;
use vec_facts::{SymRange, VecFactInfo};
mod intervals;
mod coherence;
use intervals::{is_interval, is_tribool};

thread_local! {
    pub static SAFE_INDICES: std::cell::RefCell<std::collections::HashSet<(usize, usize)>> = std::cell::RefCell::new(std::collections::HashSet::new());
    pub static INDEX_ARRAY_SIZES: std::cell::RefCell<std::collections::HashMap<(usize, usize), usize>> = std::cell::RefCell::new(std::collections::HashMap::new());
    pub static INDEX_SWIZZLES: std::cell::RefCell<std::collections::HashMap<(usize, usize), SwizzlePattern>> = std::cell::RefCell::new(std::collections::HashMap::new());
    /// `let`s whose `@bounds(min, max)` the checker could not prove, by the
    /// `let`'s (line, col): every backend that lowers one tests the stored
    /// value against `(min, max)` and stops the program outside it.
    pub static RUNTIME_BOUNDS: std::cell::RefCell<std::collections::HashMap<(usize, usize), (i64, i64)>> = std::cell::RefCell::new(std::collections::HashMap::new());
    /// Typed vector indexes proved in bounds (`vec_facts.rs`), by the
    /// index's (line, col): the LLVM backend emits no check there.
    pub static VEC_PROVED: std::cell::RefCell<std::collections::HashSet<(usize, usize)>> = std::cell::RefCell::new(std::collections::HashSet::new());
    /// Stores into an `@elems` vector not proved in range, by the `push`'s
    /// method or the assigned index's (line, col): checked when they run.
    pub static VEC_ELEM_CHECKS: std::cell::RefCell<std::collections::HashSet<(usize, usize)>> = std::cell::RefCell::new(std::collections::HashSet::new());
    /// `@min_len` `let`s not proved, by the `let`'s (line, col): the length
    /// is checked after the `let` when the program runs.
    pub static VEC_LEN_CHECKS: std::cell::RefCell<std::collections::HashSet<(usize, usize)>> = std::cell::RefCell::new(std::collections::HashSet::new());
    /// Calls of functions with parameter facts, by the call's (line, col):
    /// the callee, and the parameters whose `@bounds` or `@min_len` the call
    /// did not prove (`None` if two callees share the position). The backend
    /// checks those at the call, and a function needs no checks on entry
    /// when every reference to it in the module is such a call.
    pub static CALL_FACTS: std::cell::RefCell<std::collections::HashMap<(usize, usize), (String, Option<std::collections::HashSet<String>>)>> = std::cell::RefCell::new(std::collections::HashMap::new());
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interval {
    pub min: i64,
    pub max: i64,
    /// The assumptions this range rests on, as bits of
    /// `TypeChecker::assumptions` (bit 63 stands for the 64th and later), and
    /// a proof that used such a range is a proof from those assumptions -
    /// which `ydb verify` has to be able to say. Every construction site
    /// states it, so none can drop it. (A `@bounds` the checker cannot prove
    /// was one; it is checked when the program runs now - `RUNTIME_BOUNDS`.)
    pub trust: u64,
}

/// What a proof z3 accepted rested on (`TypeChecker::finish_proof_uses`).
#[derive(Debug, Clone, PartialEq)]
pub enum ProofUse {
    /// The goal was needed: an ordinary proof. With `--explain-proofs`, the
    /// facts z3 used for it.
    Real(Vec<String>),
    /// The facts before the goal contradict each other, so the proof would
    /// have held whatever the goal said: the facts that clash, as z3 named
    /// them (empty if it named none).
    Empty(Vec<String>),
    /// The goal holds for every value of its variables' types.
    ByItself,
    /// Not decided: why (z3 failed, or used up the work it may do).
    Unknown(String),
}

/// A question about one accepted proof (`TypeChecker::queue_proof_use`).
struct PendingUse {
    /// Its invariant, an index of `pending_invariants` (`usize::MAX` until
    /// the invariant is recorded).
    invariant: usize,
    /// "on entry" or "each iteration".
    phase: &'static str,
    decls: Vec<String>,
    /// (term, label, true of every value of a type), or why they could not
    /// be read.
    facts: Result<Vec<(String, String, bool)>, String>,
    goal: String,
}

/// A proved invariant whose proofs' questions are pending.
struct PendingInvariant {
    /// Its fact in `guarantees.facts`.
    fact: usize,
    item: String,
    line: usize,
    what: String,
}

/// The work z3 may do on each question `finish_proof_uses` asks (`:rlimit`, which,
/// unlike a time limit, gives the same answer on every run). A question
/// that needs more is "not decided"; the proof itself was already accepted.
const PROOF_USE_RLIMIT: u64 = 5_000_000;

/// The assumption bit for CUDA's launch limits, the ranges
/// `gpu_index_interval` gives the GPU index intrinsics. Always assumption 0.
const LAUNCH_LIMITS: u64 = 1;

/// One array index the checker saw, for `finish_index_facts`.
struct IndexSite {
    item: String,
    what: String,
    /// The array's element count, when the base is a fixed-size array.
    size: Option<usize>,
    /// What the base is, for an index whose length is not known.
    base: String,
    /// The interval that proved it, from a visit that did.
    proving: Option<Interval>,
    /// A typed vector's index: how `vec_facts.rs` proved it, if it did.
    vec: Option<Option<String>>,
    /// How many visits saw it, and how many of them found a range that
    /// holds no value (`empty_range_in`), the first of which `empty` says.
    visits: usize,
    empty_visits: usize,
    empty: Option<String>,
}

/// What strict mode checks, which every function and kernel not marked
/// `@unsafe` is checked under.
const STRICT_DETAIL: &str = "strict mode: every `let` is initialised, no raw pointer is dereferenced, \
every loop carries an @invariant that z3 must prove, every fixed-size array index is proved in \
bounds, and a `@bounds` variable is only assigned values inside its bounds - or the program is \
refused. An index into a pointer whose length the compiler does not know is not covered.";

#[derive(Clone, Copy)]
enum CompileTimeValue {
    Integer(i64),
    Boolean(bool),
}

/// Evaluate the constant subset without consulting inferred runtime bounds.
/// Unsupported expressions and overflowing arithmetic are proof failures.
fn eval_compile_time(expr: &Expr) -> Result<CompileTimeValue, &'static str> {
    use CompileTimeValue::{Boolean, Integer};
    let invalid = "invalid or overflowing integer constant arithmetic";
    match expr {
        Expr::IntLit(n, _) => Ok(Integer(*n)),
        Expr::BoolLit(b, _) => Ok(Boolean(*b)),
        Expr::UnaryOp { op, operand, .. } => match (op, eval_compile_time(operand)?) {
            (UnaryOp::Neg, Integer(n)) => n.checked_neg().map(Integer).ok_or(invalid),
            (UnaryOp::Not, Boolean(b)) => Ok(Boolean(!b)),
            _ => Err("unsupported constant unary expression"),
        },
        Expr::BinaryOp { left, op, right, .. } => {
            let lhs = eval_compile_time(left)?;
            let rhs = eval_compile_time(right)?;
            match (lhs, rhs) {
                (Boolean(a), Boolean(b)) => match op {
                    BinaryOp::And => Ok(Boolean(a && b)),
                    BinaryOp::Or => Ok(Boolean(a || b)),
                    BinaryOp::Eq => Ok(Boolean(a == b)),
                    BinaryOp::NotEq => Ok(Boolean(a != b)),
                    _ => Err("unsupported constant boolean operator"),
                },
                (Integer(a), Integer(b)) => {
                    let n = match op {
                        BinaryOp::Eq => return Ok(Boolean(a == b)),
                        BinaryOp::NotEq => return Ok(Boolean(a != b)),
                        BinaryOp::Lt => return Ok(Boolean(a < b)),
                        BinaryOp::Le => return Ok(Boolean(a <= b)),
                        BinaryOp::Gt => return Ok(Boolean(a > b)),
                        BinaryOp::Ge => return Ok(Boolean(a >= b)),
                        BinaryOp::Add => a.checked_add(b),
                        BinaryOp::Sub => a.checked_sub(b),
                        BinaryOp::Mul => a.checked_mul(b),
                        BinaryOp::Div => a.checked_div(b),
                        BinaryOp::Mod => a.checked_rem(b),
                        BinaryOp::BitAnd => Some(a & b),
                        BinaryOp::BitOr => Some(a | b),
                        BinaryOp::BitXor => Some(a ^ b),
                        _ => return Err("unsupported constant integer operator"),
                    };
                    n.map(Integer).ok_or(invalid)
                }
                _ => Err("constant operands have incompatible types"),
            }
        }
        _ => Err("expected a constant expression of integer or boolean literals"),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum SemanticType {
    Void,
    Primitive(String),
    Fragment {
        op: String,
        role: String,
        dtype: String,
    },
    SharedMemoryTile {
        rows: u32,
        cols: u32,
        swizzle: Option<SwizzlePattern>,
    },
    GlobalMemory(String),
    Vector(Box<SemanticType>, String), // Tuple of inner type and allocator
    /// `HashMap<K, V>` (manual 8.3): K an integer type, V a type a `Vec`
    /// holds. A handle, like a vector.
    Map(Box<SemanticType>, Box<SemanticType>),
    Array {
        element: Box<SemanticType>,
        size: usize,
    },
    BlockTile {
        element: Box<SemanticType>,
        size: usize,
    },
    TransferObligation,
    Pipeline,
    /// `&T` / `&mut T`. This used to resolve to `Unknown`, and `Unknown` is
    /// exempted from the assignment mismatch check, so `let r: &F32 = &x;`
    /// with `x: I32` compiled clean.
    Reference {
        inner: Box<SemanticType>,
        mutable: bool,
    },
    /// A function as a value, `fn(I32) -> I32` (manual §4.7); `ret` is
    /// `Void` for no result.
    Func {
        params: Vec<SemanticType>,
        ret: Box<SemanticType>,
    },
    Unknown,
}

#[derive(Debug, Clone, PartialEq)]
pub enum UnconstrainedReason {
    HintOutput(String),
    UnconstrainedInput(String),
    Merged(Vec<UnconstrainedReason>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum ConstraintState {
    Constrained,
    TaintedUnconstrained {
        origins: Vec<Span>,
        reasons: Vec<UnconstrainedReason>,
    },
    DeferredObligation {
        origins: Vec<Span>,
        reasons: Vec<UnconstrainedReason>,
        override_span: Span,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct SignalConstraintInfo {
    pub name: String,
    pub state: ConstraintState,
    pub declared_span: Span,
}

/// Per-variable entry in a unified scope frame, combining type, interval,
/// explicit-bound flag, and constraint info into a single cache-friendly record.
pub struct SymbolEntry {
    pub ty: SemanticType,
    pub interval: Option<Interval>,
    pub is_explicitly_bounded: bool,
    /// The range of the `let`'s own `@bounds`, which `interval` starts as and
    /// may lose (an aliased write, a loop's join).
    declared_bounds: Option<(i64, i64)>,
    pub constraint_info: Option<SignalConstraintInfo>,
    /// The binding's value range over atoms, when it is never assigned after
    /// its `let` (`vec_facts.rs`).
    sym: Option<SymRange>,
    /// `@min_len` / `@elems` of a typed vector binding.
    vec_facts: Option<VecFactInfo>,
}

/// A single scope frame that replaces the former four parallel scope stacks.
pub struct ScopeFrame {
    pub symbols: HashMap<String, SymbolEntry>,
}

#[derive(Clone)]
struct FunctionSignature {
    params: Vec<SemanticType>,
    result: SemanticType,
}

impl ScopeFrame {
    fn new() -> Self {
        Self {
            symbols: HashMap::new(),
        }
    }
}

/// The element types a typed `Vec<T>` stores inline in the host backend.
pub const TYPED_VEC_ELEMENTS: [&str; 11] = ["I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64", "F32", "F64", "bool"];

thread_local! {
    /// The structs of the program being compiled that a `Vec` may hold
    /// (`vec_structs`). The type checker and the LLVM backend each set it
    /// from the program they read (`set_vec_structs`).
    static VEC_STRUCTS: std::cell::RefCell<std::collections::HashSet<String>> =
        std::cell::RefCell::new(std::collections::HashSet::new());
}

/// The structs a `Vec` may hold (manual 8.3): at least one field, and every
/// field a number, `bool` or another such struct. An element is then plain
/// bytes: a copy copies all of it, and nothing else points into it.
pub fn vec_structs(items: &[Item]) -> std::collections::HashSet<String> {
    let decls: Vec<&StructDecl> =
        items.iter().filter_map(|i| if let Item::Struct(s) = i { Some(s) } else { None }).collect();
    let mut ok = std::collections::HashSet::new();
    loop {
        let before = ok.len();
        for s in &decls {
            if ok.contains(&s.name) || !s.generic_params.is_empty() || s.fields.is_empty() {
                continue;
            }
            let plain = s.fields.iter().all(|f| match &f.ty {
                Type::Primitive(n, _) | Type::Ident(n, _) => TYPED_VEC_ELEMENTS.contains(&n.as_str()) || ok.contains(n),
                _ => false,
            });
            if plain {
                ok.insert(s.name.clone());
            }
        }
        if ok.len() == before {
            return ok;
        }
    }
}

pub fn set_vec_structs(items: &[Item]) {
    let found = vec_structs(items);
    VEC_STRUCTS.with(|v| *v.borrow_mut() = found);
}

/// A type a `Vec` holds: a scalar of `TYPED_VEC_ELEMENTS` or a struct of
/// `vec_structs`.
pub fn is_vec_element(name: &str) -> bool {
    TYPED_VEC_ELEMENTS.contains(&name) || VEC_STRUCTS.with(|v| v.borrow().contains(name))
}

/// A type a `HashMap` takes as its key: an integer type.
pub fn is_map_key(name: &str) -> bool {
    matches!(name, "I8" | "I16" | "I32" | "I64" | "U8" | "U16" | "U32" | "U64")
}

/// Whether a `Vec`'s element is a struct, not a scalar.
pub fn is_vec_struct(name: &str) -> bool {
    VEC_STRUCTS.with(|v| v.borrow().contains(name))
}

pub struct TypeChecker {
    // Unified scope stack: each frame holds all per-variable data
    scopes: Vec<ScopeFrame>,
    pub linear_tracker: LinearTracker,
    pub errors: Vec<String>,
    /// Warnings that are also printed as they are found: for now only the
    /// barrier check's (`coherence.rs`): a possible hazard on a buffer it
    /// follows by its allocation, and a redundant barrier.
    pub warnings: Vec<String>,
    pub in_unsafe: bool,
    /// Whether this checks the compiler's own `stdlib/math.ysu`, which alone
    /// may call `crate::float_math::UNDECIDED`.
    pub math_library: bool,
    /// How many `while` / `for` bodies enclose the statement being checked:
    /// a `break` at 0 has no loop to leave.
    loop_nesting: usize,
    /// Variables of this function that may hold a reference into one of its
    /// locals, with that local (`live_values.rs`).
    refs_into_locals: HashMap<String, String>,
    /// The kernel being checked: how far each of its values is the same
    /// across threads (`crate::uniformity`). `None` outside a kernel, where
    /// one thread runs the code and every branch is uniform.
    kernel_uniformity: Option<crate::uniformity::Uniformity>,
    allow_transfer_use: usize,
    current_return_type: Option<SemanticType>,
    functions: HashMap<String, FunctionSignature>,
    structs: HashMap<String, HashMap<String, SemanticType>>,
    enums: HashMap<String, EnumDecl>,

    // Static Under-Constrained Analyzer (@zk_safe) fields
    pub zk_safe_stack: Vec<bool>,
    pub zk_allow_unconstrained_stack: Vec<bool>,
    /// Set by `set_zk_target` when compiling to R1CS. See that method.
    zk_target: bool,

    /// What was checked, proved or assumed, for `ydb verify`. See
    /// `guarantees.rs`.
    pub guarantees: Guarantees,
    /// The function or kernel being checked, spelled as
    /// `debug_info::item_names` spells it.
    current_item: String,
    /// The type `check_expr` gave each call that has an integer type, by the
    /// item it is in and its position (a generic function's copies share
    /// positions). Read by `known_expr_type`.
    call_types: HashMap<(String, usize, usize), SemanticType>,
    /// The assumptions a range can rest on, indexed by bit of
    /// `Interval::trust`. Assumption 0 is CUDA's launch limits.
    assumptions: Vec<Assumption>,
    /// The assumptions of every range an SMT query was given as a fact.
    smt_trust: std::cell::Cell<u64>,
    /// Declarations of the fresh symbols `expr_to_smt` made (a typed vector's
    /// `len()`, one per call site), added to every query.
    smt_fresh: std::cell::RefCell<std::collections::BTreeSet<String>>,
    /// Numbers the fresh symbols, so that two encodings of one expression
    /// (an invariant assumed at an iteration's start and checked at its end)
    /// are two unknowns: the vector may have changed in between.
    smt_fresh_count: std::cell::Cell<usize>,
    /// The loop body's own `let`s seen so far by the prover's walks over it
    /// (`stmts_take_reference`, `trace_body_statements`), innermost last:
    /// whether each is a typed vector. The body is verified after its scope
    /// is gone, so without these a vector declared in the body was unknown,
    /// and `f(&v)` counted as handing out a reference to anything.
    loop_locals: std::cell::RefCell<Vec<(String, bool)>>,
    /// Why the invariant just checked was NOT verified, when
    /// `Y_ALLOW_UNVERIFIED_INVARIANTS` let the program through anyway.
    unverified: Option<String>,
    /// The questions `finish_proof_uses` asks, one per proof z3 accepted
    /// (`queue_proof_use`), and where those of the invariant being checked
    /// start.
    pending_uses: Vec<PendingUse>,
    pending_uses_start: usize,
    /// Each proved invariant whose proofs' questions are pending: its fact
    /// in `guarantees`.
    pending_invariants: Vec<PendingInvariant>,
    /// `--explain-proofs`: also ask z3 which facts each proof used, and
    /// keep a report of every invariant's proofs (`proof_report`).
    pub explain_proofs: bool,
    /// `--explain-proofs`'s report, a line each.
    pub proof_report: Vec<String>,
    /// Every array index seen, keyed by position.
    index_sites: std::collections::BTreeMap<(usize, usize), IndexSite>,
    /// Range facts (`vec_facts.rs`): this function's atoms, the integer
    /// bindings declared once and never assigned.
    vf_atoms: std::collections::HashSet<String>,
    /// Constant ranges of this function's parameters with constant `@bounds`.
    vf_param_box: HashMap<String, (i128, i128)>,
    /// The `let` about to be checked is never assigned in the rest of its
    /// block (set by `check_block`, taken by `vf_let_pre`).
    vf_let_fixed: bool,
    /// The same, `&mut` not counted: for a vector, which `&mut` passes.
    vf_vec_fixed: bool,
    /// Every top-level function's parameters.
    vf_fns: HashMap<String, Vec<Param>>,
    /// Top-level functions with parameter facts.
    vf_fact_fns: std::collections::HashSet<String>,
    /// The generic functions, by name, when `crate::generics` runs the
    /// checker to learn their calls' types (`discovery`); otherwise empty.
    pub(crate) generic_fns: HashMap<String, FuncDecl>,
    /// The functions a program may use as values (manual §4.7): its plain
    /// functions at the top level. And its kernels, which may not be.
    value_fns: std::collections::HashSet<String>,
    /// Checking a kernel's body, where no function is a value.
    in_kernel_body: bool,
    kernel_names: std::collections::HashSet<String>,
    /// Set by `crate::generics`: generic functions' bodies are skipped, and
    /// each call of one types its arguments, binds the type parameters and
    /// is kept in `generic_calls`. Other errors are not reported from such a
    /// run; the program is checked again once the copies are made.
    pub(crate) discovery: bool,
    /// Each call of a generic function seen in `discovery`.
    pub(crate) generic_calls: Vec<crate::generics::CallSite>,
    /// Why a call of a generic function could not be given its types.
    pub(crate) generic_errors: Vec<String>,
}

fn reset_thread_locals() {
    SAFE_INDICES.with(|s| s.borrow_mut().clear());
    INDEX_ARRAY_SIZES.with(|s| s.borrow_mut().clear());
    INDEX_SWIZZLES.with(|s| s.borrow_mut().clear());
    RUNTIME_BOUNDS.with(|s| s.borrow_mut().clear());
    VEC_PROVED.with(|s| s.borrow_mut().clear());
    VEC_ELEM_CHECKS.with(|s| s.borrow_mut().clear());
    VEC_LEN_CHECKS.with(|s| s.borrow_mut().clear());
    CALL_FACTS.with(|s| s.borrow_mut().clear());
}

impl TypeChecker {
    pub fn new() -> Self {
        reset_thread_locals();
        Self {
            scopes: vec![ScopeFrame::new()],
            linear_tracker: LinearTracker::new(),
            errors: Vec::new(),
            warnings: Vec::new(),
            in_unsafe: false,
            math_library: false,
            loop_nesting: 0,
            refs_into_locals: HashMap::new(),
            kernel_uniformity: None,
            allow_transfer_use: 0,
            current_return_type: None,
            functions: HashMap::new(),
            structs: HashMap::new(),
            enums: HashMap::new(),
            zk_safe_stack: vec![false],
            zk_allow_unconstrained_stack: vec![false],
            zk_target: false,
            guarantees: Guarantees::default(),
            current_item: String::new(),
            call_types: HashMap::new(),
            assumptions: vec![Assumption {
                item: String::new(),
                line: 0,
                what: "CUDA's launch limits (threadIdx.x and .y < 1024, .z < 64, blockIdx.x < 2^31 - 1, \
blockIdx.y and .z < 65535)"
                    .to_string(),
            }],
            smt_trust: std::cell::Cell::new(0),
            smt_fresh: std::cell::RefCell::new(std::collections::BTreeSet::new()),
            smt_fresh_count: std::cell::Cell::new(0),
            loop_locals: std::cell::RefCell::new(Vec::new()),
            unverified: None,
            pending_uses: Vec::new(),
            pending_uses_start: 0,
            pending_invariants: Vec::new(),
            explain_proofs: false,
            proof_report: Vec::new(),
            index_sites: std::collections::BTreeMap::new(),
            vf_atoms: std::collections::HashSet::new(),
            vf_param_box: HashMap::new(),
            vf_let_fixed: false,
            vf_vec_fixed: false,
            vf_fns: HashMap::new(),
            vf_fact_fns: std::collections::HashSet::new(),
            generic_fns: HashMap::new(),
            value_fns: std::collections::HashSet::new(),
            in_kernel_body: false,
            kernel_names: std::collections::HashSet::new(),
            discovery: false,
            generic_calls: Vec::new(),
            generic_errors: Vec::new(),
        }
    }

    /// The assumptions `trust` names.
    fn assumptions_of(&self, trust: u64) -> Vec<Assumption> {
        self.assumptions
            .iter()
            .enumerate()
            .filter(|(id, _)| trust & (1u64 << (*id).min(63)) != 0)
            .map(|(_, a)| a.clone())
            .collect()
    }

    /// Record a fact about the item being checked.
    #[allow(clippy::too_many_arguments)]
    fn fact(
        &mut self,
        kind: &'static str,
        status: Status,
        span: &Span,
        end_line: usize,
        what: String,
        detail: String,
        trust: u64,
    ) {
        let rests_on = self.assumptions_of(trust);
        self.guarantees.facts.push(Fact {
            item: self.current_item.clone(),
            line: span.line,
            col: span.col,
            end_line: end_line.max(span.line),
            kind,
            status,
            what,
            detail,
            rests_on,
        });
    }

    /// Start checking an item: what it spans, and whether strict mode holds.
    fn enter_item(&mut self, name: String, kind: &'static str, display: String, span: &Span, body: &Block, strict: bool) {
        self.current_item = name.clone();
        let end_line = crate::ast::last_line(body).max(span.line);
        self.guarantees.items.push(ItemRange { name, kind, line: span.line, end_line });
        if strict {
            self.fact("safe", Status::Checked, span, end_line, display, STRICT_DETAIL.to_string(), 0);
        } else {
            self.fact(
                "safe",
                Status::NotChecked,
                span,
                end_line,
                display,
                "@unsafe: strict mode is off here - an array index the compiler cannot prove is \
checked when the program runs instead, a loop needs no @invariant and one it has is not \
verified, and a raw pointer may be dereferenced"
                    .to_string(),
                0,
            );
        }
    }

    /// The fact for an invariant that was just checked: proved, or let
    /// through unverified. A refuted one has already refused the program.
    fn invariant_fact(&mut self, inv: &Expr, span: &Span, end_line: usize, errors_before: usize) {
        if self.errors.len() > errors_before {
            self.pending_uses.truncate(self.pending_uses_start);
            return;
        }
        let what = format!("@invariant({})", render(inv));
        match self.unverified.take() {
            Some(why) => {
                self.pending_uses.truncate(self.pending_uses_start);
                self.fact(
                    "invariant",
                    Status::Unverified,
                    span,
                    end_line,
                    what,
                    format!("NOT verified, because Y_ALLOW_UNVERIFIED_INVARIANTS let the program through: {}", why),
                    0,
                )
            }
            None => {
                let trust = self.smt_trust.get();
                self.fact(
                    "invariant",
                    Status::Proved,
                    span,
                    end_line,
                    what.clone(),
                    "z3 proved it holds when the loop is entered and that every iteration preserves it"
                        .to_string(),
                    trust,
                );
                // what its proofs rested on is settled at the end
                // (`finish_proof_uses`)
                let id = self.pending_invariants.len();
                for p in &mut self.pending_uses[self.pending_uses_start..] {
                    p.invariant = id;
                }
                self.pending_invariants.push(PendingInvariant {
                    fact: self.guarantees.facts.len() - 1,
                    item: self.current_item.clone(),
                    line: span.line,
                    what,
                });
            }
        }
    }

    /// An invariant's fact, warning and report, once z3 has said what its
    /// proofs rested on (`finish_proof_uses`): an empty proof makes the fact
    /// `Status::Empty` and prints a warning naming the facts that clash.
    fn settle_invariant(&mut self, inv: PendingInvariant, uses: Vec<(&'static str, ProofUse)>) {
        let proof_of = |phase: &str| match phase {
            "on entry" => "the proof that it holds when the loop is entered",
            _ => "the proof that each iteration keeps it",
        };
        let clash = |facts: &Vec<String>| {
            if facts.is_empty() {
                "z3 did not name them".to_string()
            } else {
                facts.join("; ")
            }
        };
        let empties: Vec<(&str, &Vec<String>)> = uses
            .iter()
            .filter_map(|(phase, u)| match u {
                ProofUse::Empty(f) => Some((*phase, f)),
                _ => None,
            })
            .collect();
        let empty: Vec<String> = match empties.as_slice() {
            [(_, a), (_, b)] if a == b => vec![format!(
                "both proofs, that it holds when the loop is entered and that each iteration keeps \
it, are empty (the facts that clash: {})",
                clash(a)
            )],
            _ => empties
                .iter()
                .map(|(phase, f)| format!("{} is empty (the facts that clash: {})", proof_of(phase), clash(f)))
                .collect(),
        };
        let by_itself = uses.iter().any(|(p, u)| *p == "on entry" && *u == ProofUse::ByItself);
        let proved = "z3 proved it holds when the loop is entered and that every iteration preserves it";
        // A question not decided is said, so the table never reads as if
        // the proof were known not to be empty.
        let undecided: String = uses
            .iter()
            .filter_map(|(phase, u)| match u {
                ProofUse::Unknown(why) => Some(format!(
                    "; whether {} rests on facts that contradict each other was not decided ({why})",
                    proof_of(phase)
                )),
                _ => None,
            })
            .collect();
        let (status, mut detail) = if !empty.is_empty() {
            (
                Status::Empty,
                format!(
                    "z3 accepted it, but {}: the facts a proof starts from contradict each other, so it \
would have held whatever the invariant said. The code runs only where those facts hold, so this is \
no wrong answer, but the invariant checks nothing there",
                    empty.join(", and ")
                ),
            )
        } else if by_itself {
            (
                Status::Proved,
                format!(
                    "{proved}; it holds for every value of its variables' types, so it states nothing \
about the loop: what the proofs check is that the loop's arithmetic stays in range"
                ),
            )
        } else {
            (Status::Proved, proved.to_string())
        };
        detail.push_str(&undecided);
        if status == Status::Empty {
            say!("[Warning] Line {}: `{}`: {}.", inv.line, inv.what, detail);
        }
        if self.explain_proofs {
            let head = if status == Status::Empty { "EMPTY PROOF" } else { "proved" };
            self.proof_report.push(format!("{}, line {}: {}: {}", inv.item, inv.line, inv.what, head));
            for (phase, u) in &uses {
                let text = match u {
                    ProofUse::Real(f) if f.is_empty() => "proved".to_string(),
                    ProofUse::Real(f) => format!("proved from: {}", f.join("; ")),
                    ProofUse::Empty(f) => format!("EMPTY: the facts that clash: {}", clash(f)),
                    ProofUse::ByItself => "proved; holds for every value of its variables' types".to_string(),
                    ProofUse::Unknown(why) => format!("proved; what it used was not decided: {why}"),
                };
                self.proof_report.push(format!("  {phase}: {text}"));
            }
        }
        if let Some(f) = self.guarantees.facts.get_mut(inv.fact) {
            f.status = status;
            f.detail = detail;
        }
    }

    /// Classify every index seen, once every visit to it is done: proved in
    /// bounds, checked at run time, or not checked at all. This is the rule
    /// all three backends follow (`SAFE_INDICES`, `INDEX_ARRAY_SIZES`).
    fn finish_index_facts(&mut self) {
        let sites = std::mem::take(&mut self.index_sites);
        for ((line, col), site) in sites {
            self.current_item = site.item.clone();
            let span = Span { line, col };
            // On every visit a range here held no value: with every range
            // sound the line never runs, and a proof from such a range would
            // hold for any array. None is taken (the index keeps its check),
            // and the fact and a warning say why.
            let empty = match &site.empty {
                Some(why) if site.empty_visits == site.visits => Some(why.clone()),
                _ => None,
            };
            let empty_detail = |checked_against: &str| {
                format!(
                    "{}, which holds no value, so this line never runs: a proof from that range would \
pass for any array, so none is taken, and the index is checked against {} when the program runs",
                    empty.as_deref().unwrap_or_default(),
                    checked_against
                )
            };
            if let Some(vec) = &site.vec {
                match vec {
                    Some(detail) if VEC_PROVED.with(|s| s.borrow().contains(&(line, col))) => {
                        self.fact("index", Status::Proved, &span, line, site.what, detail.clone(), 0);
                    }
                    _ if empty.is_some() => {
                        VEC_PROVED.with(|s| s.borrow_mut().remove(&(line, col)));
                        let detail = empty_detail("the vector's length");
                        say!("[Warning] Line {}: `{}`: {}.", line, site.what, detail);
                        self.fact("index", Status::Empty, &span, line, site.what, detail, 0);
                    }
                    _ => {
                        VEC_PROVED.with(|s| s.borrow_mut().remove(&(line, col)));
                        self.fact(
                            "index",
                            Status::RunTime,
                            &span,
                            line,
                            site.what,
                            "checked against the vector's length when the program runs, and an index \
outside it stops the program"
                                .to_string(),
                            0,
                        );
                    }
                }
                continue;
            }
            let safe = SAFE_INDICES.with(|set| set.borrow().contains(&(line, col)));
            let size = INDEX_ARRAY_SIZES.with(|map| map.borrow().get(&(line, col)).cloned());
            if safe {
                let (detail, trust) = match (site.proving, size.or(site.size)) {
                    (Some(iv), Some(n)) => (
                        format!(
                            "in bounds: the index lies in [{}, {}] and there are {} elements, so no \
run-time check is emitted",
                            iv.min, iv.max, n
                        ),
                        iv.trust,
                    ),
                    _ => ("in bounds, so no run-time check is emitted".to_string(), 0),
                };
                self.fact("index", Status::Proved, &span, line, site.what, detail, trust);
            } else if let (Some(n), Some(_)) = (size, &empty) {
                let detail = empty_detail(&format!("the {} elements", n));
                say!("[Warning] Line {}: `{}`: {}.", line, site.what, detail);
                self.fact("index", Status::Empty, &span, line, site.what, detail, 0);
            } else if let Some(n) = size {
                self.fact(
                    "index",
                    Status::RunTime,
                    &span,
                    line,
                    site.what,
                    format!(
                        "not proved (the code is @unsafe): it is checked against the {} elements when \
the program runs, and an index outside them stops the program",
                        n
                    ),
                    0,
                );
            } else {
                self.fact(
                    "index",
                    Status::NotChecked,
                    &span,
                    line,
                    site.what,
                    format!(
                        "not checked at compile time or at run time: {}, so the compiler does \
not know its length",
                        site.base
                    ),
                    0,
                );
            }
        }
    }

    /// Note a visit to an index site.
    /// The element type of a typed vector, `Vec<T>` or a reference to one,
    /// T a scalar the host backend stores inline (`TYPED_VEC_ELEMENTS`).
    fn typed_vec_elem(ty: &SemanticType) -> Option<SemanticType> {
        let ty = match ty {
            SemanticType::Reference { inner, .. } => &**inner,
            other => other,
        };
        match ty {
            SemanticType::Vector(inner, _) => match &**inner {
                SemanticType::Primitive(p) if is_vec_element(p) => Some((**inner).clone()),
                _ => None,
            },
            _ => None,
        }
    }

    /// The key and value of a `HashMap<K, V>` (or a reference to one) whose
    /// key is an integer type and whose value a `Vec` could hold.
    fn map_types(ty: &SemanticType) -> Option<(SemanticType, SemanticType)> {
        let ty = match ty {
            SemanticType::Reference { inner, .. } => &**inner,
            other => other,
        };
        match ty {
            SemanticType::Map(k, v) => match (&**k, &**v) {
                (SemanticType::Primitive(kn), SemanticType::Primitive(vn)) if is_map_key(kn) && is_vec_element(vn) => {
                    Some(((**k).clone(), (**v).clone()))
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// Why `HashMap<K, V>` is not a map Y has, as a sentence; empty when it is.
    fn map_refusal(&self, ty: &SemanticType) -> String {
        let SemanticType::Map(k, v) = ty else { return String::new() };
        let key_ok = matches!(&**k, SemanticType::Primitive(n) if is_map_key(n));
        if !key_ok {
            return format!(
                " A key is an integer type (I8 to I64, U8 to U64), not `{}` (manual 8.3).",
                Self::semantic_type_name(k)
            );
        }
        if !matches!(&**v, SemanticType::Primitive(n) if is_vec_element(n)) {
            let why = self.vec_struct_refusal(Some(&SemanticType::Vector(v.clone(), "Standard".into())));
            return format!(
                " A value is a type a `Vec` holds (a number, `bool` or a struct of these), not `{}`{}",
                Self::semantic_type_name(v),
                if why.is_empty() { " (manual 8.3).".to_string() } else { format!(".{why}") }
            );
        }
        String::new()
    }

    /// The methods of a `HashMap<K, V>` (manual 8.3).
    fn check_map_method(
        &mut self,
        name: &str,
        key: &SemanticType,
        value: &SemanticType,
        shared: bool,
        member: &str,
        args: &[Expr],
        span: &Span,
    ) -> SemanticType {
        let int = SemanticType::Primitive("I64".into());
        let boolean = SemanticType::Primitive("bool".into());
        let (params, result, changes): (Vec<&SemanticType>, SemanticType, bool) = match member {
            "insert" => (vec![key, value], SemanticType::Void, true),
            "get" => (vec![key], value.clone(), false),
            "get_or" => (vec![key, value], value.clone(), false),
            "contains" => (vec![key], boolean, false),
            "remove" => (vec![key], boolean, true),
            "len" => (vec![], int, false),
            "clear" | "free" => (vec![], SemanticType::Void, true),
            "keys" => (vec![], SemanticType::Vector(Box::new(key.clone()), "Standard".into()), false),
            _ => {
                self.errors.push(format!(
                    "Line {}: `HashMap` has no method `{}` (it has insert, get, get_or, contains, remove, len, \
                     keys, clear and free).",
                    span.line, member
                ));
                for arg in args {
                    self.check_expr(arg);
                }
                return SemanticType::Unknown;
            }
        };
        if args.len() != params.len() {
            self.errors.push(format!(
                "Line {}: `{}.{}` takes {} argument{}, not {}.",
                span.line,
                name,
                member,
                params.len(),
                if params.len() == 1 { "" } else { "s" },
                args.len()
            ));
        }
        if changes && shared {
            self.errors.push(format!(
                "Line {}: `{}.{}` changes the map, and `{}` is a shared reference (`&`); pass `&mut`.",
                span.line, name, member, name
            ));
        }
        for (i, arg) in args.iter().enumerate() {
            let Some(want) = params.get(i) else {
                self.check_expr(arg);
                continue;
            };
            let got = self.check_expr_with_expected(arg, Some(want));
            self.reject_transfer_escape(&got, &arg.span(), "as a map's argument");
            if got != SemanticType::Unknown && !self.types_are_compatible(&got, want) {
                self.errors.push(format!(
                    "Line {}: the {} of `{}.{}` is `{}`, not `{}`.",
                    span.line,
                    if i == 0 { "key" } else if member == "get_or" { "default" } else { "value" },
                    name,
                    member,
                    Self::semantic_type_name(want),
                    Self::semantic_type_name(&got)
                ));
            }
        }
        result
    }

    /// Why a struct the annotation names cannot be a `Vec`'s element, as a
    /// sentence to add to a refusal; empty if it names no struct.
    fn vec_struct_refusal(&self, annotation: Option<&SemanticType>) -> String {
        let Some(SemanticType::Vector(inner, _)) = annotation else { return String::new() };
        if let SemanticType::Vector(..) = &**inner {
            return " A `Vec` of vectors is refused: a vector owns heap memory, and an element is copied in and out by value (manual 8.3).".to_string();
        }
        let SemanticType::Primitive(name) = &**inner else { return String::new() };
        if self.enums.contains_key(name) {
            return format!(" `{name}` is an enum (manual 8.3).");
        }
        let Some(fields) = self.structs.get(name) else { return String::new() };
        if fields.is_empty() {
            return format!(" `{name}` has no field (manual 8.3).");
        }
        let mut names: Vec<&String> = fields.keys().collect();
        names.sort();
        let bad = names.into_iter().find(|f| match &fields[*f] {
            SemanticType::Primitive(p) => !is_vec_element(p),
            _ => true,
        });
        match bad {
            Some(f) if fields[f] == SemanticType::Unknown => {
                format!(" `{name}`'s field `{f}` has a type this program does not define (manual 8.3).")
            }
            Some(f) => format!(
                " `{name}`'s field `{f}` has type `{}`, which a `Vec` element may not hold (manual 8.3).",
                Self::semantic_type_name(&fields[f])
            ),
            None => format!(" `{name}` is generic or holds such a field (manual 8.3)."),
        }
    }

    /// Whether `expr` names a variable that is a typed vector or a reference
    /// to one.
    fn is_typed_vec_ident(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Ident(name, _) => {
                if let Some((_, v)) = self.loop_locals.borrow().iter().rev().find(|(n, _)| n == name) {
                    return *v;
                }
                self.lookup_var(name).is_some_and(|t| Self::typed_vec_elem(t).is_some())
            }
            _ => false,
        }
    }

    /// Whether `expr` names a variable that is a `HashMap` or a reference to
    /// one. (A map a proved loop's body declares is not known as one when
    /// the body is verified: the conservative answer.)
    fn is_map_ident(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Ident(name, _) => {
                if self.loop_locals.borrow().iter().any(|(n, _)| n == name) {
                    return false;
                }
                self.lookup_var(name).is_some_and(|t| Self::map_types(t).is_some())
            }
            _ => false,
        }
    }

    /// Whether a `let`'s annotation names a typed vector (`Vec<T>`, T in
    /// `TYPED_VEC_ELEMENTS`). Anything else, an alias or no annotation, is
    /// not one here: the conservative answer.
    fn annotation_is_typed_vec(ty: &Option<Type>) -> bool {
        match ty {
            Some(Type::Generic { base, args, .. }) if base == "Vec" && args.len() == 1 => matches!(
                &args[0],
                GenericArg::Type(Type::Primitive(p, _) | Type::Ident(p, _)) if is_vec_element(p)
            ),
            _ => false,
        }
    }

    /// Record a loop body's `let` for the prover's walk (`loop_locals`).
    fn note_loop_local(&self, stmt: &Stmt) {
        if let Stmt::Let { name, ty, .. } = stmt {
            self.loop_locals.borrow_mut().push((name.clone(), Self::annotation_is_typed_vec(ty)));
        }
    }

    /// The machine integer type of a typed vector's elements (an integer
    /// vector's; floats and bools are not modelled).
    fn vec_elem_smt_type(&self, base: &Expr) -> Result<SmtInt, String> {
        let Expr::Ident(name, _) = base else { return Err("not a vector".into()) };
        match self.lookup_var(name).and_then(Self::typed_vec_elem) {
            Some(SemanticType::Primitive(p)) => {
                SmtInt::named(&p).ok_or_else(|| format!("a `Vec<{p}>` element is not a modelled integer"))
            }
            _ => Err(format!("`{name}` is not a typed vector")),
        }
    }

    /// For a field of an element of a vector of structs (`v[i].y`,
    /// `v[i].inner.b`), the machine integer type of that field (an error if
    /// it is not a modelled integer); `None` for any other expression.
    fn vec_field_smt_type(&self, expr: &Expr) -> Option<Result<SmtInt, String>> {
        let mut path = Vec::new();
        let mut e = expr;
        while let Expr::MemberAccess { base, member, .. } = e {
            path.push(member.as_str());
            e = base;
        }
        let Expr::Index { base, .. } = e else { return None };
        if path.is_empty() || !self.is_typed_vec_ident(base) {
            return None;
        }
        let Expr::Ident(name, _) = &**base else { return None };
        let Some(SemanticType::Primitive(mut owner)) = self.lookup_var(name).and_then(Self::typed_vec_elem) else {
            return None;
        };
        for member in path.iter().rev() {
            match self.structs.get(&owner)?.get(*member)? {
                SemanticType::Primitive(p) => owner = p.clone(),
                _ => return None,
            }
        }
        Some(SmtInt::named(&owner).ok_or_else(|| format!("a `{owner}` field is not a modelled integer")))
    }

    /// The machine integer type of `m.get(k)` or `m.get_or(k, d)` with `m` a
    /// `HashMap`: its value type. `None`: `expr` is no such read.
    fn map_read_smt_type(&self, expr: &Expr) -> Option<Result<SmtInt, String>> {
        let Expr::Call { func, .. } = expr else { return None };
        let Expr::MemberAccess { base, member, .. } = &**func else { return None };
        if !matches!(member.as_str(), "get" | "get_or") || !self.is_map_ident(base) {
            return None;
        }
        let Expr::Ident(name, _) = &**base else { return None };
        let (_, value) = self.lookup_var(name).and_then(Self::map_types)?;
        let SemanticType::Primitive(v) = value else { return None };
        Some(SmtInt::named(&v).ok_or_else(|| format!("a `{v}` map value is not a modelled integer")))
    }

    fn next_fresh(&self) -> usize {
        let k = self.smt_fresh_count.get();
        self.smt_fresh_count.set(k + 1);
        k
    }

    /// `args_len()`, `arg(i)`, `read_file(&path)`, `write_file(&path, &bytes)`
    /// and `append_file(&path, &bytes)` (LLVM host backend): the number of
    /// command-line arguments, argument `i` and a whole file as `Vec<U8>`,
    /// and bytes written to a file. `None`: `name` is none of them.
    fn check_io_builtin(&mut self, name: &str, args: &[Expr], span: &Span) -> Option<SemanticType> {
        let bytes = SemanticType::Vector(Box::new(SemanticType::Primitive("U8".into())), "Standard".into());
        let (arity, result, takes) = match name {
            "args_len" => (0, SemanticType::Primitive("I64".into()), ""),
            "arg" => (1, bytes, "an integer"),
            "read_file" => (1, bytes, "a `&Vec<U8>`, the file's name"),
            "write_file" | "append_file" => (2, SemanticType::Void, "two `&Vec<U8>`: the file's name and the bytes"),
            _ => return None,
        };
        if args.len() != arity {
            self.errors.push(format!(
                "Line {}: `{}` takes {} argument{}, not {}.",
                span.line,
                name,
                arity,
                if arity == 1 { "" } else { "s" },
                args.len()
            ));
        }
        for arg in args {
            let got = self.check_expr(arg);
            let ok = match (name, &got) {
                (_, SemanticType::Unknown) => true,
                ("arg", SemanticType::Primitive(p)) => Self::is_integer_primitive(p),
                ("read_file" | "write_file" | "append_file", SemanticType::Reference { .. }) => {
                    matches!(Self::typed_vec_elem(&got), Some(SemanticType::Primitive(p)) if p == "U8")
                }
                _ => false,
            };
            if !ok {
                self.errors.push(format!(
                    "Line {}: `{}` takes {}, not `{}`.",
                    span.line,
                    name,
                    takes,
                    Self::semantic_type_name(&got)
                ));
            }
        }
        Some(result)
    }

    /// `args_len()`, the built-in (no function of that name is defined).
    fn is_args_len(&self, func: &Expr) -> bool {
        matches!(func, Expr::Ident(name, _) if name == "args_len" && !self.functions.contains_key(name))
    }

    /// `v.len()` with `v` a typed vector (the callee part of the call).
    fn is_vec_len(&self, func: &Expr) -> bool {
        matches!(func, Expr::MemberAccess { base, member, .. }
            if member == "len" && (self.is_typed_vec_ident(base) || self.is_map_ident(base)))
    }

    /// `run_z3` with the fresh symbols' declarations first. Each is unique
    /// to its call site, so declaring every one made so far in each query
    /// is harmless: an unused constant is no fact about anything.
    fn z3(&self, query: &str) -> Result<String, String> {
        let fresh: Vec<String> = self.smt_fresh.borrow().iter().cloned().collect();
        let decls: Vec<&String> = fresh.iter().filter(|d| d.starts_with("(declare-const")).collect();
        let facts: Vec<&String> = fresh.iter().filter(|d| !d.starts_with("(declare-const")).collect();
        let mut q = String::new();
        for d in decls.into_iter().chain(facts) {
            q.push_str(d);
            q.push('\n');
        }
        q.push_str(query);
        run_z3(&q)
    }

    fn is_integer_primitive(p: &str) -> bool {
        matches!(
            p,
            "I8" | "I16" | "I32" | "I64" | "U8" | "U16" | "U32" | "U64" | "i8" | "i16" | "i32" | "i64" | "u8"
                | "u16" | "u32" | "u64" | "usize" | "isize"
        )
    }

    /// `v.push(x)`, `v.pop()`, `v.len()`, `v.clear()`, `v.reserve(n)`,
    /// `v.free()` on a typed vector `name`; `shared`: reached through a `&`
    /// reference, which may not change it.
    fn check_vec_method(
        &mut self,
        name: &str,
        elem: &SemanticType,
        shared: bool,
        member: &str,
        args: &[Expr],
        span: &Span,
    ) -> SemanticType {
        let (arity, result, changes) = match member {
            "push" => (1, SemanticType::Void, true),
            "pop" => (0, elem.clone(), true),
            "len" => (0, SemanticType::Primitive("I64".into()), false),
            "clear" | "free" => (0, SemanticType::Void, true),
            "reserve" => (1, SemanticType::Void, true),
            _ => {
                self.errors.push(format!(
                    "Line {}: `Vec` has no method `{}` (it has push, pop, len, clear, reserve and free).",
                    span.line, member
                ));
                for arg in args {
                    self.check_expr(arg);
                }
                return SemanticType::Unknown;
            }
        };
        if args.len() != arity {
            self.errors.push(format!(
                "Line {}: `{}.{}` takes {} argument{}, not {}.",
                span.line,
                name,
                member,
                arity,
                if arity == 1 { "" } else { "s" },
                args.len()
            ));
        }
        if changes && shared {
            self.errors.push(format!(
                "Line {}: `{}.{}` changes the vector, and `{}` is a shared reference (`&`); pass `&mut`.",
                span.line, name, member, name
            ));
        }
        for arg in args {
            let expect = if member == "push" { elem.clone() } else { SemanticType::Primitive("I64".into()) };
            let got = self.check_expr_with_expected(arg, Some(&expect));
            self.reject_transfer_escape(&got, &arg.span(), "as a vector's argument");
            let ok = match (member, &got) {
                (_, SemanticType::Unknown) => true,
                ("push", g) => self.types_are_compatible(g, elem),
                (_, SemanticType::Primitive(p)) => Self::is_integer_primitive(p),
                _ => false,
            };
            if !ok {
                self.errors.push(format!(
                    "Line {}: `{}.{}` takes {}, not `{}`.",
                    span.line,
                    name,
                    member,
                    if member == "push" { format!("a `{}`", Self::semantic_type_name(elem)) } else { "an integer".into() },
                    Self::semantic_type_name(&got)
                ));
            }
        }
        result
    }

    /// `empty`: on this visit the index, or a name in it, has a range that
    /// holds no value, said as `empty_range_in` says it.
    fn note_index(
        &mut self,
        expr: &Expr,
        span: &Span,
        size: Option<usize>,
        base: &SemanticType,
        proving: Option<Interval>,
        empty: Option<String>,
    ) {
        let item = self.current_item.clone();
        let entry = self.index_sites.entry((span.line, span.col)).or_insert_with(|| IndexSite {
            item,
            what: render(expr),
            size,
            // `GlobalMemory<T>` resolves to `Unknown` here, so the base is
            // named by its expression and its type is said only when known.
            base: match (expr, base) {
                (Expr::Index { base: b, .. }, SemanticType::Unknown) => {
                    format!("`{}` is not a fixed-size array", render(b))
                }
                (Expr::Index { base: b, .. }, t) => {
                    format!("`{}` is `{}`, not a fixed-size array", render(b), Self::semantic_type_name(t))
                }
                _ => "the base is not a fixed-size array".to_string(),
            },
            proving: None,
            vec: None,
            visits: 0,
            empty_visits: 0,
            empty: None,
        });
        entry.visits += 1;
        if let Some(why) = empty {
            entry.empty_visits += 1;
            entry.empty.get_or_insert(why);
        }
        if let (Some(iv), None) = (proving, entry.proving) {
            entry.proving = Some(iv);
        } else if let (Some(iv), Some(old)) = (proving, entry.proving) {
            entry.proving = Some(Interval {
                min: old.min.min(iv.min),
                max: old.max.max(iv.max),
                trust: old.trust | iv.trust,
            });
        }
    }

    /// Whether the R1CS backend is the compilation target.
    ///
    /// Only `error[Z0010]` depends on this, and it must: a `while` loop with no
    /// static bound genuinely cannot be lowered to a fixed constraint system,
    /// but it is ordinary code for every other backend. The check used to fire
    /// unconditionally, so **every** un-annotated `while` in the language was
    /// rejected with a message naming a mode that was not active - including in
    /// `tests/hello.ysu`, the first example in the README.
    pub fn set_zk_target(&mut self, on: bool) {
        self.zk_target = on;
    }

    pub fn push_scope(&mut self) {
        self.scopes.push(ScopeFrame::new());
        self.linear_tracker.push_scope();
    }

    pub fn pop_scope(&mut self) {
        self.check_scope_unconstrained_signals();
        self.linear_tracker.pop_scope();
        self.scopes.pop();
    }

    pub fn is_zk_safe_active(&self) -> bool {
        self.zk_safe_stack.iter().rev().copied().any(|b| b)
    }

    pub fn is_zk_allow_unconstrained_active(&self) -> bool {
        self.zk_allow_unconstrained_stack.iter().rev().copied().any(|b| b)
    }

    pub fn set_signal_constraint(&mut self, name: String, state: ConstraintState, span: Span) {
        if let Some(frame) = self.scopes.last_mut() {
            if let Some(entry) = frame.symbols.get_mut(&name) {
                entry.constraint_info = Some(SignalConstraintInfo {
                    name,
                    state,
                    declared_span: span,
                });
            } else {
                frame.symbols.insert(
                    name.clone(),
                    SymbolEntry {
                        ty: SemanticType::Unknown,
                        interval: None,
                        is_explicitly_bounded: false,
                        declared_bounds: None,
                        constraint_info: Some(SignalConstraintInfo {
                            name,
                            state,
                            declared_span: span,
                        }),
                        sym: None,
                        vec_facts: None,
                    },
                );
            }
        }
    }

    pub fn lookup_signal_constraint(&self, name: &str) -> Option<&SignalConstraintInfo> {
        for frame in self.scopes.iter().rev() {
            if let Some(entry) = frame.symbols.get(name) {
                if let Some(ref info) = entry.constraint_info {
                    return Some(info);
                }
            }
        }
        None
    }

    pub fn update_signal_constraint_state(&mut self, name: &str, new_state: ConstraintState) {
        for frame in self.scopes.iter_mut().rev() {
            if let Some(entry) = frame.symbols.get_mut(name) {
                if let Some(ref mut info) = entry.constraint_info {
                    info.state = new_state;
                    return;
                }
            }
        }
    }

    pub fn eval_expr_constraint_state(&self, expr: &Expr) -> ConstraintState {
        match expr {
            Expr::Ident(name, _) => {
                if let Some(info) = self.lookup_signal_constraint(name) {
                    info.state.clone()
                } else {
                    ConstraintState::Constrained
                }
            }
            Expr::IntLit(..) | Expr::FloatLit(..) | Expr::StringLit(..) | Expr::CharLit(..) => {
                ConstraintState::Constrained
            }
            Expr::BinaryOp { left, op, right, .. } => {
                if matches!(op, BinaryOp::Eq) {
                    return ConstraintState::Constrained;
                }
                let s_left = self.eval_expr_constraint_state(left);
                let s_right = self.eval_expr_constraint_state(right);

                match (s_left, s_right) {
                    (
                        ConstraintState::TaintedUnconstrained { origins: o1, reasons: r1 },
                        ConstraintState::TaintedUnconstrained { origins: o2, reasons: r2 },
                    ) => {
                        let mut merged_origins = o1;
                        for span in o2 {
                            if !merged_origins.contains(&span) {
                                merged_origins.push(span);
                            }
                        }
                        let mut merged_reasons = r1;
                        for r in r2 {
                            if !merged_reasons.contains(&r) {
                                merged_reasons.push(r);
                            }
                        }
                        ConstraintState::TaintedUnconstrained {
                            origins: merged_origins,
                            reasons: merged_reasons,
                        }
                    }
                    (ConstraintState::TaintedUnconstrained { origins, reasons }, _)
                    | (_, ConstraintState::TaintedUnconstrained { origins, reasons }) => {
                        ConstraintState::TaintedUnconstrained { origins, reasons }
                    }
                    (
                        ConstraintState::DeferredObligation { origins: o1, reasons: r1, override_span },
                        ConstraintState::DeferredObligation { origins: o2, reasons: r2, .. },
                    ) => {
                        let mut merged_origins = o1;
                        for span in o2 {
                            if !merged_origins.contains(&span) {
                                merged_origins.push(span);
                            }
                        }
                        let mut merged_reasons = r1;
                        for r in r2 {
                            if !merged_reasons.contains(&r) {
                                merged_reasons.push(r);
                            }
                        }
                        ConstraintState::DeferredObligation {
                            origins: merged_origins,
                            reasons: merged_reasons,
                            override_span,
                        }
                    }
                    (ConstraintState::DeferredObligation { origins, reasons, override_span }, _)
                    | (_, ConstraintState::DeferredObligation { origins, reasons, override_span }) => {
                        ConstraintState::DeferredObligation { origins, reasons, override_span }
                    }
                    _ => ConstraintState::Constrained,
                }
            }
            Expr::UnaryOp { operand, .. } => {
                self.eval_expr_constraint_state(operand)
            }
            // A conversion does not constrain anything: whatever its operand
            // is, so is it (the catch-all below says Constrained).
            Expr::Cast { expr: operand, .. } => self.eval_expr_constraint_state(operand),
            Expr::Call { args, .. } => {
                for arg in args {
                    let st = self.eval_expr_constraint_state(arg);
                    if matches!(st, ConstraintState::TaintedUnconstrained { .. } | ConstraintState::DeferredObligation { .. }) {
                        return st;
                    }
                }
                ConstraintState::Constrained
            }
            Expr::Index { base, index, .. } => {
                let sb = self.eval_expr_constraint_state(base);
                if matches!(sb, ConstraintState::TaintedUnconstrained { .. } | ConstraintState::DeferredObligation { .. }) {
                    return sb;
                }
                let si = self.eval_expr_constraint_state(index);
                if matches!(si, ConstraintState::TaintedUnconstrained { .. } | ConstraintState::DeferredObligation { .. }) {
                    return si;
                }
                ConstraintState::Constrained
            }
            _ => ConstraintState::Constrained,
        }
    }

    fn check_scope_unconstrained_signals(&mut self) {
        let is_allow = self.is_zk_allow_unconstrained_active();
        let is_safe = self.is_zk_safe_active();
        let is_top_level = self.scopes.len() <= 2;

        if let Some(current_frame) = self.scopes.last_mut() {
            for (var_name, entry) in current_frame.symbols.iter_mut() {
                let info = match entry.constraint_info.as_mut() {
                    Some(info) => info,
                    None => continue,
                };

                if is_allow {
                    if let ConstraintState::TaintedUnconstrained { origins, reasons } = &info.state {
                        info.state = ConstraintState::DeferredObligation {
                            origins: origins.clone(),
                            reasons: reasons.clone(),
                            override_span: info.declared_span.clone(),
                        };
                        continue;
                    }
                }

                if is_safe {
                    match &info.state {
                        ConstraintState::TaintedUnconstrained { origins, .. } => {
                            let escape_span = &info.declared_span;
                            let origin_span = origins.first().unwrap_or(escape_span);
                            let err_msg = format!(
                                "error[Z0042]: under-constrained signal `{}` detected in @zk_safe context\n  --> line {}, col {}: signal escapes scope unconstrained\n  |\nnote: signal originated from @hint block here\n  --> line {}, col {}: unconstrained witness defined here\n  |\nhelp: nothing in the circuit forces the value of `{}`, so a prover may choose any. A comparison (`{} == expected`) only computes whether two values are equal; it does not make them equal, and Y circuits have no assertion yet. Compute the value outside `@hint`.",
                                var_name, escape_span.line, crate::lexer::shown_col(escape_span.col), origin_span.line, crate::lexer::shown_col(origin_span.col), var_name, var_name
                            );
                            self.errors.push(err_msg);
                        }
                        ConstraintState::DeferredObligation { origins, override_span, .. } if is_top_level => {
                            let escape_span = &info.declared_span;
                            let origin_span = origins.first().unwrap_or(escape_span);
                            let err_msg = format!(
                                "error[Z0042]: deferred unconstrained signal `{}` allowed via @zk_allow_unconstrained escaped top-level program boundary unverified\n  --> line {}, col {}: signal reaches circuit output unconstrained\n  |\nnote: deferred override applied here\n  --> line {}, col {}: @zk_allow_unconstrained override\n  |\nnote: signal originated from @hint block here\n  --> line {}, col {}: unconstrained witness defined here\n  |\nhelp: nothing in the circuit forces the deferred value, so a prover may choose any: a comparison only computes whether two values are equal, and Y circuits have no assertion yet.",
                                var_name, escape_span.line, crate::lexer::shown_col(escape_span.col), override_span.line, crate::lexer::shown_col(override_span.col), origin_span.line, crate::lexer::shown_col(origin_span.col)
                            );
                            self.errors.push(err_msg);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    /// The interval each of `names` holds right now.
    ///
    /// Used to preserve the pre-loop state across the invalidation a loop
    /// performs, so the initiation obligation can be stated about it. Names
    /// with no known interval are simply absent, which is the same as before.
    fn snapshot_intervals(
        &self,
        names: &std::collections::HashSet<String>,
    ) -> HashMap<String, Interval> {
        names
            .iter()
            .filter_map(|n| self.lookup_interval(n).map(|i| (n.clone(), *i)))
            .collect()
    }

    fn interval_state(&self) -> Vec<HashMap<String, Option<Interval>>> {
        self.scopes.iter().map(|frame| frame.symbols.iter()
            .map(|(name, entry)| (name.clone(), entry.interval)).collect()).collect()
    }

    fn restore_interval_state(&mut self, state: &[HashMap<String, Option<Interval>>]) {
        for (frame, saved) in self.scopes.iter_mut().zip(state) {
            for (name, entry) in &mut frame.symbols {
                entry.interval = saved.get(name).copied().flatten();
            }
        }
    }

    /// Retain a fact only if every incoming path establishes it. Scope indices
    /// distinguish a shadowing local from the outer binding it must not alter.
    fn join_interval_state(&mut self, other: &[HashMap<String, Option<Interval>>]) {
        for (frame, saved) in self.scopes.iter_mut().zip(other) {
            for (name, entry) in &mut frame.symbols {
                entry.interval = match (entry.interval, saved.get(name).copied().flatten()) {
                    (Some(a), Some(b)) => Some(Interval {
                        min: a.min.min(b.min),
                        max: a.max.max(b.max),
                        trust: a.trust | b.trust,
                    }),
                    _ => None,
                };
            }
        }
    }

    fn update_assignment_facts(&mut self, name: &str, value: &Expr, span: &Span) {
        let val_state = self.eval_expr_constraint_state(value);
        self.update_signal_constraint_state(name, val_state);
        if matches!(self.lookup_var(name), Some(SemanticType::Primitive(p))
            if p.starts_with('F') || p.starts_with('f') || p.starts_with('Q'))
        {
            // This domain proves integer indices. A float/fixed-point data
            // bound also guides the backend's accumulator selection, but it
            // cannot be propagated as an integer interval through arithmetic.
            self.update_interval(name, None);
            return;
        }
        let val_interval = self.eval_interval(value);
        if self.is_explicitly_bounded(name) {
            let known = self.lookup_interval(name).copied();
            // A loop that assigns the variable drops its range, and the check
            // went with it: `@bounds(0, 3) let i = 0;` took `i = 100` in every
            // such loop. A value whose range is known is compared with the
            // declared one there. One whose range is not known is let through,
            // as before (`acc += 3`, an accumulator the bounds only describe):
            // nothing after it relies on the declared range.
            let declared = self.declared_bounds(name).filter(|_| known.is_none() && val_interval.is_some());
            if let Some(target_interval) = known.or(declared.map(|(min, max)| Interval { min, max, trust: 0 })) {
                match val_interval {
                    Some(v) if v.min < target_interval.min || v.max > target_interval.max => {
                        self.errors.push(format!(
                            "Line {}: [Strict Safety] Bounds Violation: assigned value range [{}, {}] exceeds declared bounds [{}, {}] of `{}`.",
                            span.line, v.min, v.max, target_interval.min, target_interval.max, name
                        ));
                        self.update_interval(name, None);
                    }
                    None => {
                        if !self.in_unsafe {
                            self.errors.push(format!(
                                "Line {}: [Strict Safety] Bounds Violation: assigning an unconstrained value to bounded variable `{}`.", span.line, name
                            ));
                        }
                        // Even an unsafe assignment must not leave a proof
                        // behind that a later safe block could trust.
                        self.update_interval(name, None);
                    }
                    Some(v) => self.add_trust(name, v.trust),
                }
            }
        } else {
            self.update_interval(name, val_interval);
        }
    }

    /// `name`'s range now also rests on `trust`.
    fn add_trust(&mut self, name: &str, trust: u64) {
        if let Some(idx) = self.find_var_scope_index(name) {
            if let Some(entry) = self.scopes[idx].symbols.get_mut(name) {
                if let Some(iv) = entry.interval.as_mut() {
                    iv.trust |= trust;
                }
            }
        }
    }

    fn insert_interval(&mut self, name: String, interval: Interval) {
        if let Some(frame) = self.scopes.last_mut() {
            if let Some(entry) = frame.symbols.get_mut(&name) {
                entry.interval = Some(interval);
            } else {
                frame.symbols.insert(name, SymbolEntry {
                    ty: SemanticType::Unknown,
                    interval: Some(interval),
                    is_explicitly_bounded: false,
                    declared_bounds: None,
                    constraint_info: None,
                    sym: None,
                    vec_facts: None,
                });
            }
        }
    }

    fn find_var_scope_index(&self, name: &str) -> Option<usize> {
        for (idx, frame) in self.scopes.iter().enumerate().rev() {
            if frame.symbols.contains_key(name) {
                return Some(idx);
            }
        }
        None
    }

    fn is_explicitly_bounded(&self, name: &str) -> bool {
        if let Some(idx) = self.find_var_scope_index(name) {
            if let Some(frame) = self.scopes.get(idx) {
                if let Some(entry) = frame.symbols.get(name) {
                    return entry.is_explicitly_bounded;
                }
            }
        }
        false
    }

    /// The range of the `@bounds` on the `let` that `name` names here.
    fn declared_bounds(&self, name: &str) -> Option<(i64, i64)> {
        self.find_var_scope_index(name).and_then(|i| self.scopes[i].symbols.get(name)?.declared_bounds)
    }

    /// Before a loop's body is checked: a body that writes through a
    /// reference, or passes one to a call, may change any variable a
    /// reference reaches, and the statements before that write run again
    /// after it. `v[i] = k; bump(&mut i);` in an `@unsafe` loop was proved in
    /// bounds from `i`'s value before the loop and wrote outside `v` with no
    /// check. (Strict code refuses such a loop: `verify_while_loop_invariant`.)
    /// The loop's own variable keeps its range unless its address is taken.
    fn forget_aliased_in_loop(&mut self, body: &Block, condition: Option<&Expr>, loop_var: Option<&str>) {
        if !self.stmts_take_reference(&body.stmts) && !condition.is_some_and(|c| self.takes_reference(c)) {
            return;
        }
        let kept = loop_var
            .filter(|v| !vec_facts::takes_address(&body.stmts, v))
            .and_then(|v| self.lookup_interval(v).copied().map(|iv| (v.to_string(), iv)));
        self.invalidate_aliased_intervals();
        if let Some((v, iv)) = kept {
            self.update_interval(&v, Some(iv));
        }
    }

    fn mark_explicitly_bounded(&mut self, name: String) {
        if let Some(frame) = self.scopes.last_mut() {
            if let Some(entry) = frame.symbols.get_mut(&name) {
                entry.is_explicitly_bounded = true;
            }
        }
    }

    fn update_interval(&mut self, name: &str, interval: Option<Interval>) {
        let target_idx = self.find_var_scope_index(name).unwrap_or_else(|| {
            self.scopes.len().saturating_sub(1)
        });
        if let Some(frame) = self.scopes.get_mut(target_idx) {
            if let Some(entry) = frame.symbols.get_mut(name) {
                entry.interval = Self::interval_for_type(interval, &entry.ty);
            } else if let Some(inv) = interval {
                frame.symbols.insert(name.to_string(), SymbolEntry {
                    ty: SemanticType::Unknown,
                    interval: Some(inv),
                    is_explicitly_bounded: false,
                    declared_bounds: None,
                    constraint_info: None,
                    sym: None,
                    vec_facts: None,
                });
            }
        }
    }

    fn interval_for_type(interval: Option<Interval>, ty: &SemanticType) -> Option<Interval> {
        let value = interval?;
        let SemanticType::Primitive(name) = ty else { return Some(value) };
        let (min, max) = match name.to_ascii_lowercase().as_str() {
            "i8" => (i8::MIN as i64, i8::MAX as i64),
            "i16" => (i16::MIN as i64, i16::MAX as i64),
            "i32" => (i32::MIN as i64, i32::MAX as i64),
            "u8" => (0, u8::MAX as i64),
            "u16" => (0, u16::MAX as i64),
            "u32" => (0, u32::MAX as i64),
            "u64" => (0, i64::MAX),
            _ => return Some(value),
        };
        // Arithmetic beyond the variable's width may wrap. The mathematical
        // interval then says nothing about the stored machine integer.
        (value.min >= min && value.max <= max).then_some(value)
    }

    fn lookup_interval(&self, name: &str) -> Option<&Interval> {
        if let Some(idx) = self.find_var_scope_index(name) {
            if let Some(frame) = self.scopes.get(idx) {
                if let Some(entry) = frame.symbols.get(name) {
                    return entry.interval.as_ref();
                }
            }
        }
        None
    }

    fn eval_interval(&self, expr: &Expr) -> Option<Interval> {
        let interval = self.eval_interval_unchecked(expr)?;
        if matches!(expr,
            Expr::BinaryOp {
                op: BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Mod
                    | BinaryOp::BitOr | BinaryOp::BitXor | BinaryOp::Shl | BinaryOp::Shr,
                ..
            }
            | Expr::UnaryOp { op: UnaryOp::Neg, .. })
        {
            // Entry facts must describe machine execution too. Checking only
            // the stored variable misses overflow in a nested subexpression.
            // Unsigned arithmetic gets no entry interval, as before: the
            // range check below is a signed one, and the interval arithmetic
            // knows no unsigned quotient. The SMT model handles it instead.
            let ty = self.smt_integer_type(expr).ok()?;
            if !ty.signed {
                return None;
            }
            let bits = ty.bits;
            if bits == 32 && Self::contains_unsigned_literal(expr) {
                // PTX keeps this result unsigned, so widening may zero-extend
                // where LLVM produces a negative signed 64-bit value.
                return None;
            }
            // The operand types must be ones the backends compute alike
            // (`smt_operand_types`). This encoded the whole expression, which
            // also refused every division with a bitwise operand -
            // `(i & 1023) % 8` - though the operand's interval is decided,
            // and gated, by its own `eval_interval`.
            if let Expr::BinaryOp { op: BinaryOp::Div | BinaryOp::Mod, left, right, .. } = expr {
                self.smt_operand_types(left, right).ok()?;
            }
            let limit = 1i128 << (bits - 1);
            if (interval.min as i128) < -limit || (interval.max as i128) >= limit {
                return None;
            }
        }
        Some(interval)
    }

    fn eval_interval_unchecked(&self, expr: &Expr) -> Option<Interval> {
        match expr {
            Expr::IntLit(val, _) => Some(Interval { min: *val, max: *val, trust: 0 }),
            Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } => {
                let value = self.eval_interval(operand)?;
                Some(Interval { min: value.max.checked_neg()?, max: value.min.checked_neg()?, trust: value.trust })
            }
            Expr::Ident(name, _) => self.lookup_interval(name).cloned(),
            // The GPU index intrinsics have ranges the HARDWARE guarantees, so
            // they are the one call shape this domain can evaluate. Without
            // them even `let i = thread_idx_x();` had no interval, so
            // `@invariant(i >= 0)` got no precondition. Composed launch
            // indices must also fit their stored integer width; otherwise
            // `interval_for_type` discards their mathematical interval.
            //
            // Everything asserted here makes an obligation EASIER, which is
            // the direction `CLAUDE.md`'s design rule warns about, so these
            // are CUDA launch-configuration limits and nothing more. Widening
            // a `max` is safe (it weakens what can be concluded); narrowing
            // one, or raising a `min`, would not be.
            // A typed vector's length is what any length can be, 0 to
            // 2^63 - 1: `len` starts at 0, `pop` stops the program at 0, and
            // it never passes the capacity `malloc` gave. No assumption.
            Expr::Call { func, args, .. } if args.is_empty() && self.is_vec_len(func) => {
                Some(Interval { min: 0, max: i64::MAX, trust: 0 })
            }
            // The number of command-line arguments: 0 to argc - 1, argc an int.
            Expr::Call { func, args, .. } if args.is_empty() && self.is_args_len(func) => {
                Some(Interval { min: 0, max: i32::MAX as i64, trust: 0 })
            }
            Expr::Call { func, args, .. } if args.is_empty() => match &**func {
                Expr::Ident(name, _) => gpu_index_interval(name),
                _ => None,
            },
            Expr::BinaryOp { left, op, right, .. } if matches!(op, BinaryOp::BitAnd) => {
                // `x & c` with a NON-NEGATIVE constant mask lies in [0, c]
                // whatever `x` is: the result's set bits are a subset of `c`'s,
                // and `c >= 0` leaves the sign bit clear, so the result cannot
                // be negative and cannot exceed `c`.
                //
                // This is decided BEFORE both operands are required to be
                // bounded, which is the whole point: the masked ring-buffer
                // index (`tail & 1023` into a `[I64; 1024]`) has a completely
                // unbounded left operand, and demanding an interval for it
                // returns `None` before the operator is ever consulted. A
                // negative or non-constant mask falls through to `None`.
                //
                // The mask need not be a constant: any operand proved
                // non-negative bounds the result by its own maximum, whatever
                // the other is (2026-11-05; archive 1857 (b)). Two
                // non-negative operands bound it by the smaller maximum.
                let nonneg = |side: &Expr| self.eval_interval(side).filter(|i| i.min >= 0);
                match (nonneg(left), nonneg(right)) {
                    (Some(l), Some(r)) => Some(Interval { min: 0, max: l.max.min(r.max), trust: l.trust | r.trust }),
                    // The result rests on the mask's range only.
                    (Some(m), None) | (None, Some(m)) => Some(Interval { min: 0, max: m.max, trust: m.trust }),
                    (None, None) => None,
                }
            }
            Expr::BinaryOp { left, op, right, .. } => {
                let lhs = self.eval_interval(left)?;
                let rhs = self.eval_interval(right)?;
                match op {
                    BinaryOp::Add => Some(Interval {
                        min: lhs.min.checked_add(rhs.min)?,
                        max: lhs.max.checked_add(rhs.max)?,
                        trust: lhs.trust | rhs.trust,
                    }),
                    BinaryOp::Sub => Some(Interval {
                        min: lhs.min.checked_sub(rhs.max)?,
                        max: lhs.max.checked_sub(rhs.min)?,
                        trust: lhs.trust | rhs.trust,
                    }),
                    BinaryOp::Mul => {
                        let candidates = [
                            lhs.min.checked_mul(rhs.min)?,
                            lhs.min.checked_mul(rhs.max)?,
                            lhs.max.checked_mul(rhs.min)?,
                            lhs.max.checked_mul(rhs.max)?,
                        ];
                        Some(Interval {
                            min: *candidates.iter().min().unwrap(),
                            max: *candidates.iter().max().unwrap(),
                            trust: lhs.trust | rhs.trust,
                        })
                    }
                    // The rules below hold only where every backend computes the
                    // same value: non-negative operands, for which LLVM's
                    // `srem`/`ashr`, PTX's `rem.s32`/`shr.s32` (or `.u32`) and
                    // Rust's `%`/`>>` agree, and shift amounts inside the
                    // type's width (`eval_interval` checks the result fits the
                    // type, and that the type is signed). Anything else has no
                    // interval: refused as unprovable, not guessed.
                    BinaryOp::Mod if lhs.min >= 0 && rhs.min > 0 => Some(Interval {
                        min: 0,
                        max: lhs.max.min(rhs.max - 1),
                        trust: lhs.trust | rhs.trust,
                    }),
                    BinaryOp::Shr | BinaryOp::Shl if lhs.min >= 0 && rhs.min >= 0 => {
                        let bits = self.smt_integer_type(left).ok()?.bits as i64;
                        if rhs.max >= bits {
                            return None;
                        }
                        if *op == BinaryOp::Shr {
                            Some(Interval { min: lhs.min >> rhs.max, max: lhs.max >> rhs.min, trust: lhs.trust | rhs.trust })
                        } else {
                            // In i128, so `eval_interval`'s range check sees an
                            // overflow rather than a wrapped value.
                            let hi = (lhs.max as i128) << rhs.max;
                            let max = i64::try_from(hi).ok()?;
                            Some(Interval { min: lhs.min << rhs.min, max, trust: lhs.trust | rhs.trust })
                        }
                    }
                    // Both non-negative: no bit above the higher operand's top
                    // bit, and `|` is at least either operand, `^` at least 0;
                    // neither exceeds the sum.
                    BinaryOp::BitOr | BinaryOp::BitXor if lhs.min >= 0 && rhs.min >= 0 => {
                        let top = lhs.max.max(rhs.max);
                        // Every bit up to `top`'s highest, 2^(64 - lz) - 1,
                        // at most i64::MAX (top >= 0, so lz >= 1). Not
                        // `(1i64 << (64 - lz)) - 1`: for top >= 2^62 that is
                        // i64::MIN - 1, which stops a debug build.
                        let ceiling = if top == 0 { 0 } else { (u64::MAX >> top.leading_zeros()) as i64 };
                        let max = ceiling.min(lhs.max.checked_add(rhs.max)?);
                        let min = if *op == BinaryOp::BitOr { lhs.min.max(rhs.min) } else { 0 };
                        Some(Interval { min, max, trust: lhs.trust | rhs.trust })
                    }
                    BinaryOp::Div => {
                        if rhs.min <= 0 && rhs.max >= 0 {
                            None
                        } else {
                            let candidates = [
                                lhs.min.checked_div(rhs.min)?,
                                lhs.min.checked_div(rhs.max)?,
                                lhs.max.checked_div(rhs.min)?,
                                lhs.max.checked_div(rhs.max)?,
                            ];
                            Some(Interval {
                                min: *candidates.iter().min().unwrap(),
                                max: *candidates.iter().max().unwrap(),
                                trust: lhs.trust | rhs.trust,
                            })
                        }
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn insert_var(&mut self, name: String, ty: SemanticType) {
        if let Some(frame) = self.scopes.last_mut() {
            if let Some(entry) = frame.symbols.get_mut(&name) {
                entry.interval = Self::interval_for_type(entry.interval, &ty);
                entry.ty = ty;
            } else {
                frame.symbols.insert(name, SymbolEntry {
                    ty,
                    interval: None,
                    is_explicitly_bounded: false,
                    declared_bounds: None,
                    constraint_info: None,
                    sym: None,
                    vec_facts: None,
                });
            }
        }
    }

    fn lookup_var(&self, name: &str) -> Option<&SemanticType> {
        for frame in self.scopes.iter().rev() {
            if let Some(entry) = frame.symbols.get(name) {
                return Some(&entry.ty);
            }
        }
        None
    }

    fn check_expr_allowing_transfer_use(&mut self, expr: &Expr) -> SemanticType {
        self.allow_transfer_use += 1;
        let ty = self.check_expr(expr);
        self.allow_transfer_use -= 1;
        ty
    }

    fn reject_transfer_escape(&mut self, ty: &SemanticType, span: &Span, context: &str) {
        if *ty == SemanticType::TransferObligation {
            self.errors.push(format!(
                "Line {}: Transfer obligations are linear and may only be consumed by `pipe.wait(...)`, not {}.",
                span.line, context
            ));
        }
    }

    fn root_ident(expr: &Expr) -> Option<String> {
        match expr {
            Expr::Ident(name, _) => Some(name.clone()),
            Expr::Index { base, .. } => Self::root_ident(base),
            Expr::MemberAccess { base, .. } => Self::root_ident(base),
            _ => None,
        }
    }

    fn collect_assigned_vars_in_block(&self, block: &Block, vars: &mut std::collections::HashSet<String>) {
        for stmt in &block.stmts {
            self.collect_assigned_vars_in_stmt(stmt, vars);
        }
    }

    fn collect_assigned_vars_in_stmt(&self, stmt: &Stmt, vars: &mut std::collections::HashSet<String>) {
        match stmt {
            Stmt::Assign { target, .. } | Stmt::CompoundAssign { target, .. } => {
                if let Some(name) = Self::root_ident(target) {
                    vars.insert(name);
                }
            }
            Stmt::For { body, .. } => {
                self.collect_assigned_vars_in_block(body, vars);
            }
            Stmt::While { body, .. } => {
                self.collect_assigned_vars_in_block(body, vars);
            }
            Stmt::If { then_block, else_block, .. } => {
                self.collect_assigned_vars_in_block(then_block, vars);
                if let Some(eb) = else_block {
                    self.collect_assigned_vars_in_block(eb, vars);
                }
            }
            Stmt::Chisel(block, _) | Stmt::SafeBlock(block, _) | Stmt::GhostBlock(block, _) | Stmt::HintBlock { body: block, .. } => {
                self.collect_assigned_vars_in_block(block, vars);
            }
            Stmt::ClockDomainBlock { body, .. } => {
                self.collect_assigned_vars_in_block(body, vars);
            }
            Stmt::CompileTimeAssert { .. } => {}
            Stmt::Expr(expr) => {
                self.collect_assigned_vars_in_expr(expr, vars);
            }
            Stmt::Return(Some(expr), _) => {
                self.collect_assigned_vars_in_expr(expr, vars);
            }
            _ => {}
        }
    }

    fn collect_assigned_vars_in_expr(&self, expr: &Expr, vars: &mut std::collections::HashSet<String>) {
        match expr {
            Expr::BlockExpr(block, _) => {
                self.collect_assigned_vars_in_block(block, vars);
            }
            Expr::BinaryOp { left, right, .. } => {
                self.collect_assigned_vars_in_expr(left, vars);
                self.collect_assigned_vars_in_expr(right, vars);
            }
            Expr::Call { func, args, .. } => {
                self.collect_assigned_vars_in_expr(func, vars);
                for arg in args {
                    self.collect_assigned_vars_in_expr(arg, vars);
                }
            }
            Expr::GenericCall { func, args, .. } => {
                self.collect_assigned_vars_in_expr(func, vars);
                for arg in args {
                    self.collect_assigned_vars_in_expr(arg, vars);
                }
            }
            Expr::Index { base, index, .. } => {
                self.collect_assigned_vars_in_expr(base, vars);
                self.collect_assigned_vars_in_expr(index, vars);
            }
            Expr::MemberAccess { base, .. } => {
                self.collect_assigned_vars_in_expr(base, vars);
            }
            Expr::UnaryOp { operand, .. } | Expr::Cast { expr: operand, .. } => {
                self.collect_assigned_vars_in_expr(operand, vars);
            }
            Expr::StructLit { fields, .. } => {
                for (_, f_expr) in fields {
                    self.collect_assigned_vars_in_expr(f_expr, vars);
                }
            }
            _ => {}
        }
    }

    fn transfer_destination_from_expr(expr: &Expr) -> Option<String> {
        if let Expr::Call { func, args, .. } = expr {
            if let Expr::Ident(fname, _) = &**func {
                if fname == "cp_async" && args.len() >= 2 {
                    return Self::root_ident(&args[1]);
                }
            }
        }
        None
    }

    fn require_destination_ready(&mut self, expr: &Expr, span: &Span) {
        if let Some(name) = Self::root_ident(expr) {
            self.linear_tracker
                .require_destination_ready(&name, span.clone());
        }
    }

    fn check_wait_call(&mut self, base: &Expr, args: &[Expr], span: &Span) -> SemanticType {
        let base_ty = self.check_expr(base);
        self.reject_transfer_escape(&base_ty, span, "as the receiver of a method call");

        if args.is_empty() {
            self.errors.push(format!(
                "Line {}: `pipe.wait(...)` requires at least one Transfer obligation.",
                span.line
            ));
            return SemanticType::Unknown;
        }

        for arg in args {
            let arg_ty = self.check_expr_allowing_transfer_use(arg);
            if arg_ty != SemanticType::TransferObligation {
                self.errors.push(format!(
                    "Line {}: `pipe.wait(...)` expects Transfer obligations as arguments.",
                    span.line
                ));
                continue;
            }

            if let Expr::Ident(var_name, _) = arg {
                if !self.linear_tracker.is_tracked_obligation(var_name) {
                    self.errors.push(format!(
                        "Line {}: `{}` is not a tracked Transfer obligation in this scope.",
                        span.line, var_name
                    ));
                    continue;
                }
                self.linear_tracker
                    .consume_obligation(var_name, span.clone());
            } else {
                self.errors.push(format!(
                    "Line {}: `pipe.wait(...)` requires named Transfer bindings so the obligation can be consumed exactly once.",
                    span.line
                ));
            }
        }

        SemanticType::Unknown
    }

    /// Is this primitive one of Y's numeric scalar types?
    ///
    /// `Q<i>.<f>` counts: a fixed-point accumulator is initialised from a
    /// float literal (`@ZeroDrift let acc: Q32.32 = 0.0;`) and leaving it out
    /// made that a type mismatch.
    /// A short, user-facing name for a `SemanticType`, for diagnostics.
    /// A type as the checker's messages spell it.
    pub(crate) fn type_name(ty: &SemanticType) -> String {
        Self::semantic_type_name(ty)
    }

    fn semantic_type_name(ty: &SemanticType) -> String {
        match ty {
            SemanticType::Primitive(p) => p.clone(),
            SemanticType::GlobalMemory(t) => format!("GlobalMemory<{}>", t),
            SemanticType::Array { element, size } => {
                format!("[{}; {}]", Self::semantic_type_name(element), size)
            }
            SemanticType::Reference { inner, mutable } => format!(
                "&{}{}",
                if *mutable { "mut " } else { "" },
                Self::semantic_type_name(inner)
            ),
            SemanticType::Vector(inner, _) => {
                format!("Vec<{}>", Self::semantic_type_name(inner))
            }
            SemanticType::Map(k, v) => {
                format!("HashMap<{}, {}>", Self::semantic_type_name(k), Self::semantic_type_name(v))
            }
            SemanticType::Pipeline => "Pipeline".into(),
            SemanticType::TransferObligation => "TransferObligation".into(),
            SemanticType::Func { params, ret } => {
                let ps = params.iter().map(Self::semantic_type_name).collect::<Vec<_>>().join(", ");
                match &**ret {
                    SemanticType::Void => format!("fn({})", ps),
                    r => format!("fn({}) -> {}", ps, Self::semantic_type_name(r)),
                }
            }
            other => format!("{:?}", other),
        }
    }

    /// The types `as` converts between: the integers and F32 / F64.
    ///
    /// F16 and BF16 are left out (a PTX kernel refuses an F16 value, §20.5),
    /// and so are Q formats, whose stored integer is not their value, and
    /// `bool`. Each would need its own rule; none has a user yet.
    fn is_cast_primitive(name: &str) -> bool {
        matches!(
            name,
            "I8" | "I16" | "I32" | "I64" | "U8" | "U16" | "U32" | "U64" | "F32" | "F64"
                | "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64" | "f32" | "f64"
        )
    }

    /// Only literals and operators on them: no value with a declared type.
    fn is_literal_only(expr: &Expr) -> bool {
        match expr {
            Expr::IntLit(..) | Expr::FloatLit(..) | Expr::BoolLit(..) | Expr::CharLit(..) => true,
            Expr::UnaryOp { operand, .. } => Self::is_literal_only(operand),
            Expr::BinaryOp { left, right, .. } => {
                Self::is_literal_only(left) && Self::is_literal_only(right)
            }
            _ => false,
        }
    }

    /// The type of `operand as to`, or `Unknown` with an error.
    ///
    /// A literal operand is refused: a bare literal has no type of its own -
    /// this checker defaults a float literal to F32 where the LLVM backend
    /// makes it a double - so `0.1 as F64` would convert a different value on
    /// different backends. Writing the literal at the type wanted
    /// (`let x: F64 = 0.1;`) says the same thing without the ambiguity.
    fn check_cast(&mut self, from: &SemanticType, to: &SemanticType, operand: &Expr,
                  span: &Span) -> SemanticType {
        // Targets stop at 32 and 64 bits. In a PTX kernel an 8- or 16-bit type
        // is a memory format only - a value is promoted to 32 bits in a
        // register and `U8 + U8` does not wrap at 255 (ptx_emitter
        // `ScalarTy::promoted`) - while the LLVM backend has real i8 values,
        // so `(x as U8) + 1` would wrap on one backend and not the other.
        let to_name = match to {
            SemanticType::Primitive(n)
                if Self::is_cast_primitive(n)
                    && !matches!(n.as_str(), "I8" | "I16" | "U8" | "U16" | "i8" | "i16" | "u8" | "u16") =>
            {
                n.clone()
            }
            other => {
                self.errors.push(format!(
                    "Line {}: Cannot cast to `{}`: `as` converts to I32, I64, U32, U64, \
                     F32 or F64.",
                    span.line,
                    Self::semantic_type_name(other)
                ));
                return SemanticType::Unknown;
            }
        };
        if Self::is_literal_only(operand) {
            self.errors.push(format!(
                "Line {}: Cast of a literal: write the literal at the type you want \
                 (`let x: {} = ...;`) instead of `... as {}`. A bare literal has no \
                 type of its own for `as` to convert from.",
                span.line, to_name, to_name
            ));
            return SemanticType::Unknown;
        }
        match from {
            SemanticType::Primitive(n) if Self::is_cast_primitive(n) => {
                SemanticType::Primitive(to_name)
            }
            // No information about the operand: the backend that lowers the
            // cast must name its type or refuse; it never guesses one.
            SemanticType::Unknown => SemanticType::Primitive(to_name),
            other => {
                self.errors.push(format!(
                    "Line {}: Cannot cast a `{}` to `{}`: `as` converts between the \
                     integer types, F32 and F64.",
                    span.line,
                    Self::semantic_type_name(other),
                    to_name
                ));
                SemanticType::Unknown
            }
        }
    }

    fn is_numeric_primitive(name: &str) -> bool {
        if let Some(rest) = name.strip_prefix('Q') {
            if let Some((i, f)) = rest.split_once('.') {
                if !i.is_empty()
                    && !f.is_empty()
                    && i.bytes().all(|b| b.is_ascii_digit())
                    && f.bytes().all(|b| b.is_ascii_digit())
                {
                    return true;
                }
            }
        }
        matches!(
            name,
            "I8" | "I16" | "I32" | "I64"
                | "U8" | "U16" | "U32" | "U64"
                | "F16" | "BF16" | "F32" | "F64"
                | "i8" | "i16" | "i32" | "i64"
                | "u8" | "u16" | "u32" | "u64"
                | "f16" | "f32" | "f64"
        )
    }

    /// A branch condition must be a boolean.
    ///
    /// `if 1 { ... }` type-checked and reached the backends: `--emit-cpu`
    /// printed Rust with a literal `if 1 {` in it, which rustc rejects
    /// ("expected `bool`, found integer"). `tests/test_drift.ysu` is exactly
    /// this program.
    ///
    /// Unknown is not evidence of a boolean. Named functions and scalar
    /// operators now carry result types, so a condition must resolve to bool.
    fn require_bool_condition(&mut self, ty: &SemanticType, kw: &str, span: Span) {
        if is_tribool(ty) {
            self.errors.push(format!(
                "Line {}: `{}` condition is a Tribool, which may be unknown. Write `{} certainly(c)` \
                 (only when it is surely true) or `{} possibly(c)` (unless it is surely false).",
                span.line, kw, kw, kw
            ));
            return;
        }
        if !matches!(ty, SemanticType::Primitive(name) if name.eq_ignore_ascii_case("bool")) {
            self.errors.push(format!(
                "Line {}: `{}` condition has type {}, not a boolean. Y has no implicit truthiness; write a comparison such as `{} x != 0`.",
                span.line, kw, Self::semantic_type_name(ty), kw
            ));
        }
    }

    /// `@divergence(uniform)` claims every lane of a warp takes the branch
    /// the same way: its condition (or a `for`'s bounds) must be at least as
    /// uniform as a warp, by the analysis the PTX backend refuses divergent
    /// collectives with (`crate::uniformity`).
    ///
    /// It was checked by looking for identifiers containing `threadIdx` or
    /// `laneId`, which no Y program spells - the thread index is the call
    /// `thread_idx_x()` - so `@divergence(uniform) if thread_idx_x() < 20`
    /// was accepted, and so was a condition on any value computed from it.
    /// Outside a kernel one thread runs the code and the claim holds.
    fn check_uniformity(&mut self, expr: &Expr, what: &str) {
        let Some(u) = self.kernel_uniformity.as_ref() else { return };
        if u.of(expr) == crate::uniformity::Uniform::Thread {
            let why = u.why(expr);
            self.errors.push(format!(
                "Line {}: `@divergence(uniform)` claims every lane of a warp takes this {} the same \
                 way, but its {} can differ between the lanes of a warp: it reads {}. Remove the \
                 annotation, or branch on values every lane shares - constants, kernel parameters, \
                 the block and grid built-ins, a warp reduction's result.",
                expr.span().line,
                what,
                if what == "for" { "bounds" } else { "condition" },
                why
            ));
        }
    }

    // ── AST Traversal ───────────────────────────────────────

    pub fn check_program(&mut self, prog: &Program) {
        set_vec_structs(&prog.items);
        SAFE_INDICES.with(|set| {
            set.borrow_mut().clear();
        });
        INDEX_ARRAY_SIZES.with(|map| {
            map.borrow_mut().clear();
        });
        INDEX_SWIZZLES.with(|map| {
            map.borrow_mut().clear();
        });
        // Predeclare named types before resolving signatures, including types
        // whose declarations follow the functions that use them.
        fn named_types(tc: &mut TypeChecker, items: &[Item]) {
            for item in items {
                match item {
                    Item::Struct(s) => {
                        tc.refuse_reserved_type_name(&s.name, "struct", s.span.line);
                        tc.structs.insert(s.name.clone(), HashMap::new());
                    }
                    Item::Enum(e) => {
                        tc.refuse_reserved_type_name(&e.name, "enum", e.span.line);
                        tc.enums.insert(e.name.clone(), e.clone());
                    }
                    Item::Module(m) => named_types(tc, &m.items),
                    _ => {}
                }
            }
        }
        named_types(self, &prog.items);
        for item in &prog.items {
            match item {
                Item::Func(f) if f.generic_params.is_empty() => {
                    self.value_fns.insert(f.name.clone());
                }
                Item::Kernel(k) => {
                    self.kernel_names.insert(k.name.clone());
                }
                _ => {}
            }
        }
        self.refuse_duplicate_definitions(&prog.items);
        // Collect function signatures first
        for item in &prog.items {
            self.collect_signatures_item(item);
        }
        // Parameter facts (`vec_facts.rs`) are read at every call, so every
        // top-level function's parameters are known before any body is.
        VEC_PROVED.with(|s| s.borrow_mut().clear());
        VEC_ELEM_CHECKS.with(|s| s.borrow_mut().clear());
        VEC_LEN_CHECKS.with(|s| s.borrow_mut().clear());
        CALL_FACTS.with(|s| s.borrow_mut().clear());
        for item in &prog.items {
            if let Item::Func(f) = item {
                if !f.generic_params.is_empty() {
                    continue;
                }
                self.vf_fns.insert(f.name.clone(), f.params.clone());
                if f.params.iter().any(|p| p.bounds.is_some() || p.vec_facts.is_some()) {
                    self.vf_fact_fns.insert(f.name.clone());
                }
            }
        }

        for item in &prog.items {
            self.check_item(item);
        }
        self.finish_index_facts();
        self.finish_proof_uses();
    }

    /// One namespace holds every top-level `fn` and `kernel`, every `impl`
    /// method (`Type_method`) and every enum constructor (`Enum_Variant`). A
    /// name defined twice in it was not refused: this checker kept the second
    /// signature, the LLVM module then failed inside clang with no reason
    /// given, `--emit-llvm` and `--emit-cpu` wrote output that does not
    /// compile, and only `--emit-native` said what was wrong.
    fn refuse_duplicate_definitions(&mut self, items: &[Item]) {
        let mut defs: Vec<(String, String, usize)> = Vec::new();
        for item in items {
            match item {
                Item::Func(f) => defs.push((f.name.clone(), format!("fn {}", f.name), f.span.line)),
                Item::Kernel(k) => defs.push((k.name.clone(), format!("kernel {}", k.name), k.span.line)),
                Item::Impl(imp) => {
                    for m in &imp.methods {
                        defs.push((
                            format!("{}_{}", imp.target_type, m.name),
                            format!("fn {}::{}", imp.target_type, m.name),
                            m.span.line,
                        ));
                    }
                }
                Item::Enum(e) => {
                    for v in &e.variants {
                        defs.push((
                            format!("{}_{}", e.name, v.name),
                            format!("{}::{}", e.name, v.name),
                            v.span.line,
                        ));
                    }
                }
                _ => {}
            }
        }
        let mut seen: HashMap<String, (String, usize)> = HashMap::new();
        for (key, shown, line) in defs {
            match seen.get(&key) {
                Some((first, first_line)) => self.errors.push(format!(
                    "Line {}: `{}` is defined twice (`{}` at line {}, and again at line {}); \
                     every call would reach only one of them.",
                    line, shown, first, first_line, line
                )),
                None => {
                    seen.insert(key, (shown, line));
                }
            }
        }
    }

    fn collect_signatures_item(&mut self, item: &Item) {
        match item {
            // A generic function has no signature of its own: each call names
            // a copy with one (`crate::generics`).
            Item::Func(f) if !f.generic_params.is_empty() => {}
            Item::Func(f) => {
                let mut params = Vec::new();
                for p in &f.params {
                    params.push(self.resolve_type(&p.ty));
                }
                let result = f.ret_ty.as_ref().map(|t| self.resolve_type(t)).unwrap_or(SemanticType::Void);
                self.functions.insert(f.name.clone(), FunctionSignature { params, result });
            }
            Item::Kernel(k) => {
                let params: Vec<SemanticType> = k.params.iter().map(|p| self.resolve_type(&p.ty)).collect();
                for (p, t) in k.params.iter().zip(&params) {
                    self.refuse_interval_slot(t, &format!("kernel parameter `{}`", p.name), k.span.line);
                }
                self.functions.insert(k.name.clone(), FunctionSignature { params, result: SemanticType::Void });
            }
            Item::Enum(e) => {
                for variant in &e.variants {
                        let params: Vec<SemanticType> = variant.fields.iter().flatten().map(|t| self.resolve_type(t)).collect();
                        for t in &params {
                            self.refuse_interval_slot(t, &format!("a field of enum variant `{}::{}`", e.name, variant.name), e.span.line);
                        }
                        self.functions.insert(format!("{}_{}", e.name, variant.name), FunctionSignature {
                            params, result: SemanticType::Primitive(e.name.clone()),
                        });
                }
            }
            Item::Impl(imp) => {
                for f in &imp.methods {
                    let mut params = Vec::new();
                    for p in &f.params {
                        params.push(self.resolve_type(&p.ty));
                    }
                    let result = f.ret_ty.as_ref().map(|t| self.resolve_type(t)).unwrap_or(SemanticType::Void);
                    self.functions.insert(format!("{}_{}", imp.target_type, f.name), FunctionSignature { params, result });
                }
            }
            Item::Const(c) => {
                self.check_function_type(&c.ty, &format!("constant `{}`", c.name), false);
                let resolved = self.resolve_type(&c.ty);
                self.refuse_interval_slot(&resolved, &format!("constant `{}`", c.name), c.span.line);
                self.insert_var(c.name.clone(), resolved);
            }
            Item::Struct(s) => {
                let mut fields = HashMap::new();
                for f in &s.fields {
                    self.check_function_type(&f.ty, &format!("field `{}` of struct `{}`", f.name, s.name), false);
                    let t = self.resolve_type(&f.ty);
                    // A field's memory starts as zeros, which is no vector
                    // or map: `h.v.push(3)` ran off a null header.
                    if matches!(t, SemanticType::Vector(..) | SemanticType::Map(..)) {
                        self.errors.push(format!(
                            "Line {}: field `{}` of struct `{}` is a `{}`: a struct cannot hold a vector or a \
                             map (manual 8.3); keep it in a variable and pass it beside the struct.",
                            match &f.ty {
                                Type::Generic { span, .. } => span.line,
                                _ => s.span.line,
                            },
                            f.name,
                            s.name,
                            if matches!(t, SemanticType::Map(..)) { "HashMap" } else { "Vec" }
                        ));
                    }
                    self.refuse_interval_slot(&t, &format!("field `{}` of struct `{}`", f.name, s.name), s.span.line);
                    fields.insert(f.name.clone(), t);
                }
                self.structs.insert(s.name.clone(), fields);
            }
            Item::Module(m) => {
                for inner_item in &m.items {
                    self.collect_signatures_item(inner_item);
                }
            }
            _ => {}
        }
    }

    fn check_item(&mut self, item: &Item) {
        match item {
            Item::StaticAssert(a) => self.check_compile_time_assert(&a.condition, &a.message, &a.span),
            Item::Kernel(k) => {
                // A kernel has no `@unsafe`: it is always checked in strict mode.
                self.enter_item(k.name.clone(), "kernel", format!("kernel {}", k.name), &k.span, &k.body, true);
                self.check_kernel(k)
            }
            // Checked once per copy; a program that reaches here with one
            // was not expanded (`crate::generics::unexpanded`).
            Item::Func(f) if !f.generic_params.is_empty() => {
                if !self.discovery {
                    self.errors.push(crate::generics::unexpanded(&Program { items: vec![item.clone()] }).unwrap_or_default());
                }
            }
            Item::Func(f) => {
                self.enter_item(f.name.clone(), "fn", format!("fn {}", f.name), &f.span, &f.body, f.is_safe);
                let before = self.errors.len();
                self.check_func(f);
                // An error in a generic function's body is an error of the
                // copy for one list of types: say which.
                if let Some(copy) = &f.copy_of {
                    for e in &mut self.errors[before..] {
                        e.push_str(&format!(" (in `{}`, the copy of a generic function for these types)", copy));
                    }
                }
            }
            Item::Impl(imp) => {
                for f in &imp.methods {
                    self.enter_item(
                        format!("{}_{}", imp.target_type, f.name),
                        "method",
                        format!("fn {}::{}", imp.target_type, f.name),
                        &f.span,
                        &f.body,
                        f.is_safe,
                    );
                    self.check_func(f);
                }
            }
            Item::Module(m) => {
                self.zk_safe_stack.push(m.is_zk_safe);
                self.zk_allow_unconstrained_stack.push(m.is_zk_allow_unconstrained);
                for inner_item in &m.items {
                    self.check_item(inner_item);
                }
                self.zk_allow_unconstrained_stack.pop();
                self.zk_safe_stack.pop();
            }
            // The Y command line proves prove blocks and takes them out of
            // the program before it is checked (`crate::prove::run_program`).
            // Any other way here (the CPU JIT's source API, the C API) does
            // not run them, so the program is refused rather than compiled
            // with the statement unproved.
            Item::Prove(d) => self.errors.push(format!(
                "Line {}: prove {}: this entry point does not run prove blocks, so it refuses \
                 the program rather than drop the statement unproved; compile it with the Y \
                 command line (`Y program.ysu`), which proves it",
                d.span.line, d.name
            )),
            _ => {}
        }
    }

    fn check_kernel(&mut self, kernel: &KernelDecl) {
        self.push_scope();

        // Register params
        for param in &kernel.params {
            self.check_function_type(&param.ty, &format!("parameter `{}` of kernel `{}`", param.name, kernel.name), false);
            let sty = self.resolve_type(&param.ty);
            if sty == SemanticType::TransferObligation {
                self.errors.push(format!(
                    "Line {}: Kernel parameters cannot have Transfer type. Transfer obligations must be created and discharged within the kernel body.",
                    param.span.line
                ));
            }
            self.insert_var(param.name.clone(), sty);
            self.set_signal_constraint(param.name.clone(), ConstraintState::Constrained, param.span.clone());
        }

        self.kernel_uniformity = Some(crate::uniformity::Uniformity::of_body(&kernel.body));
        self.in_kernel_body = true;
        self.check_block(&kernel.body);
        self.in_kernel_body = false;
        self.kernel_uniformity = None;

        self.verify_kernel_coherence(kernel);
        self.verify_tile_gemm_kernel(kernel);

        self.pop_scope();
    }

    /// Validates a kernel-level `@tile(M, N, K)` directive (see
    /// `KernelDecl::tile`'s doc comment) - promotes it from
    /// parseable-but-unchecked to a real, enforced precondition before
    /// `ptx_emitter` trusts it to dispatch to tile-aware Tensor Core GEMM
    /// codegen instead of the normal generic per-statement lowering. Runs
    /// regardless of target backend, like the rest of type_checker, but only
    /// has any effect on kernels that opt in by writing `@tile(...)` before
    /// `kernel` - kernels without it are completely untouched.
    fn verify_tile_gemm_kernel(&mut self, kernel: &KernelDecl) {
        let tile = match &kernel.tile {
            Some(t) => t,
            None => return,
        };

        fn as_positive_i64(e: &Expr) -> Option<i64> {
            match e {
                Expr::IntLit(v, _) if *v > 0 => Some(*v),
                _ => None,
            }
        }

        if as_positive_i64(&tile.block_m).is_none() || as_positive_i64(&tile.block_n).is_none() {
            self.errors.push(format!(
                "Line {}: Kernel-level @tile(M, N, K) on `{}` requires M and N to be positive integer literals (the compile-time GEMM problem size this kernel is specialized for).",
                tile.span.line, kernel.name
            ));
        }
        if tile.block_k.as_deref().and_then(as_positive_i64).is_none() {
            self.errors.push(format!(
                "Line {}: Kernel-level @tile(M, N, K) on `{}` requires K (the third argument) - unlike the loop-scoped use of @tile, K is not optional here, and must be a positive integer literal.",
                tile.span.line, kernel.name
            ));
        }

        fn is_global_memory_of(ty: &Type, elem: &str) -> bool {
            matches!(
                ty,
                Type::Generic { base, args, .. }
                    if base == "GlobalMemory"
                        && matches!(
                            args.as_slice(),
                            [GenericArg::Type(Type::Primitive(p, _))] if p == elem
                        )
            )
        }
        // A `_splitk<S>` or `_splitk` name selects the split-K F16 GEMM, (A,
        // B: GlobalMemory<F16>, C, Partial: GlobalMemory<F32>), whose types
        // are the bias shape's: `PtxEmitter::gemm_split_k` and
        // `gemm_split_k_shape` decide it in codegen and decide it here, so the
        // two cannot disagree. A malformed suffix or another shape under such
        // a name is refused rather than compiled as what its types match.
        // `_splitk` splits only where the split-K rule finds a split that
        // `gemm_split_k_shape` accepts, so its dimensions need only be the
        // GEMM's.
        if let Some(split) = crate::ptx_emitter::PtxEmitter::gemm_split_k(&kernel.name) {
            let shape_ok = kernel.params.len() == 4
                && ["F16", "BF16"].iter().any(|e| {
                    is_global_memory_of(&kernel.params[0].ty, e) && is_global_memory_of(&kernel.params[1].ty, e)
                })
                && is_global_memory_of(&kernel.params[2].ty, "F32")
                && is_global_memory_of(&kernel.params[3].ty, "F32");
            let dims = (
                as_positive_i64(&tile.block_m).and_then(|v| u32::try_from(v).ok()),
                as_positive_i64(&tile.block_n).and_then(|v| u32::try_from(v).ok()),
                tile.block_k.as_deref().and_then(as_positive_i64).and_then(|v| u32::try_from(v).ok()),
            );
            let why = match split {
                Err(why) => Some(why),
                Ok(_) if !shape_ok => Some(format!(
                    "a split-K GEMM (`_splitk<S>` or `_splitk`) takes exactly (A, B: GlobalMemory<F16>, C, Partial: GlobalMemory<F32>), or the same with A, B: GlobalMemory<BF16>; found {} parameter(s)",
                    kernel.params.len()
                )),
                Ok(split) => match (dims, split) {
                    ((Some(m), Some(n), Some(k)), crate::ptx_emitter::SplitK::Fixed(s)) => crate::ptx_emitter::PtxEmitter::gemm_split_k_shape(m, n, k, s).err(),
                    ((Some(_), Some(_), Some(_)), crate::ptx_emitter::SplitK::Auto) => None,
                    _ => Some("M, N and K must be positive integer literals below 2^32".into()),
                },
            };
            if let Some(why) = why {
                self.errors.push(format!(
                    "Line {}: Kernel-level @tile(M, N, K) on `{}`: {}",
                    tile.span.line, kernel.name, why
                ));
            }
            return;
        }

        // A 5-parameter shape (A, B: GlobalMemory<F32>, scale_a, scale_b:
        // F32 scalar, C: GlobalMemory<F32>) is accepted separately from the
        // 3/4-param F16 shapes below: A/B are quantized to e4m3 on the fly
        // (fused - see ptx_emitter::emit_fp8_gemm_kernel's doc comment) via
        // mma.sync.m16n8k32.row.col.f32.e4m3.e4m3.f32 (Ada/sm_89-compatible,
        // unlike the Hopper-only WGMMA path), scale_a/scale_b are the
        // per-tensor dequant scales (typically amax/448 - the caller's/
        // launcher's responsibility to compute, not this kernel's), applied
        // to the f32 accumulator in the epilogue. Checked positionally, told
        // apart from the F16 shapes purely by param count (5) - see
        // `ptx_emitter::tile_gemm_fp8_operands`'s doc comment, which this
        // must never disagree with about which shape a given kernel is.
        //
        // The same 5 parameters with A, B: GlobalMemory<E4M3> are the GEMM
        // over already-quantised e4m3 bytes, A [M][K] and B [N][K]
        // (`ptx_emitter::emit_fp8_e4m3_gemm_kernel`): A's element type picks
        // the form, as `tile_gemm_fp8_operands` is asked for each in turn.
        if kernel.params.len() == 5 {
            fn is_scalar_f32(ty: &Type) -> bool {
                matches!(ty, Type::Primitive(p, _) if p == "F32")
            }
            let ab = if is_global_memory_of(&kernel.params[0].ty, "E4M3") { "E4M3" } else { "F32" };
            let ab_ty = format!("GlobalMemory<{}>", ab);
            let expected = [ab_ty.as_str(), ab_ty.as_str(), "F32", "F32", "GlobalMemory<F32>"];
            let checks: [bool; 5] = [
                is_global_memory_of(&kernel.params[0].ty, ab),
                is_global_memory_of(&kernel.params[1].ty, ab),
                is_scalar_f32(&kernel.params[2].ty),
                is_scalar_f32(&kernel.params[3].ty),
                is_global_memory_of(&kernel.params[4].ty, "F32"),
            ];
            let bad_params: Vec<String> = kernel
                .params
                .iter()
                .zip(checks.iter())
                .enumerate()
                .filter(|(_, (_, ok))| !**ok)
                .map(|(i, (p, _))| format!("{} (expected {})", p.name, expected[i]))
                .collect();
            if !bad_params.is_empty() {
                self.errors.push(format!(
                    "Line {}: Kernel-level @tile(M, N, K) on `{}` with 5 parameters requires (A, B: GlobalMemory<F32>, scale_a, scale_b: F32, C: GlobalMemory<F32>) for a fused FP8 (e4m3) GEMM - A/B are quantized on the fly, scale_a/scale_b dequant the f32 accumulator - or the same with A, B: GlobalMemory<E4M3> (A [M][K], B [N][K]) for e4m3 inputs. Mismatched param(s): {}.",
                    tile.span.line, kernel.name, bad_params.join(", ")
                ));
            }
            return;
        }

        // A, B are the f16 Tensor Core operands; C is the accumulator/output
        // in f32 (matching wmma's f16-in/f32-out contract - see
        // ptx_emitter::emit_tensor_core_gemm_kernel, which hardcodes 4
        // bytes/element and `wmma.store.d...f32` for C specifically). Two
        // 4-parameter shapes are also accepted, told apart purely by
        // param[2]'s element type (matching ptx_emitter's own dispatch
        // logic exactly, so type-checking and codegen never disagree about
        // which shape a given kernel is):
        // - (A, B, Bias, C): Bias is F32, sitting in the same "everything
        //   past the two F16 operands" bucket as C - see
        //   `ptx_emitter::tile_gemm_operands`'s doc comment for the fused
        //   GEMM+Bias+ReLU epilogue this shape dispatches to.
        // - (X, W_gate, W_up, Out): W_up is F16 (unlike Bias) since it's a
        //   second Tensor Core operand, not an epilogue addend - see
        //   `ptx_emitter::tile_gemm_swiglu_operands`'s doc comment for the
        //   fused Linear+SwiGLU epilogue this shape dispatches to.
        // - (A, B: GlobalMemory<I8>, C: GlobalMemory<I32>): the exact int8
        //   Tensor Core GEMM over `mma.sync.m16n8k32.s32.s8.s8.s32`. Told
        //   apart from the f16 shape by its element types alone, which is
        //   enough because no other accepted shape mentions I8.
        //
        //   **This list and `ptx_emitter`'s dispatch chain are two
        //   implementations of one rule** — the comment above says so, and it
        //   is the hazard `CLAUDE.md`'s design-rule table describes. A shape
        //   accepted here but not recognised there falls through to generic
        //   scalar lowering, which silently computes something else; a shape
        //   recognised there but rejected here is unreachable. Change both.
        if kernel.params.len() == 3
            && is_global_memory_of(&kernel.params[0].ty, "I8")
            && is_global_memory_of(&kernel.params[1].ty, "I8")
            && is_global_memory_of(&kernel.params[2].ty, "I32")
        {
            return;
        }

        // - (A, B, C: GlobalMemory<F32>): the FP32 GEMM on CUDA cores
        //   (`ptx_emitter::f32_simt_gemm`), recognised there by
        //   `tile_gemm_f32_operands` on the same three element types.
        // - (A, B, C: GlobalMemory<F32>, W: GlobalMemory<U64>): the same GEMM
        //   with a workspace, which lets it split K in order
        //   (`f32_gemm_streamk_plan`). Told apart from every other 4-parameter
        //   shape by its element types: the others start with two F16s.
        if (kernel.params.len() == 3 || (kernel.params.len() == 4 && is_global_memory_of(&kernel.params[3].ty, "U64")))
            && (0..3).all(|i| is_global_memory_of(&kernel.params[i].ty, "F32"))
        {
            return;
        }

        // - (A, B: I8, Sa, Sb, Bias, C: F32): the same int8 mma with a fused
        //   scaled epilogue, `C = acc * Sa[row] * Sb[col] + Bias[col]`. Told
        //   apart from the plain int8 shape by its parameter COUNT, matching
        //   `ptx_emitter::tile_gemm_int8_scaled_operands`, which is tried
        //   first in the dispatch chain for the same reason.
        if kernel.params.len() == 6
            && is_global_memory_of(&kernel.params[0].ty, "I8")
            && is_global_memory_of(&kernel.params[1].ty, "I8")
            && (2..6).all(|i| is_global_memory_of(&kernel.params[i].ty, "F32"))
        {
            return;
        }

        // A, B: F16, or BF16 for the plain, bias and split-K shapes (the
        // fused SwiGLU has no BF16 form). A's element picks the operand type,
        // as `ptx_emitter::tile_gemm_operands` reads it.
        let ab = if kernel.params.first().is_some_and(|p| is_global_memory_of(&p.ty, "BF16")) { "BF16" } else { "F16" };
        let is_swiglu_shape = ab == "F16" && kernel.params.len() == 4 && is_global_memory_of(&kernel.params[2].ty, "F16");
        let expected_elem = |i: usize| if i < 2 { ab } else if is_swiglu_shape && i == 2 { "F16" } else { "F32" };
        let bad_params: Vec<String> = kernel
            .params
            .iter()
            .enumerate()
            .filter(|(i, p)| !is_global_memory_of(&p.ty, expected_elem(*i)))
            .map(|(i, p)| format!("{} (expected GlobalMemory<{}>)", p.name, expected_elem(i)))
            .collect();

        if (kernel.params.len() != 3 && kernel.params.len() != 4) || !bad_params.is_empty() {
            self.errors.push(format!(
                "Line {}: Kernel-level @tile(M, N, K) on `{}` accepts these shapes, and codegen binds them POSITIONALLY:\n\
                 \x20 3  (A, B: GlobalMemory<F16>, C: GlobalMemory<F32>)                                  plain GEMM\n\
                 \x20 3  (A, B: GlobalMemory<BF16>, C: GlobalMemory<F32>)                                 plain BF16 GEMM (also the bias and split-K shapes)\n\
                 \x20 4  (A, B: GlobalMemory<F16>, Bias, C: GlobalMemory<F32>)                            fused GEMM+Bias+ReLU\n\
                 \x20 4  (A, B: GlobalMemory<F16>, C, Partial: GlobalMemory<F32>), named <name>_splitk<S> split-K GEMM\n\
                 \x20 4  (X, W_gate, W_up: GlobalMemory<F16>, Out: GlobalMemory<F32>)                     fused Linear+SwiGLU\n\
                 \x20 3  (A, B: GlobalMemory<I8>, C: GlobalMemory<I32>)                                   int8 Tensor Core GEMM\n\
                 \x20 3  (A, B, C: GlobalMemory<F32>)                                                     FP32 GEMM (CUDA cores)\n\
                 \x20 4  (A, B, C: GlobalMemory<F32>, W: GlobalMemory<U64>)                              FP32 GEMM, K split in order\n\
                 \x20 5  (A, B: GlobalMemory<F32>, scale_a, scale_b: F32, C: GlobalMemory<F32>)           fused FP8 (e4m3) GEMM\n\
                 \x20 5  (A, B: GlobalMemory<E4M3>, scale_a, scale_b: F32, C: GlobalMemory<F32>)          FP8 GEMM, e4m3 A [M][K], B [N][K]\n\
                 \x20 6  (A, B: GlobalMemory<I8>, Sa, Sb, Bias, C: GlobalMemory<F32>)                     int8 GEMM + scaled epilogue\n\
                 Found {} parameter(s){}.",
                tile.span.line,
                kernel.name,
                kernel.params.len(),
                if bad_params.is_empty() {
                    String::new()
                } else {
                    format!(", mismatched param(s): {}", bad_params.join(", "))
                }
            ));
        }
    }

    /// Refuses the two function attributes that reach `FuncDecl` and are read
    /// by nothing.
    ///
    /// **Both were measured byte-identically inert before this was written**:
    /// the same function with and without the attribute emits the same LLVM IR
    /// and the same `--emit-cpu` blob, and `grep` finds zero readers of
    /// `f.is_hdl_emit` / `f.is_ghost` outside `parser.rs` and `ast.rs`. That
    /// consumer count is the sharp predicate, and the obvious one is a NULL
    /// METRIC: diffing the emitted artifact reports `@safe`, `@unsafe`,
    /// `@zk_safe` and `@zk_allow_unconstrained` as inert too, because those are
    /// CHECKERS - they change what is refused, not what is emitted, so on a
    /// program with nothing to check they legitimately change nothing.
    ///
    /// This is the `@zk_target(scheme = "plonkish")` shape: a directive a user
    /// can select that changes nothing, with a clean compile and no sign the
    /// annotation was discarded. Refusing is the fix, not a stopgap.
    ///
    /// The two are refused for DIFFERENT reasons and the distinction is why
    /// `@ptx_emit` is deliberately left alone (see the census gate):
    ///
    /// * `@hdl_emit` names a backend that **does not exist**. There is no HDL
    ///   emitter in this compiler and nothing for it to lower to, ever.
    /// * `@ghost` is real at a different SYNTACTIC SITE. `@ghost { .. }` is
    ///   the documented form and is lowered by six backends (`@ghost let ..`
    ///   does not parse); the function attribute parsed and was dropped. That is
    ///   "a guard consulted at one site" read across syntax rather than across
    ///   call sites, and it is the worse direction, because a user who has used
    ///   the block form successfully will reasonably expect the function form
    ///   to work.
    ///
    /// Note what is NOT claimed: a `@ghost` BLOCK is emitted in full, not
    /// stripped. `tests/directives_are_consumed_or_refused.rs` runs one and
    /// measures 7 where a stripped block gives 0. Stripping it is a feature -
    /// it would have to refuse a ghost block that writes non-ghost state, which
    /// is exactly what that probe does - not a typo, so it is recorded rather
    /// than done.
    fn refuse_inert_attributes(&mut self, f: &FuncDecl) {
        if f.is_hdl_emit {
            self.errors.push(format!(
                "Line {}: `@hdl_emit` on `{}` is not implemented. Y has no HDL backend, so \
                 there is nothing for it to lower to.\n  \
                 hint: remove the attribute. Select a backend with a CLI flag - `--emit-ptx`, \
                 `--emit-llvm`, `--emit-cpu`, `--emit-native` or `--target=r1cs`.\n  \
                 note: this previously parsed, was stored on the function, was read by nothing, \
                 and exited 0 - the emitted artifact was byte-identical to the undecorated one.",
                f.span.line, f.name
            ));
        }
        if f.is_ghost {
            self.errors.push(format!(
                "Line {}: `@ghost` on a function (`{}`) is not implemented and was silently \
                 ignored.\n  \
                 hint: `@ghost` applies to a BLOCK (`@ghost {{ .. }}`); `@ghost let ..` does not \
                 parse. Delete the function instead, or move its body into a `@ghost` block at \
                 the call site.\n  \
                 note: a `@ghost` block is EMITTED, not stripped - it costs the cycles its \
                 statements cost.",
                f.span.line, f.name
            ));
        }
        // `@tile(M, N, K)` on a `kernel` selects the tensor-core GEMM
        // lowering. On a `fn` it was stored and read by nothing that tiles:
        // its one reader excluded the function from the LLVM backend's scalar
        // helper analysis, and the emitted code was otherwise unchanged.
        if let Some(t) = &f.tile {
            self.errors.push(format!(
                "Line {}: `@tile` on a function (`{}`) is not implemented. Nothing tiles a `fn` \
                 for it: it used to parse and change nothing.\n  \
                 hint: remove the attribute. `@tile(M, N, K)` on a `kernel` is a different \
                 directive: it selects the tensor-core GEMM lowering.",
                t.span.line, f.name
            ));
        }
    }

    fn check_func(&mut self, f: &FuncDecl) {
        self.refuse_inert_attributes(f);
        for p in &f.params {
            self.check_function_type(&p.ty, &format!("parameter `{}` of `fn {}`", p.name, f.name), true);
            self.check_vec_type(&p.ty, &format!("parameter `{}` of `fn {}`", p.name, f.name));
        }
        if let Some(t) = &f.ret_ty {
            self.check_function_type(t, &format!("the result of `fn {}`", f.name), true);
            self.check_vec_type(t, &format!("the result of `fn {}`", f.name));
        }
        // A function with `@error_bound` must be in the subset the error
        // analysis covers on both backends that prove it; the bound itself is
        // proved when a backend emits the function (`crate::error_bound`).
        if let Some(a) = &f.error_bound {
            let mut ok = true;
            for b in [crate::error_bound::Backend::Llvm, crate::error_bound::Backend::Ptx] {
                if let Err(e) = crate::error_bound::model(f, b) {
                    ok = false;
                    if !self.errors.contains(&e) {
                        self.errors.push(e);
                    }
                }
            }
            if ok {
                let parts: Vec<String> = [a.abs.as_ref().map(|e| format!("abs = {e}")), a.rel.as_ref().map(|r| format!("rel = {r}"))]
                    .into_iter()
                    .flatten()
                    .collect();
                let end_line = crate::ast::last_line(&f.body).max(f.span.line);
                self.fact(
                    "error_bound",
                    Status::Checked,
                    &a.span,
                    end_line,
                    format!("@error_bound({}) on fn {}", parts.join(", "), f.name),
                    "proved by the compiler for the code each backend emits, when it emits it (the LLVM \
backend for native code, --emit-llvm and --jit; --emit-ptx for each call from a kernel), and a bound \
not proved refuses that build; --emit-guarantees emits no code and proves nothing itself. Each float \
parameter's @bounds, and on the CPU the rounding mode, are checked when the function is called"
                        .to_string(),
                    0,
                );
            }
        }
        self.zk_safe_stack.push(f.is_safe || f.is_zk_safe);
        self.zk_allow_unconstrained_stack.push(f.is_zk_allow_unconstrained);
        self.push_scope();

        let prev_unsafe = self.in_unsafe;
        if !f.is_safe {
            self.in_unsafe = true;
        }

        for param in &f.params {
            let sty = self.resolve_type(&param.ty);
            if sty == SemanticType::TransferObligation {
                self.errors.push(format!(
                    "Line {}: Function parameters cannot have Transfer type. Linear Transfer obligations cannot cross function boundaries in the bootstrap compiler.",
                    param.span.line
                ));
            }
            self.insert_var(param.name.clone(), sty);
            self.set_signal_constraint(param.name.clone(), ConstraintState::Constrained, param.span.clone());
        }
        self.vf_begin_function(f);
        self.refs_into_locals.clear();

        let prev_ret_ty = self.current_return_type.clone();
        if let Some(ret_ty) = &f.ret_ty {
            let resolved = self.resolve_type(ret_ty);
            self.current_return_type = Some(resolved.clone());
            if resolved == SemanticType::TransferObligation {
                self.errors.push(format!(
                    "Line {}: Functions cannot return Transfer obligations. They must be consumed by `pipe.wait(...)` in the creating scope.",
                    f.span.line
                ));
            }
        } else {
            self.current_return_type = None;
        }

        self.check_block(&f.body);
        self.check_end_is_not_reached(f);
        self.current_return_type = prev_ret_ty;

        self.in_unsafe = prev_unsafe;
        self.pop_scope();
        self.zk_allow_unconstrained_stack.pop();
        self.zk_safe_stack.pop();
    }

    fn check_block(&mut self, block: &Block) {
        // Linear obligations are scoped to the block they are defined in.
        // Wait, loop bodies require their own scope.
        self.push_scope();

        for (k, stmt) in block.stmts.iter().enumerate() {
            // A `let` never assigned in the rest of its block keeps its
            // initializer's range (`vec_facts.rs`).
            if let Stmt::Let { name, .. } = stmt {
                self.vf_let_fixed = !vec_facts::may_assign(&block.stmts[k + 1..], name, true);
                self.vf_vec_fixed = !vec_facts::may_assign(&block.stmts[k + 1..], name, false);
            }
            self.check_stmt(stmt);
        }

        self.pop_scope();
    }

    fn check_stmt(&mut self, stmt: &Stmt) {
        let is_loop = matches!(stmt, Stmt::While { .. } | Stmt::For { .. });
        if is_loop {
            self.loop_nesting += 1;
        }
        self.check_stmt_in_place(stmt);
        if is_loop {
            self.loop_nesting -= 1;
        }
    }

    fn check_stmt_in_place(&mut self, stmt: &Stmt) {
            match stmt {
            Stmt::Let {
                name,
                ty,
                init,
                span,
                bounds,
                zero_drift,
                vec_facts,
                ..
            } => {
                // Before anything of this binding is in scope: its
                // initializer reads the bindings outside it.
                if let Some(t) = ty {
                    let allowed = !self.in_kernel_body;
                    let place = if allowed { format!("`let {}`", name) } else { format!("`let {}` in kernel code", name) };
                    self.check_function_type(t, &place, allowed);
                }
                let vf_pre = self.vf_let_pre(name, ty.as_ref(), init.as_ref(), vec_facts.as_ref(), span);
                if zero_drift.is_some() {
                    let range = match bounds {
                        Some(b) => format!("inside @bounds({}, {})", render(&b.min), render(&b.max)),
                        None => "inside the range of its declared type".to_string(),
                    };
                    let assumption = Assumption {
                        item: self.current_item.clone(),
                        line: span.line,
                        what: format!(
                            "the running sum of `{}` stays {}: nothing checks it, and past it the \
integer wraps",
                            name, range
                        ),
                    };
                    self.guarantees.facts.push(Fact {
                        item: self.current_item.clone(),
                        line: span.line,
                        col: span.col,
                        end_line: span.line,
                        kind: "drift",
                        status: Status::Checked,
                        what: format!("@ZeroDrift on `{}`", name),
                        detail: "every `+=` and `-=` on it is exact integer or fixed-point arithmetic, so \
the result does not depend on the order of the additions; each term is rounded to the \
representation the backend selects, and anything else is refused"
                            .to_string(),
                        rests_on: vec![assumption],
                    });
                }
                let mut inferred_type = SemanticType::Unknown;
                let mut explicit_resolved = None;

                if let Some(explicit_ty) = ty {
                    explicit_resolved = Some(self.resolve_type(explicit_ty));
                }
                if let Some(t) = explicit_resolved.as_ref().filter(|t| is_interval(t) || is_tribool(t)) {
                    if init.is_none() {
                        self.errors.push(format!(
                            "Line {}: `let {}: {}` needs a value: an {} has no default.",
                            span.line, name, Self::semantic_type_name(t), Self::semantic_type_name(t)
                        ));
                    }
                    if bounds.is_some() || zero_drift.is_some() {
                        self.errors.push(format!(
                            "Line {}: `@bounds` and `@ZeroDrift` take an integer or float, not an {}.",
                            span.line, Self::semantic_type_name(t)
                        ));
                    }
                }

                if !self.in_unsafe && init.is_none() {
                    self.errors.push(format!(
                        "Line {}: [Strict Safety] Variables in safe blocks must be explicitly initialized.",
                        span.line
                    ));
                }

                if let Some(init_expr) = init {
                    inferred_type =
                        self.check_expr_with_expected(init_expr, explicit_resolved.as_ref());
                    if let Some(init_interval) = self.eval_interval(init_expr) {
                        self.insert_interval(name.clone(), init_interval);
                    }
                }

                if let Some(bounds_attr) = bounds {
                    let min_iv = self.eval_interval(&bounds_attr.min);
                    let max_iv = self.eval_interval(&bounds_attr.max);
                    if let (Some(min_iv), Some(max_iv)) = (min_iv, max_iv) {
                        let (mn, mx) = (min_iv.min, max_iv.max);
                        // No value lies in an empty range, so every proof that
                        // used it would hold whatever it said (and every value
                        // stored would stop the program).
                        if mn > mx {
                            self.errors.push(format!(
                                "Line {}: `@bounds({}, {})` on `{}` is empty: no value lies in it, so a proof \
from it would hold whatever it stated.",
                                span.line, mn, mx, name
                            ));
                        }
                        let init_interval = init.as_ref().and_then(|e| self.eval_interval(e));
                        if let Some(init_interval) = init_interval {
                            if (init_interval.min < mn || init_interval.max > mx) && !self.in_unsafe {
                                self.errors.push(format!(
                                    "Line {}: [Strict Safety] Bounds Violation: initialized value range [{}, {}] exceeds declared bounds [{}, {}] of `{}`.",
                                    span.line, init_interval.min, init_interval.max, mn, mx, name
                                ));
                            }
                        }
                        // CHECKED when the initializer's range is known and lies
                        // inside: the declared range then rests on whatever the
                        // initializer's did. Otherwise it is checked when the
                        // program runs (`RUNTIME_BOUNDS`).
                        let what = format!("@bounds({}, {}) on `{}`", mn, mx, name);
                        let from_bounds = min_iv.trust | max_iv.trust;
                        let trust = match init_interval {
                            // A range no value lies in is inside any bounds:
                            // it checks nothing, so the value is checked when
                            // the program runs (below).
                            Some(iv) if iv.min >= mn && iv.max <= mx && iv.min <= iv.max => {
                                self.fact(
                                    "bounds",
                                    Status::Checked,
                                    span,
                                    span.line,
                                    what,
                                    format!("checked: the initializer's range [{}, {}] lies inside it", iv.min, iv.max),
                                    iv.trust | from_bounds,
                                );
                                iv.trust | from_bounds
                            }
                            // It used to be TAKEN ON TRUST: an assumption every
                            // proof using the range rested on, so a proved index
                            // skipped its own check, and `arr[i]` with `i` a
                            // million wrote past a four-element array under
                            // `@safe`. Every backend that lowers this `let` now
                            // tests the stored value and stops the program
                            // outside the range, so a proof from it holds for
                            // every execution that continues.
                            other => {
                                RUNTIME_BOUNDS.with(|m| m.borrow_mut().insert((span.line, span.col), (mn, mx)));
                                let why = match other {
                                    Some(iv) if iv.min > iv.max => format!(
                                        "checked when the program runs: the initializer's range [{}, {}] holds \
no value, so this line never runs, and a check from that range would pass whatever it stated",
                                        iv.min, iv.max
                                    ),
                                    Some(iv) => format!(
                                        "checked when the program runs, and the initializer's range [{}, {}] \
exceeds it, which @unsafe lets through: a value outside the range stops the program",
                                        iv.min, iv.max
                                    ),
                                    None => "checked when the program runs: nothing bounds the initializer here, \
so the stored value is tested and a value outside the range stops the program"
                                        .to_string(),
                                };
                                self.fact("bounds", Status::RunTime, span, span.line, what, why, from_bounds);
                                from_bounds
                            }
                        };
                        self.insert_interval(name.clone(), Interval { min: mn, max: mx, trust });
                        self.mark_explicitly_bounded(name.clone());
                        if let Some(entry) = self.scopes.last_mut().and_then(|f| f.symbols.get_mut(name)) {
                            entry.declared_bounds = Some((mn, mx));
                        }
                    }
                }

                if let Some(resolved) = explicit_resolved {
                    // An integer is an element of a circuit's field. `Field`
                    // has no type here (`Unknown`), so `let mut acc: Field = 0;`
                    // was refused, and a sum over a field had no start.
                    let to_field = self.zk_target
                        && matches!(ty, Some(Type::Ident(n, _) | Type::Primitive(n, _)) if n == "Field")
                        && matches!(&inferred_type, SemanticType::Primitive(p) if Self::is_integer_primitive(p));
                    if !to_field
                        && inferred_type != SemanticType::Unknown
                        && !self.types_are_compatible(&inferred_type, &resolved)
                        && inferred_type != SemanticType::TransferObligation
                    {
                        let hint = init.as_ref().map_or_else(String::new, |e| self.float_let_hint(e, &resolved));
                        self.errors.push(format!(
                            "Line {}: Type mismatch in let assignment: `{}` is declared `{}` and its value is `{}`{}.",
                            span.line,
                            crate::lexical_scope::source_name(name),
                            Self::semantic_type_name(&resolved),
                            Self::semantic_type_name(&inferred_type),
                            hint
                        ));
                    }
                    // The backend stores the annotated type after conversion.
                    // Keeping the initializer's type here can discard a valid
                    // widening or retain range facts after a narrowing.
                    // An annotation must never hide a linear obligation.
                    if inferred_type != SemanticType::TransferObligation {
                        inferred_type = resolved;
                    }
                }

                self.insert_var(name.clone(), inferred_type.clone());
                self.vf_let_post(name, vf_pre);
                if let Some(init_expr) = init {
                    self.note_stored_reference(name, init_expr);
                }

                let init_state = if let Some(init_expr) = init {
                    self.eval_expr_constraint_state(init_expr)
                } else {
                    ConstraintState::Constrained
                };
                self.set_signal_constraint(name.clone(), init_state, span.clone());

                // If it's a transfer obligation (`cp_async`), track it linearly.
                if inferred_type == SemanticType::TransferObligation {
                    let destination = init
                        .as_ref()
                        .and_then(|expr| Self::transfer_destination_from_expr(expr));

                    if init.is_none() {
                        self.errors.push(format!(
                            "Line {}: Transfer obligations must be initialized when declared.",
                            span.line
                        ));
                    }

                    if init.is_some() && destination.is_none() {
                        self.errors.push(format!(
                            "Line {}: Transfer obligations must originate from `cp_async(...)` so the compiler can track their destination.",
                            span.line
                        ));
                    }

                    self.linear_tracker.register_obligation(
                        name.clone(),
                        span.clone(),
                        destination,
                    );
                }
            }
            Stmt::TypeAlias { name, ty, span } => {
                self.refuse_reserved_type_name(name, "type alias", span.line);
                let mut resolved = self.resolve_type(ty);
                if is_interval(&resolved) || is_tribool(&resolved) {
                    self.errors.push(format!(
                        "Line {}: `type {} = {}`: an alias of `{}` is not supported. Write `{}` itself.",
                        span.line,
                        name,
                        Self::semantic_type_name(&resolved),
                        Self::semantic_type_name(&resolved),
                        Self::semantic_type_name(&resolved)
                    ));
                }
                // If defining a new SmemLayout, run the Bank Conflict Prover!
                if let SemanticType::SharedMemoryTile {
                    rows,
                    cols,
                    swizzle,
                } = &mut resolved
                {
                    let mut prover_layout = ProverLayout {
                        rows: *rows,
                        cols: *cols,
                        swizzle: swizzle.clone(),
                        swizzle_mode: None,
                        bytes_per_element: 2, // Defaulting F16 for prototype logic
                    };

                    let need_autoswizzle = if swizzle.is_none() {
                        true
                    } else {
                        BankConflictProver::prove_ldmatrix_m16n8(&prover_layout).is_err()
                    };

                    if need_autoswizzle {
                        // Find a swizzle pattern that satisfies the proof!
                        let mut found_swizzle = None;
                        'search: for xor_bits in 1..=4 {
                            for base_shift in 0..=4 {
                                for offset in 0..=4 {
                                    let candidate = SwizzlePattern {
                                        xor_bits,
                                        base_shift,
                                        offset,
                                    };
                                    prover_layout.swizzle = Some(candidate.clone());
                                    if BankConflictProver::prove_ldmatrix_m16n8(&prover_layout).is_ok() {
                                        found_swizzle = Some(candidate);
                                        break 'search;
                                    }
                                }
                            }
                        }

                        if let Some(working_swizzle) = found_swizzle {
                            say!(
                                "    [Optimization] Line {}: Auto-swizzling SharedMemoryTile {}x{} to solve bank conflicts: Swizzle<XOR={}, base_shift={}, offset={}>",
                                span.line, rows, cols, working_swizzle.xor_bits, working_swizzle.base_shift, working_swizzle.offset
                            );
                            *swizzle = Some(working_swizzle);
                        } else {
                            say!(
                                "    [Warning] Line {}: Bank Conflict Prover could not find a swizzle pattern to solve conflicts for {}x{}.",
                                span.line, rows, cols
                            );
                        }
                    } else {
                        say!(
                            "    [Optimization] Line {}: SharedMemoryTile {}x{} has verified 0 bank conflicts.",
                            span.line, rows, cols
                        );
                    }
                }
                self.insert_var(name.clone(), resolved);
            }
            Stmt::For { loop_var, start, end, step, body, invariant, is_uniform_branch, span, .. } => {
                if *is_uniform_branch {
                    for e in std::iter::once(start).chain(std::iter::once(end)).chain(step.iter()) {
                        self.check_uniformity(e, "for");
                    }
                }
                for expr in std::iter::once(start).chain(std::iter::once(end)).chain(step.iter()) {
                    let ty = self.check_expr(expr);
                    if ty != SemanticType::Unknown && !matches!(&ty, SemanticType::Primitive(p)
                        if matches!(p.to_ascii_lowercase().as_str(), "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64"))
                    {
                        self.errors.push(format!("Line {}: for-loop bounds and step must be integer.", expr.span().line));
                    }
                }
                // The PTX backend refused this and the LLVM and CPU backends
                // emitted a loop that never ends.
                if let Some(Expr::IntLit(0, step_span)) = step {
                    self.errors.push(format!(
                        "Line {}: `step 0` never advances the loop variable, so the loop would never end.",
                        step_span.line
                    ));
                }
                self.push_scope();

                if !self.in_unsafe && invariant.is_none() {
                    self.errors.push(format!(
                        "Line {}: [Strict Safety] Loops in safe blocks require formal @invariants.",
                        span.line
                    ));
                }

                // Each header value as the loop's `I32` reads it
                // (`loop_header_i32`). The ranges as written gave
                // `for i in st..8` with `st: U32 = 3000000000` the range
                // [3000000000, 7], and `v[i]` was proved while `i` ran from
                // -1294967296: no check, in strict mode.
                let start_iv = self.eval_interval(start).map(|iv| self.loop_header_i32(start, iv));
                let end_iv = self.eval_interval(end).map(|iv| self.loop_header_i32(end, iv));
                let step_iv = match step {
                    None => Some(Interval { min: 1, max: 1, trust: 0 }),
                    Some(e) => self.eval_interval(e).map(|iv| self.loop_header_i32(e, iv)),
                };
                // `i` stays below `end`: the loop runs while `i < end`. It
                // stays at or above `start` only while each step is positive
                // and `i + step` does not wrap. In checked code the
                // invariant's proof requires both and the program is refused
                // otherwise (`verify_for_loop_invariant`); with no such proof
                // (`@unsafe`, or one Y_ALLOW_UNVERIFIED_INVARIANTS may let
                // through unproved) the ranges must show it. `step k` with
                // `k = -1` in `@unsafe` code read `v[-1]`, `v[-2]`, ...
                // with no check, `v[i]` proved from the range [0, 4], and
                // `for i in 7..8 step 2147483641` ran with `i` = -2147483648.
                let step_proved = !self.in_unsafe
                    && invariant.is_some()
                    && std::env::var("Y_ALLOW_UNVERIFIED_INVARIANTS").is_err();
                let rises = step_proved
                    || matches!((end_iv, step_iv), (Some(e), Some(s))
                        if s.min >= 1 && e.max - 1 + s.max <= i32::MAX as i64);
                let step_trust = if step_proved { 0 } else { step_iv.map_or(0, |i| i.trust) };
                let range_trust = start_iv.map_or(0, |i| i.trust) | end_iv.map_or(0, |i| i.trust) | step_trust;
                let start_val = if rises { start_iv.map(|i| i.min) } else { None };
                let end_val = end_iv.and_then(|i| i.max.checked_sub(1));
                let bounds_are_known = matches!((start_val, end_val), (Some(_), Some(_)));
                if let (Some(s_min), Some(e_max)) = (start_val, end_val) {
                    self.insert_interval(loop_var.clone(), Interval { min: s_min, max: e_max, trust: range_trust });
                } else {
                    // The loop bounds are not statically known, so the loop
                    // variable has NO provable range and must not be given one.
                    //
                    // This used to fabricate `Interval { min: 0, max: 999999 }`,
                    // which asserts two facts it has not proved. The `max` half
                    // was harmless in practice because 999999 trips the overflow
                    // check for any normal array - but the `min` half claimed the
                    // index is non-negative, and nothing had established that.
                    // `for i in n..3` over a 2,000,000-element array therefore
                    // compiled clean with `n` an unconstrained parameter: the
                    // fabricated max slipped under the array size and the
                    // fabricated min waved the negative check through.
                    //
                    // Removing the interval makes the index unprovable instead,
                    // which is the honest answer and is what
                    // `mark_explicitly_bounded` below must NOT override.
                    self.update_interval(&loop_var, None);
                }

                self.insert_var(loop_var.clone(), SemanticType::Primitive("I32".into()));
                if bounds_are_known {
                    self.mark_explicitly_bounded(loop_var.clone());
                }

                let mut assigned_vars = std::collections::HashSet::new();
                self.collect_assigned_vars_in_block(body, &mut assigned_vars);
                // Taken BEFORE the clearing below, because that is the state
                // the initiation obligation is about. See
                // `generate_smt_decls_and_preconditions_with`.
                let entry_intervals = self.snapshot_intervals(&assigned_vars);
                let shadowed = self.smt_shadowed_binding(&body.stmts);
                for var in &assigned_vars {
                    self.update_interval(var, None);
                }
                self.forget_aliased_in_loop(body, None, Some(loop_var.as_str()));

                // A `pipe.wait` inside this body awaits once per iteration; the
                // tracker needs to know that to compare against where the
                // matching `cp_async` was created.
                self.linear_tracker.enter_loop();
                for s in &body.stmts {
                    self.check_stmt(s);
                }
                self.linear_tracker.exit_loop();

                // Body-exit values are not assumptions for either induction
                // obligation. Initiation uses the separately saved entry facts.
                let mut body_writes = std::collections::HashSet::new();
                Self::collect_assigned(&body.stmts, &mut body_writes);
                for name in &body_writes { self.update_interval(name, None); }

                let loop_end = crate::ast::last_line(body).max(span.line);
                // A shadowed binding is refused (or let through UNVERIFIED) by
                // `smt_unmodellable`, and `invariant_fact` records which: the
                // code is not @unsafe, so "not verified: @unsafe" would be false.
                if !self.in_unsafe {
                    if let Some(inv_expr) = invariant {
                        let errors_before = self.errors.len();
                        self.unverified = None;
                        self.pending_uses_start = self.pending_uses.len();
                        self.smt_trust.set(0);
                        if let Some(name) = &shadowed {
                            self.smt_unmodellable(inv_expr.span().line, inv_expr,
                                &format!("loop-local `{name}` shadows an existing binding; lexical shadowing is not modelled"));
                        } else {
                            self.verify_for_loop_invariant(
                                loop_var, start, end, step, body, inv_expr, &entry_intervals, span,
                            );
                        }
                        self.invariant_fact(inv_expr, span, loop_end, errors_before);
                    }
                } else if let Some(inv_expr) = invariant {
                    self.fact(
                        "invariant",
                        Status::NotChecked,
                        span,
                        loop_end,
                        format!("@invariant({})", render(inv_expr)),
                        "not verified: the code is @unsafe".to_string(),
                        0,
                    );
                }

                for var in &assigned_vars {
                    self.update_interval(var, None);
                }

                self.pop_scope();
            }
            Stmt::Assign {
                target,
                value,
                span,
            } => {
                let t1 = self.check_expr(target);
                let t2 = self.check_expr_with_expected(value, Some(&t1));
                if t1 == SemanticType::TransferObligation {
                    self.errors.push(format!(
                        "Line {}: Transfer bindings cannot be reassigned. Create a new Transfer with `let` and consume it exactly once with `pipe.wait(...)`.",
                        span.line
                    ));
                }
                if t2 == SemanticType::TransferObligation {
                    self.errors.push(format!(
                        "Line {}: Transfer obligations cannot be assigned or moved into another location. Consume them with `pipe.wait(...)`.",
                        span.line
                    ));
                }
                if !self.types_are_compatible(&t1, &t2) && t1 != SemanticType::Unknown && t2 != SemanticType::Unknown {
                    self.errors.push(format!(
                        "Line {}: Invalid assignment, types do not match.",
                        span.line
                    ));
                } else if (is_interval(&t2) || is_tribool(&t2)) && t1 != t2 {
                    // A buffer element's type is not always known here; an
                    // interval goes only where an interval was declared.
                    self.errors.push(format!(
                        "Line {}: {} can only be assigned to a variable of that type. Store its \
                         ends with lo(x) and hi(x).",
                        span.line,
                        intervals::a_type(&t2)
                    ));
                }
                if let Expr::Index { base, span: ispan, .. } = target {
                    if let Expr::Ident(vname, _) = &**base {
                        self.vf_store(vname, value, ispan);
                    }
                }
                if let Some(root) = Self::root_ident(target) {
                    self.check_stored_reference(target, &root, value, span);
                    self.note_stored_reference(&root, value);
                }
                if let Expr::Ident(name, _) = target {
                    self.update_assignment_facts(name, value, span);
                } else if self.takes_reference(target) {
                    self.invalidate_aliased_intervals();
                }
            }
            Stmt::Expr(expr) => {
                let ty = self.check_expr(expr);
                if ty == SemanticType::TransferObligation {
                    self.errors.push(format!(
                        "Line {}: Transfer obligations must be bound to a name and later consumed by `pipe.wait(...)`; they cannot be dropped as expression statements.",
                        expr.span().line
                    ));
                }
            }
            Stmt::Return(val, span) => {
                if let Some(expr) = val {
                    let expected_ret_ty = self.current_return_type.clone();

                    // A function with no declared return type returns nothing,
                    // so `return <expr>` in one is a type error - and it was
                    // accepted. `fn f() { let x = 5; return x; }` compiled
                    // clean and made the LLVM backend emit
                    // `sext i32 %t to void` / `ret void %t`, neither of which
                    // is legal LLVM; the build then failed inside `clang`,
                    // pointing at a line number in generated IR instead of at
                    // the user's source. `--emit-llvm` wrote that IR and
                    // exited 0. `tests/test.ysu` is exactly this program.
                    if expected_ret_ty.is_none() {
                        self.errors.push(format!(
                            "Line {}: `return` with a value in a function that declares no return type. Add `-> <type>` to the signature, or drop the value.",
                            span.line
                        ));
                    }

                    let ret_ty = self.check_expr_with_expected(expr, expected_ret_ty.as_ref());
                    self.check_returned_reference(expr, span);
                    if let Some(expected) = expected_ret_ty {
                        self.check_type_match(&expected, &ret_ty, span, "return type");
                    }
                    if ret_ty == SemanticType::TransferObligation {
                        self.errors.push(format!(
                            "Line {}: Returning a Transfer obligation would leak a linear sync proof. Consume it with `pipe.wait(...)` before returning.",
                            span.line
                        ));
                    }
                } else if self.current_return_type.is_some() {
                    self.errors.push(format!("Line {}: bare return does not supply the declared return type.", span.line));
                }
            }
            Stmt::Chisel(block, _) => {
                // Chisel blocks are privileged — type-check their contents normally
                self.check_block(block);
            }
            Stmt::If {
                condition,
                then_block,
                else_block,
                is_uniform_branch,
                ..
            } => {
                if *is_uniform_branch {
                    self.check_uniformity(condition, "if");
                }
                let cond_ty = self.check_expr(condition);
                self.require_bool_condition(&cond_ty, "if", condition.span());
                // Both arms are conditional: a transfer awaited in either one is
                // not awaited on the paths that take the other.
                self.linear_tracker.enter_conditional();
                let entry = self.interval_state();
                self.check_block(then_block);
                let then_exit = self.interval_state();
                self.restore_interval_state(&entry);
                if let Some(eb) = else_block {
                    self.check_block(eb);
                }
                self.join_interval_state(&then_exit);
                self.linear_tracker.exit_conditional();
            }
            Stmt::While {
                condition, body, invariant, max_iterations, is_uniform_branch, span: while_span,
            } => {
                if self.zk_target && max_iterations.is_none() {
                    // A `while` with no static bound cannot be unrolled into a
                    // fixed constraint system. That is true of R1CS and of
                    // nothing else, so the check is gated on the target rather
                    // than applied to the whole language.
                    self.errors.push(format!(
                        "Line {}: error[Z0010]: dynamic 'while' loop prohibited in ZK circuit mode\n  hint: annotate loop with '@max_iterations(N)' where N is a compile-time constant integer",
                        condition.span().line
                    ));
                }
                if !self.in_unsafe && invariant.is_none() {
                    self.errors.push(format!(
                        "Line {}: [Strict Safety] While loops in safe blocks require formal @invariants.",
                        condition.span().line
                    ));
                }
                if *is_uniform_branch {
                    self.check_uniformity(condition, "while");
                }

                let mut assigned_vars = std::collections::HashSet::new();
                self.collect_assigned_vars_in_block(body, &mut assigned_vars);
                let entry_intervals = self.snapshot_intervals(&assigned_vars);
                let shadowed = self.smt_shadowed_binding(&body.stmts);
                for var in &assigned_vars {
                    self.update_interval(var, None);
                }
                self.forget_aliased_in_loop(body, Some(&**condition), None);

                let cond_ty = self.check_expr(condition);
                // Same rule at every branching site. Wiring `if` alone and
                // leaving `while` is the shape this repo keeps finding:
                // a correct guard consulted at a subset of its sites.
                self.require_bool_condition(&cond_ty, "while", condition.span());
                // A while body is both conditional (it may run zero times) and a
                // loop (it may run many). Entering both is not redundant: the
                // zero-iteration case is what makes an await inside it unsound
                // even when the copy is also inside.
                self.linear_tracker.enter_loop();
                self.linear_tracker.enter_conditional();
                self.check_block(body);
                self.linear_tracker.exit_conditional();
                self.linear_tracker.exit_loop();

                // Body-exit values are not assumptions for either induction
                // obligation. Initiation uses the separately saved entry facts.
                let mut body_writes = std::collections::HashSet::new();
                Self::collect_assigned(&body.stmts, &mut body_writes);
                for name in &body_writes { self.update_interval(name, None); }

                let loop_end = crate::ast::last_line(body).max(while_span.line);
                // A shadowed binding is refused (or let through UNVERIFIED) by
                // `smt_unmodellable`, and `invariant_fact` records which: the
                // code is not @unsafe, so "not verified: @unsafe" would be false.
                if !self.in_unsafe {
                    if let Some(inv_expr) = invariant {
                        let errors_before = self.errors.len();
                        self.unverified = None;
                        self.pending_uses_start = self.pending_uses.len();
                        self.smt_trust.set(0);
                        if let Some(name) = &shadowed {
                            self.smt_unmodellable(inv_expr.span().line, inv_expr,
                                &format!("loop-local `{name}` shadows an existing binding; lexical shadowing is not modelled"));
                        } else {
                            self.verify_while_loop_invariant(
                                condition, body, inv_expr, &entry_intervals, &condition.span(),
                            );
                        }
                        self.invariant_fact(inv_expr, while_span, loop_end, errors_before);
                    }
                } else if let Some(inv_expr) = invariant {
                    self.fact(
                        "invariant",
                        Status::NotChecked,
                        while_span,
                        loop_end,
                        format!("@invariant({})", render(inv_expr)),
                        "not verified: the code is @unsafe".to_string(),
                        0,
                    );
                }

                for var in &assigned_vars {
                    self.update_interval(var, None);
                }
            }
            // The LLVM backend panicked on one outside a loop ("'break'
            // statement outside of loop", exit 101), the PTX backend refuses
            // it and `--emit-cpu` printed it for rustc to refuse.
            Stmt::Break { span } => {
                if self.loop_nesting == 0 {
                    self.errors.push(format!("Line {}: `break` outside a loop.", span.line));
                }
            }
            Stmt::Match {
                scrutinee, arms, ..
            } => {
                // The scrutinee runs whatever the arms do, so it is evaluated
                // outside the conditional.
                let scrutinee_ty = self.check_expr(scrutinee);
                if is_interval(&scrutinee_ty) || is_tribool(&scrutinee_ty) {
                    self.errors.push(format!(
                        "Line {}: `match` on a `{}` is not supported: compare with `<`, `>`, ... and test \
                         the Tribool with certainly(c) or possibly(c).",
                        scrutinee.span().line, Self::semantic_type_name(&scrutinee_ty)
                    ));
                }
                // A `match` IS a branch, and the linear tracker was never told.
                // `if n { pipe.wait(t); }` was rejected as an await on one path
                // out of two, and `match n { _ => pipe.wait(t) }` - the same
                // program - compiled clean, because only `Stmt::If`,
                // `Stmt::For` and `Stmt::While` raised the depth. Same shape as
                // the `takes_reference` gap: a guard is only as good as the
                // list of sites that consult it.
                //
                // A single irrefutable arm is not really conditional, and this
                // over-approximates it. That is the safe direction and it is
                // free here: nothing in the kernel corpus matches on anything.
                self.linear_tracker.enter_conditional();
                let entry = self.interval_state();
                let mut exits = Vec::new();
                for arm in arms {
                    self.restore_interval_state(&entry);
                    self.push_scope();
                    match &arm.pattern {
                        MatchPattern::Ident(name, _) => self.insert_var(name.clone(), scrutinee_ty.clone()),
                        MatchPattern::EnumVariant { path, variant, bindings, span } => {
                            let namespace = if path.is_empty() {
                                match &scrutinee_ty { SemanticType::Primitive(t) => t.as_str(), _ => "" }
                            } else { path.as_str() };
                            let signature = self.functions.get(&format!("{}_{}", namespace, variant)).cloned();
                            let valid_owner = matches!(&scrutinee_ty, SemanticType::Primitive(t) if t == namespace);
                            let valid_variant = self.enums.get(namespace).is_some_and(|e| e.variants.iter().any(|v| v.name == *variant));
                            if !valid_owner || !valid_variant {
                                self.errors.push(format!("Line {}: enum match pattern `{}::{}` does not name a variant of the scrutinee type.", span.line, namespace, variant));
                            }
                            let arity = signature.as_ref().map_or(0, |s| s.params.len());
                            if bindings.len() != arity {
                                self.errors.push(format!("Line {}: enum match pattern `{}::{}` expects {} binding(s), got {}.", span.line, namespace, variant, arity, bindings.len()));
                            }
                            let mut names = std::collections::HashSet::new();
                            for (i, binding) in bindings.iter().enumerate() {
                                if !names.insert(binding) {
                                    self.errors.push(format!("Line {}: duplicate enum match binding `{}`.", span.line, binding));
                                }
                                let ty = signature.as_ref().and_then(|s| s.params.get(i)).cloned().unwrap_or(SemanticType::Unknown);
                                self.insert_var(binding.clone(), ty);
                            }
                        }
                        MatchPattern::Literal(literal) => self.check_literal_pattern(literal, &scrutinee_ty, &arm.span),
                        MatchPattern::Wildcard(_) => {}
                    }
                    let arm_ty = self.check_expr(&arm.body);
                    self.reject_transfer_escape(&arm_ty, &arm.span, "as a match arm result");
                    self.pop_scope();
                    exits.push(self.interval_state());
                }
                // Exhaustiveness is not proved here, so include the path on
                // which no arm matches as well as each arm's exit.
                self.restore_interval_state(&entry);
                for exit in exits {
                    self.join_interval_state(&exit);
                }
                self.linear_tracker.exit_conditional();
            }
            Stmt::CompoundAssign { target, op, value, span } => {
                self.vf_compound_store(target, span);
                let lhs = self.check_expr(target);
                let rhs = self.check_expr_with_expected(value, Some(&lhs));
                self.reject_transfer_escape(&lhs, &target.span(), "in compound assignment");
                self.reject_transfer_escape(&rhs, &value.span(), "in compound assignment");
                self.binary_result_type(op, &lhs, &rhs, target, value, span);
                if let Expr::Ident(name, _) = target {
                    let result = Expr::BinaryOp {
                        left: Box::new(target.clone()), op: op.clone(),
                        right: Box::new(value.clone()), span: span.clone(),
                    };
                    self.update_assignment_facts(name, &result, span);
                } else if self.takes_reference(target) {
                    self.invalidate_aliased_intervals();
                }
            }
            Stmt::SafeBlock(block, block_span) | Stmt::GhostBlock(block, block_span) => {
                let prev_unsafe = self.in_unsafe;
                if prev_unsafe {
                    let what = if matches!(stmt, Stmt::SafeBlock(..)) { "@safe { }" } else { "@ghost { }" };
                    let end = crate::ast::last_line(block).max(block_span.line);
                    self.fact("safe", Status::Checked, block_span, end, what.to_string(), STRICT_DETAIL.to_string(), 0);
                }
                self.in_unsafe = false;
                self.check_block(block);
                self.in_unsafe = prev_unsafe;
            }
            Stmt::HintBlock { outputs, body, span } => {
                self.check_block(body);
                for out_var in outputs {
                    self.set_signal_constraint(
                        out_var.clone(),
                        ConstraintState::TaintedUnconstrained {
                            origins: vec![span.clone()],
                            reasons: vec![UnconstrainedReason::HintOutput(out_var.clone())],
                        },
                        span.clone(),
                    );
                }
            }
            Stmt::ClockDomainBlock { body, span, .. } => {
                // Type-check the body within the clock domain scope
                say!(
                    "      \x1b[1;35m[CDC]\x1b[0m Line {}: @clock_domain block entered.",
                    span.line
                );
                self.check_block(body);
            }
            Stmt::CompileTimeAssert { condition, message, span } => {
                let msg = message.as_deref().unwrap_or("compile-time assertion");
                self.check_compile_time_assert(condition, msg, span);
            }
        }
    }

    fn check_compile_time_assert(&mut self, condition: &Expr, message: &str, span: &Span) {
        match eval_compile_time(condition) {
            Ok(CompileTimeValue::Boolean(true)) => say!(
                "      \x1b[1;36m[Verified]\x1b[0m Line {}: compile-time assertion \"{}\"",
                span.line, message
            ),
            Ok(CompileTimeValue::Boolean(false)) => self.errors.push(format!(
                "Line {}: compile-time assertion failed: {}", span.line, message
            )),
            result => {
                let reason = match result {
                    Err(reason) => reason,
                    _ => "condition must evaluate to a boolean",
                };
                self.errors.push(format!(
                    "Line {}: cannot verify compile-time assertion: {} ({})", span.line, message, reason
                ));
            }
        }
    }

    fn check_type_match(&mut self, expected: &SemanticType, actual: &SemanticType, span: &Span, context: &str) {
        if *expected != SemanticType::Unknown && *actual != SemanticType::Unknown
            && !self.types_are_compatible(expected, actual)
        {
            self.errors.push(format!("Line {}: {} mismatch: expected {}, got {}.",
                span.line, context, Self::semantic_type_name(expected), Self::semantic_type_name(actual)));
        }
    }

    fn known_expr_type(&self, expr: &Expr) -> Option<SemanticType> {
        // A call whose type only its check gives: a method (`m.get(k)`,
        // `v.pop()`), or a generic call while its copies are worked out.
        if let Expr::Call { span, .. } | Expr::GenericCall { span, .. } = expr {
            if let Some(t) = self.call_types.get(&(self.current_item.clone(), span.line, span.col)) {
                return Some(t.clone());
            }
        }
        match expr {
            Expr::Ident(name, _) => self.lookup_var(name).cloned(),
            Expr::StructLit { name, .. } => Some(SemanticType::Primitive(name.clone())),
            Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } => self.known_expr_type(operand),
            Expr::Cast { ty: Type::Primitive(n, _) | Type::Ident(n, _), .. } => {
                Some(SemanticType::Primitive(n.clone()))
            }
            Expr::Index { base, .. } => {
                let base_ty = self.known_expr_type(base)?;
                let base_ty = match &base_ty {
                    SemanticType::Reference { inner, .. } => &**inner,
                    other => other,
                };
                // No `GlobalMemory<T>` arm: `resolve_type` gives that type
                // `Unknown`, so an element of one has no known type here.
                match base_ty {
                    SemanticType::Array { element, .. }
                    | SemanticType::BlockTile { element, .. }
                    | SemanticType::Vector(element, _) => Some((**element).clone()),
                    SemanticType::SharedMemoryTile { .. } => {
                        Some(SemanticType::Primitive("F16".into()))
                    }
                    _ => None,
                }
            }
            Expr::MemberAccess { base, member, .. } => {
                let base_ty = self.known_expr_type(base)?;
                let owner = match &base_ty {
                    SemanticType::Reference { inner, .. } => &**inner,
                    other => other,
                };
                match owner {
                    SemanticType::Primitive(name) => self
                        .structs
                        .get(name)
                        .and_then(|fields| fields.get(member))
                        .cloned()
                        .or_else(|| {
                            (self.enums.contains_key(name) && member == "tag")
                                .then(|| SemanticType::Primitive("I32".into()))
                        }),
                    _ => None,
                }
            }
            Expr::Call { func, args, .. } => {
                // A local function value hides a function of its name.
                if let Expr::Ident(name, _) = &**func {
                    if let Some(SemanticType::Func { ret, .. }) = self.lookup_var(name) {
                        return Some((**ret).clone());
                    }
                }
                let name = match &**func {
                    Expr::Ident(name, _) => name.clone(),
                    Expr::Path { namespace, member, .. } => format!("{}_{}", namespace, member),
                    _ => return None,
                };
                self.functions.get(&name).map(|s| s.result.clone())
                    .or_else(|| self.interval_call_type(&name, args))
                    .or_else(|| crate::intrinsics::scalar_return_type(&name).map(|t| SemanticType::Primitive(t.into())))
                    .or_else(|| match name.as_str() {
                        // A shuffle returns its source's type
                        // (`intrinsics::scalar_return_type` leaves it out).
                        // Only then is the argument typed again: for every
                        // call, nested ones would take twice as long a level.
                        "shfl_sync_bfly" | "shfl_sync_bfly_b32" | "shfl_sync_idx" => {
                            match args.first().and_then(|arg| self.known_expr_type(arg))? {
                                ty @ SemanticType::Primitive(_) => Some(ty),
                                _ => None,
                            }
                        }
                        _ => None,
                    })
            }
            _ => None,
        }
    }

    /// The integer type `e` computes in under the one rule every backend
    /// follows (`crate::int_rules`, manual 20.1), when it is made of integer
    /// names, literals, casts, negation, known integer-returning calls,
    /// typed indexing/member access and integer operators; `None` otherwise.
    fn rule_int_type(&self, e: &Expr) -> Option<crate::int_rules::IntTy> {
        use crate::int_rules::{literal_type, operation_type, IntTy};
        match e {
            Expr::IntLit(v, _) => Some(literal_type(*v)),
            Expr::Ident(n, _) => match self.lookup_var(n)? {
                SemanticType::Primitive(p) => IntTy::named(p),
                _ => None,
            },
            Expr::UnaryOp { op: UnaryOp::Neg, operand: x, .. } => self.rule_int_type(x),
            Expr::Cast { ty: Type::Primitive(n, _) | Type::Ident(n, _), .. } => IntTy::named(n),
            // A declared integer return type is already an explicit operand
            // type. Keeping calls in this rule prevents `f() + 1` from
            // falling back to whichever type the surrounding context gave
            // the literal.
            Expr::Call { .. } | Expr::GenericCall { .. } => match self.known_expr_type(e)? {
                SemanticType::Primitive(p) => IntTy::named(&p),
                _ => None,
            },
            Expr::Index { .. } | Expr::MemberAccess { .. } => match self.known_expr_type(e)? {
                SemanticType::Primitive(p) => IntTy::named(&p),
                _ => None,
            },
            Expr::BinaryOp { op, left, right, .. }
                if matches!(
                    op,
                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Mod
                        | BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor | BinaryOp::Shl | BinaryOp::Shr
                ) =>
            {
                Some(operation_type(
                    matches!(op, BinaryOp::Shl | BinaryOp::Shr),
                    self.rule_int_operand(left)?,
                    self.rule_int_operand(right)?,
                ))
            }
            _ => None,
        }
    }

    /// An operator operand under the shared integer rule. A literal keeps its
    /// source value here: the expected type of its surrounding expression
    /// must not silently change the operation's width or signedness.
    fn rule_int_operand(&self, e: &Expr) -> Option<crate::int_rules::Operand> {
        use crate::int_rules::Operand;
        match e {
            Expr::IntLit(v, _) => Some(Operand::Literal(*v)),
            _ => self.rule_int_type(e).map(Operand::Typed),
        }
    }

    fn binary_result_type(
        &mut self,
        op: &BinaryOp,
        lhs: &SemanticType,
        rhs: &SemanticType,
        left_expr: &Expr,
        right_expr: &Expr,
        span: &Span,
    ) -> SemanticType {
        if let Some(t) = self.interval_binary(op, lhs, rhs, span) {
            return t;
        }
        if matches!(op, BinaryOp::And | BinaryOp::Or) {
            self.require_bool_condition(lhs, "boolean operator", span.clone());
            self.require_bool_condition(rhs, "boolean operator", span.clone());
            return SemanticType::Primitive("bool".into());
        }
        // Integer operands may have different widths or signedness: the
        // operation's type is selected by `int_rules` below. Use that rule's
        // supported type names for compatibility as well; this includes
        // `usize` (U64), which the older compatibility helper omitted.
        let both_integer = matches!(
            (lhs, rhs),
            (SemanticType::Primitive(a), SemanticType::Primitive(b))
                if crate::int_rules::IntTy::named(a).is_some()
                    && crate::int_rules::IntTy::named(b).is_some()
        );
        if !both_integer {
            self.check_type_match(lhs, rhs, span, "binary operands");
        }
        // Two functions may share one address (LLVM merges identical ones),
        // so an address says nothing about which function it is.
        if matches!(op, BinaryOp::Eq | BinaryOp::NotEq)
            && [lhs, rhs].iter().any(|t| matches!(t, SemanticType::Func { .. }))
        {
            self.errors.push(format!(
                "Line {}: function values cannot be compared: two functions may share one address (manual §4.7).",
                span.line
            ));
        }
        if matches!(op, BinaryOp::Eq | BinaryOp::NotEq) && lhs == rhs {
            self.check_can_be_equal(op, lhs, [left_expr, right_expr], span);
        }
        if !matches!(op, BinaryOp::Eq | BinaryOp::NotEq) {
            for ty in [lhs, rhs] {
                if *ty != SemanticType::Unknown && !matches!(ty, SemanticType::Primitive(p) if Self::is_numeric_primitive(p)) {
                    self.errors.push(format!("Line {}: arithmetic/comparison operands must be numeric.", span.line));
                }
                if matches!(op, BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor | BinaryOp::Shl | BinaryOp::Shr | BinaryOp::Mod)
                    && matches!(ty, SemanticType::Primitive(p) if p.starts_with('F') || p.starts_with('f') || p.starts_with('Q'))
                {
                    self.errors.push(format!("Line {}: bitwise, shift and remainder operands must be integer.", span.line));
                }
            }
        }
        if matches!(op, BinaryOp::Eq | BinaryOp::NotEq | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge) {
            SemanticType::Primitive("bool".into())
        } else if matches!(
            op,
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Mod
                | BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor | BinaryOp::Shl | BinaryOp::Shr
        ) {
            use crate::int_rules::operation_type;
            match (self.rule_int_operand(left_expr), self.rule_int_operand(right_expr)) {
                (Some(left), Some(right)) => SemanticType::Primitive(
                    operation_type(matches!(op, BinaryOp::Shl | BinaryOp::Shr), left, right)
                        .name()
                        .into(),
                ),
                _ if *lhs == SemanticType::Unknown => rhs.clone(),
                _ => lhs.clone(),
            }
        } else if *lhs == SemanticType::Unknown { rhs.clone() } else { lhs.clone() }
    }

    /// What the print built-ins take, unless the program defines a function
    /// of that name. Nothing checked them before: `print_int("hi")` built
    /// and printed part of the string's address, `print_int` of a `U64` at
    /// 2^63 or more printed it negative, `print_int()` printed whatever its
    /// register held, `println("a", "b")` printed only `a`, `println()`
    /// printed nothing, and `println(x)` of a number reached clang as an
    /// integer where a pointer goes, which clang refused with a message
    /// about IR.
    fn print_builtin_takes(name: &str) -> Option<&'static str> {
        match name {
            "print" | "println" => Some(
                "one string (a literal, a `String` or a `&String`; `print_int` prints an integer, `print_f32` and \
                 `print_f64` a float)",
            ),
            "print_int" => Some(
                "one integer that a signed 64-bit print shows as it is: a signed integer, an unsigned one of at \
                 most 32 bits (a `U64` of 2^63 or more would print negative), or an `F32` or `F64`, whose fraction \
                 it drops",
            ),
            _ => None,
        }
    }

    /// A value this checker cannot type passes to `print` and `println` (a
    /// `String_new` result is one, and `&s` of it a reference to one; a
    /// number there still fails at clang rather than print), but not to
    /// `print_int`: `print_int(String_new("hi"))` printed an address. A
    /// float passes to `print_int`, which drops its fraction (`fptosi`):
    /// programs print exact whole-number floats that way, `@ZeroDrift`
    /// totals among them.
    fn print_argument_ok(name: &str, ty: &SemanticType) -> bool {
        let string = |t: &SemanticType| matches!(t, SemanticType::Primitive(p) if p == "String");
        match (name, ty) {
            (_, SemanticType::Unknown) => name != "print_int",
            ("print" | "println", SemanticType::Reference { inner, .. }) => {
                string(inner) || **inner == SemanticType::Unknown
            }
            ("print" | "println", t) => string(t),
            ("print_int", SemanticType::Primitive(p)) => {
                (Self::is_integer_primitive(p) && !matches!(p.as_str(), "U64" | "u64" | "usize"))
                    || matches!(p.as_str(), "F32" | "F64" | "f32" | "f64")
            }
            _ => false,
        }
    }

    /// A number written as it is (`5`, `-2.5`): it takes the type its place
    /// needs, so as a generic function's argument it binds nothing.
    fn is_numeric_literal(e: &Expr) -> bool {
        match e {
            Expr::IntLit(..) | Expr::FloatLit(..) => true,
            Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } => matches!(**operand, Expr::IntLit(..) | Expr::FloatLit(..)),
            _ => false,
        }
    }

    /// A call of the generic function `name` while `discovery` is on (see
    /// `crate::generics`): types its arguments, binds the type parameters
    /// from them or from `explicit` (`f<I64>(...)`), keeps the call in
    /// `generic_calls`, and gives the return type of the copy it will call.
    /// What cannot be bound goes to `generic_errors`.
    fn check_generic_call(&mut self, name: &str, explicit: Option<&Vec<Type>>, args: &[Expr], span: &Span) -> SemanticType {
        let decl = self.generic_fns[name].clone();
        let tparams: Vec<String> = decl.generic_params.iter().map(|p| p.name.clone()).collect();
        let arg_tys: Vec<SemanticType> = args.iter().map(|a| self.check_expr(a)).collect();
        let shown = format!("{}<{}>", name, tparams.join(", "));
        let fail = |this: &mut Self, why: String| {
            this.generic_errors.push(format!("Line {}: this call of `{}`: {}.", span.line, shown, why));
            SemanticType::Unknown
        };
        let mut bound: Vec<Option<SemanticType>> = vec![None; tparams.len()];
        if let Some(ex) = explicit {
            if ex.len() != tparams.len() {
                return fail(self, format!("it gives {} type(s) for {} type parameter(s)", ex.len(), tparams.len()));
            }
            for (i, t) in ex.iter().enumerate() {
                let r = self.resolve_type(t);
                if matches!(r, SemanticType::Unknown | SemanticType::Void) {
                    return fail(self, format!("`{}` is not a type here", crate::generics::type_text(t)));
                }
                bound[i] = Some(r);
            }
        } else {
            if args.len() != decl.params.len() {
                return fail(self, format!("`{}` takes {} argument(s), and {} are given", name, decl.params.len(), args.len()));
            }
            for ((p, a), t) in decl.params.iter().zip(args).zip(&arg_tys) {
                let bare = matches!(&p.ty, Type::Ident(n, _) | Type::Primitive(n, _) if tparams.contains(n));
                if bare && Self::is_numeric_literal(a) {
                    continue;
                }
                if let Err(why) = crate::generics::unify(&p.ty, t, &tparams, &mut bound) {
                    return fail(self, format!("argument `{}`: {}", p.name, why));
                }
            }
            // `swap<I32, I64>(...)`: every parameter, the ones the arguments give as they give them.
            let example = format!(
                "{}<{}>",
                name,
                bound.iter().map(|b| b.as_ref().map_or_else(|| "I64".to_string(), |t| Self::type_name(t))).collect::<Vec<_>>().join(", ")
            );
            for (i, b) in bound.iter().enumerate() {
                if b.is_some() {
                    continue;
                }
                let by_number = decl.params.iter().zip(args).any(|(p, a)| {
                    matches!(&p.ty, Type::Ident(n, _) | Type::Primitive(n, _) if *n == tparams[i]) && Self::is_numeric_literal(a)
                });
                let why = if by_number {
                    format!(
                        "`{}` is given only by a number, which could be of any width; write it, as in `{}(...)`, \
                         or pass a value with a type",
                        tparams[i], example
                    )
                } else {
                    format!("no argument says what `{}` is; write it, as in `{}(...)`", tparams[i], example)
                };
                return fail(self, why);
            }
        }
        let mut types = Vec::new();
        for (i, b) in bound.iter().enumerate() {
            let b = b.as_ref().expect("bound above");
            let back = crate::generics::ast_type_of(b, span).map(|t| (self.resolve_type(&t) == *b, t));
            match back {
                Some((true, t)) => types.push(t),
                // `type Point = I64;` in the caller hides the struct `Point`.
                Some((false, t)) => {
                    return fail(
                        self,
                        format!(
                            "`{}` would be the type of this argument, and here the name `{}` means another type \
                             (a `type` alias of that name); rename one of them",
                            tparams[i],
                            crate::generics::type_text(&t)
                        ),
                    )
                }
                None => {
                    return fail(
                        self,
                        format!(
                            "`{}` cannot be {} (a type parameter stands for a scalar, a struct, an enum, a vector, \
                             an array or a reference to one of these)",
                            tparams[i],
                            Self::type_name(b)
                        ),
                    )
                }
            }
        }
        self.generic_calls.push(crate::generics::CallSite {
            item: self.current_item.clone(),
            line: span.line,
            col: span.col,
            func: name.to_string(),
            types: types.clone(),
        });
        let map: HashMap<String, Type> = tparams.iter().cloned().zip(types).collect();
        match &decl.ret_ty {
            None => SemanticType::Void,
            Some(t) => {
                let t = crate::generics::subst_type(t, &map);
                self.resolve_type(&t)
            }
        }
    }

    /// `double` where a value is read: the function's address, of type
    /// `fn(I32) -> I32` (manual §4.7). A generic function, a kernel and a
    /// built-in are refused by name; `None` for a name that is none of these.
    fn function_value(&mut self, name: &str, span: &Span) -> Option<SemanticType> {
        if self.value_fns.contains(name) && self.in_kernel_body {
            self.errors.push(format!(
                "Line {}: kernel code cannot use `{}` as a value: a kernel inlines each function it calls, by \
                 name, so it has no function values (manual §4.7).",
                span.line, name
            ));
            return Some(SemanticType::Unknown);
        }
        if self.value_fns.contains(name) {
            let sig = self.functions.get(name)?.clone();
            return Some(SemanticType::Func { params: sig.params, ret: Box::new(sig.result) });
        }
        if self.generic_fns.contains_key(name) {
            // Found while the copies are made, after which no generic
            // function is left to name.
            let why = format!(
                "Line {}: `{name}` is a generic function, which has no one type, so it is not a value; pass a plain \
                 function that calls it (manual §4.7).",
                span.line
            );
            if self.discovery {
                self.generic_errors.push(why);
            } else {
                self.errors.push(why);
            }
            return Some(SemanticType::Unknown);
        }
        let why = if self.kernel_names.contains(name) {
            format!("`{name}` is a kernel, which is launched, not passed as a value")
        } else if crate::intrinsics::is_known_function(name) || crate::float_math::arity(name).is_some() || crate::float_math::print_type(name).is_some() {
            format!("`{name}` is a built-in, which is not a value; pass a function that calls it")
        } else {
            return None;
        };
        self.errors.push(format!("Line {}: {}.", span.line, why));
        Some(SemanticType::Unknown)
    }

    /// `f(x)` with `f` a variable of type `fn(I32) -> I32`.
    fn check_value_call(&mut self, name: &str, params: &[SemanticType], ret: &SemanticType, args: &[Expr], span: &Span) -> SemanticType {
        let shown = Self::semantic_type_name(&SemanticType::Func { params: params.to_vec(), ret: Box::new(ret.clone()) });
        if args.len() != params.len() {
            self.errors.push(format!(
                "Line {}: `{}` is a `{}`, which takes {} argument(s), and {} are given.",
                span.line, name, shown, params.len(), args.len()
            ));
        }
        for (i, arg) in args.iter().enumerate() {
            let expected = params.get(i);
            let actual = self.check_expr_with_expected(arg, expected);
            self.reject_transfer_escape(&actual, &arg.span(), "as a function argument");
            if let Some(expected) = expected {
                self.check_type_match(expected, &actual, &arg.span(), &format!("`{}` (a `{}`) argument {}", name, shown, i + 1));
            }
        }
        // Its parameters and result are numbers and `bool` (`check_function_type`),
        // so the callee reaches nothing of the caller's: no range fact is lost.
        ret.clone()
    }

    /// Where a function type may be: a parameter's, a `let`'s or a result's
    /// type (`allowed`), holding numbers and `bool` only. Anywhere else, and
    /// inside another type, it is refused by name (manual §4.7).
    /// A parameter or result `Vec<E>`, `&Vec<E>` or `&mut Vec<E>` whose `E`
    /// is not an element a vector holds (manual 8.3), refused by name: the
    /// emitter has no layout for it.
    fn check_vec_type(&mut self, t: &Type, place: &str) {
        let vec = match t {
            Type::Reference { inner, .. } => &**inner,
            other => other,
        };
        let Type::Generic { base, args, span } = vec else { return };
        if base == "HashMap" {
            let resolved = self.resolve_type(vec);
            if matches!(resolved, SemanticType::Map(..)) && Self::map_types(&resolved).is_none() {
                let why = self.map_refusal(&resolved);
                self.errors.push(format!(
                    "Line {}: {place} has type `{}`, which is not a map Y has.{why}",
                    span.line,
                    crate::generics::type_text(t)
                ));
            }
            return;
        }
        if base != "Vec" {
            return;
        }
        let Some(GenericArg::Type(elem)) = args.first() else { return };
        if matches!(elem, Type::Primitive(n, _) | Type::Ident(n, _) if is_vec_element(n)) {
            return;
        }
        let resolved = self.resolve_type(vec);
        let why = self.vec_struct_refusal(Some(&resolved));
        self.errors.push(format!(
            "Line {}: {place} has type `{}`: a `Vec` holds I8, I16, I32, I64, U8, U16, U32, U64, F32, F64, bool or a \
             struct whose fields are these or such structs.{why}",
            span.line,
            crate::generics::type_text(t)
        ));
    }

    fn check_function_type(&mut self, t: &Type, place: &str, allowed: bool) {
        fn inner(t: &Type) -> Option<&Type> {
            match t {
                Type::Func { .. } => Some(t),
                Type::Array { element, .. } | Type::BlockTile { element, .. } => inner(element),
                Type::Reference { inner: i, .. } => inner(i),
                Type::Generic { args, .. } => args.iter().find_map(|a| match a {
                    GenericArg::Type(t) => inner(t),
                    _ => None,
                }),
                Type::Primitive(..) | Type::Ident(..) => None,
            }
        }
        match t {
            Type::Func { params, ret, span } if allowed => {
                for c in params.iter().chain(ret.as_deref()) {
                    let ok = matches!(c, Type::Primitive(n, _) | Type::Ident(n, _) if matches!(n.as_str(),
                        "I8" | "I16" | "I32" | "I64" | "U8" | "U16" | "U32" | "U64" | "F32" | "F64" | "bool"));
                    if !ok {
                        self.errors.push(format!(
                            "Line {}: {}: the parameters and result of a function type are numbers or `bool`, and \
                             `{}` has `{}` (manual §4.7).",
                            span.line,
                            place,
                            crate::generics::type_text(t),
                            crate::generics::type_text(c)
                        ));
                    }
                }
            }
            _ => {
                if let Some(Type::Func { span, .. }) = inner(t) {
                    let what = if matches!(t, Type::Func { .. }) {
                        format!("{} cannot be a function value", place)
                    } else {
                        format!("{} is `{}`, a function type inside another type", place, crate::generics::type_text(t))
                    };
                    self.errors.push(format!(
                        "Line {}: {}; a function value is a parameter, a `let` or the result of a function, outside \
                         kernel code (manual §4.7).",
                        span.line, what
                    ));
                }
            }
        }
    }

    fn check_named_call(&mut self, name: &str, args: &[Expr], span: &Span) -> SemanticType {
        if let Some(SemanticType::Func { params, ret }) = self.lookup_var(name).cloned() {
            return self.check_value_call(name, &params, &ret, args, span);
        }
        if self.lookup_var(name).is_some() {
            self.errors.push(format!("Line {}: `{}` is a variable, not callable.", span.line, name));
        }
        let signature = self.functions.get(name).cloned();
        // The built-ins of the math library's own; `@reproducible`'s rules,
        // which its functions pass too, type their arguments.
        if self.math_library && crate::float_math::is_library_builtin(name) {
            for a in args {
                self.check_expr(a);
            }
            return SemanticType::Void;
        }
        if signature.is_none() {
            if let Some(t) = self.check_float_print(name, args, span) {
                return t;
            }
            // `sqrt(x)` is the interval function or the float one, by its
            // argument.
            if let Some(t) = self.check_float_call(name, args, span) {
                return t;
            }
            if let Some(t) = self.check_interval_call(name, args, span) {
                return t;
            }
        }
        let print_takes = if signature.is_none() { Self::print_builtin_takes(name) } else { None };
        if let Some(takes) = print_takes {
            if args.len() != 1 {
                self.errors.push(format!("Line {}: `{}` takes {}, got {} arguments.", span.line, name, takes, args.len()));
            }
        }
        if let Some(sig) = &signature {
            if args.len() != sig.params.len() {
                self.errors.push(format!("Line {}: function `{}` expects {} argument(s), got {}.",
                    span.line, name, sig.params.len(), args.len()));
            }
        }
        if signature.is_none() {
            if let Some(t) = self.check_io_builtin(name, args, span) {
                return t;
            }
        }
        let typed_vec_get = name.strip_prefix("Vec_get_").filter(|t|
            Self::is_numeric_primitive(t) || self.structs.contains_key(*t) || self.enums.contains_key(*t));
        if signature.is_none() && !crate::intrinsics::is_known_function(name) && typed_vec_get.is_none() {
            let hint = if name == "print_float" { " (`print_f32` and `print_f64` print a float)" } else { "" };
            self.errors.push(format!("Line {}: Unknown function `{}`{}.", span.line, name, hint));
        }
        // `f64_to_bits` and friends, and the packed integer dot products, take
        // exactly their operand types: reinterpreting an F32 as 64 bits, or an
        // I64 that a backend holds in a differently typed register, has no
        // meaning to keep.
        let exact_params: Vec<SemanticType> = if signature.is_none() {
            crate::intrinsics::exact_signature(name)
                .map(|(params, _)| params.iter().map(|p| SemanticType::Primitive((*p).into())).collect())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        if let Some(SemanticType::Primitive(from)) = exact_params.first() {
            if args.len() != exact_params.len() {
                let what = if exact_params.len() == 1 { format!("one {} argument", from) }
                           else { format!("{} {} arguments", exact_params.len(), from) };
                self.errors.push(format!("Line {}: `{}` takes {}, got {}.",
                    span.line, name, what, args.len()));
            } else if (crate::intrinsics::bit_reinterpretation(name).is_some()
                       || crate::intrinsics::population_count(name).is_some()
                       || crate::intrinsics::word_op(name).is_some())
                && args.iter().any(Self::is_literal_only)
            {
                let why = if crate::intrinsics::population_count(name).is_some() || name == "clz_u64" {
                    ", and the count of a negative value depends on its width"
                } else if crate::intrinsics::word_op(name).is_some() {
                    ""
                } else {
                    " to reinterpret"
                };
                self.errors.push(format!(
                    "Line {}: `{}` of a literal: bind it to a typed `let x: {} = ...;` first. \
                     A bare literal has no type of its own{}.", span.line, name, from, why));
            }
        }
        let mut arg_types = Vec::new();
        for (i, arg) in args.iter().enumerate() {
            let expected = signature.as_ref().and_then(|s| s.params.get(i));
            let actual = self.check_expr_with_expected(arg, expected.or(exact_params.get(i)));
            self.reject_transfer_escape(&actual, &arg.span(), "as a function argument");
            if let Some(takes) = print_takes {
                // What a backend prints is the value of the type the rule
                // gives (manual 20.1). The type found above follows the
                // context instead: `5 * w` beside a `U64` read as a `U64`
                // where it computes as an `I64` (`w: I64`), and `print_int`
                // refused it.
                let actual = match self.rule_int_type(arg) {
                    Some(t) => SemanticType::Primitive(t.name().into()),
                    None => actual.clone(),
                };
                if actual == SemanticType::Unknown && !Self::print_argument_ok(name, &actual) {
                    self.errors.push(format!("Line {}: `{}` takes {}, and this argument's type is not known here: \
                        give it one with a typed `let` first.", arg.span().line, name, takes));
                } else if !Self::print_argument_ok(name, &actual) {
                    self.errors.push(format!("Line {}: `{}` takes {}, not `{}`.", arg.span().line, name, takes,
                        Self::semantic_type_name(&actual)));
                }
            }
            if let Some(expected) = expected {
                // A `&mut T` where a `&T` is expected: the same address (a
                // typed vector's handle), through which the callee only
                // reads. The other way round stays refused.
                let shared;
                let actual_ref = match (expected, &actual) {
                    (SemanticType::Reference { mutable: false, .. }, SemanticType::Reference { inner, mutable: true }) => {
                        shared = SemanticType::Reference { inner: inner.clone(), mutable: false };
                        &shared
                    }
                    _ => &actual,
                };
                self.check_type_match(expected, actual_ref, &arg.span(), &format!("function `{}` argument {}", name, i + 1));
            }
            // Exactly, not `types_are_compatible`: that lets any integer
            // stand for any other, and `f64_from_bits` of an I32 would then
            // reach a backend as 32 bits to reinterpret as 64.
            if let Some(want) = exact_params.get(i) {
                let same = matches!((&actual, want), (SemanticType::Primitive(a), SemanticType::Primitive(w))
                                    if a.eq_ignore_ascii_case(w));
                if actual != SemanticType::Unknown && !same {
                    self.errors.push(format!("Line {}: `{}` takes a {}, got {}.", arg.span().line, name,
                        Self::semantic_type_name(want), Self::semantic_type_name(&actual)));
                }
            }
            arg_types.push(actual);
        }
        // A built-in that is not one of the interval built-ins does not know
        // the type: it would read one end, or the bits, as something else.
        if signature.is_none() && print_takes.is_none() {
            if let Some(t) = arg_types.iter().find(|t| is_interval(t) || is_tribool(t)) {
                self.errors.push(format!(
                    "Line {}: `{}` does not take {}. Pass its ends, lo(x) and hi(x), or a test \
                     such as certainly(c).",
                    span.line,
                    name,
                    intervals::a_type(t)
                ));
            }
        }
        // Without an alias/effect model, a callee receiving a reference can
        // invalidate any caller range fact. Keeping an initializer's interval
        // after `bump(saved_reference)` can prove a false loop-entry invariant.
        // A typed vector, or a reference to one, reaches only the vector's
        // own memory (`takes_reference`), so it invalidates no range fact.
        if arg_types.iter().any(|ty| self.type_contains_reference(ty) && Self::typed_vec_elem(ty).is_none())
            || args.iter().any(|arg| self.takes_reference(arg))
        {
            self.invalidate_aliased_intervals();
        }
        if let Some(sig) = signature { return sig.result; }
        if let Some(t) = typed_vec_get { return SemanticType::Primitive(t.to_string()); }
        // A warp collective's result has its argument's type: the PTX backend
        // reduces and shuffles in the value's own type (`emit_warp_reduce`,
        // `emit_shfl_typed`). The table below says F32 for the reductions,
        // which made `let m: F64 = warp_reduce_max(x)` a type error for an
        // F64 `x` that the backend reduces correctly.
        if matches!(name, "warp_reduce_sum" | "warp_reduce_max" | "shfl_sync_bfly"
                          | "shfl_sync_bfly_b32" | "shfl_sync_idx") {
            if let Some(SemanticType::Primitive(t)) = arg_types.first() {
                return SemanticType::Primitive(t.clone());
            }
        }
        if let Some(t) = crate::intrinsics::scalar_return_type(name) {
            return if t == "void" { SemanticType::Void } else { SemanticType::Primitive(t.to_string()) };
        }
        if matches!(name, "load" | "block_ptr2d_load" | "block_ptr3d_load" | "GlobalMemory_load") {
            if let Some(SemanticType::GlobalMemory(t)) = arg_types.first() {
                return SemanticType::Primitive(t.clone());
            }
        }
        SemanticType::Unknown
    }

    fn check_expr(&mut self, expr: &Expr) -> SemanticType {
        self.check_expr_with_expected(expr, None)
    }

    fn check_expr_with_expected(
        &mut self,
        expr: &Expr,
        expected_type: Option<&SemanticType>,
    ) -> SemanticType {
        let ty = self.check_expr_kind(expr, expected_type);
        if let (Expr::Call { span, .. } | Expr::GenericCall { span, .. }, SemanticType::Primitive(p)) = (expr, &ty) {
            if crate::int_rules::IntTy::named(p).is_some() {
                self.call_types.insert((self.current_item.clone(), span.line, span.col), ty.clone());
            }
        }
        ty
    }

    fn check_expr_kind(&mut self, expr: &Expr, expected_type: Option<&SemanticType>) -> SemanticType {
        let span = expr.span();
        match expr {
            Expr::ZeroInit(span) => {
                if let Some(expected) = expected_type {
                    if let Some(why) = self.no_empty_value(expected) {
                        self.errors.push(format!(
                            "Line {}: `{{}}` is no `{}`: {}.",
                            span.line,
                            Self::semantic_type_name(expected),
                            why
                        ));
                    }
                    expected.clone()
                } else {
                    self.errors.push(format!(
                        "Line {}: Ambiguous zero-initializer: cannot infer struct type.",
                        span.line
                    ));
                    SemanticType::Unknown
                }
            }
            Expr::Ident(name, _) => {
                if let Some(ty) = self.lookup_var(name) {
                    let ty = ty.clone();
                    if ty == SemanticType::TransferObligation && self.allow_transfer_use == 0 {
                        self.errors.push(format!(
                            "Line {}: `{}` is a linear Transfer obligation and may only be used as an argument to `pipe.wait(...)`.",
                            span.line, name
                        ));
                    }
                    ty
                } else if let Some(t) = self.function_value(name, &span) {
                    t
                } else {
                    self.errors.push(format!("Line {}: Undefined variable `{}`.", span.line, name));
                    SemanticType::Unknown
                }
            }
            Expr::Call { func, args, .. } => {
                if let Expr::Ident(fname, _) = &**func {
                    if self.generic_fns.contains_key(fname) && self.lookup_var(fname).is_none() {
                        return self.check_generic_call(fname, None, args, &span);
                    }
                }
                // `pick(true)(3)`: a function value is called through a name.
                if matches!(&**func, Expr::Call { .. } | Expr::GenericCall { .. } | Expr::Index { .. }) {
                    let t = self.check_expr(func);
                    if matches!(t, SemanticType::Func { .. }) {
                        self.errors.push(format!(
                            "Line {}: a function value is called through a name: write `let g = ...;` and then \
                             `g(...)` (manual §4.7).",
                            span.line
                        ));
                        return SemanticType::Unknown;
                    }
                }
                self.vf_call_hook(func, args, &span);
                if let Expr::Ident(fname, _) = &**func {
                    if fname == "cp_async" {
                        for arg in args {
                            let arg_ty = self.check_expr(arg);
                            self.reject_transfer_escape(
                                &arg_ty,
                                &arg.span(),
                                "as an operand to `cp_async`",
                            );
                        }
                        // Creates an obligation
                        return SemanticType::TransferObligation;
                    }
                    if fname == "ldmatrix" || fname == "load" {
                        if let Some(arg) = args.first() {
                            self.require_destination_ready(arg, &span);
                        }
                    }
                    if fname == "mma_sync" {
                        self.check_mma_sync(args, &span);
                        // Returns 'D' fragment (Accumulator)
                        return SemanticType::Fragment {
                            op: "MMA_m16n8k16".into(),
                            role: "D".into(),
                            dtype: "F32".into(),
                        };
                    }
                }
                if let Expr::MemberAccess { base, member, .. } = &**func {
                    if let Expr::Ident(name, _) = &**base {
                        if let Some(ty) = self.lookup_var(name).cloned() {
                            if let Some((k, v)) = Self::map_types(&ty) {
                                let shared = matches!(ty, SemanticType::Reference { mutable: false, .. });
                                return self.check_map_method(name, &k, &v, shared, member, args, &span);
                            }
                            if let Some(elem) = Self::typed_vec_elem(&ty) {
                                let shared = matches!(ty, SemanticType::Reference { mutable: false, .. });
                                self.vf_method(name, member, &span);
                                if member == "push" {
                                    if let Some(a) = args.first() {
                                        self.vf_store(name, a, &func.span());
                                    }
                                }
                                return self.check_vec_method(name, &elem, shared, member, args, &span);
                            }
                        }
                    }
                    if member == "wait" {
                        return self.check_wait_call(base, args, &span);
                    }
                }
                if let Expr::Path {
                    namespace, member, ..
                } = &**func
                {
                    if namespace == "barrier" && member == "sync" {
                        self.linear_tracker.synchronize_barrier();
                        return SemanticType::Void;
                    }
                    if namespace == "File" && member == "read" {
                        for arg in args {
                            let arg_ty = self.check_expr(arg);
                            self.reject_transfer_escape(
                                &arg_ty,
                                &arg.span(),
                                "as an argument to `File::read`",
                            );
                        }
                        // Prototype read evaluation guarantees String return
                        return SemanticType::Primitive("String".into());
                    }
                    if namespace == "Vec" && member == "filled" && args.len() == 2 {
                        // `Vec::filled(n, x)`: n copies of x, a typed vector
                        // whose element type is the annotation's.
                        if let Some(t) = expected_type {
                            if let Some(elem) = Self::typed_vec_elem(t).filter(|_| !matches!(t, SemanticType::Reference { .. })) {
                                if let SemanticType::Primitive(name) = &elem {
                                    if is_vec_struct(name) {
                                        self.errors.push(format!(
                                            "Line {}: `Vec::filled(n, x)` fills a vector with copies of a number or \
                                             `bool`; a `Vec<{}>` of structs gets its elements from `push` (manual 8.3).",
                                            span.line, name
                                        ));
                                        return SemanticType::Unknown;
                                    }
                                }
                                let t = t.clone();
                                let nty = self.check_expr(&args[0]);
                                if !matches!(&nty, SemanticType::Primitive(p) if Self::is_integer_primitive(p))
                                    && nty != SemanticType::Unknown
                                {
                                    self.errors.push(format!(
                                        "Line {}: `Vec::filled`'s length must be an integer, not `{}`.",
                                        span.line,
                                        Self::semantic_type_name(&nty)
                                    ));
                                }
                                let xty = self.check_expr_with_expected(&args[1], Some(&elem));
                                if xty != SemanticType::Unknown && !self.types_are_compatible(&xty, &elem) {
                                    self.errors.push(format!(
                                        "Line {}: `Vec::filled`'s value must be a `{}`, not `{}`.",
                                        span.line,
                                        Self::semantic_type_name(&elem),
                                        Self::semantic_type_name(&xty)
                                    ));
                                }
                                return t;
                            }
                        }
                        self.errors.push(format!(
                            "Line {}: `Vec::filled(n, x)` takes its element type from an annotation, \
                             `let v: Vec<T> = Vec::filled(n, x);`, with T one of {}.{}",
                            span.line,
                            TYPED_VEC_ELEMENTS.join(", "),
                            self.vec_struct_refusal(expected_type)
                        ));
                        return SemanticType::Unknown;
                    }
                    if namespace == "HashMap" {
                        if member == "new" && args.is_empty() {
                            if let Some(t) = expected_type {
                                if Self::map_types(t).is_some() && !matches!(t, SemanticType::Reference { .. }) {
                                    return t.clone();
                                }
                            }
                        }
                        for arg in args {
                            self.check_expr(arg);
                        }
                        let why = expected_type.map(|t| self.map_refusal(t)).unwrap_or_default();
                        self.errors.push(format!(
                            "Line {}: `HashMap::{}`: a map is made with `HashMap::new()` and takes its types from \
                             an annotation, `let m: HashMap<K, V> = HashMap::new();`, K an integer type and V a \
                             number, `bool` or a struct of these.{}",
                            span.line, member, why
                        ));
                        return SemanticType::Unknown;
                    }
                    if namespace == "Vec" && member == "new" && args.is_empty() {
                        // A typed vector (`let v: Vec<I32> = Vec::new();`): its
                        // element type is the annotation's. `Vec_new(size)`,
                        // the C runtime's untyped vector, is another function.
                        if let Some(t) = expected_type {
                            if Self::typed_vec_elem(t).is_some() && !matches!(t, SemanticType::Reference { .. }) {
                                return t.clone();
                            }
                        }
                        self.errors.push(format!(
                            "Line {}: `Vec::new()` takes its element type from an annotation, \
                             `let v: Vec<T> = Vec::new();`, with T one of {} or a struct whose fields are \
                             these or such structs.{}",
                            span.line,
                            TYPED_VEC_ELEMENTS.join(", "),
                            self.vec_struct_refusal(expected_type)
                        ));
                        return SemanticType::Unknown;
                    }
                    if namespace == "Vec" || namespace == "String" {
                        for arg in args {
                            let arg_ty = self.check_expr(arg);
                            self.reject_transfer_escape(
                                &arg_ty,
                                &arg.span(),
                                "as an argument to a dynamic allocation API",
                            );
                        }
                        if !self.in_unsafe {
                            self.errors.push(format!("Line {}: Dynamic memory operations like {}::{} are mapped to raw void* and require an @unsafe function context.", span.line, namespace, member));
                        }
                        return self.check_named_call(&format!("{}_{}", namespace, member), args, &span);
                    }
                }
                match &**func {
                    Expr::Ident(name, _) => return self.check_named_call(name, args, &span),
                    Expr::Path { namespace, member, .. } => {
                        return self.check_named_call(&format!("{}_{}", namespace, member), args, &span);
                    }
                    _ => {}
                }
                let func_ty = self.check_expr(func);
                self.reject_transfer_escape(&func_ty, &func.span(), "as a callable value");
                for arg in args { self.check_expr(arg); }
                if args.iter().any(|arg| self.takes_reference(arg)) {
                    self.invalidate_aliased_intervals();
                }
                SemanticType::Unknown
            }
            Expr::MemberAccess { base, member, .. } => {
                if let Expr::MemberAccess { base: data, member: variant, .. } = &**base {
                    if let Expr::MemberAccess { base: owner, member: data_name, .. } = &**data {
                        if data_name == "data" {
                            let owner_ty = self.check_expr(owner);
                            let owner_ty = match &owner_ty {
                                SemanticType::Reference { inner, .. } => &**inner,
                                other => other,
                            };
                            if let SemanticType::Primitive(name) = owner_ty {
                                if let Some(e) = self.enums.get(name).cloned() {
                                    let field = e.variants.iter().find(|v| v.name == *variant)
                                        .and_then(|v| v.fields.as_ref())
                                        .and_then(|fields| member.strip_prefix('_').and_then(|s| s.parse::<usize>().ok()).and_then(|i| fields.get(i)));
                                    if let Some(field) = field { return self.resolve_type(field); }
                                    self.errors.push(format!("Line {}: enum payload `{}::{}` has no field `{}`.", span.line, name, variant, member));
                                    return SemanticType::Unknown;
                                }
                            }
                        }
                    }
                }
                let base_ty = self.check_expr(base);
                if member == "wait" {
                    SemanticType::Unknown
                } else {
                    self.reject_transfer_escape(
                        &base_ty,
                        &base.span(),
                        "as the base of member access",
                    );
                    let owner = match &base_ty {
                        SemanticType::Reference { inner, .. } => &**inner,
                        other => other,
                    };
                    if let SemanticType::Primitive(name) = owner {
                        if self.enums.contains_key(name) && member == "tag" {
                            return SemanticType::Primitive("I32".into());
                        }
                        if let Some(fields) = self.structs.get(name) {
                            if let Some(ty) = fields.get(member) { return ty.clone(); }
                            // A method's name read through a value is the
                            // callee of a call, checked where calls are.
                            if !self.functions.contains_key(&format!("{name}_{member}")) {
                                // Unknown, it would pass as any type, and the
                                // emitter would store to the first field.
                                self.errors.push(format!(
                                    "Line {}: struct `{}` has no field `{}`.",
                                    span.line, name, member
                                ));
                            }
                        }
                    }
                    SemanticType::Unknown
                }
            }
            Expr::GenericCall {
                func,
                generic_args,
                args,
                ..
            } => {
                if let Expr::Ident(fname, _) = &**func {
                    if self.generic_fns.contains_key(fname) && self.lookup_var(fname).is_none() {
                        return self.check_generic_call(fname, Some(generic_args), args, &span);
                    }
                }
                self.vf_call_hook(func, args, &span);
                if let Expr::Path {
                    namespace, member, ..
                } = &**func
                {
                    if namespace == "SharedMemory" && member == "alloc" {
                        for arg in args {
                            let arg_ty = self.check_expr(arg);
                            self.reject_transfer_escape(
                                &arg_ty,
                                &arg.span(),
                                "as an argument to `SharedMemory::alloc`",
                            );
                        }
                        if let Some(layout_ty) = generic_args.first() {
                            return self.resolve_type(layout_ty);
                        }
                        return SemanticType::Unknown;
                    }
                    if namespace == "Pipeline" && member == "init" {
                        for arg in args {
                            let arg_ty = self.check_expr(arg);
                            self.reject_transfer_escape(
                                &arg_ty,
                                &arg.span(),
                                "as an argument to `Pipeline::init`",
                            );
                        }
                        return SemanticType::Pipeline;
                    }
                }

                match &**func {
                    Expr::Ident(name, _) => self.check_named_call(name, args, &span),
                    Expr::Path { namespace, member, .. } => self.check_named_call(&format!("{}_{}", namespace, member), args, &span),
                    _ => {
                        let func_ty = self.check_expr(func);
                        self.reject_transfer_escape(&func_ty, &func.span(), "as a generic callable value");
                        for arg in args { self.check_expr(arg); }
                        if args.iter().any(|arg| self.takes_reference(arg)) {
                            self.invalidate_aliased_intervals();
                        }
                        SemanticType::Unknown
                    }
                }
            }
            Expr::StructLit { name, fields, .. } => {
                let struct_fields = self.structs.get(name).cloned();
                let mut given = std::collections::HashSet::new();
                for (fname, expr) in fields {
                    let expected_ty = struct_fields.as_ref().and_then(|m| m.get(fname));
                    let field_ty = self.check_expr_with_expected(expr, expected_ty);
                    self.reject_transfer_escape(&field_ty, &expr.span(), "inside a struct literal");
                    let line = expr.span().line;
                    // Nothing compared the literal with its struct. The LLVM
                    // backend stored a field the struct does not have in its
                    // FIRST field (`P { a: 1, c: 7 }` made `a` 7), left one
                    // the literal does not name holding whatever its register
                    // held, in strict code too, and converted a value of
                    // another kind (`true` or `1.5` into an `I32`).
                    if !given.insert(fname.clone()) {
                        self.errors.push(format!("Line {}: `{} {{ ... }}` gives field `{}` twice.", line, name, fname));
                    }
                    if struct_fields.is_some() && expected_ty.is_none() {
                        self.errors.push(format!("Line {}: struct `{}` has no field `{}`.", line, name, fname));
                    }
                    if let Some(want) = expected_ty {
                        self.check_type_match(want, &field_ty, &expr.span(), &format!("field `{}` of `{}`", fname, name));
                    }
                }
                if let Some(all) = &struct_fields {
                    let mut missing: Vec<&str> =
                        all.keys().filter(|f| !given.contains(*f)).map(String::as_str).collect();
                    missing.sort_unstable();
                    if !missing.is_empty() {
                        self.errors.push(format!(
                            "Line {}: `{} {{ ... }}` gives no value for `{}`: every field needs one.",
                            span.line, name, missing.join("`, `")
                        ));
                    }
                }
                SemanticType::Primitive(name.clone())
            }
            Expr::Index { base, index, .. } => {
                self.require_destination_ready(base, &span);
                let base_ty = self.check_expr(base);
                let index_ty = self.check_expr(index);
                self.reject_transfer_escape(&base_ty, &base.span(), "as an indexed value");
                self.reject_transfer_escape(&index_ty, &index.span(), "as an index expression");

                // An array reached through a reference is the same array. The
                // rule below used to match a plain `Array` only, so `a[k]`
                // through `a: &mut [I16; 4]` was neither proved in bounds nor
                // checked at run time - in strict mode, the default - and
                // `a[9] = 1` compiled clean and wrote past the array. Member
                // access already looked through one reference; this is the
                // same rule at the other site.
                let base_ty = match base_ty {
                    SemanticType::Reference { inner, .. } => *inner,
                    other => other,
                };

                if let SemanticType::Map(..) = base_ty {
                    self.errors.push(format!(
                        "Line {}: a `HashMap` is read with `m.get(k)` (or `m.get_or(k, d)`) and written with \
                         `m.insert(k, v)`, not indexed (manual 8.3).",
                        span.line
                    ));
                    return SemanticType::Unknown;
                }

                if let Some(elem) = Self::typed_vec_elem(&base_ty) {
                    // Every index of a `Vec<T>` is compared with its length
                    // when the program runs, and one outside stops it: no
                    // static bound is needed, in `@safe` either.
                    if !matches!(&index_ty, SemanticType::Primitive(p) if Self::is_integer_primitive(p))
                        && index_ty != SemanticType::Unknown
                    {
                        self.errors.push(format!(
                            "Line {}: a `Vec` index must be an integer, not `{}`.",
                            span.line,
                            Self::semantic_type_name(&index_ty)
                        ));
                    }
                    // A range no value lies in proves nothing: the index
                    // keeps its check (`finish_index_facts`).
                    let empty = self.empty_range_in(index);
                    let proof = if empty.is_none() { self.vf_index(base, index, &span) } else { None };
                    self.note_index(expr, &span, None, &base_ty, None, empty);
                    if let Some(site) = self.index_sites.get_mut(&(span.line, span.col)) {
                        site.vec = Some(match (&site.vec, proof) {
                            // Every visit must prove it.
                            (Some(None), _) | (_, None) => None,
                            (_, Some(d)) => Some(d),
                        });
                    }
                    return elem;
                }

                if let SemanticType::Array { element, size } = &base_ty {
                    INDEX_ARRAY_SIZES.with(|map| {
                        map.borrow_mut().insert((span.line, span.col), *size);
                    });

                    let mut is_safe = false;
                    let index_iv = self.eval_interval(index);
                    // An index whose range, or a name's in it, holds no value
                    // lies inside any array: such a proof checks nothing, so
                    // it is not taken and the index keeps its check.
                    let empty = match index_iv {
                        Some(iv) if iv.min > iv.max => Some(format!("the index's range here is [{}, {}]", iv.min, iv.max)),
                        _ => self.empty_range_in(index),
                    };
                    if let Some(index_interval) = index_iv {
                        let mut min_ok = true;
                        let mut max_ok = true;
                        if index_interval.min < 0 {
                            min_ok = false;
                            self.errors.push(format!(
                                "Line {}: [Strict Safety] Out of bounds: possible negative index access (inferred min: {}).",
                                span.line, index_interval.min
                            ));
                        }
                        if index_interval.max >= *size as i64 {
                            max_ok = false;
                            self.errors.push(format!(
                                "Line {}: [Strict Safety] Out of bounds: possible overflow index access (inferred max: {} >= array size {}).",
                                span.line, index_interval.max, size
                            ));
                        }
                        if min_ok && max_ok && empty.is_none() {
                            is_safe = true;
                        }
                    } else if !self.in_unsafe {
                        self.errors.push(format!(
                            "Line {}: [Strict Safety] Array access is unsafe: index has no statically provable bounds. Annotate the index variable with @bounds(min, max).",
                            span.line
                        ));
                    }
                    
                    if is_safe {
                        SAFE_INDICES.with(|set| {
                            set.borrow_mut().insert((span.line, span.col));
                        });
                    }
                    self.note_index(expr, &span, Some(*size), &base_ty, if is_safe { index_iv } else { None }, empty);

                    return (**element).clone();
                }

                if let SemanticType::SharedMemoryTile { rows, cols, swizzle } = &base_ty {
                    let size = (*rows * *cols) as usize;
                    INDEX_ARRAY_SIZES.with(|map| {
                        map.borrow_mut().insert((span.line, span.col), size);
                    });
                    if let Some(sw) = swizzle {
                        INDEX_SWIZZLES.with(|map| {
                            map.borrow_mut().insert((span.line, span.col), sw.clone());
                        });
                    }

                    let mut is_safe = false;
                    let index_iv = self.eval_interval(index);
                    // An index whose range, or a name's in it, holds no value
                    // lies inside any array: such a proof checks nothing, so
                    // it is not taken and the index keeps its check.
                    let empty = match index_iv {
                        Some(iv) if iv.min > iv.max => Some(format!("the index's range here is [{}, {}]", iv.min, iv.max)),
                        _ => self.empty_range_in(index),
                    };
                    if let Some(index_interval) = index_iv {
                        let mut min_ok = true;
                        let mut max_ok = true;
                        if index_interval.min < 0 {
                            min_ok = false;
                            self.errors.push(format!(
                                "Line {}: [Strict Safety] Out of bounds: possible negative index access (inferred min: {}).",
                                span.line, index_interval.min
                            ));
                        }
                        if index_interval.max >= size as i64 {
                            max_ok = false;
                            self.errors.push(format!(
                                "Line {}: [Strict Safety] Out of bounds: possible overflow index access (inferred max: {} >= tile size {}).",
                                span.line, index_interval.max, size
                            ));
                        }
                        if min_ok && max_ok && empty.is_none() {
                            is_safe = true;
                        }
                    } else if !self.in_unsafe {
                        self.errors.push(format!(
                            "Line {}: [Strict Safety] Array access is unsafe: index has no statically provable bounds. Annotate the index variable with @bounds(min, max).",
                            span.line
                        ));
                    }
                    
                    if is_safe {
                        SAFE_INDICES.with(|set| {
                            set.borrow_mut().insert((span.line, span.col));
                        });
                    }
                    self.note_index(expr, &span, Some(size), &base_ty, if is_safe { index_iv } else { None }, empty);

                    return SemanticType::Primitive("F16".into());
                }

                // Not a fixed-size array: a pointer (`GlobalMemory<T>`), a
                // string, a vector. Nothing bounds this index.
                self.note_index(expr, &span, None, &base_ty, None, None);
                SemanticType::Unknown
            }
            Expr::BinaryOp { left, op, right, span } => {
                let compares = matches!(op, BinaryOp::Eq | BinaryOp::NotEq | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge);
                // `1.0 + x * x`: the literal is of `x`'s type.
                let rhs_hint = self.known_expr_type(right).or_else(|| {
                    self.float_operand_type(right).map(|t| SemanticType::Primitive(t.name().into()))
                });
                let numeric_context = expected_type.filter(|t| matches!(t, SemanticType::Primitive(p) if Self::is_numeric_primitive(p)));
                let operand_expected = if compares { rhs_hint.as_ref().or(numeric_context) } else { expected_type.or(rhs_hint.as_ref()) };
                let lhs = self.check_expr_with_expected(left, operand_expected);
                let rhs = self.check_expr_with_expected(right, if lhs == SemanticType::Unknown { operand_expected } else { Some(&lhs) });
                self.reject_transfer_escape(&lhs, &left.span(), "in a binary expression");
                self.reject_transfer_escape(&rhs, &right.span(), "in a binary expression");

                let result = self.binary_result_type(op, &lhs, &rhs, left, right, span);
                if is_tribool(&result) || is_interval(&result) {
                    return result;
                }
                // Y's backends also expose comparisons as integer 0/1 in an
                // explicitly numeric result context (including nested integer
                // expressions). In a condition/inferred binding they are bool.
                if compares {
                    if let Some(SemanticType::Primitive(p)) = expected_type {
                        if Self::is_numeric_primitive(p) {
                            return SemanticType::Primitive(p.clone());
                        }
                    }
                }
                result
            }
            Expr::UnaryOp { op, operand, .. } => {
                let span = expr.span();
                if *op == crate::ast::UnaryOp::Deref && !self.in_unsafe {
                    self.errors.push(format!(
                        "Line {}: [Strict Safety] Raw pointer dereferencing is forbidden in safe blocks.",
                        span.line
                    ));
                }
                let operand_ty = self.check_expr_with_expected(operand, expected_type);
                self.reject_transfer_escape(&operand_ty, &operand.span(), "in a unary expression");
                self.interval_unary(op, &operand_ty, &span);
                // `!` is logical NOT (manual 22). Of a number the backends
                // disagreed: LLVM flipped bit 0 (`xor 1`) and `--emit-cpu`
                // printed Rust's `!`, which flips every bit, so `!x` of 6
                // was 7 on one and -7 on the other.
                if let (crate::ast::UnaryOp::Not, SemanticType::Primitive(t)) = (op, &operand_ty) {
                    if Self::is_numeric_primitive(t) {
                        self.errors.push(format!(
                            "Line {}: `!` is logical NOT and takes a `Bool`, not `{}`. Y has no \
                             bitwise NOT: write `x ^ m`, with `m` all ones of `x`'s type.",
                            span.line, t));
                    }
                }
                // The element itself, or a field of it (`&mut v[0].x`): both
                // live in the vector's memory.
                let mut place = &**operand;
                while let Expr::MemberAccess { base, .. } = place {
                    place = base;
                }
                if let (crate::ast::UnaryOp::Ref { .. }, Expr::Index { base, .. }) = (op, place) {
                    if self.is_typed_vec_ident(base) {
                        // A vector's elements move when it grows, so an
                        // address of one would dangle; and the invariant
                        // prover relies on no reference reaching them.
                        self.errors.push(format!(
                            "Line {}: a reference to a `Vec` element is refused: the element moves when \
                             the vector grows. Read it into a variable, or pass the vector and the index.",
                            span.line
                        ));
                    }
                }
                // Every unary expression used to be `Unknown`, which is the
                // same hole as `Type::Reference` above and had to be closed
                // with it: fixing only the annotation leaves the initialiser
                // untyped, and `Unknown` on EITHER side suppresses the
                // mismatch check. `&x` is what makes an annotated reference
                // binding checkable at all.
                match op {
                    crate::ast::UnaryOp::Neg | crate::ast::UnaryOp::Not => operand_ty,
                    crate::ast::UnaryOp::Ref { mutable } => SemanticType::Reference {
                        inner: Box::new(operand_ty),
                        mutable: *mutable,
                    },
                    // Dereferencing a reference yields what it points at.
                    //
                    // Anything we can positively identify as NOT a reference is
                    // refused. Y has no raw pointer type - only `&T` - so `*p`
                    // with `p: I32` is a type error and not an escape hatch,
                    // and treating it as one produced INVALID LLVM IR under a
                    // green banner: `store i32 0, ptr %_t1` where `%_t1` is an
                    // i32. `@unsafe` does not license it either, because there
                    // is no pointee type to derive a width from - lowering it
                    // through `inttoptr` would have to guess one, which is the
                    // substitution the design rule exists to forbid.
                    //
                    // `Unknown` is deliberately NOT refused. It means the
                    // checker has no information, not that it has established
                    // the operand is a non-reference, and this checker leaves
                    // plenty untyped - refusing it would reject correct
                    // programs. That is a whitelist with its reason written
                    // down, per the design rule, and the LLVM backend's own
                    // GPU-construct refusal is what covers what reaches it.
                    crate::ast::UnaryOp::Deref => match &operand_ty {
                        SemanticType::Reference { inner, .. } => (**inner).clone(),
                        SemanticType::Unknown => SemanticType::Unknown,
                        other => {
                            self.errors.push(format!(
                                "Line {}: Cannot dereference `{}` - it is not a reference. \
                                 Y has no raw pointer type; pass a `&mut T` and dereference that.",
                                span.line,
                                Self::semantic_type_name(other)
                            ));
                            SemanticType::Unknown
                        }
                    },
                }
            }
            Expr::Cast { expr: operand, ty, span } => {
                let from = self.check_expr_with_expected(operand, None);
                self.reject_transfer_escape(&from, &operand.span(), "in a cast");
                let to = self.resolve_type(ty);
                self.check_cast(&from, &to, operand, span)
            }
            Expr::BlockExpr(block, _) => {
                self.check_block(block);
                SemanticType::Unknown
            }
            // Literals were falling into the catch-all below and typing as
            // `Unknown`, which the `let` arm reads as "adopt the annotation"
            // and the assignment arm exempts from the mismatch check outright.
            // It also made `require_bool_condition` dormant: `if 1` could not
            // be caught, because the 1 had no type at all.
            //
            // A literal is POLYMORPHIC and takes the expected type where there
            // is one - `let x: F16 = 0.0` is legal and pinning the literal to
            // `F32` made it a mismatch. Where nothing is expected it falls
            // back to the default, which is what gives an `if` condition a
            // type to check.
            //
            // Only the FLOAT arm is observable today: mutation shows that
            // pinning `IntLit` to `I32` changes nothing, because the `let`
            // mismatch check is lenient between integer widths. It is kept
            // anyway - the two arms are one rule, and an int/float asymmetry
            // here would be a trap the moment that leniency is tightened. Not
            // the same case as a clause that is logically IMPLIED, which
            // should be deleted rather than kept.
            Expr::BoolLit(..) => SemanticType::Primitive("bool".into()),
            Expr::StringLit(..) => SemanticType::Primitive("String".into()),
            Expr::CharLit(..) => SemanticType::Primitive("char".into()),
            Expr::SelfLit(..) => self.lookup_var("self").cloned().unwrap_or(SemanticType::Unknown),
            Expr::Path { namespace, member, .. } => {
                if let Some(e) = self.enums.get(namespace) {
                    if let Some(variant) = e.variants.iter().find(|v| v.name == *member) {
                        if variant.fields.as_ref().is_some_and(|fields| !fields.is_empty()) {
                            self.errors.push(format!("Line {}: enum variant `{}::{}` requires constructor arguments.", span.line, namespace, member));
                        }
                        return SemanticType::Primitive(namespace.clone());
                    }
                }
                SemanticType::Unknown
            }
            Expr::IntLit(..) => match expected_type {
                Some(SemanticType::Primitive(p)) if Self::is_numeric_primitive(p) || p == crate::interval::INTERVAL => {
                    SemanticType::Primitive(p.clone())
                }
                _ => SemanticType::Primitive("I32".into()),
            },
            Expr::FloatLit(..) => match expected_type {
                Some(SemanticType::Primitive(p))
                    if p.starts_with('F') || p.starts_with('f') || p.starts_with('Q') || p == crate::interval::INTERVAL =>
                {
                    SemanticType::Primitive(p.clone())
                }
                _ => SemanticType::Primitive("F32".into()),
            },
        }
    }

    // ── Semantic Verifications ──────────────────────────────

    /// Enforces Phantom Fragment Role types. (A + B + C -> D)
    fn check_mma_sync(&mut self, args: &[Expr], span: &Span) {
        if args.len() != 3 {
            self.errors.push(format!(
                "Line {}: mma_sync requires exactly 3 operands (A, B, C).",
                span.line
            ));
            return;
        }

        let t_a = self.check_expr(&args[0]);
        let t_b = self.check_expr(&args[1]);
        let t_c = self.check_expr(&args[2]);

        let mut require_role = |ty: &SemanticType, expected_roles: &[&str]| {
            if let SemanticType::Fragment { role, .. } = ty {
                if !expected_roles.contains(&role.as_str()) {
                    self.errors.push(format!(
                        "Line {}: Fragment Role Error: expected Fragment<{}, ...>, got Fragment<{}, ...>.",
                        span.line, expected_roles.join("/"), role
                    ));
                }
            }
        };

        require_role(&t_a, &["A"]);
        require_role(&t_b, &["B"]);
        require_role(&t_c, &["C", "D"]); // Or D commonly used for accumulator feedback
    }

    // ── Type Resolution ─────────────────────────────────────

    fn resolve_type(&mut self, ast_ty: &Type) -> SemanticType {
        if !matches!(ast_ty, Type::Primitive(..) | Type::Ident(..)) {
            self.refuse_nested_interval(ast_ty);
        }
        match ast_ty {
            Type::Func { params, ret, .. } => SemanticType::Func {
                params: params.iter().map(|p| self.resolve_type(p)).collect(),
                ret: Box::new(ret.as_ref().map_or(SemanticType::Void, |r| self.resolve_type(r))),
            },
            Type::Primitive(name, _) => SemanticType::Primitive(name.clone()),
            Type::Ident(name, _) if name == crate::interval::INTERVAL || name == crate::interval::TRIBOOL => {
                SemanticType::Primitive(name.clone())
            }
            Type::Ident(name, _) => {
                if name == "ptr" {
                    SemanticType::Primitive("ptr".into())
                } else if let Some(t) = self.lookup_var(name) {
                    t.clone() // alias resolution
                } else if self.structs.contains_key(name) || self.enums.contains_key(name) {
                    // A declared struct, resolved the way `Expr::StructLit`
                    // reports itself. Without this arm the name fell through to
                    // `Unknown`, and since `types_are_compatible` treats
                    // `Unknown` as compatible with nothing, an ANNOTATED
                    // binding of a struct was a type error:
                    //
                    //     struct P { x: I32, y: I32 }
                    //     let p: P = P { x: 4, y: 3 };   // "Type mismatch in
                    //                                    //  let assignment."
                    //
                    // The same binding without the annotation compiled, so the
                    // language rejected the more explicit of two spellings of
                    // one program. `resolve_type` consulted only the variable
                    // table (type aliases); the struct table sat beside it and
                    // was read by `Expr::StructLit` alone.
                    SemanticType::Primitive(name.clone())
                } else {
                    SemanticType::Unknown
                }
            }
            Type::Generic { base, args, span, .. } => {
                if base == "Fragment" && args.len() >= 3 {
                    let mut op = "Unknown".to_string();
                    let mut role = "Unknown".to_string();
                    let mut dtype = "Unknown".to_string();

                    if let GenericArg::Type(Type::Ident(o, _)) = &args[0] {
                        op = o.clone();
                    }
                    if let GenericArg::Type(Type::Ident(r, _)) = &args[1] {
                        role = r.clone();
                    }
                    if let GenericArg::Type(Type::Primitive(d, _)) = &args[2] {
                        dtype = d.clone();
                    }

                    return SemanticType::Fragment { op, role, dtype };
                }

                if base == "HashMap" {
                    let mut kv = args.iter().map(|a| match a {
                        GenericArg::Type(t) => self.resolve_type(t),
                        _ => SemanticType::Unknown,
                    });
                    let k = kv.next().unwrap_or(SemanticType::Unknown);
                    let v = kv.next().unwrap_or(SemanticType::Unknown);
                    if args.len() != 2 {
                        self.errors.push(format!(
                            "Line {}: `HashMap` takes two types, the key's and the value's: `HashMap<K, V>` \
                             (manual 8.3).",
                            span.line
                        ));
                        return SemanticType::Unknown;
                    }
                    return SemanticType::Map(Box::new(k), Box::new(v));
                }
                if base == "Vec" {
                    let mut inner_ty = SemanticType::Unknown;
                    let mut allocator = "Standard".to_string();
                    if args.len() >= 1 {
                        if let GenericArg::Type(t) = &args[0] {
                            inner_ty = self.resolve_type(t);
                        }
                    }
                    if args.len() >= 2 {
                        if let GenericArg::Type(Type::Ident(alloc, _)) = &args[1] {
                            allocator = alloc.clone();
                        }
                    }
                    return SemanticType::Vector(Box::new(inner_ty), allocator);
                }

                if base == "SmemLayout" {
                    let mut rows = 0;
                    let mut cols = 0;
                    let mut swizzle = None;

                    for arg in args {
                        if let GenericArg::Named { name, val } = arg {
                            if name == "rows" {
                                if let Expr::IntLit(r, _) = val {
                                    rows = *r as u32;
                                }
                            }
                            if name == "cols" {
                                if let Expr::IntLit(c, _) = val {
                                    cols = *c as u32;
                                }
                            }
                            if name == "swizzle" {
                                // Dummy fill for parser validation context
                                swizzle = Some(SwizzlePattern {
                                    xor_bits: 3,
                                    base_shift: 0,
                                    offset: 0,
                                });
                            }
                        }
                    }

                    return SemanticType::SharedMemoryTile {
                        rows,
                        cols,
                        swizzle,
                    };
                }

                if base == "Transfer" {
                    return SemanticType::TransferObligation;
                }

                if base == "BlockTile" {
                    let mut elem_resolved = SemanticType::Primitive("F32".into());
                    if !args.is_empty() {
                        if let GenericArg::Type(t) = &args[0] {
                            elem_resolved = self.resolve_type(t);
                        }
                    }
                    // A tile's SIZE is part of its type, and `SemanticType`
                    // derives `PartialEq`, so `types_are_compatible` compares
                    // it. A guessed size therefore does not merely lose
                    // information -- it makes two differently-sized tiles
                    // compare EQUAL, and an assignment between them legal.
                    // This used to default to 128 for a missing or
                    // non-literal argument.
                    let sz = match args.get(1) {
                        Some(GenericArg::Value(Expr::IntLit(v, _))) => *v as usize,
                        _ => {
                            self.errors.push(format!(
                                "Line {}: a `BlockTile` needs a literal size as its \
                                 second generic argument; a size the compiler cannot \
                                 evaluate would make tiles of different sizes compare \
                                 equal.",
                                span.line
                            ));
                            return SemanticType::Unknown;
                        }
                    };
                    return SemanticType::BlockTile {
                        element: Box::new(elem_resolved),
                        size: sz,
                    };
                }

                // An unrecognised generic base is REFUSED rather than resolved
                // to `Unknown`. `Unknown` is not a neutral answer here: the
                // `let` arm adopts the annotation and the assignment arm skips
                // the mismatch check, and downstream `llvm_emitter::emit_type`
                // ends its `Type::Generic` match with `_ => "ptr"`. So
                // `let a: Nonsense<F32, 8> = ...` compiled clean and became a
                // POINTER -- a legal LLVM type, so nothing further could
                // object. (The `Type::Ident` spelling of the same typo is at
                // least caught eventually, by clang, as "Cannot allocate
                // unsized type" pointing at generated IR rather than at the
                // user's line.)
                //
                // The list is every base any part of this compiler models. It
                // is deliberately a whitelist: a new generic type must be
                // taught to the checker before it can be written, which is the
                // opposite of the previous arrangement.
                const KNOWN_GENERIC_BASES: [&str; 10] = [
                    "Vec",
                    "HashMap",
                    "Option",
                    "Box",
                    "GlobalMemory",
                    "SharedMemory",
                    "SmemLayout",
                    "Fragment",
                    "Transfer",
                    "BlockTile",
                ];
                if !KNOWN_GENERIC_BASES.contains(&base.as_str()) {
                    self.errors.push(format!(
                        "Line {}: unknown generic type `{}`. Known generic types are: {}.",
                        span.line,
                        base,
                        KNOWN_GENERIC_BASES.join(", ")
                    ));
                }
                SemanticType::Unknown
            }
            Type::Array { element, size, .. } => {
                let elem_resolved = self.resolve_type(element);
                let mut sz = 0;
                if let Expr::IntLit(val, _) = &**size {
                    sz = *val as usize;
                }
                SemanticType::Array {
                    element: Box::new(elem_resolved),
                    size: sz,
                }
            }
            Type::BlockTile { element, size, .. } => {
                let elem_resolved = self.resolve_type(element);
                // See the `BlockTile` path in the generic-application arm
                // above: a guessed size is not a lossy answer, it is a wrong
                // type-equality.
                let sz = match &**size {
                    Expr::IntLit(val, _) => *val as usize,
                    other => {
                        let sp = other.span();
                        self.errors.push(format!(
                            "Line {}: a `BlockTile` size must be a literal; a size \
                             the compiler cannot evaluate would make tiles of \
                             different sizes compare equal.",
                            sp.line
                        ));
                        return SemanticType::Unknown;
                    }
                };
                SemanticType::BlockTile {
                    element: Box::new(elem_resolved),
                    size: sz,
                }
            }
            Type::Reference { inner, mutable, .. } => SemanticType::Reference {
                inner: Box::new(self.resolve_type(inner)),
                mutable: *mutable,
            },
        }
    }

    /// The SSA model is keyed by names, so shadowing cannot safely share it.
    /// Check lexical scopes before the body introduces its local bindings.
    fn smt_shadowed_binding(&self, statements: &[Stmt]) -> Option<String> {
        fn visit(statements: &[Stmt], names: &mut std::collections::HashSet<String>) -> Option<String> {
            for statement in statements {
                match statement {
                    Stmt::Let { name, .. } => {
                        if !names.insert(name.clone()) { return Some(name.clone()); }
                    }
                    Stmt::For { loop_var, body, .. } => {
                        let mut nested = names.clone();
                        if !nested.insert(loop_var.clone()) { return Some(loop_var.clone()); }
                        if let Some(name) = visit(&body.stmts, &mut nested) { return Some(name); }
                    }
                    Stmt::If { then_block, else_block, .. } => {
                        if let Some(name) = visit(&then_block.stmts, &mut names.clone()) { return Some(name); }
                        if let Some(block) = else_block {
                            if let Some(name) = visit(&block.stmts, &mut names.clone()) { return Some(name); }
                        }
                    }
                    Stmt::While { body, .. } | Stmt::SafeBlock(body, _) | Stmt::GhostBlock(body, _)
                    | Stmt::Chisel(body, _) | Stmt::HintBlock { body, .. }
                    | Stmt::ClockDomainBlock { body, .. } => {
                        if let Some(name) = visit(&body.stmts, &mut names.clone()) { return Some(name); }
                    }
                    _ => {}
                }
            }
            None
        }
        let mut names = self.scopes.iter().flat_map(|scope| scope.symbols.keys().cloned()).collect();
        visit(statements, &mut names)
    }

    fn contains_unsigned_literal(expr: &Expr) -> bool {
        match expr {
            Expr::IntLit(n, _) => *n > i32::MAX as i64 && *n <= u32::MAX as i64,
            Expr::UnaryOp { operand, .. } | Expr::Cast { expr: operand, .. } => {
                Self::contains_unsigned_literal(operand)
            }
            Expr::BinaryOp { left, right, .. } =>
                Self::contains_unsigned_literal(left) || Self::contains_unsigned_literal(right),
            _ => false,
        }
    }

    /// The machine integer type an expression is modelled in.
    ///
    /// Unsigned types were refused outright "until the backends agree on
    /// their operators". They agree now - measured 2026-10-11: compare,
    /// divide, remainder and widening of U8..U64 on the LLVM backend and the
    /// JIT, and of U32, the one unsigned scalar PTX has, on the GPU - so they
    /// are modelled as signed ones are, exactly and with every intermediate
    /// proved to fit, in their own range and with an unsigned quotient. Where
    /// the backends' conversions could still differ, see
    /// [`Self::smt_operand_types`].
    fn smt_integer_type(&self, expr: &Expr) -> Result<SmtInt, String> {
        match expr {
            // For interval propagation use the narrower backend width. PTX
            // holds positive u32 literals in 32 bits; LLVM uses 64 bits.
            Expr::IntLit(n, _) => Ok(SmtInt {
                bits: if *n >= i32::MIN as i64 && *n <= u32::MAX as i64 { 32 } else { 64 },
                signed: true,
            }),
            Expr::Ident(name, _) => match self.lookup_var(name) {
                Some(SemanticType::Primitive(ty)) => SmtInt::named(&ty)
                    .ok_or_else(|| format!("`{name}` does not have a supported integer type")),
                _ => Err(format!("the integer type of `{name}` is not known")),
            },
            Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } => {
                let ty = self.smt_integer_type(operand)?;
                if !ty.signed {
                    return Err(format!("negating the unsigned `{}` is not modelled", expr_to_string(operand)));
                }
                Ok(ty)
            }
            Expr::BinaryOp { left, op, right, .. }
                if matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Mod) =>
                Ok(self.smt_operand_types(left, right)?.0),
            // Their type, for `eval_interval`'s range check. `expr_to_smt`
            // still has no encoding for them and refuses them by name.
            Expr::BinaryOp { left, op, right, .. }
                if matches!(op, BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor | BinaryOp::Shl | BinaryOp::Shr) =>
                Ok(self.smt_operand_types(left, right)?.0),
            Expr::Call { func, args, .. } if args.is_empty()
                && matches!(&**func, Expr::Ident(name, _) if gpu_index_symbol(name).is_some()) => Ok(SmtInt::I32),
            Expr::Cast { ty: Type::Primitive(n, _) | Type::Ident(n, _), .. } => {
                SmtInt::named(n).ok_or_else(|| format!("a cast to `{n}` is not modelled"))
            }
            Expr::Call { func, args, .. } if args.is_empty() && (self.is_vec_len(func) || self.is_args_len(func)) => {
                SmtInt::named("I64").ok_or_else(|| "I64 is not a modelled integer type".to_string())
            }
            Expr::Index { base, .. } if self.is_typed_vec_ident(base) => self.vec_elem_smt_type(base),
            Expr::Call { .. } if self.map_read_smt_type(expr).is_some() => {
                self.map_read_smt_type(expr).expect("checked")
            }
            Expr::MemberAccess { .. } if self.vec_field_smt_type(expr).is_some() => {
                self.vec_field_smt_type(expr).expect("checked")
            }
            _ => Err("expression has no supported machine integer type".into()),
        }
    }

    /// The type the two operands of one operator are modelled in, and whether
    /// the operands themselves must be proved to lie in it.
    ///
    /// Two signed operands combine as they always have, in the wider width.
    /// An unsigned operand beside its own type, or beside a literal inside
    /// its range, keeps that type: every backend computes those alike. A
    /// larger literal is refused rather than modelled in a wider type (the
    /// backends widen it correctly; this is only conservative).
    ///
    /// Anything else mixes signedness or unsigned widths - a signed value,
    /// or a negated literal: `x > -1` is true in the integers and false on
    /// every backend, which compare against 0xFFFFFFFF - and there the
    /// backends' conversions differ: LLVM follows C (the wider type, then
    /// unsigned at equal width), and `--emit-cpu`'s Rust does not compile it.
    /// Such operands are modelled in the range every reading agrees on -
    /// non-negative and below the sign bit of each type, whether its bits
    /// are read as signed or unsigned: `0..=2^31-1` for a `U32` beside an
    /// `I32` or an `I64` - and the operands, like the result, must be proved
    /// to lie there. A `U32` 4294967295 and an `I32` -1 have the same bits,
    /// so `x == i` holds on the machine and not in the integers; inside that
    /// range no such pair exists.
    fn smt_operand_types(&self, left: &Expr, right: &Expr) -> Result<(SmtInt, bool), String> {
        let (lt, rt) = (self.smt_integer_type(left)?, self.smt_integer_type(right)?);
        if lt.signed && rt.signed {
            return Ok((SmtInt { bits: lt.bits.max(rt.bits), signed: true }, false));
        }
        if lt == rt {
            return Ok((lt, false));
        }
        for (literal, ty) in [(left, rt), (right, lt)] {
            if let (Expr::IntLit(n, _), false) = (literal, ty.signed) {
                if (*n as i128) < 0 || (*n as i128) > ty.max() {
                    return Err(format!(
                        "the literal {n} lies outside {}, the type of the unsigned operand beside it",
                        ty.name()
                    ));
                }
                return Ok((ty, false));
            }
        }
        Ok((SmtInt { bits: lt.bits.min(rt.bits) - 1, signed: false }, true))
    }

    fn smt_in_range(value: &str, ty: SmtInt) -> String {
        format!("(and (>= {value} {}) (<= {value} {}))", ty.min(), ty.max())
    }

    /// The range of a `for` header value (bound or step) as the loop's `I32`
    /// reads it, the interval twin of `smt_loop_bound`: every backend
    /// converts each header value to 32 bits, so a `U32` of 2^31 or more
    /// reads as negative, a value inside `I32` reads as itself, and any other
    /// value is cut to its low 32 bits, which can be anything.
    fn loop_header_i32(&self, e: &Expr, iv: Interval) -> Interval {
        let (lo, hi) = (i32::MIN as i64, i32::MAX as i64);
        if iv.min >= lo && iv.max <= hi {
            return iv;
        }
        let wrap = 1i64 << 32;
        if self.smt_integer_type(e) == Ok(SmtInt::U32) && iv.min > hi && iv.max < wrap {
            return Interval { min: iv.min - wrap, max: iv.max - wrap, trust: iv.trust };
        }
        Interval { min: lo, max: hi, trust: iv.trust }
    }

    /// A `for` bound as the loop compares it. The variable is an I32 on every
    /// backend and the test is a signed 32-bit comparison of the bound's bits
    /// (`icmp slt i32`, `setp.ge.s32`, `as i32` in `--emit-cpu`), so a U32
    /// bound of 2^31 or more reads as negative and the loop does not run -
    /// modelled as exactly that. Any other bound must fit I32 for the
    /// mathematical comparison to describe the emitted bits.
    fn smt_loop_bound(&self, bound: &Expr, encoded: String, requirements: &mut Vec<String>) -> String {
        if self.smt_integer_type(bound) == Ok(SmtInt::U32) {
            return format!("(ite (>= {encoded} 2147483648) (- {encoded} 4294967296) {encoded})");
        }
        requirements.push(Self::smt_in_range(&encoded, SmtInt::I32));
        encoded
    }

    /// The scalars a loop proof tracks: every integer type it models, and
    /// `usize`, whose assignments it cannot model and so havocs. A variable
    /// left out is not havocked - its old value would be assumed after the
    /// body - which was harmless only because nothing about it could be
    /// proved on entry either.
    fn smt_tracked_variables(&self) -> std::collections::HashSet<String> {
        let mut vars = std::collections::HashSet::new();
        for frame in &self.scopes {
            for (name, entry) in &frame.symbols {
                if let SemanticType::Primitive(prim_name) = &entry.ty {
                    if SmtInt::named(prim_name).is_some() || prim_name.eq_ignore_ascii_case("usize") {
                        vars.insert(name.clone());
                    }
                }
            }
        }
        vars
    }

    fn smt_all(requirements: &[String], value: &str) -> String {
        if requirements.is_empty() { value.to_string() }
        else { format!("(and {} {value})", requirements.join(" ")) }
    }

    /// SMT div rounds down; machine signed division truncates toward zero.
    fn smt_signed_quotient(lhs: &str, rhs: &str) -> String {
        format!("(let ((div_lhs {lhs}) (div_rhs {rhs})) (let ((div_magnitude (div (ite (< div_lhs 0) (- div_lhs) div_lhs) (ite (< div_rhs 0) (- div_rhs) div_rhs)))) (ite (= (< div_lhs 0) (< div_rhs 0)) div_magnitude (- div_magnitude))))")
    }

    /// Translates an expression into SMT-LIB, or reports that it cannot.
    /// Every intermediate must fit its machine width. Requirements are proof
    /// goals, NEVER assumptions that would exclude overflowing executions.
    ///
    /// **Every unhandled node returns `Err`.** That is the entire point, and it
    /// is a reversal: this function used to end in `_ => "0".to_string()`, with
    /// `_ => "+"` for unknown binary operators and `_ => opnd` for unknown unary
    /// ones. So a call, an index, a member access or even a float literal was
    /// handed to Z3 as the constant `0`; `x & y` was proven as `x + y`; and
    /// `*p` was proven as `p`. Z3 then dutifully answered a question about a
    /// different program, and the answer was reported as a verified invariant.
    ///
    /// A verifier that silently approximates is worse than no verifier, because
    /// it produces the paperwork of a proof without the proof. If a construct
    /// is not modelled, the only safe answer is to refuse to make a claim.
    fn expr_to_smt(
        &self,
        expr: &Expr,
        versions: &HashMap<String, usize>,
        requirements: &mut Vec<String>,
    ) -> Result<String, String> {
        match expr {
            Expr::IntLit(n, _) if *n > i32::MAX as i64 && *n <= u32::MAX as i64 =>
                Err("integer literal has different signedness in LLVM and PTX".into()),
            Expr::IntLit(val, _) => Ok(val.to_string()),
            Expr::BoolLit(val, _) => Ok(val.to_string()),
            Expr::Ident(name, _) => {
                self.smt_integer_type(expr)?;
                if let Some(&ver) = versions.get(name) {
                    Ok(format!("{}_{}", name, ver))
                } else {
                    Ok(format!("{}_0", name))
                }
            }
            // The GPU index intrinsics are the one class of call this encoder
            // models rather than refuses. They take no arguments, have no
            // side effects, and their ranges are guaranteed by the hardware -
            // so mapping each to a canonical symbol supplies the launch
            // bounds needed by GPU loop invariants. These bounds describe
            // the intrinsic results, not the absence of overflow in an
            // arbitrary expression that combines them.
            //
            // This is the one place in this file that makes an obligation
            // EASIER, so the facts asserted alongside it (in
            // `gpu_index_bound`) must be hardware guarantees and nothing more.
            // A typed vector's length: whatever it is at this evaluation. Each
            // encoding is its own fresh symbol (not one per call site: an
            // invariant is encoded at an iteration's start and again at its
            // end, and one symbol for both would assume the length did not
            // change), constrained only to what a length can be (0 to
            // 2^63 - 1). Sound when the loop pushes, pops or frees, and it
            // makes `while i < v.len()` checkable. This makes no obligation easier: the symbol is as
            // unknown as any value the program could compute.
            // A typed vector's element: any value of its type (each read its
            // own symbol, as the vector may change between reads). Its index
            // is checked when the program runs, not here.
            Expr::Index { base, span, .. } if self.is_typed_vec_ident(base) => {
                let ty = self.vec_elem_smt_type(base)?;
                let sym = format!("vecelem_{}_{}_{}", span.line, span.col, self.next_fresh());
                let mut fresh = self.smt_fresh.borrow_mut();
                fresh.insert(format!("(declare-const {sym} Int)"));
                fresh.insert(format!("(assert {})", Self::smt_in_range(&sym, ty)));
                Ok(sym)
            }
            // A map's value (`m.get(k)`, `m.get_or(k, d)`, the default a value
            // of the same type): any value of that type, each read its own.
            // Its key, like a vector's index, is evaluated when the program
            // runs and changes no variable.
            Expr::Call { span, .. } if self.map_read_smt_type(expr).is_some() => {
                let ty = self.map_read_smt_type(expr).expect("checked")?;
                let sym = format!("mapget_{}_{}_{}", span.line, span.col, self.next_fresh());
                let mut fresh = self.smt_fresh.borrow_mut();
                fresh.insert(format!("(declare-const {sym} Int)"));
                fresh.insert(format!("(assert {})", Self::smt_in_range(&sym, ty)));
                Ok(sym)
            }
            // `m.contains(k)` and `m.remove(k)`: either answer, each call
            // its own; the map's keys are not modelled.
            Expr::Call { func, span, .. }
                if matches!(&**func, Expr::MemberAccess { base, member, .. }
                    if matches!(member.as_str(), "contains" | "remove") && self.is_map_ident(base)) =>
            {
                let sym = format!("mapkey_{}_{}_{}", span.line, span.col, self.next_fresh());
                self.smt_fresh.borrow_mut().insert(format!("(declare-const {sym} Bool)"));
                Ok(sym)
            }
            // A field of a vector's struct element (`v[i].y`): likewise any
            // value of the field's type, each read its own symbol.
            Expr::MemberAccess { span, .. } if self.vec_field_smt_type(expr).is_some() => {
                let ty = self.vec_field_smt_type(expr).expect("checked")?;
                let sym = format!("vecfield_{}_{}_{}", span.line, span.col, self.next_fresh());
                let mut fresh = self.smt_fresh.borrow_mut();
                fresh.insert(format!("(declare-const {sym} Int)"));
                fresh.insert(format!("(assert {})", Self::smt_in_range(&sym, ty)));
                Ok(sym)
            }
            Expr::Call { func, args, span } if args.is_empty() && self.is_args_len(func) => {
                let sym = format!("argslen_{}_{}_{}", span.line, span.col, self.next_fresh());
                let mut fresh = self.smt_fresh.borrow_mut();
                fresh.insert(format!("(declare-const {sym} Int)"));
                fresh.insert(format!("(assert (and (>= {sym} 0) (<= {sym} 2147483647)))"));
                Ok(sym)
            }
            Expr::Call { func, args, span } if args.is_empty() && self.is_vec_len(func) => {
                let sym = format!("veclen_{}_{}_{}", span.line, span.col, self.next_fresh());
                let mut fresh = self.smt_fresh.borrow_mut();
                fresh.insert(format!("(declare-const {sym} Int)"));
                fresh.insert(format!("(assert (and (>= {sym} 0) (<= {sym} 9223372036854775807)))"));
                Ok(sym)
            }
            Expr::Call { func, args, .. } if args.is_empty() => match &**func {
                Expr::Ident(name, _) => match gpu_index_symbol(name) {
                    Some(sym) => Ok(format!("{}_0", sym)),
                    None => Err(format!("call to `{}` is not modellable", name)),
                },
                _ => Err("indirect call is not modellable".to_string()),
            },
            Expr::BinaryOp { left, op, right, .. } => {
                let lhs = self.expr_to_smt(left, versions, requirements)?;
                let rhs = self.expr_to_smt(right, versions, requirements)?;
                if matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Mod) {
                    let (ty, operands_too) = self.smt_operand_types(left, right)?;
                    if operands_too {
                        requirements.push(Self::smt_in_range(&lhs, ty));
                        requirements.push(Self::smt_in_range(&rhs, ty));
                    }
                    let result = match op {
                        // Both operands are proved in range, so an unsigned
                        // division has two non-negative ones, and there SMT
                        // `div` and `mod` are the machine's quotient and
                        // remainder.
                        BinaryOp::Div | BinaryOp::Mod if !ty.signed => {
                            requirements.push(format!("(distinct {rhs} 0)"));
                            format!("({} {lhs} {rhs})", if *op == BinaryOp::Div { "div" } else { "mod" })
                        }
                        BinaryOp::Div | BinaryOp::Mod => {
                            requirements.push(format!("(distinct {rhs} 0)"));
                            requirements.push(format!("(not (and (= {lhs} {}) (= {rhs} (- 1))))", ty.min()));
                            let quotient = Self::smt_signed_quotient(&lhs, &rhs);
                            if *op == BinaryOp::Div { quotient }
                            else { format!("(- {lhs} (* {rhs} {quotient}))") }
                        }
                        _ => format!("({} {lhs} {rhs})", match op {
                            BinaryOp::Add => "+", BinaryOp::Sub => "-", _ => "*",
                        }),
                    };
                    requirements.push(Self::smt_in_range(&result, ty));
                    return Ok(result);
                }
                // A comparison of integers follows the same rule as the
                // arithmetic above. Operands without an integer type (the
                // booleans of `&&` and `||`) are compared as before.
                if matches!(op, BinaryOp::Eq | BinaryOp::NotEq | BinaryOp::Lt | BinaryOp::Gt | BinaryOp::Le | BinaryOp::Ge)
                    && self.smt_integer_type(left).is_ok()
                    && self.smt_integer_type(right).is_ok()
                {
                    let (ty, operands_too) = self.smt_operand_types(left, right)?;
                    if operands_too {
                        requirements.push(Self::smt_in_range(&lhs, ty));
                        requirements.push(Self::smt_in_range(&rhs, ty));
                    }
                }
                let op_str = match op {
                    BinaryOp::Eq => "=",
                    BinaryOp::NotEq => "distinct",
                    BinaryOp::Lt => "<",
                    BinaryOp::Gt => ">",
                    BinaryOp::Le => "<=",
                    BinaryOp::Ge => ">=",
                    BinaryOp::And => "and",
                    BinaryOp::Or => "or",
                    // Bitwise and shift operators have no direct counterpart in
                    // the integer theory used here. They used to fall through to
                    // "+", which is not an approximation, it is a different
                    // function.
                    other => {
                        return Err(format!(
                            "the operator `{:?}` has no sound encoding in the integer theory \
this verifier uses",
                            other
                        ))
                    }
                };
                Ok(format!("({} {} {})", op_str, lhs, rhs))
            }
            Expr::UnaryOp { op, operand, .. } => {
                let opnd = self.expr_to_smt(operand, versions, requirements)?;
                match op {
                    UnaryOp::Neg => {
                        let result = format!("(- {opnd})");
                        requirements.push(Self::smt_in_range(&result, self.smt_integer_type(expr)?));
                        Ok(result)
                    }
                    UnaryOp::Not => Ok(format!("(not {})", opnd)),
                    other => Err(format!(
                        "the unary operator `{:?}` is not modelled (it used to be encoded as its \
own operand, so `*p` was proven as `p`)",
                        other
                    )),
                }
            }
            // An integer cast is the same number when the value fits the
            // new type: always, for a type holding every value of the old one
            // (`b[i] as I64` of a `U8`); otherwise the fit is an obligation,
            // as every backend truncates or reinterprets a value that does
            // not fit.
            Expr::Cast { expr: operand, ty: Type::Primitive(n, _) | Type::Ident(n, _), .. } => {
                let to = SmtInt::named(n).ok_or_else(|| format!("a cast to `{n}` is not modelled"))?;
                let from = self.smt_integer_type(operand)?;
                let v = self.expr_to_smt(operand, versions, requirements)?;
                if from.min() < to.min() || from.max() > to.max() {
                    requirements.push(Self::smt_in_range(&v, to));
                }
                Ok(v)
            }
            other => Err(format!(
                "`{}` is not modelled by the verifier",
                expr_to_string(other)
            )),
        }
    }

    fn generate_smt_decls_and_preconditions(
        &self,
        vars: &std::collections::HashSet<String>,
        declarations: &mut Vec<String>,
        preconditions: &mut Vec<String>,
    ) {
        self.generate_smt_decls_and_preconditions_with(vars, None, declarations, preconditions)
    }

    /// As above, but `at_entry` may supply the interval a variable held
    /// immediately BEFORE the loop.
    ///
    /// `check_stmt` clears the interval of every variable a loop body assigns
    /// before it verifies anything, and it has to: `check_block` reasons about
    /// `@bounds` inside the body, where a range measured before the loop is no
    /// longer true, and the PRESERVATION obligation needs the same. But the
    /// INITIATION obligation is a statement about the state on entry, where
    /// that range is still exactly true - so clearing it first made every
    /// useful invariant unprovable:
    ///
    /// ```text
    /// let acc: I32 = 0;
    /// @invariant(acc >= 0)
    /// for i in 0..4 { acc = acc + 1; }   // initiation check FAILED
    /// ```
    ///
    /// An invariant about a variable the body does not touch is trivial, and
    /// an invariant about one it does was the only kind that could not be
    /// stated - so `while` was unusable outright (its induction variable is
    /// always body-assigned) and `for` worked only for invariants over its own
    /// induction variable, whose range `verify_for_loop_invariant` re-derives
    /// from `start`/`end`. Two of this repo's own test programs, `math.ysu`
    /// and `safe_test.ysu`, were refused by it.
    ///
    /// Passing the snapshot is not an assumption: it is the value the pass had
    /// already computed for the statement before the loop. It must reach the
    /// initiation query ONLY - a fact true on entry is not true after an
    /// iteration, and the preservation query is where that distinction is the
    /// whole point.
    fn generate_smt_decls_and_preconditions_with(
        &self,
        vars: &std::collections::HashSet<String>,
        at_entry: Option<&HashMap<String, Interval>>,
        declarations: &mut Vec<String>,
        preconditions: &mut Vec<String>,
    ) {
        for var in vars {
            declarations.push(format!("(declare-const {}_{} Int)", var, 0));
            let interval = at_entry
                .and_then(|m| m.get(var))
                .or_else(|| self.lookup_interval(var));
            if at_entry.is_none() || interval.is_none() {
                // A stored variable is always representable. These are
                // domain facts, unlike the operation-result bounds proved below.
                // At initiation, a concrete interval is kept on its own:
                // intersecting a bad initializer's interval with the machine
                // range could make the entry state contradictory. An unknown
                // runtime parameter has no such interval, and its declared
                // type still guarantees its machine range on entry.
                let expression = Expr::Ident(var.clone(), Span { line: 0, col: 0 });
                if let Ok(ty) = self.smt_integer_type(&expression) {
                    // The label after `;` is for `queue_proof_use`; `type:` marks
                    // a fact true of every value of the type.
                    preconditions.push(format!(
                        "(assert {}) ; type: `{var}` is {}",
                        Self::smt_in_range(&format!("{var}_0"), ty),
                        ty.name()
                    ));
                }
            }
            if let Some(interval) = interval {
                self.smt_trust.set(self.smt_trust.get() | interval.trust);
                let empty = if interval.min > interval.max { ", which no value satisfies" } else { "" };
                preconditions.push(format!(
                    "(assert (and (>= {}_{} {}) (<= {}_{} {}))) ; what is known of `{var}` here: {} <= {var} <= {}{empty}",
                    var, 0, interval.min, var, 0, interval.max, interval.min, interval.max
                ));
            }
        }
    }

    /// Backward slice of a loop body against its invariant.
    ///
    /// The SMT encoder puts the WHOLE body into one query per obligation, and
    /// that stops working on generated code: a Pippenger bucket-accumulation
    /// loop whose body is a 30-multiply elliptic-curve point addition is
    /// ~9,000 statements, and z3 never returns. The invariant on that loop is
    /// `k >= 0` - it mentions the loop variable and nothing else, so not one
    /// of those 9,000 statements can affect it.
    ///
    /// So: keep only the statements that can. Starting from the variables the
    /// invariant reads, any assignment INTO a relevant variable makes its
    /// right-hand side relevant too, to a fixpoint; every other assignment is
    /// dropped. Control-flow statements survive if anything inside them
    /// survived, which preserves the havoc sets `trace_body_statements`
    /// computes (havoc of an irrelevant variable cannot change the answer).
    ///
    /// Soundness rests on `relevant` being an OVER-approximation of what the
    /// invariant depends on. `collect_reads` therefore reports failure on any
    /// expression shape it does not fully understand, and `slice_body` then
    /// returns `None`, which makes the caller encode the entire body exactly
    /// as before. A gap in this analysis costs compile time, never a missed
    /// violation - which is the only acceptable direction here, because the
    /// thing being weakened is a safety check.
    fn slice_body_for_invariant(&self, stmts: &[Stmt], invariant: &Expr, loop_var: &str) -> Option<Vec<Stmt>> {
        let mut relevant = std::collections::HashSet::new();
        relevant.insert(loop_var.to_string());
        if !Self::collect_reads(invariant, &mut relevant) {
            return None;
        }
        loop {
            let before = relevant.len();
            if !self.grow_relevant(stmts, &mut relevant) {
                return None;
            }
            if relevant.len() == before {
                break;
            }
        }
        Some(Self::keep_relevant(stmts, &relevant))
    }

    /// Adds every identifier `e` reads to `out`. Returns false if it met an
    /// expression it cannot fully walk, in which case the caller must not
    /// slice.
    fn collect_reads(e: &Expr, out: &mut std::collections::HashSet<String>) -> bool {
        match e {
            Expr::Ident(n, _) => {
                out.insert(n.clone());
                true
            }
            Expr::IntLit(..) | Expr::FloatLit(..) | Expr::BoolLit(..) | Expr::StringLit(..) => true,
            Expr::BinaryOp { left, right, .. } => {
                Self::collect_reads(left, out) && Self::collect_reads(right, out)
            }
            Expr::UnaryOp { operand, .. } | Expr::Cast { expr: operand, .. } => {
                Self::collect_reads(operand, out)
            }
            Expr::Index { base, index, .. } => {
                Self::collect_reads(base, out) && Self::collect_reads(index, out)
            }
            Expr::Call { func, args, .. } => {
                Self::collect_reads(func, out) && args.iter().all(|a| Self::collect_reads(a, out))
            }
            Expr::MemberAccess { base, .. } => Self::collect_reads(base, out),
            Expr::Path { .. } => true,
            _ => false,
        }
    }

    /// One fixpoint round. Returns false if anything was unanalysable.
    fn grow_relevant(&self, stmts: &[Stmt], relevant: &mut std::collections::HashSet<String>) -> bool {
        for stmt in stmts {
            let ok = match stmt {
                Stmt::Assign { target, value, .. } => match target {
                    Expr::Ident(n, _) if relevant.contains(n) => Self::collect_reads(value, relevant),
                    Expr::Ident(_, _) => true,
                    // A typed vector's element is heap memory of its own, and
                    // no reference to one exists (`&v[i]` is refused): the
                    // store changes no variable, relevant or not.
                    Expr::Index { base, .. } if self.is_typed_vec_ident(base) => true,
                    // A write through anything other than a plain name could
                    // alias a relevant variable; refuse to slice.
                    _ => false,
                },
                Stmt::CompoundAssign { target, value, .. } => match target {
                    Expr::Ident(n, _) if relevant.contains(n) => Self::collect_reads(value, relevant),
                    Expr::Ident(_, _) => true,
                    Expr::Index { base, .. } if self.is_typed_vec_ident(base) => true,
                    _ => false,
                },
                Stmt::Let { name, init, .. } => {
                    if relevant.contains(name) {
                        init.as_ref().map_or(true, |e| Self::collect_reads(e, relevant))
                    } else {
                        true
                    }
                }
                Stmt::If { then_block, else_block, .. } => {
                    self.grow_relevant(&then_block.stmts, relevant)
                        && else_block.as_ref().map_or(true, |b| self.grow_relevant(&b.stmts, relevant))
                }
                Stmt::For { body, .. } | Stmt::While { body, .. } => {
                    self.grow_relevant(&body.stmts, relevant)
                }
                Stmt::SafeBlock(b, _) | Stmt::Chisel(b, _) | Stmt::GhostBlock(b, _)
                | Stmt::HintBlock { body: b, .. } | Stmt::ClockDomainBlock { body: b, .. } => {
                    self.grow_relevant(&b.stmts, relevant)
                }
                Stmt::Expr(_) | Stmt::Return(..) | Stmt::TypeAlias { .. } | Stmt::Break { .. } => true,
                // Anything unrecognised: do not slice.
                _ => false,
            };
            if !ok {
                return false;
            }
        }
        true
    }

    fn keep_relevant(stmts: &[Stmt], relevant: &std::collections::HashSet<String>) -> Vec<Stmt> {
        let mut out = Vec::new();
        for stmt in stmts {
            match stmt {
                Stmt::Assign { target: Expr::Ident(n, _), .. }
                | Stmt::CompoundAssign { target: Expr::Ident(n, _), .. } => {
                    if relevant.contains(n) {
                        out.push(stmt.clone());
                    }
                }
                Stmt::Let { name, .. } => {
                    if relevant.contains(name) {
                        out.push(stmt.clone());
                    }
                }
                Stmt::If { condition, then_block, else_block, is_uniform_branch, span } => {
                    let t = Self::keep_relevant(&then_block.stmts, relevant);
                    let e = else_block.as_ref().map(|b| Self::keep_relevant(&b.stmts, relevant));
                    if !t.is_empty() || e.as_ref().map_or(false, |v| !v.is_empty()) {
                        let mut tb = then_block.clone();
                        tb.stmts = t;
                        let eb = else_block.as_ref().map(|b| {
                            let mut nb = b.clone();
                            nb.stmts = e.clone().unwrap_or_default();
                            nb
                        });
                        out.push(Stmt::If {
                            condition: condition.clone(),
                            then_block: tb,
                            else_block: eb,
                            is_uniform_branch: *is_uniform_branch,
                            span: span.clone(),
                        });
                    }
                }
                Stmt::For { body, .. } | Stmt::While { body, .. } => {
                    if !Self::keep_relevant(&body.stmts, relevant).is_empty() {
                        out.push(stmt.clone());
                    }
                }
                Stmt::SafeBlock(b, _) | Stmt::Chisel(b, _) | Stmt::GhostBlock(b, _)
                | Stmt::HintBlock { body: b, .. } | Stmt::ClockDomainBlock { body: b, .. } => {
                    if !Self::keep_relevant(&b.stmts, relevant).is_empty() {
                        out.push(stmt.clone());
                    }
                }
                _ => out.push(stmt.clone()),
            }
        }
        out
    }

    fn trace_body_statements(
        &self,
        stmts: &[Stmt],
        versions: &mut HashMap<String, usize>,
        declarations: &mut Vec<String>,
        body_assertions: &mut Vec<String>,
        requirements: &mut Vec<String>,
    ) -> Result<(), String> {
        let depth = self.loop_locals.borrow().len();
        let r = self.trace_body_statements_in(stmts, versions, declarations, body_assertions, requirements);
        self.loop_locals.borrow_mut().truncate(depth);
        r
    }

    /// `trace_body_statements` over a loop body, or over its slice for the
    /// invariant (`slice_body_for_invariant`; `None`, the whole body), with
    /// the body's own vectors known to both (`loop_locals`): the slice may
    /// leave out a vector's `let` and keep a call taking `&v`, and the
    /// slicer must tell a store to a vector's element from one to anything
    /// else. A name the whole `body` declares only as typed vectors is one
    /// wherever it is in scope: a loop-local name never shadows another
    /// binding (`smt_shadowed_binding` refuses the loop first), so it names
    /// nothing else. A name also declared otherwise, in a sibling block, is
    /// left to the walk's own order.
    #[allow(clippy::too_many_arguments)]
    fn trace_loop_body(
        &self,
        body: &[Stmt],
        invariant: &Expr,
        loop_var: &str,
        versions: &mut HashMap<String, usize>,
        declarations: &mut Vec<String>,
        body_assertions: &mut Vec<String>,
        requirements: &mut Vec<String>,
    ) -> Result<(), String> {
        fn lets(stmts: &[Stmt], out: &mut Vec<(String, bool)>) {
            for stmt in stmts {
                match stmt {
                    Stmt::Let { name, ty, .. } => out.push((name.clone(), TypeChecker::annotation_is_typed_vec(ty))),
                    Stmt::If { then_block, else_block, .. } => {
                        lets(&then_block.stmts, out);
                        if let Some(b) = else_block {
                            lets(&b.stmts, out);
                        }
                    }
                    Stmt::For { loop_var, body, .. } => {
                        out.push((loop_var.clone(), false));
                        lets(&body.stmts, out);
                    }
                    Stmt::While { body, .. }
                    | Stmt::SafeBlock(body, _)
                    | Stmt::GhostBlock(body, _)
                    | Stmt::Chisel(body, _)
                    | Stmt::HintBlock { body, .. }
                    | Stmt::ClockDomainBlock { body, .. } => lets(&body.stmts, out),
                    _ => {}
                }
            }
        }
        let mut all = Vec::new();
        lets(body, &mut all);
        let vectors: Vec<(String, bool)> = all
            .iter()
            .filter(|(n, v)| *v && all.iter().all(|(m, w)| m != n || *w))
            .map(|(n, _)| (n.clone(), true))
            .collect();
        let depth = self.loop_locals.borrow().len();
        self.loop_locals.borrow_mut().extend(vectors);
        // Encode only the statements that can affect the invariant. On an
        // ordinary loop this changes nothing; on a generated one it is the
        // difference between a query z3 answers and one it never returns
        // from. `None` means the analysis met something it did not fully
        // understand, and the whole body is encoded as before.
        let sliced = self.slice_body_for_invariant(body, invariant, loop_var);
        let to_encode: &[Stmt] = sliced.as_deref().unwrap_or(body);
        let r = self.trace_body_statements(to_encode, versions, declarations, body_assertions, requirements);
        self.loop_locals.borrow_mut().truncate(depth);
        r
    }

    /// `trace_body_statements` in one block, each `let` noted after its
    /// statement (`loop_locals`).
    fn trace_body_statements_in(
        &self,
        stmts: &[Stmt],
        versions: &mut HashMap<String, usize>,
        declarations: &mut Vec<String>,
        body_assertions: &mut Vec<String>,
        requirements: &mut Vec<String>,
    ) -> Result<(), String> {
        for stmt in stmts {
            self.trace_statement(stmt, versions, declarations, body_assertions, requirements)?;
            self.note_loop_local(stmt);
        }
        Ok(())
    }

    fn trace_statement(
        &self,
        stmt: &Stmt,
        versions: &mut HashMap<String, usize>,
        declarations: &mut Vec<String>,
        body_assertions: &mut Vec<String>,
        requirements: &mut Vec<String>,
    ) -> Result<(), String> {
        {
            match stmt {
                Stmt::Assign { target, value, .. } | Stmt::CompoundAssign { target, value, .. } => {
                    if let Expr::Ident(name, _) = target {
                        if versions.contains_key(name) {
                            let expression = match stmt {
                                Stmt::CompoundAssign { op, span, .. } => Expr::BinaryOp {
                                    left: Box::new(target.clone()), op: op.clone(),
                                    right: Box::new(value.clone()), span: span.clone(),
                                },
                                _ => value.clone(),
                            };
                            let mut local_requirements = Vec::new();
                            let encoded = self.smt_integer_type(target).and_then(|ty| {
                                self.expr_to_smt(&expression, versions, &mut local_requirements)
                                    .map(|rhs| (ty, rhs))
                            });
                            let Ok((ty, rhs)) = encoded else {
                                let mut one = std::collections::HashSet::new();
                                one.insert(name.clone());
                                Self::havoc(&one, versions, declarations);
                                return Ok(());
                            };
                            // LLVM compound operations use the destination width,
                            // while PTX promotes first. Prove that converting their
                            // RHS is lossless before using a common arithmetic model.
                            if matches!(stmt, Stmt::CompoundAssign { .. }) {
                                let operand = self.expr_to_smt(value, versions, &mut local_requirements)?;
                                local_requirements.push(Self::smt_in_range(&operand, ty));
                            }
                            // Conversions must also be lossless. Checking only the
                            // final expression's width misses narrowing stores.
                            local_requirements.push(Self::smt_in_range(&rhs, ty));
                            requirements.extend(local_requirements);
                            let next = versions[name] + 1;
                            versions.insert(name.clone(), next);
                            declarations.push(format!("(declare-const {name}_{next} Int)"));
                            let line = match stmt {
                                Stmt::Assign { span, .. } | Stmt::CompoundAssign { span, .. } => span.line,
                                _ => 0,
                            };
                            body_assertions.push(format!(
                                "(assert (= {name}_{next} {rhs})) ; line {line}: `{}`",
                                Self::assignment_text(stmt)
                            ));
                        }
                    }
                }
                Stmt::Let { name, init, span, .. } => {
                    let target = Expr::Ident(name.clone(), span.clone());
                    let mut local_requirements = Vec::new();
                    let encoded = self.smt_integer_type(&target).and_then(|ty| {
                        let init = init.as_ref().ok_or("uninitialized integer binding")?;
                        self.expr_to_smt(init, versions, &mut local_requirements)
                            .map(|rhs| (ty, rhs))
                    });
                    // Never reset a reused name to version zero: that can
                    // contradict entry facts and make the proof vacuous.
                    let next = versions.get(name).map_or(0, |v| v + 1);
                    versions.insert(name.clone(), next);
                    declarations.push(format!("(declare-const {name}_{next} Int)"));
                    if let Ok((ty, rhs)) = encoded {
                        local_requirements.push(Self::smt_in_range(&rhs, ty));
                        requirements.extend(local_requirements);
                        body_assertions.push(format!(
                            "(assert (= {name}_{next} {rhs})) ; line {}: the `let` of `{name}`",
                            span.line
                        ));
                    }
                }
                Stmt::SafeBlock(block, _) | Stmt::Chisel(block, _) | Stmt::GhostBlock(block, _) | Stmt::HintBlock { body: block, .. } => {
                    self.trace_body_statements(&block.stmts, versions, declarations, body_assertions, requirements)?;
                }
                Stmt::ClockDomainBlock { body, .. } => {
                    self.trace_body_statements(&body.stmts, versions, declarations, body_assertions, requirements)?;
                }
                // A branch is modelled by HAVOC: every variable it might assign
                // gets a fresh, unconstrained version. That is a sound
                // over-approximation - the invariant must then hold for any
                // value the branch could have produced, which includes the real
                // one - so it can only make preservation harder to prove, never
                // easier. Skipping the branch entirely had the opposite effect,
                // which is what made `if i >= 0 { i = i - 100; }` satisfy
                // `@invariant(i >= 0)`.
                Stmt::If { then_block, else_block, .. } => {
                    let mut touched = std::collections::HashSet::new();
                    Self::collect_assigned(&then_block.stmts, &mut touched);
                    if let Some(eb) = else_block {
                        Self::collect_assigned(&eb.stmts, &mut touched);
                    }
                    Self::havoc(&touched, versions, declarations);
                }
                // Nested loops likewise: whatever they assign becomes unknown.
                Stmt::For { body, loop_var, .. } => {
                    let mut touched = std::collections::HashSet::new();
                    Self::collect_assigned(&body.stmts, &mut touched);
                    touched.insert(loop_var.clone());
                    Self::havoc(&touched, versions, declarations);
                }
                Stmt::While { body, .. } => {
                    let mut touched = std::collections::HashSet::new();
                    Self::collect_assigned(&body.stmts, &mut touched);
                    Self::havoc(&touched, versions, declarations);
                }
                // A bare expression is almost always a call. Y has no way for a
                // callee to write a caller's local integer unless the caller
                // hands over a reference, so a call with no `&` cannot disturb
                // the tracked variables - all of which are integer scalars.
                // Anything that does take a reference is refused.
                Stmt::Expr(e) => {
                    if self.takes_reference(e) {
                        return Err(
                            "the loop body passes a reference to a call, which could modify a \
tracked variable in a way this verifier cannot see"
                                .to_string(),
                        );
                    }
                }
                // Anything else is NOT modelled, and an unmodelled statement is
                // rejected rather than skipped.
                //
                // This used to be `_ => {}`. Dropping a statement's effects
                // makes the preservation check strictly easier, so it fails in
                // the unsound direction: the identical violation was caught
                // when written plainly and ACCEPTED when wrapped in a
                // trivially-true `if`, because `Stmt::If` had no arm here.
                // Guarded by `nested_if_cannot_hide_a_false_invariant`.
                other => {
                    return Err(format!(
                        "the loop body contains a `{}` statement, which this verifier does not \
model",
                        Self::stmt_kind(other)
                    ))
                }
            }
        }
        Ok(())
    }

    /// `x = e` or `x += e` as written, for a fact's label (`queue_proof_use`).
    fn assignment_text(stmt: &Stmt) -> String {
        let op = |op: &BinaryOp| match op {
            BinaryOp::Add => "+=",
            BinaryOp::Sub => "-=",
            BinaryOp::Mul => "*=",
            BinaryOp::Div => "/=",
            BinaryOp::Mod => "%=",
            BinaryOp::BitAnd => "&=",
            BinaryOp::BitOr => "|=",
            BinaryOp::BitXor => "^=",
            BinaryOp::Shl => "<<=",
            BinaryOp::Shr => ">>=",
            _ => "?=",
        };
        let text = match stmt {
            Stmt::Assign { target, value, .. } => format!("{} = {}", expr_to_string(target), expr_to_string(value)),
            Stmt::CompoundAssign { target, op: o, value, .. } => {
                format!("{} {} {}", expr_to_string(target), op(o), expr_to_string(value))
            }
            _ => String::new(),
        };
        // a label is one line, and `;` would end it early
        text.replace(['\n', ';'], " ")
    }

    /// Names assigned anywhere in `stmts`, including nested blocks.
    ///
    /// This is the havoc set for a branch or a nested loop, so a name it misses
    /// keeps its stale version and the preservation obligation gets STRICTLY
    /// EASIER - the unsound direction. Matched exhaustively with no `_ =>` arm
    /// for that reason; every empty arm below states why it is empty.
    fn collect_assigned(stmts: &[Stmt], out: &mut std::collections::HashSet<String>) {
        for stmt in stmts {
            match stmt {
                Stmt::Assign { target, .. } | Stmt::CompoundAssign { target, .. } => {
                    if let Expr::Ident(n, _) = target {
                        out.insert(n.clone());
                    }
                }
                Stmt::Let { name, .. } => {
                    out.insert(name.clone());
                }
                Stmt::If { then_block, else_block, .. } => {
                    Self::collect_assigned(&then_block.stmts, out);
                    if let Some(eb) = else_block {
                        Self::collect_assigned(&eb.stmts, out);
                    }
                }
                Stmt::For { body, loop_var, .. } => {
                    out.insert(loop_var.clone());
                    Self::collect_assigned(&body.stmts, out);
                }
                Stmt::While { body, .. } => Self::collect_assigned(&body.stmts, out),
                Stmt::SafeBlock(b, _)
                | Stmt::Chisel(b, _)
                | Stmt::GhostBlock(b, _)
                | Stmt::HintBlock { body: b, .. } => Self::collect_assigned(&b.stmts, out),
                Stmt::ClockDomainBlock { body, .. } => Self::collect_assigned(&body.stmts, out),
                // A match arm's body is an `Expr`, not a `Block` - the parser
                // builds no `Expr::BlockExpr` - so an arm cannot contain an
                // assignment. It can still contain a CALL, which is why
                // `stmts_take_reference` walks arms and this does not.
                Stmt::Match { .. } => {}
                // None of these can write a tracked integer scalar. The one
                // way they could - handing a callee a reference to one - is
                // refused for the whole body by `stmts_take_reference` before
                // any of this runs, which is what makes leaving them empty a
                // stated assumption rather than a silent one.
                Stmt::Expr(_)
                | Stmt::Return(..)
                | Stmt::Break { .. }
                | Stmt::TypeAlias { .. }
                | Stmt::CompileTimeAssert { .. } => {}
            }
        }
    }

    /// Gives each tracked name in `touched` a fresh unconstrained version.
    fn havoc(
        touched: &std::collections::HashSet<String>,
        versions: &mut HashMap<String, usize>,
        declarations: &mut Vec<String>,
    ) {
        for name in touched {
            if let Some(cur) = versions.get(name).cloned() {
                let next = cur + 1;
                versions.insert(name.clone(), next);
                declarations.push(format!("(declare-const {}_{} Int)", name, next));
            }
        }
    }

    /// A write through an alias has no reliable name-based range update.
    fn invalidate_aliased_intervals(&mut self) {
        for scope in &mut self.scopes {
            for entry in scope.symbols.values_mut() {
                entry.interval = None;
            }
        }
    }

    /// References can also be carried by arrays, structs, and enum payloads.
    /// Follow named types with a cycle guard rather than treating an aggregate as
    /// an independent scalar just because it has no `&` at the call site.
    fn type_contains_reference(&self, ty: &SemanticType) -> bool {
        fn visit(checker: &TypeChecker, ty: &SemanticType,
                 seen: &mut std::collections::HashSet<String>) -> bool {
            match ty {
                SemanticType::Reference { .. } => true,
                SemanticType::Array { element, .. } | SemanticType::BlockTile { element, .. }
                | SemanticType::Vector(element, _) | SemanticType::Map(_, element) => visit(checker, element, seen),
                SemanticType::Primitive(name) if seen.insert(name.clone()) => {
                    checker.structs.get(name).is_some_and(|fields|
                        fields.values().any(|field| visit(checker, field, seen)))
                        || checker.enums.get(name).is_some_and(|decl|
                            decl.variants.iter().any(|variant|
                                checker.functions.get(&format!("{name}_{}", variant.name))
                                    .is_some_and(|signature| signature.params.iter()
                                        .any(|field| visit(checker, field, seen)))))
                }
                _ => false,
            }
        }
        visit(self, ty, &mut std::collections::HashSet::new())
    }

    /// Whether an expression creates OR carries a reference. Inspect types
    /// as well as syntax: `bump(saved_reference)` can mutate exactly the same
    /// caller state as `bump(&mut x)`.
    fn takes_reference(&self, expr: &Expr) -> bool {
        // A typed vector (`Vec<T>`, T a scalar) is a handle to memory of its
        // own on the heap: its elements, never a variable of the caller. No
        // expression yields an element's address (`&v[i]` is refused), so the
        // handle, `&v`, its methods and its elements hand out no reference to
        // anything the invariant prover tracks; only their other operands can.
        // A `HashMap` is the same: a handle to its own memory, whose methods
        // take and give values.
        match expr {
            Expr::Ident(..) if self.is_typed_vec_ident(expr) || self.is_map_ident(expr) => return false,
            Expr::UnaryOp { op: UnaryOp::Ref { .. }, operand, .. }
                if self.is_typed_vec_ident(operand) || self.is_map_ident(operand) =>
            {
                return false
            }
            Expr::Call { func, args, .. } => {
                if let Expr::MemberAccess { base, .. } = &**func {
                    if self.is_typed_vec_ident(base) || self.is_map_ident(base) {
                        return args.iter().any(|e| self.takes_reference(e));
                    }
                }
            }
            Expr::Index { base, index, .. } if self.is_typed_vec_ident(base) => {
                return self.takes_reference(index)
            }
            _ => {}
        }
        if self.known_expr_type(expr).is_some_and(|ty| self.type_contains_reference(&ty)) {
            return true;
        }
        match expr {
            Expr::UnaryOp { op: UnaryOp::Ref { .. }, .. } => true,
            Expr::UnaryOp { operand, .. } => self.takes_reference(operand),
            // A cast's value is a number, never a reference, but evaluating
            // it evaluates the operand.
            Expr::Cast { expr: operand, .. } => self.takes_reference(operand),
            Expr::BinaryOp { left, right, .. } => {
                self.takes_reference(left) || self.takes_reference(right)
            }
            Expr::Call { func, args, .. } => {
                self.takes_reference(func) || args.iter().any(|e| self.takes_reference(e))
            }
            // `func` was not visited here, only `args`. A callee named by an
            // expression that itself hands out a reference is exotic, but the
            // asymmetry with `Expr::Call` one arm up was an oversight, not a
            // decision.
            Expr::GenericCall { func, args, .. } => {
                self.takes_reference(func) || args.iter().any(|e| self.takes_reference(e))
            }
            // Indexing DEREFERENCES: `a[i]` with `a: &mut [T; N]` reads or
            // writes an element and hands no reference to anyone, and an array
            // element is never one of the tracked integer scalars. So a
            // reference-to-array base counts only if its ELEMENTS carry a
            // reference. Without this every loop over an array reached through
            // a reference was refused - the arrays `a[i]` is now bounds-checked
            // through (`tests/reference_array_bounds.rs`).
            Expr::Index { base, index, .. } => {
                let through_array_reference = match &**base {
                    Expr::Ident(name, _) => match self.lookup_var(name) {
                        Some(SemanticType::Reference { inner, .. }) => match &**inner {
                            SemanticType::Array { element, .. } => {
                                Some(self.type_contains_reference(element))
                            }
                            _ => None,
                        },
                        _ => None,
                    },
                    _ => None,
                };
                through_array_reference.unwrap_or_else(|| self.takes_reference(base))
                    || self.takes_reference(index)
            }
            Expr::MemberAccess { base, .. } => self.takes_reference(base),
            Expr::StructLit { fields, .. } => {
                fields.iter().any(|(_, e)| self.takes_reference(e))
            }
            Expr::BlockExpr(b, _) => self.stmts_take_reference(&b.stmts),
            Expr::Ident(..)
            | Expr::IntLit(..)
            | Expr::FloatLit(..)
            | Expr::StringLit(..)
            | Expr::CharLit(..)
            | Expr::BoolLit(..)
            | Expr::Path { .. }
            | Expr::SelfLit(..)
            | Expr::ZeroInit(..) => false,
        }
    }

    /// The same question asked of a whole statement tree.
    ///
    /// `takes_reference` was consulted at exactly ONE site - the top-level
    /// `Stmt::Expr` arm of `trace_body_statements` - while the assumption it
    /// enforces has to hold of the ENTIRE loop body. Everywhere else the
    /// reference was invisible, and each of these compiled clean with
    /// "Compilation Successful!" and the invariant "verified" against a
    /// variable the callee was free to overwrite:
    ///
    /// ```text
    /// if i >= 0 { bump(&i); }     // inside a branch
    /// y = bump(&i);               // an assignment's right-hand side
    /// let y: I32 = bump(&i);      // a `let` initialiser
    /// match i { _ => bump(&i) }   // a match arm
    /// for j in 0..2 { bump(&i); } // a nested loop's body
    /// ```
    ///
    /// The top-level arm rejected the first of those when the `if` was removed,
    /// which is the same one-level-deep shape as the `Stmt::If` bug that
    /// `nested_if_cannot_hide_a_false_invariant` pins.
    ///
    /// Asked of the FULL body, never of the slice: `slice_body_for_invariant`
    /// drops statements it judges irrelevant to the invariant, and relevance is
    /// computed from names - which is exactly the reasoning a reference
    /// invalidates.
    ///
    /// Exhaustive over `Stmt` with no `_ =>` arm, so a new statement kind is a
    /// compile error here rather than an unvisited subtree.
    fn stmts_take_reference(&self, stmts: &[Stmt]) -> bool {
        let depth = self.loop_locals.borrow().len();
        let found = stmts.iter().any(|stmt| {
            let hit = self.stmt_takes_reference(stmt);
            self.note_loop_local(stmt);
            hit
        });
        self.loop_locals.borrow_mut().truncate(depth);
        found
    }

    /// One statement of `stmts_take_reference`; a `let`'s name is not yet in
    /// scope in its own initializer.
    fn stmt_takes_reference(&self, stmt: &Stmt) -> bool {
        match stmt {
            Stmt::Let { init, .. } => init.as_ref().is_some_and(|e| self.takes_reference(e)),
            Stmt::Assign { target, value, .. }
            | Stmt::CompoundAssign { target, value, .. } => {
                self.takes_reference(target) || self.takes_reference(value)
            }
            Stmt::Expr(e) => self.takes_reference(e),
            Stmt::Return(e, _) => e.as_ref().is_some_and(|e| self.takes_reference(e)),
            Stmt::If { condition, then_block, else_block, .. } => {
                self.takes_reference(condition)
                    || self.stmts_take_reference(&then_block.stmts)
                    || else_block
                        .as_ref()
                        .is_some_and(|b| self.stmts_take_reference(&b.stmts))
            }
            Stmt::For { start, end, step, body, .. } => {
                self.takes_reference(start)
                    || self.takes_reference(end)
                    || step.as_ref().is_some_and(|e| self.takes_reference(e))
                    || self.stmts_take_reference(&body.stmts)
            }
            Stmt::While { condition, body, .. } => {
                self.takes_reference(condition) || self.stmts_take_reference(&body.stmts)
            }
            // The two loop arms above are redundant TODAY and are kept anyway:
            // `check_stmt` requires an `@invariant` on every loop outside an
            // `unsafe` context, so a nested loop is verified in its own right
            // and catches its own body first. Mutation-verified - deleting
            // either traversal leaves the suite green. This check must not
            // depend on a rule a different pass happens to enforce.
            Stmt::Match { scrutinee, arms, .. } => {
                self.takes_reference(scrutinee)
                    || arms.iter().any(|a| self.takes_reference(&a.body))
            }
            Stmt::Chisel(b, _)
            | Stmt::SafeBlock(b, _)
            | Stmt::GhostBlock(b, _)
            | Stmt::HintBlock { body: b, .. } => self.stmts_take_reference(&b.stmts),
            Stmt::ClockDomainBlock { clock, body, .. } => {
                self.takes_reference(clock) || self.stmts_take_reference(&body.stmts)
            }
            Stmt::CompileTimeAssert { condition, .. } => self.takes_reference(condition),
            // Nothing to hand out: `break` has no operands, and a type alias is
            // erased before anything runs.
            Stmt::Break { .. } | Stmt::TypeAlias { .. } => false,
        }
    }

    /// A short name for a statement kind, for diagnostics.
    fn stmt_kind(stmt: &Stmt) -> &'static str {
    match stmt {
            Stmt::Let { .. } => "let",
            Stmt::Assign { .. } => "assignment",
            Stmt::CompoundAssign { .. } => "compound assignment",
            Stmt::If { .. } => "if",
            Stmt::For { .. } => "nested for",
            Stmt::While { .. } => "nested while",
            Stmt::Return(..) => "return",
            Stmt::Expr(..) => "expression",
            Stmt::TypeAlias { .. } => "type alias",
            Stmt::Chisel(..) => "chisel",
            Stmt::SafeBlock(..) => "safe block",
            Stmt::GhostBlock(..) => "ghost block",
            // These produced "a `unsupported` statement" - ungrammatical, and
            // it named neither the construct nor a reason. The message is a
            // user's only handle on why a loop will not verify.
            Stmt::Break { .. } => "break",
            Stmt::Match { .. } => "match",
            Stmt::ClockDomainBlock { .. } => "clock domain block",
            Stmt::CompileTimeAssert { .. } => "compile-time assert",
            Stmt::HintBlock { .. } => "hint block",
        }
    }


    /// Handles an SMT solver that could not be run at all.
    ///
    /// This FAILS THE BUILD by default, and that is a deliberate reversal. It
    /// used to print `[Warning] SMT Solver execution failed` to stdout and
    /// carry on, which meant that on any machine without z3 - the default -
    /// every `@invariant` in every `@safe` block was accepted unchecked. A
    /// deliberately false invariant like `@invariant(i > 1000)` on a `0..10`
    /// loop compiled cleanly and reported "Compilation Successful!".
    ///
    /// An `@invariant` is a proof obligation, not a comment. A `@safe` block
    /// whose obligations were never discharged guarantees nothing, and the
    /// whole point of the annotation is that the guarantee is checkable. Being
    /// unable to check it is a failure, not a detail - the same reasoning that
    /// makes an out-of-range operand unprovable in the ZK backend rather than
    /// silently accepted.
    ///
    /// `Y_ALLOW_UNVERIFIED_INVARIANTS=1` restores the old behaviour for anyone
    /// who genuinely cannot install a solver. It is loud on purpose.
    /// The verifier met a construct it does not model.
    ///
    /// Rejects, and says what it could not model. The alternative - skipping
    /// the construct and asking Z3 anyway - answers a question about a
    /// different program and reports the answer as a verified invariant. That
    /// is how `if i >= 0 { i = i - 100; }` came to satisfy `@invariant(i >= 0)`
    /// while the identical `i = i - 100;` was correctly rejected.
    ///
    /// The rule this encodes, for any future soundness-critical pass: an
    /// unhandled AST node must reject, never be treated as identity or a no-op.
    /// Silent approximation produces the paperwork of a proof without the proof.
    fn smt_unmodellable(&mut self, line: usize, invariant: &Expr, what: &str) {
        if std::env::var("Y_ALLOW_UNVERIFIED_INVARIANTS").is_ok() {
            self.unverified = Some(format!("the verifier cannot model it: {}", what));
            say!(
                "[Warning] invariant `{}` was NOT verified: {}.",
                expr_to_string(invariant),
                what
            );
            return;
        }
        self.errors.push(format!(
            "Line {}: [Strict Safety] Cannot verify invariant `{}`: {}.\n  The verifier refuses \
to reason about a construct it does not model, because skipping it would make the proof \
obligation strictly easier and could accept an invariant that is false.\n  Rewrite the loop \
body using constructs the verifier supports, or set Y_ALLOW_UNVERIFIED_INVARIANTS=1 to compile \
with this invariant UNVERIFIED.",
            line,
            expr_to_string(invariant),
            what
        ));
    }

    fn smt_unavailable(&mut self, line: usize, invariant: &Expr, phase: &str, err: &str) {
        if std::env::var("Y_ALLOW_UNVERIFIED_INVARIANTS").is_ok() {
            self.unverified = Some(format!("the SMT solver could not be run ({} check)", phase));
            say!(
                "[Warning] SMT solver unavailable; invariant `{}` was NOT verified ({} check). {}",
                expr_to_string(invariant),
                phase,
                err
            );
            return;
        }
        self.errors.push(format!(
            "Line {}: [Strict Safety] Could not verify invariant `{}` ({} check) because the \
SMT solver could not be run.\n  {}\n  An @invariant is a proof obligation - accepting it \
unchecked would make @safe guarantee nothing on this machine.\n  Install z3 (`pip install \
z3-solver`, or your package manager) or set Y_Z3_PATH to its absolute path.\n  To compile \
anyway with invariants UNVERIFIED, set Y_ALLOW_UNVERIFIED_INVARIANTS=1.",
            line,
            expr_to_string(invariant),
            phase,
            err
        ));
    }

    /// Queue the question of what a proof z3 just accepted rested on
    /// (`finish_proof_uses` asks it). `decls` are the query's declarations,
    /// `facts` its facts (each `(assert X)`, then `; label` for people:
    /// `type:` marks one true of every value of a type), and `goal` the term
    /// proved from them. The proof was accepted before this, and nothing here
    /// can change whether it is.
    fn queue_proof_use(&mut self, phase: &'static str, decls: &[String], facts: &[String], goal: &str) {
        let mut parsed: Vec<(String, String, bool)> = Vec::new();
        let mut bad = None;
        for f in facts {
            for line in f.lines().map(str::trim).filter(|l| !l.is_empty()) {
                let (code, label) = match line.split_once(" ; ") {
                    Some((c, l)) => (c.trim(), l.trim().to_string()),
                    None => (line, String::new()),
                };
                let Some(term) = code.strip_prefix("(assert ").and_then(|t| t.strip_suffix(')')) else {
                    bad = Some(format!("a fact z3 was given is not an assertion: {code}"));
                    continue;
                };
                let (label, typed) = match label.strip_prefix("type: ") {
                    Some(l) => (l.to_string(), true),
                    None => (if label.is_empty() { "a fact with no label".to_string() } else { label }, false),
                };
                parsed.push((term.to_string(), label, typed));
            }
        }
        // The fresh symbols' declarations and facts (vector elements and
        // lengths, `args_len()`), those this query names: each fact is the
        // range of its own symbol's type and mentions no other, so the rest
        // can change no answer here.
        let mut text = decls.join("\n");
        for (t, _, _) in &parsed {
            text.push('\n');
            text.push_str(t);
        }
        text.push('\n');
        text.push_str(goal);
        let names: std::collections::HashSet<&str> =
            text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).filter(|w| !w.is_empty()).collect();
        let mut decls: Vec<String> = decls.to_vec();
        for f in self.smt_fresh.borrow().iter() {
            let sym = match f.strip_prefix("(declare-const ") {
                Some(rest) => rest.split_whitespace().next().unwrap_or(""),
                None => f
                    .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .find(|w| w.starts_with("vecelem_") || w.starts_with("veclen_") || w.starts_with("argslen_"))
                    .unwrap_or(""),
            };
            if sym.is_empty() || !names.contains(sym) {
                continue;
            }
            if f.starts_with("(declare-const") {
                decls.push(f.clone());
            } else if let Some(t) = f.strip_prefix("(assert ").and_then(|t| t.strip_suffix(')')) {
                parsed.push((t.to_string(), "the range of a vector's element or length".to_string(), true));
            }
        }
        decls.sort();
        decls.dedup();
        // The facts come from a hash set, in a different order on each
        // run, and z3 can name a different (equally small) set of facts
        // for a different order: sorted, a report is the same every time.
        parsed.sort_by(|a, b| fact_label_key(&a.1).cmp(&fact_label_key(&b.1)).then_with(|| a.0.cmp(&b.0)));
        self.pending_uses.push(PendingUse {
            invariant: usize::MAX,
            phase,
            decls,
            facts: match bad {
                None => Ok(parsed),
                Some(why) => Err(why),
            },
            goal: goal.to_string(),
        });
    }

    /// The facts z3 needs for `p`'s facts (with `with_goal`, and the goal's
    /// negation) to be unsatisfiable, by label: its unsat core, or `None` if
    /// it gives none within `PROOF_USE_RLIMIT`.
    fn proof_core(p: &PendingUse, with_goal: bool) -> Option<Vec<String>> {
        let facts = p.facts.as_ref().ok()?;
        let mut q = format!(
            "(set-option :produce-unsat-cores true)\n(set-option :smt.core.minimize true)\n(set-option :rlimit {PROOF_USE_RLIMIT})\n{}\n",
            p.decls.join("\n")
        );
        for (k, (t, _, _)) in facts.iter().enumerate() {
            q.push_str(&format!("(assert (! {t} :named y_fact{k}))\n"));
        }
        if with_goal {
            q.push_str(&format!("(assert (! (not {}) :named y_goal))\n", p.goal));
        }
        q.push_str("(check-sat)\n(get-unsat-core)\n");
        let out = run_z3(&q).ok()?;
        let mut words = out.split_whitespace();
        if words.next() != Some("unsat") {
            return None;
        }
        let mut labels: Vec<String> = Vec::new();
        for w in words {
            let w = w.trim_matches(|c| c == '(' || c == ')');
            if let Some((_, label, _)) = w.strip_prefix("y_fact").and_then(|k| k.parse::<usize>().ok()).and_then(|k| facts.get(k)) {
                if !labels.contains(label) {
                    labels.push(label.clone());
                }
            }
        }
        labels.sort_by_key(|l| fact_label_key(l));
        Some(labels)
    }

    /// Ask every queued question (`queue_proof_use`) in one run of z3, each
    /// in a scope of its own: does the goal hold from the `type:` facts
    /// alone, and do the facts alone contradict each other? If they do, the
    /// proof is empty: it would have held whatever the goal said, and a run
    /// of its own names the facts that clash (z3's unsat core). With
    /// `--explain-proofs`, a run of its own names the facts each proof used.
    /// Each question may use `PROOF_USE_RLIMIT` of z3's work; past it the
    /// answer is "not decided". Then each invariant's fact says what its
    /// proofs rested on (`settle_invariant`).
    fn finish_proof_uses(&mut self) {
        let pending = std::mem::take(&mut self.pending_uses);
        let invariants = std::mem::take(&mut self.pending_invariants);
        if invariants.is_empty() {
            return;
        }
        let mut batch = format!("(set-option :rlimit {PROOF_USE_RLIMIT})\n");
        let mut asked = Vec::new();
        for (k, p) in pending.iter().enumerate() {
            let Ok(facts) = &p.facts else { continue };
            let mut q = p.decls.join("\n");
            q.push('\n');
            for (t, _, typed) in facts {
                if *typed {
                    q.push_str(&format!("(assert {t})\n"));
                }
            }
            q.push_str(&format!("(push 1)\n(assert (not {}))\n(check-sat)\n(pop 1)\n", p.goal));
            for (t, _, typed) in facts {
                if !*typed {
                    q.push_str(&format!("(assert {t})\n"));
                }
            }
            q.push_str("(check-sat)\n");
            // each scope declares what it uses, so nothing is declared only
            // in a scope already closed
            batch.push_str(&format!("(push 1)\n{}(pop 1)\n", declare_free_symbols(&q)));
            asked.push(k);
        }
        let answers: Result<Vec<String>, String> = if asked.is_empty() {
            Ok(Vec::new())
        } else {
            run_z3(&batch).map(|out| out.split_whitespace().map(str::to_string).collect())
        };
        let mut uses: Vec<ProofUse> = pending
            .iter()
            .map(|p| match &p.facts {
                Err(why) => ProofUse::Unknown(why.clone()),
                Ok(_) => ProofUse::Unknown("not asked".to_string()),
            })
            .collect();
        match &answers {
            Ok(words) if words.len() == 2 * asked.len() => {
                for (j, &k) in asked.iter().enumerate() {
                    let (by_itself, facts_answer) = (words[2 * j] == "unsat", words[2 * j + 1].as_str());
                    uses[k] = match facts_answer {
                        "unsat" => ProofUse::Empty(Self::proof_core(&pending[k], false).unwrap_or_default()),
                        _ if by_itself => ProofUse::ByItself,
                        "sat" => ProofUse::Real(if self.explain_proofs {
                            Self::proof_core(&pending[k], true).unwrap_or_default()
                        } else {
                            Vec::new()
                        }),
                        other => ProofUse::Unknown(format!(
                            "z3 did not decide whether the facts are consistent ({other}) within its work limit"
                        )),
                    };
                }
            }
            Ok(words) => {
                for &k in &asked {
                    uses[k] = ProofUse::Unknown(format!("z3 gave {} answers to {} questions", words.len(), 2 * asked.len()));
                }
            }
            Err(e) => {
                for &k in &asked {
                    uses[k] = ProofUse::Unknown(format!("z3 failed: {}", e.lines().next().unwrap_or("")));
                }
            }
        }
        let mut by_invariant: Vec<Vec<(&'static str, ProofUse)>> = vec![Vec::new(); invariants.len()];
        for (p, u) in pending.iter().zip(uses) {
            if let Some(v) = by_invariant.get_mut(p.invariant) {
                v.push((p.phase, u));
            }
        }
        for (inv, uses) in invariants.into_iter().zip(by_invariant) {
            self.settle_invariant(inv, uses);
        }
    }

    fn verify_smt_requirements(
        &mut self, declarations: &[String], preconditions: &[String], assumption: &str,
        requirements: &[String], invariant: &Expr, span: &Span,
    ) -> bool {
        if requirements.is_empty() { return true; }
        let query = format!("{}\n{}\n(assert {})\n(assert (not {}))\n(check-sat)\n",
            declarations.join("\n"), preconditions.join("\n"), assumption,
            Self::smt_all(requirements, "true"));
        match self.z3(&query) {
            Ok(result) if result == "unsat" => true,
            Ok(result) => {
                self.errors.push(format!("Line {}: [SMT Safety Verification Failed] Loop condition arithmetic is not provably representable for invariant `{}`. Z3 returned: {}",
                    span.line, expr_to_string(invariant), result));
                false
            }
            Err(e) => {
                self.smt_unavailable(span.line, invariant, "condition arithmetic", &e);
                false
            }
        }
    }

    fn verify_while_loop_invariant(
        &mut self,
        condition: &Expr,
        body: &Block,
        invariant: &Expr,
        entry_intervals: &HashMap<String, Interval>,
        span: &Span,
    ) {
        // The SMT model rests on one assumption: no callee can write a
        // caller's local integer scalar unless it is handed a reference. That
        // has to be checked of the WHOLE body, and of the unsliced body -
        // `slice_body_for_invariant` decides relevance from names, which is
        // precisely the reasoning a reference invalidates.
        if self.stmts_take_reference(&body.stmts) {
            return self.smt_unmodellable(
                span.line,
                invariant,
                "the loop body passes a reference to a call, which could modify a \
tracked variable in a way this verifier cannot see",
            );
        }

        let vars = self.smt_tracked_variables();

        // --- 1. CHECK INITIATION ---
        let mut decls_init = Vec::new();
        let mut preconditions_init = Vec::new();
        // The snapshot goes HERE and only here - see
        // `generate_smt_decls_and_preconditions_with`.
        self.generate_smt_decls_and_preconditions_with(
            &vars,
            Some(entry_intervals),
            &mut decls_init,
            &mut preconditions_init,
        );

        let mut versions_init = std::collections::HashMap::new();
        for var in &vars {
            versions_init.insert(var.clone(), 0);
        }
        let mut init_requirements = Vec::new();
        let inv_init_smt = match self.expr_to_smt(invariant, &versions_init, &mut init_requirements) {
            Ok(v) => v,
            Err(why) => return self.smt_unmodellable(span.line, invariant, &why),
        };

        let inv_init_smt = Self::smt_all(&init_requirements, &inv_init_smt);
        decls_init.sort();
        decls_init.dedup();

        let query_init = format!(
            "{}\n{}\n(assert (not {}))\n(check-sat)\n",
            decls_init.join("\n"),
            preconditions_init.join("\n"),
            inv_init_smt
        );

        match self.z3(&query_init) {
            Ok(result) => {
                if result != "unsat" {
                    self.errors.push(format!(
                        "Line {}: [SMT Safety Verification Failed] Loop invariant initiation check failed. Invariant `{}` may not hold on loop entry. Z3 returned: {}",
                        span.line, expr_to_string(invariant), result
                    ));
                    return;
                }
                self.queue_proof_use("on entry", &decls_init, &preconditions_init, &inv_init_smt);
            }
            Err(e) => {
                self.smt_unavailable(span.line, invariant, "initiation", &e);
            }
        }

        // --- 2. CHECK PRESERVATION ---
        let mut decls_pres = Vec::new();
        let mut preconditions_pres = Vec::new();
        self.generate_smt_decls_and_preconditions(&vars, &mut decls_pres, &mut preconditions_pres);

        let mut invariant_requirements = Vec::new();
        let inv_start_smt = match self.expr_to_smt(invariant, &versions_init, &mut invariant_requirements) {
            Ok(v) => v,
            Err(why) => return self.smt_unmodellable(span.line, invariant, &why),
        };
        let inv_start_smt = Self::smt_all(&invariant_requirements, &inv_start_smt);
        let mut condition_requirements = Vec::new();
        let cond_start_smt = match self.expr_to_smt(condition, &versions_init, &mut condition_requirements) {
            Ok(v) => v,
            Err(why) => return self.smt_unmodellable(span.line, invariant, &why),
        };

        if !self.verify_smt_requirements(&decls_pres, &preconditions_pres, &inv_start_smt,
                                        &condition_requirements, invariant, span) { return; }
        let mut requirements = Vec::new();
        let mut versions_pres = versions_init.clone();
        let mut body_assertions = Vec::new();
        // Encode only the statements that can affect the invariant. On an
        // ordinary loop this changes nothing; on a generated one it is the
        // difference between a query z3 answers and one it never returns
        // from. `None` means the analysis met something it did not fully
        // understand, and the whole body is encoded as before.
        if let Err(why) =
            self.trace_loop_body(&body.stmts, invariant, "", &mut versions_pres, &mut decls_pres, &mut body_assertions, &mut requirements)
        {
            return self.smt_unmodellable(span.line, invariant, &why);
        }

        let inv_end_smt = match self.expr_to_smt(invariant, &versions_pres, &mut requirements) {
            Ok(v) => v,
            Err(why) => return self.smt_unmodellable(span.line, invariant, &why),
        };

        let inv_end_smt = Self::smt_all(&requirements, &inv_end_smt);
        decls_pres.sort();
        decls_pres.dedup();

        let query_pres = format!(
            "{}\n{}\n(assert {})\n(assert {})\n{}\n(assert (not {}))\n(check-sat)\n",
            decls_pres.join("\n"),
            preconditions_pres.join("\n"),
            inv_start_smt,
            cond_start_smt,
            body_assertions.join("\n"),
            inv_end_smt
        );

        match self.z3(&query_pres) {
            Ok(result) => {
                if result != "unsat" {
                    self.errors.push(format!(
                        "Line {}: [SMT Safety Verification Failed] Loop invariant preservation check failed. Invariant `{}` is not preserved by the loop body. Z3 returned: {}",
                        span.line, expr_to_string(invariant), result
                    ));
                } else {
                    let mut facts = preconditions_pres.clone();
                    facts.push(format!(
                        "(assert {inv_start_smt}) ; line {}: the invariant, at the start of an iteration",
                        invariant.span().line
                    ));
                    facts.push(format!("(assert {cond_start_smt}) ; line {}: the loop's condition", span.line));
                    facts.extend(body_assertions.iter().cloned());
                    self.queue_proof_use("each iteration", &decls_pres, &facts, &inv_end_smt);
                }
            }
            Err(e) => {
                self.smt_unavailable(span.line, invariant, "preservation", &e);
            }
        }
    }

    fn verify_for_loop_invariant(
        &mut self,
        loop_var: &str,
        start: &Expr,
        end: &Expr,
        step: &Option<Expr>,
        body: &Block,
        invariant: &Expr,
        entry_intervals: &HashMap<String, Interval>,
        span: &Span,
    ) {
        // The SMT model rests on one assumption: no callee can write a
        // caller's local integer scalar unless it is handed a reference. That
        // has to be checked of the WHOLE body, and of the unsliced body -
        // `slice_body_for_invariant` decides relevance from names, which is
        // precisely the reasoning a reference invalidates.
        if self.stmts_take_reference(&body.stmts) {
            return self.smt_unmodellable(
                span.line,
                invariant,
                "the loop body passes a reference to a call, which could modify a \
tracked variable in a way this verifier cannot see",
            );
        }

        // LLVM reevaluates a step while PTX captures it before the loop.
        // A shared proof is valid only when header inputs stay unchanged.
        let mut writes = std::collections::HashSet::new();
        Self::collect_assigned(&body.stmts, &mut writes);
        writes.insert(loop_var.to_string());
        for expression in std::iter::once(start).chain(std::iter::once(end)).chain(step.iter()) {
            let mut reads = std::collections::HashSet::new();
            if !Self::collect_reads(expression, &mut reads) || !reads.is_disjoint(&writes) {
                return self.smt_unmodellable(span.line, invariant,
                    "a for-loop bound or step depends on a variable changed by the loop");
            }
        }

        let mut vars = self.smt_tracked_variables();
        vars.insert(loop_var.to_string());

        // --- 1. CHECK INITIATION ---
        let mut decls_init = Vec::new();
        let mut preconditions_init = Vec::new();
        // The snapshot goes HERE and only here - see
        // `generate_smt_decls_and_preconditions_with`.
        let mut entry_vars = vars.clone();
        entry_vars.remove(loop_var);
        // The inferred loop range describes executed iterations, not entry:
        // it can be empty, or exclude the initializer before an unsafe cast.
        decls_init.push(format!("(declare-const {loop_var}_0 Int)"));
        self.generate_smt_decls_and_preconditions_with(
            &entry_vars,
            Some(entry_intervals),
            &mut decls_init,
            &mut preconditions_init,
        );

        let mut init_requirements = Vec::new();
        let start_smt = match self.expr_to_smt(start, &std::collections::HashMap::new(), &mut init_requirements) {
            Ok(v) => v,
            Err(why) => return self.smt_unmodellable(span.line, invariant, &why),
        };
        let start_smt = self.smt_loop_bound(start, start_smt, &mut init_requirements);
        preconditions_init.push(format!(
            "(assert (= {}_{} {})) ; line {}: `{}` starts at `{}`",
            loop_var, 0, start_smt, span.line, loop_var, expr_to_string(start).replace(';', " ")
        ));

        let mut versions_init = std::collections::HashMap::new();
        for var in &vars {
            versions_init.insert(var.clone(), 0);
        }
        let inv_init_smt = match self.expr_to_smt(invariant, &versions_init, &mut init_requirements) {
            Ok(v) => v,
            Err(why) => return self.smt_unmodellable(span.line, invariant, &why),
        };

        let inv_init_smt = Self::smt_all(&init_requirements, &inv_init_smt);
        decls_init.sort();
        decls_init.dedup();

        let query_init = format!(
            "{}\n{}\n(assert (not {}))\n(check-sat)\n",
            decls_init.join("\n"),
            preconditions_init.join("\n"),
            inv_init_smt
        );

        match self.z3(&query_init) {
            Ok(result) => {
                if result != "unsat" {
                    self.errors.push(format!(
                        "Line {}: [SMT Safety Verification Failed] Loop invariant initiation check failed. Invariant `{}` may not hold on loop entry. Z3 returned: {}",
                        span.line, expr_to_string(invariant), result
                    ));
                    return;
                }
                self.queue_proof_use("on entry", &decls_init, &preconditions_init, &inv_init_smt);
            }
            Err(e) => {
                self.smt_unavailable(span.line, invariant, "initiation", &e);
            }
        }

        // --- 2. CHECK PRESERVATION ---
        let mut decls_pres = Vec::new();
        let mut preconditions_pres = Vec::new();
        self.generate_smt_decls_and_preconditions(&vars, &mut decls_pres, &mut preconditions_pres);

        let mut invariant_requirements = Vec::new();
        let inv_start_smt = match self.expr_to_smt(invariant, &versions_init, &mut invariant_requirements) {
            Ok(v) => v,
            Err(why) => return self.smt_unmodellable(span.line, invariant, &why),
        };

        let inv_start_smt = Self::smt_all(&invariant_requirements, &inv_start_smt);
        let mut condition_requirements = Vec::new();
        let loop_var_start_smt = match self.expr_to_smt(start, &versions_init, &mut condition_requirements) {
            Ok(v) => v,
            Err(why) => return self.smt_unmodellable(span.line, invariant, &why),
        };
        let loop_var_end_smt = match self.expr_to_smt(end, &versions_init, &mut condition_requirements) {
            Ok(v) => v,
            Err(why) => return self.smt_unmodellable(span.line, invariant, &why),
        };
        // The induction variable is I32 in both backends, and their loop
        // comparisons are signed. A runtime negative endpoint therefore
        // describes an empty loop when start >= end; it is not an assumed
        // nonnegative extent. Wider header expressions still have to fit
        // I32 so the mathematical comparison describes the emitted bits; a
        // U32 one is read as the I32 its bits spell (`smt_loop_bound`).
        let loop_var_start_smt = self.smt_loop_bound(start, loop_var_start_smt, &mut condition_requirements);
        let loop_var_end_smt = self.smt_loop_bound(end, loop_var_end_smt, &mut condition_requirements);
        let cond_start_smt = format!(
            "(and (>= {}_{} {}) (< {}_{} {}))",
            loop_var, 0, loop_var_start_smt, loop_var, 0, loop_var_end_smt
        );

        if !self.verify_smt_requirements(&decls_pres, &preconditions_pres, &inv_start_smt,
                                        &condition_requirements, invariant, span) { return; }
        let mut requirements = Vec::new();
        let mut versions_pres = versions_init.clone();
        let mut body_assertions = Vec::new();
        // Encode only the statements that can affect the invariant. On an
        // ordinary loop this changes nothing; on a generated one it is the
        // difference between a query z3 answers and one it never returns
        // from. `None` means the analysis met something it did not fully
        // understand, and the whole body is encoded as before.
        if let Err(why) =
            self.trace_loop_body(&body.stmts, invariant, loop_var, &mut versions_pres, &mut decls_pres, &mut body_assertions, &mut requirements)
        {
            return self.smt_unmodellable(span.line, invariant, &why);
        }

        let current_loop_var_ver = versions_pres.get(loop_var).cloned().unwrap_or(0);
        let next_loop_var_ver = current_loop_var_ver + 1;
        decls_pres.push(format!("(declare-const {}_{} Int)", loop_var, next_loop_var_ver));

        let step_smt = if let Some(st) = step {
            match self.expr_to_smt(st, &versions_pres, &mut requirements) {
                Ok(v) => v,
                Err(why) => return self.smt_unmodellable(span.line, invariant, &why),
            }
        } else {
            "1".to_string()
        };
        // The inferred lower bound i >= start is valid only for ascending
        // loops. A negative dynamic step invalidates that induction premise.
        requirements.push(format!("(> {step_smt} 0)"));
        requirements.push(Self::smt_in_range(&step_smt, SmtInt::I32));
        requirements.push(Self::smt_in_range(&format!("(+ {loop_var}_{current_loop_var_ver} {step_smt})"), SmtInt::I32));
        // Body writes to the induction variable must preserve the lower
        // bound used by the next iteration's proof, too.
        requirements.push(format!("(>= {loop_var}_{next_loop_var_ver} {loop_var_start_smt})"));
        versions_pres.insert(loop_var.to_string(), next_loop_var_ver);
        body_assertions.push(format!(
            "(assert (= {}_{} (+ {}_{} {}))) ; line {}: the step of `{}`",
            loop_var, next_loop_var_ver, loop_var, current_loop_var_ver, step_smt, span.line, loop_var
        ));

        let inv_end_smt = match self.expr_to_smt(invariant, &versions_pres, &mut requirements) {
            Ok(v) => v,
            Err(why) => return self.smt_unmodellable(span.line, invariant, &why),
        };

        let inv_end_smt = Self::smt_all(&requirements, &inv_end_smt);
        decls_pres.sort();
        decls_pres.dedup();

        let query_pres = format!(
            "{}\n{}\n(assert {})\n(assert {})\n{}\n(assert (not {}))\n(check-sat)\n",
            decls_pres.join("\n"),
            preconditions_pres.join("\n"),
            inv_start_smt,
            cond_start_smt,
            body_assertions.join("\n"),
            inv_end_smt
        );

        match self.z3(&query_pres) {
            Ok(result) => {
                if result != "unsat" {
                    self.errors.push(format!(
                        "Line {}: [SMT Safety Verification Failed] Loop invariant preservation check failed. Invariant `{}` is not preserved by the loop body. Z3 returned: {}",
                        span.line, expr_to_string(invariant), result
                    ));
                } else {
                    let mut facts = preconditions_pres.clone();
                    facts.push(format!(
                        "(assert {inv_start_smt}) ; line {}: the invariant, at the start of an iteration",
                        invariant.span().line
                    ));
                    facts.push(format!("(assert {cond_start_smt}) ; line {}: the loop's condition", span.line));
                    facts.extend(body_assertions.iter().cloned());
                    self.queue_proof_use("each iteration", &decls_pres, &facts, &inv_end_smt);
                }
            }
            Err(e) => {
                self.smt_unavailable(span.line, invariant, "preservation", &e);
            }
        }
    }
}

/// A machine integer type as the invariant verifier models it: every value
/// exactly, and every intermediate proved to lie in `min()..=max()`, which is
/// what makes the integer model the machine's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct SmtInt {
    bits: u32,
    signed: bool,
}

impl SmtInt {
    const I32: SmtInt = SmtInt { bits: 32, signed: true };
    const U32: SmtInt = SmtInt { bits: 32, signed: false };

    fn named(name: &str) -> Option<SmtInt> {
        let (bits, signed) = match name.to_ascii_lowercase().as_str() {
            "i8" => (8, true),
            "i16" => (16, true),
            "i32" => (32, true),
            "i64" => (64, true),
            "u8" => (8, false),
            "u16" => (16, false),
            "u32" => (32, false),
            "u64" => (64, false),
            _ => return None,
        };
        Some(SmtInt { bits, signed })
    }

    fn min(self) -> i128 {
        if self.signed { -(1i128 << (self.bits - 1)) } else { 0 }
    }

    fn max(self) -> i128 {
        if self.signed { (1i128 << (self.bits - 1)) - 1 } else { (1i128 << self.bits) - 1 }
    }

    fn name(self) -> String {
        format!("{}{}", if self.signed { "I" } else { "U" }, self.bits)
    }
}

/// Z3 binaries to try, in priority order.
///
/// `Y_Z3_PATH` wins when set, then bare `z3` from `PATH`. The rest exist
/// because it is easy to have a perfectly good solver installed that the
/// compiler cannot see: a `pip install z3-solver` inside a project virtualenv
/// puts one in `venv/bin/z3`, which the old two-entry search missed - this
/// repo had exactly that, while the type checker reported the solver as
/// missing and waved every invariant through.
///
/// Those relative paths resolve against the WORKING directory, so `Y` run
/// from outside the repository - or `liby.so` in a Python process started
/// elsewhere - missed the repository's own `venv/bin/z3` and refused every
/// invariant as unverifiable. The same three layouts are therefore also
/// looked for beside the compiler's own file ([`own_object_path`]), in its
/// directory and up to three parents: the repository root of the deepest
/// layout Cargo writes, `target/<triple>/<profile>/Y`. Only those that exist
/// are listed, after the working-directory ones, so a project's own solver
/// still wins where both exist.
pub fn z3_candidates() -> Vec<String> {
    let mut v = Vec::new();
    if let Ok(p) = std::env::var("Y_Z3_PATH") {
        if !p.is_empty() {
            v.push(p);
        }
    }
    v.push("z3".to_string());
    for p in [
        "venv/bin/z3",
        "./venv/bin/z3",
        ".venv/bin/z3",
        "./.venv/bin/z3",
        "./z3/build/z3",
        "z3/build/z3",
    ] {
        v.push(p.to_string());
    }
    if let Some(object) = own_object_path() {
        for dir in object.ancestors().skip(1).take(4) {
            for rel in ["venv/bin/z3", ".venv/bin/z3", "z3/build/z3"] {
                let cand = dir.join(rel);
                if cand.is_file() {
                    v.push(cand.to_string_lossy().into_owned());
                }
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        v.push(format!("{}/.local/bin/z3", home));
    }
    v
}

/// The file this code was loaded from: the `Y` executable, or `liby.so` when
/// the compiler runs inside another process. There `current_exe()` names the
/// Python interpreter, so on Linux the mapping holding this function is
/// looked up instead. Its path field is the rest of the line after five
/// fields and may contain spaces (this repository's own path does).
///
/// Also how `sentinel` finds `ysu_gpu_probe` beside the compiler.
pub(crate) fn own_object_path() -> Option<std::path::PathBuf> {
    #[cfg(target_os = "linux")]
    {
        let here = own_object_path as fn() -> Option<std::path::PathBuf> as usize;
        if let Ok(maps) = std::fs::read_to_string("/proc/self/maps") {
            for line in maps.lines() {
                let mut rest = line;
                let mut fields = Vec::with_capacity(5);
                for _ in 0..5 {
                    rest = rest.trim_start();
                    let end = rest.find(' ').unwrap_or(rest.len());
                    fields.push(&rest[..end]);
                    rest = &rest[end..];
                }
                let Some((lo, hi)) = fields[0].split_once('-') else { continue };
                let (Ok(lo), Ok(hi)) = (usize::from_str_radix(lo, 16), usize::from_str_radix(hi, 16)) else {
                    continue;
                };
                if (lo..hi).contains(&here) {
                    let path = rest.trim_start();
                    let path = path.strip_suffix(" (deleted)").unwrap_or(path);
                    if path.starts_with('/') {
                        return Some(std::path::PathBuf::from(path));
                    }
                    break;
                }
            }
        }
    }
    std::env::current_exe().ok()
}

/// Declares any `name_version` symbol the query REFERENCES but never declares.
///
/// A loop whose bounds are variables (`for k in ks..e`) puts `ks_0` into the
/// assertions, but `ks` is not one of the tracked variables the declaration
/// pass walks, so z3 got an unknown constant and exited 1 - which the caller
/// then reported as "the SMT solver could not be run". The solver ran fine;
/// it was handed a malformed query. Literal bounds never hit this, which is
/// why every existing test passed.
///
/// Declaring the symbol unconstrained is the sound direction: the invariant
/// must then hold for ANY value it could have taken, exactly as with the
/// havoc used for branches. It can only make an obligation harder to
/// discharge, never easier.
/// Canonical SMT symbol for a GPU index intrinsic, if it is one.
/// Hardware-guaranteed range of a GPU index intrinsic, as a CUDA launch limit.
fn gpu_index_interval(name: &str) -> Option<Interval> {
    let (min, max) = match name {
        "thread_idx_x" | "thread_idx_y" => (0, 1023),
        "thread_idx_z" => (0, 63),
        "block_dim_x" | "block_dim_y" => (1, 1024),
        "block_dim_z" => (1, 64),
        "block_idx_x" => (0, 2_147_483_646),
        "block_idx_y" | "block_idx_z" => (0, 65_534),
        "grid_dim_x" => (1, 2_147_483_647),
        "grid_dim_y" | "grid_dim_z" => (1, 65_535),
        _ => return None,
    };
    Some(Interval { min, max, trust: LAUNCH_LIMITS })
}

fn gpu_index_symbol(name: &str) -> Option<&'static str> {
    Some(match name {
        "thread_idx_x" => "gpuTidX",
        "thread_idx_y" => "gpuTidY",
        "thread_idx_z" => "gpuTidZ",
        "block_idx_x" => "gpuCtaX",
        "block_idx_y" => "gpuCtaY",
        "block_idx_z" => "gpuCtaZ",
        "block_dim_x" => "gpuNtidX",
        "block_dim_y" => "gpuNtidY",
        "block_dim_z" => "gpuNtidZ",
        "grid_dim_x" => "gpuNctaX",
        "grid_dim_y" => "gpuNctaY",
        "grid_dim_z" => "gpuNctaZ",
        _ => return None,
    })
}

/// The hardware guarantee for a GPU index symbol, as an SMT assertion.
///
/// **Only lower bounds.** Every fact asserted here makes a proof obligation
/// easier, which is the direction the design rule in `CLAUDE.md` warns about,
/// so the set is kept to what the hardware actually promises and to the
/// minimum that lets ordinary kernels verify: indices are non-negative, and
/// extents are at least one (a launch with a zero dimension is rejected by the
/// driver, not executed). Upper bounds would also be true but are not needed
/// by anything, and each one is another chance to be wrong in the unsafe
/// direction.
fn gpu_index_bound(sym: &str) -> Option<String> {
    let lower = match sym {
        "gpuTidX" | "gpuTidY" | "gpuTidZ" | "gpuCtaX" | "gpuCtaY" | "gpuCtaZ" => 0,
        "gpuNtidX" | "gpuNtidY" | "gpuNtidZ" | "gpuNctaX" | "gpuNctaY" | "gpuNctaZ" => 1,
        _ => return None,
    };
    Some(format!("(assert (>= {}_0 {}))", sym, lower))
}

/// The order facts are listed in (`queue_proof_use`, `proof_core`): those
/// with no line first, by text, then those of a line, by line.
fn fact_label_key(label: &str) -> (usize, String) {
    let line = label
        .strip_prefix("line ")
        .and_then(|r| r.split_once(':'))
        .and_then(|(n, _)| n.parse::<usize>().ok())
        .unwrap_or(0);
    (line, label.to_string())
}

fn declare_free_symbols(query: &str) -> String {
    let mut declared = std::collections::HashSet::new();
    for line in query.lines() {
        if let Some(rest) = line.trim().strip_prefix("(declare-const ") {
            if let Some(name) = rest.split_whitespace().next() {
                declared.insert(name.to_string());
            }
        }
    }
    let mut missing: Vec<String> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for line in query.lines() {
        if line.trim().starts_with("(declare-const ") {
            continue;
        }
        // A comment is a label for people (`queue_proof_use`), not a term.
        let line = line.split(';').next().unwrap_or("");
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let c = bytes[i] as char;
            if c.is_ascii_alphabetic() || c == '_' {
                let start = i;
                while i < bytes.len() {
                    let d = bytes[i] as char;
                    if d.is_ascii_alphanumeric() || d == '_' {
                        i += 1;
                    } else {
                        break;
                    }
                }
                let tok = &line[start..i];
                // Only `name_<digits>`, the shape the version-mangler emits.
                let versioned = tok
                    .rsplit_once('_')
                    .map_or(false, |(h, t)| !h.is_empty() && !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit()));
                if versioned && !declared.contains(tok) && seen.insert(tok.to_string()) {
                    missing.push(tok.to_string());
                }
            } else {
                i += 1;
            }
        }
    }
    if missing.is_empty() {
        return query.to_string();
    }
    missing.sort();
    let mut out = String::new();
    for m in missing {
        out.push_str(&format!("(declare-const {} Int)\n", m));
        // A GPU index symbol is free, but not arbitrary.
        if let Some(sym) = m.strip_suffix("_0") {
            if let Some(bound) = gpu_index_bound(sym) {
                out.push_str(&bound);
                out.push('\n');
            }
        }
    }
    out.push_str(query);
    out
}

fn run_z3(query: &str) -> Result<String, String> {
    if in_discovery() {
        return Err("not run: the checker is only working out the types of generic calls".to_string());
    }
    let candidates = z3_candidates();
    let mut spawned = None;
    for cand in &candidates {
        let attempt = Command::new(cand)
            .args(&["-smt2", "-in"])
            .env("Z3_GPU_THRESHOLD", "2147483647")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn();
        if let Ok(child) = attempt {
            spawned = Some(child);
            break;
        }
    }
    let mut child = spawned.ok_or_else(|| {
        format!(
            "No Z3 binary could be started. Searched: {}",
            candidates.join(", ")
        )
    })?;

    {
        let stdin = child.stdin.as_mut().ok_or("Failed to open stdin")?;
        let query = declare_free_symbols(query);
        stdin.write_all(query.as_bytes()).map_err(|e| e.to_string())?;
    }

    let output = child.wait_with_output().map_err(|e| e.to_string())?;
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr).to_string();
        let code = output.status.code().map(|c| c.to_string()).unwrap_or_else(|| "signal".to_string());
        return Err(format!("Z3 error (code {}): {}\nQuery:\n{}", code, err, query));
    }

    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn expr_to_string(expr: &Expr) -> String {
    match expr {
        Expr::Ident(name, _) => name.clone(),
        Expr::IntLit(val, _) => val.to_string(),
        Expr::FloatLit(val, ..) => val.to_string(),
        Expr::StringLit(val, _) => format!("\"{}\"", val),
        Expr::CharLit(val, _) => format!("'{}'", val),
        Expr::BoolLit(val, _) => val.to_string(),
        Expr::BinaryOp { left, op, right, .. } => {
            let op_str = match op {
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
            };
            format!("({} {} {})", expr_to_string(left), op_str, expr_to_string(right))
        }
        Expr::UnaryOp { op, operand, .. } => {
            let op_str = match op {
                UnaryOp::Neg => "-",
                UnaryOp::Not => "!",
                UnaryOp::Ref { mutable } => {
                    if *mutable {
                        "&mut "
                    } else {
                        "&"
                    }
                }
                UnaryOp::Deref => "*",
            };
            format!("{}{}", op_str, expr_to_string(operand))
        }
        Expr::Cast { expr, ty, .. } => {
            let t = match ty {
                Type::Primitive(n, _) | Type::Ident(n, _) => n.clone(),
                other => format!("{:?}", other),
            };
            format!("({} as {})", expr_to_string(expr), t)
        }
        _ => format!("{:?}", expr),
    }
}

impl TypeChecker {
    fn types_are_compatible(&self, t1: &SemanticType, t2: &SemanticType) -> bool {
        if t1 == t2 {
            return true;
        }
        // `Unknown` means "this checker could not type it", and the mismatch
        // check exempts it precisely so an untypeable value is not reported as
        // a WRONG one. That exemption has to survive being placed behind a
        // reference. `String_new` returns a non-scalar the intrinsic registry
        // cannot type, so `&s_str` is `&Unknown`; comparing it against a
        // declared `&String` refused `tests/test_struct.ysu`, a correct
        // program. A reference whose inner types are both KNOWN and different
        // is still a mismatch - that is the `let r: &F32 = &x` case with
        // `x: I32` that `Reference` was introduced to catch, and it is what
        // stops this from reverting `Reference` to the old blanket `Unknown`.
        // The MUTABILITY must still match exactly. Relaxing only the inner
        // type is what keeps `let r: &mut I32 = &x;` refused - a shared borrow
        // does not satisfy a `&mut` annotation, and that is the half of this
        // check the parser's dropped `mut` token used to lose entirely.
        if let (
            SemanticType::Reference { inner: a, mutable: am },
            SemanticType::Reference { inner: b, mutable: bm },
        ) = (t1, t2)
        {
            // Integers of different types convert as VALUES (below). Behind a
            // reference there is no value to convert: the callee loads and
            // stores the width it declares, so `set(&mut y)` with `y: I32`
            // and `p: &mut I64` wrote eight bytes over a four-byte variable
            // and changed its neighbour, in strict code. The types must be
            // the same.
            let both_scalar = matches!((&**a, &**b), (SemanticType::Primitive(x), SemanticType::Primitive(y))
                if !x.eq_ignore_ascii_case(y));
            return am == bm
                && (**a == SemanticType::Unknown
                    || **b == SemanticType::Unknown
                    || (!both_scalar && self.types_are_compatible(a, b)));
        }
        let is_int_or_ptr = |t: &SemanticType| {
            if let SemanticType::Primitive(p) = t {
                let p_lower = p.to_lowercase();
                p_lower == "i8" || p_lower == "i16" || p_lower == "i32" || p_lower == "i64" ||
                p_lower == "u8" || p_lower == "u16" || p_lower == "u32" || p_lower == "u64" ||
                p_lower == "ptr"
            } else {
                false
            }
        };
        is_int_or_ptr(t1) && is_int_or_ptr(t2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_type_checker_starts_with_clean_state() {
        let tc = TypeChecker::new();

        assert!(tc.errors.is_empty());
        assert!(!tc.in_unsafe);
    }

    #[test]
    fn test_enum_item_does_not_produce_type_errors() {
        let mut tc = TypeChecker::new();
        let program = Program {
            items: vec![Item::Enum(EnumDecl {
                name: "TestEnum".into(),
                generic_params: vec![],
                variants: vec![],
                span: Span { line: 0, col: 0 },
            })],
        };

        tc.check_program(&program);

        assert!(tc.errors.is_empty());
    }

    #[test]
    fn test_eval_interval_div() {
        let tc = TypeChecker::new();

        // 1. Division by interval containing zero -> None
        let expr_zero = Expr::BinaryOp {
            left: Box::new(Expr::IntLit(10, Span { line: 0, col: 0 })),
            op: BinaryOp::Div,
            right: Box::new(Expr::IntLit(0, Span { line: 0, col: 0 })),
            span: Span { line: 0, col: 0 },
        };
        assert!(tc.eval_interval(&expr_zero).is_none());

        // 2. Division by positive divisor interval
        let expr_pos = Expr::BinaryOp {
            left: Box::new(Expr::IntLit(20, Span { line: 0, col: 0 })),
            op: BinaryOp::Div,
            right: Box::new(Expr::IntLit(4, Span { line: 0, col: 0 })),
            span: Span { line: 0, col: 0 },
        };
        let res = tc.eval_interval(&expr_pos).unwrap();
        assert_eq!(res.min, 5);
        assert_eq!(res.max, 5);
    }

    fn parse_src(src: &str) -> Program {
        let mut lexer = crate::lexer::Lexer::new(src);
        let tokens = lexer.tokenize();
        let mut parser = crate::parser::Parser::new(tokens);
        parser.parse_program().expect("parse should succeed")
    }

    #[test]
    fn test_kernel_level_tile_valid_shape_passes() {
        let program = parse_src(
            "
            @tile(4096, 4096, 4096)
            kernel gemm(A: GlobalMemory<F16>, B: GlobalMemory<F16>, C: GlobalMemory<F32>) {
                let x: I32 = 0;
            }
            ",
        );
        let mut tc = TypeChecker::new();
        tc.check_program(&program);
        assert!(tc.errors.is_empty(), "unexpected errors: {:?}", tc.errors);
    }

    #[test]
    fn test_kernel_level_tile_fused_bias_relu_shape_passes() {
        let program = parse_src(
            "
            @tile(4096, 4096, 4096)
            kernel fused_gemm(A: GlobalMemory<F16>, B: GlobalMemory<F16>, Bias: GlobalMemory<F32>, C: GlobalMemory<F32>) {
                let x: I32 = 0;
            }
            ",
        );
        let mut tc = TypeChecker::new();
        tc.check_program(&program);
        assert!(tc.errors.is_empty(), "unexpected errors: {:?}", tc.errors);
    }

    #[test]
    fn test_kernel_level_tile_swiglu_shape_passes() {
        let program = parse_src(
            "
            @tile(4096, 4096, 4096)
            kernel fused_swiglu(X: GlobalMemory<F16>, Wgate: GlobalMemory<F16>, Wup: GlobalMemory<F16>, Out: GlobalMemory<F32>) {
                let x: I32 = 0;
            }
            ",
        );
        let mut tc = TypeChecker::new();
        tc.check_program(&program);
        assert!(tc.errors.is_empty(), "unexpected errors: {:?}", tc.errors);
    }

    #[test]
    fn test_kernel_level_tile_rejects_wrong_param_shape() {
        let program = parse_src(
            "
            @tile(4096, 4096, 4096)
            kernel bad_gemm(A: GlobalMemory<F16>, B: GlobalMemory<F16>, M: I32) {
                let x: I32 = 0;
            }
            ",
        );
        let mut tc = TypeChecker::new();
        tc.check_program(&program);
        // Assert the SUBSTANCE, not the phrasing. This used to match on
        // "requires 3 parameters", so rewriting the message to list every
        // accepted shape broke a test that had no opinion about shapes -- the
        // diagnostic was still correct and still rejected the program. What
        // the test actually cares about is that the offending parameter is
        // named and that the message tells the user what IS accepted.
        assert!(
            tc.errors.iter().any(|e| e.contains("@tile")
                && e.contains("M (expected")
                && e.contains("GlobalMemory<F16>")),
            "expected a validation error naming the non-GlobalMemory<F16> param \
             and the accepted shapes, got: {:?}",
            tc.errors
        );
    }

    #[test]
    fn test_kernel_level_tile_rejects_missing_k() {
        let program = parse_src(
            "
            @tile(4096, 4096)
            kernel bad_gemm2(A: GlobalMemory<F16>, B: GlobalMemory<F16>, C: GlobalMemory<F32>) {
                let x: I32 = 0;
            }
            ",
        );
        let mut tc = TypeChecker::new();
        tc.check_program(&program);
        assert!(
            tc.errors.iter().any(|e| e.contains("requires K")),
            "expected a missing-K validation error, got: {:?}",
            tc.errors
        );
    }

    /// Every interval `eval_interval` decides for `%`, `&`, `|`, `^`, `<<` and
    /// `>>` holds of every value it covers. Two `I32` variables take every
    /// pair of the small ranges below; wherever an interval is decided, each
    /// pair of operand values gives a result inside it, computed as an `i32`
    /// - two's complement, `%` truncating, `>>` arithmetic, `<<` wrapping -
    /// and a shift past the width or a remainder by zero is never decided.
    #[test]
    fn bitwise_and_remainder_intervals_hold_every_value_they_cover() {
        let mut tc = TypeChecker::new();
        tc.insert_var("a".into(), SemanticType::Primitive("I32".into()));
        tc.insert_var("b".into(), SemanticType::Primitive("I32".into()));
        // `u` has no interval at all: `u & b` is bounded by `b` alone.
        tc.insert_var("u".into(), SemanticType::Primitive("I32".into()));
        let anything: Vec<i32> = (-2000..2000).step_by(37).chain([i32::MIN, i32::MIN + 1, -1, i32::MAX - 1, i32::MAX]).collect();
        let ranges: [(i64, i64); 14] = [
            (-9, -1), (-3, 4), (0, 0), (0, 1), (0, 7), (1, 8), (3, 5),
            (5, 13), (0, 31), (2, 33), (16, 40), (-1, 0), (0, 255), (100, 300),
        ];
        let span = || Span { line: 0, col: 0 };
        let ops = [BinaryOp::Mod, BinaryOp::BitAnd, BinaryOp::BitOr, BinaryOp::BitXor, BinaryOp::Shl, BinaryOp::Shr];
        let mut decided = std::collections::HashMap::new();
        for &(alo, ahi) in &ranges {
            for &(blo, bhi) in &ranges {
                tc.update_interval("a", Some(Interval { min: alo, max: ahi, trust: 0 }));
                tc.update_interval("b", Some(Interval { min: blo, max: bhi, trust: 0 }));
                for op in &ops {
                    let e = Expr::BinaryOp {
                        left: Box::new(Expr::Ident("a".into(), span())),
                        op: op.clone(),
                        right: Box::new(Expr::Ident("b".into(), span())),
                        span: span(),
                    };
                    let Some(iv) = tc.eval_interval(&e) else { continue };
                    *decided.entry(format!("{:?}", op)).or_insert(0) += 1;
                    for x in alo..=ahi {
                        for y in blo..=bhi {
                            let (x, y) = (x as i32, y as i32);
                            let v = match op {
                                BinaryOp::Mod => x.checked_rem(y)
                                    .unwrap_or_else(|| panic!("{x} % {y} faults, and [{alo}, {ahi}] % [{blo}, {bhi}] was decided")),
                                BinaryOp::BitAnd => x & y,
                                BinaryOp::BitOr => x | y,
                                BinaryOp::BitXor => x ^ y,
                                BinaryOp::Shl | BinaryOp::Shr => {
                                    assert!((0..32).contains(&y), "a shift by {y} was decided ([{blo}, {bhi}])");
                                    if *op == BinaryOp::Shl { x.wrapping_shl(y as u32) } else { x >> y }
                                }
                                _ => unreachable!(),
                            } as i64;
                            assert!(
                                iv.min <= v && v <= iv.max,
                                "{x} {op:?} {y} = {v}, outside [{}, {}] decided for [{alo}, {ahi}] and [{blo}, {bhi}]",
                                iv.min, iv.max
                            );
                        }
                    }
                }
            }
        }
        // `u & b` and `b & u`, for every non-negative range of `b`.
        let mut masked = 0;
        for &(blo, bhi) in &ranges {
            tc.update_interval("b", Some(Interval { min: blo, max: bhi, trust: 0 }));
            for (l, r) in [("u", "b"), ("b", "u")] {
                let e = Expr::BinaryOp {
                    left: Box::new(Expr::Ident(l.into(), span())),
                    op: BinaryOp::BitAnd,
                    right: Box::new(Expr::Ident(r.into(), span())),
                    span: span(),
                };
                let decided = tc.eval_interval(&e);
                assert_eq!(decided.is_some(), blo >= 0, "{l} & {r} with b in [{blo}, {bhi}]: decided {decided:?}");
                let Some(iv) = decided else { continue };
                masked += 1;
                for &x in &anything {
                    for y in blo..=bhi {
                        let v = (x & y as i32) as i64;
                        assert!(iv.min <= v && v <= iv.max, "{x} & {y} = {v}, outside [{}, {}]", iv.min, iv.max);
                    }
                }
            }
        }
        assert!(masked >= 10, "the non-constant mask was decided only {masked} times");
        // Each rule is reached, or this checked nothing.
        for op in ["Mod", "BitAnd", "BitOr", "BitXor", "Shl", "Shr"] {
            assert!(decided.get(op).copied().unwrap_or(0) >= 10, "{op} decided only {:?} times", decided.get(op));
        }
    }
}
