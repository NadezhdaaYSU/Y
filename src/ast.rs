// ============================================================
//  Y  —  Abstract Syntax Tree (AST)
//  ast.rs
//
//  Defines the hierarchical structures for Y source
//  code, mapping directly from the hardware-sentient spec.
//  The architecture target is deeply integrated but dynamic
//  to support Ada Lovelace, Hopper, and CPU fallbacks.
// ============================================================


/// Represents a source code location.
#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub line: usize,
    pub col: usize,
}

/// A parsed Y Program.
#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    pub items: Vec<Item>,
}

/// A top-level construct in Y (currently mostly Kernels).
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    Kernel(KernelDecl),
    Func(FuncDecl),
    Struct(StructDecl),
    Enum(EnumDecl),
    Import(ImportDecl),
    StaticAssert(StaticAssertDecl),
    Impl(ImplBlock),
    Const(ConstDecl),
    Module(ModuleDecl),
    Prove(ProveDecl),
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConstDecl {
    pub name: String,
    pub ty: Type,
    pub value: Expr,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FuncDecl {
    pub name: String,
    /// `fn name<T, U>(...)`: the type parameters, empty for a plain function.
    /// `crate::generics` replaces a generic function by one copy per list of
    /// types it is called with before any check or backend sees it.
    pub generic_params: Vec<GenericParam>,
    /// For a copy `crate::generics` made, the generic function and types it
    /// is the copy for, as written (`neg<P>`), which the checker's messages
    /// about its body name. `None` for a function the program declares.
    pub copy_of: Option<String>,
    pub is_safe: bool,
    pub is_zk_safe: bool,
    pub is_zk_allow_unconstrained: bool,
    pub is_ptx_emit: bool,
    pub is_ghost: bool,
    pub is_hdl_emit: bool,
    pub params: Vec<Param>,
    pub ret_ty: Option<Type>,
    pub body: Block,
    pub tile: Option<TileAttr>,
    /// `@error_bound(abs = E, rel = R)`: a bound on the rounding error,
    /// proved for each backend's code (`crate::error_bound`).
    pub error_bound: Option<ErrorBoundAttr>,
    /// `@reproducible`: the function's result is the same bits on every
    /// backend, GPU and run, or the program is refused
    /// (`crate::reproducible`). The attribute's position.
    pub reproducible: Option<Span>,
    pub span: Span,
}

/// `@error_bound(abs = E, rel = R)` on a function (either or both).
#[derive(Debug, Clone, PartialEq)]
pub struct ErrorBoundAttr {
    /// `E` as a plain decimal (`1e-15` is `0.000000000000001`).
    pub abs: Option<String>,
    /// `R` as a plain decimal.
    pub rel: Option<String>,
    /// Each float literal of the function (its parameters' `@bounds` and its
    /// body) as written, by line and column: the error analysis takes a
    /// literal's value from its decimal, which `Expr::FloatLit` does not keep.
    pub literals: Vec<(usize, usize, String)>,
    /// The `@bounds` of each F32 or F64 parameter, by name. The parser keeps
    /// them here, not in `Param::bounds`, which holds integer facts only.
    pub bounds: Vec<(String, BoundsAttr)>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StructDecl {
    pub name: String,
    pub generic_params: Vec<GenericParam>,
    pub fields: Vec<Field>,
    pub span: Span,
}

/// A generic parameter in a struct/type declaration, e.g., `T` or `SIZE`.
#[derive(Debug, Clone, PartialEq)]
pub struct GenericParam {
    pub name: String,
    pub span: Span,
}

/// Attribute applied to a struct field (e.g., `@gpu_uncached`, `@atomic`, `@align(...)`).
#[derive(Debug, Clone, PartialEq)]
pub enum FieldAttrKind {
    GpuUncached,
    Atomic(Option<String>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct FieldAttr {
    pub kind: FieldAttrKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    pub attrs: Vec<FieldAttr>,
    pub name: String,
    pub ty: Type,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EnumDecl {
    pub name: String,
    pub generic_params: Vec<GenericParam>,
    pub variants: Vec<EnumVariant>,
    pub span: Span,
}

/// A single variant in an enum, optionally carrying data.
/// e.g., `Eof` or `IntLit(i64)` or `Named { line: u32, col: u32 }`
#[derive(Debug, Clone, PartialEq)]
pub struct EnumVariant {
    pub name: String,
    pub fields: Option<Vec<Type>>, // None = unit, Some = tuple variant
    pub span: Span,
}

/// `impl TypeName { fn methods... }`
#[derive(Debug, Clone, PartialEq)]
pub struct ImplBlock {
    pub target_type: String,
    pub generic_params: Vec<GenericParam>,
    pub methods: Vec<FuncDecl>,
    pub span: Span,
}

/// `import std.mmu;`
#[derive(Debug, Clone, PartialEq)]
pub struct ImportDecl {
    pub path: Vec<String>,
    pub span: Span,
}

/// `prove NAME: forall x in [a, b], ... { let t = e; ...; lhs REL rhs }`: a
/// statement about every point of a box, proved when the program is compiled
/// (`crate::prove`). Its expressions have their own small form, which keeps
/// each literal's digits as written.
#[derive(Debug, Clone, PartialEq)]
pub struct ProveDecl {
    pub name: String,
    /// Each variable, with its domain's low and high end as written (`-1`,
    /// `0.25`).
    pub vars: Vec<(String, String, String)>,
    pub lets: Vec<(String, ProveExpr)>,
    pub lhs: ProveExpr,
    pub rel: ProveRel,
    pub rhs: ProveExpr,
    pub span: Span,
    /// The line of its closing `}`.
    pub end_line: usize,
}

/// A prove block's relation: `lhs - rhs` above 0, at least 0, below 0, at
/// most 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProveRel {
    Gt,
    Ge,
    Lt,
    Le,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ProveExpr {
    Name(String, Span),
    /// A literal's digits as written (`2`, `0.1`); a sign is a `Neg`.
    Num(String, Span),
    Neg(Box<ProveExpr>),
    /// `+`, `-`, `*` or `/`.
    Bin(char, Box<ProveExpr>, Box<ProveExpr>),
    /// A call by name; `crate::prove` checks the name and the arguments.
    Call(String, Vec<ProveExpr>, Span),
}

/// `@static_assert(condition, "message");`
#[derive(Debug, Clone, PartialEq)]
pub struct StaticAssertDecl {
    pub condition: Expr,
    pub message: String,
    pub span: Span,
}

/// `@require(condition)` to specify hardware requirements.
#[derive(Debug, Clone, PartialEq)]
pub struct RequireAttr {
    pub condition: Expr,
    pub span: Span,
}

/// Defines a Kernel, e.g. `kernel matmul(A: GlobalMemory<F16>...) { ... }`
#[derive(Debug, Clone, PartialEq)]
pub struct KernelDecl {
    pub requires: Vec<RequireAttr>,
    pub name: String,
    pub params: Vec<Param>,
    pub body: Block,
    /// `@tile(M, N, K)` at kernel scope (as opposed to the loop-scoped use of
    /// the same attribute, see `Stmt::For::tile`): declares this kernel as a
    /// GEMM specialized for the exact compile-time problem dimensions M, N, K
    /// (`block_m`/`block_n`/`block_k` hold those, not CTA tile sizes - the
    /// field is shared with the loop-level meaning to keep the grammar/AST
    /// surface minimal). Requires exactly 3 params in declaration order:
    /// A, B as `GlobalMemory<F16>` (Tensor Core operands) and C as
    /// `GlobalMemory<F32>` (accumulator/output, matching wmma's f16-in/
    /// f32-out contract); see `ptx_emitter::PtxEmitter::emit_kernel` for the
    /// dispatch and validation that consumes this.
    pub tile: Option<TileAttr>,
    /// `@launch_bounds(max_threads[, min_blocks])` before `kernel`: the PTX
    /// `.maxntid max_threads, 1, 1` (and `.minnctapersm min_blocks`), which
    /// `ptxas` sizes the kernel's registers to, in place of the backend's own
    /// `.maxnreg`. See `ptx_emitter::launch_limits_for_sm`.
    pub launch_bounds: Option<LaunchBoundsAttr>,
    /// `@reproducible`: each element the kernel writes is the same bits on
    /// every GPU, launch shape and run, or the program is refused
    /// (`crate::reproducible`). The attribute's position.
    pub reproducible: Option<Span>,
    pub span: Span,
}

/// `@launch_bounds(max_threads[, min_blocks])`: the kernel is launched with at
/// most `max_threads` threads a block (a larger launch is refused by the
/// driver), and `min_blocks` blocks of that size must fit an SM at once.
#[derive(Debug, Clone, PartialEq)]
pub struct LaunchBoundsAttr {
    pub max_threads: u32,
    pub min_blocks: Option<u32>,
    pub span: Span,
}

/// A parameter in a kernel definition.
#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    pub name: String,
    pub ty: Type,
    pub span: Span,
    /// `@bounds(lo, hi)` on an integer parameter: every call passes a value
    /// in the range (proved at the call, or checked on entry).
    pub bounds: Option<BoundsAttr>,
    /// `@min_len` / `@elems` on a vector parameter.
    pub vec_facts: Option<VecFactsAttr>,
}

/// A block of statements enclosed in `{ ... }`
#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub span: Span,
}

// ── Statements ──────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    /// `let x: T = expr;`
    Let {
        name: String,
        ty: Option<Type>,
        init: Option<Expr>,
        cache_policy: Option<CachePolicyAttr>,
        zero_drift: Option<ZeroDriftAttr>,
        bounds: Option<BoundsAttr>,
        vec_facts: Option<VecFactsAttr>,
        span: Span,
    },
    /// `type ATile = SmemLayout<...>;`
    TypeAlias { name: String, ty: Type, span: Span },
    /// `for k in 0..K step 16 { ... }`
    For {
        loop_var: String,
        start: Expr,
        end: Expr,
        step: Option<Expr>,
        body: Block,
        invariant: Option<Box<Expr>>,
        is_uniform_branch: bool,
        tile: Option<TileAttr>,
        prefetch_stride: Option<PrefetchStrideAttr>,
        span: Span,
    },
    /// `acc = expr;`
    Assign {
        target: Expr,
        value: Expr,
        span: Span,
    },
    /// A standalone expression evaluated for side effects (e.g., `pipe.wait(tx);`)
    Expr(Expr),
    /// `return expr;`
    Return(Option<Expr>, Span),
    /// `chisel { ... }` — privileged hardware-access block
    Chisel(Block, Span),
    /// `if condition { ... } else { ... }`
    If {
        condition: Box<Expr>,
        then_block: Block,
        else_block: Option<Block>,
        is_uniform_branch: bool,
        span: Span,
    },
    /// `while condition { ... }`
    While {
        condition: Box<Expr>,
        body: Block,
        invariant: Option<Box<Expr>>,
        max_iterations: Option<usize>,
        is_uniform_branch: bool,
        span: Span,
    },
    /// `break;`
    Break {
        span: Span,
    },
    /// `match scrutinee { pattern => body, ... }`
    Match {
        scrutinee: Box<Expr>,
        arms: Vec<MatchArm>,
        span: Span,
    },
    /// `target += value;` (and -=, *=, /=)
    CompoundAssign {
        target: Expr,
        op: BinaryOp,
        value: Expr,
        span: Span,
    },
    /// `@safe { ... }` — strict verification block
    SafeBlock(Block, Span),
    /// `@ghost { ... }` — speculative execution block
    GhostBlock(Block, Span),
    /// `@clock_domain(clock_expr) { ... }` — HDL clock domain scope
    ClockDomainBlock {
        clock: Box<Expr>,
        body: Block,
        span: Span,
    },
    /// `compile_time::assert!(condition, "message");` — zero-cost verification proof
    CompileTimeAssert {
        condition: Box<Expr>,
        message: Option<String>,
        span: Span,
    },
    /// `@hint { ... }` — unconstrained witness computation block
    HintBlock {
        outputs: Vec<String>,
        body: Block,
        span: Span,
    },
}

impl Stmt {
    pub fn span(&self) -> Span {
        match self {
            Stmt::Let { span, .. } => span.clone(),
            Stmt::TypeAlias { span, .. } => span.clone(),
            Stmt::For { span, .. } => span.clone(),
            Stmt::Assign { span, .. } => span.clone(),
            Stmt::Expr(e) => e.span(),
            Stmt::Return(_, s) => s.clone(),
            Stmt::Chisel(_, s) => s.clone(),
            Stmt::If { span, .. } => span.clone(),
            Stmt::While { span, .. } => span.clone(),
            Stmt::Break { span } => span.clone(),
            Stmt::Match { span, .. } => span.clone(),
            Stmt::CompoundAssign { span, .. } => span.clone(),
            Stmt::SafeBlock(_, s) => s.clone(),
            Stmt::GhostBlock(_, s) => s.clone(),
            Stmt::ClockDomainBlock { span, .. } => span.clone(),
            Stmt::CompileTimeAssert { span, .. } => span.clone(),
            Stmt::HintBlock { span, .. } => span.clone(),
        }
    }
}

/// A single arm of a match expression: `pattern => body`
#[derive(Debug, Clone, PartialEq)]
pub struct MatchArm {
    pub pattern: MatchPattern,
    pub body: Expr,
    pub span: Span,
}

/// Pattern for match arms (simplified for bootstrap)
#[derive(Debug, Clone, PartialEq)]
pub enum MatchPattern {
    /// `Ident` — matches an enum variant or binds a variable
    Ident(String, Span),
    /// `SomeEnum::Variant(binding)` — destructuring
    EnumVariant {
        path: String,
        variant: String,
        bindings: Vec<String>,
        span: Span,
    },
    /// `42` or `"hello"` — literal match
    Literal(Expr),
    /// `_` — wildcard
    Wildcard(Span),
}

// ── Expressions ─────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Ident(String, Span),
    IntLit(i64, Span),
    /// A decimal literal (`digits.digits`): the nearest F64, its place, and
    /// how the decimal as written compares with that F64 (`Less`: the
    /// decimal is below it). An `Interval` rounds a literal outward from the
    /// decimal, not from the F64, so `0.1` there holds the real 0.1
    /// (`crate::interval::literal_bounds`). `None` if it is not known.
    FloatLit(f64, Span, Option<std::cmp::Ordering>),
    StringLit(String, Span),
    CharLit(char, Span),
    /// `expr1(expr2, ...)` or `cp_async(...)`
    Call {
        func: Box<Expr>,
        args: Vec<Expr>,
        span: Span,
    },
    /// `SharedMemory::alloc<ATile>()`
    GenericCall {
        func: Box<Expr>,
        generic_args: Vec<Type>,
        args: Vec<Expr>,
        span: Span,
    },
    /// `A[k]`
    Index {
        base: Box<Expr>,
        index: Box<Expr>,
        span: Span,
    },
    /// `pipe.wait`
    MemberAccess {
        base: Box<Expr>,
        member: String,
        span: Span,
    },
    /// `Namespace::Function`
    Path {
        namespace: String,
        member: String,
        span: Span,
    },
    /// `true` / `false`
    BoolLit(bool, Span),
    /// `a + b`, `x == y`, `a && b`
    BinaryOp {
        left: Box<Expr>,
        op: BinaryOp,
        right: Box<Expr>,
        span: Span,
    },
    /// `-x`, `!flag`
    UnaryOp {
        op: UnaryOp,
        operand: Box<Expr>,
        span: Span,
    },
    /// Block expression `{ stmts; final_expr }`
    BlockExpr(Block, Span),
    /// `self`
    SelfLit(Span),
    /// Struct instantiation: `Token { kind: Eof, line: 1 }`
    StructLit {
        name: String,
        fields: Vec<(String, Box<Expr>)>,
        span: Span,
    },
    /// Zero-initialization: `{}`
    ZeroInit(Span),
    /// A numeric conversion, `expr as F64`. Integer to float rounds to
    /// nearest, ties to even; float to integer truncates toward zero,
    /// saturates at the target's range and takes NaN to 0; F64 to F32 rounds
    /// to nearest even; integer to integer truncates or extends as a typed
    /// `let` does. Other operand or target types are refused.
    Cast {
        expr: Box<Expr>,
        ty: Type,
        span: Span,
    },
}

impl Expr {
    pub fn span(&self) -> Span {
        match self {
            Expr::ZeroInit(s) => s.clone(),
            Expr::Ident(_, s) => s.clone(),
            Expr::IntLit(_, s) => s.clone(),
            Expr::FloatLit(_, s, _) => s.clone(),
            Expr::StringLit(_, s) => s.clone(),
            Expr::CharLit(_, s) => s.clone(),
            Expr::BoolLit(_, s) => s.clone(),
            Expr::SelfLit(s) => s.clone(),
            Expr::Call { span, .. } => span.clone(),
            Expr::GenericCall { span, .. } => span.clone(),
            Expr::Index { span, .. } => span.clone(),
            Expr::MemberAccess { span, .. } => span.clone(),
            Expr::Path { span, .. } => span.clone(),
            Expr::BinaryOp { span, .. } => span.clone(),
            Expr::UnaryOp { span, .. } => span.clone(),
            Expr::BlockExpr(_, s) => s.clone(),
            Expr::StructLit { span, .. } => span.clone(),
            Expr::Cast { span, .. } => span.clone(),
        }
    }
}

// ── Types ───────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
pub enum Type {
    /// Primitive types (F16, F32, I32, u32)
    Primitive(String, Span),
    /// Unresolved generic base types `GlobalMemory<F16>`, `SmemLayout<...>`
    Generic {
        base: String,
        args: Vec<GenericArg>,
        span: Span,
    },
    /// Single token type identifiers
    Ident(String, Span),
    /// Array type `[T; SIZE]`
    Array {
        element: Box<Type>,
        size: Box<Expr>,
        span: Span,
    },
    /// Reference type: `&T` or `&mut T`
    Reference {
        mutable: bool,
        inner: Box<Type>,
        span: Span,
    },
    /// Block-Level Tensor Tile type `BlockTile<T, Size>`
    BlockTile {
        element: Box<Type>,
        size: Box<Expr>,
        span: Span,
    },
    /// A function as a value: `fn(I32, I64) -> I32` (`ret` is `None` for no
    /// result). Manual §4.7.
    Func {
        params: Vec<Type>,
        ret: Option<Box<Type>>,
        span: Span,
    },
}

// ── Operators ─────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
pub enum BinaryOp {
    Add,    // +
    Sub,    // -
    Mul,    // *
    Div,    // /
    Mod,    // %
    Eq,     // ==
    NotEq,  // !=
    Lt,     // <
    Gt,     // >
    Le,     // <=
    Ge,     // >=
    And,    // &&
    Or,     // ||
    BitAnd, // &
    BitOr,  // |
    BitXor, // ^
    Shl,    // <<
    Shr,    // >>
}

#[derive(Debug, Clone, PartialEq)]
pub enum UnaryOp {
    Neg,   // -
    Not,   // !
    /// `&expr` / `&mut expr`.
    ///
    /// `mutable` used to not exist: the parser matched the `mut` token into a
    /// binding named `_mutable` and dropped it, so `&mut x` and `&x` were the
    /// same node. `cpu_emitter` then emitted `(&x)` for both and rustc
    /// rejected the call whenever the callee wanted `&mut i32`, and
    /// `type_checker` typed every `&mut x` as an immutable `&x`.
    Ref { mutable: bool }, // & / &mut
    Deref,                 // *
}

/// Generic arguments can be Types (`F16`), Values (`3`), or Named (`rows=16`)
#[derive(Debug, Clone, PartialEq)]
pub enum GenericArg {
    Type(Type),
    Value(Expr),
    Named { name: String, val: Expr },
}

// ── Attributes ──────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
pub struct CachePolicyAttr {
    pub policy: String, // "L2_PERSIST"
    pub reuse_count: Option<i64>,
    pub span: Span,
}

/// `@ZeroDrift` — guarantees zero numerical drift for the annotated binding.
/// The compiler validates against the HW profile and emits a performance
/// advisory when the drift-free path is slower than the fast default.
#[derive(Debug, Clone, PartialEq)]
pub struct ZeroDriftAttr {
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BoundsAttr {
    pub min: Box<Expr>,
    pub max: Box<Expr>,
    pub span: Span,
}

/// `@min_len(e)` and `@elems(lo, hi)` on a typed vector's `let` or
/// parameter: its length is always at least `e`, and every element lies in
/// `[lo, hi]`. `type_checker` enforces both (a vector that carries them is
/// never copied, a `@min_len` one never shrinks, and each element written is
/// proved in range or checked when it runs) and uses them to prove indexes.
#[derive(Debug, Clone, PartialEq)]
pub struct VecFactsAttr {
    pub min_len: Option<Box<Expr>>,
    pub elems: Option<(Box<Expr>, Box<Expr>)>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TileAttr {
    pub block_m: Box<Expr>,
    pub block_n: Box<Expr>,
    pub block_k: Option<Box<Expr>>,
    pub span: Span,
}

/// `@prefetch_stride(N)` — solver-guided cache warming for loop iterators.
/// If stride is None, the compiler auto-deduces it from the loop's index math.
#[derive(Debug, Clone, PartialEq)]
pub struct PrefetchStrideAttr {
    pub stride: Option<Box<Expr>>,
    pub span: Span,
}

/// `@clock_domain(clock_expr)` — defines the physical clock context for HDL synthesis.
#[derive(Debug, Clone, PartialEq)]
pub struct ClockDomainAttr {
    pub clock: Box<Expr>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Copy, Eq)]
pub enum ScalarFieldEnum {
    Bn254,
    Bls12_381,
    Pallas,
    Vesta,
}

#[derive(Debug, Clone, PartialEq, Copy, Eq)]
pub enum ProofSchemeEnum {
    R1cs,
    Plonkish,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ZkTargetAttr {
    pub field: ScalarFieldEnum,
    pub scheme: ProofSchemeEnum,
    pub opt_level: u32,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModuleDecl {
    pub name: String,
    pub is_zk_safe: bool,
    pub is_zk_allow_unconstrained: bool,
    pub zk_target: Option<ZkTargetAttr>,
    pub items: Vec<Item>,
    pub span: Span,
}


// ── Whole-program queries ───────────────────────────────────

/// Calls `f` on every statement in `program`: kernel, function and method
/// bodies, nested modules, and every block a statement or an expression holds.
///
/// Exhaustive over `Item`, `Stmt` and `Expr` with no `_ =>` arm, so a variant
/// added later is a compile error here rather than a place a statement can hide
/// from every query built on this walk. Types are not walked: the expressions a
/// type holds are compile-time sizes and generic arguments, and no statement
/// can occur in one.
pub fn for_each_stmt(program: &Program, f: &mut dyn FnMut(&Stmt)) {
    for item in &program.items {
        walk_item(item, f);
    }
}

fn walk_item(item: &Item, f: &mut dyn FnMut(&Stmt)) {
    match item {
        Item::Kernel(k) => walk_block(&k.body, f),
        Item::Func(func) => walk_block(&func.body, f),
        Item::Impl(imp) => {
            for method in &imp.methods {
                walk_block(&method.body, f);
            }
        }
        Item::Module(m) => {
            for inner in &m.items {
                walk_item(inner, f);
            }
        }
        Item::Const(c) => walk_expr(&c.value, f),
        Item::StaticAssert(s) => walk_expr(&s.condition, f),
        Item::Struct(s) => {
            for field in &s.fields {
                for attr in &field.attrs {
                    match &attr.kind {
                        FieldAttrKind::GpuUncached | FieldAttrKind::Atomic(_) => {}
                    }
                }
            }
        }
        Item::Enum(_) | Item::Import(_) | Item::Prove(_) => {}
    }
}

/// The last line a statement of `block` starts on, at any depth, or the
/// block's own line when it is empty. The closing brace's line is not
/// recorded; nothing after the last statement becomes code.
pub fn last_line(block: &Block) -> usize {
    let mut last = block.span.line;
    walk_block(block, &mut |s: &Stmt| last = last.max(s.span().line));
    last
}

/// Every statement of `stmts` and every statement nested in them, as
/// `for_each_stmt` walks a program.
pub fn for_each_stmt_in(stmts: &[Stmt], f: &mut dyn FnMut(&Stmt)) {
    for stmt in stmts {
        walk_stmt(stmt, f);
    }
}

fn walk_block(block: &Block, f: &mut dyn FnMut(&Stmt)) {
    for stmt in &block.stmts {
        walk_stmt(stmt, f);
    }
}

fn walk_stmt(stmt: &Stmt, f: &mut dyn FnMut(&Stmt)) {
    f(stmt);
    match stmt {
        Stmt::Let { init, bounds, .. } => {
            if let Some(e) = init {
                walk_expr(e, f);
            }
            if let Some(b) = bounds {
                walk_expr(&b.min, f);
                walk_expr(&b.max, f);
            }
        }
        Stmt::For { start, end, step, body, invariant, tile, prefetch_stride, .. } => {
            walk_expr(start, f);
            walk_expr(end, f);
            if let Some(s) = step {
                walk_expr(s, f);
            }
            if let Some(inv) = invariant {
                walk_expr(inv, f);
            }
            if let Some(t) = tile {
                walk_expr(&t.block_m, f);
                walk_expr(&t.block_n, f);
                if let Some(k) = &t.block_k {
                    walk_expr(k, f);
                }
            }
            if let Some(pf) = prefetch_stride {
                if let Some(s) = &pf.stride {
                    walk_expr(s, f);
                }
            }
            walk_block(body, f);
        }
        Stmt::Assign { target, value, .. } | Stmt::CompoundAssign { target, value, .. } => {
            walk_expr(target, f);
            walk_expr(value, f);
        }
        Stmt::Expr(e) => walk_expr(e, f),
        Stmt::Return(e, _) => {
            if let Some(e) = e {
                walk_expr(e, f);
            }
        }
        Stmt::Chisel(block, _) | Stmt::SafeBlock(block, _) | Stmt::GhostBlock(block, _) => {
            walk_block(block, f)
        }
        Stmt::If { condition, then_block, else_block, .. } => {
            walk_expr(condition, f);
            walk_block(then_block, f);
            if let Some(b) = else_block {
                walk_block(b, f);
            }
        }
        Stmt::While { condition, body, invariant, .. } => {
            walk_expr(condition, f);
            if let Some(inv) = invariant {
                walk_expr(inv, f);
            }
            walk_block(body, f);
        }
        Stmt::Match { scrutinee, arms, .. } => {
            walk_expr(scrutinee, f);
            for arm in arms {
                match &arm.pattern {
                    MatchPattern::Literal(e) => walk_expr(e, f),
                    MatchPattern::Ident(..)
                    | MatchPattern::EnumVariant { .. }
                    | MatchPattern::Wildcard(_) => {}
                }
                walk_expr(&arm.body, f);
            }
        }
        Stmt::ClockDomainBlock { clock, body, .. } => {
            walk_expr(clock, f);
            walk_block(body, f);
        }
        Stmt::CompileTimeAssert { condition, .. } => walk_expr(condition, f),
        Stmt::HintBlock { body, .. } => walk_block(body, f),
        Stmt::TypeAlias { .. } | Stmt::Break { .. } => {}
    }
}

fn walk_expr(expr: &Expr, f: &mut dyn FnMut(&Stmt)) {
    match expr {
        Expr::Ident(..)
        | Expr::IntLit(..)
        | Expr::FloatLit(..)
        | Expr::StringLit(..)
        | Expr::CharLit(..)
        | Expr::Path { .. }
        | Expr::BoolLit(..)
        | Expr::SelfLit(_)
        | Expr::ZeroInit(_) => {}
        Expr::Call { func, args, .. } | Expr::GenericCall { func, args, .. } => {
            walk_expr(func, f);
            for a in args {
                walk_expr(a, f);
            }
        }
        Expr::Index { base, index, .. } => {
            walk_expr(base, f);
            walk_expr(index, f);
        }
        Expr::MemberAccess { base, .. } => walk_expr(base, f),
        Expr::BinaryOp { left, right, .. } => {
            walk_expr(left, f);
            walk_expr(right, f);
        }
        Expr::UnaryOp { operand, .. } => walk_expr(operand, f),
        Expr::Cast { expr, .. } => walk_expr(expr, f),
        Expr::BlockExpr(block, _) => walk_block(block, f),
        Expr::StructLit { fields, .. } => {
            for (_, e) in fields {
                walk_expr(e, f);
            }
        }
    }
}

/// A `let` that carries `@cache_policy`: the binding, the policy, and the line
/// of the directive.
#[derive(Debug, Clone, PartialEq)]
pub struct CachePolicySite {
    pub binding: String,
    pub policy: String,
    pub line: usize,
}

/// Every `@cache_policy` in `program`.
///
/// Only the PTX backend lowers the directive: each policy is an NVIDIA L2
/// eviction priority or a streaming load (§9.2 of the language reference). Every
/// other backend refuses a program that carries one, through this one query, so
/// no backend can disagree with another about WHERE a policy can occur.
pub fn cache_policy_sites(program: &Program) -> Vec<CachePolicySite> {
    let mut sites = Vec::new();
    for_each_stmt(program, &mut |stmt| {
        if let Stmt::Let { name, cache_policy: Some(cp), .. } = stmt {
            sites.push(CachePolicySite {
                binding: name.clone(),
                policy: cp.policy.clone(),
                line: cp.span.line,
            });
        }
    });
    sites
}

/// A parameter that carries `@bounds`, `@min_len` or `@elems`: a range every
/// call must pass, which the LLVM backend proves or checks (at the call or on
/// entry) and the type checker's proofs rest on.
#[derive(Debug, Clone, PartialEq)]
pub struct ParamFactSite {
    pub function: String,
    pub param: String,
    pub fact: &'static str,
    pub line: usize,
}

/// Every parameter fact in `program`, in functions, methods, kernels and
/// modules.
pub fn param_fact_sites(program: &Program) -> Vec<ParamFactSite> {
    fn params(function: &str, ps: &[Param], sites: &mut Vec<ParamFactSite>) {
        for p in ps {
            let facts = [
                ("@bounds", p.bounds.is_some()),
                ("@min_len", p.vec_facts.as_ref().is_some_and(|v| v.min_len.is_some())),
                ("@elems", p.vec_facts.as_ref().is_some_and(|v| v.elems.is_some())),
            ];
            for (fact, present) in facts {
                if present {
                    sites.push(ParamFactSite { function: function.to_string(), param: p.name.clone(), fact, line: p.span.line });
                }
            }
        }
    }
    fn items(its: &[Item], sites: &mut Vec<ParamFactSite>) {
        for item in its {
            match item {
                Item::Func(f) => params(&f.name, &f.params, sites),
                Item::Kernel(k) => params(&k.name, &k.params, sites),
                Item::Impl(b) => {
                    for m in &b.methods {
                        params(&m.name, &m.params, sites);
                    }
                }
                Item::Module(m) => items(&m.items, sites),
                _ => {}
            }
        }
    }
    let mut sites = Vec::new();
    items(&program.items, &mut sites);
    sites
}

/// The refusal a backend that does not check parameter facts gives. Before
/// it, `--emit-cpu` and `--emit-native` dropped a parameter's `@bounds`
/// without a word: `g(40)` into `@bounds(0, 9) m` returned 40.
pub fn param_fact_refusal(backend: &str, site: &ParamFactSite) -> String {
    format!(
        "[{}] `{}` on parameter `{}` of `{}` (line {}) is not checked by this target: only the \
         LLVM backend (the default, and --jit) proves or checks what a call passes, so the \
         function would run on values outside it and nothing would say so. Compile with the \
         LLVM backend, or remove the fact from code built for this target.",
        backend, site.fact, site.param, site.function, site.line
    )
}

/// The refusal a backend other than PTX gives for a `@cache_policy` site.
///
/// One message for every such backend: the reason is the same everywhere (no
/// instruction on the target sets a cache line's eviction priority), and a
/// second copy of the wording is how two backends come to describe one refusal
/// differently.
pub fn cache_policy_refusal(backend: &str, site: &CachePolicySite) -> String {
    format!(
        "[{}] `@cache_policy({})` on `{}` (line {}) has no lowering on this target. \
         The policies are NVIDIA L2 eviction priorities: --emit-ptx emits them as \
         `createpolicy` + `ld.global.L2::cache_hint`, or `ld.global.cs` for L2_STREAM, and \
         this target has no instruction that sets a cache line's eviction priority, so the \
         load would be compiled without the policy and nothing would say so. Compile the \
         kernel with --emit-ptx, or remove the directive from code built for this target.",
        backend, site.policy, site.binding, site.line
    )
}
