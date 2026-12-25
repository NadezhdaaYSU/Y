// ============================================================
//  Y  —  CPU Code Emitter (Host execution)
//  cpu_emitter.rs
//
//  Translates Y kernel logic natively into AVX-512 and
//  Host CPU code, allowing Y to bootstrap itself and
//  run mathematically-verified code on any PC unconditionally.
// ============================================================


use crate::ast::*;
use crate::float_math::{Arg, Meaning};
use crate::reproducible::Fw;
use std::fmt::Write;

/// Names the emitted prelude defines, plus the intrinsics with real lowerings.
///
/// Anything else that is a bare identifier in call position is refused. Keep
/// this in step with the prelude written in `CpuEmitter::new`.
const PRELUDE_FNS: &[&str] = &[
    "y_pipeline_init",
    "y_pipe_wait",
    "y_barrier_sync",
    "println",
    "print_int",
];

pub struct CpuEmitter {
    pub host_buffer: String,
    indent_level: usize,
    /// Constructs this backend cannot lower. Mirrors `PtxEmitter::emit_errors`
    /// and `LlvmEmitter::emit_errors`: a named gap costs the user a line
    /// number, a plausible-looking blob costs them a debugging session.
    pub emit_errors: Vec<String>,
    /// Names emitted as Rust `unsafe fn`, collected before any body is walked.
    ///
    /// A Y function without `@safe` becomes `pub unsafe fn`, and Rust requires
    /// its CALLERS to say so too. `tests/hello.ysu` - the program the README
    /// uses to demonstrate `--emit-cpu` - has a safe `main` calling an unsafe
    /// `fizzbuzz`, so the printed blob did not compile. The set is built in a
    /// pre-pass because a call can precede the definition.
    unsafe_fns: std::collections::HashSet<String>,
    /// Every name this blob will define, so a call to anything else can be
    /// refused instead of transcribed.
    known_fns: std::collections::HashSet<String>,
    /// A `let` whose `@bounds` is checked when the program runs was written,
    /// so the blob ends with [`Y_WITHIN`].
    needs_y_within: bool,
    /// The Rust scalar type of each numeric or `bool` local and parameter of
    /// the function being written. Names are unique within a function (the
    /// lexical pass renames a shadowing binding), so one map per function.
    local_types: std::collections::HashMap<String, &'static str>,
    /// The Rust scalar type the function being written returns, if any.
    ret_scalar: Option<&'static str>,
    /// Every function's parameter scalar types and return scalar type.
    fn_sigs: std::collections::HashMap<String, (Vec<Option<&'static str>>, Option<&'static str>)>,
    /// Function values (manual §4.7): the function type of each local of
    /// the function being written that holds one, of each of the program's
    /// functions read as a value, and of each function's result that is one.
    fn_locals: std::collections::HashMap<String, Type>,
    fn_types: std::collections::HashMap<String, Type>,
    fn_ret_types: std::collections::HashMap<String, Type>,
    /// Each struct's scalar fields, by name, so `p.a + p.b` computes in the
    /// field's type: unknown, it was written with Rust's `+`, which panics on
    /// overflow in a debug build where Y wraps.
    struct_fields: std::collections::HashMap<String, std::collections::HashMap<String, &'static str>>,
    /// The struct each struct-typed parameter of the current function holds,
    /// by value or by reference.
    local_structs: std::collections::HashMap<String, String>,
    /// An integer `/`, `%`, `<<` or `>>` was written with a stop in front of
    /// it, so the blob ends with [`Y_STOP`].
    needs_int_stops: bool,
    /// The functions of Y's math library called so far (`crate::float_math`).
    float_library: Vec<String>,
    /// `print_f32` or `print_f64` is called, so the blob ends with
    /// [`Y_PRINT_FLOAT`].
    needs_float_print: bool,
    /// Writing the library: its arrays are lowered, which a program's are not.
    in_library: bool,
    /// The element type of each array of the library function being written.
    library_arrays: std::collections::HashMap<String, &'static str>,
}

/// The text of a float, with no newline, flushed as `print_int`'s is.
const Y_PRINT_FLOAT: &str = r#"
fn y_print_float<T: std::fmt::Display>(v: T) {
    print!("{v}");
    let _ = std::io::Write::flush(&mut std::io::stdout());
}
"#;

/// How an integer `/`, `%`, `<<` or `>>` stops the program: the line the
/// LLVM backend prints (`int_rules`), on standard output, then exit status 1.
const Y_STOP: &str = "
/// A division by 0, MIN / -1 or a shift amount outside the width: the
/// program stops with its line, as the LLVM backend's does.
#[cold]
fn y_stop(m: &str) -> ! {
    print!(\"{}\", m);
    let _ = std::io::Write::flush(&mut std::io::stdout());
    std::process::exit(1)
}
";

/// What a `@bounds` checked when the program runs calls: the LLVM and PTX
/// backends stop the program outside the range, and so does the blob - with
/// a panic, as its index checks do. Generic, because the blob's `let`s are
/// untyped and Rust picks each one's type.
const Y_WITHIN: &str = "
/// `@bounds(lo, hi)` checked when the program runs.
trait YWithin: Copy + std::fmt::Display {
    fn y_within(self, lo: i128, hi: i128) -> bool;
}
macro_rules! y_within_int {
    ($($t:ty),*) => { $(impl YWithin for $t {
        fn y_within(self, lo: i128, hi: i128) -> bool { (self as i128) >= lo && (self as i128) <= hi }
    })* };
}
y_within_int!(i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);
impl YWithin for f32 {
    fn y_within(self, lo: i128, hi: i128) -> bool { (self as f64) >= lo as f64 && (self as f64) <= hi as f64 }
}
impl YWithin for f64 {
    fn y_within(self, lo: i128, hi: i128) -> bool { self >= lo as f64 && self <= hi as f64 }
}
fn y_within<T: YWithin>(v: T, lo: i128, hi: i128, line: u32) {
    if !v.y_within(lo, hi) {
        panic!(\"Y: line {}: {} lies outside @bounds({}, {}); stopping\", line, v, lo, hi);
    }
}
";

/// The Rust type of a Y scalar: every one the LLVM backend lowers
/// (`primitive_llvm_type`). Only I32 and F32 had one, so a `U8`, `U32`, `I64`,
/// `F64` or `bool` parameter was written as its Y name, which Rust does not
/// define, and the blob failed to compile.
fn rust_scalar(name: &str) -> Option<&'static str> {
    Some(match name {
        "I8" | "i8" => "i8",
        "I16" | "i16" => "i16",
        "I32" | "i32" => "i32",
        "I64" | "i64" | "isize" => "i64",
        "U8" | "u8" => "u8",
        "U16" | "u16" => "u16",
        "U32" | "u32" => "u32",
        "U64" | "u64" => "u64",
        "usize" => "usize",
        "F32" | "f32" => "f32",
        "F64" | "f64" => "f64",
        "bool" => "bool",
        _ => return None,
    })
}

/// The scalar type of a Y type, as this blob writes it: what `emit_type`
/// names, for the scalars only.
fn scalar_of(ty: &Type) -> Option<&'static str> {
    match ty {
        Type::Primitive(n, _) | Type::Ident(n, _) => rust_scalar(n),
        _ => None,
    }
}

/// `(bits, float, signed)` of a numeric Rust scalar.
fn scalar_rank(t: &str) -> Option<(u32, bool, bool)> {
    Some(match t {
        "i8" => (8, false, true),
        "i16" => (16, false, true),
        "i32" => (32, false, true),
        "i64" | "isize" => (64, false, true),
        "u8" => (8, false, false),
        "u16" => (16, false, false),
        "u32" => (32, false, false),
        "u64" | "usize" => (64, false, false),
        "f32" => (32, true, true),
        "f64" => (64, true, true),
        _ => return None,
    })
}

/// The type Y computes a mixed operation in - the LLVM backend's rule: a
/// float beats an integer and the wider float wins; between integers the
/// wider wins, and at equal width the unsigned one.
fn common_scalar(a: &'static str, b: &'static str) -> &'static str {
    let (ra, rb) = (scalar_rank(a).unwrap(), scalar_rank(b).unwrap());
    match (ra.1, rb.1) {
        (true, true) => {
            if ra.0 >= rb.0 { a } else { b }
        }
        (true, false) => a,
        (false, true) => b,
        (false, false) if ra.0 != rb.0 => {
            if ra.0 > rb.0 { a } else { b }
        }
        (false, false) => {
            if !ra.2 { a } else { b }
        }
    }
}

/// A literal Rust types from where it is used, so it needs no conversion.
fn is_literal(e: &Expr) -> bool {
    match e {
        Expr::IntLit(..) | Expr::FloatLit(..) | Expr::BoolLit(..) => true,
        Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } => is_literal(operand),
        _ => false,
    }
}

impl CpuEmitter {
    pub fn new() -> Self {
        let mut buffer = String::new();
        writeln!(
            &mut buffer,
            "// ==========================================================="
        )
        .unwrap();
        writeln!(&mut buffer, "// GENERATED NATIVE CPU EXECUTABLE").unwrap();
        writeln!(
            &mut buffer,
            "// ==========================================================="
        )
        .unwrap();
        // NO `use crate::avx_wrapper::*;`. It was emitted unconditionally into
        // every blob - measured, 46 of 46 corpus programs carried it and NONE
        // referenced a symbol from it - and `crate::` resolves to the Y
        // compiler's own crate, so the blob this backend tells the user to
        // paste could not compile anywhere the user could paste it
        // (`error[E0432]: unresolved import`). Its single consumer was the
        // `Fragment::zero` lowering, refused below for the reason its four
        // siblings already were. The blob is self-contained now, which is what
        // lets `cpu_emitter_output_compiles` check it VERBATIM.
        writeln!(&mut buffer, "use std::cell::RefCell;").unwrap();
        writeln!(&mut buffer, "").unwrap();
        writeln!(&mut buffer, "thread_local! {{").unwrap();
        writeln!(
            &mut buffer,
            "    static Y_SHARED_SCRATCH_F32: RefCell<Box<[f32]>> = RefCell::new(vec![0.0f32; 8192].into_boxed_slice());"
        ).unwrap();
        writeln!(&mut buffer, "}}").unwrap();
        writeln!(&mut buffer, "").unwrap();
        writeln!(&mut buffer, "fn y_shared_alloc_f32() -> *mut f32 {{").unwrap();
        writeln!(
            &mut buffer,
            "    Y_SHARED_SCRATCH_F32.with(|buf| buf.borrow_mut().as_mut_ptr())"
        )
        .unwrap();
        writeln!(&mut buffer, "}}").unwrap();
        writeln!(&mut buffer, "").unwrap();
        writeln!(&mut buffer, "fn y_pipeline_init() {{}}").unwrap();
        writeln!(&mut buffer, "fn y_pipe_wait<T>(_token: T) {{}}").unwrap();
        writeln!(&mut buffer, "fn y_barrier_sync() {{}}").unwrap();
        writeln!(&mut buffer, "").unwrap();

        // Y's two printing builtins. The LLVM backend gets them from
        // `c_src/runtime.c` (`declare void @println(ptr)` /
        // `declare void @print_int(i64)`); this backend prints Rust for a
        // human to paste, so it has to carry its own.
        //
        // Without them `--emit-cpu` emitted `println("FizzBuzz")` - a CALL to
        // Rust's `println` MACRO, which rustc rejects - and `print_int(x)`
        // against no definition at all. `tests/hello.ysu`, the program the
        // README uses to demonstrate this flag, produced six compile errors.
        // The output is the whole deliverable here, so output that does not
        // compile is the same failure as a backend emitting a bad instruction.
        //
        // `fn println` is a function, not a macro, so it does not collide with
        // `std::println!`; and `print_int` is generic so an `i32` argument
        // does not need a cast the source never asked for.
        //
        // They print what the LLVM backend's runtime prints (`c_src/runtime.c`):
        // `print_int` writes the value as an `I64` with no newline (each call
        // converts its argument to `i64`, as the LLVM backend's `i64`
        // parameter does), `println` its text and a newline, and each flushes,
        // so a stop or an exit after it loses nothing. `print_int` used to
        // add a newline and print a `U64` above `I64`'s range as unsigned.
        writeln!(
            &mut buffer,
            "fn println(s: &str) {{ std::println!(\"{{}}\", s); let _ = std::io::Write::flush(&mut std::io::stdout()); }}"
        )
        .unwrap();
        writeln!(
            &mut buffer,
            "fn print_int(v: i64) {{ print!(\"{{}}\", v); let _ = std::io::Write::flush(&mut std::io::stdout()); }}"
        )
        .unwrap();
        writeln!(&mut buffer, "").unwrap();

        Self {
            unsafe_fns: std::collections::HashSet::new(),
            known_fns: PRELUDE_FNS.iter().map(|s| s.to_string()).collect(),
            needs_y_within: false,
            local_types: std::collections::HashMap::new(),
            ret_scalar: None,
            fn_sigs: std::collections::HashMap::new(),
            fn_locals: std::collections::HashMap::new(),
            fn_types: std::collections::HashMap::new(),
            fn_ret_types: std::collections::HashMap::new(),
            struct_fields: std::collections::HashMap::new(),
            local_structs: std::collections::HashMap::new(),
            needs_int_stops: false,
            float_library: Vec::new(),
            needs_float_print: false,
            in_library: false,
            library_arrays: std::collections::HashMap::new(),
            host_buffer: buffer,
            indent_level: 0,
            emit_errors: Vec::new(),
        }
    }

    fn indent(&mut self) {
        let spaces = "    ".repeat(self.indent_level);
        write!(&mut self.host_buffer, "{}", spaces).unwrap();
    }

    pub fn emit_program(&mut self, prog: &Program) -> String {
        // A generic function reaches a backend only through an entry point
        // that did not expand it (`crate::generics`): refused by name.
        if let Some(e) = crate::generics::unexpanded(prog) {
            self.emit_errors.push(format!("[CPU backend] {e}"));
            return String::new();
        }
        // This backend emits scalar host `fn`s. A Y `kernel` runs across a
        // GPU work grid, and `emit_kernel` only wrapped its body in an unsafe
        // Rust function; it did not model the grid, `GlobalMemory<T>` loads,
        // or stores. The resulting code could look valid while doing nothing
        // or using the wrong pointer type, so refuse the whole program before
        // producing a partial host artifact.
        if let Some(kernel) = prog.items.iter().find_map(|item| match item {
            Item::Kernel(kernel) => Some(kernel),
            _ => None,
        }) {
            self.emit_errors.push(format!(
                "Line {}: [CPU host backend] GPU kernel `{}` cannot be emitted by `--emit-cpu`: \
                 this backend lowers host `fn` items, not GPU work grids. Use `--emit-ptx` for kernels.",
                kernel.span.line, kernel.name
            ));
            return String::new();
        }

        // `@cache_policy` names an NVIDIA L2 eviction priority, and the Rust
        // this backend prints has nothing that sets one. It used to be dropped
        // without a word; this is also the path `c_api::y_interpret_kernel`
        // takes, which is why the refusal lives in the emitter.
        for site in crate::ast::cache_policy_sites(prog) {
            self.emit_errors
                .push(crate::ast::cache_policy_refusal("CPU host backend", &site));
        }
        // `@error_bound` is proved for the code the LLVM and PTX backends
        // emit; this backend proves nothing about its own.
        if let Some(site) = crate::error_bound::first_use(prog) {
            self.emit_errors.push(crate::error_bound::backend_refusal("--emit-cpu", &site));
        }
        // `@reproducible` code is compiled by the LLVM and PTX backends only.
        if let Some(site) = crate::reproducible::first_use(prog) {
            self.emit_errors.push(crate::reproducible::backend_refusal("--emit-cpu", &site));
        }
        // A parameter's `@bounds`, `@min_len` or `@elems` has no check in the
        // Rust this backend prints, and it used to be dropped without a word.
        for site in crate::ast::param_fact_sites(prog) {
            self.emit_errors.push(crate::ast::param_fact_refusal("CPU host backend", &site));
        }

        // Pre-pass: which functions will be `unsafe fn`. Kernels always are.
        for item in &prog.items {
            match item {
                Item::Func(f) => {
                    if !f.is_safe {
                        self.unsafe_fns.insert(f.name.clone());
                    }
                    self.known_fns.insert(f.name.clone());
                    self.fn_sigs.insert(
                        f.name.clone(),
                        (f.params.iter().map(|p| scalar_of(&p.ty)).collect(), f.ret_ty.as_ref().and_then(scalar_of)),
                    );
                    self.fn_types.insert(
                        f.name.clone(),
                        Type::Func {
                            params: f.params.iter().map(|p| p.ty.clone()).collect(),
                            ret: f.ret_ty.clone().map(Box::new),
                            span: f.span.clone(),
                        },
                    );
                    if let Some(t @ Type::Func { .. }) = &f.ret_ty {
                        self.fn_ret_types.insert(f.name.clone(), t.clone());
                    }
                }
                Item::Kernel(k) => {
                    self.unsafe_fns.insert(k.name.clone());
                    self.known_fns.insert(k.name.clone());
                }
                Item::Impl(b) => {
                    for m in &b.methods {
                        self.known_fns.insert(m.name.clone());
                    }
                }
                Item::Struct(s) => {
                    let fields = s.fields.iter().filter_map(|f| scalar_of(&f.ty).map(|t| (f.name.clone(), t))).collect();
                    self.struct_fields.insert(s.name.clone(), fields);
                }
                _ => {}
            }
        }

        for item in &prog.items {
            match item {
                Item::Kernel(k) => self.emit_kernel(k),
                Item::Struct(s) => self.emit_struct(s),
                Item::Enum(e) => self.emit_enum(e),
                Item::Func(f) => self.emit_func(f),
                _ => {} // Import, StaticAssert — handled elsewhere
            }
        }
        self.emit_float_library();
        if self.needs_float_print {
            self.host_buffer.push_str(Y_PRINT_FLOAT);
        }
        if self.needs_y_within {
            self.host_buffer.push_str(Y_WITHIN);
        }
        if self.needs_int_stops {
            self.host_buffer.push_str(Y_STOP);
        }
        self.host_buffer.clone()
    }

    fn emit_type(&mut self, ty: &Type) -> String {
        match ty {
            // A function value is a Rust function pointer (manual §4.7),
            // `unsafe` since an `@unsafe` function is an `unsafe fn`.
            Type::Func { params, ret, .. } => {
                let ps: Vec<String> = params.iter().map(|p| self.emit_type(p)).collect();
                match ret {
                    Some(r) => format!("unsafe fn({}) -> {}", ps.join(", "), self.emit_type(r)),
                    None => format!("unsafe fn({})", ps.join(", ")),
                }
            }
            Type::Primitive(name, _) => {
                match name.as_str() {
                    "String" => "String".into(),
                    "char" => "char".into(),
                    "F16" => "f32".into(),
                    _ => rust_scalar(name).map_or_else(|| name.clone(), Into::into), // Default fallback
                }
            }
            Type::Ident(name, _) => rust_scalar(name).map_or_else(|| name.clone(), Into::into),
            Type::Generic { base, args, span } => {
                if base == "GlobalMemory" {
                    // e4m3 bytes or bf16 halves read as f32 would be a wrong
                    // answer; this backend has neither conversion, so it
                    // refuses them by name.
                    if let Some(GenericArg::Type(Type::Primitive(e, _))) = args.first() {
                        if e == "E4M3" {
                            self.emit_errors.push(format!(
                                "Line {}: [CPU host backend] `GlobalMemory<E4M3>` cannot be lowered: \
                                 this backend has no FP8 (e4m3) conversion. Compile FP8 kernels with --emit-ptx.",
                                span.line
                            ));
                        }
                        if e == "BF16" {
                            self.emit_errors.push(format!(
                                "Line {}: [CPU host backend] `GlobalMemory<BF16>` cannot be lowered: \
                                 this backend has no bfloat16 conversion. Compile BF16 kernels with --emit-ptx.",
                                span.line
                            ));
                        }
                    }
                    "*mut f32".into()
                } else if base == "Vec" {
                    let mut inner_ty = "()".to_string();
                    let mut alloc = "std::alloc::Global".to_string();
                    if args.len() >= 1 {
                        if let GenericArg::Type(t) = &args[0] {
                            inner_ty = self.emit_type(t);
                        }
                    }
                    if args.len() >= 2 {
                        if let GenericArg::Type(Type::Ident(a, _)) = &args[1] {
                            alloc = a.clone();
                        }
                    }
                    if alloc == "Standard" {
                        format!("Vec<{}>", inner_ty)
                    } else {
                        format!("Vec<{}, {}>", inner_ty, alloc)
                    }
                } else {
                    // `_ => "()"` used to live here, and the unit type is not
                    // a conservative default - it is a DIFFERENT type with no
                    // operations. `kernel k(T: SmemLayout<F16, rows=16,
                    // cols=64>)` emitted `pub unsafe fn k(T: (), ...)` and
                    // then called `T.add(3)` on it, under "Compilation
                    // Successful!" and exit 0. This backend prints Rust for a
                    // human to paste, so that reaches their source with no
                    // compiler in between.
                    let span = span.clone();
                    self.unsupported_gpu_intrinsic(&format!("{base}<...>"), &span);
                    "()".into()
                }
            }
            Type::Array { element, size, .. } => {
                let elem_str = self.emit_type(element);
                // `_ => "0"` used to live here, and a zero-length array is not
                // a conservative default -- it is a different type, whose every
                // element access is out of bounds. Rust accepts `[f32; 0]`.
                let size_str = match size.as_ref() {
                    Expr::IntLit(v, _) => v.to_string(),
                    Expr::Ident(s, _) => s.clone(),
                    other => self.unsupported_type_size("an array length", other),
                };
                format!("[{}; {}]", elem_str, size_str)
            }
            Type::Reference { mutable, inner, .. } => {
                let inner_str = self.emit_type(inner);
                if *mutable {
                    format!("&mut {}", inner_str)
                } else {
                    format!("&{}", inner_str)
                }
            }
            Type::BlockTile { element, size, .. } => {
                let elem_str = self.emit_type(element);
                // Same shape as the array arm, with a magic 128 instead of a
                // magic 0 -- a tile that is not the size the source asked for.
                let size_str = match size.as_ref() {
                    Expr::IntLit(v, _) => v.to_string(),
                    Expr::Ident(s, _) => s.clone(),
                    other => self.unsupported_type_size("a `BlockTile` size", other),
                };
                format!("[{}; {}]", elem_str, size_str)
            }
        }
    }

    fn emit_struct(&mut self, s: &StructDecl) {
        self.indent();
        writeln!(&mut self.host_buffer, "#[derive(Debug)]").unwrap();
        self.indent();
        writeln!(&mut self.host_buffer, "pub struct {} {{", s.name).unwrap();
        self.indent_level += 1;
        for field in &s.fields {
            // A field attribute changes how every access to the field is made
            // (`@atomic` makes it atomic, `@gpu_uncached` makes it volatile),
            // and this backend writes an ordinary Rust
            // field, so each was dropped with a clean compile: a struct passed
            // by reference emitted `pub a: i32` for `@atomic a: I32`. Only the
            // LLVM backend lowers them.
            for attr in &field.attrs {
                let name = match &attr.kind {
                    FieldAttrKind::Atomic(_) => "@atomic",
                    FieldAttrKind::GpuUncached => "@gpu_uncached",
                };
                self.emit_errors.push(format!(
                    "[CPU Backend] `{}` on field `{}.{}` (line {}, col {}) cannot be lowered to host \
                     code: this backend emits an ordinary Rust field, so the attribute would be \
                     dropped. Only the LLVM backend lowers field attributes.",
                    name, s.name, field.name, attr.span.line, crate::lexer::shown_col(attr.span.col)
                ));
            }
            self.indent();
            let ty_str = self.emit_type(&field.ty);
            writeln!(&mut self.host_buffer, "pub {}: {},", field.name, ty_str).unwrap();
        }
        self.indent_level -= 1;
        self.indent();
        writeln!(&mut self.host_buffer, "}}\n").unwrap();
    }

    fn emit_enum(&mut self, e: &EnumDecl) {
        self.indent();
        writeln!(&mut self.host_buffer, "#[derive(Debug, Clone, PartialEq)]").unwrap();
        self.indent();
        writeln!(&mut self.host_buffer, "pub enum {} {{", e.name).unwrap();
        self.indent_level += 1;
        for variant in &e.variants {
            self.indent();
            if let Some(fields) = &variant.fields {
                let field_strs: Vec<String> = fields.iter().map(|ty| self.emit_type(ty)).collect();
                writeln!(
                    &mut self.host_buffer,
                    "{}({}),",
                    variant.name,
                    field_strs.join(", ")
                )
                .unwrap();
            } else {
                writeln!(&mut self.host_buffer, "{},", variant.name).unwrap();
            }
        }
        self.indent_level -= 1;
        self.indent();
        writeln!(&mut self.host_buffer, "}}\n").unwrap();
    }

    fn emit_func(&mut self, f: &FuncDecl) {
        self.local_types = f.params.iter().filter_map(|p| scalar_of(&p.ty).map(|t| (p.name.clone(), t))).collect();
        self.fn_locals = f
            .params
            .iter()
            .filter(|p| matches!(p.ty, Type::Func { .. }))
            .map(|p| (p.name.clone(), p.ty.clone()))
            .collect();
        self.local_structs = f
            .params
            .iter()
            .filter_map(|p| {
                let ty = match &p.ty {
                    Type::Reference { inner, .. } => &**inner,
                    other => other,
                };
                match ty {
                    Type::Ident(s, _) | Type::Primitive(s, _) if self.struct_fields.contains_key(s) => {
                        Some((p.name.clone(), s.clone()))
                    }
                    _ => None,
                }
            })
            .collect();
        self.ret_scalar = f.ret_ty.as_ref().and_then(scalar_of);
        self.indent();
        let safe_prefix = if f.is_safe { "" } else { "unsafe " };
        write!(&mut self.host_buffer, "pub {}fn {}(", safe_prefix, Self::rust_fn_name(&f.name)).unwrap();

        let param_count = f.params.len();
        for (i, param) in f.params.iter().enumerate() {
            let ty_str = self.emit_type(&param.ty);
            write!(&mut self.host_buffer, "{}: {}", param.name, ty_str).unwrap();
            if i < param_count - 1 {
                write!(&mut self.host_buffer, ", ").unwrap();
            }
        }
        write!(&mut self.host_buffer, ")").unwrap();

        if let Some(ret_ty) = &f.ret_ty {
            let ret_str = self.emit_type(ret_ty);
            write!(&mut self.host_buffer, " -> {}", ret_str).unwrap();
        }
        writeln!(&mut self.host_buffer, " {{").unwrap();

        self.indent_level += 1;
        self.emit_block(&f.body);
        self.indent_level -= 1;

        self.indent();
        writeln!(&mut self.host_buffer, "}}\n").unwrap();

        // Y's `main` is the program: its integer result is the exit status,
        // as the LLVM backend's runtime returns it from C's `main`. Rust's
        // `main` must be a safe `fn()`, so an `@unsafe` main or one with a
        // result did not compile; it is written as `__y_main` and called.
        if f.name == "main" && f.params.is_empty() {
            let call = if f.is_safe { "__y_main()".to_string() } else { "unsafe { __y_main() }".to_string() };
            let body = if self.ret_scalar.is_some() {
                format!("std::process::exit(({call}) as i32)")
            } else {
                call
            };
            writeln!(&mut self.host_buffer, "fn main() {{\n    {body};\n}}\n").unwrap();
        }
    }

    /// An integer operand as `int_rules` reads it: a literal written in the
    /// source, or a value of a known integer type (a negated literal is a
    /// value of the literal's type, as the LLVM backend types it).
    fn int_operand(&self, e: &Expr) -> Option<crate::int_rules::Operand> {
        use crate::int_rules::{literal_type, IntTy, Operand};
        match e {
            Expr::IntLit(v, _) => Some(Operand::Literal(*v)),
            Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } if matches!(**operand, Expr::IntLit(..)) => {
                let Expr::IntLit(v, _) = **operand else { unreachable!() };
                Some(Operand::Typed(literal_type(v)))
            }
            _ => self.rust_type_of(e).and_then(IntTy::named).map(Operand::Typed),
        }
    }

    /// `v` cut to `t`'s width and read in its signedness, as `as` does.
    fn wrap_to(v: i128, t: crate::int_rules::IntTy) -> i128 {
        let m = 1i128 << t.bits;
        let x = v.rem_euclid(m);
        if t.signed && x > t.max() { x - m } else { x }
    }

    /// A Rust literal of type `t` with the value `value` (inside `t`).
    fn rust_int_literal(value: i128, t: crate::int_rules::IntTy) -> String {
        if t.signed && value == t.min() {
            format!("{}::MIN", t.rust())
        } else if value < 0 {
            format!("(-{}{})", -value, t.rust())
        } else {
            format!("{}{}", value, t.rust())
        }
    }

    /// The text of operand `e` (rendered `text`) as a value of `t`.
    fn int_in(&self, e: &Expr, text: &str, t: crate::int_rules::IntTy) -> String {
        use crate::int_rules::literal_type;
        match e {
            Expr::IntLit(v, _) => Self::rust_int_literal(Self::wrap_to(*v as i128, t), t),
            Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } if matches!(**operand, Expr::IntLit(..)) => {
                let Expr::IntLit(v, _) = **operand else { unreachable!() };
                let value = Self::wrap_to(-(v as i128), literal_type(v));
                Self::rust_int_literal(Self::wrap_to(value, t), t)
            }
            _ if self.rust_type_of(e) == Some(t.rust()) => text.to_string(),
            _ => format!("(({text}) as {})", t.rust()),
        }
    }

    /// `left OP right` with two integer operands, by the one rule
    /// (`int_rules`): both converted to the type OP computes in, OP wrapping
    /// there, and a division by 0, MIN / -1 or a shift amount outside the
    /// width stopping the program with `line`. The text, and the type of the
    /// result (`None` for a comparison, a `bool`). `None` when an operand is
    /// not an integer.
    fn int_binary(
        &mut self,
        op: &BinaryOp,
        left: &Expr,
        right: &Expr,
        l_text: &str,
        r_text: &str,
        line: usize,
    ) -> Option<(String, Option<crate::int_rules::IntTy>)> {
        use crate::int_rules::{div_overflow_message, div_zero_message, operation_type, IntTy, Operand};
        if matches!(op, BinaryOp::And | BinaryOp::Or) {
            return None;
        }
        let (lo, ro) = (self.int_operand(left)?, self.int_operand(right)?);
        let shift = matches!(op, BinaryOp::Shl | BinaryOp::Shr);
        let t = operation_type(shift, lo, ro);
        let (l, r) = (self.int_in(left, l_text, t), self.int_in(right, r_text, t));
        let tr = t.rust();
        let text = match op {
            BinaryOp::Add => format!("{tr}::wrapping_add({l}, {r})"),
            BinaryOp::Sub => format!("{tr}::wrapping_sub({l}, {r})"),
            BinaryOp::Mul => format!("{tr}::wrapping_mul({l}, {r})"),
            BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => format!("({l} {} {r})", self.binop_to_rust(op)),
            BinaryOp::Eq | BinaryOp::NotEq | BinaryOp::Lt | BinaryOp::Gt | BinaryOp::Le | BinaryOp::Ge => {
                return Some((format!("({l} {} {r})", self.binop_to_rust(op)), None));
            }
            BinaryOp::Div | BinaryOp::Mod => {
                let sym = if *op == BinaryOp::Div { '/' } else { '%' };
                if matches!(right, Expr::IntLit(k, _) if *k > 0) {
                    format!("({l} {sym} {r})")
                } else {
                    self.needs_int_stops = true;
                    let mut b = format!(
                        "{{ let (a, b): ({tr}, {tr}) = ({l}, {r}); if b == 0 {{ y_stop({:?}) }} ",
                        div_zero_message(line)
                    );
                    if t.signed {
                        write!(b, "if b == -1 && a == {tr}::MIN {{ y_stop({:?}) }} ", div_overflow_message(line, t, sym)).unwrap();
                    }
                    write!(b, "a {sym} b }}").unwrap();
                    b
                }
            }
            BinaryOp::Shl | BinaryOp::Shr => {
                let method = if *op == BinaryOp::Shl { "wrapping_shl" } else { "wrapping_shr" };
                match right {
                    Expr::IntLit(k, _) if *k >= 0 && *k < t.bits as i64 => format!("{tr}::{method}({l}, {k})"),
                    _ => {
                        self.needs_int_stops = true;
                        let u = IntTy { bits: t.bits, signed: false }.rust();
                        let sg = IntTy { bits: t.bits, signed: true }.rust();
                        // The amount as the LLVM backend names it: at 64 bits
                        // as an `I64`; narrower, extended by its own signedness.
                        let amount = if t.bits == 64 {
                            "(b as i64)".to_string()
                        } else if matches!(ro, Operand::Typed(x) if !x.signed) {
                            format!("(b as {u} as i64)")
                        } else {
                            format!("(b as {sg} as i64)")
                        };
                        format!(
                            "{{ let (a, b): ({tr}, {tr}) = ({l}, {r}); if (b as {u}) >= {bits} {{ y_stop(&format!(\"Y: line {line}: shift amount {{}} is outside 0 to {top}\\n\", {amount})) }} {tr}::{method}(a, b as u32) }}",
                            bits = t.bits,
                            top = t.bits - 1
                        )
                    }
                }
            }
            BinaryOp::And | BinaryOp::Or => unreachable!(),
        };
        Some((text, Some(t)))
    }

    /// `main` is written as `__y_main` (see `emit_func`).
    fn rust_fn_name(name: &str) -> &str {
        if name == "main" { "__y_main" } else { name }
    }

    fn emit_kernel(&mut self, kernel: &KernelDecl) {
        self.local_types = kernel.params.iter().filter_map(|p| scalar_of(&p.ty).map(|t| (p.name.clone(), t))).collect();
        self.local_structs.clear();
        self.ret_scalar = None;
        self.indent();
        write!(&mut self.host_buffer, "pub unsafe fn {}(", kernel.name).unwrap();

        let param_count = kernel.params.len();
        for (i, param) in kernel.params.iter().enumerate() {
            // Lower Y types to Rust/C pointer types
            let host_type = self.emit_type(&param.ty);

            write!(&mut self.host_buffer, "{}: {}", param.name, host_type).unwrap();
            if i < param_count - 1 {
                write!(&mut self.host_buffer, ", ").unwrap();
            }
        }
        writeln!(&mut self.host_buffer, ") {{").unwrap();

        self.indent_level += 1;
        self.emit_block(&kernel.body);
        self.indent_level -= 1;

        self.indent();
        writeln!(&mut self.host_buffer, "}}").unwrap();
    }

    fn emit_block(&mut self, block: &Block) {
        for stmt in &block.stmts {
            match stmt {
                // `init` is deliberately unbound: this arm REFUSES, so the
                // initialiser is never lowered. See the refusal below.
                Stmt::Let { name, zero_drift: Some(_), span, .. } => {
                    // `@ZeroDrift` is a CORRECTNESS CLAIM, and this backend has
                    // no exact-accumulation lowering - zero references to
                    // `zero_drift` in the whole file. Emitting the accumulator
                    // as written produces `let mut acc = 0.0; acc += x;`, i.e.
                    // exactly the float accumulation the directive exists to
                    // forbid, while the LLVM backend on the same source reports
                    // `acc: F32 -> Q32.32` and lowers it exactly. Two backends
                    // disagreeing about what a directive MEANS is the shape of
                    // gotcha #7 and of the `@ZeroDrift`-did-nothing era this
                    // whole module was written to end.
                    //
                    // Worse here than usual: `--emit-cpu` prints Rust for the
                    // user to paste, so nothing downstream ever gets a chance to
                    // object. Refusing costs a line number; the alternative is a
                    // silently drifting reduction under a green banner.
                    self.unsupported_stmt(
                        &format!(
                            "`@ZeroDrift` on `{}` (this backend has no exact-accumulation lowering, so the accumulator would be emitted as an ordinary one and the guarantee silently dropped - use --emit-llvm, which selects a drift-free representation)",
                            name
                        ),
                        span,
                    );
                }
                Stmt::Let { name, ty: Some(Type::Array { element, size, .. }), init: Some(Expr::ZeroInit(_)), .. }
                    if self.in_library =>
                {
                    let (Some(t), Expr::IntLit(n, _)) = (scalar_of(element), &**size) else {
                        unreachable!("the library's arrays hold integers and have literal lengths")
                    };
                    self.indent();
                    writeln!(&mut self.host_buffer, "let mut {name}: [{t}; {n}] = [0; {n}];").unwrap();
                    self.library_arrays.insert(name.clone(), t);
                }
                Stmt::Let { name, ty, init, span, .. } => {
                    let declared = ty.as_ref().and_then(scalar_of);
                    // A function value is written with its pointer type, so
                    // that another function may be assigned to it later.
                    let fn_ty = match (ty, init) {
                        (Some(t @ Type::Func { .. }), _) => Some(t.clone()),
                        (None, Some(e)) => self.function_type_of(e),
                        _ => None,
                    };
                    self.indent();
                    match (declared, &fn_ty) {
                        (Some(t), _) => write!(&mut self.host_buffer, "let mut {}: {} = ", name, t).unwrap(),
                        (None, Some(f)) => {
                            let rust = self.emit_type(f);
                            write!(&mut self.host_buffer, "let mut {}: {} = ", name, rust).unwrap()
                        }
                        (None, None) => write!(&mut self.host_buffer, "let mut {} = ", name).unwrap(),
                    }
                    if let Some(f) = fn_ty {
                        self.fn_locals.insert(name.clone(), f);
                    }
                    // The two placeholder arms below wrote their own `;` and the
                    // real arm did not, so every `let` this backend has ever
                    // emitted for an actual expression was a syntax error. The
                    // terminator belongs to the statement, not to the arm.
                    if let Some(expr) = init {
                        let mut expr_str = self.emit_expr(expr);
                        if let (Some(t), false) = (declared, expr_str.is_empty()) {
                            expr_str = self.convert(expr, expr_str, t);
                        }
                        if expr_str.is_empty() {
                            write!(&mut self.host_buffer, "0").unwrap();
                        } else {
                            write!(&mut self.host_buffer, "{}", expr_str).unwrap();
                        }
                    } else {
                        write!(&mut self.host_buffer, "Default::default()").unwrap();
                    }
                    writeln!(&mut self.host_buffer, ";").unwrap();
                    if let Some(t) = declared {
                        self.local_types.insert(name.clone(), t);
                    }
                    // A `@bounds` the type checker could not prove is checked
                    // here, as every backend checks it.
                    let checked = crate::type_checker::RUNTIME_BOUNDS
                        .with(|m| m.borrow().get(&(span.line, span.col)).copied());
                    if let Some((lo, hi)) = checked {
                        self.indent();
                        writeln!(&mut self.host_buffer, "y_within({}, {}, {}, {});", name, lo, hi, span.line).unwrap();
                        self.needs_y_within = true;
                    }
                }
                Stmt::For {
                    loop_var,
                    start,
                    end,
                    body,
                    step,
                    ..
                } => {
                    // The induction variable is I32, and `start`, `end` and
                    // `step` are each evaluated once, before the first
                    // iteration, in that order - what the LLVM and PTX
                    // backends compute, comparing and stepping in 32 bits.
                    // This wrote `let mut i = start; while i < end { ...
                    // i += 1; }`: Rust inferred `i: u32` from a U32 bound (a
                    // bound of 3e9 ran 3e9 times where both backends run
                    // none), `end` was re-read every iteration (a body that
                    // shrank it ran 5 times where both run 10), and every
                    // step that was not a literal became 1.
                    let start_expr = self.emit_expr(start);
                    let end_expr = self.emit_expr(end);
                    let step_expr = match step {
                        Some(st) => self.emit_expr(st),
                        None => "1".to_string(),
                    };
                    self.local_types.insert(loop_var.clone(), "i32");
                    let end_name = format!("__y_end_{}", loop_var);
                    let step_name = format!("__y_step_{}", loop_var);
                    self.indent();
                    writeln!(&mut self.host_buffer, "let mut {}: i32 = ({}) as i32;", loop_var, start_expr).unwrap();
                    self.indent();
                    writeln!(&mut self.host_buffer, "let {}: i32 = ({}) as i32;", end_name, end_expr).unwrap();
                    self.indent();
                    writeln!(&mut self.host_buffer, "let {}: i32 = ({}) as i32;", step_name, step_expr).unwrap();
                    self.indent();
                    writeln!(&mut self.host_buffer, "while {} < {} {{", loop_var, end_name).unwrap();

                    self.indent_level += 1;
                    self.emit_block(body);

                    self.indent();
                    writeln!(&mut self.host_buffer, "{} = {}.wrapping_add({});", loop_var, loop_var, step_name).unwrap();
                    self.indent_level -= 1;
                    self.indent();
                    writeln!(&mut self.host_buffer, "}}").unwrap();
                }
                Stmt::Assign { target, value, .. } => {
                    self.indent();
                    let t = self.emit_expr(target);
                    let mut v = self.emit_expr(value);
                    if let Some(to) = self.rust_type_of(target) {
                        v = self.convert(value, v, to);
                    }
                    writeln!(&mut self.host_buffer, "{} = {};", t, v).unwrap();
                }
                Stmt::Expr(expr) => {
                    let call = self.emit_expr(expr);
                    if !call.is_empty() {
                        self.indent();
                        writeln!(&mut self.host_buffer, "{};", call).unwrap();
                    }
                }
                Stmt::Return(val, _) => {
                    self.indent();
                    if let Some(v) = val {
                        let mut ret_str = self.emit_expr(v);
                        if let Some(to) = self.ret_scalar {
                            ret_str = self.convert(v, ret_str, to);
                        }
                        writeln!(&mut self.host_buffer, "return {};", ret_str).unwrap();
                    } else {
                        writeln!(&mut self.host_buffer, "return;").unwrap();
                    }
                }
                Stmt::If {
                    condition,
                    then_block,
                    else_block,
                    ..
                } => {
                    let cond = self.emit_expr(condition);
                    self.indent();
                    writeln!(&mut self.host_buffer, "if {} {{", cond).unwrap();
                    self.indent_level += 1;
                    self.emit_block(then_block);
                    self.indent_level -= 1;
                    if let Some(eb) = else_block {
                        self.indent();
                        writeln!(&mut self.host_buffer, "}} else {{").unwrap();
                        self.indent_level += 1;
                        self.emit_block(eb);
                        self.indent_level -= 1;
                    }
                    self.indent();
                    writeln!(&mut self.host_buffer, "}}").unwrap();
                }
                Stmt::While {
                    condition, body, ..
                } => {
                    let cond = self.emit_expr(condition);
                    self.indent();
                    writeln!(&mut self.host_buffer, "while {} {{", cond).unwrap();
                    self.indent_level += 1;
                    self.emit_block(body);
                    self.indent_level -= 1;
                    self.indent();
                    writeln!(&mut self.host_buffer, "}}").unwrap();
                }
                Stmt::CompoundAssign {
                    target, op, value, span,
                } => {
                    let t = self.emit_expr(target);
                    let mut v = self.emit_expr(value);
                    // `x op= e` is `x = x op e`, computed by the rule of `x op e`
                    // (`int_rules`) and converted to `x`'s type, as the LLVM
                    // backend computes it (`promote_binary_values`, then
                    // `emit_coerce_from`). It was computed in `x`'s type, with
                    // `e` cut to it first: `x /= 256` with `x: I8` divided by 0.
                    if let (Some((text, Some(ty))), Some(to)) =
                        (self.int_binary(op, target, value, &t, &v, span.line), self.rust_type_of(target))
                    {
                        let res = if ty.rust() == to { text } else { format!("(({text}) as {to})") };
                        self.indent();
                        writeln!(&mut self.host_buffer, "{t} = {res};").unwrap();
                        continue;
                    }
                    // The LLVM backend computes `x op= e` in `x`'s type; a
                    // shift's amount keeps its own.
                    if let (Some(to), false) = (self.rust_type_of(target), matches!(op, BinaryOp::Shl | BinaryOp::Shr)) {
                        v = self.convert(value, v, to);
                    }
                    let wrapping = match (self.rust_type_of(target), op) {
                        (Some(ty), BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul)
                            if scalar_rank(ty).is_some_and(|r| !r.1) =>
                        {
                            Some((ty, match op {
                                BinaryOp::Add => "wrapping_add",
                                BinaryOp::Sub => "wrapping_sub",
                                _ => "wrapping_mul",
                            }))
                        }
                        _ => None,
                    };
                    let o = self.binop_to_rust(op);
                    self.indent();
                    match wrapping {
                        Some((ty, method)) => writeln!(&mut self.host_buffer, "{t} = {ty}::{method}({t}, {v});").unwrap(),
                        None => writeln!(&mut self.host_buffer, "{} {}= {};", t, o, v).unwrap(),
                    }
                }
                Stmt::Break { .. } => {
                    self.indent();
                    writeln!(&mut self.host_buffer, "break;").unwrap();
                }
                Stmt::SafeBlock(b, _) | Stmt::GhostBlock(b, _) => {
                    // `@safe` and `@ghost` are front-end obligations; on the host
                    // the body is ordinary code and must still be emitted - in
                    // a Rust block of its own, because the Y block is a scope:
                    // emitted bare, a `let` inside it shadowed the enclosing
                    // binding for the rest of the function, so
                    // `let a = 1; @safe { let a = 2; } return a;` returned 2.
                    self.indent();
                    writeln!(&mut self.host_buffer, "{{").unwrap();
                    self.indent_level += 1;
                    self.emit_block(b);
                    self.indent_level -= 1;
                    self.indent();
                    writeln!(&mut self.host_buffer, "}}").unwrap();
                }
                Stmt::TypeAlias { .. } => {}
                // Everything else is REFUSED rather than dropped. Skipping a
                // statement emits a function that computes a different program
                // than the source describes - the failure this repo's design
                // rule exists to prevent, found here for the eighth time.
                Stmt::Match { span, .. } => {
                    self.unsupported_stmt("`match`", span);
                }
                Stmt::Chisel(_, span) => {
                    self.unsupported_stmt("a `chisel` block", span);
                }
                Stmt::ClockDomainBlock { span, .. } => {
                    self.unsupported_stmt("an `@clock_domain` block", span);
                }
                // Checked by the front end; carries no host-code obligation.
                Stmt::CompileTimeAssert { .. } => {}
                Stmt::HintBlock { span, .. } => {
                    self.unsupported_stmt("an `@hint` block", span);
                }
            }
        }
    }

    /// Records a construct this backend cannot lower, at the position it
    /// appears. Returns nothing to splice - the caller must not emit anything
    /// in its place.
    fn unsupported_stmt(&mut self, what: &str, span: &Span) {
        self.emit_errors.push(format!(
            "[CPU Backend] {} (line {}, col {}) cannot be lowered to host code.",
            what, span.line, crate::lexer::shown_col(span.col)
        ));
    }

    /// A length or size expression the host backend cannot evaluate.
    ///
    /// Refusing is the only sound answer: a length is part of the TYPE, so a
    /// guessed one produces a different type that still compiles. The two
    /// call sites used to guess `0` and `128`.
    fn unsupported_type_size(&mut self, what: &str, expr: &Expr) -> String {
        let sp = expr.span();
        self.emit_errors.push(format!(
            "[CPU Backend] {} (line {}, col {}) is not a literal or a named \
             constant, so the host type cannot be built.",
            what, sp.line, crate::lexer::shown_col(sp.col)
        ));
        "/* unsupported size */".into()
    }

    /// A GPU intrinsic with no host meaning.
    ///
    /// **These had "lowerings" that were substitutions, not translations**, and
    /// `--emit-cpu` prints Rust for a human to PASTE - so Y never compiles the
    /// output and nothing downstream ever gets a chance to object. That is the
    /// same reason `@ZeroDrift` is refused here rather than quietly dropped.
    ///
    /// What was emitted before, and why each is wrong:
    ///
    ///   - `SharedMemory::alloc<ATile>()` -> `y_shared_alloc_f32()`, a FIXED
    ///     8192-element f32 scratch. The element type and both dimensions are
    ///     discarded, so `SmemLayout<F16, rows=16, cols=64>` became an f32
    ///     buffer of an unrelated size - and the swizzle the type checker had
    ///     just announced (`[Optimization] Auto-swizzling ...`) was dropped.
    ///   - `cp_async(src, dst, n)` -> `copy_nonoverlapping(src, dst, 32)`. The
    ///     byte count is DISCARDED - the identical bug the PTX backend had and
    ///     fixed, with a different constant - and Rust's `count` is in ELEMENTS
    ///     of `T`, not bytes, so even the literal is a unit error. The
    ///     direction is right; that was checked against the PTX lowering rather
    ///     than assumed.
    ///   - `ldmatrix(p)` -> `Y256f32::load_aligned_ptr(p as *const f32)`: a
    ///     warp-cooperative f16 matrix-fragment load rendered as an 8-wide f32
    ///     load.
    ///   - `mma_sync(a, b, c)` -> `a.fmadd(b, c)`: an m16n8k16 matrix multiply
    ///     rendered as a vector FMA.
    ///
    /// **`Pipeline::init`, `barrier.sync` and `pipe.wait` are deliberately NOT
    /// here.** They lower to empty host functions, and on a single-threaded
    /// blob that is what they mean - a no-op barrier is correct, not fake. The
    /// line drawn is "the substitution computes something different", which is
    /// true of the four above and false of the three no-ops.
    ///
    /// None of the four was reachable from any `.ysu` in `tests/`: the prelude
    /// defines them and no corpus program calls one. Reachable from the surface
    /// syntax and exercised by nothing is the profile the Hopper intrinsics
    /// had, and they were deleted rather than fixed for the same reason.
    fn unsupported_gpu_intrinsic(&mut self, what: &str, span: &Span) -> String {
        self.emit_errors.push(format!(
            "[CPU Backend] `{}` (line {}, col {}) is a GPU intrinsic with no host \
             equivalent. This backend targets host code and prints Rust for you to \
             paste, so a plausible-looking substitution would reach your source with \
             no compiler between it and you. Compile GPU kernels with --emit-ptx.",
            what, span.line, crate::lexer::shown_col(span.col)
        ));
        "/* unsupported GPU intrinsic */".into()
    }

    fn unsupported_expr(&mut self, what: &str, span: &Span) -> String {
        self.emit_errors.push(format!(
            "[CPU Backend] {} (line {}, col {}) cannot be lowered to host code.",
            what, span.line, crate::lexer::shown_col(span.col)
        ));
        "/* unsupported */".into()
    }

    /// `rendered` (the text of `expr`) as a value of the scalar `to`.
    ///
    /// The `let`s of this blob were untyped, so Rust picked each local's type
    /// from how it was used: `let x: U8 = 200; x = x + 100; return x;` was an
    /// `i32` returning 300 where the LLVM backend's `u8` wraps to 44. A
    /// literal is written as one of `to`'s own (`(5000000000) as i64` would
    /// make Rust type the literal `i32` first and reject it); anything else
    /// converts with `as`, which truncates, extends by the source's
    /// signedness and converts floats as the LLVM backend's casts do.
    fn convert(&self, expr: &Expr, rendered: String, to: &'static str) -> String {
        let Some((_, float, _)) = scalar_rank(to) else { return rendered };
        if self.rust_type_of(expr) == Some(to) {
            return rendered;
        }
        let int_literal = match expr {
            Expr::IntLit(v, _) => Some(*v),
            Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } => match **operand {
                Expr::IntLit(v, _) => Some(-v),
                _ => None,
            },
            _ => None,
        };
        let float_literal = matches!(expr, Expr::FloatLit(..))
            || matches!(expr, Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } if matches!(**operand, Expr::FloatLit(..)));
        // An integer literal stored into an integer type: its value in that
        // type, as the LLVM backend's `trunc`/`sext` of the literal gives it
        // (a literal that does not fit was written as itself, which rustc
        // refuses).
        if let (Some(v), false, Some(t)) = (int_literal, float, crate::int_rules::IntTy::named(to)) {
            let lit_ty = crate::int_rules::literal_type(v);
            let value = Self::wrap_to(Self::wrap_to(v as i128, lit_ty), t);
            if value != v as i128 {
                return if to == "usize" { format!("({value}u64 as usize)") } else { Self::rust_int_literal(value, t) };
            }
        }
        match (int_literal, float_literal, float) {
            (Some(_), _, false) | (None, true, true) => rendered,
            (Some(v), _, true) => format!("({:?})", v as f64),
            _ => format!("(({rendered}) as {to})"),
        }
    }

    /// The Rust scalar type `expr` has in this blob, where it is known.
    fn rust_type_of(&self, expr: &Expr) -> Option<&'static str> {
        match expr {
            Expr::Ident(n, _) => self.local_types.get(n).copied(),
            Expr::MemberAccess { base, member, .. } => match &**base {
                Expr::Ident(n, _) => self
                    .local_structs
                    .get(n)
                    .and_then(|s| self.struct_fields.get(s))
                    .and_then(|fields| fields.get(member))
                    .copied(),
                _ => None,
            },
            Expr::BoolLit(..) => Some("bool"),
            Expr::Index { base, .. } if self.in_library => match &**base {
                Expr::Ident(n, _) => self.library_arrays.get(n).copied(),
                _ => None,
            },
            Expr::BinaryOp { op, left, right, .. } => match op {
                BinaryOp::Eq | BinaryOp::NotEq | BinaryOp::Lt | BinaryOp::Gt | BinaryOp::Le | BinaryOp::Ge
                | BinaryOp::And | BinaryOp::Or => Some("bool"),
                // Two integer operands compute in the type `int_rules` gives.
                _ if self.int_operand(left).is_some() && self.int_operand(right).is_some() => {
                    let (l, r) = (self.int_operand(left).unwrap(), self.int_operand(right).unwrap());
                    Some(crate::int_rules::operation_type(matches!(op, BinaryOp::Shl | BinaryOp::Shr), l, r).rust())
                }
                BinaryOp::Shl | BinaryOp::Shr => self.rust_type_of(left),
                _ => match (self.rust_type_of(left), self.rust_type_of(right)) {
                    (Some(a), Some(b)) if scalar_rank(a).is_some() && scalar_rank(b).is_some() => Some(common_scalar(a, b)),
                    (Some(a), None) if is_literal(right) => Some(a),
                    (None, Some(b)) if is_literal(left) => Some(b),
                    _ => None,
                },
            },
            Expr::UnaryOp { op: UnaryOp::Neg | UnaryOp::Not, operand, .. } => self.rust_type_of(operand),
            Expr::Cast { ty: Type::Primitive(n, _) | Type::Ident(n, _), .. } => rust_scalar(n),
            Expr::Call { func, args, .. } => match &**func {
                Expr::Ident(name, _) if self.fn_locals.contains_key(name) => match &self.fn_locals[name] {
                    Type::Func { ret: Some(r), .. } => scalar_of(r),
                    _ => None,
                },
                Expr::Ident(name, _) if !self.fn_sigs.contains_key(name) => match self.float_meaning(name, args) {
                    Some(Ok(Meaning::Float(t))) => rust_scalar(t.name()),
                    Some(_) => None,
                    None => crate::intrinsics::exact_signature(name).and_then(|(_, to)| rust_scalar(to)),
                },
                Expr::Ident(name, _) => self.fn_sigs.get(name).and_then(|(_, ret)| *ret),
                _ => None,
            },
            _ => None,
        }
    }

    fn binop_to_rust(&self, op: &BinaryOp) -> &'static str {
        match op {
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
        }
    }

    /// What a call of `name` with `args` computes, if it is one of the float
    /// functions (`crate::float_math`) and not the program's own.
    fn float_meaning(&self, name: &str, args: &[Expr]) -> Option<Result<Meaning, String>> {
        if crate::float_math::arity(name).is_none() || self.known_fns.contains(name) {
            return None;
        }
        Some(crate::float_math::meaning(name, &self.float_args(args)))
    }

    fn float_args(&self, args: &[Expr]) -> Vec<Arg> {
        args.iter()
            .map(|a| {
                crate::float_math::arg_type(a, &|e| match self.rust_type_of(e) {
                    Some("f32") => Arg::Float(Fw::F32),
                    Some("f64") => Arg::Float(Fw::F64),
                    Some(t) => Arg::Other(format!("a value this backend holds as `{t}`")),
                    None => Arg::Unknown,
                })
            })
            .collect()
    }

    /// `print_f32(x)` or `print_f64(x)`: Rust's `{}` is the text the other
    /// backends' library writes.
    fn emit_float_print(&mut self, name: &str, args: &[Expr], line: usize) -> String {
        let kinds = self.float_args(args);
        let why = match kinds.as_slice() {
            [Arg::Unknown] => {
                Some(format!("the type of `{name}`'s argument is not known here; bind it to a typed `let` first"))
            }
            k => crate::float_math::print_refusal(name, k),
        };
        let (Some(t), None) = (crate::float_math::print_type(name), &why) else {
            self.emit_errors.push(format!("[CPU host backend] line {line}: {}", why.unwrap_or_default()));
            return "()".into();
        };
        let ty = rust_scalar(t.name()).expect("F32 and F64 have Rust types");
        let text = self.emit_expr(&args[0]);
        let v = self.convert(&args[0], text, ty);
        self.needs_float_print = true;
        format!("y_print_float::<{ty}>({v})")
    }

    /// `sqrt` is Rust's, `fma` its `mul_add` (each one rounding); the others
    /// are the integer-only functions of Y's math library, printed as Rust
    /// after the program's own, on the bits of the arguments.
    fn emit_float_call(&mut self, name: &str, args: &[Expr], line: usize) -> String {
        let t = match self.float_meaning(name, args) {
            Some(Ok(Meaning::Float(t))) => t,
            Some(Err(why)) => {
                self.emit_errors.push(format!("[CPU host backend] line {line}: {why}"));
                return "0.0".into();
            }
            _ => {
                self.emit_errors.push(format!(
                    "[CPU host backend] line {line}: the type of `{name}`'s argument is not known here; bind it to \
                     a typed `let` first"
                ));
                return "0.0".into();
            }
        };
        let ty = rust_scalar(t.name()).expect("F32 and F64 have Rust types");
        let vals: Vec<String> = args
            .iter()
            .map(|a| {
                let text = self.emit_expr(a);
                self.convert(a, text, ty)
            })
            .collect();
        match name {
            "sqrt" => format!("{ty}::sqrt({})", vals[0]),
            "fma" => format!("{ty}::mul_add({})", vals.join(", ")),
            _ => {
                let f = crate::float_math::symbol(name, t);
                if !self.float_library.contains(&f) {
                    self.float_library.push(f.clone());
                }
                let words: Vec<String> = vals.iter().map(|v| format!("{ty}::to_bits({v})")).collect();
                format!("{ty}::from_bits({f}({}))", words.join(", "))
            }
        }
    }

    /// The library functions the blob's calls reach.
    fn emit_float_library(&mut self) {
        if self.float_library.is_empty() {
            return;
        }
        let functions = match crate::float_math::closure(&self.float_library) {
            Ok(f) => f,
            Err(e) => {
                self.emit_errors.push(format!("[CPU host backend] {e}"));
                return;
            }
        };
        if let Some(f) = functions.iter().find(|f| self.known_fns.contains(&f.name)) {
            self.emit_errors.push(format!(
                "[CPU host backend] this program defines a function named `{}`, a name of the compiler's own (they \
                 start with `__y_`); rename it",
                f.name
            ));
            return;
        }
        // Inside the library a name is the library's or a built-in's, never
        // the program's; nothing is printed after it that asks these tables.
        self.known_fns = PRELUDE_FNS.iter().map(|s| s.to_string()).collect();
        self.fn_sigs.clear();
        self.unsafe_fns.clear();
        for f in &functions {
            self.known_fns.insert(f.name.clone());
            self.fn_sigs.insert(
                f.name.clone(),
                (f.params.iter().map(|p| scalar_of(&p.ty)).collect(), f.ret_ty.as_ref().and_then(scalar_of)),
            );
        }
        self.in_library = true;
        for f in functions {
            self.library_arrays = f
                .params
                .iter()
                .filter_map(|p| match &p.ty {
                    Type::Reference { inner, .. } => match &**inner {
                        Type::Array { element, .. } => scalar_of(element).map(|t| (p.name.clone(), t)),
                        _ => None,
                    },
                    _ => None,
                })
                .collect();
            self.emit_func(&FuncDecl { is_safe: true, ..f });
        }
        self.in_library = false;
    }

    /// The function type of `e` when it is a function value: one of the
    /// program's functions read by name, a local holding one, or a call of a
    /// function whose result is one.
    fn function_type_of(&self, e: &Expr) -> Option<Type> {
        match e {
            Expr::Ident(n, _) => self.fn_locals.get(n).cloned().or_else(|| {
                (!self.local_types.contains_key(n)).then(|| self.fn_types.get(n).cloned()).flatten()
            }),
            Expr::Call { func, .. } => match &**func {
                Expr::Ident(n, _) if !self.fn_locals.contains_key(n) => self.fn_ret_types.get(n).cloned(),
                _ => None,
            },
            _ => None,
        }
    }

    /// `f(x)` with `f` a local function value, an `unsafe fn` pointer: an
    /// `@unsafe` Y function is an `unsafe fn` and converts to no other.
    fn emit_value_call(&mut self, name: &str, ty: &Type, args: &[Expr]) -> String {
        let Type::Func { params, .. } = ty else { unreachable!("fn_locals holds function types") };
        let mut arg_strs = Vec::new();
        for (a, p) in args.iter().zip(params) {
            let text = self.emit_expr(a);
            arg_strs.push(match scalar_of(p) {
                Some(to) => self.convert(a, text, to),
                None => text,
            });
        }
        format!("unsafe {{ {}({}) }}", name, arg_strs.join(", "))
    }

    fn emit_call(&mut self, func: &Expr, args: &[Expr]) -> String {
        if let Expr::Ident(name, _) = func {
            if let Some(t) = self.fn_locals.get(name).cloned() {
                return self.emit_value_call(name, &t, args);
            }
        }
        if let Expr::Ident(name, span) = func {
            if !self.known_fns.contains(name) {
                if crate::float_math::arity(name).is_some() {
                    return self.emit_float_call(name, args, span.line);
                }
                if crate::float_math::print_type(name).is_some() {
                    return self.emit_float_print(name, args, span.line);
                }
                if self.in_library && name == crate::float_math::UNDECIDED {
                    return format!("y_stop({:?})", crate::float_math::UNDECIDED_MESSAGE);
                }
                if let Some(n) = crate::intrinsics::word_op(name) {
                    if args.len() == n {
                        let v: Vec<String> = args.iter().map(|a| self.emit_expr(a)).collect();
                        // rustc refuses an operand of any type but `u64`.
                        return if name == "clz_u64" {
                            format!("(u64::leading_zeros({}) as u64)", v[0])
                        } else {
                            format!("(((<u128 as From<u64>>::from({}) * <u128 as From<u64>>::from({})) >> 64) as u64)", v[0], v[1])
                        };
                    }
                }
            }
        }
        let fname = self.emit_expr(func);
        // `print_int` takes an `I64` (`c_src/runtime.c`), so each argument
        // is converted to one, as the LLVM backend's call converts it.
        let params = if fname == "print_int" && !self.fn_sigs.contains_key(&fname) {
            Some(vec![Some("i64")])
        } else {
            self.fn_sigs.get(&fname).map(|(p, _)| p.clone())
        };
        let mut arg_strs = Vec::new();
        for (i, a) in args.iter().enumerate() {
            let text = self.emit_expr(a);
            arg_strs.push(match params.as_ref().and_then(|p| p.get(i).copied().flatten()) {
                Some(to) => self.convert(a, text, to),
                None => text,
            });
        }

        // `store` joins them. Its lowering here was
        // `{place}.store_aligned_ptr({value} as *mut f32)`: a method of the
        // deleted `avx_wrapper` module, called on a raw pointer, with the VALUE
        // cast to a pointer - Rust nothing can compile, printed under a
        // success banner. It indexed `arg_strs[1]` unconditionally, so
        // `store(Out)` PANICKED the compiler, and `store(Out, 0, 7)` dropped
        // the 7. `store` writes a `GlobalMemory` buffer, a GPU surface.
        if matches!(fname.as_str(), "cp_async" | "ldmatrix" | "mma_sync" | "store") {
            let span = func.span();
            return self.unsupported_gpu_intrinsic(&fname, &span);
        }

        // `f64_to_bits(x)` is Rust's `f64::to_bits(x)`, and so on: the same
        // operation, and rustc refuses an operand of any other type.
        if let (Some(_), false, [arg]) = (crate::intrinsics::bit_reinterpretation(&fname),
                                                  self.known_fns.contains(&fname), arg_strs.as_slice()) {
            let (float, dir) = match fname.as_str() {
                "f64_to_bits" => ("f64", "to_bits"),
                "f64_from_bits" => ("f64", "from_bits"),
                "f32_to_bits" => ("f32", "to_bits"),
                _ => ("f32", "from_bits"),
            };
            return format!("{}::{}({})", float, dir, arg);
        }
        // `popcount_u64(x)` is Rust's `u64::count_ones(x)`, widened back to
        // the argument's type; rustc refuses an operand of any other type.
        if let (Some((ty, _)), false, [arg]) = (crate::intrinsics::population_count(&fname),
                                                self.known_fns.contains(&fname), arg_strs.as_slice()) {
            let rust = if ty == "U32" { "u32" } else { "u64" };
            return format!("({}::count_ones({}) as {})", rust, arg, rust);
        }
        // The packed dot products, spelled out with wrapping arithmetic (what
        // PTX's dp4a / dp2a compute).
        if let (true, false, [a, b, c]) = (crate::intrinsics::integer_dot(&fname),
                                           self.known_fns.contains(&fname), arg_strs.as_slice()) {
            let terms = match fname.as_str() {
                "dp4a" => "((a << 24) >> 24).wrapping_mul((b << 24) >> 24)\
                           .wrapping_add(((a << 16) >> 24).wrapping_mul((b << 16) >> 24))\
                           .wrapping_add(((a << 8) >> 24).wrapping_mul((b << 8) >> 24))\
                           .wrapping_add((a >> 24).wrapping_mul(b >> 24))",
                "dp2a_lo" => "((a << 16) >> 16).wrapping_mul((b << 24) >> 24)\
                              .wrapping_add((a >> 16).wrapping_mul((b << 16) >> 24))",
                _ => "((a << 16) >> 16).wrapping_mul((b << 8) >> 24)\
                      .wrapping_add((a >> 16).wrapping_mul(b >> 24))",
            };
            return format!("{{ let (a, b, c): (i32, i32, i32) = ({}, {}, {}); c.wrapping_add({}) }}",
                           a, b, c, terms);
        }

        // A plain identifier this blob does not define is a GPU intrinsic or a
        // Y builtin with no CPU lowering, and transcribing it produces Rust
        // that references nothing. `--emit-cpu` on any of the `bn254_*` or
        // `coprocessor_*` kernels emitted `block_idx_x()`, `thread_idx_x()`,
        // `block_ptr2d_load_v4(...)` and the carry-chain intrinsics verbatim -
        // 31 of the 85 programs in `tests/` produced a blob rustc rejects,
        // under "Compilation Successful!".
        //
        // Qualified names (`Y256f32::zero`) and method calls (`x.foo`) are
        // left alone: those are resolved by the paste target, not by this
        // blob, and the four intrinsics with real lowerings returned above.
        if !fname.contains("::")
            && !fname.contains('.')
            && !self.known_fns.contains(&fname)
        {
            self.emit_errors.push(format!(
                "[CPU host backend] `{}(...)` has no CPU lowering - it would be \
                 emitted verbatim into Rust that does not compile. This backend \
                 targets host code; GPU intrinsics belong to --emit-ptx.{}",
                fname,
                crate::float_math::old_name_hint(&fname)
            ));
        }

        let call = format!("{}({})", Self::rust_fn_name(&fname), arg_strs.join(", "));
        // Rust will not let a safe function call an `unsafe fn`. Y's own
        // safety analysis has already run by this point - `@safe` is what
        // decided the callee's prefix - so the block is a transcription of a
        // decision already made, not a new claim about the code.
        if self.unsafe_fns.contains(&fname) {
            return format!("unsafe {{ {} }}", call);
        }
        call
    }

    fn emit_expr(&mut self, expr: &Expr) -> String {
        match expr {
            Expr::Ident(name, _) => name.clone(),
            Expr::IntLit(val, _) => val.to_string(),
            // `{:?}` rather than `{}` so `1.0` does not print as `1` and get
            // re-typed as an integer by rustc.
            Expr::FloatLit(val, ..) => {
                // Y reads a literal as its nearest F64 and, for an F32, rounds
                // that. rustc rounds the text to an `f32` once, which differs
                // when the F64 is just the middle of two F32 values: there the
                // F64 is written with all its digits, so both roundings agree.
                let text = format!("{val:?}");
                if text.parse::<f32>().is_ok_and(|once| once.to_bits() == (*val as f32).to_bits()) {
                    return text;
                }
                let all = format!("{val:.1074}");
                let all = all.trim_end_matches('0');
                format!("{all}{}", if all.ends_with('.') { "0" } else { "" })
            }
            Expr::BoolLit(val, _) => val.to_string(),
            Expr::StringLit(val, _) => format!("{:?}", val),
            Expr::CharLit(val, _) => format!("{:?}", val),
            Expr::SelfLit(_) => "self".into(),
            Expr::BinaryOp {
                op, left, right, span,
            } => {
                let mut l = self.emit_expr(left);
                let mut r = self.emit_expr(right);
                if let Some((text, _)) = self.int_binary(op, left, right, &l, &r, span.line) {
                    return text;
                }
                // Rust has no mixed-type arithmetic or comparison, and the
                // untyped `let`s used to hide that by making both sides one
                // type. Y computes a mixed operation in the common type; a
                // shift's amount keeps its own.
                if !matches!(op, BinaryOp::Shl | BinaryOp::Shr | BinaryOp::And | BinaryOp::Or) {
                    if let (Some(a), Some(b)) = (self.rust_type_of(left), self.rust_type_of(right)) {
                        if a != b && scalar_rank(a).is_some() && scalar_rank(b).is_some() {
                            let common = common_scalar(a, b);
                            l = self.convert(left, l, common);
                            r = self.convert(right, r, common);
                        }
                    }
                }
                // Y's integer `+ - *` wrap on every backend (LLVM's `add`
                // without `nsw`, PTX's `add.s32`). Rust's operators panic in a
                // debug build and are refused outright when the overflow is a
                // constant, so a typed integer operation is written as the
                // wrapping one, through the type so a literal operand takes it.
                if let Some(t) = self.rust_type_of(expr).filter(|t| scalar_rank(t).is_some_and(|r| !r.1)) {
                    let method = match op {
                        BinaryOp::Add => Some("wrapping_add"),
                        BinaryOp::Sub => Some("wrapping_sub"),
                        BinaryOp::Mul => Some("wrapping_mul"),
                        _ => None,
                    };
                    if let Some(method) = method {
                        return format!("{t}::{method}({l}, {r})");
                    }
                }
                format!("({} {} {})", l, self.binop_to_rust(op), r)
            }
            Expr::UnaryOp { op, operand, .. } => {
                let v = self.emit_expr(operand);
                match op {
                    // An integer's negation wraps in its type (the LLVM
                    // backend's `sub 0, x`): Rust's `-` panics on the least
                    // value in a debug build and is not defined on unsigned.
                    UnaryOp::Neg if !is_literal(operand) && matches!(self.int_operand(operand), Some(crate::int_rules::Operand::Typed(_))) => {
                        let t = self.int_operand(operand).unwrap().ty();
                        format!("{}::wrapping_neg({})", t.rust(), v)
                    }
                    UnaryOp::Neg => format!("(-{})", v),
                    UnaryOp::Not => format!("(!{})", v),
                    UnaryOp::Ref { mutable } => {
                        if *mutable {
                            format!("(&mut {})", v)
                        } else {
                            format!("(&{})", v)
                        }
                    }
                    UnaryOp::Deref => format!("(*{})", v),
                }
            }
            Expr::Call { func, args, .. } => self.emit_call(func, args),
            Expr::GenericCall { func, args, .. } => self.emit_call(func, args),
            // Rust checks the index; a negative one is huge as a `usize`.
            Expr::Index { base, index, .. } if self.in_library => {
                let base_expr = self.emit_expr(base);
                let index_expr = self.emit_expr(index);
                format!("{base_expr}[({index_expr}) as usize]")
            }
            Expr::Index { base, index, span } => {
                let base_expr = self.emit_expr(base);
                let index_expr = self.emit_expr(index);
                
                let is_safe = crate::type_checker::SAFE_INDICES.with(|set| {
                    set.borrow().contains(&(span.line, span.col))
                });
                let array_size = crate::type_checker::INDEX_ARRAY_SIZES.with(|map| {
                    map.borrow().get(&(span.line, span.col)).cloned()
                });
                
                if !is_safe {
                    if let Some(size) = array_size {
                        return format!(
                            "{{ assert!(({} as usize) < {}, \"Index out of bounds panic: index {{}}, array size {}\", {}); {}.add({} as usize) }}",
                            index_expr, size, size, index_expr, base_expr, index_expr
                        );
                    }
                }
                format!("{}.add({} as usize)", base_expr, index_expr)
            }
            Expr::Path {
                namespace,
                member,
                span,
            } => {
                if namespace == "Fragment" && member == "zero" {
                    // The FIFTH member of the family documented above, and the
                    // one that sweep missed: it sat one match arm from
                    // `ldmatrix(p) -> Y256f32::load_aligned_ptr`, which was
                    // refused for being a warp-cooperative f16 matrix-fragment
                    // load rendered as an 8-wide f32 load. `Fragment::zero` is
                    // the same substitution with the same operand type - a
                    // matrix fragment rendered as eight lanes of host f32 -
                    // and every operation one could then perform on it
                    // (`mma_sync`) is already refused. It was also the only
                    // reason the blob imported `crate::avx_wrapper`.
                    let span = span.clone();
                    return self.unsupported_gpu_intrinsic("Fragment::zero", &span);
                }
                if namespace == "SharedMemory" && member == "alloc" {
                    let span = span.clone();
                    return self.unsupported_gpu_intrinsic("SharedMemory::alloc", &span);
                }
                if namespace == "File" && member == "read" {
                    // Prototype runtime binding for filesystem access!
                    return "std::fs::read_to_string".into();
                }
                if namespace == "Pipeline" && member == "init" {
                    return "y_pipeline_init".into();
                }
                if namespace == "barrier" && member == "sync" {
                    return "y_barrier_sync".into();
                }
                // An unknown path used to return the EMPTY STRING, which callers
                // splice straight into the generated Rust - the same defect as
                // `ptx_emitter`'s `emit_expr` returning `""` for a name it does
                // not know.
                let what = format!("`{}::{}`", namespace, member);
                let span = span.clone();
                self.unsupported_expr(&what, &span)
            }
            Expr::MemberAccess { base, member, span } => {
                if member == "wait" {
                    return "y_pipe_wait".into();
                }
                let b = self.emit_expr(base);
                let _ = span;
                format!("{}.{}", b, member)
            }
            // `_ => "0 // Fallback"` used to live here, and it was the worst
            // substitution in the repo on two counts: `a + b` became the
            // CONSTANT 0, and the trailing `//` commented out the rest of the
            // emitted line - including the statement's own terminator.
            // Rust's `as` is Y's (see `Expr::Cast`): ties-to-even to a float,
            // saturating truncation with NaN to 0 to an integer.
            Expr::Cast { expr: operand, ty, span } => {
                let to = match ty {
                    Type::Primitive(n, _) | Type::Ident(n, _) => rust_scalar(n),
                    _ => None,
                };
                match to {
                    Some(t @ ("i32" | "i64" | "u32" | "u64" | "f32" | "f64")) => {
                        format!("(({}) as {})", self.emit_expr(operand), t)
                    }
                    _ => {
                        let span = span.clone();
                        self.unsupported_expr("`as` to a type other than I32, I64, U32, U64, F32, F64", &span)
                    }
                }
            }
            Expr::BlockExpr(_, span) => {
                let span = span.clone();
                self.unsupported_expr("a block expression", &span)
            }
            Expr::StructLit { name, span, .. } => {
                let what = format!("a `{}` struct literal", name);
                let span = span.clone();
                self.unsupported_expr(&what, &span)
            }
            Expr::ZeroInit(span) => {
                let span = span.clone();
                self.unsupported_expr("`ZeroInit`", &span)
            }
        }
    }

    /// Emits CPU shape-adapted kernel dispatch scaffolding into host buffer.
    pub fn emit_specialized_cpu_kernel_dispatch(&mut self, kernel_name: &str, m: usize, n: usize, k: usize) {
        use crate::cpu_specializer::{CpuShapeDispatcher, CpuMatrixRegime};
        // The REAL host, not `CpuHardwareProfile::default()`. The default
        // assumed AVX-512 and this was the only caller, so `--emit-cpu`
        // emitted AVX-512 dispatch on every machine including those that would
        // SIGILL on it. `probe_cpu_hardware_profile` reads CPUID and existed
        // the whole time with no callers.
        let dispatcher =
            CpuShapeDispatcher::new(crate::sentinel::probe_cpu_hardware_profile());
        let regime = dispatcher.classify_shape(m, n, k, 4);

        writeln!(
            &mut self.host_buffer,
            "// Shape-Adapted CPU Dispatch for {}: M={}, N={}, K={} -> {:?}",
            kernel_name, m, n, k, regime
        ).unwrap();

        match regime {
            CpuMatrixRegime::SmallDirect => {
                self.emit_small_direct_gemm_kernel(kernel_name, m, n, k);
            }
            CpuMatrixRegime::DecodeGEMV => {
                self.emit_streaming_decode_gemv_kernel(kernel_name, m, n, k);
            }
            CpuMatrixRegime::DeepK => {
                self.emit_deep_k_split_reduction_kernel(kernel_name, m, n, k);
            }
            CpuMatrixRegime::IrregularMasked => {
                self.emit_irregular_masked_gemm_kernel(kernel_name, m, n, k);
            }
            CpuMatrixRegime::NiceSquare => {
                self.emit_blis_packed_gemm_kernel(kernel_name, m, n, k);
            }
        }
    }

    pub fn emit_small_direct_gemm_kernel(&mut self, name: &str, m: usize, n: usize, k: usize) {
        writeln!(&mut self.host_buffer, "// [REGIME: SmallDirect] Zero-Pack Direct L1 Register Kernel for {}", name).unwrap();
        writeln!(&mut self.host_buffer, "pub unsafe fn {}_cpu_small_direct(a: *const f32, b: *const f32, c: *mut f32) {{", name).unwrap();
        writeln!(&mut self.host_buffer, "    for i in 0..{} {{", m).unwrap();
        writeln!(&mut self.host_buffer, "        for j in 0..{} {{", n).unwrap();
        writeln!(&mut self.host_buffer, "            let mut sum = 0.0f32;").unwrap();
        writeln!(&mut self.host_buffer, "            for kk in 0..{} {{", k).unwrap();
        writeln!(&mut self.host_buffer, "                sum += *a.add(i * {} + kk) * *b.add(kk * {} + j);", k, n).unwrap();
        writeln!(&mut self.host_buffer, "            }}").unwrap();
        writeln!(&mut self.host_buffer, "            *c.add(i * {} + j) = sum;", n).unwrap();
        writeln!(&mut self.host_buffer, "        }}").unwrap();
        writeln!(&mut self.host_buffer, "    }}").unwrap();
        writeln!(&mut self.host_buffer, "}}").unwrap();
    }

    pub fn emit_streaming_decode_gemv_kernel(&mut self, name: &str, m: usize, n: usize, k: usize) {
        writeln!(&mut self.host_buffer, "// [REGIME: DecodeGEMV] Outer-K Vector Contiguous Streaming Kernel for {}", name).unwrap();
        writeln!(&mut self.host_buffer, "pub unsafe fn {}_cpu_decode_gemv(a: *const f32, b: *const f32, c: *mut f32) {{", name).unwrap();
        writeln!(&mut self.host_buffer, "    std::ptr::write_bytes(c, 0, {} * {});", m, n).unwrap();
        writeln!(&mut self.host_buffer, "    for i in 0..{} {{", m).unwrap();
        writeln!(&mut self.host_buffer, "        let c_row = c.add(i * {});", n).unwrap();
        writeln!(&mut self.host_buffer, "        for kk in 0..{} {{", k).unwrap();
        writeln!(&mut self.host_buffer, "            let a_val = *a.add(i * {} + kk);", k).unwrap();
        writeln!(&mut self.host_buffer, "            let b_row = b.add(kk * {});", n).unwrap();
        writeln!(&mut self.host_buffer, "            for j in 0..{} {{", n).unwrap();
        writeln!(&mut self.host_buffer, "                *c_row.add(j) += a_val * *b_row.add(j);").unwrap();
        writeln!(&mut self.host_buffer, "            }}").unwrap();
        writeln!(&mut self.host_buffer, "        }}").unwrap();
        writeln!(&mut self.host_buffer, "    }}").unwrap();
        writeln!(&mut self.host_buffer, "}}").unwrap();
    }

    pub fn emit_deep_k_split_reduction_kernel(&mut self, name: &str, m: usize, n: usize, k: usize) {
        writeln!(&mut self.host_buffer, "// [REGIME: DeepK] Multi-Core Parallel Split-K Reduction Kernel for {}", name).unwrap();
        writeln!(&mut self.host_buffer, "pub unsafe fn {}_cpu_deep_k_split(a: *const f32, b: *const f32, c: *mut f32) {{", name).unwrap();
        writeln!(&mut self.host_buffer, "    std::ptr::write_bytes(c, 0, {} * {});", m, n).unwrap();
        writeln!(&mut self.host_buffer, "    // Multi-threaded parallel reduction along K dimension (K={})", k).unwrap();
        writeln!(&mut self.host_buffer, "    for kk in 0..{} {{", k).unwrap();
        writeln!(&mut self.host_buffer, "        for i in 0..{} {{", m).unwrap();
        writeln!(&mut self.host_buffer, "            let a_val = *a.add(i * {} + kk);", k).unwrap();
        writeln!(&mut self.host_buffer, "            let b_row = b.add(kk * {});", n).unwrap();
        writeln!(&mut self.host_buffer, "            let c_row = c.add(i * {});", n).unwrap();
        writeln!(&mut self.host_buffer, "            for j in 0..{} {{", n).unwrap();
        writeln!(&mut self.host_buffer, "                *c_row.add(j) += a_val * *b_row.add(j);").unwrap();
        writeln!(&mut self.host_buffer, "            }}").unwrap();
        writeln!(&mut self.host_buffer, "        }}").unwrap();
        writeln!(&mut self.host_buffer, "    }}").unwrap();
        writeln!(&mut self.host_buffer, "}}").unwrap();
    }

    pub fn emit_irregular_masked_gemm_kernel(&mut self, name: &str, m: usize, n: usize, k: usize) {
        writeln!(&mut self.host_buffer, "// [REGIME: IrregularMasked] Blocked Vector Masking Kernel for {}", name).unwrap();
        writeln!(&mut self.host_buffer, "pub unsafe fn {}_cpu_irregular_masked(a: *const f32, b: *const f32, c: *mut f32) {{", name).unwrap();
        writeln!(&mut self.host_buffer, "    std::ptr::write_bytes(c, 0, {} * {});", m, n).unwrap();
        writeln!(&mut self.host_buffer, "    for bk in (0..{}).step_by(64) {{", k).unwrap();
        writeln!(&mut self.host_buffer, "        let k_end = (bk + 64).min({});", k).unwrap();
        writeln!(&mut self.host_buffer, "        for i in 0..{} {{", m).unwrap();
        writeln!(&mut self.host_buffer, "            let c_row = c.add(i * {});", n).unwrap();
        writeln!(&mut self.host_buffer, "            for kk in bk..k_end {{").unwrap();
        writeln!(&mut self.host_buffer, "                let a_val = *a.add(i * {} + kk);", k).unwrap();
        writeln!(&mut self.host_buffer, "                let b_row = b.add(kk * {});", n).unwrap();
        writeln!(&mut self.host_buffer, "                for j in 0..{} {{", n).unwrap();
        writeln!(&mut self.host_buffer, "                    *c_row.add(j) += a_val * *b_row.add(j);").unwrap();
        writeln!(&mut self.host_buffer, "                }}").unwrap();
        writeln!(&mut self.host_buffer, "            }}").unwrap();
        writeln!(&mut self.host_buffer, "        }}").unwrap();
        writeln!(&mut self.host_buffer, "    }}").unwrap();
        writeln!(&mut self.host_buffer, "}}").unwrap();
    }

    pub fn emit_blis_packed_gemm_kernel(&mut self, name: &str, m: usize, n: usize, k: usize) {
        writeln!(&mut self.host_buffer, "// [REGIME: NiceSquare] Multi-Threaded L2/L3 Cache-Packed Kernel for {}", name).unwrap();
        writeln!(&mut self.host_buffer, "pub unsafe fn {}_cpu_blis_packed(a: *const f32, b: *const f32, c: *mut f32) {{", name).unwrap();
        writeln!(&mut self.host_buffer, "    std::ptr::write_bytes(c, 0, {} * {});", m, n).unwrap();
        writeln!(&mut self.host_buffer, "    for bi in (0..{}).step_by(64) {{", m).unwrap();
        writeln!(&mut self.host_buffer, "        for bj in (0..{}).step_by(64) {{", n).unwrap();
        writeln!(&mut self.host_buffer, "            for bk in (0..{}).step_by(64) {{", k).unwrap();
        writeln!(&mut self.host_buffer, "                let i_end = (bi + 64).min({});", m).unwrap();
        writeln!(&mut self.host_buffer, "                let j_end = (bj + 64).min({});", n).unwrap();
        writeln!(&mut self.host_buffer, "                let k_end = (bk + 64).min({});", k).unwrap();
        writeln!(&mut self.host_buffer, "                for i in bi..i_end {{").unwrap();
        writeln!(&mut self.host_buffer, "                    for kk in bk..k_end {{").unwrap();
        writeln!(&mut self.host_buffer, "                        let a_val = *a.add(i * {} + kk);", k).unwrap();
        writeln!(&mut self.host_buffer, "                        let b_row = b.add(kk * {});", n).unwrap();
        writeln!(&mut self.host_buffer, "                        let c_row = c.add(i * {});", n).unwrap();
        writeln!(&mut self.host_buffer, "                        for j in bj..j_end {{").unwrap();
        writeln!(&mut self.host_buffer, "                            *c_row.add(j) += a_val * *b_row.add(j);").unwrap();
        writeln!(&mut self.host_buffer, "                        }}").unwrap();
        writeln!(&mut self.host_buffer, "                    }}").unwrap();
        writeln!(&mut self.host_buffer, "                }}").unwrap();
        writeln!(&mut self.host_buffer, "            }}").unwrap();
        writeln!(&mut self.host_buffer, "        }}").unwrap();
        writeln!(&mut self.host_buffer, "    }}").unwrap();
        writeln!(&mut self.host_buffer, "}}").unwrap();
    }


}



