//! The float functions (`crate::float_math`: `sqrt`, `fma`, `exp`, `log`,
//! `sin`, `cos`, `pow` on `F32` and `F64`) and the 64-bit word built-ins
//! (`crate::intrinsics::word_op`) on the LLVM backend and the JIT.
//!
//! `sqrt` and `fma` are `llvm.sqrt` and `llvm.fma` with no fast-math flag:
//! `sqrtss` / `sqrtsd`, and `vfmadd` where the target has it, the C library's
//! `fma` / `fmaf` where it does not (`--portable`), which round correctly
//! too. `llvm.fma` is the fused operation itself, not `llvm.fmuladd`, which
//! may round twice. The rest are calls of the integer-only Y functions of
//! `stdlib/math.ysu`, compiled into the module when used, on the bits of the
//! arguments.
use super::LlvmEmitter;
use crate::ast::Expr;
use crate::float_math::{
    arg_type, arity, in_library, meaning, print_refusal, print_type, symbol, Arg, Meaning, FMA_MARK,
    UNDECIDED, UNDECIDED_MESSAGE,
};
use crate::reproducible::Fw;
use std::fmt::Write;

/// The intrinsics these lower to, with their declarations.
pub(super) const INTRINSICS: &[(&str, &str)] = &[
    ("llvm.sqrt.f32", "declare float @llvm.sqrt.f32(float)"),
    ("llvm.sqrt.f64", "declare double @llvm.sqrt.f64(double)"),
    ("llvm.fma.f32", "declare float @llvm.fma.f32(float, float, float)"),
    ("llvm.fma.f64", "declare double @llvm.fma.f64(double, double, double)"),
    ("llvm.ctlz.i64", "declare i64 @llvm.ctlz.i64(i64, i1 immarg)"),
];

impl LlvmEmitter {
    /// What a call of `name` with `args` computes, if `name` is a float
    /// function that the program does not define itself.
    pub(super) fn float_meaning(&self, name: &str, args: &[Expr]) -> Option<Result<Meaning, String>> {
        if arity(name).is_none() || self.fn_llvm_params.contains_key(name) {
            return None;
        }
        let kinds: Vec<Arg> = args.iter().map(|a| self.float_arg(a)).collect();
        Some(meaning(name, &kinds))
    }

    /// `e` as an argument of a float function, by its Y type: `x * 2.0` with
    /// `x` an F32 is an F32, though this backend computes it in F64.
    fn float_arg(&self, e: &Expr) -> Arg {
        arg_type(e, &|e| {
            if let Expr::Call { func, args, .. } = e {
                let name = self.emit_call_target(func);
                match self.float_meaning(&name, args) {
                    Some(Ok(Meaning::Interval)) => return Arg::Interval,
                    Some(Ok(Meaning::Float(t))) => return Arg::Float(t),
                    Some(Ok(Meaning::Open) | Err(_)) => return Arg::Unknown,
                    None => {}
                }
            }
            let ast = self.infer_ast_type(e);
            if ast != "Unknown" {
                return Arg::of_type_name(&ast);
            }
            match self.infer_type(e).as_str() {
                "float" => Arg::Float(Fw::F32),
                "double" => Arg::Float(Fw::F64),
                other => Arg::Other(format!("a value this backend holds as `{other}`")),
            }
        })
    }

    fn note_intrinsic(&mut self, name: &str) {
        if !self.called_functions.iter().any(|f| f == name) {
            self.called_functions.push(name.to_string());
        }
    }

    /// Declares those of `INTRINSICS` the module calls.
    pub(super) fn declare_float_intrinsics(&mut self) {
        for (name, declaration) in INTRINSICS {
            if self.called_functions.iter().any(|f| f == name) {
                self.wln(declaration);
            }
        }
    }

    /// The value of `e` as a `t`: its bits' LLVM type and its bits.
    fn emit_float_bits(&mut self, e: &Expr, t: Fw) -> (&'static str, String) {
        let (ty, bits) = if t == Fw::F32 { ("float", "i32") } else { ("double", "i64") };
        let from = self.infer_type(e);
        let v = self.emit_expr(e, None, Some(ty.to_string()));
        let v = self.emit_coerce_from(&v, &from, ty, false);
        let w = self.fresh_tmp();
        writeln!(&mut self.output, "  {w} = bitcast {ty} {v} to {bits}").unwrap();
        (bits, w)
    }

    /// `print_f32(x)` or `print_f64(x)`: the library writes the text and
    /// prints it.
    pub(super) fn emit_float_print(&mut self, name: &str, args: &[Expr], line: usize) {
        let kinds: Vec<Arg> = args.iter().map(|a| self.float_arg(a)).collect();
        let why = match kinds.as_slice() {
            [Arg::Unknown] => Some(format!(
                "the type of `{name}`'s argument is not known here; bind it to a typed `let` first"
            )),
            k => print_refusal(name, k),
        };
        let (Some(t), None) = (print_type(name), &why) else {
            self.emit_errors.push(format!("[LLVM host backend] line {line}: {}", why.unwrap_or_default()));
            return;
        };
        let (bits, w) = self.emit_float_bits(&args[0], t);
        let f = symbol("print", t);
        if !self.float_library.contains(&f) {
            self.float_library.push(f.clone());
        }
        let r = self.fresh_tmp();
        writeln!(&mut self.output, "  {r} = call i64 @{f}({bits} {w})").unwrap();
    }

    /// `PUTS`: the C library prints the text, and flushes it, as `print_int`
    /// does.
    pub(super) fn emit_library_puts(&mut self, text: &Expr) {
        let p = self.emit_expr(text, None, Some("ptr".into()));
        let fmt = self.register_string("%s");
        let (a, b) = (self.fresh_tmp(), self.fresh_tmp());
        writeln!(
            &mut self.output,
            "  {a} = call i32 (ptr, ...) @printf(ptr {fmt}, ptr {p})\n  {b} = call i32 @fflush(ptr null)"
        )
        .unwrap();
        self.needs_fflush = true;
    }

    /// The value of a float function's call, an LLVM `float` or `double`.
    pub(super) fn emit_float_call(&mut self, name: &str, args: &[Expr], line: usize) -> String {
        let refuse = |e: &mut Self, why: &str| {
            e.emit_errors.push(format!("[LLVM host backend] line {line}: {why}"));
            "0.0".to_string()
        };
        let t = match self.float_meaning(name, args) {
            Some(Ok(Meaning::Float(t))) => t,
            Some(Err(why)) => return refuse(self, &why),
            _ => {
                return refuse(
                    self,
                    &format!("the type of `{name}`'s argument is not known here; bind it to a typed `let` first"),
                )
            }
        };
        let (ty, bits) = if t == Fw::F32 { ("float", "i32") } else { ("double", "i64") };
        // Without FMA instructions `llvm.fma` calls the C library's function,
        // and a function of the program with its name would be called instead.
        let libm = if t == Fw::F32 { "fmaf" } else { "fma" };
        if name == "fma" && self.fn_llvm_params.contains_key(libm) {
            return refuse(
                self,
                &format!(
                    "this program defines a function named `{libm}`, the name of the C library function that \
                     `fma` uses on a CPU without FMA instructions; rename it"
                ),
            );
        }
        if in_library(name) {
            let words: Vec<String> = args
                .iter()
                .map(|a| {
                    let (bits, w) = self.emit_float_bits(a, t);
                    format!("{bits} {w}")
                })
                .collect();
            let f = symbol(name, t);
            if !self.float_library.contains(&f) {
                self.float_library.push(f.clone());
            }
            let r = self.fresh_tmp();
            writeln!(&mut self.output, "  {r} = call {bits} @{f}({})", words.join(", ")).unwrap();
            let out = self.fresh_tmp();
            writeln!(&mut self.output, "  {out} = bitcast {bits} {r} to {ty}").unwrap();
            return out;
        }
        let mut vals = Vec::new();
        for a in args {
            let from = self.infer_type(a);
            let v = self.emit_expr(a, None, Some(ty.to_string()));
            vals.push(self.emit_coerce_from(&v, &from, ty, false));
        }
        let intrinsic = format!("llvm.{name}.{}", if t == Fw::F32 { "f32" } else { "f64" });
        self.note_intrinsic(&intrinsic);
        let out = self.fresh_tmp();
        let list: Vec<String> = vals.iter().map(|v| format!("{ty} {v}")).collect();
        let mark = if name == "fma" { format!(" ; {FMA_MARK}") } else { String::new() };
        writeln!(&mut self.output, "  {out} = call {ty} @{intrinsic}({}){mark}", list.join(", ")).unwrap();
        out
    }

    /// `mul_hi_u64(a, b)`, the high half of the 128-bit product, which LLVM
    /// compiles to one `mul`; `clz_u64(x)`, `llvm.ctlz` with 64 for 0.
    pub(super) fn emit_word_op(&mut self, name: &str, args: &[Expr]) -> String {
        let n = crate::intrinsics::word_op(name).unwrap_or(0);
        if args.len() != n {
            self.emit_errors
                .push(format!("[LLVM host backend] `{name}` takes {n} U64 argument(s), got {}", args.len()));
            return "0".into();
        }
        let mut v = Vec::new();
        for a in args {
            let lowered = self.infer_type(a);
            if lowered != "i64" {
                self.emit_errors.push(format!(
                    "[LLVM host backend] an operand of `{name}` lowers to `{lowered}`, not `i64`; bind it to a \
                     typed `let` first"
                ));
                return "0".into();
            }
            v.push(self.emit_expr(a, None, Some("i64".into())));
        }
        if name == "clz_u64" {
            self.note_intrinsic("llvm.ctlz.i64");
            let out = self.fresh_tmp();
            writeln!(&mut self.output, "  {out} = call i64 @llvm.ctlz.i64(i64 {}, i1 false)", v[0]).unwrap();
            return out;
        }
        let [a, b, p, h, out] = std::array::from_fn(|_| self.fresh_tmp());
        writeln!(
            &mut self.output,
            "  {a} = zext i64 {} to i128\n  {b} = zext i64 {} to i128\n  {p} = mul nuw i128 {a}, {b}\n  \
             {h} = lshr i128 {p}, 64\n  {out} = trunc i128 {h} to i64",
            v[0], v[1]
        )
        .unwrap();
        out
    }

    /// The functions of `stdlib/math.ysu` the module's calls reach, after the
    /// program's own: internal to the module, with no debug information
    /// (their lines are not the program's).
    pub(super) fn emit_float_library(&mut self) {
        let used = std::mem::take(&mut self.float_library);
        if used.is_empty() {
            return;
        }
        let functions = match crate::float_math::closure(&used) {
            Ok(f) => f,
            Err(e) => {
                self.emit_errors.push(format!("[LLVM host backend] {e}"));
                return;
            }
        };
        for f in &functions {
            if self.fn_llvm_params.contains_key(&f.name) {
                self.emit_errors.push(format!(
                    "[LLVM host backend] this program defines a function named `{}`, a name of the compiler's own \
                     (they start with `__y_`); rename it",
                    f.name
                ));
                return;
            }
        }
        // Inside the library a name is the library's or a built-in's: a
        // program's own `clz_u64` is not called from here.
        let own = std::mem::take(&mut self.fn_llvm_params);
        for f in &functions {
            self.register_signature(f);
            self.reproducible_fns.insert(f.name.clone());
        }
        let debug = self.debug.take();
        let linkage = std::mem::replace(&mut self.local_linkage, true);
        self.in_float_library = true;
        for f in &functions {
            self.emit_func(f);
        }
        self.in_float_library = false;
        self.local_linkage = linkage;
        self.debug = debug;
        self.fn_llvm_params.extend(own);
        if self.output.contains(&format!("@{UNDECIDED}()")) {
            writeln!(
                &mut self.output,
                "@.y_math_undecided = private unnamed_addr constant [{} x i8] c\"{}\\00\"\n\
                 define internal void @{UNDECIDED}() cold noreturn noinline {{\nentry:\n  \
                 %p = call i32 (ptr, ...) @printf(ptr @.y_math_undecided)\n  \
                 call void @exit(i32 1)\n  unreachable\n}}",
                UNDECIDED_MESSAGE.len() + 1,
                crate::cpu_gemm::llvm_escape(UNDECIDED_MESSAGE)
            )
            .unwrap();
        }
    }
}
