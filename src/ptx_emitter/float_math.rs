//! The float functions (`crate::float_math`: `sqrt`, `fma`, `exp`, `log`,
//! `sin`, `cos`, `pow` on `F32` and `F64`) and the 64-bit word built-ins
//! (`crate::intrinsics::word_op`) on the PTX backend.
//!
//! `sqrt` is `sqrt.rn` and `fma` is `fma.rn`, neither with `.ftz`: one
//! rounding to nearest, subnormal numbers kept, on every GPU. The rest are
//! the integer-only Y functions of `stdlib/math.ysu`, each written once per
//! module as a `.func` that the kernels call with the bits of the arguments;
//! ptxas keeps such a call a call, so a kernel with ten `exp`s holds one
//! body. A library function that is not one of the entry points
//! ([`is_module_function`]) is inlined into the ones that call it, as a
//! `@reproducible` function is into a kernel.
use super::{HardwareProfile, PtxEmitter, ScalarTy};
use crate::ast::{CachePolicyAttr, Expr, FuncDecl, Span, Type, UnaryOp};
use crate::float_math::{
    arg_type, arity, in_library, literal_arg, meaning, print_refusal, print_type, symbol, Arg, Meaning, FMA_MARK,
};
use crate::reproducible::Fw;
use std::fmt::Write;

/// Whether the library function `name` is a `.func` of the module: the entry
/// points `__y_NAME_f64` / `__y_NAME_f32`, and the slow paths, which end in
/// `_slow`.
pub(crate) fn is_module_function(name: &str) -> bool {
    name.starts_with("__y_") && (name.ends_with("_f64") || name.ends_with("_f32") || name.ends_with("_slow"))
}

fn scalar(t: Fw) -> ScalarTy {
    if t == Fw::F32 {
        ScalarTy::F32
    } else {
        ScalarTy::F64
    }
}

impl PtxEmitter {
    /// What a call of `name` with `args` computes, if `name` is a float
    /// function that the program does not define itself; from the arguments'
    /// form and the types this kernel's names have.
    pub(super) fn float_meaning(&self, name: &str, args: &[Expr]) -> Option<Result<Meaning, String>> {
        if arity(name).is_none() || self.iv_user_fns.contains(name) {
            return None;
        }
        let kinds: Vec<Arg> = args.iter().map(|a| self.float_arg(a)).collect();
        Some(meaning(name, &kinds))
    }

    fn arg_of(t: ScalarTy) -> Arg {
        match t {
            ScalarTy::F32 => Arg::Float(Fw::F32),
            ScalarTy::F64 => Arg::Float(Fw::F64),
            other => Arg::Other(format!("`{}`", other.name())),
        }
    }

    fn float_arg(&self, e: &Expr) -> Arg {
        let named = |t: &Type| match t {
            Type::Primitive(n, _) | Type::Ident(n, _) => Arg::of_type_name(n),
            _ => Arg::Unknown,
        };
        arg_type(e, &|e| match e {
            Expr::Ident(n, _) if self.iv_vars.contains_key(n) => Arg::Interval,
            Expr::Ident(n, _) if self.tri_vars.contains_key(n) => Arg::Other("`Tribool`".into()),
            // An integer register without a recorded type is some 32-bit
            // integer (`ty_of`).
            Expr::Ident(n, _) => match self.variables.get(n) {
                Some(r) if r.starts_with('%') => Self::arg_of(self.ty_of(r)),
                _ => Arg::Unknown,
            },
            Expr::Cast { ty, .. } => named(ty),
            Expr::Index { base, .. } => match (self.elem_ty_of(base), self.local_array_of(base)) {
                (_, Some(a)) => Self::arg_of(a.elem),
                (Some(t), None) => Self::arg_of(t),
                (None, None) => Arg::Unknown,
            },
            Expr::Call { func, args, .. } => {
                let Expr::Ident(name, _) = &**func else { return Arg::Unknown };
                if let Some(m) = self.float_meaning(name, args) {
                    return match m {
                        Ok(Meaning::Interval) => Arg::Interval,
                        Ok(Meaning::Float(t)) => Arg::Float(t),
                        Ok(Meaning::Open) | Err(_) => Arg::Unknown,
                    };
                }
                if let Some(f) = self.reproducible_fns.get(name).or_else(|| self.error_bound_fns.get(name)) {
                    return f.ret_ty.as_ref().map_or(Arg::Unknown, named);
                }
                match crate::intrinsics::exact_signature(name) {
                    Some((_, to)) if !self.iv_user_fns.contains(name) => Arg::of_type_name(to),
                    _ => match crate::interval::builtin_signature(name) {
                        Some((_, r)) if !self.iv_user_fns.contains(name) => Arg::of_type_name(r),
                        _ => Arg::Unknown,
                    },
                }
            }
            _ => Arg::Unknown,
        })
    }

    /// The arguments of a float function: what each one is, and its register.
    /// A literal gets none: `float_values` writes it, once the type is known.
    /// `None` when an argument is already refused.
    fn float_operands(
        &mut self,
        args: &[Expr],
        cache_policy: Option<&CachePolicyAttr>,
        hw: &HardwareProfile,
    ) -> Option<(Vec<Arg>, Vec<Option<String>>)> {
        let mut kinds = Vec::new();
        let mut regs = Vec::new();
        for a in args {
            if let Some(l) = literal_arg(a) {
                kinds.push(l);
                regs.push(None);
                continue;
            }
            // The element of an F16, BF16 or FP8 buffer is loaded into an F32
            // register: its type refuses it, not the register's.
            let kind = self.float_arg(a);
            let v = self.emit_expr(a, cache_policy, hw);
            if v.is_empty() {
                return None;
            }
            kinds.push(match kind {
                Arg::Unknown if v.starts_with(Self::V4_TAG) => Arg::Other("four values".into()),
                Arg::Unknown => Self::arg_of(self.ty_of(&v)),
                k => k,
            });
            regs.push(Some(v));
        }
        Some((kinds, regs))
    }

    /// The arguments' values in registers of type `t`.
    fn float_values(
        &mut self,
        name: &str,
        args: &[Expr],
        regs: Vec<Option<String>>,
        t: Fw,
        cache_policy: Option<&CachePolicyAttr>,
        hw: &HardwareProfile,
    ) -> Option<Vec<String>> {
        let st = scalar(t);
        let mut vals = Vec::new();
        for (a, r) in args.iter().zip(regs) {
            let v = match r {
                Some(v) => v,
                None => self.emit_expr(a, cache_policy, hw),
            };
            if v.is_empty() {
                return None;
            }
            let v = self.emit_convert(&v, st);
            if self.ty_of(&v) != st {
                let what = format!("`{name}` of a value this backend does not hold as {}", t.name());
                self.unsupported_expr(&what, &a.span());
                return None;
            }
            vals.push(v);
        }
        Some(vals)
    }

    /// The bits of the values `vals` of type `t`, in word registers.
    fn float_words(&mut self, vals: &[String], t: Fw) -> Vec<(u32, String)> {
        let (bits, word) = if t == Fw::F32 { (32, ScalarTy::U32) } else { (64, ScalarTy::U64) };
        vals.iter()
            .map(|v| {
                let w = self.alloc_ty(word);
                writeln!(&mut self.ptx_buffer, "    mov.b{bits} {w}, {v};").unwrap();
                (bits, w)
            })
            .collect()
    }

    /// `print_f32(x)` or `print_f64(x)`: the library writes the text and
    /// prints it, in one `vprintf`, so texts of two threads do not mix.
    pub(super) fn emit_float_print(
        &mut self,
        name: &str,
        args: &[Expr],
        span: &Span,
        cache_policy: Option<&CachePolicyAttr>,
        hw: &HardwareProfile,
    ) {
        let Some(t) = print_type(name) else { return };
        let Some((kinds, regs)) = self.float_operands(args, cache_policy, hw) else { return };
        if let Some(why) = print_refusal(name, &kinds) {
            self.emit_errors.push(format!("[PTX] line {}: {why}", span.line));
            return;
        }
        let Some(vals) = self.float_values(name, args, regs, t, cache_policy, hw) else { return };
        let words = self.float_words(&vals, t);
        self.emit_library_call(&symbol("print", t), &words, ScalarTy::U64);
    }

    /// `PUTS`: one `vprintf("%s")` of the text in the local array `text`
    /// names.
    pub(super) fn emit_library_puts(&mut self, text: Option<&Expr>, span: &Span) {
        let array = match text {
            Some(Expr::UnaryOp { op: UnaryOp::Ref { .. }, operand, .. }) => self.local_array_of(operand),
            _ => None,
        };
        let Some(array) = array else {
            self.unsupported_expr("the compiler's math library: a text that is not a local array", span);
            return;
        };
        let p = self.alloc_ty(ScalarTy::U64);
        writeln!(&mut self.ptx_buffer, "    mov.u64 {p}, {};\n    cvta.local.u64 {p}, {p};", array.sym).unwrap();
        self.emit_runtime_call("__y_print_text", &[(64, p)]);
    }

    /// The value of a float function's call, in a register of its type.
    pub(super) fn emit_float_call(
        &mut self,
        name: &str,
        args: &[Expr],
        span: &Span,
        cache_policy: Option<&CachePolicyAttr>,
        hw: &HardwareProfile,
    ) -> String {
        let Some((kinds, regs)) = self.float_operands(args, cache_policy, hw) else { return "".into() };
        let t = match meaning(name, &kinds) {
            Ok(Meaning::Float(t)) => t,
            Ok(_) => {
                self.unsupported_expr(&format!("`{name}` of arguments whose type is not known here"), span);
                return "".into();
            }
            Err(why) => {
                self.emit_errors.push(format!("[PTX] line {}: {why}", span.line));
                return "".into();
            }
        };
        let st = scalar(t);
        let Some(vals) = self.float_values(name, args, regs, t, cache_policy, hw) else { return "".into() };
        if in_library(name) {
            let (bits, word) = if t == Fw::F32 { (32, ScalarTy::U32) } else { (64, ScalarTy::U64) };
            let words = self.float_words(&vals, t);
            let r = self.emit_library_call(&symbol(name, t), &words, word);
            let out = self.alloc_ty(st);
            writeln!(&mut self.ptx_buffer, "    mov.b{bits} {out}, {r};").unwrap();
            return out;
        }
        let out = self.alloc_ty(st);
        let mark = if name == "fma" { format!(" // {FMA_MARK}") } else { String::new() };
        writeln!(&mut self.ptx_buffer, "    {name}.rn.{} {out}, {};{mark}", st.arith(), vals.join(", ")).unwrap();
        out
    }

    /// `mul_hi_u64(a, b)` is `mul.hi.u64`; `clz_u64(x)` is `clz.b64`, whose
    /// 32-bit count is widened.
    pub(super) fn emit_word_op(
        &mut self,
        name: &str,
        args: &[Expr],
        cache_policy: Option<&CachePolicyAttr>,
        hw: &HardwareProfile,
    ) -> String {
        let mut v = Vec::new();
        for a in args {
            let r = self.emit_expr(a, cache_policy, hw);
            if r.is_empty() {
                return "".into();
            }
            let have = self.reg_ty.get(&r).copied();
            if !matches!(have, Some(ScalarTy::U64 | ScalarTy::I64)) {
                self.unsupported_expr(
                    &format!(
                        "`{name}` of an operand this backend holds as {} (it takes a U64); bind it to a typed \
                         `let` first",
                        have.map_or("an untyped value".to_string(), |h| format!("{h:?}"))
                    ),
                    &a.span(),
                );
                return "".into();
            }
            v.push(r);
        }
        let out = self.alloc_ty(ScalarTy::U64);
        if name == "mul_hi_u64" {
            writeln!(&mut self.ptx_buffer, "    mul.hi.u64 {out}, {}, {};", v[0], v[1]).unwrap();
        } else {
            let count = self.alloc_ty(ScalarTy::U32);
            writeln!(&mut self.ptx_buffer, "    clz.b64 {count}, {};\n    cvt.u64.u32 {out}, {count};", v[0]).unwrap();
        }
        out
    }

    /// `(result) name (parameters)` of a library function, as PTX writes it.
    fn library_signature(f: &FuncDecl) -> Result<String, String> {
        let slot = |t: &Type| match Self::rp_scalar(t) {
            Some(t) if !t.is_float() => Ok(if t.is_64() { 64 } else { 32 }),
            _ => Err(format!("the compiler's math library: `{}` takes or returns something other than a word", f.name)),
        };
        let ret = f.ret_ty.as_ref().ok_or_else(|| format!("the compiler's math library: `{}` returns nothing", f.name))?;
        let mut params = Vec::new();
        for (i, p) in f.params.iter().enumerate() {
            params.push(format!(".param .b{} __y_p{i}", slot(&p.ty)?));
        }
        Ok(format!(".func (.param .b{} __y_r) {}({})", slot(ret)?, f.name, params.join(", ")))
    }

    /// A call of the library's `.func` `name`: arguments and result are
    /// words.
    fn emit_library_call(&mut self, name: &str, args: &[(u32, String)], ret: ScalarTy) -> String {
        if !self.float_library.iter().any(|f| f == name) {
            // Declared before the kernel that calls it, defined at the end of
            // the module (`emit_float_library`).
            let head = crate::float_math::closure(&[name.to_string()]).and_then(|fs| {
                let f = fs.iter().find(|f| f.name == name).expect("closure holds what it was asked for");
                Self::library_signature(f)
            });
            match head {
                Ok(h) => self.pending_module_items.push(format!("{h};")),
                Err(e) => {
                    self.emit_errors.push(format!("[PTX] {e}"));
                    return "".into();
                }
            }
            self.float_library.push(name.to_string());
        }
        let out = self.alloc_ty(ret);
        let bits = if ret.is_64() { 64 } else { 32 };
        let b = &mut self.ptx_buffer;
        writeln!(b, "    {{").unwrap();
        for (i, (bits, r)) in args.iter().enumerate() {
            writeln!(b, "    .param .b{bits} __y_c{i};\n    st.param.b{bits} [__y_c{i}], {r};").unwrap();
        }
        let names: Vec<String> = (0..args.len()).map(|i| format!("__y_c{i}")).collect();
        writeln!(
            b,
            "    .param .b{bits} __y_cr;\n    call (__y_cr), {name}, ({});\n    ld.param.b{bits} {out}, [__y_cr];\n    }}",
            names.join(", ")
        )
        .unwrap();
        out
    }

    /// A call, inside the library, of a function that is a `.func` of its
    /// own.
    pub(super) fn emit_library_inner_call(&mut self, f: &FuncDecl, args: &[Expr], span: &Span, hw: &HardwareProfile) -> String {
        let mut words = Vec::new();
        for (a, p) in args.iter().zip(&f.params) {
            let Some(t) = Self::rp_scalar(&p.ty) else {
                self.unsupported_expr(&format!("parameter `{}` of `{}`", p.name, f.name), span);
                return "".into();
            };
            let v = self.emit_expr(a, None, hw);
            if v.is_empty() {
                return "".into();
            }
            words.push((if t.is_64() { 64 } else { 32 }, self.emit_convert(&v, t)));
        }
        match f.ret_ty.as_ref().and_then(Self::rp_scalar) {
            Some(t) if args.len() == f.params.len() => self.emit_library_call(&f.name, &words, t),
            _ => {
                self.unsupported_expr(&format!("this call of `{}`", f.name), span);
                "".into()
            }
        }
    }

    /// The library functions the module's calls reach, after its kernels.
    /// Their names start with `__y_`, which no program's may when it uses
    /// them. No line information: their lines are not the program's.
    pub(super) fn emit_float_library(&mut self, hw: &HardwareProfile) {
        if self.float_library.is_empty() {
            return;
        }
        let functions = match crate::float_math::closure(&self.float_library) {
            Ok(f) => f,
            Err(e) => {
                self.emit_errors.push(format!("[PTX] {e}"));
                return;
            }
        };
        if let Some(f) = functions.iter().find(|f| self.iv_user_fns.contains(&f.name)) {
            self.emit_errors.push(format!(
                "[PTX] this program defines a function named `{}`, a name of the compiler's own (they start with \
                 `__y_`); rename it",
                f.name
            ));
            return;
        }
        // Inside the library, a name is the library's or a built-in's, never
        // the program's.
        let own = std::mem::take(&mut self.reproducible_fns);
        let own_eb = std::mem::take(&mut self.error_bound_fns);
        let own_names = std::mem::take(&mut self.iv_user_fns);
        let lines = self.line_info.take();
        let debug = self.ptx_debug.take();
        for f in &functions {
            self.reproducible_fns.insert(f.name.clone(), f.clone());
        }
        for f in functions.iter().filter(|f| is_module_function(&f.name)) {
            self.emit_library_function(f, hw);
        }
        self.reproducible_fns = own;
        self.error_bound_fns = own_eb;
        self.iv_user_fns = own_names;
        self.line_info = lines;
        self.ptx_debug = debug;
    }

    fn emit_library_function(&mut self, f: &FuncDecl, hw: &HardwareProfile) {
        let head = match Self::library_signature(f) {
            Ok(h) => h,
            Err(e) => {
                self.emit_errors.push(format!("[PTX] {e}"));
                return;
            }
        };
        self.reset_body_state();
        let outer = std::mem::take(&mut self.ptx_buffer);
        // The parameters under names no source can spell, so the inliner's
        // arguments are not the function's own bindings.
        let mut args = Vec::new();
        for (i, p) in f.params.iter().enumerate() {
            let t = Self::rp_scalar(&p.ty).expect("library_signature took it");
            let r = self.alloc_ty(t);
            writeln!(&mut self.ptx_buffer, "    ld.param.b{} {r}, [__y_p{i}];", if t.is_64() { 64 } else { 32 }).unwrap();
            let name = format!("parameter {i}");
            self.variables.insert(name.clone(), r);
            args.push(Expr::Ident(name, f.span.clone()));
        }
        let r = self.emit_reproducible_call(f, &args, &f.span, hw);
        let bits = if self.ty_of(&r).is_64() { 64 } else { 32 };
        writeln!(&mut self.ptx_buffer, "    st.param.b{bits} [__y_r], {r};\n    ret;").unwrap();
        let body = std::mem::replace(&mut self.ptx_buffer, outer);
        for item in std::mem::take(&mut self.pending_module_items) {
            writeln!(&mut self.ptx_buffer, "{item}").unwrap();
        }
        writeln!(&mut self.ptx_buffer, "{head}\n{{").unwrap();
        self.write_register_declarations();
        self.ptx_buffer.push_str(&body);
        writeln!(&mut self.ptx_buffer, "}}").unwrap();
    }
}
