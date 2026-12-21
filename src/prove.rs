//! `prove` blocks: a statement `lhs REL rhs` (REL one of `>`, `>=`, `<`, `<=`)
//! about every point of a box, proved when the program is compiled.
//!
//! ```ysu
//! prove pos: forall x in [-1, 2], y in [0, 1] {
//!     let t = x * y;
//!     x * x - t + 1 > 0
//! }
//! ```
//!
//! The box is split in two, again and again, until interval evaluation
//! decides the statement on every piece: the low end of `lhs - rhs` above 0
//! for `>`, at least 0 for `>=`, and the high end below 0 or at most 0 for `<`
//! and `<=`. Each piece is evaluated by a Y program this module writes and
//! compiles with the ordinary pipeline, so the arithmetic is Y's own
//! (`src/interval/ops.rs`, checked bit for bit against an exact oracle by
//! `tests/interval.rs`): a host function under the CPU JIT, called from every
//! CPU thread, and the same body as a kernel on the GPU. The two give the same
//! bits, so the split tree, and so the certificate, does not depend on which
//! of them evaluated a piece.
//!
//! The answer is "proved" only when every piece is decided. A piece that is
//! not decided within the limits (`--prove-depth=`, `--prove-boxes=`,
//! `--prove-seconds=`), or that cannot be split, makes it "not proved", naming
//! that piece. A piece whose bound decides the opposite relation makes it
//! "false": every piece meets the domain (see `prove`), so there is a point of
//! the domain where the statement fails. Either one stops the compile.
//!
//! A proved statement writes a certificate beside the program
//! (`<program>.<name>.ycert`): the statement as written, the root box, the
//! split tree with every end an exact dyadic number, and each leaf's bound on
//! `lhs - rhs`, with the bound of each square root (which has no exact
//! rational value). `tools/ycert_check.py`, which shares no code with this
//! module, reads the statement from the program itself and checks the
//! certificate in exact rational arithmetic.
//!
//! A statement may also use `exp`, `log`, `sin`, `cos`, `tan` and `pi()`
//! (`src/interval/elementary.rs`). None has an exact rational value either,
//! so each leaf stores their bounds beside the square roots', and the checker
//! checks each one against the argument it computes exactly, with
//! enclosures of its own. Such a statement's certificate is version 2
//! (`ycert 2`, `bounds N` where version 1 has `sqrts N`); a statement without
//! them keeps version 1, byte for byte as before.

use crate::ast::{Item, ProveDecl, ProveExpr, ProveRel, Program};

pub mod lean;
use std::collections::HashMap;
use std::io::Write;
use std::sync::Mutex;
use std::time::Instant;

/// When a piece left undecided stops the proof.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    /// Splits from the whole box to a piece.
    pub depth: u32,
    /// Pieces evaluated, the whole box included.
    pub boxes: u64,
    /// Seconds from the start of the proof, read before each round.
    pub seconds: f64,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { depth: 128, boxes: 1_000_000, seconds: 60.0 }
    }
}

/// Which processors evaluate the pieces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Devices {
    Cpu,
    Gpu,
    Both,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    pub limits: Limits,
    /// `None`: the CPU threads, and the GPU as well for large rounds when one
    /// is found.
    pub devices: Option<Devices>,
    /// CPU threads; 0 for one per hardware thread.
    pub threads: usize,
    pub split: Split,
    /// Also write each proved statement as a Lean theorem (`--prove-lean`).
    pub lean: bool,
}

/// Which side of a piece is split.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    /// Each side is tried, and the split whose worse half has the better
    /// bound is kept (`--prove-split=best`).
    Best,
    /// The widest side (`--prove-split=widest`).
    Widest,
}

impl Default for Options {
    fn default() -> Self {
        Options { limits: Limits::default(), devices: None, threads: 0, split: Split::Best, lean: false }
    }
}

/// The command line's `--prove-...=` options, and whether any was given.
pub fn options_from_args(args: &[String]) -> Result<(Options, Vec<String>), String> {
    let mut o = Options::default();
    let mut given = Vec::new();
    for a in args {
        let Some(rest) = a.strip_prefix("--prove-") else { continue };
        if rest == "lean" {
            o.lean = true;
            given.push(a.clone());
            continue;
        }
        if rest.starts_with("lean=") {
            return Err(format!("{a}: --prove-lean takes no value"));
        }
        let Some((key, value)) = rest.split_once('=') else {
            return Err(format!("{a}: write it as --prove-{rest}=VALUE"));
        };
        let bad = |what: &str| format!("{a}: the value must be {what}");
        match key {
            "depth" => {
                o.limits.depth = value.parse().ok().filter(|&d: &u32| d >= 1)
                    .ok_or_else(|| bad("a whole number 1 or more"))?
            }
            "boxes" => {
                o.limits.boxes = value.parse().ok().filter(|&b: &u64| b >= 1)
                    .ok_or_else(|| bad("a whole number 1 or more"))?
            }
            "seconds" => {
                o.limits.seconds = value.parse().ok().filter(|s: &f64| s.is_finite() && *s > 0.0)
                    .ok_or_else(|| bad("a number of seconds above 0"))?
            }
            "on" => {
                o.devices = Some(match value {
                    "cpu" => Devices::Cpu,
                    "gpu" => Devices::Gpu,
                    "both" => Devices::Both,
                    _ => return Err(bad("cpu, gpu or both")),
                })
            }
            "split" => {
                o.split = match value {
                    "best" => Split::Best,
                    "widest" => Split::Widest,
                    _ => return Err(bad("best or widest")),
                }
            }
            "threads" => {
                o.threads = value.parse().ok().filter(|&t: &usize| t >= 1)
                    .ok_or_else(|| bad("a whole number 1 or more"))?
            }
            _ => {
                return Err(format!(
                    "{a}: unknown; the prove options are --prove-depth=, --prove-boxes=, \
                     --prove-seconds=, --prove-on=, --prove-threads=, --prove-split= and \
                     --prove-lean"
                ))
            }
        }
        given.push(a.clone());
    }
    Ok((o, given))
}

// ───────────────────────────── the statement ─────────────────────────────

/// A statement checked and lowered to the steps that evaluate it.
pub struct Plan {
    pub name: String,
    pub line: usize,
    pub vars: Vec<String>,
    /// Each variable's domain, as written.
    pub domain: Vec<(String, String)>,
    /// The smallest box of F64 ends holding the domain.
    pub root: Vec<(f64, f64)>,
    pub rel: ProveRel,
    /// One Y expression per value; the first `vars.len()` are the variables
    /// and the last is `lhs - rhs`.
    steps: Vec<String>,
    /// The steps whose bounds a leaf stores (square roots and, since stage
    /// T2, `exp`, `log`, `sin`, `cos`, `tan` and `pi()`), in the order the
    /// checker meets them: the lets in order, then `lhs`, then `rhs`, each
    /// operand before its operation and the left before the right.
    sqrts: Vec<usize>,
    /// The statement uses one of those functions: its certificate is
    /// version 2.
    functions: bool,
    /// The statement's lines in the certificate.
    text: Vec<String>,
}

const ALLOWED: &str = "a prove block accepts numbers, its variables and lets, `+`, `-`, `*`, `/`, \
                       unary `-`, sqrt, abs, square, pow(x, n) with a literal n of 0 or more, \
                       min, max, exp, log, sin, cos, tan and pi()";

/// The functions whose bounds a version 2 certificate stores beside the
/// square roots'.
pub const FUNCTIONS: [&str; 6] = ["exp", "log", "sin", "cos", "tan", "pi"];

pub fn plan(d: &ProveDecl) -> Result<Plan, String> {
    let at = |msg: String| format!("Line {}: prove {}: {}", d.span.line, d.name, msg);
    let mut env: HashMap<String, usize> = HashMap::new();
    let mut steps = Vec::new();
    let mut vars = Vec::new();
    let mut domain = Vec::new();
    let mut root = Vec::new();
    let mut text = Vec::new();
    if d.vars.is_empty() {
        return Err(at("`forall` names no variable".into()));
    }
    let width = 2 * d.vars.len();
    for (j, (v, lo, hi)) in d.vars.iter().enumerate() {
        if env.contains_key(v) {
            return Err(at(format!("the variable `{v}` is named twice")));
        }
        if decimal_cmp(lo, hi) == std::cmp::Ordering::Greater {
            return Err(at(format!("the domain of `{v}`, [{lo}, {hi}], is empty: {lo} is above {hi}")));
        }
        let a = end_bounds(lo).map_err(&at)?;
        let b = end_bounds(hi).map_err(&at)?;
        env.insert(v.clone(), steps.len());
        steps.push(format!("interval(b[{width} * i + {}], b[{width} * i + {}])", 2 * j, 2 * j + 1));
        vars.push(v.clone());
        domain.push((lo.clone(), hi.clone()));
        root.push((a.0, b.1));
    }
    let mut sqrts = Vec::new();
    let mut functions = false;
    for (name, e) in &d.lets {
        if env.contains_key(name) {
            return Err(at(format!("`let {name}` names a variable or let already defined")));
        }
        let k = lower(e, &env, &mut steps, &mut sqrts, &mut functions).map_err(&at)?;
        text.push(format!("let {name} {}", sexpr(e)));
        env.insert(name.clone(), k);
    }
    let l = lower(&d.lhs, &env, &mut steps, &mut sqrts, &mut functions).map_err(&at)?;
    let r = lower(&d.rhs, &env, &mut steps, &mut sqrts, &mut functions).map_err(&at)?;
    steps.push(format!("yp_t{l} - yp_t{r}"));
    text.push(format!("lhs {}", sexpr(&d.lhs)));
    text.push(format!("rel {}", rel_text(d.rel)));
    text.push(format!("rhs {}", sexpr(&d.rhs)));
    Ok(Plan {
        name: d.name.clone(),
        line: d.span.line,
        vars,
        domain,
        root,
        rel: d.rel,
        steps,
        sqrts,
        functions,
        text,
    })
}

pub fn rel_text(r: ProveRel) -> &'static str {
    match r {
        ProveRel::Gt => ">",
        ProveRel::Ge => ">=",
        ProveRel::Lt => "<",
        ProveRel::Le => "<=",
    }
}

fn lower(
    e: &ProveExpr,
    env: &HashMap<String, usize>,
    steps: &mut Vec<String>,
    sqrts: &mut Vec<usize>,
    functions: &mut bool,
) -> Result<usize, String> {
    let step = match e {
        ProveExpr::Name(n, _) => {
            return env.get(n).copied().ok_or_else(|| {
                format!("`{n}` is neither a variable of the statement nor a let above this line")
            })
        }
        ProveExpr::Num(t, _) => t.clone(),
        ProveExpr::Neg(a) => {
            let a = lower(a, env, steps, sqrts, functions)?;
            format!("-yp_t{a}")
        }
        ProveExpr::Bin(op, a, b) => {
            let a = lower(a, env, steps, sqrts, functions)?;
            let b = lower(b, env, steps, sqrts, functions)?;
            format!("yp_t{a} {op} yp_t{b}")
        }
        ProveExpr::Call(f, args, _) => match (f.as_str(), args.as_slice()) {
            ("sqrt" | "abs" | "square", [a]) => {
                let a = lower(a, env, steps, sqrts, functions)?;
                if f == "sqrt" {
                    sqrts.push(steps.len());
                }
                format!("{f}(yp_t{a})")
            }
            ("min" | "max", [a, b]) => {
                let a = lower(a, env, steps, sqrts, functions)?;
                let b = lower(b, env, steps, sqrts, functions)?;
                format!("{f}(yp_t{a}, yp_t{b})")
            }
            ("pow", [a, n]) => {
                let n = match n {
                    ProveExpr::Num(t, _) if t.bytes().all(|c| c.is_ascii_digit()) => t
                        .parse::<i32>()
                        .map_err(|_| format!("pow's exponent {t} is above 2147483647"))?,
                    _ => {
                        return Err(
                            "pow(x, n) needs a whole-number literal n of 0 or more".to_string()
                        )
                    }
                };
                let a = lower(a, env, steps, sqrts, functions)?;
                format!("pow(yp_t{a}, {n})")
            }
            ("sqrt" | "abs" | "square" | "min" | "max" | "pow", _) => {
                let want = if matches!(f.as_str(), "sqrt" | "abs" | "square") { 1 } else { 2 };
                return Err(format!("{f} takes {want} argument{}, not {}",
                    if want == 1 { "" } else { "s" }, args.len()));
            }
            ("lo" | "hi" | "width" | "mid", _) => {
                return Err(format!(
                    "{f} gives an F64, not an interval; every value in a prove block is an \
                     interval ({ALLOWED})"
                ))
            }
            ("exp" | "log" | "sin" | "cos" | "tan", [a]) => {
                let a = lower(a, env, steps, sqrts, functions)?;
                sqrts.push(steps.len());
                *functions = true;
                format!("{f}(yp_t{a})")
            }
            ("pi", []) => {
                sqrts.push(steps.len());
                *functions = true;
                "pi()".to_string()
            }
            ("exp" | "log" | "sin" | "cos" | "tan", _) => {
                return Err(format!("{f} takes 1 argument, not {}", args.len()))
            }
            ("pi", _) => {
                return Err(format!("pi takes no argument, not {}", args.len()))
            }
            ("atan" | "asin" | "acos" | "sinh" | "cosh"
            | "tanh" | "log2" | "log10" | "exp2" | "cbrt" | "erf" | "atan2" | "hypot", _) => {
                return Err(format!(
                    "{f} is refused on an interval: the C library does not round it correctly, \
                     so no end of its result could be rounded outward exactly ({ALLOWED})"
                ))
            }
            _ => return Err(format!("{f}(...) cannot be used here: {ALLOWED}")),
        },
    };
    steps.push(step);
    Ok(steps.len() - 1)
}

/// The statement's expression as the certificate writes it.
pub fn sexpr(e: &ProveExpr) -> String {
    match e {
        ProveExpr::Name(n, _) | ProveExpr::Num(n, _) => n.clone(),
        ProveExpr::Neg(a) => format!("(neg {})", sexpr(a)),
        ProveExpr::Bin(op, a, b) => format!("({op} {} {})", sexpr(a), sexpr(b)),
        ProveExpr::Call(f, args, _) => {
            let mut s = format!("({f}");
            for a in args {
                s.push(' ');
                s.push_str(&sexpr(a));
            }
            s.push(')');
            s
        }
    }
}

/// A domain end (`-1`, `0.25`) rounded down and up to F64s, as an interval
/// literal is (`crate::interval::literal_bounds`).
fn end_bounds(text: &str) -> Result<(f64, f64), String> {
    use crate::ast::{Expr, Span, UnaryOp};
    let (neg, digits) = match text.strip_prefix('-') {
        Some(d) => (true, d),
        None => (false, text),
    };
    let span = Span { line: 0, col: 0 };
    let lit = if digits.contains('.') {
        let v: f64 = digits.parse().map_err(|_| format!("`{text}` is not a number"))?;
        Expr::FloatLit(v, span.clone(), crate::interval::decimal_cmp_f64(digits, v))
    } else {
        Expr::IntLit(digits.parse().map_err(|_| format!("`{text}` is not a number"))?, span.clone())
    };
    let e = if neg {
        Expr::UnaryOp { op: UnaryOp::Neg, operand: Box::new(lit), span }
    } else {
        lit
    };
    match crate::interval::literal_bounds(&e) {
        Some(Ok(b)) if b.0.is_finite() && b.1.is_finite() => Ok(b),
        Some(Ok(_)) => Err(format!("the domain end {text} is outside the finite F64 range")),
        Some(Err(e)) => Err(e),
        None => Err(format!("`{text}` is not a number")),
    }
}

/// Compares two decimals as written (`-1`, `0.250`), exactly.
pub fn decimal_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    fn parts(s: &str) -> (i8, String, String) {
        let (neg, d) = match s.strip_prefix('-') {
            Some(d) => (true, d),
            None => (false, s),
        };
        let (i, f) = d.split_once('.').unwrap_or((d, ""));
        let i = i.trim_start_matches('0').to_string();
        let f = f.trim_end_matches('0').to_string();
        let sign = if i.is_empty() && f.is_empty() { 0 } else if neg { -1 } else { 1 };
        (sign, i, f)
    }
    let (sa, ia, fa) = parts(a);
    let (sb, ib, fb) = parts(b);
    if sa != sb {
        return sa.cmp(&sb);
    }
    let mag = ia.len().cmp(&ib.len()).then_with(|| ia.cmp(&ib)).then_with(|| {
        let n = fa.len().max(fb.len());
        format!("{fa:0<n$}").cmp(&format!("{fb:0<n$}"))
    });
    if sa < 0 { mag.reverse() } else if sa == 0 { Ordering::Equal } else { mag }
}

// ───────────────────────────── evaluation ─────────────────────────────

/// The Y program that evaluates `n` pieces: piece `i`'s box is
/// `b[2 * vars * i ..]` (each variable's low end, then its high end), and its
/// results go to `o[w * i ..]`: the low and high end of `lhs - rhs`, then of
/// each square root.
fn body(p: &Plan) -> String {
    let w = 2 + 2 * p.sqrts.len();
    let mut s = String::new();
    for (k, e) in p.steps.iter().enumerate() {
        s.push_str(&format!("        let yp_t{k}: Interval = {e};\n"));
    }
    let d = p.steps.len() - 1;
    s.push_str(&format!("        o[{w} * i + 0] = lo(yp_t{d});\n"));
    s.push_str(&format!("        o[{w} * i + 1] = hi(yp_t{d});\n"));
    for (j, k) in p.sqrts.iter().enumerate() {
        s.push_str(&format!("        o[{w} * i + {}] = lo(yp_t{k});\n", 2 + 2 * j));
        s.push_str(&format!("        o[{w} * i + {}] = hi(yp_t{k});\n", 3 + 2 * j));
    }
    s
}

pub fn host_source(p: &Plan) -> String {
    format!(
        "// prove {}: each piece's bound, on the CPU\n@unsafe\nfn y_prove_eval(b: GlobalMemory<F64>, o: GlobalMemory<F64>, n: I32) -> I32 {{\n    for i in 0..n {{\n{}    }}\n    return 0;\n}}\nfn main() -> I32 {{\n    return 0;\n}}\n",
        p.name,
        body(p)
    )
}

pub fn kernel_source(p: &Plan) -> String {
    format!(
        "// prove {}: each piece's bound, on the GPU\nkernel y_prove_eval(b: GlobalMemory<F64>, o: GlobalMemory<F64>, n: I32) {{\n    let i: I32 = block_idx_x() * 256 + thread_idx_x();\n    if i < n {{\n{}    }}\n}}\nfn main() {{}}\n",
        p.name,
        body(p)
    )
}

/// Rounds smaller than this go to the CPU alone.
const GPU_MIN: usize = 1 << 14;
/// With no `--prove-on=`, the GPU is started at the first round of at least
/// `GPU_MIN` pieces after the evaluation has taken this many seconds: its
/// start costs a tenth of a second or more, longer than a small proof takes.
/// `--prove-on=both` starts it at the first such round.
const GPU_AFTER: f64 = 0.5;
/// Pieces per CPU call, and at most per GPU launch.
const CPU_CHUNK: usize = 1 << 10;
const GPU_BATCH: usize = 1 << 18;
/// Rounds smaller than this run on the calling thread alone.
const PARALLEL_MIN: usize = 1 << 11;

type EvalFn = unsafe extern "C" fn(*const f64, *mut f64, i32) -> i32;

struct Gpu {
    ctx: crate::cuda_runtime::CudaContext,
    module: crate::cuda_runtime::KernelModule,
    input: crate::cuda_runtime::DeviceBuffer,
    output: crate::cuda_runtime::DeviceBuffer,
}

enum GpuState {
    /// Not to be used.
    Off,
    /// To be started at the first large round after `GPU_AFTER` seconds.
    Later,
    Ready(Gpu),
}

struct Evaluator {
    d2: usize,
    w: usize,
    /// Keeps the compiled host function alive.
    _jit: Option<crate::cpu_jit::CpuJit>,
    cpu: Option<usize>,
    threads: usize,
    gpu: GpuState,
    kernel: String,
    /// The GPU is required (`--prove-on=gpu`).
    gpu_only: bool,
    /// Seconds spent evaluating so far, and how many before the GPU starts.
    busy: f64,
    gpu_after: f64,
    /// Pieces per second each side managed in the last round both shared:
    /// the next such round is split between them in that proportion.
    rates: Option<(f64, f64)>,
    /// What evaluated the pieces: pieces on the CPU, on the GPU.
    pub on_cpu: u64,
    pub on_gpu: u64,
}

impl Evaluator {
    fn new(p: &Plan, o: &Options) -> Result<Self, String> {
        let devices = o.devices.unwrap_or(Devices::Both);
        let (jit, cpu) = if devices == Devices::Gpu {
            (None, None)
        } else {
            let jit = crate::cpu_jit::CpuJit::compile_with_options(
                &host_source(p),
                crate::cpu_jit::JitOptions { opt_level: 2, ..Default::default() },
            )
            .map_err(|e| format!("the CPU cannot evaluate the pieces: {e}"))?;
            let addr = jit
                .function_address("y_prove_eval")
                .map_err(|e| format!("the CPU cannot evaluate the pieces: {e}"))?;
            (Some(jit), Some(addr))
        };
        let threads = if o.threads > 0 {
            o.threads
        } else {
            std::thread::available_parallelism().map_or(1, |n| n.get())
        };
        let mut e = Evaluator {
            d2: 2 * p.vars.len(),
            w: 2 + 2 * p.sqrts.len(),
            _jit: jit,
            cpu,
            threads,
            gpu: if devices == Devices::Cpu { GpuState::Off } else { GpuState::Later },
            kernel: kernel_source(p),
            gpu_only: devices == Devices::Gpu,
            busy: 0.0,
            gpu_after: if o.devices == Some(Devices::Both) { 0.0 } else { GPU_AFTER },
            rates: None,
            on_cpu: 0,
            on_gpu: 0,
        };
        if e.gpu_only {
            e.start_gpu()?;
        }
        Ok(e)
    }

    /// Starts the GPU. `Err` only when it is required: otherwise, with no
    /// GPU, the CPU evaluates every piece.
    fn start_gpu(&mut self) -> Result<(), String> {
        let required = self.gpu_only;
        let fail = |why: String, gpu: &mut GpuState| -> Result<(), String> {
            *gpu = GpuState::Off;
            if required { Err(why) } else { Ok(()) }
        };
        let Some(ctx) = crate::cuda_runtime::CudaContext::new() else {
            return fail("--prove-on=gpu: no CUDA GPU was found".into(), &mut self.gpu);
        };
        let (Some(major), Some(minor)) = (ctx.device_attribute(75), ctx.device_attribute(76)) else {
            return fail("the GPU's compute capability could not be read".into(), &mut self.gpu);
        };
        let ptx = match kernel_ptx(&self.kernel, &format!("{major}.{minor}")) {
            Ok(p) => p,
            Err(e) => return fail(format!("the GPU kernel did not compile: {e}"), &mut self.gpu),
        };
        let started = (|| -> Result<Gpu, String> {
            let module = ctx.load_ptx(&ptx, "y_prove_eval")?;
            let input = ctx.alloc(GPU_BATCH * self.d2 * 8)?;
            let output = ctx.alloc(GPU_BATCH * self.w * 8)?;
            Ok(Gpu { ctx, module, input, output })
        })();
        match started {
            Ok(g) => {
                self.gpu = GpuState::Ready(g);
                Ok(())
            }
            Err(e) => fail(format!("the GPU could not be started: {e}"), &mut self.gpu),
        }
    }

    /// Evaluates every piece of `boxes` into `out`.
    fn run(&mut self, boxes: &[f64], out: &mut [f64]) -> Result<(), String> {
        let t0 = Instant::now();
        let n = boxes.len() / self.d2;
        if matches!(self.gpu, GpuState::Later) && n >= GPU_MIN && self.busy >= self.gpu_after {
            self.start_gpu()?;
        }
        let (d2, w, threads) = (self.d2, self.w, self.threads);
        let gpu = match &self.gpu {
            GpuState::Ready(g) if self.gpu_only || n >= GPU_MIN => Some(g),
            _ => None,
        };
        let result = match (gpu, self.cpu) {
            (Some(g), None) => gpu_eval(g, boxes, out, d2, w).map(|()| (0, n)),
            (None, Some(f)) => {
                cpu_eval(f, boxes, out, d2, w, if n < PARALLEL_MIN { 1 } else { threads });
                Ok((n, 0))
            }
            (Some(g), Some(f)) => {
                // The GPU takes the first part of the round, the CPU threads
                // the rest, in proportion to their last measured speeds.
                let share = self.rates.map_or(0.5, |(c, g)| g / (c + g));
                let k = (((n as f64 * share) as usize) / CPU_CHUNK * CPU_CHUNK).min(n);
                let (gb, cb) = boxes.split_at(k * d2);
                let (go, co) = out.split_at_mut(k * w);
                let (gpu_res, cpu_secs, gpu_secs) = std::thread::scope(|s| {
                    let cpu_side = s.spawn(move || {
                        let t = Instant::now();
                        cpu_eval(f, cb, co, d2, w, threads);
                        t.elapsed().as_secs_f64()
                    });
                    let t = Instant::now();
                    let r = gpu_eval(g, gb, go, d2, w);
                    let gs = t.elapsed().as_secs_f64();
                    (r, cpu_side.join().expect("the CPU evaluation does not panic"), gs)
                });
                gpu_res?;
                if k > 0 && k < n {
                    self.rates = Some(((n - k) as f64 / cpu_secs.max(1e-9), k as f64 / gpu_secs.max(1e-9)));
                }
                Ok((n - k, k))
            }
            (None, None) => Err("no processor can evaluate the pieces".to_string()),
        };
        let (c, g) = result?;
        self.on_cpu += c as u64;
        self.on_gpu += g as u64;
        self.busy += t0.elapsed().as_secs_f64();
        Ok(())
    }
}

/// Evaluates `boxes` into `out` with the compiled host function at `f`, on
/// `threads` threads (the calling one among them), taking `CPU_CHUNK` pieces
/// at a time.
fn cpu_eval(f: usize, boxes: &[f64], out: &mut [f64], d2: usize, w: usize, threads: usize) {
    fn work<'a, I: Iterator<Item = (&'a [f64], &'a mut [f64])>>(f: usize, d2: usize, queue: &Mutex<I>) {
        let f: EvalFn = unsafe { std::mem::transmute(f) };
        loop {
            let next = queue.lock().unwrap().next();
            let Some((bi, oi)) = next else { break };
            // SAFETY: the function reads `bi.len() / d2` boxes of `d2` F64s
            // and writes as many results of `w` F64s, which `oi` holds.
            unsafe { f(bi.as_ptr(), oi.as_mut_ptr(), (bi.len() / d2) as i32) };
        }
    }
    let queue = Mutex::new(boxes.chunks(CPU_CHUNK * d2).zip(out.chunks_mut(CPU_CHUNK * w)));
    if threads <= 1 {
        work(f, d2, &queue);
        return;
    }
    std::thread::scope(|s| {
        for _ in 1..threads {
            s.spawn(|| work(f, d2, &queue));
        }
        work(f, d2, &queue);
    });
}

/// Evaluates `boxes` into `out` on the GPU, `GPU_BATCH` pieces per launch.
fn gpu_eval(g: &Gpu, boxes: &[f64], out: &mut [f64], d2: usize, w: usize) -> Result<(), String> {
    for (bi, oi) in boxes.chunks(GPU_BATCH * d2).zip(out.chunks_mut(GPU_BATCH * w)) {
        let m = bi.len() / d2;
        // SAFETY: an F64 slice viewed as its bytes (the host and the GPU are
        // both little-endian).
        let src = unsafe { std::slice::from_raw_parts(bi.as_ptr() as *const u8, bi.len() * 8) };
        let dst = unsafe { std::slice::from_raw_parts_mut(oi.as_mut_ptr() as *mut u8, oi.len() * 8) };
        g.ctx.memcpy_htod_at(&g.input, 0, src)?;
        let args = [g.input.device_ptr(), g.output.device_ptr(), m as u64];
        g.ctx.launch(&g.module, (m.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &args)?;
        g.ctx.synchronize()?;
        g.ctx.memcpy_dtoh_at(dst, &g.output, 0)?;
    }
    Ok(())
}

/// The kernel's PTX for compute capability `sm` (`8.9`), through the ordinary
/// front end and PTX backend.
fn kernel_ptx(source: &str, sm: &str) -> Result<String, String> {
    let tokens = crate::lexer::Lexer::new(source).tokenize();
    let ast = crate::parser::Parser::new(tokens).parse_program()?;
    let mut tc = crate::type_checker::TypeChecker::new();
    tc.check_program(&ast);
    let mut errors = tc.errors;
    errors.extend(tc.linear_tracker.errors);
    if !errors.is_empty() {
        return Err(errors.join("; "));
    }
    let profile = crate::sentinel::HardwareProfile {
        sm_version: sm.to_string(),
        ..crate::cpu_jit::host_profile()
    };
    let mut em = crate::ptx_emitter::PtxEmitter::new_with_profile(&profile);
    let ptx = em.emit_program(&ast, &profile);
    if !em.emit_errors.is_empty() {
        return Err(em.emit_errors.join("; "));
    }
    Ok(ptx)
}

// ───────────────────────────── the split tree ─────────────────────────────

#[derive(Clone, Copy)]
enum Node {
    Open,
    Split { var: u32, at: f64, left: u32, right: u32 },
    /// Its results start at `w * k` in the leaves' results.
    Leaf { k: u64 },
}

/// A proved statement.
pub struct Proof {
    pub boxes: u64,
    pub leaves: u64,
    pub depth: u32,
    pub seconds: f64,
    pub on_cpu: u64,
    pub on_gpu: u64,
    nodes: Vec<Node>,
    results: Vec<f64>,
}

fn decided(rel: ProveRel, lo: f64, hi: f64) -> bool {
    match rel {
        ProveRel::Gt => lo > 0.0,
        ProveRel::Ge => lo >= 0.0,
        ProveRel::Lt => hi < 0.0,
        ProveRel::Le => hi <= 0.0,
    }
}

/// The bound shows the relation fails at every point of the piece.
fn refuted(rel: ProveRel, lo: f64, hi: f64) -> bool {
    match rel {
        ProveRel::Gt => hi <= 0.0,
        ProveRel::Ge => hi < 0.0,
        ProveRel::Lt => lo >= 0.0,
        ProveRel::Le => lo > 0.0,
    }
}

/// The point where side `j` of `bx` is split: the F64 nearest its middle, or
/// the F64 above its low end; `None` if no F64 lies strictly inside it.
fn split_point(bx: &[f64], j: usize) -> Option<f64> {
    let (l, h) = (bx[2 * j], bx[2 * j + 1]);
    let m = crate::interval::plus_zero(l / 2.0 + h / 2.0);
    if l < m && m < h {
        return Some(m);
    }
    let m = crate::interval::plus_zero(crate::interval::next_up(l));
    (m < h).then_some(m)
}

/// The sides of `bx` to try splitting: every side with an F64 strictly
/// inside (`Split::Best`), or the widest of them (`Split::Widest`).
#[cfg(test)]
fn candidates(bx: &[f64], root: &[(f64, f64)], how: Split) -> Vec<(usize, f64)> {
    let mut all = Vec::new();
    push_candidates(bx, root, how, &mut all);
    all
}

/// Appends `candidates(bx, root, how)` to `out`.
fn push_candidates(bx: &[f64], root: &[(f64, f64)], how: Split, out: &mut Vec<(usize, f64)>) {
    let from = out.len();
    out.extend((0..bx.len() / 2).filter_map(|j| split_point(bx, j).map(|m| (j, m))));
    if how == Split::Widest && out.len() > from {
        let keep = out[from + widest(bx, root, &out[from..])];
        out.truncate(from);
        out.push(keep);
    }
}

/// Which of `cands` is the widest side, as a part of the root box's side (so
/// that sides of different scales compare); the first of equal widths.
fn widest(bx: &[f64], root: &[(f64, f64)], cands: &[(usize, f64)]) -> usize {
    let part = |j: usize| (bx[2 * j + 1] - bx[2 * j]) / (root[j].1 - root[j].0);
    let mut best = 0;
    for (k, &(j, _)) in cands.iter().enumerate() {
        if part(j) > part(cands[best].0) {
            best = k;
        }
    }
    best
}

/// The share of the way to deciding a piece that a split must close for
/// `Split::Best` to choose it over the widest side.
const GAIN: f64 = 0.1;

/// How good a split is: the worse half's bound on the side the relation
/// needs (the low end for `>` and `>=`, minus the high end for `<` and `<=`),
/// higher is better; NaI counts as the worst.
fn score(rel: ProveRel, a: &[f64], b: &[f64]) -> f64 {
    side(rel, a).min(side(rel, b))
}

/// A piece's bound on the side the relation needs: its low end for `>` and
/// `>=`, minus its high end for `<` and `<=` (it is decided when this is
/// above 0, or at least 0); NaI counts as minus infinity.
fn side(rel: ProveRel, r: &[f64]) -> f64 {
    let v = match rel {
        ProveRel::Gt | ProveRel::Ge => r[0],
        ProveRel::Lt | ProveRel::Le => -r[1],
    };
    if v.is_nan() { f64::NEG_INFINITY } else { v }
}

fn show_box(p: &Plan, bx: &[f64]) -> String {
    p.vars
        .iter()
        .enumerate()
        .map(|(j, v)| format!("{v} in [{:?}, {:?}]", bx[2 * j], bx[2 * j + 1]))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Proves `p`, or says why it is not proved.
///
/// Each round takes the pieces evaluated so far that are not decided, and
/// for each evaluates both halves of every side it tries (`candidates`),
/// keeping the split with the best `score` (the first of equal scores). The
/// kept halves are already evaluated, so they are decided or split in the
/// next round. Every piece evaluated is counted against `--prove-boxes=`.
pub fn prove(p: &Plan, o: &Options) -> Result<Proof, String> {
    let start = Instant::now();
    let head = format!("Line {}: prove {}: not proved", p.line, p.name);
    let mut ev = Evaluator::new(p, o).map_err(|e| format!("{head}: {e}"))?;
    let (d2, w) = (ev.d2, ev.w);
    let rel = rel_text(p.rel);
    let mut nodes = vec![Node::Open];
    let mut results = Vec::new();
    // The pieces of this round, each with its box and its results.
    let mut ids: Vec<u32> = vec![0];
    let mut boxes: Vec<f64> = p.root.iter().flat_map(|&(l, h)| [l, h]).collect();
    let mut outs = vec![0f64; w];
    ev.run(&boxes, &mut outs).map_err(|e| format!("{head}: evaluating the pieces failed: {e}"))?;
    let mut evaluated = 1u64;
    let mut depth = 0u32;
    let took = |evaluated: u64| format!("({evaluated} pieces evaluated in {:.3} s)", start.elapsed().as_secs_f64());
    loop {
        let n = ids.len();
        for i in 0..n {
            let (lo, hi) = (outs[w * i], outs[w * i + 1]);
            if refuted(p.rel, lo, hi) {
                return Err(format!(
                    "{head}: the statement is false. At every point of the piece\n    {}\n  \
                     lhs - rhs lies in [{lo:?}, {hi:?}], so `{rel}` fails there, and the piece \
                     meets the domain\n  {}",
                    show_box(p, &boxes[d2 * i..d2 * i + d2]),
                    took(evaluated)
                ));
            }
        }
        // The undecided pieces, and the splits to try on each: piece
        // `open[k]`'s are `cands[starts[k]..starts[k + 1]]`.
        let mut open: Vec<usize> = Vec::new();
        let mut cands: Vec<(usize, f64)> = Vec::new();
        let mut starts: Vec<usize> = vec![0];
        for i in 0..n {
            let r = &outs[w * i..w * i + w];
            let (lo, hi) = (r[0], r[1]);
            let bx = &boxes[d2 * i..d2 * i + d2];
            let infinite_root = r[2..].iter().any(|v| !v.is_finite());
            if decided(p.rel, lo, hi) && !infinite_root {
                nodes[ids[i] as usize] = Node::Leaf { k: (results.len() / w) as u64 };
                results.extend_from_slice(r);
                continue;
            }
            // A bound that decides the statement while a stored bound (a
            // square root's or a function's) has an infinite end (its
            // argument overflowed) or is NaI cannot go in a certificate; the
            // piece is split like an undecided one.
            if depth < o.limits.depth {
                push_candidates(bx, &p.root, o.split, &mut cands);
            }
            if cands.len() == starts[starts.len() - 1] {
                let why = if depth >= o.limits.depth {
                    format!("at depth {depth}, the limit (--prove-depth=)")
                } else {
                    "and no F64 lies strictly inside any side of the piece, so it cannot be split"
                        .to_string()
                };
                return Err(format!(
                    "{head}: on the piece\n    {}\n  {}, {why}\n  {}",
                    show_box(p, bx),
                    why_open(p, r),
                    took(evaluated)
                ));
            }
            open.push(i);
            starts.push(cands.len());
        }
        if open.is_empty() {
            break;
        }
        let halves = 2 * cands.len() as u64;
        let first = open[0];
        let undecided = |what: String| {
            format!(
                "{head}: {what}, with {} pieces still undecided; the first is\n    {}\n  where {}\n  {}",
                open.len(),
                show_box(p, &boxes[d2 * first..d2 * first + d2]),
                why_open(p, &outs[w * first..w * first + w]),
                took(evaluated)
            )
        };
        if evaluated + halves > o.limits.boxes {
            return Err(undecided(format!(
                "the next round would pass the limit of {} pieces (--prove-boxes=)",
                o.limits.boxes
            )));
        }
        if start.elapsed().as_secs_f64() > o.limits.seconds {
            return Err(undecided(format!(
                "the time limit of {} s passed (--prove-seconds=)",
                o.limits.seconds
            )));
        }
        let mut cand_boxes = Vec::with_capacity(halves as usize * d2);
        for (k, &i) in open.iter().enumerate() {
            let bx = &boxes[d2 * i..d2 * i + d2];
            for &(j, m) in &cands[starts[k]..starts[k + 1]] {
                for (a, b) in [(bx[2 * j], m), (m, bx[2 * j + 1])] {
                    let at = cand_boxes.len();
                    cand_boxes.extend_from_slice(bx);
                    cand_boxes[at + 2 * j] = a;
                    cand_boxes[at + 2 * j + 1] = b;
                }
            }
        }
        let mut cand_outs = vec![0f64; halves as usize * w];
        ev.run(&cand_boxes, &mut cand_outs)
            .map_err(|e| format!("{head}: evaluating the pieces failed: {e}"))?;
        evaluated += halves;
        let mut next_ids = Vec::with_capacity(2 * open.len());
        let mut next_boxes = Vec::with_capacity(2 * open.len() * d2);
        let mut next_outs = Vec::with_capacity(2 * open.len() * w);
        nodes.reserve(2 * open.len());
        let mut c = 0;
        for (q, &i) in open.iter().enumerate() {
            let cands = &cands[starts[q]..starts[q + 1]];
            let mut best = 0;
            let mut best_score = f64::NEG_INFINITY;
            for k in 0..cands.len() {
                let (a, b) = (c + 2 * k, c + 2 * k + 1);
                let sc = score(p.rel, &cand_outs[w * a..w * a + w], &cand_outs[w * b..w * b + w]);
                if k == 0 || sc > best_score {
                    best = k;
                    best_score = sc;
                }
            }
            // The split chosen closes at least `GAIN` of the way from the
            // piece's own bound to 0, or gives a bound where the piece's was
            // NaI; else the widest side is split (one split alone can leave a
            // bound where it was, as at the middle of a symmetric function,
            // and the next one then help).
            let own = side(p.rel, &outs[w * i..w * i + w]);
            let gains = best_score > own
                && (own == f64::NEG_INFINITY || best_score - own >= GAIN * (-own).max(0.0));
            if !gains {
                best = widest(&boxes[d2 * i..d2 * i + d2], &p.root, cands);
            }
            let (j, m) = cands[best];
            let (left, right) = (nodes.len() as u32, nodes.len() as u32 + 1);
            nodes[ids[i] as usize] = Node::Split { var: j as u32, at: m, left, right };
            nodes.push(Node::Open);
            nodes.push(Node::Open);
            for (h, id) in [(c + 2 * best, left), (c + 2 * best + 1, right)] {
                next_ids.push(id);
                next_boxes.extend_from_slice(&cand_boxes[d2 * h..d2 * h + d2]);
                next_outs.extend_from_slice(&cand_outs[w * h..w * h + w]);
            }
            c += 2 * cands.len();
        }
        ids = next_ids;
        boxes = next_boxes;
        outs = next_outs;
        depth += 1;
    }
    let leaves = (results.len() / w) as u64;
    Ok(Proof {
        boxes: evaluated,
        leaves,
        depth,
        seconds: start.elapsed().as_secs_f64(),
        on_cpu: ev.on_cpu,
        on_gpu: ev.on_gpu,
        nodes,
        results,
    })
}

/// Why a piece with results `r` is still open: its bound does not decide
/// the statement, or it does but a stored bound is not finite.
fn why_open(p: &Plan, r: &[f64]) -> String {
    let relation = p.rel;
    let (lo, hi) = (r[0], r[1]);
    let rel = rel_text(relation);
    if lo.is_nan() && p.functions {
        return format!(
            "the bound of lhs - rhs is NaI (a divisor holding 0, a square root of values below \
             0, a log of values at or below 0, or a tan of a piece that may hold a pole), which \
             does not decide `{rel} 0`"
        );
    }
    if lo.is_nan() {
        return format!(
            "the bound of lhs - rhs is NaI (a divisor holding 0, or a square root of values \
             below 0), which does not decide `{rel} 0`"
        );
    }
    if decided(relation, lo, hi) && p.functions {
        format!(
            "the bound of lhs - rhs is [{lo:?}, {hi:?}], which decides `{rel} 0`, but the bound \
             of a square root, exp, log, sin, cos, tan or pi() in it has an infinite end or is \
             NaI, which a certificate cannot hold"
        )
    } else if decided(relation, lo, hi) {
        format!(
            "the bound of lhs - rhs is [{lo:?}, {hi:?}], which decides `{rel} 0`, but a square \
             root's bound has an infinite end, which a certificate cannot hold"
        )
    } else {
        format!("the bound of lhs - rhs is [{lo:?}, {hi:?}], which does not decide `{rel} 0`")
    }
}

// ───────────────────────────── the certificate ─────────────────────────────

/// `x` as `MpE`, the exact value M * 2^E with M odd (`0p0` for zero), or
/// `inf` / `-inf`.
pub fn dyadic(x: f64) -> String {
    let mut s = String::new();
    push_dyadic(&mut s, x);
    s
}

/// Appends `dyadic(x)` to `s`.
fn push_dyadic(s: &mut String, x: f64) {
    use std::fmt::Write as _;
    if x.is_infinite() {
        s.push_str(if x > 0.0 { "inf" } else { "-inf" });
        return;
    }
    if x == 0.0 {
        s.push_str("0p0");
        return;
    }
    let bits = x.to_bits();
    let field = ((bits >> 52) & 0x7FF) as i64;
    let frac = (bits & ((1u64 << 52) - 1)) as i64;
    let (mut m, mut e) = if field == 0 { (frac, -1074) } else { (frac | (1 << 52), field - 1075) };
    let z = m.trailing_zeros() as i64;
    m >>= z;
    e += z;
    let _ = write!(s, "{}{}p{}", if x < 0.0 { "-" } else { "" }, m, e);
}

/// Writes the certificate of `proof`.
pub fn write_certificate(p: &Plan, proof: &Proof, out: &mut dyn Write) -> std::io::Result<()> {
    let w = 2 + 2 * p.sqrts.len();
    writeln!(out, "ycert {}", if p.functions { 2 } else { 1 })?;
    writeln!(out, "# A certificate of a Y `prove` block. Check it with")?;
    writeln!(out, "#   python3 tools/ycert_check.py PROGRAM.ysu THIS_FILE")?;
    writeln!(out, "name {}", p.name)?;
    writeln!(out, "vars {}", p.vars.join(" "))?;
    for (v, (lo, hi)) in p.vars.iter().zip(&p.domain) {
        writeln!(out, "domain {v} {lo} {hi}")?;
    }
    for t in &p.text {
        writeln!(out, "{t}")?;
    }
    writeln!(out, "{} {}", if p.functions { "bounds" } else { "sqrts" }, p.sqrts.len())?;
    // A box as `x lo hi y lo hi ...`, appended to `s`.
    let show = |s: &mut String, bx: &[(f64, f64)]| {
        for (k, (v, (l, h))) in p.vars.iter().zip(bx).enumerate() {
            if k > 0 {
                s.push(' ');
            }
            s.push_str(v);
            s.push(' ');
            push_dyadic(s, *l);
            s.push(' ');
            push_dyadic(s, *h);
        }
    };
    let mut line = String::from("root ");
    show(&mut line, &p.root);
    writeln!(out, "{line}")?;
    writeln!(out, "nodes {}", proof.nodes.len())?;
    // Preorder: a split, then its left subtree, then its right.
    let mut stack = vec![0usize];
    while let Some(id) = stack.pop() {
        match proof.nodes[id] {
            Node::Split { var, at, left, right } => {
                line.clear();
                line.push_str("S ");
                line.push_str(&p.vars[var as usize]);
                line.push(' ');
                push_dyadic(&mut line, at);
                line.push('\n');
                out.write_all(line.as_bytes())?;
                stack.push(right as usize);
                stack.push(left as usize);
            }
            Node::Leaf { k } => {
                // The leaf's box is the one its splits give; it is not
                // written again.
                let r = &proof.results[w * k as usize..w * k as usize + w];
                line.clear();
                line.push('L');
                for &v in r {
                    line.push(' ');
                    push_dyadic(&mut line, v);
                }
                line.push('\n');
                out.write_all(line.as_bytes())?;
            }
            Node::Open => unreachable!("a proved statement has no open piece"),
        }
    }
    writeln!(out, "end")?;
    Ok(())
}

// ───────────────────────────── the program ─────────────────────────────

/// What a proved statement reports.
pub struct Report {
    pub name: String,
    pub line: usize,
    pub end_line: usize,
    pub statement: String,
    pub certificate: std::path::PathBuf,
    /// The Lean file, with `--prove-lean`.
    pub lean: Option<std::path::PathBuf>,
    pub proof: Proof,
}

/// Whether `program` has a prove block, at the top level or in a module.
pub fn has_prove(program: &Program) -> bool {
    fn any(items: &[Item]) -> bool {
        items.iter().any(|i| match i {
            Item::Prove(_) => true,
            Item::Module(m) => any(&m.items),
            _ => false,
        })
    }
    any(&program.items)
}

/// Proves every `prove` block of `program`, writes each proved statement's
/// certificate beside `source` (`<stem>.<name>.ycert`), and removes the
/// blocks from the program. Gives the proved statements, and one message per
/// statement that is not proved (or block that is refused); the program may
/// be compiled only if there is none.
pub fn run_program(
    program: &mut Program,
    source: &std::path::Path,
    o: &Options,
) -> (Vec<Report>, Vec<String>) {
    let mut errors = Vec::new();
    fn nested(items: &[Item], errors: &mut Vec<String>) {
        for item in items {
            if let Item::Module(m) = item {
                for inner in &m.items {
                    if let Item::Prove(d) = inner {
                        errors.push(format!(
                            "Line {}: prove {} is inside module {}; write it at the top level of \
                             the file you compile",
                            d.span.line, d.name, m.name
                        ));
                    }
                }
                nested(&m.items, errors);
            }
        }
    }
    nested(&program.items, &mut errors);
    let mut seen: HashMap<String, usize> = HashMap::new();
    let decls: Vec<ProveDecl> = program
        .items
        .iter()
        .filter_map(|i| if let Item::Prove(d) = i { Some(d.clone()) } else { None })
        .collect();
    program.items.retain(|i| !matches!(i, Item::Prove(_)));
    let mut reports = Vec::new();
    for d in decls {
        if let Some(first) = seen.insert(d.name.clone(), d.span.line) {
            errors.push(format!(
                "Line {}: prove {}: the name is used by the prove block at line {first} too; \
                 each needs its own (it names the certificate)",
                d.span.line, d.name
            ));
            continue;
        }
        let p = match plan(&d) {
            Ok(p) => p,
            Err(e) => {
                errors.push(e);
                continue;
            }
        };
        if o.lean {
            if let Err(e) = lean::check_names(&d) {
                errors.push(e);
                continue;
            }
        }
        match prove(&p, o) {
            Ok(proof) => {
                let stem = source.file_stem().map_or("program".into(), |s| s.to_string_lossy().into_owned());
                let path = source.with_file_name(format!("{stem}.{}.ycert", p.name));
                let tmp = source.with_file_name(format!(".{stem}.{}.ycert.part", p.name));
                let written = (|| -> std::io::Result<()> {
                    let f = std::fs::File::create(&tmp)?;
                    let mut w = std::io::BufWriter::new(f);
                    write_certificate(&p, &proof, &mut w)?;
                    w.flush()?;
                    drop(w);
                    std::fs::rename(&tmp, &path)
                })();
                if let Err(e) = written {
                    errors.push(format!(
                        "Line {}: prove {}: proved, but its certificate could not be written to {}: {e}",
                        p.line, p.name, path.display()
                    ));
                    continue;
                }
                let mut lean_path = None;
                if o.lean {
                    let path = source.with_file_name(format!("{stem}.{}.lean", p.name));
                    let tmp = source.with_file_name(format!(".{stem}.{}.lean.part", p.name));
                    let program = source.file_name().map_or("program".into(), |s| s.to_string_lossy().into_owned());
                    let written = (|| -> std::io::Result<()> {
                        let f = std::fs::File::create(&tmp)?;
                        let mut w = std::io::BufWriter::new(f);
                        lean::write_lean(&d, &p, &proof, &program, &mut w)?;
                        w.flush()?;
                        drop(w);
                        std::fs::rename(&tmp, &path)
                    })();
                    if let Err(e) = written {
                        let _ = std::fs::remove_file(&tmp);
                        errors.push(format!(
                            "Line {}: prove {}: proved, but its Lean file could not be written to {}: {e}",
                            p.line, p.name, path.display()
                        ));
                        continue;
                    }
                    lean_path = Some(path);
                }
                reports.push(Report {
                    name: p.name.clone(),
                    line: p.line,
                    end_line: d.end_line,
                    statement: p.text.join("; "),
                    certificate: path,
                    lean: lean_path,
                    proof,
                });
            }
            Err(e) => errors.push(e),
        }
    }
    (reports, errors)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dyadic_is_exact() {
        assert_eq!(dyadic(1.0), "1p0");
        assert_eq!(dyadic(-0.75), "-3p-2");
        assert_eq!(dyadic(0.0), "0p0");
        assert_eq!(dyadic(f64::from_bits(1)), "1p-1074");
        assert_eq!(dyadic(f64::MAX), format!("{}p971", (1u64 << 53) - 1));
        assert_eq!(dyadic(f64::INFINITY), "inf");
    }

    #[test]
    fn decimals_compare_exactly() {
        use std::cmp::Ordering::*;
        assert_eq!(decimal_cmp("-1", "2"), Less);
        assert_eq!(decimal_cmp("0.10", "0.1"), Equal);
        assert_eq!(decimal_cmp("-0", "0"), Equal);
        assert_eq!(decimal_cmp("-0.5", "-0.25"), Less);
        assert_eq!(decimal_cmp("10", "9.99"), Greater);
        assert_eq!(decimal_cmp("0.30000000000000000001", "0.3"), Greater);
    }

    #[test]
    fn a_split_point_lies_strictly_inside() {
        use crate::interval::next_up;
        assert_eq!(split_point(&[0.0, 1.0], 0), Some(0.5));
        assert_eq!(split_point(&[1.0, next_up(1.0)], 0), None);
        assert_eq!(split_point(&[1.0, next_up(next_up(1.0))], 0), Some(next_up(1.0)));
        assert_eq!(split_point(&[-1.0, 1.0], 0).map(f64::to_bits), Some(0.0f64.to_bits()));
        let root = [(0.0, 1.0), (0.0, 4.0)];
        assert_eq!(candidates(&[0.0, 1.0, 0.0, 2.0], &root, Split::Widest), vec![(0, 0.5)]);
        assert_eq!(candidates(&[0.0, 0.5, 0.0, 4.0], &root, Split::Widest), vec![(1, 2.0)]);
        assert_eq!(candidates(&[0.0, 1.0, 0.0, 4.0], &root, Split::Best), vec![(0, 0.5), (1, 2.0)]);
        assert_eq!(candidates(&[1.0, next_up(1.0), 0.0, 4.0], &[(0.0, 2.0), (0.0, 4.0)], Split::Best), vec![(1, 2.0)]);
    }
}
