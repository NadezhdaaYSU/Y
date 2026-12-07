//! The bit-blaster written in Y (`solver/bvblast.ysu`): an SMT-LIB QF_BV
//! problem to CNF, solved by `solver/cdcl.ysu`, every UNSAT proof checked by
//! `solver/lrat_check.ysu`. The answers are checked against an evaluator of
//! the SMT-LIB semantics written here: ground terms of every operator get
//! their value, random formulas over a few small constants are decided by
//! trying every assignment, and every SAT answer's model (read back through
//! the bit-blaster's map of constants to literals) must make the problem's
//! assertions true. Every problem goes through the bit-blaster twice: with
//! its word-level rules and the values of declared constants put in (the
//! default), and with `-raw` (every term blasted as written), so the rules
//! and the circuits are both checked.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::rc::Rc;
use std::sync::OnceLock;

#[path = "common/pinned.rs"]
mod pinned;

fn build(name: &str) -> PathBuf {
    let dir = pinned::pinned_scratch(&format!("solver_{name}"), pinned::SM_PINNED);
    let src = pinned::copy_fixture(&dir, &format!("solver/{name}.ysu"));
    let exe = dir.join(name);
    let out = Command::new(env!("CARGO_BIN_EXE_Y"))
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .current_dir(&dir)
        .output()
        .expect("run Y");
    assert!(
        exe.exists(),
        "{name} did not build:\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    exe
}

fn blaster() -> &'static Path {
    static EXE: OnceLock<PathBuf> = OnceLock::new();
    EXE.get_or_init(|| build("bvblast"))
}

fn solver() -> &'static Path {
    static EXE: OnceLock<PathBuf> = OnceLock::new();
    EXE.get_or_init(|| build("cdcl"))
}

fn checker() -> &'static Path {
    static EXE: OnceLock<PathBuf> = OnceLock::new();
    EXE.get_or_init(|| build("lrat_check"))
}

/// What the pipeline says about a problem.
#[derive(Debug, PartialEq)]
enum Outcome {
    /// bvblast refused it with this exit code (1 malformed, 3 unsupported).
    Refused(i32),
    Unsat,
    /// The constants' values in the model: (name, width (0 a Bool), value).
    Sat(Vec<(String, u32, u64)>),
}

/// The pipeline's answer with the rules on, with `-raw`, and with
/// `-forms` (the rules, every sum that has a form blasted by it and every
/// equality as written, so each form's value is checked, not only those
/// chosen for a smaller CNF).
fn run(smt: &str) -> [Outcome; 3] {
    [run_mode(smt, ""), run_mode(smt, "-raw"), run_mode(smt, "-forms")]
}

fn run_mode(smt: &str, flag: &str) -> Outcome {
    let dir = pinned::scratch("bvblast_run");
    let (p, f, m, l) = (dir.join("p.smt2"), dir.join("f.cnf"), dir.join("m.txt"), dir.join("p.lrat"));
    std::fs::write(&p, smt).unwrap();
    let mut cmd = Command::new(blaster());
    if !flag.is_empty() {
        cmd.arg(flag);
    }
    let r = cmd.arg(&p).arg(&f).arg(&m).output().unwrap();
    let out = String::from_utf8_lossy(&r.stdout).to_string();
    let code = r.status.code().unwrap_or(-1);
    if code != 0 {
        assert!(code == 1 || code == 3, "bvblast exit {code}: {out}\n{smt}");
        let _ = std::fs::remove_dir_all(&dir);
        return Outcome::Refused(code);
    }
    let cnf = std::fs::read_to_string(&f).unwrap();
    let r = Command::new(solver()).arg(&f).arg(&l).output().unwrap();
    let sout = String::from_utf8_lossy(&r.stdout).to_string();
    let result = match r.status.code() {
        Some(20) => {
            let c = Command::new(checker()).arg(&f).arg(&l).output().unwrap();
            assert_eq!(c.status.code(), Some(0), "proof refused: {}\n{smt}", String::from_utf8_lossy(&c.stdout));
            Outcome::Unsat
        }
        Some(10) => {
            let model: std::collections::HashSet<i64> = sout
                .lines()
                .filter(|l| l.starts_with('v'))
                .flat_map(|l| l.split_whitespace().skip(1).map(|t| t.parse::<i64>().unwrap()))
                .filter(|&x| x != 0)
                .collect();
            let lit = |x: i64| model.contains(&x);
            // every clause true in the model
            for line in cnf.lines().skip(1) {
                let c: Vec<i64> = line.split_whitespace().map(|t| t.parse().unwrap()).collect();
                assert!(c.iter().any(|&x| x != 0 && lit(x)), "clause {line} false\n{smt}");
            }
            let map = std::fs::read_to_string(&m).unwrap();
            let vals = map
                .lines()
                .map(|line| {
                    let t: Vec<&str> = line.splitn(2, ' ').collect();
                    let w: u32 = t[0].parse().unwrap();
                    let n = w.max(1) as usize;
                    let rest: Vec<&str> = t[1].splitn(n + 1, ' ').collect();
                    let mut v = 0u64;
                    for (i, x) in rest[..n].iter().enumerate() {
                        if lit(x.parse().unwrap()) {
                            // values here are u64: a case with a wider
                            // constant must fix the bits above 63 to 0
                            assert!(i < 64, "bit {i} of {} set in the model\n{smt}", rest[n]);
                            v |= 1 << i;
                        }
                    }
                    (rest[n].to_string(), w, v)
                })
                .collect();
            Outcome::Sat(vals)
        }
        other => panic!("cdcl exit {other:?}: {sout}\n{smt}"),
    };
    let _ = std::fs::remove_dir_all(&dir);
    result
}

// ---- terms, printed as SMT-LIB and evaluated here ----

#[derive(Clone, Copy, Debug, PartialEq)]
enum Val {
    B(bool),
    V(u32, u64),
}

fn mask(w: u32) -> u64 {
    if w == 64 { !0 } else { (1u64 << w) - 1 }
}

fn signed(w: u32, x: u64) -> i128 {
    if x >> (w - 1) & 1 == 1 { x as i128 - (1i128 << w) } else { x as i128 }
}

#[derive(Clone, Debug)]
enum T {
    Bool(bool),
    /// width, value, how to print it: 0 #b, 1 #x, 2 (_ bvN w) with N = value + k 2^w
    Const(u32, u64, u8, u64),
    /// a declared constant or a let's name
    Sym(String),
    App(&'static str, Vec<T>),
    /// (_ op i [j]) applied
    Idx(&'static str, u32, u32, Box<T>),
    Let(Vec<(String, T)>, Box<T>),
    Named(Box<T>, String),
    /// a defined function applied
    Call(Rc<Fun>, Vec<T>),
}

/// (define-fun name ((param sort)*) sort body); width 0 is Bool.
#[derive(Debug)]
struct Fun {
    name: String,
    params: Vec<(String, u32)>,
    ret: u32,
    body: T,
}

fn sort(w: u32) -> String {
    if w == 0 { "Bool".to_string() } else { format!("(_ BitVec {w})") }
}

fn print(t: &T, s: &mut String) {
    match t {
        T::Bool(b) => s.push_str(if *b { "true" } else { "false" }),
        T::Const(w, v, how, k) => match how {
            0 => s.push_str(&format!("#b{:0w$b}", v, w = *w as usize)),
            1 => s.push_str(&format!("#x{:0w$x}", v, w = (*w / 4) as usize)),
            _ => s.push_str(&format!("(_ bv{} {})", *v as u128 + ((*k as u128) << *w), w)),
        },
        T::Sym(n) => s.push_str(n),
        T::App(op, args) => {
            s.push('(');
            s.push_str(op);
            for a in args {
                s.push(' ');
                print(a, s);
            }
            s.push(')');
        }
        T::Idx(op, i, j, a) => {
            if *op == "extract" {
                s.push_str(&format!("((_ extract {i} {j}) "));
            } else {
                s.push_str(&format!("((_ {op} {i}) "));
            }
            print(a, s);
            s.push(')');
        }
        T::Let(bs, body) => {
            s.push_str("(let (");
            for (n, b) in bs {
                s.push('(');
                s.push_str(n);
                s.push(' ');
                print(b, s);
                s.push(')');
            }
            s.push_str(") ");
            print(body, s);
            s.push(')');
        }
        T::Named(a, n) => {
            s.push_str("(! ");
            print(a, s);
            s.push_str(&format!(" :named {n})"));
        }
        T::Call(f, args) => {
            s.push('(');
            s.push_str(&f.name);
            for a in args {
                s.push(' ');
                print(a, s);
            }
            s.push(')');
        }
    }
}

fn bv(v: Val) -> (u32, u64) {
    match v {
        Val::V(w, x) => (w, x),
        Val::B(_) => panic!("a Bool where a bit-vector belongs"),
    }
}

fn bo(v: Val) -> bool {
    match v {
        Val::B(b) => b,
        Val::V(..) => panic!("a bit-vector where a Bool belongs"),
    }
}

/// SMT-LIB's value of t; env: names in scope, the innermost last, the
/// first g of them the declared constants (all a function's body sees,
/// with its parameters).
fn eval(t: &T, env: &mut Vec<(String, Val)>, g: usize) -> Val {
    match t {
        T::Bool(b) => Val::B(*b),
        T::Const(w, v, _, _) => Val::V(*w, *v),
        T::Sym(n) => env.iter().rev().find(|(m, _)| m == n).unwrap_or_else(|| panic!("{n} unbound")).1,
        T::Named(a, _) => eval(a, env, g),
        T::Let(bs, body) => {
            let vals: Vec<(String, Val)> = bs.iter().map(|(n, b)| (n.clone(), eval(b, env, g))).collect();
            let h = env.len();
            env.extend(vals);
            let r = eval(body, env, g);
            env.truncate(h);
            r
        }
        T::Call(f, args) => {
            let vals: Vec<Val> = args.iter().map(|a| eval(a, env, g)).collect();
            let mut inner = env[..g].to_vec();
            inner.extend(f.params.iter().map(|(n, _)| n.clone()).zip(vals));
            eval(&f.body, &mut inner, g)
        }
        T::Idx(op, i, j, a) => {
            let (w, x) = bv(eval(a, env, g));
            let (i, j) = (*i, *j);
            match *op {
                "extract" => Val::V(i - j + 1, (x >> j) & mask(i - j + 1)),
                "zero_extend" => Val::V(w + i, x),
                "sign_extend" => Val::V(w + i, (signed(w, x) as u64) & mask(w + i)),
                "rotate_left" | "rotate_right" => {
                    let mut k = i % w;
                    if *op == "rotate_right" {
                        k = (w - k) % w;
                    }
                    if k == 0 { Val::V(w, x) } else { Val::V(w, ((x << k) | (x >> (w - k))) & mask(w)) }
                }
                "repeat" => {
                    let mut r = 0u64;
                    for _ in 0..i {
                        r = (r << w) | x;
                    }
                    Val::V(w * i, r)
                }
                _ => unreachable!(),
            }
        }
        T::App(op, args) => {
            let v: Vec<Val> = args.iter().map(|a| eval(a, env, g)).collect();
            match *op {
                "not" => Val::B(!bo(v[0])),
                "and" => Val::B(v.iter().all(|&x| bo(x))),
                "or" => Val::B(v.iter().any(|&x| bo(x))),
                "xor" => Val::B(v.iter().fold(false, |a, &x| a ^ bo(x))),
                "=>" => Val::B(v.iter().rev().skip(1).fold(bo(v[v.len() - 1]), |r, &x| !bo(x) || r)),
                "=" => Val::B(v.windows(2).all(|p| p[0] == p[1])),
                "distinct" => Val::B((0..v.len()).all(|i| (i + 1..v.len()).all(|j| v[i] != v[j]))),
                "ite" => {
                    if bo(v[0]) { v[1] } else { v[2] }
                }
                _ => {
                    let (w, x) = bv(v[0]);
                    let m = mask(w);
                    let ys: Vec<u64> = v[1..].iter().map(|&a| bv(a).1).collect();
                    let y = ys.first().copied().unwrap_or(0);
                    let fold = |f: &dyn Fn(u64, u64) -> u64| Val::V(w, ys.iter().fold(x, |a, &b| f(a, b) & m));
                    let udiv = |a: u64, b: u64| if b == 0 { m } else { a / b };
                    let urem = |a: u64, b: u64| if b == 0 { a } else { a % b };
                    let neg = |a: u64| a.wrapping_neg() & m;
                    let (sx, sy) = (x >> (w - 1) & 1 == 1, y >> (w - 1) & 1 == 1);
                    let (ax, ay) = (if sx { neg(x) } else { x }, if sy { neg(y) } else { y });
                    match *op {
                        "bvnot" => Val::V(w, !x & m),
                        "bvneg" => Val::V(w, neg(x)),
                        "bvand" => fold(&|a, b| a & b),
                        "bvor" => fold(&|a, b| a | b),
                        "bvxor" => fold(&|a, b| a ^ b),
                        "bvadd" => fold(&|a, b| a.wrapping_add(b)),
                        "bvsub" => fold(&|a, b| a.wrapping_sub(b)),
                        "bvmul" => fold(&|a, b| a.wrapping_mul(b)),
                        "bvnand" => Val::V(w, !(x & y) & m),
                        "bvnor" => Val::V(w, !(x | y) & m),
                        "bvxnor" => Val::V(w, !(x ^ y) & m),
                        "bvudiv" => Val::V(w, udiv(x, y)),
                        "bvurem" => Val::V(w, urem(x, y)),
                        "bvsdiv" => {
                            let q = udiv(ax, ay);
                            Val::V(w, if sx == sy { q } else { neg(q) })
                        }
                        "bvsrem" => {
                            let r = urem(ax, ay);
                            Val::V(w, if sx { neg(r) } else { r })
                        }
                        "bvsmod" => {
                            let u = urem(ax, ay);
                            Val::V(
                                w,
                                match (u == 0, sx, sy) {
                                    (true, _, _) | (false, false, false) => u,
                                    (false, true, false) => neg(u).wrapping_add(y) & m,
                                    (false, false, true) => u.wrapping_add(y) & m,
                                    (false, true, true) => neg(u),
                                },
                            )
                        }
                        "bvshl" => Val::V(w, if y >= w as u64 { 0 } else { (x << y) & m }),
                        "bvlshr" => Val::V(w, if y >= w as u64 { 0 } else { x >> y }),
                        "bvashr" => {
                            let s = if y >= w as u64 { w as i128 - 1 } else { y as i128 };
                            Val::V(w, ((signed(w, x) >> s) as u64) & m)
                        }
                        "concat" => {
                            let (wy, y) = bv(v[1]);
                            Val::V(w + wy, (x << wy) | y)
                        }
                        "bvcomp" => Val::V(1, (x == y) as u64),
                        "bvult" => Val::B(x < y),
                        "bvule" => Val::B(x <= y),
                        "bvugt" => Val::B(x > y),
                        "bvuge" => Val::B(x >= y),
                        "bvslt" => Val::B(signed(w, x) < signed(w, y)),
                        "bvsle" => Val::B(signed(w, x) <= signed(w, y)),
                        "bvsgt" => Val::B(signed(w, x) > signed(w, y)),
                        "bvsge" => Val::B(signed(w, x) >= signed(w, y)),
                        _ => panic!("no operator {op}"),
                    }
                }
            }
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
    fn pick<'a, X>(&mut self, xs: &'a [X]) -> &'a X {
        &xs[self.below(xs.len() as u64) as usize]
    }
}

const BIN: [&str; 17] = [
    "bvand", "bvor", "bvxor", "bvnand", "bvnor", "bvxnor", "bvadd", "bvsub", "bvmul", "bvudiv", "bvurem", "bvsdiv",
    "bvsrem", "bvsmod", "bvshl", "bvlshr", "bvashr",
];
const NARY: [&str; 6] = ["bvand", "bvor", "bvxor", "bvadd", "bvsub", "bvmul"];
const CMP: [&str; 8] = ["bvult", "bvule", "bvugt", "bvuge", "bvslt", "bvsle", "bvsgt", "bvsge"];

/// Random terms. vars: declared constants (name, width, 0 a Bool); scope:
/// let names visible here (name, width); funs: functions defined so far;
/// in_body: making a function's body (no :named there); hidden: calls made
/// where a let hides a declared constant; shadow: the percent of lets naming
/// a declared constant.
struct Gen<'a> {
    rng: &'a mut Rng,
    vars: Vec<(String, u32)>,
    maxw: u32,
    lets: u32,
    names: u32,
    funs: Vec<Rc<Fun>>,
    in_body: bool,
    hidden: u32,
    shadow: u64,
}

impl Gen<'_> {
    fn constant(&mut self, w: u32) -> T {
        let v = self.rng.next() & mask(w);
        let how = self.rng.below(3) as u8;
        if how == 1 && w % 4 == 0 {
            T::Const(w, v, 1, 0)
        } else if how == 2 {
            T::Const(w, v, 2, if w < 60 && self.rng.chance(30) { 1 + self.rng.below(5) } else { 0 })
        } else {
            T::Const(w, v, 0, 0)
        }
    }

    fn leaf(&mut self, w: u32, scope: &[(String, u32)]) -> T {
        let mine: Vec<&String> = scope.iter().rev().filter(|(_, x)| *x == w).map(|(n, _)| n).collect();
        if !mine.is_empty() && self.rng.chance(60) {
            // innermost binding of the name wins, so pick names, not entries
            let n = (*self.rng.pick(&mine)).clone();
            let inner = scope.iter().rev().find(|(m, _)| *m == n).unwrap().1;
            if inner == w {
                return T::Sym(n);
            }
        }
        let vs: Vec<String> = self.vars.iter().filter(|(_, x)| *x == w).map(|(n, _)| n.clone()).collect();
        let shadowed = |n: &String| scope.iter().any(|(m, _)| m == n);
        let vs: Vec<String> = vs.into_iter().filter(|n| !shadowed(n)).collect();
        if !vs.is_empty() && self.rng.chance(70) {
            return T::Sym(self.rng.pick(&vs).clone());
        }
        if w == 0 {
            T::Bool(self.rng.chance(50))
        } else {
            self.constant(w)
        }
    }

    fn width(&mut self) -> u32 {
        1 + self.rng.below(self.maxw as u64) as u32
    }

    fn bv(&mut self, w: u32, d: u32, scope: &mut Vec<(String, u32)>) -> T {
        if d == 0 || self.rng.chance(12) {
            return self.leaf(w, scope);
        }
        if !self.funs.is_empty() && self.rng.chance(30) {
            if let Some(t) = self.call(w, d, scope) {
                return t;
            }
        }
        let r = self.rng.below(100);
        if r < 38 {
            let op = *self.rng.pick(&BIN);
            let n = if NARY.contains(&op) && self.rng.chance(25) { 3 } else { 2 };
            T::App(op, (0..n).map(|_| self.bv(w, d - 1, scope)).collect())
        } else if r < 44 {
            T::App(if self.rng.chance(50) { "bvnot" } else { "bvneg" }, vec![self.bv(w, d - 1, scope)])
        } else if r < 52 && w < self.maxw {
            let w2 = w + self.rng.below((self.maxw - w + 1) as u64) as u32;
            let j = self.rng.below((w2 - w + 1) as u64) as u32;
            T::Idx("extract", j + w - 1, j, Box::new(self.bv(w2, d - 1, scope)))
        } else if r < 58 && w >= 2 {
            let w1 = 1 + self.rng.below((w - 1) as u64) as u32;
            T::App("concat", vec![self.bv(w1, d - 1, scope), self.bv(w - w1, d - 1, scope)])
        } else if r < 63 && w >= 2 {
            let k = self.rng.below(w as u64) as u32;
            let op = if self.rng.chance(50) { "zero_extend" } else { "sign_extend" };
            T::Idx(op, k, 0, Box::new(self.bv(w - k, d - 1, scope)))
        } else if r < 68 {
            let op = if self.rng.chance(50) { "rotate_left" } else { "rotate_right" };
            let k = self.rng.below(2 * w as u64 + 1) as u32;
            T::Idx(op, k, 0, Box::new(self.bv(w, d - 1, scope)))
        } else if r < 71 {
            let ks: Vec<u32> = (1..=w).filter(|k| w % k == 0).collect();
            let k = *self.rng.pick(&ks);
            T::Idx("repeat", k, 0, Box::new(self.bv(w / k, d - 1, scope)))
        } else if r < 75 && w == 1 {
            let w2 = self.width();
            T::App("bvcomp", vec![self.bv(w2, d - 1, scope), self.bv(w2, d - 1, scope)])
        } else if r < 85 {
            T::App("ite", vec![self.boolean(d - 1, scope), self.bv(w, d - 1, scope), self.bv(w, d - 1, scope)])
        } else if r < 93 {
            self.let_(w, d, scope)
        } else {
            self.bv(w, d - 1, scope)
        }
    }

    /// (let ((x1 t1) [(x2 t2)]) body): names sometimes reused, so lets
    /// shadow lets and declared constants, and the bindings see the outer
    /// names (parallel let).
    fn let_(&mut self, w: u32, d: u32, scope: &mut Vec<(String, u32)>) -> T {
        let nb = 1 + self.rng.below(2);
        let mut bs = Vec::new();
        let mut new = Vec::new();
        for _ in 0..nb {
            let name = if self.rng.chance(30) && !scope.is_empty() {
                self.rng.pick(scope).0.clone()
            } else if self.rng.chance(self.shadow) && !self.vars.is_empty() {
                self.rng.pick(&self.vars).0.clone()
            } else {
                self.lets += 1;
                format!("l{}", self.lets)
            };
            if bs.iter().any(|(n, _): &(String, T)| *n == name) {
                continue;
            }
            let bw = if self.rng.chance(25) { 0 } else { self.width() };
            let t = if bw == 0 { self.boolean(d - 1, scope) } else { self.bv(bw, d - 1, scope) };
            new.push((name.clone(), bw));
            bs.push((name, t));
        }
        let h = scope.len();
        scope.extend(new);
        let body = if w == 0 { self.boolean(d - 1, scope) } else { self.bv(w, d - 1, scope) };
        scope.truncate(h);
        T::Let(bs, Box::new(body))
    }

    fn boolean(&mut self, d: u32, scope: &mut Vec<(String, u32)>) -> T {
        if d == 0 || self.rng.chance(8) {
            return self.leaf(0, scope);
        }
        if !self.funs.is_empty() && self.rng.chance(30) {
            // a function's value, compared when it is a bit-vector
            let f = self.rng.pick(&self.funs).clone();
            let c = self.call(f.ret, d, scope).unwrap();
            if f.ret == 0 {
                return c;
            }
            let op = if self.rng.chance(50) { "=" } else { *self.rng.pick(&CMP) };
            let other = self.bv(f.ret, d - 1, scope);
            return T::App(op, if self.rng.chance(50) { vec![c, other] } else { vec![other, c] });
        }
        let r = self.rng.below(100);
        if r < 42 {
            let w = self.width();
            let ops = ["=", "=", "distinct"];
            let op = if self.rng.chance(70) { *self.rng.pick(&CMP) } else { *self.rng.pick(&ops) };
            let n = if op == "=" || op == "distinct" { if self.rng.chance(25) { 3 } else { 2 } } else { 2 };
            T::App(op, (0..n).map(|_| self.bv(w, d - 1, scope)).collect())
        } else if r < 50 {
            T::App("not", vec![self.boolean(d - 1, scope)])
        } else if r < 80 {
            let op = *self.rng.pick(&["and", "or", "xor", "=>", "=", "distinct"]);
            let n = if self.rng.chance(30) { 3 } else { 2 };
            T::App(op, (0..n).map(|_| self.boolean(d - 1, scope)).collect())
        } else if r < 87 {
            T::App("ite", vec![self.boolean(d - 1, scope), self.boolean(d - 1, scope), self.boolean(d - 1, scope)])
        } else if r < 94 {
            self.let_(0, d, scope)
        } else if self.in_body {
            self.boolean(d - 1, scope)
        } else {
            self.names += 1;
            let name = format!("n{}", self.names);
            T::Named(Box::new(self.boolean(d - 1, scope)), name)
        }
    }

    /// A call of a function returning width w (0 a Bool), if one does; its
    /// arguments are made in the caller's scope.
    fn call(&mut self, w: u32, d: u32, scope: &mut Vec<(String, u32)>) -> Option<T> {
        let fs: Vec<Rc<Fun>> = self.funs.iter().filter(|f| f.ret == w).cloned().collect();
        if fs.is_empty() {
            return None;
        }
        let f = self.rng.pick(&fs).clone();
        if scope.iter().any(|(n, _)| self.vars.iter().any(|(m, _)| m == n)) {
            self.hidden += 1;
        }
        let args = f
            .params
            .iter()
            .map(|&(_, pw)| if pw == 0 { self.boolean(d - 1, scope) } else { self.bv(pw, d - 1, scope) })
            .collect();
        Some(T::Call(f, args))
    }

    /// Function k: 1 to 3 parameters, named at times as a declared constant
    /// (shadowing it) or as a let's name, of either sort; a body that sees
    /// them, the declared constants and the functions before it (and makes
    /// lets of its own).
    fn function(&mut self, k: usize) -> Fun {
        let np = 1 + self.rng.below(3) as usize;
        let mut params: Vec<(String, u32)> = Vec::new();
        while params.len() < np {
            let name = if self.rng.chance(25) && !self.vars.is_empty() {
                self.rng.pick(&self.vars).0.clone()
            } else if self.rng.chance(30) {
                format!("l{}", 1 + self.rng.below(4))
            } else {
                format!("p{}", self.rng.below(4))
            };
            if params.iter().any(|(n, _)| *n == name) {
                continue;
            }
            let w = if self.rng.chance(20) { 0 } else { self.width() };
            params.push((name, w));
        }
        let ret = if self.rng.chance(30) { 0 } else { self.width() };
        let mut scope = params.clone();
        let d = 1 + self.rng.below(3) as u32;
        self.in_body = true;
        let body = if ret == 0 { self.boolean(d, &mut scope) } else { self.bv(ret, d, &mut scope) };
        self.in_body = false;
        Fun { name: format!("f{k}"), params, ret, body }
    }
}

fn smt(decls: &[(String, u32)], funs: &[Rc<Fun>], asserts: &[T]) -> String {
    let mut s = String::from("(set-info :smt-lib-version 2.6)\n(set-logic QF_BV)\n");
    for (i, (n, w)) in decls.iter().enumerate() {
        if i % 2 == 0 {
            s.push_str(&format!("(declare-fun {n} () {})\n", sort(*w)));
        } else {
            s.push_str(&format!("(declare-const {n} {})\n", sort(*w)));
        }
    }
    for f in funs {
        s.push_str(&format!("(define-fun {} (", f.name));
        for (n, w) in &f.params {
            s.push_str(&format!("({n} {})", sort(*w)));
        }
        s.push_str(&format!(") {}\n  ", sort(f.ret)));
        print(&f.body, &mut s);
        s.push_str(")\n");
    }
    for a in asserts {
        s.push_str("(assert ");
        print(a, &mut s);
        s.push_str(")\n");
    }
    s.push_str("(check-sat)\n(exit)\n");
    s
}

fn holds(asserts: &[T], env: &mut Vec<(String, Val)>) -> bool {
    let g = env.len();
    asserts.iter().all(|a| bo(eval(a, env, g)))
}

/// Ground terms of every operator, widths 1 to 64: the term equal to its
/// value is satisfiable, different from it unsatisfiable.
#[test]
fn ground_terms_have_their_values() {
    let mut rng = Rng(0x2545f4914f6cdd1d);
    let mut seen = std::collections::HashSet::new();
    for k in 0..250 {
        let maxw = if k % 3 == 0 { 64 } else { 8 };
        let mut g = Gen { rng: &mut rng, vars: vec![], maxw, lets: 0, names: 0, funs: vec![], in_body: false, hidden: 0, shadow: 20 };
        let w = g.width();
        let d = 1 + g.rng.below(4) as u32;
        let t = g.bv(w, d, &mut vec![]);
        let (_, v) = bv(eval(&t, &mut vec![], 0));
        let mut text = String::new();
        print(&t, &mut text);
        for op in text.split(|c: char| c == '(' || c == ' ') {
            seen.insert(op.to_string());
        }
        let c = T::Const(w, v, 0, 0);
        let eq = T::App("=", vec![t.clone(), c.clone()]);
        let ne = T::App("distinct", vec![t, c]);
        for (mode, o) in run(&smt(&[], &[], &[eq])).into_iter().enumerate() {
            assert_eq!(o, Outcome::Sat(vec![]), "term {k}, mode {mode}");
        }
        for (mode, o) in run(&smt(&[], &[], &[ne])).into_iter().enumerate() {
            assert_eq!(o, Outcome::Unsat, "term {k}, mode {mode}");
        }
    }
    for op in BIN.iter().chain(CMP.iter()).chain(
        ["bvnot", "bvneg", "concat", "extract", "zero_extend", "sign_extend", "rotate_left", "rotate_right", "repeat", "ite", "let"]
            .iter(),
    ) {
        assert!(seen.contains(*op), "no ground term used {op}");
    }
}

/// Up to 3 declared constants of at most 12 bits in all: (name, width (0 a
/// Bool)), and the bits.
fn random_vars(rng: &mut Rng) -> (Vec<(String, u32)>, u32) {
    let mut vars = Vec::new();
    let mut bits = 0;
    let nv = 1 + rng.below(3);
    for i in 0..nv {
        let w = if rng.chance(20) { 0 } else { 1 + rng.below(6) as u32 };
        if bits + w.max(1) > 12 {
            break;
        }
        bits += w.max(1);
        let name = if rng.chance(15) { format!("|v {i}|") } else { format!("v{i}") };
        vars.push((name, w));
    }
    (vars, bits)
}

/// Whether the problem `text` (its constants vars, its assertions asserts)
/// is satisfiable: the pipeline's answer, checked against trying every
/// assignment, a SAT answer's model making every assertion true.
fn decide(k: usize, vars: &[(String, u32)], bits: u32, asserts: &[T], text: &str) -> bool {
    let mut any = false;
    for a in 0u64..(1 << bits) {
        let mut env = Vec::new();
        let mut s = 0;
        for (n, w) in vars {
            let x = (a >> s) & mask(w.max(&1).to_owned());
            s += w.max(&1);
            env.push((n.clone(), if *w == 0 { Val::B(x == 1) } else { Val::V(*w, x) }));
        }
        if holds(asserts, &mut env) {
            any = true;
            break;
        }
    }
    for (mode, o) in run(text).into_iter().enumerate() {
        match o {
            Outcome::Sat(model) => {
                assert!(any, "formula {k}, mode {mode}: SAT, but no assignment works\n{text}");
                let mut env = Vec::new();
                for (n, w) in vars {
                    let bare = n.trim_matches('|');
                    let (_, mw, x) = model.iter().find(|(m, _, _)| m == bare).unwrap_or_else(|| panic!("{n} not in the map"));
                    assert_eq!(mw, w, "{n}'s width in the map");
                    env.push((n.clone(), if *w == 0 { Val::B(*x == 1) } else { Val::V(*w, *x) }));
                }
                assert!(holds(asserts, &mut env), "formula {k}, mode {mode}: the model {model:?} makes an assertion false\n{text}");
            }
            Outcome::Unsat => assert!(!any, "formula {k}, mode {mode}: UNSAT, but an assignment works\n{text}"),
            Outcome::Refused(c) => panic!("formula {k}, mode {mode}: refused with {c}\n{text}"),
        }
    }
    any
}

/// Random formulas over at most 12 bits of constants: the answer is the one
/// trying every assignment gives, and a model makes every assertion true.
#[test]
fn random_formulas_get_the_brute_force_answer() {
    let mut rng = Rng(0x9e3779b97f4a7c15);
    let (mut sat, mut unsat) = (0, 0);
    for k in 0..300 {
        let (vars, bits) = random_vars(&mut rng);
        let mut g = Gen { rng: &mut rng, vars: vars.clone(), maxw: 6, lets: 0, names: 0, funs: vec![], in_body: false, hidden: 0, shadow: 20 };
        let na = 1 + g.rng.below(3);
        let asserts: Vec<T> = (0..na)
            .map(|_| {
                let d = 2 + g.rng.below(3) as u32;
                g.boolean(d, &mut vec![])
            })
            .collect();
        let text = smt(&vars, &[], &asserts);
        if decide(k, &vars, bits, &asserts, &text) {
            sat += 1;
        } else {
            unsat += 1;
        }
    }
    assert!(sat > 50 && unsat > 50, "{sat} sat, {unsat} unsat");
}

/// The same with 1 to 3 functions defined first (define-fun with
/// parameters): calls in assertions, in lets (whose names, often a declared
/// constant's, a body must not see), in arguments and in later bodies.
#[test]
fn random_formulas_with_functions() {
    let mut rng = Rng(0xd1b54a32d192ed03);
    let (mut sat, mut unsat, mut calls, mut hidden) = (0, 0, 0, 0);
    for k in 0..200 {
        let (vars, bits) = random_vars(&mut rng);
        let mut g = Gen { rng: &mut rng, vars: vars.clone(), maxw: 6, lets: 0, names: 0, funs: vec![], in_body: false, hidden: 0, shadow: 50 };
        let nf = 1 + g.rng.below(3) as usize;
        for i in 0..nf {
            let f = g.function(i);
            g.funs.push(Rc::new(f));
        }
        let na = 1 + g.rng.below(3);
        let asserts: Vec<T> = (0..na)
            .map(|_| {
                let d = 2 + g.rng.below(3) as u32;
                g.boolean(d, &mut vec![])
            })
            .collect();
        let funs = g.funs.clone();
        hidden += g.hidden;
        let text = smt(&vars, &funs, &asserts);
        calls += text.split("(assert").skip(1).map(|a| a.matches("(f").count()).sum::<usize>();
        if decide(k, &vars, bits, &asserts, &text) {
            sat += 1;
        } else {
            unsat += 1;
        }
    }
    assert!(sat > 30 && unsat > 30, "{sat} sat, {unsat} unsat");
    eprintln!("{sat} sat, {unsat} unsat, {calls} calls, {hidden} where a let hides a constant");
    assert!(calls > 300 && hidden > 30, "{calls} calls, {hidden} where a let hides a constant");
}

fn answer(text: &str) -> &'static str {
    let say = |o: &Outcome| match o {
        Outcome::Sat(_) => "sat",
        Outcome::Unsat => "unsat",
        Outcome::Refused(1) => "malformed",
        Outcome::Refused(_) => "unsupported",
    };
    let [a, b, c] = run(text);
    assert_eq!(say(&a), say(&b), "with and without the rules\n{text}");
    assert_eq!(say(&a), say(&c), "with the rules and with -forms\n{text}");
    say(&a)
}

#[test]
fn scoping_names_and_commands() {
    let h = "(set-logic QF_BV)\n";
    let e = "\n(check-sat)\n(exit)\n";
    for (what, body, want) in [
        ("a let's bindings see the outer names", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(assert (= x #x3))(assert (= y #x5))(assert (let ((y x) (x y)) (and (= y #x3) (= x #x5))))", "sat"),
        ("... and not each other", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(assert (= x #x3))(assert (= y #x5))(assert (let ((y x) (x y)) (= y #x5)))", "unsat"),
        ("the outer let's name comes back", "(assert (let ((a #x1)) (and (let ((a #x2)) (= a #x2)) (= a #x1))))", "sat"),
        ("... and is not the inner one", "(assert (let ((a #x1)) (and (let ((a #x2)) (= a #x2)) (= a #x2))))", "unsat"),
        ("a declared name comes back after a let", "(declare-const a (_ BitVec 4))(assert (= a #x7))(assert (and (let ((a #x2)) (= a #x2)) (= a #x7)))", "sat"),
        ("a let's name past its let", "(assert (and (let ((q true)) q) q))", "malformed"),
        (":named names its term", "(declare-const x (_ BitVec 8))(assert (! (bvult x #x05) :named small))(assert (not small))", "unsat"),
        ("a name named twice", "(assert (! true :named a))(assert (! true :named a))", "malformed"),
        ("other attributes ignored", "(assert (! (= #b1 #b1) :pattern (a b) :weight 3))", "sat"),
        ("|x| is x", "(declare-const |abc| Bool)(assert abc)(assert (not |abc|))", "unsat"),
        ("define-fun without parameters", "(declare-const x (_ BitVec 8))(define-fun y () (_ BitVec 8) (bvadd x #x01))(assert (= y #x00))(assert (not (= x #xff)))", "unsat"),
        ("define-fun of the wrong sort", "(define-fun y () (_ BitVec 8) #x1)", "malformed"),
        ("widths differ", "(assert (= #x1 #b1))", "malformed"),
        ("a Bool and a bit-vector", "(assert (= true #b1))", "malformed"),
        ("extract past the width", "(assert (= ((_ extract 8 0) #xff) #b0))", "malformed"),
        ("not of a bit-vector", "(assert (not #b1))", "malformed"),
        ("a bit-vector asserted", "(assert #b1)", "malformed"),
        ("a bad hex digit", "(assert (= #xg #x0))", "malformed"),
        ("a bad binary digit", "(assert (= #b2 #b0))", "malformed"),
        ("undeclared", "(assert (= x #b1))", "malformed"),
        ("declared twice", "(declare-const x Bool)(declare-const x Bool)(assert x)", "malformed"),
        ("a function with arguments", "(declare-fun f ((_ BitVec 4)) (_ BitVec 4))(assert (= (f #x1) #x2))", "unsupported"),
        ("push", "(push 1)(assert true)", "unsupported"),
        ("a Bool function", "(define-fun f ((a Bool)) Bool a)(assert (f false))", "unsat"),
        ("... true", "(define-fun f ((a Bool)) Bool a)(assert (f true))", "sat"),
        ("a body is the global y, not the caller's let", "(declare-const y (_ BitVec 4))(define-fun f ((x (_ BitVec 4))) (_ BitVec 4) (bvadd x y))(assert (= y #x1))(assert (let ((y #x5)) (= (f #x0) #x1)))", "sat"),
        ("... so not 5", "(declare-const y (_ BitVec 4))(define-fun f ((x (_ BitVec 4))) (_ BitVec 4) (bvadd x y))(assert (= y #x1))(assert (let ((y #x5)) (= (f #x0) #x5)))", "unsat"),
        ("a parameter shadows a declared name", "(declare-const x (_ BitVec 4))(define-fun f ((x (_ BitVec 4))) (_ BitVec 4) x)(assert (= x #x1))(assert (= (f #x2) #x2))", "sat"),
        ("... and is not it", "(declare-const x (_ BitVec 4))(define-fun f ((x (_ BitVec 4))) (_ BitVec 4) x)(assert (= x #x1))(assert (= (f #x2) #x1))", "unsat"),
        ("calls in calls", "(define-fun g ((a (_ BitVec 4))) (_ BitVec 4) (bvadd a #x1))(define-fun h ((a (_ BitVec 4))) (_ BitVec 4) (g (g a)))(assert (not (= (h #x3) #x5)))", "unsat"),
        ("two parameters in order", "(define-fun s ((a (_ BitVec 4)) (b (_ BitVec 4))) (_ BitVec 4) (bvsub a b))(assert (= (s #x5 #x3) #x2))", "sat"),
        ("... not swapped", "(define-fun s ((a (_ BitVec 4)) (b (_ BitVec 4))) (_ BitVec 4) (bvsub a b))(assert (= (s #x5 #x3) #xe))", "unsat"),
        ("a let in a body", "(define-fun r ((x (_ BitVec 4)) (n (_ BitVec 4))) (_ BitVec 4) (let ((a (bvand n #x3))) (bvlshr x a)))(assert (= (r #x8 #x7) #x1))", "sat"),
        ("an argument's let names stay the caller's", "(define-fun f ((a (_ BitVec 4))) (_ BitVec 4) (bvadd a a))(assert (let ((a #x3)) (= (f a) #x6)))", "sat"),
        ("a function in a let in a function", "(define-fun g ((a (_ BitVec 4))) (_ BitVec 4) (bvnot a))(define-fun h ((a (_ BitVec 4))) (_ BitVec 4) (let ((a (g a))) (g (bvadd a #x1))))(assert (not (= (h #x3) #x2)))", "unsat"),
        ("the call is the assertion", "(define-fun p ((a Bool)) Bool (not a))(assert (p true))", "unsat"),
        ("a constant body", "(define-fun t ((a Bool)) Bool true)(assert (t false))", "sat"),
        ("a parameter past its definition", "(define-fun f ((q Bool)) Bool q)(assert q)", "malformed"),
        ("too few arguments", "(define-fun s ((a (_ BitVec 4)) (b (_ BitVec 4))) (_ BitVec 4) a)(assert (= (s #x5) #x5))", "malformed"),
        ("too many arguments", "(define-fun f ((a (_ BitVec 4))) (_ BitVec 4) a)(assert (= (f #x5 #x5) #x5))", "malformed"),
        ("an argument of the wrong width", "(define-fun f ((a (_ BitVec 4))) (_ BitVec 4) a)(assert (= (f #b1) #x1))", "malformed"),
        ("a Bool for a bit-vector", "(define-fun f ((a (_ BitVec 4))) (_ BitVec 4) a)(assert (= (f true) #x1))", "malformed"),
        ("a 1-bit vector for a Bool", "(define-fun f ((a Bool)) Bool a)(assert (f #b1))", "malformed"),
        ("a Bool for a 1-bit vector", "(define-fun f ((a (_ BitVec 1))) Bool (= a #b1))(assert (f true))", "malformed"),
        ("a function's name given to a :named term", "(define-fun f ((a Bool)) Bool a)(assert (! true :named f))", "malformed"),
        ("an unused parameter's width is still checked", "(define-fun f ((a (_ BitVec 4))) Bool true)(assert (f #b1))", "malformed"),
        ("... and its sort", "(define-fun f ((a (_ BitVec 1))) Bool true)(assert (f true))", "malformed"),
        ("a parameter used at any sort", "(define-fun f ((a Bool)) Bool (= a a))(assert (f #b1))", "malformed"),
        ("a body of the wrong sort", "(define-fun f ((a (_ BitVec 4))) Bool a)", "malformed"),
        ("a body naming an unknown name", "(define-fun f ((a (_ BitVec 4))) (_ BitVec 4) (bvadd a zz))", "malformed"),
        ("a parameter twice", "(define-fun f ((a (_ BitVec 4)) (a (_ BitVec 4))) (_ BitVec 4) a)", "malformed"),
        ("a function defined twice", "(define-fun f ((a Bool)) Bool a)(define-fun f ((a Bool)) Bool a)", "malformed"),
        ("a function named as a constant", "(declare-const f Bool)(define-fun f ((a Bool)) Bool a)", "malformed"),
        ("a constant named as a function", "(define-fun f ((a Bool)) Bool a)(declare-const f Bool)", "malformed"),
        ("a function used before it is defined", "(define-fun g ((a Bool)) Bool (f a))(define-fun f ((a Bool)) Bool a)", "unsupported"),
        ("a function calling itself", "(define-fun f ((a Bool)) Bool (f a))", "unsupported"),
        ("a :named inside a body", "(define-fun f ((a Bool)) Bool (! a :named n))(assert (f true))", "unsupported"),
        ("a let in one body does not lend the caller's name to the next", "(declare-const y (_ BitVec 4))(define-fun g ((a (_ BitVec 4))) (_ BitVec 4) (let ((y a)) y))(define-fun h ((a (_ BitVec 4))) (_ BitVec 4) (bvadd a y))(assert (= y #x1))(assert (let ((y #x5)) (= (bvadd (g #x0) (h #x0)) #x1)))", "sat"),
        ("... nor does a parameter", "(declare-const y (_ BitVec 4))(define-fun g ((y (_ BitVec 4))) (_ BitVec 4) y)(define-fun h ((a (_ BitVec 4))) (_ BitVec 4) (bvadd a y))(assert (= y #x1))(assert (let ((y #x5)) (= (bvadd (g #x0) (h #x0)) #x1)))", "sat"),
        ("a :named in an argument", "(define-fun f ((a Bool)) Bool a)(assert (f (! true :named n)))(assert n)", "sat"),
        ("a function without its arguments", "(define-fun f ((a Bool)) Bool a)(assert f)", "malformed"),
        ("a parameter named as an operator", "(define-fun f ((bvadd Bool)) Bool true)", "malformed"),
        ("a body of a later-declared name", "(define-fun f ((a (_ BitVec 4))) (_ BitVec 4) y)(declare-const y (_ BitVec 4))", "malformed"),
        ("a body uses an earlier define-fun", "(declare-const x (_ BitVec 4))(define-fun k () (_ BitVec 4) (bvadd x #x1))(define-fun f ((a (_ BitVec 4))) (_ BitVec 4) (bvsub k a))(assert (not (= (f x) #x1)))", "unsat"),
        ("a parameter shadows a 0-ary define-fun", "(define-fun k () (_ BitVec 4) #x7)(define-fun f ((k (_ BitVec 4))) (_ BitVec 4) k)(assert (= (f #x2) #x7))", "unsat"),
        ("a param named like the function", "(define-fun f ((f (_ BitVec 4))) (_ BitVec 4) (bvadd f #x1))(assert (= (f #x2) #x3))", "sat"),
        ("nested let shadows a parameter", "(define-fun f ((a (_ BitVec 4))) (_ BitVec 4) (let ((a #x9)) a))(assert (= (f #x2) #x9))", "sat"),
        ("N mod 2^W", "(assert (= (_ bv257 8) #x01))", "sat"),
        ("a numeral past 64 bits", "(assert (= (_ bv340282366920938463463374607431768211457 8) #x01))", "sat"),
        ("... and not something else", "(assert (= (_ bv340282366920938463463374607431768211457 8) #x02))", "unsat"),
        ("a shift by 99 of 100 bits", "(declare-const x (_ BitVec 100))(assert (= (bvshl x (_ bv99 100)) (bvshl (_ bv1 100) (_ bv99 100))))(assert (= ((_ extract 0 0) x) #b0))", "unsat"),
        ("bvudiv by 0 is all ones", "(declare-const x (_ BitVec 6))(assert (not (= (bvudiv x #b000000) #b111111)))", "unsat"),
        ("bvurem by 0 is the dividend", "(declare-const x (_ BitVec 6))(assert (not (= (bvurem x #b000000) x)))", "unsat"),
        ("bvsdiv of a negative by 0 is 1", "(declare-const x (_ BitVec 6))(assert (bvslt x #b000000))(assert (not (= (bvsdiv x #b000000) #b000001)))", "unsat"),
        ("bvsrem by 0 is the dividend", "(declare-const x (_ BitVec 6))(assert (not (= (bvsrem x #b000000) x)))", "unsat"),
        ("bvsmod by 0 is the dividend", "(declare-const x (_ BitVec 6))(assert (not (= (bvsmod x #b000000) x)))", "unsat"),
        ("bvshl by the width or more is 0", "(declare-const x (_ BitVec 5))(declare-const s (_ BitVec 5))(assert (bvuge s #b00101))(assert (not (= (bvshl x s) #b00000)))", "unsat"),
        ("bvashr of a negative by the width or more is all ones", "(declare-const x (_ BitVec 5))(declare-const s (_ BitVec 5))(assert (bvuge s #b00101))(assert (bvslt x #b00000))(assert (not (= (bvashr x s) #b11111)))", "unsat"),
        ("bvsub of three, left to right", "(assert (not (= (bvsub #x9 #x2 #x3) #x4)))", "unsat"),
        ("= of three is chained", "(declare-const a Bool)(declare-const b Bool)(declare-const c Bool)(assert (= a b c))(assert a)(assert (not c))", "unsat"),
        ("distinct of three Bools", "(declare-const a Bool)(declare-const b Bool)(declare-const c Bool)(assert (distinct a b c))", "unsat"),
        ("=> groups to the right", "(assert (not (=> false true false)))", "unsat"),
        ("xor of three", "(assert (xor true true true))", "sat"),
        ("8-bit multiplication commutes","(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(assert (not (= (bvmul x y) (bvmul y x))))", "unsat"),
        ("no assertions", "", "sat"),
    ] {
        assert_eq!(answer(&format!("{h}{body}{e}")), want, "{what}");
    }
    for (what, text, want) in [
        ("unclosed", "(assert (= #b1 #b1)\n(check-sat)", "malformed"),
        ("closed twice", "(assert (= #b1 #b1)))(check-sat)", "malformed"),
        ("two check-sats", "(assert true)(check-sat)(check-sat)", "unsupported"),
        ("an assertion after check-sat", "(assert true)(check-sat)(assert false)", "unsupported"),
        ("no check-sat", "(assert true)", "unsupported"),
        ("check-sat-assuming", "(declare-const p Bool)(check-sat-assuming (p))", "unsupported"),
        ("skipped commands", "(set-info :smt-lib-version 2.6)(set-option :produce-models true)(set-logic QF_BV)(set-info :source |a\nmulti-line (source)|)(set-info :status unsat)(assert false)(check-sat)(get-model)(get-info :reason-unknown)(exit)", "unsat"),
        ("comments", "; a comment (with parens\n(assert true) ; another\n(check-sat)", "sat"),
        ("a string with a quote", "(set-info :notes \"a \"\"quoted\"\" (word)\")(assert true)(check-sat)", "sat"),
    ] {
        assert_eq!(answer(text), want, "{what}");
    }
    let r = Command::new(blaster()).output().unwrap();
    assert_eq!(r.status.code(), Some(2), "no arguments");
}

/// Terms of the shapes the word-level rules rewrite, at widths up to 64
/// over declared constants of at most 6 bits: sums with a term repeated or
/// negated (x + c x, ~x + x), products by 0, 1, all ones, powers of two,
/// the top bit; shifts and divisions by constants; concats with constant
/// high parts and extracts of sums, products and concats; zero and sign
/// extensions; comparisons of such terms, and x = t for a declared x (the
/// values put in).
struct RGen<'a> {
    rng: &'a mut Rng,
    vars: Vec<(String, u32)>,
}

impl RGen<'_> {
    fn special(&mut self, w: u32) -> T {
        let v = match self.rng.below(8) {
            0 => 0,
            1 => 1,
            2 => mask(w),
            3 => 1u64 << self.rng.below(w as u64),
            4 => 1u64 << (w - 1),
            5 => mask(w) - 1,
            _ => self.rng.next() & mask(w),
        };
        T::Const(w, v, 2, 0)
    }

    /// A term of width w built up from the declared constants.
    fn leaf(&mut self, w: u32) -> T {
        let same: Vec<String> = self.vars.iter().filter(|(_, x)| *x == w).map(|(n, _)| n.clone()).collect();
        if !same.is_empty() && self.rng.chance(60) {
            return T::Sym(self.rng.pick(&same).clone());
        }
        let narrow: Vec<(String, u32)> = self.vars.iter().filter(|(_, x)| *x > 0 && *x < w).cloned().collect();
        if !narrow.is_empty() && self.rng.chance(75) {
            let (n, x) = self.rng.pick(&narrow).clone();
            return match self.rng.below(3) {
                0 => T::Idx("zero_extend", w - x, 0, Box::new(T::Sym(n))),
                1 => T::Idx("sign_extend", w - x, 0, Box::new(T::Sym(n))),
                _ => {
                    let c = self.special(w - x);
                    T::App("concat", vec![c, T::Sym(n)])
                }
            };
        }
        let wide: Vec<(String, u32)> = self.vars.iter().filter(|(_, x)| *x > w).cloned().collect();
        if !wide.is_empty() && self.rng.chance(60) {
            let (n, x) = self.rng.pick(&wide).clone();
            let j = self.rng.below((x - w + 1) as u64) as u32;
            return T::Idx("extract", j + w - 1, j, Box::new(T::Sym(n)));
        }
        self.special(w)
    }

    fn bv(&mut self, w: u32, d: u32) -> T {
        if d == 0 || self.rng.chance(10) {
            return self.leaf(w);
        }
        let r = self.rng.below(100);
        if r < 14 {
            // a sum in which a term comes back, scaled or complemented
            let t = self.bv(w, d - 1);
            let c = self.special(w);
            let u = self.bv(w, d - 1);
            match self.rng.below(4) {
                0 => T::App("bvadd", vec![t.clone(), T::App("bvmul", vec![c, t]), u]),
                1 => T::App("bvadd", vec![T::App("bvnot", vec![t.clone()]), u, t]),
                2 => T::App("bvsub", vec![T::App("bvadd", vec![t.clone(), u]), t]),
                _ => T::App("bvadd", vec![T::App("bvneg", vec![t.clone()]), c, t]),
            }
        } else if r < 26 {
            let op = *self.rng.pick(&["bvadd", "bvsub", "bvmul", "bvand", "bvor", "bvxor"]);
            T::App(op, vec![self.bv(w, d - 1), self.bv(w, d - 1)])
        } else if r < 34 {
            let c = self.special(w);
            let t = self.bv(w, d - 1);
            if self.rng.chance(50) { T::App("bvmul", vec![c, t]) } else { T::App("bvmul", vec![t, c]) }
        } else if r < 42 {
            let op = *self.rng.pick(&["bvshl", "bvlshr", "bvashr"]);
            let k = self.rng.below(w as u64 + 2) & mask(w);
            T::App(op, vec![self.bv(w, d - 1), T::Const(w, k, 2, 0)])
        } else if r < 48 {
            let op = *self.rng.pick(&["bvudiv", "bvurem"]);
            let c = self.special(w);
            T::App(op, vec![self.bv(w, d - 1), c])
        } else if r < 58 && w >= 2 {
            let w1 = 1 + self.rng.below((w - 1) as u64) as u32;
            let hi = if self.rng.chance(40) { self.special(w1) } else { self.bv(w1, d - 1) };
            T::App("concat", vec![hi, self.bv(w - w1, d - 1)])
        } else if r < 70 {
            // the low or middle bits of a wider sum, product, concat or extension
            let w2 = (w + 1 + self.rng.below(12) as u32).min(64);
            if w2 <= w {
                return self.bv(w, d - 1);
            }
            let j = if self.rng.chance(60) { 0 } else { self.rng.below((w2 - w + 1) as u64) as u32 };
            T::Idx("extract", j + w - 1, j, Box::new(self.bv(w2, d - 1)))
        } else if r < 76 && w >= 2 {
            let k = 1 + self.rng.below((w - 1) as u64) as u32;
            let op = if self.rng.chance(50) { "zero_extend" } else { "sign_extend" };
            T::Idx(op, k, 0, Box::new(self.bv(w - k, d - 1)))
        } else if r < 82 {
            T::App(if self.rng.chance(50) { "bvnot" } else { "bvneg" }, vec![self.bv(w, d - 1)])
        } else if r < 90 {
            T::App("ite", vec![self.boolean(d - 1), self.bv(w, d - 1), self.bv(w, d - 1)])
        } else {
            let op = if self.rng.chance(50) { "rotate_left" } else { "rotate_right" };
            let k = self.rng.below(2 * w as u64 + 1) as u32;
            T::Idx(op, k, 0, Box::new(self.bv(w, d - 1)))
        }
    }

    fn width(&mut self) -> u32 {
        *self.rng.pick(&[1, 2, 3, 5, 8, 8, 12, 16, 16, 31, 32, 32, 33, 63, 64, 64])
    }

    fn boolean(&mut self, d: u32) -> T {
        if d == 0 || self.rng.chance(6) {
            let bs: Vec<String> = self.vars.iter().filter(|(_, x)| *x == 0).map(|(n, _)| n.clone()).collect();
            if !bs.is_empty() && self.rng.chance(70) {
                return T::Sym(self.rng.pick(&bs).clone());
            }
            return T::Bool(self.rng.chance(50));
        }
        let r = self.rng.below(100);
        if r < 50 {
            let w = self.width();
            let op = if self.rng.chance(45) { "=" } else if self.rng.chance(10) { "distinct" } else { *self.rng.pick(&CMP) };
            T::App(op, vec![self.bv(w, d - 1), self.bv(w, d - 1)])
        } else if r < 62 {
            T::App("not", vec![self.boolean(d - 1)])
        } else if r < 90 {
            let op = *self.rng.pick(&["and", "or", "xor", "=>", "="]);
            T::App(op, vec![self.boolean(d - 1), self.boolean(d - 1)])
        } else {
            T::App("ite", vec![self.boolean(d - 1), self.boolean(d - 1), self.boolean(d - 1)])
        }
    }

    /// x = t for a declared x (t at times holding x), or a formula.
    fn assertion(&mut self) -> T {
        if self.rng.chance(40) {
            let (n, w) = self.rng.pick(&self.vars).clone();
            let d = 1 + self.rng.below(3) as u32;
            let t = if w == 0 { self.boolean(d) } else { self.bv(w, d) };
            if self.rng.chance(50) { T::App("=", vec![T::Sym(n), t]) } else { T::App("=", vec![t, T::Sym(n)]) }
        } else {
            let d = 2 + self.rng.below(3) as u32;
            self.boolean(d)
        }
    }
}

/// Random formulas made for the rules (RGen) over at most 12 bits of
/// constants: the answer is the one trying every assignment gives, and a
/// model (values put in included, read back through the map) makes every
/// assertion true, with the rules and with -raw.
#[test]
fn random_formulas_for_the_rules() {
    let mut rng = Rng(0x6a09e667f3bcc909);
    let (mut sat, mut unsat) = (0, 0);
    for k in 0..400 {
        let mut vars = Vec::new();
        let mut bits = 0;
        let nv = 1 + rng.below(4);
        for i in 0..nv {
            let w = if rng.chance(15) { 0 } else { 1 + rng.below(6) as u32 };
            if bits + w.max(1) > 12 {
                break;
            }
            bits += w.max(1);
            vars.push((format!("x{i}"), w));
        }
        let mut g = RGen { rng: &mut rng, vars: vars.clone() };
        let na = 1 + g.rng.below(4);
        let asserts: Vec<T> = (0..na).map(|_| g.assertion()).collect();
        let text = smt(&vars, &[], &asserts);
        if decide(k, &vars, bits, &asserts, &text) {
            sat += 1;
        } else {
            unsat += 1;
        }
    }
    eprintln!("{sat} sat, {unsat} unsat");
    assert!(sat > 80 && unsat > 80, "{sat} sat, {unsat} unsat");
}

/// Cases for the rules, each answer checked with z3 5.0.0 when written:
/// a Bool asserted and then reached by the cycle check, coefficients with
/// a negative signed digit above bit 0 (6, -2, -4) and 2^63, constants
/// ordered across the top bit, odd and even coefficients solved for, values
/// put in that come back to their own constant, shifts by constants with
/// bits 35 and 40 set, divisions by 1 and 2^63, constant high parts, low and
/// high bits of sums and products, sign extensions, joined extracts, bits
/// taken out of a bitwise term with a constant, a sum blasted as a shorter
/// sum plus one term (constants and coefficients that differ; the constant
/// written first, since (bvadd x y #x03) also leaves x + y as a term, with
/// constant 0, and that sum would be the one used), and the
/// Boolean rules; products of scaled terms ((3 x) y, and coefficients
/// whose product is 0 mod 2^w); and terms wider than 64 bits, which stay
/// bvneg, bvadd, bvsub and bvmul nodes rather than sums: the low bits of
/// such a negation, and each of the four rebuilt after values are put in.
/// The random formulas reach none of these (their terms are at most 64
/// bits, their products are by constants). A model from either mode, its
/// values asserted, must be satisfiable through the other mode.
#[test]
fn rules_cases() {
    for (what, body, want) in [
        ("a Bool asserted, then met by the cycle check", "(declare-fun b () Bool)(declare-fun x () (_ BitVec 4))(assert b)(assert (= x (ite b #x1 #x2)))(assert (bvult x #x1))", "unsat"),
        ("... and satisfiable", "(declare-fun b () Bool)(declare-fun x () (_ BitVec 4))(assert b)(assert (= x (ite b #x1 #x2)))(assert (bvult x #x2))", "sat"),
        ("not b asserted, then met by the cycle check", "(declare-fun b () Bool)(declare-fun x () (_ BitVec 4))(assert (not b))(assert (= x (ite b #x1 #x2)))(assert (= x #x1))", "unsat"),
        ("... and satisfiable", "(declare-fun b () Bool)(declare-fun x () (_ BitVec 4))(assert (not b))(assert (= x (ite b #x1 #x2)))(assert (= x #x2))", "sat"),
        ("6 x is even", "(declare-const x (_ BitVec 3))(declare-const y (_ BitVec 3))(assert (= y (bvmul x #b110)))(assert (= ((_ extract 0 0) y) #b1))", "unsat"),
        ("6 x put in for y", "(declare-const x (_ BitVec 2))(declare-const y (_ BitVec 3))(assert (= y (bvmul (concat #b1 x) #b110)))(assert (= x #b11))(assert (= y #b010))", "sat"),
        ("... and not another value", "(declare-const x (_ BitVec 2))(declare-const y (_ BitVec 3))(assert (= y (bvmul (concat #b1 x) #b110)))(assert (= x #b11))(assert (= y #b011))", "unsat"),
        ("-2 x - 4 y", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(declare-const z (_ BitVec 8))(assert (= z (bvsub (bvneg (bvadd x x)) (bvmul y #x04))))(assert (= x #x03))(assert (= y #x05))(assert (not (= z #xe6)))", "unsat"),
        ("2^63 against 2^63 - 1", "(declare-const x (_ BitVec 64))(assert (bvult x #x8000000000000000))(assert (bvult #x7fffffffffffffff x))", "unsat"),
        ("constants ordered with the top bit", "(assert (bvult #x8000000000000000 #x7fffffffffffffff))", "unsat"),
        ("... the other way", "(assert (bvult #x7fffffffffffffff #x8000000000000000))", "sat"),
        ("a coefficient of 2^63", "(declare-const x (_ BitVec 64))(declare-const y (_ BitVec 64))(assert (= (bvmul x #x8000000000000000) (bvadd y #x0000000000000001)))(assert (= ((_ extract 0 0) y) #b1))", "sat"),
        ("... makes y odd", "(declare-const x (_ BitVec 64))(declare-const y (_ BitVec 64))(assert (= (bvmul x #x8000000000000000) (bvadd y #x0000000000000001)))(assert (= ((_ extract 0 0) y) #b0))", "unsat"),
        ("3 x + y = 5 solved for x", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(assert (= (bvadd (bvmul x #x03) y) #x05))(assert (= y #x02))(assert (not (= x #x01)))", "unsat"),
        ("... and x = 1", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(assert (= (bvadd (bvmul x #x03) y) #x05))(assert (= y #x02))(assert (= x #x01))", "sat"),
        ("4 x = 6 has no x", "(declare-const x (_ BitVec 8))(assert (= (bvmul x #x04) #x06))", "unsat"),
        ("4 x = 8 fixes 6 bits of x", "(declare-const x (_ BitVec 8))(assert (= (bvmul x #x04) #x08))(assert (not (= ((_ extract 5 0) x) #b000010)))", "unsat"),
        ("... not the top 2", "(declare-const x (_ BitVec 8))(assert (= (bvmul x #x04) #x08))(assert (= ((_ extract 7 6) x) #b11))", "sat"),
        ("x = y + 1 and y = x + 1", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(assert (= x (bvadd y #x1)))(assert (= y (bvadd x #x1)))", "unsat"),
        ("x = y + 1 and y = x - 1", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(assert (= x (bvadd y #x1)))(assert (= y (bvsub x #x1)))", "sat"),
        ("x = x + 1", "(declare-const x (_ BitVec 4))(assert (= x (bvadd x #x1)))", "unsat"),
        ("x = 3 x", "(declare-const x (_ BitVec 4))(assert (= x (bvmul x #x3)))(assert (not (= x #x0)))(assert (not (= x #x8)))", "unsat"),
        ("... 8 too", "(declare-const x (_ BitVec 4))(assert (= x (bvmul x #x3)))(assert (= x #x8))", "sat"),
        ("x = ~x", "(declare-const x (_ BitVec 4))(assert (= x (bvnot x)))", "unsat"),
        ("a chain of three put in", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const z (_ BitVec 4))(assert (= z (bvadd y #x1)))(assert (= y (bvmul x #x3)))(assert (= x #x5))(assert (not (= z #x0)))", "unsat"),
        ("a shift by 2^40", "(declare-const x (_ BitVec 64))(assert (not (= (bvlshr x #x0000010000000000) #x0000000000000000)))", "unsat"),
        ("a shift by 2^35", "(declare-const x (_ BitVec 64))(assert (not (= (bvshl x #x0000000800000000) #x0000000000000000)))", "unsat"),
        ("an arithmetic shift by 2^35", "(declare-const x (_ BitVec 64))(assert (bvslt x #x0000000000000000))(assert (not (= (bvashr x #x0000000800000000) #xffffffffffffffff)))", "unsat"),
        ("a shift by 63", "(declare-const x (_ BitVec 64))(assert (not (= (bvlshr x #x000000000000003f) ((_ zero_extend 63) ((_ extract 63 63) x)))))", "unsat"),
        ("an arithmetic shift by 3", "(declare-const x (_ BitVec 8))(assert (not (= (bvashr x #x03) ((_ sign_extend 3) ((_ extract 7 3) x)))))", "unsat"),
        ("bvudiv by 2^63", "(declare-const x (_ BitVec 64))(assert (not (= (bvudiv x #x8000000000000000) ((_ zero_extend 63) ((_ extract 63 63) x)))))", "unsat"),
        ("bvurem by 2^63", "(declare-const x (_ BitVec 64))(assert (not (= (bvurem x #x8000000000000000) (concat #b0 ((_ extract 62 0) x)))))", "unsat"),
        ("bvudiv by 1 and bvurem by 1", "(declare-const x (_ BitVec 8))(assert (or (not (= (bvudiv x #x01) x)) (not (= (bvurem x #x01) #x00))))", "unsat"),
        ("constants divided", "(assert (not (and (= (bvudiv #xc8 #x07) #x1c) (= (bvurem #xc8 #x07) #x04))))", "unsat"),
        ("a constant high part decides", "(declare-const x (_ BitVec 4))(assert (bvult (concat #x1 x) (concat #x0 x)))", "unsat"),
        ("... unless the high parts are equal", "(declare-const x (_ BitVec 4))(assert (bvult (concat #x0 x) #x0f))(assert (= x #xf))", "unsat"),
        ("a common high part", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const z (_ BitVec 4))(assert (bvult (concat x y) (concat x z)))(assert (= y #x7))(assert (= z #x7))", "unsat"),
        ("x < 1 is x = 0", "(declare-const x (_ BitVec 8))(assert (bvult x #x01))(assert (not (= x #x00)))", "unsat"),
        ("the high nibble of 17 x", "(declare-const x (_ BitVec 8))(assert (not (= ((_ extract 7 4) (bvmul x #x11)) (bvadd ((_ extract 7 4) x) ((_ extract 3 0) x)))))", "unsat"),
        ("the low bits of a product", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(assert (not (= ((_ extract 3 0) (bvmul x y)) (bvmul ((_ extract 3 0) x) ((_ extract 3 0) y)))))", "unsat"),
        ("... not the high bits", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(assert (not (= ((_ extract 7 4) (bvmul x y)) (bvmul ((_ extract 7 4) x) ((_ extract 7 4) y)))))", "sat"),
        ("the middle of a sign extension", "(declare-const x (_ BitVec 4))(assert (not (= ((_ extract 7 2) ((_ sign_extend 4) x)) ((_ sign_extend 4) ((_ extract 3 2) x)))))", "unsat"),
        ("a sign extension of a sign extension", "(declare-const x (_ BitVec 3))(assert (not (= ((_ sign_extend 2) ((_ sign_extend 3) x)) ((_ sign_extend 5) x))))", "unsat"),
        ("adjacent extracts joined", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(assert (= (concat ((_ extract 7 4) x) ((_ extract 3 0) y)) x))(assert (not (= ((_ extract 3 0) x) ((_ extract 3 0) y))))", "unsat"),
        ("bitwise over a concat", "(declare-const x (_ BitVec 4))(assert (not (= (bvand (concat #x3 x) #x5f) (concat #x1 x))))", "unsat"),
        ("the middle of x xor a constant", "(declare-const x (_ BitVec 8))(assert (not (= ((_ extract 5 2) (bvxor x #x5a)) (bvxor ((_ extract 5 2) x) #x6))))", "unsat"),
        ("... is 0 when those bits are 6", "(declare-const x (_ BitVec 8))(assert (= ((_ extract 5 2) (bvxor x #x5a)) #x0))(assert (= ((_ extract 1 0) x) #b11))", "sat"),
        ("the middle of x or a constant", "(declare-const x (_ BitVec 8))(assert (not (= ((_ extract 5 2) (bvor x #x5a)) (bvor ((_ extract 5 2) x) #x6))))", "unsat"),
        ("... can be 14", "(declare-const x (_ BitVec 8))(assert (= ((_ extract 5 2) (bvor x #x5a)) #xe))(assert (= ((_ extract 7 6) x) #b10))", "sat"),
        ("a sum blasted from a shorter one: the constants differ", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(declare-const z (_ BitVec 8))(assert (bvult (bvadd #x03 x y) #x10))(assert (bvult z #x02))(assert (bvult #x12 (bvadd #x05 x y z)))", "unsat"),
        ("... and 18 is reached", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(declare-const z (_ BitVec 8))(assert (bvult (bvadd #x03 x y) #x10))(assert (bvult z #x02))(assert (bvult #x11 (bvadd #x05 x y z)))", "sat"),
        ("... the term added has coefficient 5", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(declare-const z (_ BitVec 8))(assert (bvult (bvadd #x03 x (bvmul y #x03)) #x10))(assert (bvult z #x02))(assert (bvult #x16 (bvadd #x05 x (bvmul y #x03) (bvmul z #x05))))", "unsat"),
        ("... and 22 is reached", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(declare-const z (_ BitVec 8))(assert (bvult (bvadd #x03 x (bvmul y #x03)) #x10))(assert (bvult z #x02))(assert (bvult #x15 (bvadd #x05 x (bvmul y #x03) (bvmul z #x05))))", "sat"),
        ("x and not x", "(declare-const x (_ BitVec 4))(assert (not (= (bvand x (bvnot x)) #x0)))", "unsat"),
        ("x or not x", "(declare-const x (_ BitVec 4))(assert (not (= (bvor x (bvnot x)) #xf)))", "unsat"),
        ("x xor all ones", "(declare-const x (_ BitVec 4))(assert (not (= (bvxor x #xf) (bvnot x))))", "unsat"),
        ("~x + x is all ones", "(declare-const x (_ BitVec 16))(assert (not (= (bvadd (bvnot x) x) #xffff)))", "unsat"),
        ("~x = c", "(declare-const x (_ BitVec 4))(assert (= (bvnot x) #x5))(assert (not (= x #xa)))", "unsat"),
        ("a Bool and its negation", "(declare-const p Bool)(declare-const q Bool)(assert (and p q (not p)))", "unsat"),
        ("ite of a negated condition", "(declare-const p Bool)(declare-const x (_ BitVec 4))(assert (= x (ite (not p) #x1 #x2)))(assert p)(assert (= x #x1))", "unsat"),
        ("a Bool ite with a constant arm", "(declare-const p Bool)(declare-const q Bool)(assert (ite p true q))(assert (not p))(assert (not q))", "unsat"),
        ("signed constants", "(assert (not (and (bvslt #x80 #x7f) (bvslt #xff #x00) (not (bvslt #x00 #xff)))))", "unsat"),
        ("a 72-bit sum is not folded", "(declare-const x (_ BitVec 72))(assert (not (= (bvsub (bvadd x #x000000000000000001) x) #x000000000000000001)))", "unsat"),
        ("(3 x) y is 3 (x y)", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(assert (not (= (bvmul (bvmul x #x03) y) (bvmul #x03 (bvmul x y)))))", "unsat"),
        ("y (3 x) is 3 (x y)", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(assert (not (= (bvmul y (bvmul x #x03)) (bvmul #x03 (bvmul x y)))))", "unsat"),
        ("(3 x)(5 y) at x = 2, y = 7", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(declare-const z (_ BitVec 8))(assert (= z (bvmul (bvmul x #x03) (bvmul y #x05))))(assert (= x #x02))(assert (= y #x07))(assert (= z #xd2))", "sat"),
        ("(12 x)(12 y) is 0 at 4 bits", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(assert (not (= (bvmul (bvmul x #xc) (bvmul y #xc)) #x0)))", "unsat"),
        ("(12 x)(6 y) at x = y = 1", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(assert (= x #x1))(assert (= y #x1))(assert (= (bvmul (bvmul x #xc) (bvmul y #x6)) #x8))", "sat"),
        ("the low byte of -x at 72 bits", "(declare-const x (_ BitVec 72))(assert (= ((_ extract 7 0) (bvneg x)) #x01))(assert (= ((_ extract 7 0) x) #x01))", "unsat"),
        ("... is 1 when x ends in ff", "(declare-const x (_ BitVec 72))(assert (= ((_ extract 7 0) (bvneg x)) #x01))(assert (= ((_ extract 7 0) x) #xff))(assert (= ((_ extract 71 8) x) #x0000000000000000))", "sat"),
        ("ite p q true is (not p) or q", "(declare-fun p () Bool)(declare-fun q () Bool)(assert (ite p q true))(assert p)(assert (not q))", "unsat"),
        ("... true when p is false", "(declare-fun p () Bool)(declare-fun q () Bool)(assert (ite p q true))(assert (not q))", "sat"),
        ("ite p q false is p and q", "(declare-fun p () Bool)(declare-fun q () Bool)(assert (ite p q false))(assert (not p))", "unsat"),
        ("ite p false q is (not p) and q", "(declare-fun p () Bool)(declare-fun q () Bool)(assert (ite p false q))(assert p)", "unsat"),
        ("... and q when p is false", "(declare-fun p () Bool)(declare-fun q () Bool)(assert (ite p false q))(assert q)", "sat"),
        ("72-bit y - x after both are put in", "(declare-const x (_ BitVec 72))(declare-const y (_ BitVec 72))(assert (= x #x000000000000000005))(assert (= y #x000000000000000007))(assert (not (= (bvsub y x) #x000000000000000002)))", "unsat"),
        ("... is 2", "(declare-const x (_ BitVec 72))(declare-const y (_ BitVec 72))(assert (= x #x000000000000000005))(assert (= y #x000000000000000007))(assert (= (bvsub y x) #x000000000000000002))", "sat"),
        ("72-bit y - x = 2 after x is put in", "(declare-const x (_ BitVec 72))(declare-const y (_ BitVec 72))(assert (= x #x000000000000000005))(assert (= (bvsub y x) #x000000000000000002))(assert (not (= y #x000000000000000007)))", "unsat"),
        ("72-bit -x after x is put in", "(declare-const x (_ BitVec 72))(assert (= x #x000000000000000005))(assert (not (= (bvneg x) #xfffffffffffffffffb)))", "unsat"),
        ("72-bit x + y after both are put in", "(declare-const x (_ BitVec 72))(declare-const y (_ BitVec 72))(assert (= x #x000000000000000005))(assert (= y #x000000000000000007))(assert (not (= (bvadd x y) #x00000000000000000c)))", "unsat"),
        ("an extract into an ite with a constant arm", "(declare-const p Bool)(declare-const x (_ BitVec 8))(assert (not (= ((_ extract 3 0) (ite p #xa5 x)) (ite p #x5 ((_ extract 3 0) x)))))", "unsat"),
        ("... and its value when p is false", "(declare-const p Bool)(declare-const x (_ BitVec 8))(assert (= ((_ extract 7 4) (ite p #xa5 x)) #x3))(assert (= x #x3c))", "sat"),
        ("72-bit x y after both are put in", "(declare-const x (_ BitVec 72))(declare-const y (_ BitVec 72))(assert (= x #x000000000000000005))(assert (= y #x000000000000000007))(assert (not (= (bvmul x y) #x000000000000000023)))", "unsat"),
        ("x = -x + y + x + 1, a value inside its own sum as written", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(assert (= x (bvadd (bvneg x) y x #x1)))(assert (= y #x3))(assert (not (= x #x4)))", "unsat"),
        ("... and x = 4", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(assert (= x (bvadd (bvneg x) y x #x1)))(assert (= y #x3))(assert (= x #x4))", "sat"),
        ("... with y left free", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(assert (= x (bvadd (bvneg x) y x #x1)))(assert (bvult x y))", "sat"),
        ("15 x + 3 = 78 only at x = 5", "(declare-const x (_ BitVec 8))(assert (bvult (bvadd (bvmul x #x0f) #x03) #x4f))(assert (bvult #x4d (bvadd (bvmul x #x0f) #x03)))(assert (not (= x #x05)))", "unsat"),
        ("... and there", "(declare-const x (_ BitVec 8))(assert (bvult (bvadd (bvmul x #x0f) #x03) #x4f))(assert (bvult #x4d (bvadd (bvmul x #x0f) #x03)))", "sat"),
        ("-7 x = 35 only at x = -5", "(declare-const x (_ BitVec 8))(assert (bvult (bvmul x #xf9) #x24))(assert (bvult #x22 (bvmul x #xf9)))(assert (not (= x #xfb)))", "unsat"),
        ("... and there", "(declare-const x (_ BitVec 8))(assert (bvult (bvmul x #xf9) #x24))(assert (bvult #x22 (bvmul x #xf9)))", "sat"),
        ("y - 7 x + 2 z, negative rows after a positive one", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(declare-const z (_ BitVec 8))(assert (bvult (bvadd (bvsub y (bvmul x #x07)) (bvmul z #x02)) #x02))(assert (bvult #x7f x))(assert (bvult y #x10))(assert (bvult z #x08))", "sat"),
        ("... odd when y is odd", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(declare-const z (_ BitVec 8))(assert (= (bvadd (bvsub y (bvmul x #x07)) (bvmul z #x02)) #x00))(assert (= ((_ extract 0 0) y) #b1))(assert (= ((_ extract 0 0) x) #b0))", "unsat"),
        ("sums with the same pairs in other orders", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(declare-const z (_ BitVec 8))(assert (bvult (bvadd x (bvmul y #x03) z #x01) #x03))(assert (bvult #x06 (bvadd z x (bvmul y #x03) #x05)))", "unsat"),
        ("... and a value they both allow", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(declare-const z (_ BitVec 8))(assert (bvult (bvadd x (bvmul y #x03) z #x01) #x03))(assert (bvult #x03 (bvadd z x (bvmul y #x03) #x05)))", "sat"),
        ("a sum of another's pairs and one more", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(declare-const z (_ BitVec 8))(assert (bvult (bvadd x y #x01) #x01))(assert (bvult z #x02))(assert (bvult #x05 (bvadd x y z #x07)))", "sat"),
        ("... not above 7", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(declare-const z (_ BitVec 8))(assert (bvult (bvadd x y #x01) #x01))(assert (bvult z #x02))(assert (bvult #x07 (bvadd x y z #x07)))", "unsat"),
        ("a sum of two sums", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(declare-const z (_ BitVec 8))(declare-const w (_ BitVec 8))(define-fun s1 () (_ BitVec 8) (bvadd x y))(define-fun s2 () (_ BitVec 8) (bvadd z w))(assert (bvult s1 #x02))(assert (bvult s2 #x02))(assert (bvult #x03 (bvadd s1 s2 #x01)))", "unsat"),
        ("... and 3", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(declare-const z (_ BitVec 8))(declare-const w (_ BitVec 8))(define-fun s1 () (_ BitVec 8) (bvadd x y))(define-fun s2 () (_ BitVec 8) (bvadd z w))(assert (bvult s1 #x02))(assert (bvult s2 #x02))(assert (bvult #x02 (bvadd s1 s2 #x01)))", "sat"),
        ("two Horner forms equal, a = c + 3", "(declare-const a (_ BitVec 8))(declare-const b (_ BitVec 8))(declare-const c (_ BitVec 8))(declare-const d (_ BitVec 8))(assert (= (bvadd (bvmul ((_ zero_extend 8) a) #x0071) ((_ zero_extend 8) b)) (bvadd (bvmul ((_ zero_extend 8) c) #x0071) ((_ zero_extend 8) d))))(assert (= a (bvadd c #x03)))", "unsat"),
        ("... a = c + 2", "(declare-const a (_ BitVec 8))(declare-const b (_ BitVec 8))(declare-const c (_ BitVec 8))(declare-const d (_ BitVec 8))(assert (= (bvadd (bvmul ((_ zero_extend 8) a) #x0071) ((_ zero_extend 8) b)) (bvadd (bvmul ((_ zero_extend 8) c) #x0071) ((_ zero_extend 8) d))))(assert (= a (bvadd c #x02)))", "sat"),
        ("one Horner form against two, a and e above c and d < 224", "(declare-const a (_ BitVec 8))(declare-const b (_ BitVec 8))(declare-const c (_ BitVec 8))(declare-const d (_ BitVec 8))(declare-const e (_ BitVec 8))(declare-const f (_ BitVec 8))(assert (= (bvadd (bvmul ((_ zero_extend 8) a) #x0071) ((_ zero_extend 8) b)) (bvadd (bvmul ((_ zero_extend 8) c) #x0071) ((_ zero_extend 8) d))))(assert (= (bvadd (bvmul ((_ zero_extend 8) e) #x0071) ((_ zero_extend 8) f)) (bvadd (bvmul ((_ zero_extend 8) c) #x0071) ((_ zero_extend 8) d))))(assert (bvult c a))(assert (bvult c e))(assert (not (= a e)))(assert (bvult d #xe0))", "unsat"),
        ("... two of them differing", "(declare-const a (_ BitVec 8))(declare-const b (_ BitVec 8))(declare-const c (_ BitVec 8))(declare-const d (_ BitVec 8))(declare-const e (_ BitVec 8))(declare-const f (_ BitVec 8))(assert (= (bvadd (bvmul ((_ zero_extend 8) a) #x0071) ((_ zero_extend 8) b)) (bvadd (bvmul ((_ zero_extend 8) c) #x0071) ((_ zero_extend 8) d))))(assert (= (bvadd (bvmul ((_ zero_extend 8) e) #x0071) ((_ zero_extend 8) f)) (bvadd (bvmul ((_ zero_extend 8) c) #x0071) ((_ zero_extend 8) d))))(assert (not (= a c)))(assert (not (= e c)))", "sat"),
        ("x - (y + z) < 34, the sum given the value 8", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(declare-const z (_ BitVec 8))(assert (= y #x03))(assert (= z #x05))(assert (bvult (bvsub x (bvadd y z)) #x22))(assert (bvult x #x08))", "unsat"),
        ("... and x = 8 or 9", "(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(declare-const z (_ BitVec 8))(assert (= y #x03))(assert (= z #x05))(assert (bvult (bvsub x (bvadd y z)) #x22))(assert (bvult x #x0a))", "sat"),
        ("y + 3 z + x < 34, y given a sum and z the value 5", "(declare-const a (_ BitVec 8))(declare-const b (_ BitVec 8))(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(declare-const z (_ BitVec 8))(assert (= y (bvadd a b)))(assert (= z #x05))(assert (bvult (bvadd y (bvmul z #x03) x) #x22))(assert (bvult #x12 (bvadd a b x)))(assert (bvult (bvadd a b x) #x1d))", "unsat"),
        ("... and a + b + x = 18", "(declare-const a (_ BitVec 8))(declare-const b (_ BitVec 8))(declare-const x (_ BitVec 8))(declare-const y (_ BitVec 8))(declare-const z (_ BitVec 8))(assert (= y (bvadd a b)))(assert (= z #x05))(assert (bvult (bvadd y (bvmul z #x03) x) #x22))(assert (bvult #x11 (bvadd a b x)))(assert (bvult (bvadd a b x) #x1d))", "sat"),
        ("y - z < 34, y given a sum and z the value 5", "(declare-const a (_ BitVec 8))(declare-const b (_ BitVec 8))(declare-const y (_ BitVec 8))(declare-const z (_ BitVec 8))(assert (= y (bvadd a b)))(assert (= z #x05))(assert (bvult (bvsub y z) #x22))(assert (bvult (bvadd a b) #x05))", "unsat"),
        ("... and a + b = 5", "(declare-const a (_ BitVec 8))(declare-const b (_ BitVec 8))(declare-const y (_ BitVec 8))(declare-const z (_ BitVec 8))(assert (= y (bvadd a b)))(assert (= z #x05))(assert (bvult (bvsub y z) #x22))(assert (bvult (bvadd a b) #x06))", "sat"),
        ("s = x + a + b + c from n = s - x, n by its form s - x: a cycle, broken", "(declare-const x (_ BitVec 8))(declare-const a (_ BitVec 8))(declare-const b (_ BitVec 8))(declare-const c (_ BitVec 8))(assert (bvult (bvadd x c a b) #x04))(assert (bvult #x07 (bvsub (bvadd x c a b) x)))(assert (bvult (bvsub (bvadd x c a b) x) #x10))(assert (bvult x #x02))", "unsat"),
        ("... and s = 8 or 9", "(declare-const x (_ BitVec 8))(declare-const a (_ BitVec 8))(declare-const b (_ BitVec 8))(declare-const c (_ BitVec 8))(assert (bvult (bvadd x c a b) #x0a))(assert (bvult #x07 (bvsub (bvadd x c a b) x)))(assert (bvult (bvsub (bvadd x c a b) x) #x10))(assert (bvult x #x02))", "sat"),
    ] {
        check_case(what, body, want);
    }
}

/// One hand-written case through the three modes: each answer must be
/// `want`, and a model from the rules or -forms, its values asserted, must
/// be satisfiable through -raw, and one from -raw through the rules.
fn check_case(what: &str, body: &str, want: &str) {
    let text = format!("(set-logic QF_BV)\n{body}\n(check-sat)\n");
    let [rules, raw, forms] = run(&text);
    for (o, check_raw) in [(&rules, true), (&raw, false), (&forms, true)] {
        match o {
            Outcome::Sat(vals) => {
                assert_eq!(want, "sat", "{what}: sat\n{text}");
                let mut fixed = format!("(set-logic QF_BV)\n{body}\n");
                for (name, w, v) in vals {
                    if *w == 0 {
                        fixed += &format!("(assert (= {name} {}))", if v & 1 == 1 { "true" } else { "false" });
                    } else {
                        fixed += &format!("(assert (= {name} #b{:0width$b}))", v, width = *w as usize);
                    }
                }
                fixed += "\n(check-sat)\n";
                assert!(
                    matches!(run_mode(&fixed, if check_raw { "-raw" } else { "" }), Outcome::Sat(_)),
                    "{what}: the model {vals:?} does not satisfy the problem\n{text}"
                );
            }
            Outcome::Unsat => assert_eq!(want, "unsat", "{what}: unsat\n{text}"),
            Outcome::Refused(c) => panic!("{what}: refused with exit {c}\n{text}"),
        }
    }
}

/// A product by a constant is blasted as a sum of signed digits (+-2^j, no
/// two next to each other), so a coefficient such as 2^63 - 1, 3, 7, 0xf0,
/// -1 or -3 costs one adder at most: the CNF for x c < x at 64 bits must be
/// no larger than twice the one `-raw` makes for x + y < x (a plain ripple
/// adder; with the rules x + y is a sum of coefficients 1 and 1, which goes
/// through the same digits and so cannot be the yardstick). Answers alone
/// cannot check the digits: any sign chosen for an odd remainder gives the
/// same sum mod 2^64, only with up to 64 digits (about 30 times the
/// clauses here).
#[test]
fn products_by_sparse_constants_stay_small() {
    let clauses = |assertion: &str, raw: bool| -> usize {
        let dir = pinned::scratch("bvblast_size");
        let (p, f) = (dir.join("p.smt2"), dir.join("f.cnf"));
        let text = format!("(set-logic QF_BV)(declare-const x (_ BitVec 64))(declare-const y (_ BitVec 64))(assert {assertion})(check-sat)\n");
        std::fs::write(&p, text).unwrap();
        let mut cmd = Command::new(blaster());
        if raw {
            cmd.arg("-raw");
        }
        let r = cmd.arg(&p).arg(&f).output().unwrap();
        assert_eq!(r.status.code(), Some(0), "bvblast refused {assertion}");
        let cnf = std::fs::read_to_string(&f).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let h: Vec<&str> = cnf.lines().next().unwrap_or("").split_whitespace().collect();
        assert!(h.len() == 4 && h[0] == "p" && h[1] == "cnf", "no CNF header for {assertion}");
        h[3].parse().unwrap()
    };
    let one_sum = clauses("(bvult (bvadd x y) x)", true);
    for c in ["7fffffffffffffff", "0000000000000003", "0000000000000007", "00000000000000f0", "ffffffffffffffff", "fffffffffffffffd"] {
        let n = clauses(&format!("(bvult (bvmul x #x{c}) x)"), false);
        assert!(n <= 2 * one_sum, "x * #x{c}: {n} clauses, one sum {one_sum}");
    }
}

/// An extract is pushed into an ite or a bitwise term only when an arm or
/// an operand is a constant, and never into a sum: pushed into every such
/// term, each bit range taken of a shared tree made a copy of the tree. The
/// CNF does not show the copies (their gates are the same gates, made once)
/// but the term graph does: picorv32_mutCY of SMT-COMP 2026 took 5.7 GB and
/// 15 s against 115 MB and 0.35 s. Counted in the `-smt` output, one
/// define-fun per term, 56 more 8-bit windows of an 8-leaf tree may add a
/// few terms each (an extract, an equality; 3.1 when written), not a copy of
/// the tree (17.1 when pushed into every ite or every bitwise term). And in
/// a ring x0 = x1 + 1, ..., x7 = x0 + 1 the values come back to their own
/// constant: one value must be taken away and the other seven put in, which
/// leaves no 64-bit term (taking every value away kept 2,033 variables). In
/// x = y + (x and z) the value y + (x and z) would come back to x, so y is
/// solved for instead (y = x - (x and z)), which leaves nothing either (636
/// variables when x was given the value and it was then taken away).
#[test]
fn shared_trees_and_rings_stay_small() {
    let blast = |text: &str, smt: bool| -> String {
        let dir = pinned::scratch("bvblast_terms");
        let (p, f) = (dir.join("p.smt2"), dir.join("f.cnf"));
        std::fs::write(&p, text).unwrap();
        let mut cmd = Command::new(blaster());
        if smt {
            cmd.arg("-smt");
        }
        let r = cmd.arg(&p).arg(&f).output().unwrap();
        assert_eq!(r.status.code(), Some(0), "bvblast refused\n{text}");
        let out = if smt { String::from_utf8_lossy(&r.stdout).to_string() } else { std::fs::read_to_string(&f).unwrap() };
        let _ = std::fs::remove_dir_all(&dir);
        out
    };
    let decls = || {
        let mut d = String::from("(set-logic QF_BV)(declare-const y (_ BitVec 64))");
        for i in 0..8 {
            d += &format!("(declare-const x{i} (_ BitVec 64))");
        }
        for i in 0..7 {
            d += &format!("(declare-const c{i} Bool)");
        }
        d
    };
    for kind in ["ite", "bitwise", "sum"] {
        let mut terms = Vec::new();
        for windows in [1, 57] {
            let mut tree: Vec<String> = (0..8).map(|i| format!("x{i}")).collect();
            let mut k = 0;
            while tree.len() > 1 {
                let mut up = Vec::new();
                for pair in tree.chunks(2) {
                    let (a, b) = (&pair[0], &pair[1]);
                    up.push(match kind {
                        "ite" => format!("(ite c{k} {a} {b})"),
                        "bitwise" => format!("({} {a} {b})", ["bvxor", "bvand", "bvor"][k % 3]),
                        _ => format!("(bvadd {a} {b})"),
                    });
                    k += 1;
                }
                tree = up;
            }
            let mut text = decls();
            text += &format!("(define-fun m () (_ BitVec 64) {})(assert (bvult m y))(assert (or false", tree[0]);
            for i in 0..windows {
                text += &format!(" (= ((_ extract {} {i}) m) #x5a)", i + 7);
            }
            text += "))(check-sat)\n";
            terms.push(blast(&text, true).matches("(define-fun t").count());
        }
        assert!(terms[1] <= terms[0] + 4 * 56, "{kind}: {} terms for 1 window, {} for 57", terms[0], terms[1]);
    }
    let mut ring = decls();
    for i in 0..8 {
        ring += &format!("(assert (= x{i} (bvadd x{} #x0000000000000001)))", (i + 1) % 8);
    }
    ring += "(check-sat)\n";
    let around = decls() + "(assert (= x0 (bvadd x1 (bvand x0 x2))))(check-sat)\n";
    for (what, text) in [("the ring", ring), ("x = y + (x and z)", around)] {
        let cnf = blast(&text, false);
        let h: Vec<&str> = cnf.lines().next().unwrap_or("").split_whitespace().collect();
        assert!(h.len() == 4 && h[0] == "p" && h[1] == "cnf", "no CNF header for {what}");
        let vars: usize = h[2].parse().unwrap();
        assert!(vars < 64, "{what} kept {vars} variables");
    }
}

/// A sum with another sum's terms and one more is blasted as that sum plus
/// the one term. Partial sums each used on their own, the chain growing at
/// the front (so, in increasing order of term, they share no first adders):
/// x38 + x39, x37 + x38 + x39, ..., x0 + ... + x39, each compared with y.
/// With the rules the CNF must be no larger than twice the one `-raw` makes
/// from the nested bvadds as written (the same size when written; 12.8
/// times when each sum was blasted in full).
#[test]
fn partial_sums_share_their_adders() {
    let mut text = String::from("(set-logic QF_BV)(declare-const y (_ BitVec 32))");
    for i in 0..40 {
        text += &format!("(declare-const x{i} (_ BitVec 32))");
    }
    let mut t = String::from("x39");
    for k in (0..39).rev() {
        t = format!("(bvadd x{k} {t})");
        text += &format!("(define-fun s{k} () (_ BitVec 32) {t})(assert (bvult s{k} y))");
    }
    text += "(check-sat)\n";
    let clauses = |raw: bool| -> usize {
        let dir = pinned::scratch("bvblast_chain");
        let (p, f) = (dir.join("p.smt2"), dir.join("f.cnf"));
        std::fs::write(&p, &text).unwrap();
        let mut cmd = Command::new(blaster());
        if raw {
            cmd.arg("-raw");
        }
        let r = cmd.arg(&p).arg(&f).output().unwrap();
        assert_eq!(r.status.code(), Some(0), "bvblast refused the chain");
        let cnf = std::fs::read_to_string(&f).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let h: Vec<&str> = cnf.lines().next().unwrap_or("").split_whitespace().collect();
        assert!(h.len() == 4 && h[0] == "p" && h[1] == "cnf", "no CNF header for the chain");
        h[3].parse().unwrap()
    };
    let (raw, rules) = (clauses(true), clauses(false));
    assert!(rules <= 2 * raw, "the chain: {rules} clauses with the rules, {raw} without");
    // the same partial sums each written out in full: the longest is made
    // first, so each is blasted from a newer sum one term shorter
    let mut text = String::from("(set-logic QF_BV)(declare-const y (_ BitVec 32))");
    for i in 0..40 {
        text += &format!("(declare-const x{i} (_ BitVec 32))");
    }
    for k in 0..39 {
        let terms: Vec<String> = (k..40).map(|i| format!("x{i}")).collect();
        text += &format!("(assert (bvult (bvadd {}) y))", terms.join(" "));
    }
    text += "(check-sat)\n";
    let (raw, rules) = (cnf_clauses(&text, "-raw"), cnf_clauses(&text, ""));
    assert!(4 * rules <= raw, "the sums written in full: {rules} clauses with the rules, {raw} without");
}

// The clauses of text's CNF, with the rules (flag ""), without (-raw) or
// with every form used (-forms).
fn cnf_clauses(text: &str, flag: &str) -> usize {
    let dir = pinned::scratch("bvblast_forms");
    let (p, f) = (dir.join("p.smt2"), dir.join("f.cnf"));
    std::fs::write(&p, text).unwrap();
    let mut cmd = Command::new(blaster());
    if !flag.is_empty() {
        cmd.arg(flag);
    }
    let r = cmd.arg(&p).arg(&f).output().unwrap();
    assert_eq!(r.status.code(), Some(0), "bvblast refused\n{text}");
    let cnf = std::fs::read_to_string(&f).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let h: Vec<&str> = cnf.lines().next().unwrap_or("").split_whitespace().collect();
    assert!(h.len() == 4 && h[0] == "p" && h[1] == "cnf", "no CNF header\n{text}");
    h[3].parse().unwrap()
}

// h = 113 h + byte over bytes lo..hi, at 32 bits (Sage2's hash).
fn horner(lo: usize, hi: usize) -> String {
    let mut t = format!("((_ zero_extend 24) b{lo})");
    for i in lo + 1..hi {
        t = format!("(bvadd (bvmul {t} (_ bv113 32)) ((_ zero_extend 24) b{i}))");
    }
    t
}

#[test]
fn sums_keep_the_sharing_they_were_written_with() {
    // Sums written as Horner forms or as sums of shared sums, whose flat
    // forms cost more than they do as written: with the rules the CNF is
    // no larger than without (before the forms were kept, about 1.5 to 2
    // times larger).
    let bytes = |n: usize| -> String { (0..n).map(|i| format!("(declare-const b{i} (_ BitVec 8))")).collect() };
    let one = format!("(set-logic QF_BV){}(assert (= {} {}))(check-sat)\n", bytes(38), horner(0, 8), horner(8, 38));
    let two = format!(
        "(set-logic QF_BV){}(define-fun c () (_ BitVec 32) {})(assert (not (= {} c)))(assert (not (= {} c)))(check-sat)\n",
        bytes(38),
        horner(0, 5),
        horner(5, 35),
        horner(35, 38)
    );
    // a byte given a value: the sums are made again, and their forms too
    let given = format!(
        "(set-logic QF_BV){}(declare-const y (_ BitVec 8))(assert (= {} {}))(assert (= b3 (bvadd y #x01)))(check-sat)\n",
        bytes(38),
        horner(0, 8),
        horner(8, 38)
    );
    // one long form against two short ones (Sage2/bench_11124): a search
    // from the equalities as made alone keeps both flat
    let long = format!(
        "(set-logic QF_BV){}(define-fun l () (_ BitVec 32) {})(assert (not (= {} l)))(assert (not (= l {})))(check-sat)\n",
        bytes(48),
        horner(0, 40),
        horner(40, 43),
        horner(43, 48)
    );
    let mut cases = vec![
        ("two Horner forms equal", one),
        ("two Horner forms against a third", two),
        ("two Horner forms equal, a byte given a value", given),
        ("a long Horner form against two short ones", long),
    ];
    for spear in [false, true] {
        let mut text = String::from("(set-logic QF_BV)(declare-const y (_ BitVec 32))");
        let mut cur: Vec<String> = (0..16).map(|i| format!("x{i}")).collect();
        for x in &cur {
            text += &format!("(declare-const {x} (_ BitVec 32))");
        }
        let mut k = 0;
        while cur.len() > 1 {
            let mut next = Vec::new();
            for p in cur.chunks(2) {
                let name = format!("s{k}");
                k += 1;
                if spear {
                    text += &format!("(declare-const {name} (_ BitVec 32))(assert (= {name} (bvadd {} {})))", p[0], p[1]);
                } else {
                    text += &format!("(define-fun {name} () (_ BitVec 32) (bvadd {} {}))", p[0], p[1]);
                }
                text += &format!("(assert (bvult {name} y))");
                next.push(name);
            }
            cur = next;
        }
        text += "(check-sat)\n";
        cases.push((if spear { "a tree of sums, each a declared constant" } else { "a tree of sums" }, text));
    }
    for (what, text) in &cases {
        let (raw, rules) = (cnf_clauses(text, "-raw"), cnf_clauses(text, ""));
        assert!(rules <= raw, "{what}: {rules} clauses with the rules, {raw} without");
    }
    // Sums with the same pairs written in other orders and with other
    // constants are blasted as one sum and an adder each.
    let sums = |count: usize| -> String {
        let mut text = String::from("(set-logic QF_BV)(declare-const y (_ BitVec 32))");
        for i in 0..12 {
            text += &format!("(declare-const x{i} (_ BitVec 32))");
        }
        for j in 0..count {
            let order: Vec<usize> = (0..12).map(|i| (i * 5 + j * 7) % 12).collect();
            let mut t = format!("(bvmul x{} (_ bv{} 32))", order[0], 2 * order[0] + 3);
            for &i in &order[1..] {
                t = format!("(bvadd {t} (bvmul x{i} (_ bv{} 32)))", 2 * i + 3);
            }
            text += &format!("(assert (bvult (bvadd {t} (_ bv{} 32)) y))", 7 * j + 1);
        }
        text + "(check-sat)\n"
    };
    let (one, six, six_raw) = (cnf_clauses(&sums(1), ""), cnf_clauses(&sums(6), ""), cnf_clauses(&sums(6), "-raw"));
    assert!(2 * six <= 3 * one, "6 sums with the same pairs: {six} clauses, one {one} (raw: {six_raw})");
    // (x + y) + (x + z) costs less flat (2 x + y + z) than as written:
    // the rules blast it flat, -forms as written, so -forms is not the
    // default under another name (the tests' runs with -forms check the
    // forms' values).
    let text = "(set-logic QF_BV)(declare-const x (_ BitVec 32))(declare-const y (_ BitVec 32))(declare-const z (_ BitVec 32))(declare-const w (_ BitVec 32))(assert (bvult (bvadd (bvadd x y) (bvadd x z)) w))(check-sat)\n";
    let (rules, forms) = (cnf_clauses(text, ""), cnf_clauses(text, "-forms"));
    assert!(rules < forms, "(x + y) + (x + z): {rules} clauses with the rules, {forms} with -forms");
    // A running sum and a term nothing asserts, s3 - t (in the shape of
    // sage/app12/bench_5585): the search that offers newer sums finds ways
    // that come back to their own sum, and once the cycle is broken it
    // costs more than it seemed to (148 half cells before, 412 after,
    // against 197 for the others), so it must be priced again. The term
    // nobody needs leaves the CNF as it was (priced before breaking: 3,264
    // clauses against 1,550).
    let chain = |unused: bool| -> String {
        let mut text = String::from("(set-logic QF_BV)(declare-const t (_ BitVec 32))");
        for k in 1..4 {
            text += &format!("(declare-const a{k} (_ BitVec 16))(declare-const b{k} (_ BitVec 16))");
        }
        text += "(define-fun s0 () (_ BitVec 32) (bvadd t (_ bv4 32)))";
        for k in 1..4 {
            let mut e = format!(
                "(bvadd s{} (_ bv{} 32) ((_ zero_extend 16) a{k}) ((_ zero_extend 16) b{k}))",
                k - 1,
                50 + 3 * k
            );
            if k < 3 {
                e = format!("(bvadd {e} (_ bv4 32))");
            }
            text += &format!("(define-fun s{k} () (_ BitVec 32) {e})");
        }
        if unused {
            text += "(define-fun d () (_ BitVec 32) (bvsub s3 t))";
        }
        text + "(assert (= s3 (_ bv11151 32)))(assert (not (= s0 (_ bv4294967295 32))))(check-sat)\n"
    };
    let (with, without) = (cnf_clauses(&chain(true), ""), cnf_clauses(&chain(false), ""));
    assert!(with <= without, "a running sum: {with} clauses with s3 - t made, {without} without");
}

// Pointer arithmetic in the shape of Sage2's: running sums of zero-extended
// bytes and words with constants, negations, Horner steps and differences
// that cancel, each a define-fun, then comparisons of them.
fn pointer_sums(seed: u64) -> String {
    const CONSTS: [u64; 7] = [4, 46, 3200, 4294967294, 4294967292, 1, 113];
    const MULS: [u64; 4] = [113, 111, 110, 99];
    let mut r = Rng(seed * 2654435761 + 1);
    let mut out = String::from("(set-logic QF_BV)");
    let mut pool: Vec<String> = Vec::new();
    for i in 0..6 {
        out += &format!("(declare-const b{i} (_ BitVec 8))");
        pool.push(format!("((_ zero_extend 24) b{i})"));
    }
    for i in 0..4 {
        out += &format!("(declare-const w{i} (_ BitVec 16))");
        pool.push(format!("((_ zero_extend 16) w{i})"));
    }
    // a recent term 7 times in 10
    fn any(r: &mut Rng, pool: &[String]) -> String {
        if r.below(100) < 70 {
            pool[pool.len() - 1 - r.below(pool.len().min(8) as u64) as usize].clone()
        } else {
            r.pick(pool).clone()
        }
    }
    for k in 0..60 {
        let c = r.below(100);
        let a = any(&mut r, &pool);
        let t = if c < 30 {
            let b = any(&mut r, &pool);
            format!("(bvadd {a} {b})")
        } else if c < 50 {
            format!("(bvadd {a} (_ bv{} 32))", r.pick(&CONSTS))
        } else if c < 65 {
            format!("(bvmul (_ bv4294967295 32) {a})")
        } else if c < 80 {
            let m = *r.pick(&MULS);
            let b = any(&mut r, &pool);
            format!("(bvadd (bvmul {a} (_ bv{m} 32)) {b})")
        } else {
            let b = any(&mut r, &pool);
            format!("(bvsub {a} {b})")
        };
        out += &format!("(define-fun t{k} () (_ BitVec 32) {t})");
        pool.push(format!("t{k}"));
    }
    for _ in 0..8 {
        let a = any(&mut r, &pool);
        let b = if r.below(2) == 0 { any(&mut r, &pool) } else { format!("(_ bv{} 32)", r.below(4096)) };
        let op = *r.pick(&["bvult", "bvuge", "=", "distinct"]);
        out += &format!("(assert ({op} {a} {b}))");
    }
    if r.below(2) == 0 {
        let (i, j) = (r.below(6), r.below(6));
        out += &format!("(assert (= b{i} (bvadd b{j} #x01)))");
    }
    out + "(check-sat)\n"
}

#[test]
fn pointer_sums_keep_their_size() {
    // Which way each sum is blasted is chosen by a cost model, and a break
    // in it keeps every answer right while the CNF grows. These are the
    // clauses the rules made for 12 such problems when this test was
    // written; a change that makes one larger has to mean it and lower the
    // number here. (Three are decided by the rules: 2 clauses. Number 9
    // was 12,982 before sums were blasted from newer sums; that change saves
    // 421,903 - 32,878 clauses in partial_sums_share_their_adders.)
    let pinned = [2, 22861, 18893, 9574, 31123, 2, 6610, 39885, 18078, 13133, 2, 15903];
    for (seed, &most) in pinned.iter().enumerate() {
        let text = pointer_sums(seed as u64);
        let n = cnf_clauses(&text, "");
        assert!(n <= most, "pointer sums {seed}: {n} clauses, at most {most} before\n{text}");
    }
}

/// Products and shifts as factors: with the rules, a product of two terms
/// that are not constants, or a bvshl by a term that is not a constant, gets
/// a key (its coefficient and the multisets of its factors and of its shift
/// amounts: x << s is x times 2^s mod 2^w, which is 0 for s >= w), and the
/// first term made with a key stands for every later one. Each answer
/// checked with z3 5.0.0 when written: groupings and orders of one product
/// ((s t) << u against s (t << u) and t (s << u), x (y z) against z (x y),
/// an n-ary bvmul, shifts swapped, shifts on both sides), coefficients
/// carried through shifts and products (and a product of them that is 0 mod
/// 2^w), a constant shifted by a term, values put in first (wienand's
/// commute); and look-alikes that must stay apart: a shift is not a product
/// by its amount, two shifts are not one by the sum of the amounts (u + v
/// may wrap), a right shift is not a factor, multiplicities count, a
/// coefficient is part of the key; 1-bit terms; and 72-bit shifts, which
/// get no key. At 4 bits, since without the rules a solver must prove such
/// identities the hard way (x (y z) = z (x y) at 8 bits takes cdcl over 120
/// s with -raw).
#[test]
fn products_as_factors_cases() {
    for (what, body, want) in [
        ("(s t) << u = s (t << u)", "(declare-const s (_ BitVec 4))(declare-const t (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvshl (bvmul s t) u) (bvmul s (bvshl t u)))))", "unsat"),
        ("(s t) << u = t (s << u)", "(declare-const s (_ BitVec 4))(declare-const t (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvshl (bvmul s t) u) (bvmul t (bvshl s u)))))", "unsat"),
        ("x (y z) = z (x y)", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const z (_ BitVec 4))(assert (not (= (bvmul x (bvmul y z)) (bvmul z (bvmul x y)))))", "unsat"),
        ("(bvmul x y z) = x (z y), n-ary", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const z (_ BitVec 4))(assert (not (= (bvmul x y z) (bvmul x (bvmul z y)))))", "unsat"),
        ("(x << u) << v = (x << v) << u", "(declare-const x (_ BitVec 4))(declare-const u (_ BitVec 4))(declare-const v (_ BitVec 4))(assert (not (= (bvshl (bvshl x u) v) (bvshl (bvshl x v) u))))", "unsat"),
        ("(x << u) (y << v) = ((x y) << v) << u", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const u (_ BitVec 4))(declare-const v (_ BitVec 4))(assert (not (= (bvmul (bvshl x u) (bvshl y v)) (bvshl (bvshl (bvmul x y) v) u))))", "unsat"),
        ("((3 x) << u) (5 y) = 15 ((x y) << u)", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvmul (bvshl (bvmul #x3 x) u) (bvmul #x5 y)) (bvmul #xf (bvshl (bvmul x y) u)))))", "unsat"),
        ("((8 x) << u) (2 y) = 0", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvmul (bvshl (bvmul #x8 x) u) (bvmul #x2 y)) #x0)))", "unsat"),
        ("((4 x) << u) ((4 y) << v) = 0, the coefficients of two keys", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const u (_ BitVec 4))(declare-const v (_ BitVec 4))(assert (not (= (bvmul (bvshl (bvmul #x4 x) u) (bvshl (bvmul #x4 y) v)) #x0)))", "unsat"),
        ("... ((4 x) << u) ((2 y) << v) not always 0", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const u (_ BitVec 4))(declare-const v (_ BitVec 4))(assert (not (= (bvmul (bvshl (bvmul #x4 x) u) (bvshl (bvmul #x2 y) v)) #x0)))", "sat"),
        ("... (8 x) << u is not always 0","(declare-const x (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvshl (bvmul #x8 x) u) #x0)))", "sat"),
        ("(3 << u) x = 3 (x << u)", "(declare-const x (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvmul (bvshl #x3 u) x) (bvmul #x3 (bvshl x u)))))", "unsat"),
        ("0 << u = 0", "(declare-const u (_ BitVec 4))(assert (not (= (bvshl #x0 u) #x0)))", "unsat"),
        ("p = a b and q = p c put in, q = c (b a)", "(declare-const a (_ BitVec 4))(declare-const b (_ BitVec 4))(declare-const c (_ BitVec 4))(declare-const p (_ BitVec 4))(declare-const q (_ BitVec 4))(assert (= p (bvmul a b)))(assert (= q (bvmul p c)))(assert (not (= q (bvmul c (bvmul b a)))))", "unsat"),
        ("... and q = 6 with a = 1, b = 2, c = 3", "(declare-const a (_ BitVec 4))(declare-const b (_ BitVec 4))(declare-const c (_ BitVec 4))(declare-const p (_ BitVec 4))(declare-const q (_ BitVec 4))(assert (= p (bvmul a b)))(assert (= q (bvmul p c)))(assert (= a #x1))(assert (= b #x2))(assert (= c #x3))(assert (= q (bvmul c (bvmul b a))))", "sat"),
        ("(x + 1) y is not x y: a sum with a constant is a factor of its own", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(assert (not (= (bvmul (bvadd x #x1) y) (bvmul x y))))", "sat"),
        ("(x + 1) << u is not x << u", "(declare-const x (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvshl (bvadd x #x1) u) (bvshl x u))))", "sat"),
        ("x << u is not x u","(declare-const x (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvshl x u) (bvmul x u))))", "sat"),
        ("(x << u) << v is not x << (u + v) when u + v wraps", "(declare-const x (_ BitVec 4))(declare-const u (_ BitVec 4))(declare-const v (_ BitVec 4))(assert (not (= (bvshl (bvshl x u) v) (bvshl x (bvadd u v)))))", "sat"),
        ("... but is when u + v does not wrap", "(declare-const x (_ BitVec 4))(declare-const u (_ BitVec 4))(declare-const v (_ BitVec 4))(assert (bvult u #x8))(assert (bvult v #x8))(assert (not (= (bvshl (bvshl x u) v) (bvshl x (bvadd u v)))))", "unsat"),
        ("(x y) >> u is not x (y >> u)", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvlshr (bvmul x y) u) (bvmul x (bvlshr y u)))))", "sat"),
        ("(x y) >>a u is not x (y >>a u)", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvashr (bvmul x y) u) (bvmul x (bvashr y u)))))", "sat"),
        ("x x y is not x y y", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(assert (not (= (bvmul (bvmul x x) y) (bvmul x (bvmul y y)))))", "sat"),
        ("(x << u) << u is not x << u", "(declare-const x (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvshl (bvshl x u) u) (bvshl x u))))", "sat"),
        ("((3 x) << u) y is not (x y) << u", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvmul (bvshl (bvmul #x3 x) u) y) (bvshl (bvmul x y) u))))", "sat"),
        ("x (y << u) is not y (x << v)", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const u (_ BitVec 4))(declare-const v (_ BitVec 4))(assert (not (= (bvmul x (bvshl y u)) (bvmul y (bvshl x v)))))", "sat"),
        ("1 bit: (x y) << u = x (y << u)", "(declare-const x (_ BitVec 1))(declare-const y (_ BitVec 1))(declare-const u (_ BitVec 1))(assert (not (= (bvshl (bvmul x y) u) (bvmul x (bvshl y u)))))", "unsat"),
        ("72 bits: 5 << u is 10 at u = 1", "(declare-const u (_ BitVec 72))(assert (= u #x000000000000000001))(assert (not (= (bvshl #x000000000000000005 u) #x00000000000000000a)))", "unsat"),
        ("... and a u for 10", "(declare-const u (_ BitVec 72))(assert (= (bvshl #x000000000000000005 u) #x00000000000000000a))", "sat"),
        ("72 bits: (x << u) y with values", "(declare-const x (_ BitVec 72))(declare-const y (_ BitVec 72))(declare-const u (_ BitVec 72))(assert (= x #x000000000000000003))(assert (= y #x000000000000000007))(assert (= u #x000000000000000002))(assert (not (= (bvmul (bvshl x u) y) #x000000000000000054)))", "unsat"),
    ] {
        check_case(what, body, want);
    }
}

/// Two rules met in SMT-COMP's Noetzli rewrite checks, each answer checked
/// with z3 5.0.0 when written: absorption (y | (x & y) = y and y & (x | y)
/// = y, either way round), and a factor or shift amount ~s, s a sum, entered
/// in a product's key as the sum -s - 1 (x ~(-y) meets x (y - 1)); and
/// look-alikes that must stay apart (y | (x & z), y & (x & y), y | (x | y)
/// and y ^ (x & y) are not y; x ~(-y) is neither x y nor x (y + 1)).
#[test]
fn absorption_and_complemented_sums_cases() {
    for (what, body, want) in [
        ("x ~(-y) = x (y - 1)", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const z (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvmul x (bvnot (bvneg y))) (bvmul x (bvsub y #x1)))))", "unsat"),
        ("... x ~(-y) is not x y", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(assert (not (= (bvmul x (bvnot (bvneg y))) (bvmul x y))))", "sat"),
        ("... x ~(-y) is not x (y + 1)", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const z (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvmul x (bvnot (bvneg y))) (bvmul x (bvadd y #x1)))))", "sat"),
        ("x ~(y + z) = x (-y - z - 1)", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const z (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvmul (bvnot (bvadd y z)) x) (bvmul x (bvsub (bvneg (bvadd y z)) #x1)))))", "unsat"),
        ("x << ~(-u) = x << (u - 1)", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const z (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvshl x (bvnot (bvneg u))) (bvshl x (bvsub u #x1)))))", "unsat"),
        ("~(-y) << u = (y - 1) << u", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const z (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvshl (bvnot (bvneg y)) u) (bvshl (bvsub y #x1) u))))", "unsat"),
        ("y | (x & y) = y", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const z (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvor y (bvand x y)) y)))", "unsat"),
        ("(x & y) | y = y", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const z (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvor (bvand x y) y) y)))", "unsat"),
        ("y & (y | x) = y", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const z (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvand y (bvor y x)) y)))", "unsat"),
        ("(x | y) & y = y", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const z (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvand (bvor x y) y) y)))", "unsat"),
        ("x (y | (x & y)) = x y", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const z (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvmul x (bvor y (bvand x y))) (bvmul x y))))", "unsat"),
        ("y | (x & z) is not y", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const z (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvor y (bvand x z)) y)))", "sat"),
        ("y & (x & y) is not y", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const z (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvand y (bvand x y)) y)))", "sat"),
        ("y | (x | y) is not y", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const z (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvor y (bvor x y)) y)))", "sat"),
        ("y ^ (x & y) is not y", "(declare-const x (_ BitVec 4))(declare-const y (_ BitVec 4))(declare-const z (_ BitVec 4))(declare-const u (_ BitVec 4))(assert (not (= (bvxor y (bvand x y)) y)))", "sat"),
    ] {
        check_case(what, body, want);
    }
}

/// The product of the factors fs shifted by each amount in ss, put
/// together in a random grouping and order: each step joins two parts left
/// (bvmul, the operands in either order), three of them (an n-ary bvmul),
/// or shifts one part by an amount left.
fn regroup(rng: &mut Rng, fs: &[T], ss: &[T]) -> T {
    let mut parts: Vec<T> = fs.to_vec();
    let mut amounts: Vec<T> = ss.to_vec();
    while parts.len() > 1 || !amounts.is_empty() {
        if parts.len() > 1 && (amounts.is_empty() || rng.chance(60)) {
            let a = parts.swap_remove(rng.below(parts.len() as u64) as usize);
            let b = parts.swap_remove(rng.below(parts.len() as u64) as usize);
            if !parts.is_empty() && rng.chance(15) {
                let c = parts.swap_remove(rng.below(parts.len() as u64) as usize);
                parts.push(T::App("bvmul", vec![a, b, c]));
            } else if rng.chance(50) {
                parts.push(T::App("bvmul", vec![a, b]));
            } else {
                parts.push(T::App("bvmul", vec![b, a]));
            }
        } else {
            let p = parts.swap_remove(rng.below(parts.len() as u64) as usize);
            let s = amounts.swap_remove(rng.below(amounts.len() as u64) as usize);
            parts.push(T::App("bvshl", vec![p, s]));
        }
    }
    parts.pop().unwrap()
}

/// A factor for regroup: a leaf of the rules' generator (a declared
/// constant, an extension or extract of one, or a constant such as 0, 1,
/// 2^(w-1) or all ones), a small term, or a constant (a coefficient).
fn factor(g: &mut RGen, w: u32) -> T {
    match g.rng.below(10) {
        0..=5 => g.leaf(w),
        6 | 7 => g.bv(w, 1),
        _ => g.special(w),
    }
}

/// Random products regrouped, over at most 12 bits of constants, at widths
/// 1 to 6: two groupings of one product (`not (= A B)`, always UNSAT), a
/// grouping against one of a product changed in one place (a factor
/// replaced, a shift amount added, one turned into a factor, a constant
/// factor added, a constant added to a factor; mostly SAT), or a grouping
/// equal to a leaf (models read back through the map). Shift amounts are
/// leaves, whose values may reach w. Each answer is the one trying every
/// assignment gives, with the rules, with -raw and with -forms.
#[test]
fn random_regrouped_products() {
    let mut rng = Rng(0xbb67ae8584caa73b);
    let (mut sat, mut unsat) = (0, 0);
    for k in 0..300 {
        let (vars, bits) = random_vars(&mut rng);
        let mut g = RGen { rng: &mut rng, vars: vars.clone() };
        let w = 1 + g.rng.below(6) as u32;
        let nf = 1 + g.rng.below(4) as usize;
        let ns = g.rng.below(3) as usize;
        let fs: Vec<T> = (0..nf).map(|_| factor(&mut g, w)).collect();
        let ss: Vec<T> = (0..ns).map(|_| g.leaf(w)).collect();
        let a = regroup(g.rng, &fs, &ss);
        let kind = g.rng.below(10);
        let assertion = if kind < 5 {
            let b = regroup(g.rng, &fs, &ss);
            T::App("not", vec![T::App("=", vec![a, b])])
        } else if kind < 8 {
            let (mut fs2, mut ss2) = (fs.clone(), ss.clone());
            match g.rng.below(5) {
                0 => {
                    let i = g.rng.below(nf as u64) as usize;
                    fs2[i] = factor(&mut g, w);
                }
                1 => ss2.push(g.leaf(w)),
                4 => {
                    let i = g.rng.below(nf as u64) as usize;
                    let c = g.special(w);
                    fs2[i] = T::App("bvadd", vec![fs2[i].clone(), c]);
                }
                2 if !ss2.is_empty() => {
                    let i = g.rng.below(ss2.len() as u64) as usize;
                    let s = ss2.remove(i);
                    fs2.push(s);
                }
                _ => fs2.push(g.special(w)),
            }
            let b = regroup(g.rng, &fs2, &ss2);
            T::App("not", vec![T::App("=", vec![a, b])])
        } else {
            T::App("=", vec![a, g.leaf(w)])
        };
        let asserts = vec![assertion];
        let text = smt(&vars, &[], &asserts);
        if decide(k, &vars, bits, &asserts, &text) {
            sat += 1;
        } else {
            unsat += 1;
        }
    }
    eprintln!("{sat} sat, {unsat} unsat");
    assert!(sat > 40 && unsat > 120, "{sat} sat, {unsat} unsat");
}

/// The keys make equal products one term without changing how a product
/// is blasted, so at 32 bits these are false before anything is blasted (at
/// most 2 clauses with the rules; with -raw, when written, the number
/// given): (s t) << u = s (t << u), written either way round (21,011; the
/// term made second is a product in one, a shift in the other), s (t u) =
/// u (s t) (37,895), (s << u) << v = (s << v) << u (4,127; -raw makes no
/// keys), ((3 s) << u)((5 t) << v) = ((5 s) << u)((3 t) << v) (26,101: the
/// key holds s and t, not 3 s and 5 t) and ((0x10001 s) << u)((0x10001 t)
/// << v) = ((0x20001 s) << u)(t << v) (24,822: the key's coefficient is
/// taken mod 2^32), and likewise s ~(-t) = s (t - 1) and ~(-t) s, s <<
/// ~(-u) = s << (u - 1), ~(-t) << u = (t - 1) << u, s (t | (s & t)) = s t,
/// absorption at the top, with the absorbed term either argument, and a
/// product or a shift whose value is 0 because of its coefficient alone,
/// ((4 s) << u)((2^30 t) << v) = 0 and 0 << u = 0 (994 and 30 with -raw:
/// written as a product or a shift, each would be correct but blasted);
/// one product as written costs what it costs with -raw (10,743 clauses
/// each way, when written); and two groupings of one product in two assertions cost one (at most 0.6 times
/// -raw's: 11,061 against 21,485 and 19,503 against 38,369 when written).
/// Answers alone cannot see a key that is never found: every answer stays
/// right, only larger.
#[test]
fn products_as_factors_stay_small() {
    let d = "(declare-const s (_ BitVec 32))(declare-const t (_ BitVec 32))(declare-const u (_ BitVec 32))(declare-const v (_ BitVec 32))(declare-const w (_ BitVec 32))";
    let size = |a: &str, flag: &str| cnf_clauses(&format!("(set-logic QF_BV){d}{a}(check-sat)\n"), flag);
    for a in [
        "(assert (not (= (bvshl (bvmul s t) u) (bvmul s (bvshl t u)))))",
        "(assert (not (= (bvmul s (bvshl t u)) (bvshl (bvmul s t) u))))",
        "(assert (not (= (bvmul s (bvmul t u)) (bvmul u (bvmul s t)))))",
        "(assert (not (= (bvshl (bvshl s u) v) (bvshl (bvshl s v) u))))",
        "(assert (not (= (bvmul (bvshl (bvmul #x00000003 s) u) (bvshl (bvmul #x00000005 t) v)) (bvmul (bvshl (bvmul #x00000005 s) u) (bvshl (bvmul #x00000003 t) v)))))",
        "(assert (not (= (bvmul (bvshl (bvmul #x00010001 s) u) (bvshl (bvmul #x00010001 t) v)) (bvmul (bvshl (bvmul #x00020001 s) u) (bvshl t v)))))",
    ] {
        let (n, raw) = (size(a, ""), size(a, "-raw"));
        assert!(n <= 2 && raw > 2_000, "{a}: {n} clauses, -raw {raw}");
    }
    for a in [
        "(assert (not (= (bvmul s (bvnot (bvneg t))) (bvmul s (bvsub t #x00000001)))))",
        "(assert (not (= (bvshl s (bvnot (bvneg u))) (bvshl s (bvsub u #x00000001)))))",
        "(assert (not (= (bvmul s (bvor t (bvand s t))) (bvmul s t))))",
        "(assert (not (= (bvand t (bvor t s)) t)))",
        "(assert (not (= (bvmul (bvnot (bvneg t)) s) (bvmul s (bvsub t #x00000001)))))",
        "(assert (not (= (bvshl (bvnot (bvneg t)) u) (bvshl (bvsub t #x00000001) u))))",
        "(assert (not (= (bvor (bvand s t) t) t)))",
        "(assert (not (= (bvand (bvor s t) t) t)))",
        "(assert (not (= (bvor t (bvand t s)) t)))",
        "(assert (not (= (bvor (bvand s t) s) s)))",
        "(assert (not (= (bvand (bvor s t) s) s)))",
        "(assert (not (= (bvor s (bvand s t)) s)))",
        "(assert (not (= (bvand s (bvor t s)) s)))",
        "(assert (not (= (bvmul (bvshl (bvmul #x00000004 s) u) (bvshl (bvmul #x40000000 t) v)) #x00000000)))",
        "(assert (not (= (bvshl #x00000000 u) #x00000000)))",
    ] {
        let n = size(a, "");
        assert!(n <= 2, "{a}: {n} clauses");
    }
    for a in ["(assert (bvult (bvshl (bvmul s t) u) s))", "(assert (bvult s (bvmul s (bvshl t u))))"] {
        let (n, raw) = (size(a, ""), size(a, "-raw"));
        assert!(n <= raw && raw > 5_000, "{a}: {n} clauses, -raw {raw}");
    }
    for a in [
        "(assert (bvult (bvshl (bvmul s t) u) v))(assert (bvult w (bvmul s (bvshl t u))))",
        "(assert (bvult (bvmul s (bvmul t u)) v))(assert (bvult w (bvmul u (bvmul s t))))",
    ] {
        let (n, raw) = (size(a, ""), size(a, "-raw"));
        assert!(10 * n <= 6 * raw, "{a}: {n} clauses, -raw {raw}");
    }
}
