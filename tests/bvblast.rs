//! The bit-blaster written in Y (`solver/bvblast.ysu`): an SMT-LIB QF_BV
//! problem to CNF, solved by `solver/cdcl.ysu`, every UNSAT proof checked by
//! `solver/lrat_check.ysu`. The answers are checked against an evaluator of
//! the SMT-LIB semantics written here: ground terms of every operator get
//! their value, random formulas over a few small constants are decided by
//! trying every assignment, and every SAT answer's model (read back through
//! the bit-blaster's map of constants to literals) must make the problem's
//! assertions true.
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

fn run(smt: &str) -> Outcome {
    let dir = pinned::scratch("bvblast_run");
    let (p, f, m, l) = (dir.join("p.smt2"), dir.join("f.cnf"), dir.join("m.txt"), dir.join("p.lrat"));
    std::fs::write(&p, smt).unwrap();
    let r = Command::new(blaster()).arg(&p).arg(&f).arg(&m).output().unwrap();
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
        assert_eq!(run(&smt(&[], &[], &[eq])), Outcome::Sat(vec![]), "term {k}");
        assert_eq!(run(&smt(&[], &[], &[ne])), Outcome::Unsat, "term {k}");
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
    match run(text) {
        Outcome::Sat(model) => {
            assert!(any, "formula {k}: SAT, but no assignment works\n{text}");
            let mut env = Vec::new();
            for (n, w) in vars {
                let bare = n.trim_matches('|');
                let (_, mw, x) = model.iter().find(|(m, _, _)| m == bare).unwrap_or_else(|| panic!("{n} not in the map"));
                assert_eq!(mw, w, "{n}'s width in the map");
                env.push((n.clone(), if *w == 0 { Val::B(*x == 1) } else { Val::V(*w, *x) }));
            }
            assert!(holds(asserts, &mut env), "formula {k}: the model {model:?} makes an assertion false\n{text}");
            true
        }
        Outcome::Unsat => {
            assert!(!any, "formula {k}: UNSAT, but an assignment works\n{text}");
            false
        }
        Outcome::Refused(c) => panic!("formula {k}: refused with {c}\n{text}"),
    }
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
    match run(text) {
        Outcome::Sat(_) => "sat",
        Outcome::Unsat => "unsat",
        Outcome::Refused(1) => "malformed",
        Outcome::Refused(_) => "unsupported",
    }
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
