//! A proved `prove` block as a Lean 4 theorem (`--prove-lean`).
//!
//! The file states the block over the reals, each number as written:
//!
//! ```lean
//! theorem pos : ∀ x ∈ Set.Icc (-1 : ℝ) 2, ∀ y ∈ Set.Icc (0 : ℝ) 1,
//!     let t := x * y; ((x * x) - t) + (1 : ℝ) > (0 : ℝ)
//! ```
//!
//! Every number is written `(c : ℝ)`. Lean gives a number with nothing
//! around it to fix its type the type `ℕ`: `defined`'s `2 ≠ 0` for `x / 2`,
//! or `let c := 1 - 2`, would be about natural numbers, where `1 - 2` is 0.
//!
//! and proves it with `YCert.holds_start` (`proofs/lean/YCert/Interval.lean`,
//! proved once in Lean) from the statement as data (`prog`), the domain
//! (`dom`) and the split tree with each leaf's square-root bounds, checked by
//! `decide +kernel`, which evaluates the checker in Lean's kernel in exact
//! rational arithmetic. Nothing in the proof rests on Y: a wrong split tree or
//! square-root bound makes the check fail, and a `prog` that is not the
//! statement makes the last step (`simp only` then `exact`) fail.
//!
//! The tree is checked in parts, each its own theorem (`partK`), because
//! Lean's kernel keeps every term it computes until the theorem is checked.
//! A part is a subtree of about `PART` tokens (at most `2 * PART`) with the
//! parts below it cut out and written `X`; its box (`bK`) is written out, and
//! `hK` proves the box from the part's check and the parts below it.
//!
//! When the statement divides or takes a square root, `NAME.defined` states
//! that every divisor is not 0 and every square root's argument is at least 0
//! on the whole box, so Lean's conventions `y / 0 = 0` and `√y = 0` for
//! `y < 0` play no part in the theorem.

use super::{Node, Plan, Proof};
use crate::ast::{ProveDecl, ProveExpr, ProveRel};
use std::collections::HashMap;
use std::io::{self, Write};

/// Tokens per part of the split tree. A part is one `decide +kernel`, whose
/// memory grows with the work it does.
const PART: usize = 500;

/// Words Lean reserves; a name that is one of them is written `«name»`.
const KEYWORDS: &[&str] = &[
    "abbrev", "at", "attribute", "axiom", "break", "by", "calc", "catch", "class", "continue",
    "decreasing_by", "def", "deriving", "do", "else", "end", "example", "exists", "export",
    "extends", "finally", "for", "forall", "from", "fun", "generalizing", "have", "if", "import",
    "in", "include", "inductive", "infix", "infixl", "infixr", "instance", "lemma", "let",
    "local", "macro", "match", "mut", "mutual", "namespace", "noncomputable", "nomatch", "nofun",
    "notation", "obtain", "omit", "only", "opaque", "open", "partial", "postfix", "prefix",
    "private", "protected", "rec", "return", "section", "set_option", "show", "sorry", "structure",
    "suffices", "syntax", "termination_by", "then", "theorem", "this", "try", "universe", "unless",
    "unsafe", "using", "variable", "where", "with", "Prop", "Sort", "Type",
];

/// Names the Lean statement or its proof uses; a variable or let with one of
/// them would change what they mean, so the block is refused.
const TAKEN: &[&str] = &[
    "min", "max", "abs", "Real", "Set", "List", "Rat", "YCert", "YProve", "True", "False",
];

fn ident(n: &str) -> String {
    let plain = n.chars().next().map_or(false, |c| c.is_ascii_alphabetic())
        && n.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    if plain && !KEYWORDS.contains(&n) {
        n.to_string()
    } else {
        format!("«{n}»")
    }
}

/// The statement's expression in Lean, over the reals.
fn stmt(e: &ProveExpr) -> String {
    match e {
        ProveExpr::Name(n, _) => ident(n),
        ProveExpr::Num(t, _) => format!("({t} : ℝ)"),
        ProveExpr::Neg(a) => format!("-{}", paren(a)),
        ProveExpr::Bin(op, a, b) => format!("{} {op} {}", paren(a), paren(b)),
        ProveExpr::Call(f, args, _) => match (f.as_str(), args.as_slice()) {
            ("sqrt", [a]) => format!("Real.sqrt {}", paren(a)),
            ("abs", [a]) => {
                let s = stmt(a);
                if s.starts_with('|') || s.ends_with('|') {
                    format!("|({s})|")
                } else {
                    format!("|{s}|")
                }
            }
            ("square", [a]) => format!("{} ^ 2", paren(a)),
            ("pow", [a, ProveExpr::Num(n, _)]) => format!("{} ^ {}", paren(a), exponent(n)),
            ("min" | "max", [a, b]) => format!("{f} {} {}", paren(a), paren(b)),
            _ => unreachable!("plan() refuses {f} with these arguments"),
        },
    }
}

fn paren(e: &ProveExpr) -> String {
    match e {
        ProveExpr::Name(..) | ProveExpr::Num(..) => stmt(e),
        _ => format!("({})", stmt(e)),
    }
}

/// pow's exponent, without leading zeros (`plan` has checked it is a whole
/// number below 2^31).
fn exponent(n: &str) -> String {
    let t = n.trim_start_matches('0');
    if t.is_empty() { "0".into() } else { t.into() }
}

/// The expression as a `YCert.E` term.
fn term(e: &ProveExpr, env: &HashMap<String, String>) -> String {
    match e {
        ProveExpr::Name(n, _) => env[n].clone(),
        ProveExpr::Num(t, _) => format!("(.const {t})"),
        ProveExpr::Neg(a) => format!("(.neg {})", term(a, env)),
        ProveExpr::Bin(op, a, b) => {
            let k = match op {
                '+' => "add",
                '-' => "sub",
                '*' => "mul",
                '/' => "div",
                _ => unreachable!("the parser gives + - * / only"),
            };
            format!("(.{k} {} {})", term(a, env), term(b, env))
        }
        ProveExpr::Call(f, args, _) => match (f.as_str(), args.as_slice()) {
            ("sqrt" | "abs" | "square", [a]) => format!("(.{f} {})", term(a, env)),
            ("pow", [a, ProveExpr::Num(n, _)]) => format!("(.pow {} {})", term(a, env), exponent(n)),
            ("min" | "max", [a, b]) => format!("(.{f} {} {})", term(a, env), term(b, env)),
            _ => unreachable!("plan() refuses {f} with these arguments"),
        },
    }
}

/// The conditions `NAME.defined` states for `e`, in post-order: `b ≠ 0` for
/// each division `a / b`, `0 ≤ a` for each `sqrt(a)`.
fn conditions(e: &ProveExpr, out: &mut Vec<String>) {
    match e {
        ProveExpr::Name(..) | ProveExpr::Num(..) => {}
        ProveExpr::Neg(a) => conditions(a, out),
        ProveExpr::Bin(op, a, b) => {
            conditions(a, out);
            conditions(b, out);
            if *op == '/' {
                out.push(format!("{} ≠ 0", stmt(b)));
            }
        }
        ProveExpr::Call(f, args, _) => {
            let n = if f == "pow" { 1 } else { args.len() };
            for a in &args[..n] {
                conditions(a, out);
            }
            if f == "sqrt" {
                out.push(format!("0 ≤ {}", stmt(&args[0])));
            }
        }
    }
}

/// A dyadic F64 as a `YCert.Q`: `dp m e` is `m / 2^e`, `dn` its negation,
/// `dP m e` is `m * 2^e`, `dN` its negation, as `f` is 0, 1, 2, 3.
fn dyadic(x: f64) -> io::Result<(u64, u64, u64)> {
    if !x.is_finite() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "an infinite bound cannot be written to Lean"));
    }
    if x == 0.0 {
        return Ok((0, 0, 0));
    }
    let bits = x.to_bits();
    let field = ((bits >> 52) & 0x7FF) as i64;
    let frac = (bits & ((1u64 << 52) - 1)) as i64;
    let (mut m, mut e) = if field == 0 { (frac, -1074) } else { (frac | (1 << 52), field - 1075) };
    let z = m.trailing_zeros() as i64;
    m >>= z;
    e += z;
    let f = if e <= 0 { 0 } else { 2 } + u64::from(x < 0.0);
    Ok((f, m as u64, e.unsigned_abs()))
}

/// A dyadic F64 in Lean.
fn q(x: f64) -> io::Result<String> {
    let (f, m, e) = dyadic(x)?;
    Ok(format!("({} {m} {e})", ["dp", "dn", "dP", "dN"][f as usize]))
}

/// One end of a piece: the domain's end as written, or a split point.
#[derive(Clone, Copy)]
enum End {
    Dom,
    At(f64),
}

/// A piece in Lean.
fn box_text(b: &[(End, End)]) -> io::Result<String> {
    let mut ends = Vec::new();
    for (i, (lo, hi)) in b.iter().enumerate() {
        let lo = match lo {
            End::Dom => format!("lo{i}"),
            End::At(x) => q(*x)?,
        };
        let hi = match hi {
            End::Dom => format!("hi{i}"),
            End::At(x) => q(*x)?,
        };
        ends.push(format!("({lo}, {hi})"));
    }
    Ok(format!("[{}]", ends.join(", ")))
}

/// The subtrees checked as parts of their own, children before parents, the
/// root last: a subtree is cut once it holds `PART` tokens or more, counting
/// each subtree already cut from it as one token (`X`).
fn cut_parts(proof: &Proof) -> (Vec<usize>, Vec<bool>) {
    let n = proof.nodes.len();
    let mut size = vec![0usize; n];
    let mut cut = vec![false; n];
    let mut parts = Vec::new();
    let mut work = vec![(0usize, false)];
    while let Some((id, done)) = work.pop() {
        match proof.nodes[id] {
            Node::Split { left, right, .. } => {
                let (l, r) = (left as usize, right as usize);
                if !done {
                    work.push((id, true));
                    work.push((r, false));
                    work.push((l, false));
                    continue;
                }
                let eff = |c: usize| if cut[c] { 1 } else { size[c] };
                size[id] = 1 + eff(l) + eff(r);
            }
            _ => size[id] = 1,
        }
        if size[id] >= PART && id != 0 {
            cut[id] = true;
            parts.push(id);
        }
    }
    parts.push(0);
    (parts, cut)
}

fn rel(r: ProveRel) -> (&'static str, &'static str) {
    match r {
        ProveRel::Gt => ("gt", ">"),
        ProveRel::Ge => ("ge", "≥"),
        ProveRel::Lt => ("lt", "<"),
        ProveRel::Le => ("le", "≤"),
    }
}

/// The first of `exp`, `log`, `sin`, `cos`, `tan` and `pi()` in `e`, left
/// to right.
fn first_function(e: &ProveExpr) -> Option<&str> {
    match e {
        ProveExpr::Name(..) | ProveExpr::Num(..) => None,
        ProveExpr::Neg(a) => first_function(a),
        ProveExpr::Bin(_, a, b) => first_function(a).or_else(|| first_function(b)),
        ProveExpr::Call(f, args, _) => {
            if super::FUNCTIONS.contains(&f.as_str()) {
                return Some(f);
            }
            args.iter().find_map(first_function)
        }
    }
}

/// Refuses names the Lean file cannot use as written, and the functions it
/// cannot state: `YCert` (`proofs/lean/YCert/Interval.lean`) has no
/// expression or checked bound for `exp`, `log`, `sin`, `cos`, `tan` or
/// `pi()`, so a statement using one is refused by name, before it is proved,
/// rather than written without it.
pub fn check_names(d: &ProveDecl) -> Result<(), String> {
    let exprs = d.lets.iter().map(|l| &l.1).chain([&d.lhs, &d.rhs]);
    if let Some(f) = exprs.into_iter().find_map(first_function) {
        let call = if f == "pi" { "pi()".to_string() } else { format!("`{f}`") };
        return Err(format!(
            "Line {}: prove {}: --prove-lean: {call} cannot be stated in Lean yet: the Lean \
             checker (proofs/lean/YCert) has no bounds for it; without --prove-lean the \
             statement is proved and tools/ycert_check.py checks its certificate",
            d.span.line, d.name
        ));
    }
    let names = d.vars.iter().map(|v| &v.0).chain(d.lets.iter().map(|l| &l.0));
    for n in names {
        if TAKEN.contains(&n.as_str()) {
            return Err(format!(
                "Line {}: prove {}: --prove-lean: the name `{n}` is one the Lean statement uses \
                 ({}); rename it",
                d.span.line,
                d.name,
                TAKEN.join(", ")
            ));
        }
    }
    Ok(())
}

/// Writes the Lean file of the proved statement `d` (planned as `p`) of the
/// program `program` (its file name, for the comment).
pub fn write_lean(
    d: &ProveDecl,
    p: &Plan,
    proof: &Proof,
    program: &str,
    out: &mut dyn Write,
) -> io::Result<()> {
    let name = ident(&d.name);
    let (rel_tag, rel_sym) = rel(d.rel);
    let mut env = HashMap::new();
    for (i, (v, _, _)) in d.vars.iter().enumerate() {
        env.insert(v.clone(), format!("(.var {i})"));
    }
    let mut lets = Vec::new();
    for (j, (n, e)) in d.lets.iter().enumerate() {
        lets.push(term(e, &env));
        env.insert(n.clone(), format!("(.letv {j})"));
    }
    // The statement.
    let binders: Vec<String> = d
        .vars
        .iter()
        .map(|(v, lo, hi)| {
            let hi = if hi.starts_with('-') { format!("({hi})") } else { hi.clone() };
            format!("∀ {} ∈ Set.Icc ({lo} : ℝ) {hi}", ident(v))
        })
        .collect();
    let let_text: String =
        d.lets.iter().map(|(n, e)| format!("let {} := {}; ", ident(n), stmt(e))).collect();
    let claim = format!("{} {rel_sym} {}", stmt(&d.lhs), stmt(&d.rhs));
    let mut conds = Vec::new();
    for (_, e) in &d.lets {
        conditions(e, &mut conds);
    }
    conditions(&d.lhs, &mut conds);
    conditions(&d.rhs, &mut conds);

    writeln!(out, "-- prove {} of {program}, as a Lean theorem, written by Y (--prove-lean).", d.name)?;
    writeln!(out, "-- Check it with: python3 tools/lean_gate.py {program} {} THIS_FILE", d.name)?;
    writeln!(out, "import YCert.Interval")?;
    writeln!(out)?;
    writeln!(out, "set_option autoImplicit false")?;
    writeln!(out, "set_option maxRecDepth 100000")?;
    writeln!(out, "set_option maxHeartbeats 0")?;
    writeln!(out, "set_option linter.unusedSimpArgs false")?;
    writeln!(out)?;
    writeln!(out, "namespace YProve")?;
    writeln!(out, "namespace {name}")?;
    writeln!(out, "open YCert")?;
    writeln!(out)?;
    writeln!(out, "noncomputable def prog : Prog where")?;
    writeln!(out, "  lets := [{}]", lets.join(", "))?;
    writeln!(out, "  lhs := {}", term(&d.lhs, &env))?;
    writeln!(out, "  rhs := {}", term(&d.rhs, &env))?;
    writeln!(out, "  rel := .{rel_tag}")?;
    writeln!(out)?;
    let dom: Vec<String> = d.vars.iter().map(|(_, lo, hi)| format!("({lo}, {hi})")).collect();
    writeln!(out, "noncomputable def dom : List (ℚ × ℚ) := [{}]", dom.join(", "))?;
    writeln!(out)?;

    for (i, (_, lo, hi)) in d.vars.iter().enumerate() {
        writeln!(out, "noncomputable def lo{i} : Q := Q.ofRat ({lo} : ℚ)")?;
        writeln!(out, "noncomputable def hi{i} : Q := Q.ofRat ({hi} : ℚ)")?;
    }
    writeln!(out)?;

    // The box of each part's root, from the splits above it.
    let (parts, cut) = cut_parts(proof);
    let mut index = HashMap::new();
    for (k, &id) in parts.iter().enumerate() {
        index.insert(id, k);
    }
    let mut part_box = HashMap::new();
    let mut work = vec![(0usize, vec![(End::Dom, End::Dom); d.vars.len()])];
    while let Some((id, b)) = work.pop() {
        if id == 0 || cut[id] {
            part_box.insert(id, b.clone());
        }
        if let Node::Split { var, at, left, right } = proof.nodes[id] {
            let (lo, hi) = b[var as usize];
            let mut r = b.clone();
            r[var as usize] = (End::At(at), hi);
            let mut l = b;
            l[var as usize] = (lo, End::At(at));
            work.push((right as usize, r));
            work.push((left as usize, l));
        }
    }

    // Each part: its subtree in preorder, as `write_certificate` writes it,
    // with the parts cut from it written `X`.
    let w = 2 + 2 * p.sqrts.len();
    for (k, &root) in parts.iter().enumerate() {
        if root == 0 {
            writeln!(out, "noncomputable def b{k} : List I := rootBox dom")?;
        } else {
            writeln!(out, "noncomputable def b{k} : List I := {}", box_text(&part_box[&root])?)?;
        }
        writeln!(out, "noncomputable def c{k} : List Tok := [")?;
        let mut ext = Vec::new();
        let mut first = true;
        let mut work = vec![root];
        while let Some(id) = work.pop() {
            let line = if id != root && cut[id] {
                ext.push(index[&id]);
                ".X".to_string()
            } else {
                match proof.nodes[id] {
                    Node::Split { var, at, left, right } => {
                        work.push(right as usize);
                        work.push(left as usize);
                        format!(".S {var} {}", q(at)?)
                    }
                    Node::Leaf { k } => {
                        let r = &proof.results[w * k as usize..w * k as usize + w];
                        let mut sq = Vec::new();
                        for s in r[2..].chunks(2) {
                            sq.push(format!("({}, {})", q(s[0])?, q(s[1])?));
                        }
                        format!(".L [{}]", sq.join(", "))
                    }
                    Node::Open => unreachable!("a proved statement has no open piece"),
                }
            };
            write!(out, "{}  {line}", if first { "" } else { ",\n" })?;
            first = false;
        }
        writeln!(out, "]")?;
        // The checker leaves the cut parts' boxes last first.
        ext.reverse();
        let ext_boxes: Vec<String> = ext.iter().map(|e| format!("b{e}")).collect();
        writeln!(
            out,
            "theorem part{k} : partOk prog b{k} c{k} [{}] = true := by decide +kernel",
            ext_boxes.join(", ")
        )?;
        let mut holds = String::from("(holds_nil prog)");
        for e in ext.iter().rev() {
            holds = format!("(holds_cons h{e} {holds})");
        }
        writeln!(out, "theorem h{k} : Holds prog [b{k}] := partOk_sound part{k} {holds}")?;
        writeln!(out)?;
    }
    writeln!(out, "/-- Lean's kernel has checked every part. -/")?;
    writeln!(out, "theorem root : Holds prog [rootBox dom] := h{}", parts.len() - 1)?;
    writeln!(out)?;

    // The proof of the statement from the check.
    let intro: Vec<String> =
        d.vars.iter().enumerate().map(|(i, (v, _, _))| format!("{} «h {i}»", ident(v))).collect();
    let point: Vec<String> = d.vars.iter().map(|(v, _, _)| ident(v)).collect();
    let mut mem = String::from(".nil");
    for i in (0..d.vars.len()).rev() {
        mem = format!("(.cons (YCert.inR_of_mem (by norm_num) (by norm_num) «h {i}») {mem})");
    }
    // The data by full name: a variable may be called `prog`.
    let full = format!("YProve.{name}");
    let use_check = |part: &str| {
        format!(
            "  intro {}\n  have «the check» := (YCert.holds_start {full}.root [{}]\n    {mem}).{part}\n",
            intro.join(" "),
            point.join(", ")
        )
    };
    let casts = "Rat.cast_ofScientific, Rat.cast_ofNat, Rat.cast_zero, Rat.cast_one";
    let lists = "List.getD_cons_zero, List.getD_cons_succ, List.nil_append, List.cons_append";
    if !conds.is_empty() {
        writeln!(out, "/-- Every divisor is not 0 and every square root's argument is at least 0. -/")?;
        writeln!(out, "theorem defined : {}, {let_text}{} := by", binders.join(", "), conds.join(" ∧ "))?;
        write!(out, "{}", use_check("2"))?;
        writeln!(
            out,
            "  simp only [{full}.prog, YCert.Prog.defined, YCert.letsOk, YCert.E.ok, YCert.letVals, YCert.E.eval,\n    {lists},\n    {casts}, true_and, and_true, and_assoc] at «the check»"
        )?;
        writeln!(out, "  exact «the check»")?;
        writeln!(out)?;
    }
    writeln!(out, "end {name}")?;
    writeln!(out)?;
    writeln!(out, "theorem {name} : {}, {let_text}{claim} := by", binders.join(", "))?;
    write!(out, "{}", use_check("1"))?;
    writeln!(
        out,
        "  simp only [{full}.prog, YCert.Prog.holds, YCert.letVals, YCert.E.eval, YCert.Rel.holds,\n    {lists},\n    {casts}] at «the check»"
    )?;
    writeln!(out, "  exact «the check»")?;
    writeln!(out)?;
    writeln!(out, "end YProve")?;
    Ok(())
}
