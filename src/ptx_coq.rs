//! Reads PTX text into a term of `proofs/PtxSubset.v`, so Coq can run it.
//!
//! This reader is NOT trusted. The file it writes states, as a theorem, that
//! Coq's own printer (`PtxSubset.print_kernel`) turns the term back into the
//! exact bytes that were read. A wrong reading prints different bytes and
//! `coqc` refuses the file. So what Coq reasons about is the text the compiler
//! wrote, not this module's idea of it.
//!
//! It reads only the forms `PtxSubset.v` can express, laid out exactly as its
//! printer lays them out, and refuses anything else by name. It reads the PTX
//! Y writes for `tests/exact_pv.ysu`; other kernels use more of PTX and are
//! refused until the subset grows.
//!
//! What it does not do: say what the instructions mean. That is
//! `PtxSubset.exec`, checked against the GPU by `tools/ptx_coq/`.

use std::fmt::Write as _;

/// A Coq string literal: Coq escapes `"` by doubling it and nothing else.
pub(crate) fn coq_string(s: &str) -> String {
    format!("\"{}\"", s.replace('"', "\"\""))
}

/// A decimal number with no sign and no leading zero.
pub(crate) fn number(s: &str, what: &str) -> Result<u64, String> {
    let ok = !s.is_empty()
        && s.bytes().all(|b| b.is_ascii_digit())
        && (s == "0" || !s.starts_with('0'))
        && s.len() <= 19;
    if !ok {
        return Err(format!("{what} `{s}` is not a plain decimal number"));
    }
    s.parse::<u64>().map_err(|e| format!("{what} `{s}`: {e}"))
}

pub(crate) fn ident(s: &str) -> bool {
    let mut it = s.bytes();
    match it.next() {
        Some(c) if c.is_ascii_alphabetic() || c == b'_' => {}
        _ => return false,
    }
    it.all(|c| c.is_ascii_alphanumeric() || c == b'_')
}

pub(crate) fn label_name(s: &str) -> bool {
    s.len() > 1
        && s.starts_with('$')
        && s[1..].bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
}

/// `%r<n>`, `%rd<n>` or `%p<n>`: the class must be the one asked for.
pub(crate) fn reg(s: &str, class: &str) -> Result<u64, String> {
    let rest = match class {
        "rd" => s.strip_prefix("%rd"),
        "r" => s.strip_prefix("%r").filter(|r| !r.starts_with('d')),
        "p" => s.strip_prefix("%p"),
        _ => None,
    };
    let rest = rest.ok_or_else(|| format!("`{s}` is not a %{class} register"))?;
    number(rest, "register number")
}

fn src32(s: &str) -> Result<String, String> {
    match s {
        "%ctaid.x" => return Ok("(Sreg CtaidX)".into()),
        "%ctaid.y" => return Ok("(Sreg CtaidY)".into()),
        "%tid.x" => return Ok("(Sreg TidX)".into()),
        _ => {}
    }
    if s.starts_with("%r") && !s.starts_with("%rd") {
        return Ok(format!("(Reg32 {})", reg(s, "r")?));
    }
    if s.bytes().next().is_some_and(|b| b.is_ascii_digit()) {
        let k = number(s, "immediate")?;
        if k >= 1 << 31 {
            return Err(format!("immediate `{s}` is 2^31 or more"));
        }
        return Ok(format!("(Imm32 {k})"));
    }
    Err(format!("`{s}` is not a %r register, an immediate or %ctaid.x/%ctaid.y/%tid.x"))
}

/// `[%rd<n>]`
fn addr(s: &str) -> Result<u64, String> {
    let inner = s
        .strip_prefix('[')
        .and_then(|r| r.strip_suffix(']'))
        .ok_or_else(|| format!("`{s}` is not an address [%rdN]"))?;
    reg(inner, "rd")
}

fn ity(t: &str) -> Result<&'static str, String> {
    match t {
        "s32" => Ok("S32"),
        "u32" => Ok("U32"),
        _ => Err(format!("type `.{t}` is not .s32 or .u32 here")),
    }
}

fn lty(t: &str) -> Result<&'static str, String> {
    match t {
        "s64" => Ok("S64"),
        "u64" => Ok("U64"),
        _ => Err(format!("type `.{t}` is not .s64 or .u64 here")),
    }
}

fn cmp(c: &str) -> Result<&'static str, String> {
    Ok(match c {
        "eq" => "CEq",
        "ne" => "CNe",
        "lt" => "CLt",
        "le" => "CLe",
        "gt" => "CGt",
        "ge" => "CGe",
        _ => return Err(format!("comparison `{c}` is not in the subset")),
    })
}

pub(crate) fn arity(m: &str, ops: &[&str], n: usize) -> Result<(), String> {
    if ops.len() == n {
        Ok(())
    } else {
        Err(format!("`{m}` takes {n} operands, not {}", ops.len()))
    }
}

/// One instruction (without its guard) as a `PtxSubset.op` term.
fn instruction(text: &str) -> Result<String, String> {
    let body = text
        .strip_suffix(';')
        .ok_or_else(|| format!("`{text}` does not end in `;`"))?;
    let (m, rest) = body.split_once(' ').ok_or_else(|| format!("`{text}` has no operands"))?;
    let ops: Vec<&str> = rest.split(", ").collect();
    let parts: Vec<&str> = m.split('.').collect();
    let term = match parts.as_slice() {
        ["ld", "param", "u64"] | ["ld", "param", "u32"] => {
            arity(m, &ops, 2)?;
            let p = ops[1]
                .strip_prefix('[')
                .and_then(|r| r.strip_suffix(']'))
                .filter(|p| ident(p))
                .ok_or_else(|| format!("`{}` is not a parameter [name]", ops[1]))?;
            if parts[2] == "u64" {
                format!("(LdParamU64 {} {})", reg(ops[0], "rd")?, coq_string(p))
            } else {
                format!("(LdParamU32 {} {})", reg(ops[0], "r")?, coq_string(p))
            }
        }
        ["mov", "u32"] => {
            arity(m, &ops, 2)?;
            format!("(MovU32 {} {})", reg(ops[0], "r")?, src32(ops[1])?)
        }
        ["mov", "u64"] => {
            arity(m, &ops, 2)?;
            format!("(MovU64 {} {})", reg(ops[0], "rd")?, reg(ops[1], "rd")?)
        }
        ["add", t @ ("s32" | "u32")] | ["mul", "lo", t @ ("s32" | "u32")] => {
            arity(m, &ops, 3)?;
            let c = if parts[0] == "add" { "Add32" } else { "MulLo32" };
            format!(
                "({c} {} {} {} {})",
                ity(t)?,
                reg(ops[0], "r")?,
                src32(ops[1])?,
                src32(ops[2])?
            )
        }
        ["add", t @ ("s64" | "u64")] | ["mul", "lo", t @ ("s64" | "u64")] => {
            arity(m, &ops, 3)?;
            let c = if parts[0] == "add" { "Add64" } else { "MulLo64" };
            format!(
                "({c} {} {} {} {})",
                lty(t)?,
                reg(ops[0], "rd")?,
                reg(ops[1], "rd")?,
                reg(ops[2], "rd")?
            )
        }
        ["shl", "b64"] => {
            arity(m, &ops, 3)?;
            format!("(ShlB64 {} {} {})", reg(ops[0], "rd")?, reg(ops[1], "rd")?, src32(ops[2])?)
        }
        ["cvt", "s64", "s32"] | ["cvt", "u64", "u32"] => {
            arity(m, &ops, 2)?;
            let c = if parts[1] == "s64" { "CvtS64S32" } else { "CvtU64U32" };
            format!("({c} {} {})", reg(ops[0], "rd")?, reg(ops[1], "r")?)
        }
        ["setp", c, t] => {
            arity(m, &ops, 3)?;
            format!(
                "(Setp32 {} {} {} {} {})",
                cmp(c)?,
                ity(t)?,
                reg(ops[0], "p")?,
                src32(ops[1])?,
                src32(ops[2])?
            )
        }
        ["and", "pred"] => {
            arity(m, &ops, 3)?;
            format!("(AndPred {} {} {})", reg(ops[0], "p")?, reg(ops[1], "p")?, reg(ops[2], "p")?)
        }
        ["ld", "global", "u32"] | ["ld", "global", "s8"] => {
            arity(m, &ops, 2)?;
            let c = if parts[2] == "u32" { "LdGlobalU32" } else { "LdGlobalS8" };
            format!("({c} {} {})", reg(ops[0], "r")?, addr(ops[1])?)
        }
        ["st", "global", "u64"] => {
            arity(m, &ops, 2)?;
            format!("(StGlobalU64 {} {})", addr(ops[0])?, reg(ops[1], "rd")?)
        }
        ["bra"] => {
            arity(m, &ops, 1)?;
            if !label_name(ops[0]) {
                return Err(format!("branch target `{}` is not a $label", ops[0]));
            }
            format!("(Bra {})", coq_string(ops[0]))
        }
        _ => return Err(format!("instruction `{m}` is not in the PTX subset")),
    };
    Ok(term)
}

/// One body line (after its four spaces) as a `PtxSubset.line` term.
fn body_line(text: &str) -> Result<String, String> {
    if let Some(c) = text.strip_prefix("// ") {
        return Ok(format!("Note {}", coq_string(c)));
    }
    if let Some(l) = text.strip_suffix(':') {
        if !label_name(l) {
            return Err(format!("label `{l}` is not $name"));
        }
        return Ok(format!("Label {}", coq_string(l)));
    }
    let (guard, rest) = if let Some(r) = text.strip_prefix("@!") {
        let (p, rest) = r.split_once(' ').ok_or("a guard with no instruction")?;
        (format!("(GIfNot {})", reg(p, "p")?), rest)
    } else if let Some(r) = text.strip_prefix('@') {
        let (p, rest) = r.split_once(' ').ok_or("a guard with no instruction")?;
        (format!("(GIf {})", reg(p, "p")?), rest)
    } else {
        ("Always".to_string(), text)
    };
    Ok(format!("Ins {guard} {}", instruction(rest)?))
}

pub(crate) struct Cursor<'a> {
    pub(crate) lines: Vec<&'a str>,
    pub(crate) i: usize,
}

impl<'a> Cursor<'a> {
    /// The next line and its 1-based number.
    pub(crate) fn next(&mut self, what: &str) -> Result<(usize, &'a str), String> {
        let l = self
            .lines
            .get(self.i)
            .copied()
            .ok_or_else(|| format!("the text ends before {what}"))?;
        self.i += 1;
        Ok((self.i, l))
    }
}

/// A line's refusal, with its 1-based number.
pub(crate) fn fail(n: usize, msg: String) -> String {
    format!("line {n}: {msg}")
}

/// The text's lines, if it is plain ASCII ending in a line feed.
pub(crate) fn text_lines(ptx: &str) -> Result<Cursor<'_>, String> {
    if let Some(b) = ptx.bytes().find(|&b| !(b == b'\n' || (32..127).contains(&b))) {
        return Err(format!(
            "byte {b:#04x} is not printable ASCII or a line feed; the subset's text is plain ASCII"
        ));
    }
    let body = ptx
        .strip_suffix('\n')
        .ok_or("the text does not end in a line feed")?;
    Ok(Cursor { lines: body.split('\n').collect(), i: 0 })
}

/// `.version`, `.target`, `.address_size` and the blank line after them:
/// `(major, minor, target, address size)`.
pub(crate) fn read_head<'a>(cur: &mut Cursor<'a>) -> Result<(u64, u64, &'a str, u64), String> {
    let (_, l) = cur.next(".version")?;
    let v = l.strip_prefix(".version ").ok_or_else(|| fail(1, "expected `.version X.Y`".into()))?;
    let (maj, min) = v.split_once('.').ok_or_else(|| fail(1, "expected `.version X.Y`".into()))?;
    let (maj, min) = (number(maj, "version")?, number(min, "version")?);

    let (_, l) = cur.next(".target")?;
    let target = l.strip_prefix(".target ").ok_or_else(|| fail(2, "expected `.target`".into()))?;
    if target.is_empty() || !target.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_') {
        return Err(fail(2, format!("target `{target}` is not one plain word")));
    }
    let (_, l) = cur.next(".address_size")?;
    let asz = l
        .strip_prefix(".address_size ")
        .ok_or_else(|| fail(3, "expected `.address_size`".into()))?;
    let asz = number(asz, "address size")?;
    if cur.next("a blank line")?.1 != "" {
        return Err(fail(4, "expected a blank line".into()));
    }
    Ok((maj, min, target, asz))
}

/// `.visible .entry NAME(`
pub(crate) fn read_entry(n: usize, l: &str) -> Result<&str, String> {
    let name = l
        .strip_prefix(".visible .entry ")
        .and_then(|r| r.strip_suffix('('))
        .ok_or_else(|| fail(n, "expected `.visible .entry NAME(`".into()))?;
    if !ident(name) {
        return Err(fail(n, format!("kernel name `{name}` is not an identifier")));
    }
    Ok(name)
}

/// The parameters up to `)`, as `(PU64 | PB32, name)`.
pub(crate) fn read_params(cur: &mut Cursor) -> Result<Vec<(&'static str, String)>, String> {
    let mut params = Vec::new();
    loop {
        let (n, l) = cur.next("`)`")?;
        if l == ")" {
            break;
        }
        let p = l
            .strip_prefix("    .param .")
            .ok_or_else(|| fail(n, format!("expected a parameter or `)`, found `{l}`")))?;
        let (ty, rest) = p.split_once(' ').ok_or_else(|| fail(n, "a parameter with no name".into()))?;
        let ty = match ty {
            "u64" => "PU64",
            "b32" => "PB32",
            _ => return Err(fail(n, format!("parameter type `.{ty}` is not .u64 or .b32"))),
        };
        let (pname, comma) = match rest.strip_suffix(',') {
            Some(r) => (r, true),
            None => (rest, false),
        };
        if !ident(pname) {
            return Err(fail(n, format!("parameter name `{pname}` is not an identifier")));
        }
        params.push((ty, pname.to_string(), comma, n));
    }
    // Every parameter line but the last ends in a comma; the printer writes it so.
    for (k, (_, _, comma, n)) in params.iter().enumerate() {
        if *comma != (k + 1 < params.len()) {
            return Err(fail(*n, "a comma where the printer writes none, or none where it writes one".into()));
        }
    }
    Ok(params.into_iter().map(|(ty, p, _, _)| (ty, p)).collect())
}

/// The comments and the optional `.maxnreg` up to `{`.
pub(crate) fn read_notes(cur: &mut Cursor) -> Result<(Vec<String>, Option<u64>), String> {
    let mut notes = Vec::new();
    let mut maxnreg = None;
    loop {
        let (n, l) = cur.next("`{`")?;
        if let Some(c) = l.strip_prefix("    // ") {
            if maxnreg.is_some() {
                return Err(fail(n, "a comment after .maxnreg".into()));
            }
            notes.push(c.to_string());
        } else if let Some(m) = l.strip_prefix(".maxnreg ") {
            if maxnreg.is_some() {
                return Err(fail(n, "a second .maxnreg".into()));
            }
            maxnreg = Some(number(m, ".maxnreg")?);
        } else if l == "{" {
            break;
        } else {
            return Err(fail(n, format!("expected a comment, `.maxnreg` or `{{`, found `{l}`")));
        }
    }
    Ok((notes, maxnreg))
}

/// The register declarations up to the blank line, as `PtxSubset.decl` terms.
pub(crate) fn read_decls(cur: &mut Cursor) -> Result<Vec<String>, String> {
    let mut decls = Vec::new();
    loop {
        let (n, l) = cur.next("the blank line before the body")?;
        if l.is_empty() {
            break;
        }
        let d = l
            .strip_prefix("    .reg .")
            .and_then(|r| r.strip_suffix(">;"))
            .ok_or_else(|| fail(n, format!("expected a register declaration, found `{l}`")))?;
        let (c, count) = if let Some(c) = d.strip_prefix("b32 %r<") {
            ("DeclB32", c)
        } else if let Some(c) = d.strip_prefix("f32 %f<") {
            ("DeclF32", c)
        } else if let Some(c) = d.strip_prefix("b64 %rd<") {
            ("DeclB64", c)
        } else if let Some(c) = d.strip_prefix("pred %p<") {
            ("DeclPred", c)
        } else {
            return Err(fail(n, format!("register declaration `{l}` is not in the subset")));
        };
        decls.push(format!("{c} {}", number(count, "register count")?));
    }
    Ok(decls)
}

/// The whole kernel as a `PtxSubset.kernel` term.
pub fn kernel_term(ptx: &str) -> Result<String, String> {
    let mut cur = text_lines(ptx)?;
    let (maj, min, target, asz) = read_head(&mut cur)?;
    let (n, l) = cur.next(".entry")?;
    let name = read_entry(n, l)?;
    let params = read_params(&mut cur)?;
    let (notes, maxnreg) = read_notes(&mut cur)?;
    let decls = read_decls(&mut cur)?;

    let mut body_terms = Vec::new();
    loop {
        let (n, l) = cur.next("`}`")?;
        if l == "}" {
            break;
        }
        let text = l
            .strip_prefix("    ")
            .filter(|t| !t.starts_with(' '))
            .ok_or_else(|| fail(n, format!("a body line is indented by exactly four spaces: `{l}`")))?;
        body_terms.push(body_line(text).map_err(|e| fail(n, e))?);
    }
    if cur.i != cur.lines.len() {
        return Err(fail(cur.i + 1, "text after the closing `}`".into()));
    }

    let mut t = String::new();
    let _ = writeln!(t, "{{|");
    let _ = writeln!(t, "  k_version := ({maj}%nat, {min}%nat);");
    let _ = writeln!(t, "  k_target := {};", coq_string(target));
    let _ = writeln!(t, "  k_address_size := {asz}%nat;");
    let _ = writeln!(t, "  k_name := {};", coq_string(name));
    let ps: Vec<String> =
        params.iter().map(|(ty, p)| format!("({ty}, {})", coq_string(p))).collect();
    let _ = writeln!(t, "  k_params := [{}];", ps.join("; "));
    let ns: Vec<String> = notes.iter().map(|c| format!("    {}", coq_string(c))).collect();
    if ns.is_empty() {
        let _ = writeln!(t, "  k_notes := [];");
    } else {
        let _ = writeln!(t, "  k_notes := [\n{}];", ns.join(";\n"));
    }
    match maxnreg {
        Some(m) => {
            let _ = writeln!(t, "  k_maxnreg := Some {m}%nat;");
        }
        None => {
            let _ = writeln!(t, "  k_maxnreg := None;");
        }
    }
    let _ = writeln!(t, "  k_decls := [{}];", decls.join("; "));
    let _ = writeln!(t, "  k_body := [\n    {}\n  ]", body_terms.join(";\n    "));
    let _ = write!(t, "|}}");
    Ok(t)
}

/// The whole `.v` file: the kernel, its text, and the two theorems.
///
/// `def` names the Coq definitions (`<def>`, `<def>_text`,
/// `<def>_is_well_formed`, `<def>_prints_back`); `doc` is the file's opening
/// comment, written by the caller.
pub fn proof_file(def: &str, ptx: &str, doc: &str) -> Result<String, String> {
    file_about(def, ptx, doc, &kernel_term(ptx)?, "PtxSubset")
}

/// [`proof_file`] for a term of the syntax in `<syntax>.v`, which defines
/// `kernel`, `wf_kernel` and `print_kernel`.
pub(crate) fn file_about(def: &str, ptx: &str, doc: &str, term: &str, syntax: &str) -> Result<String, String> {
    if !ident(def) {
        return Err(format!("`{def}` is not a Coq identifier"));
    }
    if doc.contains("*)") {
        return Err("the opening comment may not contain `*)`".into());
    }
    let mut f = String::new();
    let _ = writeln!(f, "(** {doc} *)");
    let _ = writeln!(f);
    let _ = writeln!(f, "From Stdlib Require Import ZArith List String.");
    let _ = writeln!(f, "Require Import {syntax}.");
    let _ = writeln!(f, "Import ListNotations.");
    let _ = writeln!(f, "Local Open Scope string_scope.");
    let _ = writeln!(f);
    let _ = writeln!(f, "Definition {def} : kernel := {term}.");
    let _ = writeln!(f);
    let _ = writeln!(f, "(** The emitted file, byte for byte. *)");
    let _ = writeln!(f, "Definition {def}_text : string :=\n{}.", coq_string(ptx));
    let _ = writeln!(f);
    let _ = writeln!(f, "Theorem {def}_is_well_formed : wf_kernel {def} = true.");
    let _ = writeln!(f, "Proof. vm_compute. reflexivity. Qed.");
    let _ = writeln!(f);
    let _ = writeln!(f, "Theorem {def}_prints_back : print_kernel {def} = {def}_text.");
    let _ = writeln!(f, "Proof. vm_compute. reflexivity. Qed.");
    let _ = writeln!(f);
    let _ = writeln!(f, "Print Assumptions {def}_is_well_formed.");
    let _ = writeln!(f, "Print Assumptions {def}_prints_back.");
    Ok(f)
}

/// The text of `<def>_text` in a file [`proof_file`] wrote, read back with
/// nothing but Coq's literal rule. Tests use it to check the literal is the
/// emitted file without going through [`kernel_term`].
pub fn text_literal(file: &str, def: &str) -> Option<String> {
    let head = format!("Definition {def}_text : string :=\n\"");
    let start = file.find(&head)? + head.len();
    let bytes = file.as_bytes();
    let mut out = Vec::new();
    let mut j = start;
    while j < bytes.len() {
        if bytes[j] == b'"' {
            if bytes.get(j + 1) == Some(&b'"') {
                out.push(b'"');
                j += 2;
                continue;
            }
            return String::from_utf8(out).ok();
        }
        out.push(bytes[j]);
        j += 1;
    }
    None
}
