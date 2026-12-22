//! Reads the PTX of an int8 GEMM into a term of `proofs/PtxBlock.v`.
//!
//! [`crate::ptx_coq`] does this for `exact_pv`, one thread at a time and with
//! 17 instruction forms. The staged int8 GEMM (`src/ptx_emitter/int8_staged_gemm.rs`)
//! uses shared memory, barriers, `cp.async`, `ldmatrix`, `mma` and atomic adds,
//! which `PtxBlock.v` describes. This module reads every form Y writes for an
//! unscaled int8 GEMM on sm_80 and later, of any shape. It refuses the rest by
//! name: the scaled form (float scales) and the sm_75 one (`mma.m8n8k16`).
//!
//! Like [`crate::ptx_coq`], this reader is NOT trusted. The file it writes
//! states that Coq's printer turns the term back into the exact bytes that
//! were read, and `coqc` refuses the file if a reading was wrong.

use std::fmt::Write as _;

use crate::ptx_coq::{
    arity, coq_string, fail, file_about, ident, label_name, number, read_decls, read_entry, read_head,
    read_notes, read_params, reg, text_lines,
};

/// A 32-bit source: a `%r` register or an immediate below 2^32.
fn src(s: &str) -> Result<String, String> {
    if s.starts_with('%') {
        return Ok(format!("(R {})", reg(s, "r")?));
    }
    Ok(format!("(I {})", immediate(s, 1 << 32)?))
}

fn immediate(s: &str, limit: u64) -> Result<u64, String> {
    let k = number(s, "immediate")?;
    if k >= limit {
        return Err(format!("immediate `{s}` is {limit} or more"));
    }
    Ok(k)
}

/// `[%r<n>+<o>]` or `[%rd<n>+<o>]`, as the register and the offset.
fn address(s: &str, class: &str) -> Result<String, String> {
    let (r, o) = s
        .strip_prefix('[')
        .and_then(|r| r.strip_suffix(']'))
        .and_then(|r| r.split_once('+'))
        .ok_or_else(|| format!("`{s}` is not an address [%{class}N+offset]"))?;
    Ok(format!("{} {}", reg(r, class)?, immediate(o, 1 << 31)?))
}

/// `[%rd<n>]`
fn plain_address(s: &str) -> Result<u64, String> {
    let r = s
        .strip_prefix('[')
        .and_then(|r| r.strip_suffix(']'))
        .ok_or_else(|| format!("`{s}` is not an address [%rdN]"))?;
    reg(r, "rd")
}

/// `{%r1,%r2,...}` with exactly `n` registers, as a Coq tuple.
fn regs(s: &str, n: usize, sep: &str) -> Result<String, String> {
    let inner = s
        .strip_prefix('{')
        .and_then(|r| r.strip_suffix('}'))
        .ok_or_else(|| format!("`{s}` is not a {{list}} of registers"))?;
    let rs = inner.split(sep).map(|r| reg(r, "r")).collect::<Result<Vec<_>, _>>()?;
    if rs.len() != n {
        return Err(format!("`{s}` has {} registers, not {n}", rs.len()));
    }
    Ok(format!("({})", rs.iter().map(u64::to_string).collect::<Vec<_>>().join(", ")))
}

fn sreg(s: &str) -> Option<&'static str> {
    Some(match s {
        "%tid.x" => "TidX",
        "%ntid.x" => "NtidX",
        "%ntid.y" => "NtidY",
        "%ntid.z" => "NtidZ",
        "%ctaid.x" => "CtaidX",
        "%ctaid.y" => "CtaidY",
        "%ctaid.z" => "CtaidZ",
        "%nctaid.x" => "NctaidX",
        "%nctaid.y" => "NctaidY",
        "%nctaid.z" => "NctaidZ",
        _ => return None,
    })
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

fn bin(m: &str) -> Option<&'static str> {
    Some(match m {
        "add.u32" => "Add",
        "sub.u32" => "Sub",
        "mul.lo.u32" => "MulLo",
        "mul.hi.u32" => "MulHi",
        "div.u32" => "Div",
        "rem.u32" => "Rem",
        "min.u32" => "Min",
        "and.b32" => "And",
        "xor.b32" => "Xor",
        "shl.b32" => "Shl",
        "shr.u32" => "Shr",
        _ => return None,
    })
}

/// Operands, split at `, ` outside braces (`{%r1, %r2}` is one operand).
fn operands(s: &str) -> Vec<&str> {
    let (mut out, mut depth, mut from) = (Vec::new(), 0i32, 0);
    let b = s.as_bytes();
    for i in 0..b.len() {
        match b[i] {
            b'{' => depth += 1,
            b'}' => depth -= 1,
            b',' if depth == 0 && b.get(i + 1) == Some(&b' ') => {
                out.push(&s[from..i]);
                from = i + 2;
            }
            _ => {}
        }
    }
    out.push(&s[from..]);
    out
}

/// One instruction (without its guard) as a `PtxBlock.op` term. `shared` is
/// the shared symbol the text declares.
fn instruction(text: &str, shared: Option<&str>) -> Result<String, String> {
    match text {
        "trap;" => return Ok("Trap".into()),
        "ret;" => return Ok("Ret".into()),
        "cp.async.commit_group;" => return Ok("CpCommit".into()),
        "cp.async.wait_all;" => return Ok("CpWaitAll".into()),
        "bar.sync 0;" => return Ok("BarSync".into()),
        _ => {}
    }
    let body = text.strip_suffix(';').ok_or_else(|| format!("`{text}` does not end in `;`"))?;
    let (m, rest) = body.split_once(' ').ok_or_else(|| format!("`{text}` has no operands"))?;
    let ops = operands(rest);
    if let Some(b) = bin(m) {
        arity(m, &ops, 3)?;
        return Ok(format!("(Bin {b} {} {} {})", reg(ops[0], "r")?, src(ops[1])?, src(ops[2])?));
    }
    Ok(match m {
        "ld.param.u64" => {
            arity(m, &ops, 2)?;
            let p = ops[1]
                .strip_prefix('[')
                .and_then(|r| r.strip_suffix(']'))
                .filter(|p| ident(p))
                .ok_or_else(|| format!("`{}` is not a parameter [name]", ops[1]))?;
            format!("(LdParam {} {})", reg(ops[0], "rd")?, coq_string(p))
        }
        "cvta.to.global.u64" => {
            arity(m, &ops, 2)?;
            format!("(CvtaGlobal {} {})", reg(ops[0], "rd")?, reg(ops[1], "rd")?)
        }
        "mov.u32" => {
            arity(m, &ops, 2)?;
            let d = reg(ops[0], "r")?;
            if let Some(s) = sreg(ops[1]) {
                format!("(MovSreg {d} {s})")
            } else if ident(ops[1]) {
                if shared != Some(ops[1]) {
                    return Err(format!("`{}` is not the shared symbol the text declares", ops[1]));
                }
                format!("(MovSym {d} {})", coq_string(ops[1]))
            } else {
                format!("(Mov {d} {})", src(ops[1])?)
            }
        }
        "mov.b32" => {
            arity(m, &ops, 2)?;
            format!("(MovB {} {})", reg(ops[0], "r")?, immediate(ops[1], 1 << 32)?)
        }
        "mad.lo.u32" => {
            arity(m, &ops, 4)?;
            format!("(MadLo {} {} {} {})", reg(ops[0], "r")?, src(ops[1])?, src(ops[2])?, src(ops[3])?)
        }
        "selp.u32" => {
            arity(m, &ops, 4)?;
            format!("(Selp {} {} {} {})", reg(ops[0], "r")?, src(ops[1])?, src(ops[2])?, reg(ops[3], "p")?)
        }
        "mul.wide.u32" => {
            arity(m, &ops, 3)?;
            format!("(MulWide {} {} {})", reg(ops[0], "rd")?, src(ops[1])?, src(ops[2])?)
        }
        "cvt.u64.u32" => {
            arity(m, &ops, 2)?;
            format!("(CvtU64 {} {})", reg(ops[0], "rd")?, reg(ops[1], "r")?)
        }
        "add.s64" => {
            arity(m, &ops, 3)?;
            format!("(AddS64 {} {} {})", reg(ops[0], "rd")?, reg(ops[1], "rd")?, reg(ops[2], "rd")?)
        }
        "and.pred" => {
            arity(m, &ops, 3)?;
            format!("(AndPred {} {} {})", reg(ops[0], "p")?, reg(ops[1], "p")?, reg(ops[2], "p")?)
        }
        "bra" => {
            arity(m, &ops, 1)?;
            if !label_name(ops[0]) {
                return Err(format!("branch target `{}` is not a $label", ops[0]));
            }
            format!("(Bra {})", coq_string(ops[0]))
        }
        "cp.async.cg.shared.global" => {
            arity(m, &ops, 4)?;
            if ops[2] != "16" {
                return Err(format!("a copy of `{}` bytes, not 16", ops[2]));
            }
            format!("(CpAsync {} {} {})", address(ops[0], "r")?, address(ops[1], "rd")?, reg(ops[3], "r")?)
        }
        "cp.async.wait_group" => {
            arity(m, &ops, 1)?;
            format!("(CpWaitGroup {})", number(ops[0], "group count")?)
        }
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16" => {
            arity(m, &ops, 2)?;
            format!("(LdMatrix {} {})", regs(ops[0], 4, ",")?, address(ops[1], "r")?)
        }
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32" => {
            arity(m, &ops, 4)?;
            format!(
                "(Mma {} {} {} {})",
                regs(ops[0], 4, ",")?,
                regs(ops[1], 4, ",")?,
                regs(ops[2], 2, ",")?,
                regs(ops[3], 4, ",")?
            )
        }
        "st.global.v2.s32" => {
            arity(m, &ops, 2)?;
            let v = regs(ops[1], 2, ", ")?;
            let (v, w) = v[1..v.len() - 1].split_once(", ").expect("two registers");
            format!("(StV2 {} {v} {w})", address(ops[0], "rd")?)
        }
        "red.global.add.s32" => {
            arity(m, &ops, 2)?;
            format!("(RedAdd {} {})", address(ops[0], "rd")?, reg(ops[1], "r")?)
        }
        "ld.global.u32" => {
            arity(m, &ops, 2)?;
            format!("(LdGlobalU32 {} {})", reg(ops[0], "r")?, plain_address(ops[1])?)
        }
        "st.global.u64" => {
            arity(m, &ops, 2)?;
            format!("(StGlobalU64 {} {})", plain_address(ops[0])?, reg(ops[1], "rd")?)
        }
        _ => {
            if let Some(c) = m.strip_prefix("setp.").and_then(|r| r.strip_suffix(".u32")) {
                arity(m, &ops, 3)?;
                format!("(Setp {} {} {} {})", cmp(c)?, reg(ops[0], "p")?, src(ops[1])?, src(ops[2])?)
            } else if let Some(c) = m.strip_prefix("setp.").and_then(|r| r.strip_suffix(".u64")) {
                arity(m, &ops, 3)?;
                format!(
                    "(Setp64 {} {} {} {})",
                    cmp(c)?,
                    reg(ops[0], "p")?,
                    reg(ops[1], "rd")?,
                    immediate(ops[2], 1 << 63)?
                )
            } else {
                return Err(format!("instruction `{m}` is not in the block subset"));
            }
        }
    })
}

/// One body line as a `PtxBlock.line` term. This emitter starts a label at the
/// first column and indents everything else by four spaces.
fn body_line(l: &str, shared: Option<&str>) -> Result<String, String> {
    if let Some(name) = l.strip_suffix(':').filter(|_| !l.starts_with(' ')) {
        if !label_name(name) {
            return Err(format!("label `{name}` is not $name"));
        }
        return Ok(format!("Label {}", coq_string(name)));
    }
    let text = l
        .strip_prefix("    ")
        .filter(|t| !t.starts_with(' '))
        .ok_or_else(|| format!("a body line is a label or indented by exactly four spaces: `{l}`"))?;
    if let Some(c) = text.strip_prefix("// ") {
        return Ok(format!("Note {}", coq_string(c)));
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
    Ok(format!("Ins {guard} {}", instruction(rest, shared)?))
}

/// The whole kernel as a `PtxBlock.kernel` term.
pub fn kernel_term(ptx: &str) -> Result<String, String> {
    let mut cur = text_lines(ptx)?;
    let (maj, min, target, asz) = read_head(&mut cur)?;

    let (mut n, mut l) = cur.next(".entry")?;
    let mut shared = None;
    if let Some(d) = l.strip_prefix(".extern .shared .align ") {
        let (align, name) = d
            .strip_suffix("[];")
            .and_then(|d| d.split_once(" .b8 "))
            .ok_or_else(|| fail(n, "expected `.extern .shared .align N .b8 NAME[];`".into()))?;
        if !ident(name) {
            return Err(fail(n, format!("shared symbol `{name}` is not an identifier")));
        }
        shared = Some((number(align, "alignment")?, name));
        (n, l) = cur.next(".entry")?;
    }
    let name = read_entry(n, l)?;
    let params = read_params(&mut cur)?;
    if let Some((_, p)) = params.iter().find(|(ty, _)| *ty != "PU64") {
        return Err(format!("parameter `{p}` is not a .u64, the only kind an int8 GEMM takes"));
    }
    let (notes, maxnreg) = read_notes(&mut cur)?;
    let decls = read_decls(&mut cur)?;

    let mut body = Vec::new();
    loop {
        let (n, l) = cur.next("`}`")?;
        if l == "}" {
            break;
        }
        body.push(body_line(l, shared.map(|(_, s)| s)).map_err(|e| fail(n, e))?);
    }
    if cur.i != cur.lines.len() {
        return Err(fail(cur.i + 1, "text after the closing `}`".into()));
    }

    let list = |xs: Vec<String>, sep: &str| xs.join(sep);
    let mut t = String::new();
    let _ = writeln!(t, "{{|");
    let _ = writeln!(t, "  k_version := ({maj}%nat, {min}%nat);");
    let _ = writeln!(t, "  k_target := {};", coq_string(target));
    let _ = writeln!(t, "  k_address_size := {asz}%nat;");
    let _ = match shared {
        Some((a, s)) => writeln!(t, "  k_shared := Some ({a}%nat, {});", coq_string(s)),
        None => writeln!(t, "  k_shared := None;"),
    };
    let _ = writeln!(t, "  k_name := {};", coq_string(name));
    let _ = writeln!(
        t,
        "  k_params := [{}];",
        list(params.iter().map(|(_, p)| coq_string(p)).collect(), "; ")
    );
    let _ = writeln!(
        t,
        "  k_notes := [{}];",
        list(notes.iter().map(|c| format!("\n    {}", coq_string(c))).collect(), ";")
    );
    let _ = match maxnreg {
        Some(m) => writeln!(t, "  k_maxnreg := Some {m}%nat;"),
        None => writeln!(t, "  k_maxnreg := None;"),
    };
    let _ = writeln!(
        t,
        "  k_decls := [{}];",
        list(decls.iter().map(|d| format!("PtxSubset.{d}")).collect(), "; ")
    );
    let _ = writeln!(t, "  k_body := [\n    {}\n  ]", body.join(";\n    "));
    let _ = write!(t, "|}}");
    Ok(t)
}

/// The whole `.v` file about `ptx`; see [`crate::ptx_coq::proof_file`].
pub fn proof_file(def: &str, ptx: &str, doc: &str) -> Result<String, String> {
    file_about(def, ptx, doc, &kernel_term(ptx)?, "PtxBlock")
}
