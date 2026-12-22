//! The certificate `--emit-ptx` writes beside `exact_pv`'s PTX.
//!
//! `proofs/ExactPvPtxLaunch.v` proves, for every launch that meets a contract,
//! in every order the threads may run, that `exact_pv`'s PTX leaves the
//! source's sums in the output and changes nothing else. That theorem is about
//! a Coq term in the repository. The certificate carries it to the file a
//! compile just wrote: it holds that file as a string, the kernel as a term, a
//! proof that Coq prints the term back to the string byte for byte, a proof
//! that the term's parameters and body are the proved ones, and the theorem
//! stated for it.
//!
//! # What decides, and what is trusted
//!
//! This module only decides whether to WRITE a certificate. It compares the
//! parameters and the body it reads with those in `proofs/ExactPvPtx.v`, and `coqc`
//! checks the same thing again from the file. A mistake here can lose a
//! certificate or write one that `coqc` rejects; it cannot make a wrong one
//! pass. `tools/ptx_coq/check_certificate.py` checks a certificate against the
//! PTX file itself.
//!
//! The body has to be the proved one, line for line, and so do the declared
//! parameters: a driver fills them by position, so the same body with two of
//! them exchanged computes something else. The rest of the header (target,
//! comments, register counts) may differ, so the same source emitted for
//! another target is covered. Anything else named `exact_pv` gets no
//! certificate and a note saying why.

use crate::exact_gemm_certificate::{render_trust_boundary_of, Check, TrustItem};
use crate::ptx_coq;

/// The dependency root of the chain, whose exclusion list [`TRUST_BOUNDARY`]
/// mirrors (`tests/certificate_states_its_trust_boundary.rs`).
pub const CAPSTONE: &str = "proofs/ExactPvPtxLaunch.v";

/// The committed term the capstone is about, and the text it prints back to.
const PROVED: &str = include_str!("../proofs/ExactPvPtx.v");

/// The kernel's entry name. The theorem does not need it; it is how a compile
/// that gets no certificate is recognised as one that should have had one.
const ENTRY: &str = "exact_pv";

/// What the certificate does not prove. The first four items are the
/// capstone's own list; the rest lie below its model.
pub const TRUST_BOUNDARY: &[TrustItem] = &[
    TrustItem {
        claim: "That a GPU does with each instruction what `PtxSubset.exec` says.",
        because: "The meaning of the 17 instruction forms is written down from the PTX \
                  manual. It is compared with a GPU on each form and on this kernel, \
                  output byte by output byte, which is evidence and not a proof.",
        check: Check::Pinned("tests/ptx_semantics_gpu.rs"),
        stated_in: Some((CAPSTONE, "does with each instruction what")),
    },
    TrustItem {
        claim: "That a GPU's memory behaves like one whole instruction at a time, seen by \
                every thread at once.",
        because: "Real GPU memory promises less. The theorem's proof shows that no two \
                  threads touch the same byte with one of them storing, which is the case \
                  where the difference should not show; that it does not is assumed.",
        check: Check::Unchecked(
            "a formal PTX memory model in Coq, and a proof that a launch with no race \
             behaves on it as it does here",
        ),
        stated_in: Some((CAPSTONE, "one whole instruction at a time")),
    },
    TrustItem {
        claim: "That a launch meets `contract`, or that the driver gives the threads the \
                coordinates and parameters the theorem says.",
        because: "The shape, the pointers and the buffers are only known at the launch. The \
                  checked launchers (`verified_exact_pv` in Rust, `exact_pv_launch.py` in \
                  Python) refuse a launch that breaks the contract; a raw launch does not.",
        check: Check::Pinned("tests/exact_pv_launch_contract.rs"),
        stated_in: Some((CAPSTONE, "a caller's launch meets")),
    },
    TrustItem {
        claim: "That `source_sum` is what `tests/exact_pv.ysu` says.",
        because: "A person wrote it from the source. The compiler's front end is not in the \
                  chain: the theorem is about the PTX that came out.",
        check: Check::Unchecked(
            "a formal meaning of Y, and a proof that this source has the meaning \
             `source_sum` states",
        ),
        stated_in: Some((CAPSTONE, "[source_sum] is what")),
    },
    TrustItem {
        claim: "`ptxas`, or the compiler inside the driver, which turns this PTX into the \
                code the GPU runs. Both are closed source and NOT covered by anything above.",
        because: "Every proof here stops at the PTX. One translation has been validated: \
                  `ptxas -O1` for sm_89, with assumptions of its own, and the checked \
                  launchers load only that machine code. Any other translation of this file \
                  is trusted.",
        check: Check::Unchecked(
            "validating the translation that is run, as `tools/ptxas_tval/` does for \
             `ptxas -O1` on sm_89 (`exact_pv_artifact.py build`)",
        ),
        stated_in: None,
    },
    TrustItem {
        claim: "That the PTX file on disk is the text in this file.",
        because: "Coq cannot read the PTX file; it checks the string below. Something else \
                  has to compare the two.",
        check: Check::Pinned("tools/ptx_coq/check_certificate.py"),
        stated_in: None,
    },
    TrustItem {
        claim: "Rocq's kernel, and the `coqc` that checks this file.",
        because: "A proof is worth what its checker is worth.",
        check: Check::Pinned("tests/proofs_are_checked.rs"),
        stated_in: None,
    },
    TrustItem {
        claim: "The GPU, and the driver that loads and launches the code.",
        because: "Below every model here.",
        check: Check::Unchecked(
            "nothing available: this is the floor, and naming it is what makes the list end",
        ),
        stated_in: None,
    },
];

/// What a compile gets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// The `.v` to write beside the PTX.
    Certificate(String),
    /// The PTX has a kernel named `exact_pv` that is not the proved one, or
    /// that the reader cannot read; the string says which.
    None(String),
    /// Nothing in the PTX claims to be this kernel.
    NotThisKernel,
}

/// The body of a kernel term `ptx_coq::kernel_term` wrote, one line each.
fn body_lines(term: &str) -> Vec<&str> {
    term.split_once("  k_body := [\n")
        .and_then(|(_, r)| r.split_once("\n  ]\n|}"))
        .map(|(b, _)| b.split(";\n").map(str::trim).collect())
        .unwrap_or_default()
}

/// The declared parameters of a kernel term, as `kernel_term` writes them.
fn params_line(term: &str) -> &str {
    term.split_once("  k_params := ")
        .and_then(|(_, r)| r.split_once(";\n"))
        .map(|(p, _)| p)
        .unwrap_or_default()
}

/// The proved parameters and body, read from the committed text with the same
/// reader.
fn proved_kernel() -> Result<(String, Vec<String>), String> {
    let text = ptx_coq::text_literal(PROVED, "exact_pv")
        .ok_or("proofs/ExactPvPtx.v does not hold the proved PTX")?;
    let term = ptx_coq::kernel_term(&text)?;
    let body: Vec<String> = body_lines(&term).iter().map(|l| l.to_string()).collect();
    if body.is_empty() {
        return Err("proofs/ExactPvPtx.v holds an empty kernel".into());
    }
    let params = params_line(&term).to_string();
    if !params.contains("P_0") {
        return Err("proofs/ExactPvPtx.v holds a kernel with no parameters".into());
    }
    Ok((params, body))
}

fn has_this_entry(ptx: &str) -> bool {
    ptx.split(".entry").skip(1).any(|r| {
        r.trim_start()
            .strip_prefix(ENTRY)
            .is_some_and(|r| r.trim_start().starts_with('('))
    })
}

/// Decide, and render the certificate if the PTX is the proved kernel.
///
/// `source` is what the header names as the source, `stem` the certificate's
/// file name without `.v`.
pub fn for_ptx(ptx: &str, source: &str, stem: &str) -> Outcome {
    let named = has_this_entry(ptx);
    let refuse = |why: String| if named { Outcome::None(why) } else { Outcome::NotThisKernel };
    let term = match ptx_coq::kernel_term(ptx) {
        Ok(t) => t,
        Err(e) => return refuse(format!("the PTX is outside what the proof's reader accepts: {e}")),
    };
    let (params, proved) = match proved_kernel() {
        Ok(k) => k,
        Err(e) => return refuse(e),
    };
    if params_line(&term) != params {
        return refuse(format!(
            "its parameters are not the ones {CAPSTONE} is about: it declares {} where the \
             proved kernel declares {params}",
            params_line(&term),
        ));
    }
    let body = body_lines(&term);
    if body.len() != proved.len() || body.iter().zip(&proved).any(|(a, b)| a != b) {
        let at = body.iter().zip(&proved).position(|(a, b)| a != b).unwrap_or(body.len().min(proved.len()));
        let show = |l: Option<&str>| l.map_or("nothing".to_string(), |l| format!("`{l}`"));
        return refuse(format!(
            "its body is not the one {CAPSTONE} is about; at body line {} it has {} where the \
             proved kernel has {}",
            at + 1,
            show(body.get(at).copied()),
            show(proved.get(at).map(String::as_str)),
        ));
    }
    match render(ptx, source, stem) {
        Ok(text) => Outcome::Certificate(text),
        Err(e) => refuse(e),
    }
}

/// A source name inside a Coq comment: a quote or `*)` there would open a
/// string or close the comment.
fn plain(source: &str) -> String {
    source
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || " ._/-+,=<>".contains(c) { c } else { '?' })
        .collect()
}

fn render(ptx: &str, source: &str, stem: &str) -> Result<String, String> {
    let trust = render_trust_boundary_of(TRUST_BOUNDARY);
    let doc = format!(
        "* EXACT_PV CERTIFICATE - GENERATED BY THE Y COMPILER, DO NOT EDIT.

    Source      : {source}
    Kernel      : [emitted] below, the PTX this compile wrote
    Proofs      : {CAPSTONE} and what it requires

    WHAT THIS PROVES, once [coqc] accepts it:

    - [emitted_prints_back]: Coq's printer turns [emitted] into
      [emitted_text] byte for byte, so the program that read the PTX is not
      trusted.
    - [emitted_params_are_the_proved_ones], [emitted_body_is_the_proved_one]:
      its parameters, in this order, and its body are the ones the
      repository's theorem is about.
    - [this_ptx_computes_the_source_sums]: for every launch that meets
      [contract], in every order the threads may run, no thread faults, the
      launch ends, every output element is the source's sum, and no byte
      outside the output has changed.

    WHAT IS NOT PROVED, and what checks it:

{trust}
    Check with, from the repository's root:

    <<  python3 tools/ptx_coq/check_certificate.py {stem}.v <the .ptx>  >>

    which compares [emitted_text] with the PTX file, runs [coqc], and states
    the theorem again by itself.  [coqc] alone, with the proofs compiled:

    <<  coqc -Q <dir with proofs/*.v> \"\" {stem}.v  >>",
        source = plain(source),
    );
    let mut f = ptx_coq::proof_file("emitted", ptx, &doc)?;
    f.push_str(THEOREMS);
    Ok(f)
}

/// The part of the certificate that is the same for every compile.
const THEOREMS: &str = r#"
Require Import PtxThreads ExactPvPtx ExactPvPtxLaunch.
Local Open Scope Z_scope.

(** The parameters are the proved ones, in the same order: a driver fills them
    by position. *)
Theorem emitted_params_are_the_proved_ones : k_params emitted = k_params exact_pv.
Proof. reflexivity. Qed.

(** And so is the body.  (The rest of the header may differ: nothing a thread
    does depends on it.) *)
Theorem emitted_body_is_the_proved_one : k_body emitted = k_body exact_pv.
Proof. reflexivity. Qed.

(** THE CERTIFICATE. *)
Theorem this_ptx_computes_the_source_sums : forall L, contract L ->
  (* no thread ever faults; *)
  (forall n M i why, ran emitted L n M -> (i < thread_count L)%nat ->
     step emitted (env_of emitted L i) (on (threads M i) (shared M)) <> Fault why)
  (* no order runs forever, and one runs to the end; *)
  /\ (forall n M, ran emitted L n M -> (n <= thread_count L * thread_steps L)%nat)
  /\ (exists M, ran emitted L (thread_count L * thread_steps L) M /\ ended emitted L M)
  (* at the end of any order the output holds the source's sums, and no other
     byte has changed. *)
  /\ (forall n M, ran emitted L n M -> ended emitted L M ->
       (forall b q d, 0 <= b < B L -> 0 <= q < Q L -> 0 <= d < D L ->
          int64_at (shared M) (Out_ptr L + 8 * ((b * Q L + q) * D L + d))
            = Some (source_sum L b q d))
       /\ (forall x, ~ (Out_ptr L <= x < Out_ptr L + 8 * (B L * Q L * D L)) ->
             shared M x = before L x)).
Proof.
  exact (exact_pv_computes_the_source_sums emitted
           emitted_params_are_the_proved_ones emitted_body_is_the_proved_one).
Qed.

Print Assumptions emitted_params_are_the_proved_ones.
Print Assumptions emitted_body_is_the_proved_one.
Print Assumptions this_ptx_computes_the_source_sums.
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn proved_ptx() -> String {
        ptx_coq::text_literal(PROVED, "exact_pv").expect("the committed text")
    }

    #[test]
    fn the_proved_kernel_gets_a_certificate_and_a_changed_one_does_not() {
        let ptx = proved_ptx();
        assert!(matches!(for_ptx(&ptx, "s", "c"), Outcome::Certificate(_)));
        // The header may change ...
        let line = ptx.lines().find(|l| l.starts_with(".target ")).expect("a target");
        assert_ne!(line, ".target sm_80");
        let other = ptx.replacen(line, ".target sm_80", 1).replacen("    // [ADV", "    // [adv", 1);
        assert!(other.contains(".target sm_80\n") && other.contains("// [adv"));
        assert!(matches!(for_ptx(&other, "s", "c"), Outcome::Certificate(_)));
        // ... the body may not, down to one register or one comment line.
        for (find, with, line) in [
            ("add.s32 %r17, %r11, %r14;", "add.s32 %r17, %r11, %r13;", 26),
            ("setp.ge.s32 %p0, %r14, %r15;", "setp.ge.u32 %p0, %r14, %r15;", 23),
            ("    // for t in ...\n", "", 19),
        ] {
            let bent = ptx.replacen(find, with, 1);
            assert_ne!(bent, ptx, "`{find}` is not in the proved PTX");
            match for_ptx(&bent, "s", "c") {
                Outcome::None(why) => assert!(why.contains(&format!("at body line {line} ")), "{why}"),
                o => panic!("`{with}`: {o:?}"),
            }
        }
        // Two parameters of the same type exchanged: the body is the same.
        let swapped = ptx.replacen("P_0,", "@,", 1).replacen("V_1,", "P_0,", 1).replacen("@,", "V_1,", 1);
        assert_ne!(swapped, ptx);
        assert!(matches!(for_ptx(&swapped, "s", "c"), Outcome::None(w) if w.contains("its parameters are not")));
        // A kernel cut short, and one with a line more.
        let short = ptx.replacen("    @%p9 st.global.u64 [%rd16], %rd3;\n", "", 1);
        assert!(matches!(for_ptx(&short, "s", "c"), Outcome::None(w) if w.contains("it has nothing")));
        let long = ptx.replacen("[%rd16], %rd3;\n", "[%rd16], %rd3;\n    mov.u64 %rd3, %rd2;\n", 1);
        assert!(matches!(for_ptx(&long, "s", "c"), Outcome::None(w) if w.contains("proved kernel has nothing")));
    }

    #[test]
    fn only_a_kernel_called_exact_pv_gets_a_note() {
        let ptx = proved_ptx();
        let bent = ptx.replacen("add.s32 %r17", "add.u32 %r17", 1);
        assert!(matches!(for_ptx(&bent, "s", "c"), Outcome::None(_)));
        assert_eq!(for_ptx(&bent.replacen("exact_pv(", "exact_pv2(", 1), "s", "c"), Outcome::NotThisKernel);
        assert_eq!(for_ptx(".version 7.8\n", "s", "c"), Outcome::NotThisKernel);
        // Unreadable, and called exact_pv: a note, whatever else is there.
        let two = format!("{ptx}\n.visible .entry other() {{ ret; }}\n");
        assert!(matches!(for_ptx(&two, "s", "c"), Outcome::None(_)));
    }

    #[test]
    fn a_source_name_cannot_end_the_comment() {
        let Outcome::Certificate(c) = for_ptx(&proved_ptx(), "a\" *) Admitted. (* b", "c") else {
            panic!("no certificate")
        };
        assert!(c.contains("a? ?? Admitted. ?? b"), "{}", &c[..400]);
    }
}
