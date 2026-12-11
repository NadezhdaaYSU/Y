//! Empty proofs (2026-12-10): a loop invariant z3 accepted only because the
//! facts its proof starts from contradict each other. Such a proof holds
//! whatever the invariant says - `@invariant(i == 99)` would pass as well -
//! so it checks nothing. The code it covers runs only where those facts hold
//! (a loop that never runs, a range no value lies in), so it is no wrong
//! answer, but `@safe` read as "proved" where nothing was.
//!
//! After every accepted proof the type checker asks z3 two more questions, in
//! one run for the whole program: do the facts alone contradict each other
//! (then the proof is EMPTY, and z3's unsat core names the facts that clash),
//! and does the invariant hold from its variables' types alone (then it states
//! nothing about the loop)? An empty proof prints a warning naming the lines,
//! and its fact in `--emit-guarantees` (and `ydb verify`) is `empty`, not
//! `proved`. `--explain-proofs` prints, for every invariant, the facts each
//! proof used. A range no value lies in, the usual way to write an empty
//! proof by accident, is refused where it is written.
//!
//! An index proof is empty in the same way when the range it rests on holds
//! no value (2026-12-11): its fact is `empty`, a warning names it, and the
//! index keeps its run-time check.
//!
//! Each test sets the empty program next to the same program with one thing
//! changed, which must read as an ordinary proof: a report that called every
//! proof empty, or none, fails.
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;

#[path = "common/verification.rs"]
mod verification;

/// The line `// L:<tag>` marks, 1-based.
fn line_of(src: &str, tag: &str) -> usize {
    let mark = format!("// L:{}", tag);
    let hits: Vec<usize> = src.lines().enumerate().filter(|(_, l)| l.contains(&mark)).map(|(i, _)| i + 1).collect();
    assert_eq!(hits.len(), 1, "marker {} must occur once", mark);
    hits[0]
}

fn setup(tag: &str, src: &str) -> (PathBuf, PathBuf) {
    let dir = pinned::pinned_scratch(&format!("ep_{}", tag), pinned::SM_PINNED);
    let path = dir.join("prog.ysu");
    fs::write(&path, src).expect("write source");
    (dir, path)
}

/// `Y prog --emit-guarantees -o g.json` plus `extra`: (the table, or None,
/// and everything the compiler printed).
fn emit(dir: &Path, program: &Path, extra: &[&str], env: &[(&str, &str)]) -> (Option<String>, String) {
    let out_path = dir.join("g.json");
    let _ = fs::remove_file(&out_path);
    let mut c = Command::new(env!("CARGO_BIN_EXE_Y"));
    c.arg(program).arg("--emit-guarantees").arg("-o").arg(&out_path).args(extra).current_dir(dir);
    for (k, v) in env {
        c.env(k, v);
    }
    let out = c.output().expect("run Y");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let table = if out.status.success() { fs::read_to_string(&out_path).ok() } else { None };
    (table, text)
}

/// Without a solver an invariant cannot be checked and the program is
/// refused, so a test that needs one says so instead of failing.
fn no_solver(text: &str, test: &str) -> bool {
    if text.contains("SMT solver could not be run") {
        eprintln!("SKIP {}: no z3 on this machine, so this test checked NOTHING", test);
        return true;
    }
    false
}

/// The invariant fact on `line` about `what`, as text.
fn invariant(table: &str, line: usize, what: &str) -> String {
    let start = table.find("\"facts\": [").expect("a facts list") + "\"facts\": [".len();
    let hits: Vec<String> = table[start..]
        .split("{\"item\": ")
        .skip(1)
        .filter(|f| {
            f.contains("\"kind\": \"invariant\"")
                && f.contains(&format!("\"line\": {},", line))
                && f.contains(&format!("\"what\": \"{}\"", what))
        })
        .map(str::to_string)
        .collect();
    assert_eq!(hits.len(), 1, "one invariant fact `{}` on line {} in:\n{}", what, line, table);
    hits[0].clone()
}

fn status(f: &str) -> &str {
    let i = f.find("\"status\": \"").expect("a status") + "\"status\": \"".len();
    &f[i..i + f[i..].find('"').unwrap()]
}

/// The warning lines the compiler printed.
fn warnings(text: &str) -> Vec<&str> {
    text.lines().filter(|l| l.starts_with("[Warning]")).collect()
}

/// A `while` whose condition is false where its invariant holds: the loop
/// never runs, and the proof that an iteration keeps `i >= 20` starts from
/// `i >= 20` and `i < 10` together.
const WHILE_SRC: &str = "\
fn main() -> I64 {
    let mut i: I64 = 20;
    @invariant(i >= 20) // L:inv
    while i < LIMIT { // L:loop
        i = i + 1;
    }
    return i;
}
";

/// A `for` over an empty range: `i` would lie in `5 <= i <= 1`.
const FOR_SRC: &str = "\
fn main() -> I64 {
    let mut s: I64 = 0;
    @invariant(i >= 5)
    for i in 5..END { // L:loop
        s = s + i;
    }
    return s;
}
";

/// An empty proof is a warning that names the facts that clash, and its fact
/// is `empty`; the same loop with a condition that can hold is `proved`, with
/// no warning. The program is still accepted: the code it covers never runs.
#[test]
fn an_empty_proof_names_the_facts_that_clash() {
    let line = line_of(WHILE_SRC, "loop");
    let inv_line = line_of(WHILE_SRC, "inv");
    let (dir, prog) = setup("while_empty", &WHILE_SRC.replace("LIMIT", "10"));
    let (table, text) = emit(&dir, &prog, &[], &[]);
    if no_solver(&text, "an_empty_proof_names_the_facts_that_clash") {
        return;
    }
    let table = table.unwrap_or_else(|| panic!("an empty proof is a warning, not a refusal:\n{}", text));
    let f = invariant(&table, line, "@invariant(i >= 20)");
    assert_eq!(status(&f), "empty", "{}", f);
    assert!(f.contains("the proof that each iteration keeps it is empty"), "{}", f);
    assert!(f.contains(&format!("line {}: the loop's condition", line)), "{}", f);
    assert!(f.contains(&format!("line {}: the invariant, at the start of an iteration", inv_line)), "{}", f);
    // The proof on entry is an ordinary one: `i` starts at 20.
    assert!(!f.contains("both proofs"), "{}", f);
    let w = warnings(&text);
    assert_eq!(w.len(), 1, "one warning, for the one empty proof:\n{}", text);
    assert!(w[0].starts_with(&format!("[Warning] Line {}: `@invariant(i >= 20)`: z3 accepted it, but", line)), "{}", w[0]);
    assert!(w[0].contains("the loop's condition"), "{}", w[0]);
    let _ = fs::remove_dir_all(&dir);

    let (dir, prog) = setup("while_real", &WHILE_SRC.replace("LIMIT", "30"));
    let (table, text) = emit(&dir, &prog, &[], &[]);
    let table = table.unwrap_or_else(|| panic!("{}", text));
    let f = invariant(&table, line, "@invariant(i >= 20)");
    assert_eq!(status(&f), "proved", "a loop that runs has a real proof:\n{}", f);
    assert!(!f.contains("empty"), "{}", f);
    assert!(warnings(&text).is_empty(), "{}", text);
    let _ = fs::remove_dir_all(&dir);
}

/// A `for` over an empty range: the proof for an iteration starts from a
/// range of `i` no value lies in, and the warning says which.
#[test]
fn a_for_over_an_empty_range_has_an_empty_proof() {
    let line = line_of(FOR_SRC, "loop");
    let (dir, prog) = setup("for_empty", &FOR_SRC.replace("END", "2"));
    let (table, text) = emit(&dir, &prog, &[], &[]);
    if no_solver(&text, "a_for_over_an_empty_range_has_an_empty_proof") {
        return;
    }
    let table = table.unwrap_or_else(|| panic!("{}", text));
    let f = invariant(&table, line, "@invariant(i >= 5)");
    assert_eq!(status(&f), "empty", "{}", f);
    assert!(f.contains("5 <= i <= 1, which no value satisfies"), "{}", f);
    assert_eq!(warnings(&text).len(), 1, "{}", text);
    let _ = fs::remove_dir_all(&dir);

    let (dir, prog) = setup("for_real", &FOR_SRC.replace("END", "8"));
    let (table, text) = emit(&dir, &prog, &[], &[]);
    let table = table.unwrap_or_else(|| panic!("{}", text));
    let f = invariant(&table, line, "@invariant(i >= 5)");
    assert_eq!(status(&f), "proved", "{}", f);
    assert!(warnings(&text).is_empty(), "{}", text);
    let _ = fs::remove_dir_all(&dir);
}

/// An invariant true of every value of its variables' types is proved, and
/// its fact says it states nothing about the loop. That is a note, not a
/// warning: `@invariant(true)` is how a loop with nothing to state is
/// written. An invariant that does constrain the loop has no such note.
#[test]
fn an_invariant_true_by_itself_is_said_to_state_nothing() {
    let src = "\
fn main() -> I64 {
    let mut s: I64 = 0;
    @invariant(INV)
    for i in 0..4 { // L:loop
        s = s + i;
    }
    return s;
}
";
    let line = line_of(src, "loop");
    for (inv, by_itself) in [("(i >= 0) || (i < 0)", true), ("true", true), ("i >= 0", false)] {
        let (dir, prog) = setup("by_itself", &src.replace("INV", inv));
        let (table, text) = emit(&dir, &prog, &[], &[]);
        if no_solver(&text, "an_invariant_true_by_itself_is_said_to_state_nothing") {
            return;
        }
        let table = table.unwrap_or_else(|| panic!("{}", text));
        let what = format!("@invariant({})", inv);
        let f = invariant(&table, line, &what);
        assert_eq!(status(&f), "proved", "{}", f);
        assert_eq!(
            f.contains("it holds for every value of its variables' types, so it states nothing about the loop"),
            by_itself,
            "`{}`:\n{}",
            inv,
            f
        );
        assert!(warnings(&text).is_empty(), "{}", text);
        let _ = fs::remove_dir_all(&dir);
    }
    // True only because of a type: `n` is an I64, never above 2^63 - 1. A
    // check that gave z3 no facts at all would miss it. (A variable whose
    // range on entry is known gets no type fact in the entry proof, so `n`
    // is a parameter.)
    let src = "\
fn f(n: I64) -> I64 {
    let mut s: I64 = 0;
    @invariant(n <= 9223372036854775807)
    while s < 3 { // L:loop
        s = s + 1;
    }
    return s;
}
fn main() -> I64 {
    return f(2);
}
";
    let (dir, prog) = setup("by_type", src);
    let (table, text) = emit(&dir, &prog, &[], &[]);
    let table = table.unwrap_or_else(|| panic!("{}", text));
    let f = invariant(&table, line_of(src, "loop"), "@invariant(n <= 9223372036854775807)");
    assert_eq!(status(&f), "proved", "{}", f);
    assert!(f.contains("it holds for every value of its variables' types"), "{}", f);
    let _ = fs::remove_dir_all(&dir);
}

/// `--explain-proofs` lists every invariant with the facts each of its two
/// proofs used, by line - and not a fact the proof did not need (the `let`
/// of `k`). Without the flag there is no list.
#[test]
fn explain_proofs_names_the_facts_each_proof_used() {
    let src = "\
fn main() -> I64 {
    let mut i: I64 = 0; // L:let
    let k: I64 = 5; // L:k
    @invariant(i >= 0) // L:inv
    while i < 10 { // L:loop
        i = i + 1; // L:step
    }
    return i + k;
}
";
    let (dir, prog) = setup("explain", src);
    let (table, text) = emit(&dir, &prog, &["--explain-proofs"], &[]);
    if no_solver(&text, "explain_proofs_names_the_facts_each_proof_used") {
        return;
    }
    assert!(table.is_some(), "--explain-proofs is allowed beside --emit-guarantees:\n{}", text);
    let report: Vec<&str> = text.lines().skip_while(|l| !l.starts_with("Proofs of loop invariants")).take(4).collect();
    assert_eq!(report.len(), 4, "{}", text);
    assert_eq!(report[0], "Proofs of loop invariants (--explain-proofs): 1");
    let loop_line = line_of(src, "loop");
    assert_eq!(report[1], format!("main, line {}: @invariant(i >= 0): proved", loop_line));
    assert!(report[2].starts_with("  on entry: proved from: "), "{}", report[2]);
    assert!(report[2].contains("0 <= i <= 0"), "the entry proof uses i's starting value: {}", report[2]);
    let each = report[3];
    assert!(each.starts_with("  each iteration: proved from: "), "{}", each);
    for needed in [
        format!("line {}: `i = (i + 1)`", line_of(src, "step")),
        format!("line {}: the loop's condition", loop_line),
        format!("line {}: the invariant, at the start of an iteration", line_of(src, "inv")),
    ] {
        assert!(each.contains(&needed), "the proof needs `{}`: {}", needed, each);
    }
    assert!(!text.contains("`k`"), "the `let` of k is no part of any proof:\n{}", text);
    let _ = fs::remove_dir_all(&dir);

    let (dir, prog) = setup("no_explain", src);
    let (_, text) = emit(&dir, &prog, &[], &[]);
    assert!(!text.contains("Proofs of loop invariants"), "the list is printed only when asked for:\n{}", text);
    let _ = fs::remove_dir_all(&dir);
}

/// The facts a proof used are listed in one order: those with no line by
/// text, then by line. The compiler holds a loop's variables in a hash set,
/// which gave their facts to z3 in a different order on each run, and the
/// report listed them in that order (z3 may even name a different set for a
/// different order). Five facts in the proof on entry, in any of 120 orders.
#[test]
fn a_report_lists_its_facts_in_one_order() {
    let src = "\
fn main() -> I64 {
    let mut a: I64 = 0;
    let b: I64 = 1;
    let c: I64 = 2;
    let d: I64 = 3;
    let e: I64 = 4;
    @invariant(a + b + c + d + e >= 10) // L:inv
    while a < 5 { // L:loop
        a = a + 1; // L:step
    }
    return a + b + c + d + e;
}
";
    let known = |v: &str, n: i32| format!("what is known of `{v}` here: {n} <= {v} <= {n}");
    let entry = format!(
        "  on entry: proved from: {}",
        [("a", 0), ("b", 1), ("c", 2), ("d", 3), ("e", 4)].map(|(v, n)| known(v, n)).join("; ")
    );
    let each = format!(
        "  each iteration: proved from: {}; line {}: the invariant, at the start of an iteration; line {}: the loop's condition; line {}: `a = (a + 1)`",
        [("b", 1), ("c", 2), ("d", 3), ("e", 4)].map(|(v, n)| known(v, n)).join("; "),
        line_of(src, "inv"),
        line_of(src, "loop"),
        line_of(src, "step")
    );
    for run in 0..3 {
        let (dir, prog) = setup(&format!("order{run}"), src);
        let (_, text) = emit(&dir, &prog, &["--explain-proofs"], &[]);
        if no_solver(&text, "a_report_lists_its_facts_in_one_order") {
            return;
        }
        assert!(text.lines().any(|l| l == entry), "run {run}: expected\n{entry}\nin:\n{text}");
        assert!(text.lines().any(|l| l == each), "run {run}: expected\n{each}\nin:\n{text}");
        let _ = fs::remove_dir_all(&dir);
    }
}

/// A proof that uses a vector's length has its questions answered too: the
/// length is a symbol of its own (`veclen_*`), declared and given its range
/// only in the queries that name it, and a question that named it without
/// its declaration would make z3 fail and every answer "not decided".
#[test]
fn a_proof_about_a_vector_is_decided() {
    let src = "\
fn main() -> I64 {
    let v: Vec<I64> = Vec::new();
    v.push(4);
    let mut i: I64 = 0;
    @invariant(i >= 0)
    while i < v.len() { // L:loop
        i = i + 1;
    }
    return i;
}
";
    let (dir, prog) = setup("vector", src);
    let (table, text) = emit(&dir, &prog, &["--explain-proofs"], &[]);
    if no_solver(&text, "a_proof_about_a_vector_is_decided") {
        return;
    }
    let table = table.unwrap_or_else(|| panic!("{}", text));
    let f = invariant(&table, line_of(src, "loop"), "@invariant(i >= 0)");
    assert_eq!(status(&f), "proved", "{}", f);
    assert!(!f.contains("not decided"), "{}", f);
    assert!(
        text.contains("  each iteration: proved from: the range of a vector's element or length; "),
        "the length's range is a fact the proof used:\n{}",
        text
    );
    let _ = fs::remove_dir_all(&dir);
}

/// `ydb verify` (here `yverify.py`, without gdb) reports an empty proof as
/// EMPTY PROOF, and the proof of the loop that runs as PROVED.
#[test]
fn verify_reports_an_empty_proof() {
    if Command::new("python3").arg("--version").output().is_err() {
        eprintln!("SKIP verify_reports_an_empty_proof: no python3, so this test checked NOTHING");
        return;
    }
    let line = line_of(WHILE_SRC, "loop");
    for (limit, label) in [("10", "EMPTY PROOF"), ("30", "PROVED")] {
        let (dir, prog) = setup("yverify", &WHILE_SRC.replace("LIMIT", limit));
        let out = Command::new("python3")
            .arg(pinned::repo().join("tools/ydb/yverify.py"))
            .arg(&prog)
            .arg(line.to_string())
            .args(["--y", env!("CARGO_BIN_EXE_Y")])
            .current_dir(&dir)
            .output()
            .expect("run yverify.py");
        let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        if no_solver(&text, "verify_reports_an_empty_proof") {
            return;
        }
        let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(flat.contains(&format!("{} @invariant(i >= 20) (the loop at line {})", label, line)), "{}", text);
        let other = if label == "PROVED" { "EMPTY PROOF" } else { "PROVED @invariant" };
        assert!(!flat.contains(other), "{}", text);
        let _ = fs::remove_dir_all(&dir);
    }
}

/// A question z3 does not answer is said, and changes nothing else: a stub
/// solver that answers `unsat` once per run accepts both proofs but gives
/// one word where the questions need four, and the fact stays `proved` with
/// "not decided" in it - never read as a proof known not to be empty.
#[cfg(unix)]
#[test]
fn an_undecided_question_is_said() {
    use std::os::unix::fs::PermissionsExt;
    let (dir, prog) = setup("undecided", &WHILE_SRC.replace("LIMIT", "10"));
    let stub = dir.join("z3stub");
    fs::write(&stub, "#!/bin/sh\nwhile read -r _q; do :; done\necho unsat\n").unwrap();
    fs::set_permissions(&stub, fs::Permissions::from_mode(0o755)).unwrap();
    let (table, text) = emit(&dir, &prog, &[], &[("Y_Z3_PATH", stub.to_str().unwrap())]);
    let table = table.unwrap_or_else(|| panic!("{}", text));
    let f = invariant(&table, line_of(WHILE_SRC, "loop"), "@invariant(i >= 20)");
    assert_eq!(status(&f), "proved", "{}", f);
    assert!(
        f.contains("whether the proof that each iteration keeps it rests on facts that contradict each other was not decided (z3 gave 1 answers to 4 questions)"),
        "{}",
        f
    );
    assert!(warnings(&text).is_empty(), "nothing was found empty:\n{}", text);
    let _ = fs::remove_dir_all(&dir);
}

/// A range no value lies in makes every proof from it empty, so it is
/// refused where it is written: a `let`'s `@bounds`, an `@elems`, and a
/// parameter's `@bounds` over other parameters. Each is next to the same
/// program with the range the right way round, which is accepted.
#[test]
fn a_range_no_value_lies_in_is_refused() {
    let cases = [
        (
            "let_bounds",
            "fn main() -> I64 {\n    @bounds(LO, HI)\n    let x: I64 = 3;\n    return x;\n}\n",
            ("5", "1"),
            "`@bounds(5, 1)` on `x` is empty",
        ),
        (
            "elems",
            "fn main() -> I64 {\n    @elems(LO, HI) let mut v: Vec<I64> = Vec::new();\n    v.push(3);\n    return v.len();\n}\n",
            ("5", "2"),
            "`@elems(5, 2)` is empty",
        ),
        (
            "param_bounds",
            "fn g(@bounds(0, 100) n: I64, @bounds(LO, HI) m: I64) -> I64 {\n    return m;\n}\nfn main() -> I64 {\n    return g(3, 4);\n}\n",
            ("n + 1", "n"),
            "`@bounds(n + 1, n)` on `m` is empty",
        ),
    ];
    for (tag, src, (lo, hi), message) in cases {
        let (dir, prog) = setup(tag, &src.replace("LO", lo).replace("HI", hi));
        let (table, text) = emit(&dir, &prog, &[], &[]);
        assert!(table.is_none(), "{}: an empty range must be refused:\n{}", tag, text);
        assert!(text.contains(message), "{}: the refusal names the range:\n{}", tag, text);
        assert!(text.contains("no value lies in it, so a proof from it would hold whatever it stated"), "{}", text);
        let _ = fs::remove_dir_all(&dir);

        let (dir, prog) = setup(tag, &src.replace("LO", hi).replace("HI", lo));
        let (table, text) = emit(&dir, &prog, &[], &[]);
        assert!(table.is_some(), "{}: the range the right way round is accepted:\n{}", tag, text);
        let _ = fs::remove_dir_all(&dir);
    }
}

/// The fact of `kind` on `line` about `what`, as text.
fn fact(table: &str, kind: &str, line: usize, what: &str) -> String {
    let hits: Vec<String> = table
        .split("{\"item\": ")
        .skip(1)
        .filter(|f| {
            f.contains(&format!("\"kind\": \"{}\"", kind))
                && f.contains(&format!("\"line\": {},", line))
                && f.contains(&format!("\"what\": \"{}\"", what))
        })
        .map(str::to_string)
        .collect();
    assert_eq!(hits.len(), 1, "one {} fact `{}` on line {} in:\n{}", kind, what, line, table);
    hits[0].clone()
}

/// Indexes, a `@bounds` `let` and stores into an `@elems` vector in the body
/// of a loop: over `20..2` it never runs, over `2..8` it does.
const BODY_SRC: &str = "\
fn main() -> I32 {
    let v: [I32; 8] = {};
    @min_len(8) let w: Vec<I32> = Vec::filled(8, 0);
    @elems(0, 7) let mut e: Vec<I32> = Vec::filled(8, 0);
    let mut s: I32 = 0;
    @invariant(i >= LO)
    for i in LO..HI { // L:loop
        s = s + v[i]; // L:vi
        s = s + w[i]; // L:wi
        s = s + v[i * 0]; // L:vz
        s = s + w[e[i]]; // L:we
        @bounds(0, 7) let c: I32 = i; // L:c
        s = s + c;
        e[0] = i; // L:ei
        let n: I32 = i;
        e[1] = n; // L:en
    }
    print_int(s);
    return 0;
}
";

/// An index whose range holds no value (`[20, 1]`), or one of whose names
/// has such a range (`v[i * 0]`, whose own range is [0, 0]), lies inside any
/// array: the proof checks nothing. It was `proved` and lost its check. Now
/// its fact is `empty`, a warning names it, and the index keeps its check in
/// the module (a line that never runs, so the check never does); a `@bounds`
/// `let` from such a range is checked when the program runs, not `checked`.
/// The same body over a range that runs is proved and has no check.
#[test]
fn an_index_from_a_range_no_value_lies_in_keeps_its_check() {
    let line = |t: &str| line_of(BODY_SRC, t);
    for (lo, hi, empty) in [("20", "2", true), ("2", "8", false)] {
        let tag = if empty { "idx_empty" } else { "idx_real" };
        let (dir, prog) = setup(tag, &BODY_SRC.replace("LO", lo).replace("HI", hi));
        let (table, text) = emit(&dir, &prog, &[], &[]);
        if no_solver(&text, "an_index_from_a_range_no_value_lies_in_keeps_its_check") {
            return;
        }
        let table = table.unwrap_or_else(|| panic!("{}: {}", tag, text));
        let vi = fact(&table, "index", line("vi"), "v[i]");
        let wi = fact(&table, "index", line("wi"), "w[i]");
        let vz = fact(&table, "index", line("vz"), "v[i * 0]");
        let we = fact(&table, "index", line("we"), "w[e[i]]");
        let c = fact(&table, "bounds", line("c"), "@bounds(0, 7) on `c`");
        // A store's fact is keyed by where its index is.
        let store = |t: &str| fact(&table, "vec_facts", line(t), "`e` keeps @elems[0, 7]");
        let (ei, en) = (store("ei"), store("en"));
        let warned: Vec<&str> = warnings(&text).into_iter().filter(|w| !w.contains("@invariant")).collect();
        if empty {
            for f in [&vi, &wi, &vz, &we] {
                assert_eq!(status(f), "empty", "{}", f);
                assert!(f.contains("which holds no value, so this line never runs"), "{}", f);
            }
            assert!(vi.contains("the index's range here is [20, 1]"), "{}", vi);
            assert!(vi.contains("checked against the 8 elements when the program runs"), "{}", vi);
            assert!(wi.contains("the range of `i` here is [20, 1]"), "{}", wi);
            assert!(wi.contains("checked against the vector's length"), "{}", wi);
            assert!(vz.contains("the range of `i` here is [20, 1]"), "{}", vz);
            // `w[e[i]]` lies in `e`'s @elems whatever `i` is, but the line
            // never runs: no proof is taken there either.
            assert!(we.contains("the range of `i` here is [20, 1]"), "{}", we);
            // A store from such a range is checked, not proved.
            for f in [&ei, &en] {
                assert_eq!(status(f), "run-time", "{}", f);
            }
            assert_eq!(status(&c), "run-time", "{}", c);
            assert!(c.contains("the initializer's range [20, 1] holds no value"), "{}", c);
            // One warning each, by line and column: `e[i]` inside `w[e[i]]`.
            let named: Vec<String> = [("vi", "v[i]"), ("wi", "w[i]"), ("vz", "v[i * 0]"), ("we", "w[e[i]]"), ("we", "e[i]")]
                .iter()
                .map(|(t, what)| format!("[Warning] Line {}: `{}`: ", line(t), what))
                .collect();
            assert_eq!(warned.len(), 5, "{}", text);
            for (w, n) in warned.iter().zip(&named) {
                assert!(w.starts_with(n.as_str()), "{} / {}", w, n);
            }
        } else {
            for f in [&vi, &wi, &vz, &we] {
                assert_eq!(status(f), "proved", "{}", f);
            }
            assert_eq!(status(&c), "checked", "{}", c);
            for f in [&ei, &en] {
                assert_eq!(status(f), "checked", "{}", f);
            }
            assert!(warned.is_empty(), "{}", text);
        }

        // The module: the checks kept, by kind.
        let (ok, out) = {
            let o = Command::new(env!("CARGO_BIN_EXE_Y"))
                .arg(&prog)
                .args(["--emit-llvm", "-o", "m.ll"])
                .current_dir(&dir)
                .output()
                .expect("run Y");
            (o.status.success(), String::from_utf8_lossy(&o.stdout).to_string())
        };
        assert!(ok, "{}", out);
        let ir = fs::read_to_string(dir.join("m.ll")).unwrap();
        let array_checks = ir.matches("@printf(ptr @.str.bounds_err").count();
        let vec_check = ir.contains(&format!("call void @__y_vec_oob(i32 {},", line("wi")));
        let let_check = ir.contains(&format!("@printf(ptr @.y_bounds_int, i64 {},", line("c")));
        if empty {
            assert_eq!((array_checks, vec_check, let_check), (2, true, true), "{}", ir);
        } else {
            assert_eq!((array_checks, vec_check, let_check), (0, false, false), "{}", ir);
        }

        // And it runs: nothing over 20..2, 2 + 3 + ... + 7 over 2..8.
        if verification::clang_host() {
            let o = Command::new(env!("CARGO_BIN_EXE_Y"))
                .arg(&prog)
                .args(["-o", "p.bin"])
                .current_dir(&dir)
                .output()
                .expect("run Y");
            assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stdout));
            let r = Command::new(dir.join("p.bin")).output().expect("run the program");
            let printed = String::from_utf8_lossy(&r.stdout).to_string();
            assert_eq!((r.status.code(), printed.trim()), (Some(0), if empty { "0" } else { "27" }));
        }
        let _ = fs::remove_dir_all(&dir);
    }
}

/// A shared-memory tile's index follows the same rule. No backend lowers a
/// tile (`shared_memory_surface.rs`), so the fact is all there is to see.
#[test]
fn a_tile_index_from_a_range_no_value_lies_in_is_empty() {
    let src = "\
kernel k(T: SmemLayout<F16, rows=16, cols=64>, C: GlobalMemory<F16>) {
    @invariant(i >= LO)
    for i in LO..HI {
        let v = T[i]; // L:ti
        store(C[0], v);
    }
}

fn main() {}
";
    let line = line_of(src, "ti");
    for (lo, hi, want) in [("20", "2", "empty"), ("2", "8", "proved")] {
        let (dir, prog) = setup("tile", &src.replace("LO", lo).replace("HI", hi));
        let (table, text) = emit(&dir, &prog, &[], &[]);
        if no_solver(&text, "a_tile_index_from_a_range_no_value_lies_in_is_empty") {
            return;
        }
        let table = table.unwrap_or_else(|| panic!("{}", text));
        let f = fact(&table, "index", line, "T[i]");
        assert_eq!(status(&f), want, "{}", f);
        let warned = warnings(&text).iter().any(|w| w.starts_with(&format!("[Warning] Line {}: `T[i]`", line)));
        assert_eq!(warned, want == "empty", "{}", text);
        let _ = fs::remove_dir_all(&dir);
    }
}
