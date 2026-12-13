#!/usr/bin/env python3
"""Deliberate breaks of Stage 3's code, one at a time.

Each break replaces one exact string (once) in one file, runs the tests that
should see it, and restores the file by writing the original bytes back (a
fresh mtime, so cargo rebuilds). A break is CAUGHT when its check fails.
Kinds: `cargo FILTERS` runs `cargo test --test lean_bridge -- FILTERS`;
`lake` runs `lake build` in proofs/lean (a break of a proved checker must
stop its soundness proof from building).

    breaks.py REPO OUTDIR [ID...]
"""
import os
import subprocess
import sys
import time
from pathlib import Path

W = ["proved_statements", "a_long_proof", "the_option"]
G = ["the_gate_catches", "a_weaker", "proved_statements", "the_text_check"]
GC = ["an_unsat"]
C = ["an_unsat"]

BREAKS = [
    # ── the Lean writer, src/prove/lean.rs ──
    ("W1", "src/prove/lean.rs", "let f = if e <= 0 { 0 } else { 2 } + u64::from(x < 0.0);",
     "let f = if e <= 0 { 0 } else { 2 } + u64::from(x > 0.0);", "a dyadic's sign flipped", W),
    ("W2", "src/prove/lean.rs", "    e += z;\n", "", "a dyadic's exponent not adjusted for the zeros shifted out", W),
    ("W3", "src/prove/lean.rs", 'ProveRel::Gt => ("gt", ">"),', 'ProveRel::Gt => ("ge", ">"),',
     "prog's relation >= where the statement says >", W),
    ("W4", "src/prove/lean.rs", '("square", [a]) => format!("{} ^ 2", paren(a)),',
     '("square", [a]) => format!("{} * {}", paren(a), paren(a)),', "square(x) stated as x * x", W),
    ("W5", "src/prove/lean.rs", 'out.push(format!("0 ≤ {}", stmt(&args[0])));', "let _ = &args;",
     "the square root's condition left out of `defined`", W),
    ("W6", "src/prove/lean.rs", "        ext.reverse();\n", "", "the parts left to others in preorder, not last first", W),
    ("W7", "src/prove/lean.rs", 'End::Dom => format!("lo{i}"),', 'End::Dom => format!("hi{i}"),',
     "a part's box with the domain's high end for its low end", W),
    ("W8", "src/prove/lean.rs", "r[var as usize] = (End::At(at), hi);", "r[var as usize] = (lo, End::At(at));",
     "the upper half's box the lower half's", W),
    ("W9", "src/prove/lean.rs", 'sq.push(format!("({}, {})", q(s[0])?, q(s[1])?));',
     'sq.push(format!("({}, {})", q(s[1])?, q(s[0])?));', "a square root's bound written high end first", W),
    ("W10", "src/prove/lean.rs", "'+' => \"add\",", "'+' => \"sub\",", "prog's + written as -", W),
    ("W11", "src/prove/lean.rs", "let hi = if hi.starts_with('-') { format!(\"({hi})\") } else { hi.clone() };",
     "let hi = hi.clone();", "a negative high end of the domain without parentheses", W),
    ("W12", "src/prove/lean.rs", '"min", "max", "abs", "Real", "Set",', '"min", "max", "abs", "Set",',
     "a variable named Real no longer refused", W),
    ("W13", "src/prove/lean.rs", "if !conds.is_empty() {", "if conds.len() > 1 {",
     "`defined` written only for two conditions or more", W),
    ("W14", "src/prove/lean.rs", "if plain && !KEYWORDS.contains(&n) {", "if plain {",
     "a Lean keyword as a name not written «name»", W),
    ("W15", "src/prove/lean.rs", "if size[id] >= PART && id != 0 {", "if false && id != 0 {",
     "the tree never cut into parts", W),
    ("W16", "src/prove.rs", "            o.lean = true;\n", "            o.lean = false;\n",
     "--prove-lean writes nothing", W),
    ("W17", "src/prove.rs", 'if rest.starts_with("lean=") {', 'if false && rest.starts_with("lean=") {',
     "--prove-lean=VALUE not refused as taking no value", W),
    ("W18", "src/main.rs", 'format!("; Lean theorem {}", n.to_string_lossy())', 'format!("; {}", n.to_string_lossy())',
     "the report does not name the Lean file", W),
    ("W19", "src/prove/lean.rs", 'ProveExpr::Neg(a) => format!("-{}", paren(a)),',
     'ProveExpr::Neg(a) => format!("{}", paren(a)),', "unary minus dropped from the statement", W),
    ("W20", "src/prove/lean.rs",
     "    for (_, e) in &d.lets {\n        conditions(e, &mut conds);\n    }\n    conditions(&d.lhs, &mut conds);",
     "    conditions(&d.lhs, &mut conds);\n    for (_, e) in &d.lets {\n        conditions(e, &mut conds);\n    }",
     "`defined`'s conditions in another order", W),
    ("W21", "src/prove/lean.rs", 'ProveExpr::Num(t, _) => format!("({t} : ℝ)"),', "ProveExpr::Num(t, _) => t.clone(),",
     "numbers written without `: ℝ`", W),
    # ── the gate, tools/lean_gate.py ──
    ("G13", "tools/lean_gate.py", 'return f"({e} : ℝ)" if is_num(e) else ident(e)', "return e if is_num(e) else ident(e)",
     "the gate's numbers without `: ℝ`", ["a_weaker"]),
    ("G14", "tools/lean_gate.py", 'lets = "".join(f"let {ident(n)} : ℝ := {lean(e)}; " for n, e in st.lets)',
     'lets = "".join(f"let {ident(n)} := {lean(e)}; " for n, e in st.lets)', "the gate's lets without `: ℝ`", G),
    ("G15", "tools/lean_gate.py", 'return f"({lean(args[0])} ^ ({int(args[1])} : ℕ))"',
     'return f"({lean(args[0])} ^ {int(args[1])})"', "the gate's exponents without `: ℕ`", G),
    ("G16", "tools/lean_gate.py", '    text = "import YCert.Interval\\n\\nset_option autoImplicit false\\n\\nnamespace YGate\\n\\n"',
     '    text = "import YCert.Interval\\n\\nnamespace YGate\\n\\n"', "autoImplicit left on in the gate's statement", G),
    ("G1", "tools/lean_gate.py", 'ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}',
     'ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound", "sorryAx"}', "sorryAx allowed", G),
    ("G2", "tools/lean_gate.py", 'for mod in ("Gen.Proof", "Gen.Check"):', "for mod in ():",
     "leanchecker not run", G),
    ("G3", "tools/lean_gate.py", 'for mod in ("Gen.Proof", "Gen.Check"):', 'for mod in ("Gen.Check",):',
     "leanchecker run on the checks only, not the proof", G),
    ("G4", "tools/lean_gate.py", '"sorry", "admit", "native_decide",', '"admit", "native_decide",',
     "the text check lets sorry through", G),
    ("G5", "tools/lean_gate.py", "    if conds:\n", "    if False and conds:\n",
     "`defined` not required", G),
    ("G6", "tools/lean_gate.py", 'REL = {">": ">", ">=": "≥",', 'REL = {">": ">", ">=": ">",',
     "the gate states >= as >", G),
    ("G7", "tools/lean_gate.py", 'check += f"theorem YGate.{thm} : YGate.{prop} := {proof}\\n"',
     'check += f"theorem YGate.{thm} : True := trivial\\n"', "the proof's statement not compared", G),
    ("G8", "tools/lean_gate.py",
     '             "theorem YGate.check_stmt : YGate.stmt := by\\n"\n             "  unfold YGate.stmt\\n"\n             "  rw [← YGate.same_cnf]\\n"\n             "  exact YUnsat.unsat\\n\\n"',
     '             "theorem YGate.check_stmt : ¬ ∃ a : Nat → Bool, ∀ c ∈ YUnsat.cnf, ∃ l ∈ c, a l.natAbs = decide (0 < l) :=\\n"\n             "  YUnsat.unsat\\n\\n"',
     "the CNF the proof states not compared with the file's", GC),
    ("G12", "tools/lean_gate.py",
     '             "theorem YGate.same_cnf : YUnsat.cnf = YGate.cnf := by decide +kernel\\n\\n"\n             "theorem YGate.check_stmt : YGate.stmt := by\\n"\n             "  unfold YGate.stmt\\n"\n             "  rw [← YGate.same_cnf]\\n"\n             "  exact YUnsat.unsat\\n\\n"',
     '             "theorem YGate.check_stmt : ¬ ∃ a : Nat → Bool, ∀ c ∈ YUnsat.cnf, ∃ l ∈ c, a l.natAbs = decide (0 < l) :=\\n"\n             "  YUnsat.unsat\\n\\n"',
     "the CNF comparison removed: same_cnf and its use", GC),
    ("G9", "tools/lean_gate.py", "        if not ln.startswith(COMMANDS):", "        if False:",
     "the text check lets any command through", G),
    ("G10", "tools/lean_gate.py", 'for bad in ("@[", "#"):', 'for bad in ("@[",):',
     "the text check lets # commands through", G),
    ("G11", "tools/lean_gate.py", "(does not depend on any axioms|depends on axioms:", "(does not depend on any axioms|depends on axiomz:",
     "the axioms line misread", G),
    # ── the converter, tools/lrat_to_lean.py ──
    ("C1", "tools/lrat_to_lean.py", "            if any(h < 0 for h in hints):", "            if False:",
     "a RAT step not refused", C),
    ("C2", "tools/lrat_to_lean.py", "while j < len(starts) and starts[j] <= hi:", "while j < len(starts) and starts[j] < hi:",
     "a clause last used at a part's first step not passed to it", C),
    ("C3", "tools/lrat_to_lean.py", "hi = min(u, dead.get(i, u))", "hi = u",
     "deletions ignored when passing clauses between parts", C),
    ("C4", "tools/lrat_to_lean.py", "return 2 * abs(x) + (1 if x < 0 else 0)", "return 2 * abs(x) + (1 if x > 0 else 0)",
     "a literal's code with the sign flipped", C),
    ("C5", "tools/lrat_to_lean.py", '.negSucc {-x - 1}"', '.negSucc {-x}"', "-v written as -(v + 1)", C),
    ("C6", "tools/lrat_to_lean.py", "        if cost >= part_fields:", "        if False:", "never split into parts", C),
    ("C7", "tools/lrat_to_lean.py", 'else "[(0, [])]"', 'else "[]"', "the last part need not prove the empty clause", C),
    ("C8", "tools/lrat_to_lean.py", "            if not lits:\n                return steps\n", "",
     "reading goes on past the empty clause", C),
    # ── the proved checkers, proofs/lean/YCert ──
    ("L1", "proofs/lean/YCert/Interval.lean", "  | .gt, d => Q.isPos d.1", "  | .gt, d => Q.isPos d.2",
     "> decided from the high end", "lake"),
    ("L2", "proofs/lean/YCert/Interval.lean",
     "  (Q.min (Q.min (Q.mul a.1 b.1) (Q.mul a.1 b.2)) (Q.min (Q.mul a.2 b.1) (Q.mul a.2 b.2)),",
     "  (Q.min (Q.min (Q.mul a.1 b.1) (Q.mul a.1 b.2)) (Q.mul a.2 b.1),",
     "a product's low end from three of the four products", "lake"),
    ("L3", "proofs/lean/YCert/Lrat.lean", "  prop db (maskOf (c.map negC)) hints", "  true",
     "every lemma accepted", "lake"),
    ("L4", "proofs/lean/YCert/Lrat.lean", "     | none => false) && allIn db ps", "     | none => true) && allIn db ps",
     "a clause passed to the next part need not be in the database", "lake"),
    ("L5", "proofs/lean/YCert/Lrat.lean", "  | db, [] => allIn db out", "  | _, [] => true",
     "a part's end not checked", "lake"),
]


def run(cmd, cwd, log, timeout):
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        rc, out = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        rc, out = "timeout", (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else str(e.stdout)
    log.write(out)
    return rc, time.monotonic() - t0, out


def main():
    repo, outdir = Path(sys.argv[1]), Path(sys.argv[2])
    only = set(sys.argv[3:])
    outdir.mkdir(parents=True, exist_ok=True)
    for b in BREAKS:
        text = (repo / b[1]).read_text()
        assert text.count(b[2]) == 1, f"{b[0]}: the string to replace occurs {text.count(b[2])} times"
    cap = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=24G", "-p", "MemorySwapMax=0",
           "-p", "OOMPolicy=continue", "nice"]
    env_path = str(Path.home() / ".elan" / "bin")
    os.environ["PATH"] = env_path + os.pathsep + os.environ["PATH"]
    summary = open(outdir / "summary.tsv", "a")
    for bid, path, old, new, what, check in BREAKS:
        if only and bid not in only:
            continue
        f = repo / path
        original = f.read_bytes()
        f.write_text(original.decode().replace(old, new, 1))
        log = open(outdir / f"{bid}.log", "w")
        try:
            if check == "lake":
                rc, secs, out = run(cap + ["lake", "build"], repo / "proofs" / "lean", log, 3600)
            else:
                rc, secs, out = run(cap + ["cargo", "test", "--test", "lean_bridge", "--"] + check, repo, log, 3600)
        finally:
            f.write_bytes(original)
            log.close()
        caught = rc != 0
        failed = [ln.split()[1] for ln in out.splitlines() if ln.startswith("test ") and ln.endswith("FAILED")]
        line = f"{bid}\t{'CAUGHT' if caught else 'MISSED'}\t{secs:.0f}s\t{what}\t{','.join(failed) or ('lake build failed' if check == 'lake' and caught else '')}\n"
        summary.write(line)
        summary.flush()
        print(line, end="", flush=True)
    # The library as committed, built again.
    with open(outdir / "rebuild.log", "w") as log:
        rc, secs, _ = run(cap + ["lake", "build"], repo / "proofs" / "lean", log, 3600)
    print(f"rebuild rc={rc} {secs:.0f}s", flush=True)


if __name__ == "__main__":
    main()
