#!/usr/bin/env python3
"""lean_gate.py: accept a Lean proof written by Y only if Lean proves what
was asked, with nothing taken on trust.

    python3 tools/lean_gate.py PROGRAM.ysu NAME FILE.lean
    python3 tools/lean_gate.py --cnf FORMULA.cnf FILE.lean

The first form checks the Lean file `Y --prove-lean` wrote for the `prove`
block NAME of PROGRAM.ysu; the second the file `tools/lrat_to_lean.py` wrote
for an UNSAT answer about FORMULA.cnf. Exit status 0 means:

1. the file passes a text check: one import (`YCert.Interval` or
   `YCert.Lrat`), only the commands Y writes (namespace, end, open, def,
   theorem, and set_option for autoImplicit, maxRecDepth, maxHeartbeats and
   two linters), and none of `sorry`, `admit`, `native_decide`, `native`,
   `ofReduceBool`, `ofReduceNat`, `axiom`, `opaque`, `partial`, `unsafe`,
   `implemented_by`, `extern`, `macro`, `syntax`, `notation`, `elab`,
   `instance`, `attribute`, `@[`, `#` commands, `debug`, `Lean`, `local`,
   `scoped`, `export` or strings;
2. `lake build` builds it in a fresh Lake workspace, next to a file this gate
   writes itself, which states what was asked: the `prove` block over the
   reals, read from PROGRAM.ysu with the parser of tools/ycert_check.py (no
   code shared with the compiler), and, when the block divides or takes a
   square root, that every divisor is not 0 and every square root's argument
   is at least 0; or "no assignment satisfies every clause" of the CNF the
   gate reads from FORMULA.cnf itself. A third file states
   `theorem YGate.check_stmt : YGate.stmt := YProve.NAME` (for a CNF, after
   `decide +kernel` shows the file's `cnf` is the gate's), so a theorem of a
   weaker or different statement does not build;
3. `#print axioms` of each check lists only `propext`, `Classical.choice` and
   `Quot.sound` (so no `sorryAx`, no `Lean.ofReduceBool`, no new axiom);
4. `leanchecker` replays every declaration of the proof and of the checks in
   Lean's kernel (this catches a declaration added without the kernel's check,
   which `#print axioms` does not show).

`--no-text-check` skips step 1; the tests use it to show steps 2 to 4 catch
what step 1 would. The proof library, proofs/lean, must be built
(`cd proofs/lean && lake build`).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ycert_check  # noqa: E402  (the statement parser; no compiler code)

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

BANNED = [
    "sorry", "admit", "native_decide", "native", "ofReduceBool", "ofReduceNat",
    "trustCompiler", "axiom", "opaque", "partial", "unsafe", "implemented_by",
    "extern", "macro", "macro_rules", "syntax", "notation", "elab", "elab_rules",
    "instance", "attribute", "infix", "infixl", "infixr", "prefix", "postfix",
    "run_cmd", "run_elab", "run_meta", "export", "local", "scoped", "debug",
    "Lean", "addDecl", "initialize", "builtin_initialize", "import", "mutual",
    "deriving", "class", "structure", "inductive", "universe", "variable",
    "include", "omit", "section",
]

OPTIONS = [
    r"autoImplicit false",
    r"maxRecDepth \d+",
    r"maxHeartbeats 0",
    r"linter\.unusedSimpArgs false",
    r"linter\.unusedVariables false",
]

COMMANDS = ("namespace ", "end ", "open ", "noncomputable def ", "def ", "theorem ", "set_option ")

KEYWORDS = {
    "abbrev", "at", "attribute", "axiom", "break", "by", "calc", "catch", "class", "continue",
    "decreasing_by", "def", "deriving", "do", "else", "end", "example", "exists", "export",
    "extends", "finally", "for", "forall", "from", "fun", "generalizing", "have", "if", "import",
    "in", "include", "inductive", "infix", "infixl", "infixr", "instance", "lemma", "let",
    "local", "macro", "match", "mut", "mutual", "namespace", "noncomputable", "nomatch", "nofun",
    "notation", "obtain", "omit", "only", "opaque", "open", "partial", "postfix", "prefix",
    "private", "protected", "rec", "return", "section", "set_option", "show", "sorry", "structure",
    "suffices", "syntax", "termination_by", "then", "theorem", "this", "try", "universe", "unless",
    "unsafe", "using", "variable", "where", "with", "Prop", "Sort", "Type",
}


class Fail(Exception):
    pass


# ── 1. the text check ──

def strip_comments(text):
    """The text without `--` and (nested) `/- -/` comments; a string fails."""
    out, i, n, depth = [], 0, len(text), 0
    while i < n:
        if depth:
            if text.startswith("/-", i):
                depth += 1
                i += 2
            elif text.startswith("-/", i):
                depth -= 1
                i += 2
            else:
                if text[i] == "\n":
                    out.append("\n")
                i += 1
        elif text.startswith("/-", i):
            depth = 1
            i += 2
        elif text.startswith("--", i):
            while i < n and text[i] != "\n":
                i += 1
        else:
            out.append(text[i])
            i += 1
    if depth:
        raise Fail("text check: a comment is not closed")
    return "".join(out)


def text_check(text, library):
    body = strip_comments(text)
    if '"' in body:
        raise Fail("text check: the file has a string")
    lines = [ln for ln in body.split("\n") if ln.strip()]
    if not lines or lines[0].strip() != f"import {library}":
        raise Fail(f"text check: the first line must be `import {library}`")
    rest = "\n".join(lines[1:])
    for w in BANNED:
        if re.search(r"(?<![\w'])" + re.escape(w) + r"(?![\w'])", rest):
            raise Fail(f"text check: the file uses `{w}`")
    for bad in ("@[", "#"):
        if bad in rest:
            raise Fail(f"text check: the file uses `{bad}`")
    for ln in lines[1:]:
        if ln[0].isspace():
            continue
        if not ln.startswith(COMMANDS):
            raise Fail(f"text check: a command Y does not write: {ln[:60]!r}")
        if ln.startswith("set_option ") and not any(
                re.fullmatch(r"set_option " + o, ln.rstrip()) for o in OPTIONS):
            raise Fail(f"text check: an option Y does not set: {ln.strip()!r}")


# ── 2. what was asked, in Lean ──

def ident(n):
    plain = re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", n) is not None
    return n if plain and n not in KEYWORDS else f"«{n}»"


def is_num(e):
    return isinstance(e, str) and e[:1].isdigit()


def lean(e):
    """A statement expression over the reals, every operation in parentheses
    and every number typed: Lean gives a number with nothing around it to fix
    its type the type ℕ, where `1 - 2` is 0 and `3 / 2` is 1."""
    if isinstance(e, str):
        return f"({e} : ℝ)" if is_num(e) else ident(e)
    op, args = e[0], e[1:]
    if op == "neg":
        return f"(-{lean(args[0])})"
    if op in ("+", "-", "*", "/"):
        return f"({lean(args[0])} {op} {lean(args[1])})"
    if op == "sqrt" and len(args) == 1:
        return f"(Real.sqrt {lean(args[0])})"
    if op == "abs" and len(args) == 1:
        return f"(|{lean(args[0])}|)"
    if op == "square" and len(args) == 1:
        return f"({lean(args[0])} ^ 2)"
    if op == "pow" and len(args) == 2 and is_num(args[1]) and args[1].isdigit():
        return f"({lean(args[0])} ^ ({int(args[1])} : ℕ))"
    if op in ("min", "max") and len(args) == 2:
        return f"({op} {lean(args[0])} {lean(args[1])})"
    raise Fail(f"the statement uses {op} with {len(args)} argument(s), which the gate does not state")


def conditions(e, out):
    """`b ≠ 0` for each `a / b`, `0 ≤ a` for each `sqrt(a)`, in post-order."""
    if isinstance(e, str):
        return
    op, args = e[0], e[1:]
    for a in (args[:1] if op == "pow" else args):
        conditions(a, out)
    if op == "/":
        out.append(f"{lean(args[1])} ≠ 0")
    if op == "sqrt":
        out.append(f"0 ≤ {lean(args[0])}")


REL = {">": ">", ">=": "≥", "<": "<", "<=": "≤"}


def expected_prove(program, name):
    try:
        st = ycert_check.find_statement(Path(program).read_text(), name)
    except ycert_check.Bad as e:
        raise Fail(f"{program}: {e}")
    binders = ", ".join(
        f"∀ {ident(v)} ∈ Set.Icc ({st.domain[v][0]} : ℝ) ({st.domain[v][1]} : ℝ)" for v in st.vars)
    lets = "".join(f"let {ident(n)} : ℝ := {lean(e)}; " for n, e in st.lets)
    claim = f"{lean(st.lhs)} {REL[st.rel]} {lean(st.rhs)}"
    conds = []
    for _, e in st.lets:
        conditions(e, conds)
    conditions(st.lhs, conds)
    conditions(st.rhs, conds)
    text = "import YCert.Interval\n\nset_option autoImplicit false\n\nnamespace YGate\n\n"
    text += f"def stmt : Prop := {binders}, {lets}{claim}\n\n"
    checks = [("check_stmt", "stmt", f"YProve.{ident(name)}")]
    if conds:
        text += f"def defined : Prop := {binders}, {lets}{' ∧ '.join(conds)}\n\n"
        checks.append(("check_defined", "defined", f"YProve.{ident(name)}.defined"))
    text += "end YGate\n"
    check = "import Gen.Proof\nimport Gen.Expected\n\nset_option autoImplicit false\n\n"
    for thm, prop, proof in checks:
        check += f"theorem YGate.{thm} : YGate.{prop} := {proof}\n"
    check += "\n" + "".join(f"#print axioms YGate.{thm}\n" for thm, _, _ in checks)
    return text, check, [c[0] for c in checks]


def read_dimacs(path):
    """The clauses of a DIMACS CNF file, read strictly."""
    header, clauses, cur = None, [], []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        t = line.split()
        if not t or t[0] == "c":
            continue
        if t[0] == "p":
            if header is not None or len(t) != 4 or t[1] != "cnf" or not t[2].isdigit() or not t[3].isdigit():
                raise Fail(f"{path}:{n}: not one `p cnf VARS CLAUSES` header")
            header = (int(t[2]), int(t[3]))
            continue
        if header is None:
            raise Fail(f"{path}:{n}: a clause before the header")
        for w in t:
            if not re.fullmatch(r"-?\d+", w):
                raise Fail(f"{path}:{n}: {w!r} is not a literal")
            x = int(w)
            if x == 0:
                clauses.append(cur)
                cur = []
            elif abs(x) > header[0]:
                raise Fail(f"{path}:{n}: literal {x} is past the header's {header[0]} variables")
            else:
                cur.append(x)
    if header is None or cur or len(clauses) != header[1]:
        raise Fail(f"{path}: the header and the clauses do not agree")
    return clauses


def expected_cnf(path):
    clauses = read_dimacs(path)

    def lit(x):
        return f"Int.ofNat {x}" if x > 0 else f"Int.negSucc {-x - 1}"

    body = ",\n  ".join("[" + ", ".join(lit(x) for x in c) + "]" for c in clauses)
    text = "import YCert.Lrat\n\nset_option autoImplicit false\n\nnamespace YGate\n\n"
    text += f"def cnf : List (List Int) := [\n  {body}]\n\n"
    text += "def stmt : Prop := ¬ ∃ a : Nat → Bool, ∀ c ∈ cnf, ∃ l ∈ c, a l.natAbs = decide (0 < l)\n\n"
    text += "end YGate\n"
    check = ("import Gen.Proof\nimport Gen.Expected\n\nset_option autoImplicit false\n\n"
             "theorem YGate.same_cnf : YUnsat.cnf = YGate.cnf := by decide +kernel\n\n"
             "theorem YGate.check_stmt : YGate.stmt := by\n"
             "  unfold YGate.stmt\n"
             "  rw [← YGate.same_cnf]\n"
             "  exact YUnsat.unsat\n\n"
             "#print axioms YGate.check_stmt\n")
    return text, check, ["check_stmt"]


# ── 3. building and checking ──

def lake_path():
    found = shutil.which("lake")
    if found:
        return found
    home = Path.home() / ".elan" / "bin" / "lake"
    if home.exists():
        return str(home)
    raise Fail("Lean is not installed: no `lake` on PATH or in ~/.elan/bin")


def toml(s):
    return json.dumps(s)


def run_gate(proof_file, expected, check, thms, library_dir, keep):
    lake = lake_path()
    if not (library_dir / ".lake" / "packages" / "mathlib").is_dir():
        raise Fail(f"the proof library is not set up: run `lake exe cache get` and `lake build` in {library_dir}")
    toolchain = (library_dir / "lean-toolchain").read_text().strip()
    ws = Path(tempfile.mkdtemp(prefix="y-lean-gate-"))
    try:
        (ws / "Gen").mkdir()
        (ws / "lean-toolchain").write_text(toolchain + "\n")
        (ws / "lakefile.toml").write_text(
            'name = "ygate"\n'
            f"packagesDir = {toml(str(library_dir / '.lake' / 'packages'))}\n\n"
            "[[require]]\n"
            'name = "ycert"\n'
            f"path = {toml(str(library_dir))}\n\n"
            "[[lean_lib]]\n"
            'name = "Gen"\n')
        shutil.copyfile(proof_file, ws / "Gen" / "Proof.lean")
        (ws / "Gen" / "Expected.lean").write_text(expected)
        (ws / "Gen" / "Check.lean").write_text(check)
        env = dict(os.environ)
        env["PATH"] = str(Path(lake).parent) + os.pathsep + env.get("PATH", "")
        t0 = time.monotonic()
        p = subprocess.run([lake, "build", "Gen.Check"], cwd=ws, env=env,
                           capture_output=True, text=True)
        seconds = time.monotonic() - t0
        out = p.stdout + p.stderr
        if p.returncode != 0:
            errs = [ln for ln in out.splitlines() if "error" in ln]
            tail = "\n".join((errs or out.splitlines())[-8:])
            raise Fail(f"lake build failed:\n{tail}")
        axioms = {}
        for m in re.finditer(r"'YGate\.(\w+)' (does not depend on any axioms|depends on axioms: \[([^\]]*)\])", out):
            axioms[m.group(1)] = set() if m.group(3) is None else {
                a.strip() for a in m.group(3).replace("\n", " ").split(",") if a.strip()}
        for t in thms:
            if t not in axioms:
                raise Fail(f"#print axioms printed nothing for YGate.{t}")
            extra = axioms[t] - ALLOWED_AXIOMS
            if extra:
                raise Fail(f"YGate.{t} depends on axioms beyond propext, Classical.choice and "
                           f"Quot.sound: {', '.join(sorted(extra))}")
        # leanchecker runs `lean`; the toolchain's own bin must come first.
        tc = subprocess.run([lake, "env", "printenv", "LEAN_SYSROOT"], cwd=ws, env=env,
                            capture_output=True, text=True).stdout.strip()
        if tc:
            env["PATH"] = str(Path(tc) / "bin") + os.pathsep + env["PATH"]
        t1 = time.monotonic()
        for mod in ("Gen.Proof", "Gen.Check"):
            q = subprocess.run([lake, "env", "leanchecker", mod], cwd=ws, env=env,
                               capture_output=True, text=True)
            if q.returncode != 0:
                tail = "\n".join((q.stdout + q.stderr).strip().splitlines()[-6:])
                raise Fail(f"leanchecker rejected {mod}:\n{tail}")
        replay = time.monotonic() - t1
        used = sorted(set().union(*axioms.values()))
        return seconds, replay, used
    finally:
        if keep:
            print(f"workspace kept: {ws}")
        else:
            shutil.rmtree(ws, ignore_errors=True)


def main(argv):
    args = list(argv)
    no_text = "--no-text-check" in args
    keep = "--keep" in args
    args = [a for a in args if a not in ("--no-text-check", "--keep")]
    library_dir = HERE.parent / "proofs" / "lean"
    try:
        if len(args) == 3 and args[0] == "--cnf":
            cnf, proof = args[1], args[2]
            what, library = f"{Path(cnf).name} has no satisfying assignment", "YCert.Lrat"
            expected, check, thms = expected_cnf(cnf)
        elif len(args) == 3 and not args[0].startswith("--"):
            program, name, proof = args
            what, library = f"prove {name} of {Path(program).name}", "YCert.Interval"
            expected, check, thms = expected_prove(program, name)
        else:
            print(__doc__.split("\n\n")[1], file=sys.stderr)
            return 2
        text = Path(proof).read_text()
        if not no_text:
            text_check(text, library)
        seconds, replay, used = run_gate(Path(proof), expected, check, thms, library_dir, keep)
    except Fail as e:
        print(f"lean_gate: REJECTED: {e}")
        return 1
    except OSError as e:
        print(f"lean_gate: REJECTED: {e}")
        return 1
    print(f"lean_gate: OK: Lean proves that {what} ({Path(proof).name}; lake build {seconds:.1f} s; "
          f"axioms: {', '.join(used) if used else 'none'}; leanchecker replayed it in {replay:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
