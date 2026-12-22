#!/usr/bin/env python3
"""Deliberate breaks of the all-input proof about exact_pv's PTX.

    python3 tools/ptx_coq/proof_breaks.py OUTDIR [--jobs N] [--only NAME ...]

The proof (proofs/ExactPvPtxThread.v, then ExactPvPtxLaunch.v) says what the
kernel in proofs/ExactPvPtx.v does for every input. If it would also go through
for a kernel that does something else, it says nothing. So:

- KERNEL breaks: every line of the body is dropped, swapped with the next, and
  has each operand, type, comparison, immediate, guard and operation changed,
  one at a time, and each declared parameter is dropped or swapped with the
  next. For each, coqc is asked to check the two proof files with that
  kernel in place of the real one, and separately the broken kernel is RUN by
  the same semantics on a set of threads (inside the contract, and with masks
  off, a negative T and wrapped indices) and compared with the real one: the
  trace of loads and stores, the final memory, the exit. The two answers are
  independent. "PROVED, but differs" must never happen.
- STATEMENT breaks: a field of the contract made True, a premise of the race
  theorem dropped, the source formula or a reading of memory changed. Each must
  make a proof file fail, except the few marked as harmless on purpose.

A run that hits the time or memory limit counts as "not proved", and is shown
as such. OUTDIR gets breaks.tsv, one row per break, and summary.txt. Exit
status 0 only if every break came out as it should.
"""
import argparse
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_certificate as checker                                  # noqa: E402

PROOFS = HERE.parents[1] / "proofs"
SECONDS = 40
MEMORY = 3 << 30


def coqc(directory, name):
    """('ok' | 'fails' | 'time' | 'memory', first line of the error)."""
    try:
        run = subprocess.run(
            ["coqc", "-w", "none", "-Q", ".", "", f"{name}.v"], cwd=directory,
            capture_output=True, text=True, timeout=SECONDS,
            preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_DATA, (MEMORY, MEMORY)))
    except subprocess.TimeoutExpired:
        return "time", f"over {SECONDS} s on {name}.v"
    said = (run.stdout + run.stderr).strip()
    if run.returncode == 0:
        return ("ok", said) if "Axioms:" not in said else ("fails", "rests on an axiom")
    if run.returncode < 0 or "not enough memory" in said or "Out of memory" in said:
        return "memory", f"over {MEMORY >> 30} GB on {name}.v"
    where = re.search(r'line (\d+)', said)
    error = said.split("Error:", 1)[-1].strip().split("\n")[0] if "Error:" in said else said[-120:]
    return "fails", f"{name}.v:{where.group(1) if where else '?'}: {error[:140]}"


# ---------------------------------------------------------------------------
# The kernel, line by line
# ---------------------------------------------------------------------------

PARAMS = re.compile(r"^  k_params := \[(.*)\];$", re.M)


def kernel_params(source):
    """The declared parameters, each as Coq writes it."""
    return re.findall(r'\((?:PU64|PB32), "\w+"\)', PARAMS.search(source)[1])


def split_kernel(source):
    """The text before the body, its lines, and the text after it."""
    head, rest = source.split("  k_body := [\n", 1)
    body, tail = rest.split("\n  ]\n|}.", 1)
    lines = [l.strip().removesuffix(";") for l in body.split("\n")]
    return head + "  k_body := [\n", lines, "\n  ]\n|}."


OTHER_OP = {
    "Add32": "MulLo32", "MulLo32": "Add32", "Add64": "MulLo64", "MulLo64": "Add64",
    "CvtS64S32": "CvtU64U32", "CvtU64U32": "CvtS64S32",
    "LdGlobalU32": "LdGlobalS8", "LdGlobalS8": "LdGlobalU32",
}
OTHER_WORD = {
    "S32": ["U32"], "U32": ["S32"], "S64": ["U64"], "U64": ["S64"],
    "CLt": ["CLe", "CGe"], "CGe": ["CGt", "CLt"],
    "CtaidX": ["CtaidY"], "CtaidY": ["TidX"], "TidX": ["CtaidX"],
}


def line_breaks(line, params, labels):
    """(what changed, the changed line) for one body line."""
    out = []
    m = re.fullmatch(r"Ins (Always|\(GIf(?:Not)? \d+\)) \((\w+) (.*)\)", line)
    if not m:
        return out
    guard, op, args = m.groups()

    def put(what, g=guard, o=op, a=args):
        out.append((what, f"Ins {g} ({o} {a})"))

    g = re.fullmatch(r"\((GIf(?:Not)?) (\d+)\)", guard)
    if g:
        put("guard gone", g="Always")
        put("guard flipped", g=f"({'GIfNot' if g[1] == 'GIf' else 'GIf'} {g[2]})")
        put("guard from another predicate", g=f"({g[1]} {int(g[2]) - 1 if int(g[2]) else 1})")
    if op in OTHER_OP:
        put(f"{op} -> {OTHER_OP[op]}", o=OTHER_OP[op])
    for t in re.finditer(r'"([^"]*)"|\bImm32 (\d+)|\bReg32 (\d+)|\b(\d+)\b|\b([A-Z]\w*)\b', args):
        text, a, b = t.group(0), t.start(), t.end()

        def sub(new):
            return args[:a] + new + args[b:]
        if t[1] is not None:
            pool = params if t[1] in params else labels
            put(f"{text} -> another name", a=sub('"' + pool[(pool.index(t[1]) + 1) % len(pool)] + '"'))
        elif t[2] is not None:
            put(f"{text} -> {int(t[2]) + 1}", a=sub(f"Imm32 {int(t[2]) + 1}"))
        elif t[3] is not None:
            n = int(t[3])
            put(f"%r{n} -> %r{n - 1 if n else 1}", a=sub(f"Reg32 {n - 1 if n else 1}"))
        elif t[4] is not None:
            n = int(t[4])
            put(f"register {n} -> {n - 1 if n else 1} (at {a})", a=sub(str(n - 1 if n else 1)))
        else:
            for new in OTHER_WORD.get(t[5], []):
                put(f"{text} -> {new}", a=sub(new))
    return out


def param_breaks(lines, params):
    """The header: a driver fills the parameters by position."""
    for i, p in enumerate(params):
        yield f"Kp{i}.drop", f"parameter {i} gone: {p}", lines, params[:i] + params[i + 1:]
        if i + 1 < len(params):
            yield (f"Kp{i}.swap", f"parameters {i} and {i + 1} swapped: {p}", lines,
                   params[:i] + [params[i + 1], p] + params[i + 2:])


def kernel_breaks(lines):
    params = [m[1] for l in lines if (m := re.search(r'LdParam\w+ \d+ "(\w+)"', l))]
    labels = [m[1] for l in lines if (m := re.fullmatch(r'Label "(.*)"', l))]
    for i, line in enumerate(lines):
        yield f"K{i:02}.drop", f"line {i} gone: {line}", lines[:i] + lines[i + 1:]
        if i + 1 < len(lines):
            yield (f"K{i:02}.swap", f"lines {i} and {i + 1} swapped",
                   lines[:i] + [lines[i + 1], line] + lines[i + 2:])
        for n, (what, new) in enumerate(line_breaks(line, params, labels)):
            yield f"K{i:02}.{n}", f"line {i}: {what}: {line}", lines[:i] + [new] + lines[i + 1:]


# The two kernels, run side by side. [arg] takes parameters the contract would
# not allow, so the masks, the signed loop bound and the wraps are used too.
JUDGE = """
From Stdlib Require Import ZArith List String Bool.
Require Import PtxSubset ExactPvPtx ExactPvPtxThread ExactPvPtxLaunch.
Import ListNotations.
Local Open Scope Z_scope.
Definition broken : kernel := {| k_version := (7%nat, 8%nat); k_target := "sm_89"%string;
  k_address_size := 64%nat; k_name := "exact_pv"%string; k_params := [@@PARAMS@@]%string;
  k_notes := []; k_maxnreg := None; k_decls := k_decls exact_pv;
  k_body := (@@BODY@@)%string |}.
Definition memory : Z -> option Z := bytes_at [(4096, 256); (8193, 128); (12288, 512)].
Definition same_event (a b : event) : bool :=
  match a, b with
  | Load x n, Load y m => (x =? y) && (n =? m)
  | Store x n v, Store y m w => (x =? y) && (n =? m) && (v =? w)
  | _, _ => false
  end.
Fixpoint same_events (a b : list event) : bool :=
  match a, b with
  | [], [] => true
  | x :: a, y :: b => same_event x y && same_events a b
  | _, _ => false
  end.
Definition same_byte (a b : option Z) : bool :=
  match a, b with Some x, Some y => x =? y | None, None => true | _, _ => false end.
Definition same_memory (a b : Z -> option Z) : bool :=
  forallb (fun i => same_byte (a (12280 + Z.of_nat i)) (b (12280 + Z.of_nat i))) (seq 0 528).
Definition same_run (g : args) (t : thread) : bool :=
  let values := [aP g; aV g; aOut g; aT g; aD g; aQ g; aNP g; aNV g; aNO g] in
  let e k := mk_env (by_position (k_params k) values) t in
  match run 1000 exact_pv (e exact_pv) (init memory), run 1000 broken (e broken) (init memory) with
  | Finished a, Finished b => same_events (events a) (events b) && same_memory (mem a) (mem b)
  | _, _ => false
  end.
Definition cases : list (args * thread) :=
  let g T D Q NP NV NO := mk_args 4096 8193 12288 T D Q NP NV NO in
  [ (g 3 2 2 12 12 8, mk_thread 1 1 1); (g 3 2 2 12 12 8, mk_thread 0 0 0);
    (g 5 3 4 40 30 24, mk_thread 3 1 2); (g 5 3 4 40 30 24, mk_thread 2 0 1);
    (g 2 7 3 12 28 42, mk_thread 1 1 6); (g 1 1 1 1 1 1, mk_thread 0 0 0);
    (* masks that cut the loads, the store, or both *)
    (g 5 3 4 7 30 24, mk_thread 1 0 2); (g 5 3 4 40 8 24, mk_thread 0 0 1);
    (g 5 3 4 40 30 5, mk_thread 3 1 2); (g 5 3 4 0 0 0, mk_thread 1 1 1);
    (g 3 2 2 9 12 7, mk_thread 1 1 1); (g 3 2 2 12 11 8, mk_thread 1 1 1);
    (* no iteration: T = 0, and T read as negative *)
    (g 0 2 2 12 12 8, mk_thread 1 1 1); (g 4294967293 2 2 12 12 8, mk_thread 0 0 1);
    (* indices that wrap: D = 2^30, then a coordinate near 2^32 *)
    (g 6 1073741824 1 64 1 4, mk_thread 0 0 0); (g 3 4294967295 5 12 12 30, mk_thread 2 1 6) ].
Definition verdict : list bool := map (fun c => same_run (fst c) (snd c)) cases.
Eval vm_compute in (List.length cases, List.length (filter negb verdict), wf_kernel broken).
"""


def run_kernel_break(base, scratch, item):
    name, what, lines, *header = item
    start = time.time()
    body = "[" + ";\n    ".join(lines) + "]"
    mine = Path(tempfile.mkdtemp(prefix=f"{name}_", dir=scratch))
    # Does it do anything else?  Judged against the REAL proofs' definitions.
    judge = mine / "judge"
    shutil.copytree(base, judge)
    params = header[0] if header else kernel_params((base / "ExactPvPtx.v").read_text())
    (judge / "Judge.v").write_text(JUDGE.replace("@@BODY@@", body).replace("@@PARAMS@@", "; ".join(params)))
    state, said = coqc(judge, "Judge")
    m = re.search(r"= \((\d+)%?\w*, (\d+)%?\w*, (true|false)\)", " ".join(said.split()))
    if state != "ok" or not m:
        behaves = f"not judged: {state} {said[:200]}"
    else:
        behaves = "same" if m[2] == "0" else f"differs in {m[2]} of {m[1]}"
        if m[3] == "false":
            behaves += ", not well formed"
    # Do the proofs go through for it?
    proof = mine / "proof"
    shutil.copytree(base, proof)
    for stale in ("ExactPvPtx", "ExactPvPtxThread", "ExactPvPtxLaunch"):
        (proof / f"{stale}.vo").unlink()
    head, _, tail = split_kernel((proof / "ExactPvPtx.v").read_text())
    head = PARAMS.sub(lambda _: f"  k_params := [{'; '.join(params)}];", head)
    (proof / "ExactPvPtx.v").write_text(head + "    " + ";\n    ".join(lines) + tail + "\n")
    for part in ("ExactPvPtx", "ExactPvPtxThread", "ExactPvPtxLaunch"):
        state, said = coqc(proof, part)
        if state != "ok":
            break
    shutil.rmtree(mine)
    proved = "PROVED" if state == "ok" else "not proved"
    good = not behaves.startswith("not judged") and (
        state != "ok" or behaves == "same") and not (part == "ExactPvPtx" and state != "ok")
    return (name, what, proved, "" if state == "ok" else said, behaves, good, time.time() - start)


# ---------------------------------------------------------------------------
# The statements
# ---------------------------------------------------------------------------

LAUNCH, THREADS, THREAD = "ExactPvPtxLaunch", "PtxThreads", "ExactPvPtxThread"

STATEMENTS = [
    # (name, file, what, find, replace with, must fail?)
    ("C.shape", LAUNCH, "the shape checks gone",
     "  shape_ok : ExactPvLaunchContract.checked_shape (B L) (Q L) (T L) (D L);", "  shape_ok : True;", True),
    ("C.P_aligned", LAUNCH, "P may be misaligned", "  P_aligned : P_ptr L mod 4 = 0;", "  P_aligned : True;", True),
    ("C.Out_aligned", LAUNCH, "Out may be misaligned", "  Out_aligned : Out_ptr L mod 8 = 0;", "  Out_aligned : True;", True),
    ("C.P_fits", LAUNCH, "P may run past 2^64", "/\\ P_ptr L + 4 * (B L * Q L * T L) <= two64;", "/\\ True;", True),
    ("C.V_fits", LAUNCH, "V may run past 2^64", "/\\ V_ptr L + B L * T L * D L <= two64;", "/\\ True;", True),
    ("C.Out_fits", LAUNCH, "Out may run past 2^64", "/\\ Out_ptr L + 8 * (B L * Q L * D L) <= two64;", "/\\ True;", True),
    ("C.P_there", LAUNCH, "P's bytes may be missing",
     "  P_there : there (before L) (P_ptr L) (4 * (B L * Q L * T L));", "  P_there : True;", True),
    ("C.V_there", LAUNCH, "V's bytes may be missing",
     "  V_there : there (before L) (V_ptr L) (B L * T L * D L);", "  V_there : True;", True),
    ("C.Out_there", LAUNCH, "Out's bytes may be missing",
     "  Out_there : there (before L) (Out_ptr L) (8 * (B L * Q L * D L));", "  Out_there : True;", True),
    ("C.Out_there_4", LAUNCH, "half of Out's bytes may be missing",
     "  Out_there : there (before L) (Out_ptr L) (8 *", "  Out_there : there (before L) (Out_ptr L) (4 *", True),
    ("C.apart_P", LAUNCH, "Out may overlap P",
     "  Out_apart_P : apart (Out_ptr L) (8 * (B L * Q L * D L)) (P_ptr L) (4 * (B L * Q L * T L));", "  Out_apart_P : True;", True),
    ("C.apart_V", LAUNCH, "Out may overlap V",
     "  Out_apart_V : apart (Out_ptr L) (8 * (B L * Q L * D L)) (V_ptr L) (B L * T L * D L);", "  Out_apart_V : True;", True),
    ("C.bytes", LAUNCH, "memory may hold more than bytes", "  bytes : holds_bytes (before L)\n", "  bytes : True\n", True),
    ("S.p_row", LAUNCH, "the source reads P at row b*Q", "((b * Q L + q) * T L + Z.of_nat t))\n", "((b * Q L) * T L + Z.of_nat t))\n", True),
    ("S.v_column", LAUNCH, "the source reads V without d", "((b * T L + Z.of_nat t) * D L + d)))", "((b * T L + Z.of_nat t) * D L)))", True),
    ("S.one_more", LAUNCH, "the source sums T + 1 terms", "    (Z.to_nat (T L)).\n", "    (S (Z.to_nat (T L))).\n", True),
    ("S.u8", LAUNCH, "V read as unsigned", "if x <? 128 then x else x - 256 | None", "x | None", True),
    ("S.i32", LAUNCH, "P read as signed", "match load_bytes m a 4 with Some v => v |",
     "match load_bytes m a 4 with Some v => (if v <? 2147483648 then v else v - two32) |", True),
    ("S.u64", LAUNCH, "the output read as unsigned", "Some (if v <? 9223372036854775808 then v else v - two64)", "Some v", True),
    ("S.grid", LAUNCH, "the grid is (B, Q), not (Q, B)",
     "  mk_thread ((Z.of_nat i / D L) mod Q L) (Z.of_nat i / D L / Q L)",
     "  mk_thread (Z.of_nat i / D L / Q L) ((Z.of_nat i / D L) mod Q L)", True),
    ("S.args", LAUNCH, "T and D passed in the other order", "Out_ptr L; T L; D L; Q L;", "Out_ptr L; D L; T L; Q L;", True),
    ("S.params", LAUNCH, "any parameters, in any order", "  k_params k = k_params exact_pv -> k_body k", "  True -> k_body k", True),
    ("S.elsewhere", LAUNCH, "every byte of memory unchanged, the output too",
     "       /\\ (forall x, ~ (Out_ptr L <= x < Out_ptr L + 8 * (B L * Q L * D L)) ->\n", "       /\\ (forall x, True ->\n", True),
    ("S.fewer_steps", LAUNCH, "one step fewer than the threads take",
     "(n <= thread_count L * thread_steps L)%nat)", "(n < thread_count L * thread_steps L)%nat)", True),
    ("R.store_store", THREADS, "two threads may store to one byte",
     "  ~ stores_byte (events (last j)) x /\\ ~ loads_byte (events (last j)) x.\n\n(** Thread",
     "  True /\\ ~ loads_byte (events (last j)) x.\n\n(** Thread", True),
    ("R.store_load", THREADS, "a thread may load what another stores",
     "  ~ stores_byte (events (last j)) x /\\ ~ loads_byte (events (last j)) x.\n\n(** Thread",
     "  ~ stores_byte (events (last j)) x /\\ True.\n\n(** Thread", True),
    ("O.args_ok", THREAD, "the parameters may be of any size", "  pattern64 (aP g) /\\ pattern64 (aV g)", "  True /\\ pattern64 (aV g)", True),
    ("O.address", THREAD, "the weights sit 4 bytes further on", "load_bytes m (P + 4 * i) 4 = Some (Pf i)", "load_bytes m (P + 4 * i + 4) 4 = Some (Pf i)", True),
    # Harmless on purpose: a script that calls everything broken is caught here.
    ("H.comment", LAUNCH, "HARMLESS: a comment changed", "(** The nine parameters. *)", "(** The 9 parameters. *)", False),
    ("H.weaker", LAUNCH, "HARMLESS: one step more allowed than the threads take",
     "(n <= thread_count L * thread_steps L)%nat)", "(n <= 0 + thread_count L * thread_steps L)%nat)", False),
]


def run_statement_break(base, scratch, item):
    name, file, what, find, new, must_fail = item
    start = time.time()
    mine = Path(tempfile.mkdtemp(prefix=f"{name}_", dir=scratch)) / "p"
    shutil.copytree(base, mine)
    text = (mine / f"{file}.v").read_text()
    if text.count(find) < 1:
        return (name, what, "NOT APPLIED", f"`{find[:60]}` is not in {file}.v", "", False, 0.0)
    (mine / f"{file}.v").write_text(text.replace(find, new, 1))
    order = [f for f in (THREADS, THREAD, LAUNCH) if f in (file, LAUNCH) or file == THREADS]
    for part in order:
        (mine / f"{part}.vo").unlink()
    for part in order:
        state, said = coqc(mine, part)
        if state != "ok":
            break
    shutil.rmtree(mine.parent)
    proved = "PROVED" if state == "ok" else "not proved"
    return (name, what, proved, "" if state == "ok" else said, "must fail" if must_fail else "must pass",
            (state != "ok") == must_fail, time.time() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--only", nargs="*", help="names, or beginnings of names")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with tempfile.TemporaryDirectory(prefix="y_proof_breaks_") as tmp:
        base = Path(tmp) / "base"
        base.mkdir()
        needs = checker.closure(PROOFS, checker.ROOT)
        for n in needs:
            shutil.copy(PROOFS / f"{n}.v", base)
        checker.compile_all(base, needs)
        for junk in base.iterdir():
            if junk.suffix not in (".v", ".vo"):
                junk.unlink()
        _, lines, _ = split_kernel((base / "ExactPvPtx.v").read_text())
        assert len(lines) == 78, f"the kernel has {len(lines)} lines, not 78"
        jobs = [(run_kernel_break, ("K.none", "HARMLESS: the kernel as it is", lines))]
        jobs += [(run_kernel_break, k) for k in kernel_breaks(lines)]
        params = kernel_params((base / "ExactPvPtx.v").read_text())
        assert len(params) == 9, f"the kernel declares {len(params)} parameters, not 9"
        jobs += [(run_kernel_break, p) for p in param_breaks(lines, params)]
        jobs += [(run_statement_break, s) for s in STATEMENTS]
        if args.only:
            jobs = [j for j in jobs if any(j[1][0].startswith(o) for o in args.only)]
        scratch = Path(tmp) / "runs"
        scratch.mkdir()
        rows = []
        with ThreadPoolExecutor(args.jobs) as pool, open(args.outdir / "breaks.tsv", "w") as tsv:
            tsv.write("name\tchange\tproof\twhy not\tbehaviour (kernel) or what was asked (statement)\tas it should be\n")
            for row in pool.map(lambda j: j[0](base, scratch, j[1]), jobs):
                rows.append(row)
                tsv.write("\t".join(str(x).replace("\t", " ").replace("\n", " ") for x in row[:5])
                          + ("\tyes\n" if row[5] else "\tNO\n"))
                tsv.flush()
    kernel = [r for r in rows if r[0].startswith("K") and r[0] != "K.none"]
    differ = [r for r in kernel if r[4].startswith("differs")]
    statement = [r for r in rows if not r[0].startswith("K")]
    wrong = [r for r in rows if not r[5]]
    limits = [r for r in rows if r[3].startswith("over ")]
    say = [
        f"{len(kernel)} breaks of the kernel: {len(differ)} do something else on the runs, "
        f"{sum(r[4].startswith('same') for r in kernel)} do not",
        f"  of the {len(differ)} that do: {sum(r[2] == 'not proved' for r in differ)} not proved, "
        f"{sum(r[2] == 'PROVED' for r in differ)} PROVED (must be 0)",
        f"  of the others: {sum(r[2] == 'PROVED' for r in kernel if r not in differ)} proved, "
        f"{sum(r[2] != 'PROVED' for r in kernel if r not in differ)} not proved",
        f"{sum(r[4] == 'must fail' for r in statement)} breaks of a statement: "
        f"{sum(r[4] == 'must fail' and r[5] for r in statement)} not proved, as they must be",
        f"harmless changes that must pass: {sum(r[5] for r in rows if r[4] == 'must pass' or r[0] == 'K.none')}"
        f" of {sum(r[4] == 'must pass' or r[0] == 'K.none' for r in rows)} passed",
        f"stopped by the {SECONDS} s or {MEMORY >> 30} GB limit (counted as not proved): {len(limits)}",
        f"not as they should be: {len(wrong)}" + "".join(f"\n  {r[0]}: {r[1]}: {r[2]} {r[3]} {r[4]}" for r in wrong),
        f"{time.time() - started:.0f} s with {args.jobs} jobs",
    ]
    (args.outdir / "summary.txt").write_text("\n".join(say) + "\n")
    print("\n".join(say))
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
