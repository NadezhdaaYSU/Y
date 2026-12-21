#!/usr/bin/env python3
"""Deliberate breaks: each must be caught, or be shown to change no answer.

    breaks.py REPO CASES WORK [--quick] [IDS...]

REPO is the repository root (its proofs/ is copied, never edited), CASES a
directory where run.sh already ran (its GPU outputs are reused: a semantics
break changes what Coq predicts, not what the GPU did), WORK a scratch dir.

Two kinds:
  sem  a change to PtxSubset.v's semantics.  First: does the whole file still
       compile (its own lemmas may catch it)?  Then, with the lemma section cut
       off so the GPU check is judged alone, the driver is rebuilt and
       `driver check CASES jit` run.  Caught = its summary line counts a case
       that differs or is refused; a driver that stops without a summary is
       an ERROR, not a catch.  --quick: CASES holds `run.sh OUT quick` cases.
  coq  a change to the tie between the term and the text (ExactPvPtx.v) or to
       the printer or the well-formedness check.  Caught = coqc refuses
       PtxSubset.v or ExactPvPtx.v; the message names the theorem.

Writes WORK/breaks.tsv and WORK/<id>/*.log.  Each old text must occur exactly
once in its file, or the break is reported as not applied.
"""
import os
import re
import shutil
import subprocess
import sys

NL = "\n"

SEM = [
    ("S1", "cvt.s64.s32 zero-extends", "Next (w64 s d (u64 (sgn32 x)))", "Next (w64 s d x)"),
    ("S2", "cvt.u64.u32 sign-extends", "Some x => Next (w64 s d x) | None", "Some x => Next (w64 s d (u64 (sgn32 x))) | None"),
    ("S3", "ld.global.s8 zero-extends", "d (sext8 b))", "d b)"),
    ("S4", "ld.global.s8: 127 read as negative", "if b <? 128 then b else b + (two32 - 256)", "if b <? 127 then b else b + (two32 - 256)"),
    ("S5", "setp .u32 compares the signed readings", "| U32 => cmp_holds c x y end", "| U32 => cmp_holds c (sgn32 x) (sgn32 y) end"),
    ("S6", "setp .s32 compares the patterns", "match t with S32 => cmp_holds c (sgn32 x) (sgn32 y)", "match t with S32 => cmp_holds c x y"),
    ("S7", "signed reading: 2^31 - 1 read as negative", "if z <? 2147483648 then z else z - two32", "if z <? 2147483647 then z else z - two32"),
    ("S8", "le is lt", "CLe => x <=? y", "CLe => x <? y"),
    ("S9", "gt with its operands swapped", "CGt => y <? x", "CGt => x <? y"),
    ("S10", "32-bit add does not wrap", "Next (w32 s d (u32 (x + y)))", "Next (w32 s d (x + y))"),
    ("S11", "32-bit mul.lo does not wrap", "Next (w32 s d (u32 (x * y)))", "Next (w32 s d (x * y))"),
    ("S12", "64-bit add does not wrap", "Next (w64 s d (u64 (x + y)))", "Next (w64 s d (x + y))"),
    ("S13", "64-bit mul.lo wraps at 2^63", "Next (w64 s d (u64 (x * y)))", "Next (w64 s d ((x * y) mod 9223372036854775808))"),
    # Not "shl.b64 does not clamp": for n >= 64, x * 2^n mod 2^64 is 0 anyway,
    # so that change gives the same answers (and builds numbers of 2^32 bits
    # for the large shift amounts, which is why the semantics clamps).
    ("S14", "shl.b64 by 64 or more leaves the value unchanged", "(if n <? 64 then u64 (x * 2 ^ n) else 0)", "(if n <? 64 then u64 (x * 2 ^ n) else x)"),
    ("S15", "shl.b64 takes the amount mod 64 (as x86 does)", "(if n <? 64 then u64 (x * 2 ^ n) else 0)", "(u64 (x * 2 ^ (n mod 64)))"),
    ("S16", "shl.b64 clamps at 32", "(if n <? 64 then u64", "(if n <? 32 then u64"),
    ("S17", "u32 wraps at 2^31", "Definition u32 (z : Z) : Z := z mod two32.", "Definition u32 (z : Z) : Z := z mod 2147483648."),
    ("S18", "@!%p acts as @%p", "| GIfNot q => option_map negb (prd s q)", "| GIfNot q => prd s q"),
    ("S19", "a predicated-off instruction still runs", "| Some false => Next (bump s)", "| Some false => exec k e s o"),
    ("S20", "and.pred is or", "Next (wp s d (x && y))", "Next (wp s d (x || y))"),
    ("S21", "loads are big-endian", "Some (b + 256 * rest)", "Some (b * 2 ^ (8 * Z.of_nat k) + rest)"),
    ("S22", "a store does not reach memory (only the trace)", "(store_bytes (mem s) ad 8 x) (Store ad 8 x :: events s))", "(mem s) (Store ad 8 x :: events s))"),
    ("S23", "%ctaid.y reads %ctaid.x", "CtaidY => ctaid_y t", "CtaidY => ctaid_x t"),
    ("S24", "%tid.x reads 0", "TidX => tid_x t end", "TidX => 0 end"),
    ("S25", "an immediate is one too large", "| Imm32 k => Some k", "| Imm32 k => Some (k + 1)"),
    ("S26", "falling off the end faults", "| None => Exit s", "| None => Fault \"fell off the end\"%string"),
    # Expected to change no answer: a label line does nothing, so landing on
    # the line after it is the same run.  Listed to show the check is not
    # merely "anything differs".
    ("S27", "a branch lands on the line after its label (no answer changes)", "| Some i => Next (jump s i)", "| Some i => Next (jump s (S i))"),
]

COQ = [
    ("C1", "the text changes one byte (u32 -> s32), the term does not",
     "ExactPvPtx.v", [("setp.lt.u32 %p2, %r17, %r3;", "setp.lt.s32 %p2, %r17, %r3;")]),
    ("C2", "a reader that misreads a type: U32 -> S32 in one setp",
     "ExactPvPtx.v", [("(Setp32 CLt U32 2 (Reg32 17) (Reg32 3))", "(Setp32 CLt S32 2 (Reg32 17) (Reg32 3))")]),
    ("C3", "a reader that misreads a register: the loop step reads %r15",
     "ExactPvPtx.v", [("(Add32 U32 14 (Reg32 14) (Imm32 1))", "(Add32 U32 14 (Reg32 15) (Imm32 1))")]),
    ("C4", "a reader that drops an instruction: @!%p3 mov.u32 %r21, 0",
     "ExactPvPtx.v", [("    Ins (GIfNot 3) (MovU32 21 (Imm32 0));" + NL, "")]),
    ("C5", "a reader that misreads a guard: @!%p6 as @%p6",
     "ExactPvPtx.v", [("Ins (GIfNot 6)", "Ins (GIf 6)")]),
    ("C6", "the printer drops the comma between parameters",
     "PtxSubset.v", [('(param_str p ++ ",") :: params_lines rest', "param_str p :: params_lines rest")]),
    ("C7", "the printer writes @!%p as @%p",
     "PtxSubset.v", [('| GIfNot p => "@!" ++ regp p ++ " "', '| GIfNot p => "@" ++ regp p ++ " "')]),
    ("C8", "a branch to a label that does not exist (term and text both renamed)",
     "ExactPvPtx.v", [('(Bra "$LOOP_END_1")', '(Bra "$LOOP_END_9")'), ("@%p0 bra $LOOP_END_1;", "@%p0 bra $LOOP_END_9;")]),
    ("C9", "a comment that hides a line break: ptxas would read a branch the semantics ignores",
     "ExactPvPtx.v", [('Note "for t in ..."', 'Note "for t in ...' + NL + '    bra $LOOP_END_1;"'),
                      ("    // for t in ..." + NL, "    // for t in ..." + NL + "    bra $LOOP_END_1;" + NL)]),
    ("C10", "a 32-bit address size (term and text)",
     "ExactPvPtx.v", [("k_address_size := 64%nat;", "k_address_size := 32%nat;"), (".address_size 64", ".address_size 32")]),
    ("C11", "one register too few declared (term and text)",
     "ExactPvPtx.v", [("DeclB32 38", "DeclB32 37"), (".reg .b32 %r<38>;", ".reg .b32 %r<37>;")]),
]

LEMMAS = "(* ------------------------------------------------------------------ *)\n(** ** Small facts the semantics rests on"


def sh(cmd, cwd=None, timeout=1200):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)


def apply(path, edits):
    s = open(path).read()
    for old, new in edits:
        if s.count(old) != 1:
            return f"old text occurs {s.count(old)} times: {old!r}"
        s = s.replace(old, new)
    open(path, "w").write(s)
    return None


def coqc(d, f):
    r = sh(["coqc", "-Q", ".", "", f], cwd=d)
    return r.returncode == 0, (r.stdout + r.stderr)


def first_error(text):
    lines = [l for l in text.splitlines() if l.strip() and "deprecated" not in l and not l.startswith("[")]
    for i, l in enumerate(lines):
        if l.startswith("Error"):
            return " ".join(lines[max(0, i - 1):i + 3])[:300]
    return " ".join(lines[-3:])[:300]


def main():
    repo, cases, work = sys.argv[1:4]
    rest = sys.argv[4:]
    quick = "--quick" in rest
    only = set(a for a in rest if a != "--quick")
    tools = os.path.join(repo, "tools", "ptx_coq")
    os.makedirs(work, exist_ok=True)
    rows = []
    for bid, what, old, new in SEM:
        if only and bid not in only:
            continue
        d = os.path.join(work, bid)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(os.path.join(d, "proofs"))
        for f in ("PtxSubset.v", "ExactPvPtx.v"):
            shutil.copy(os.path.join(repo, "proofs", f), os.path.join(d, "proofs", f))
        err = apply(os.path.join(d, "proofs", "PtxSubset.v"), [(old, new)])
        if err:
            rows.append((bid, "sem", what, "NOT APPLIED", err, ""))
            continue
        ok, out = coqc(os.path.join(d, "proofs"), "PtxSubset.v")
        lemma = "lemmas still prove" if ok else "coqc refuses: " + first_error(out)
        open(os.path.join(d, "coqc_whole_file.log"), "w").write(out)
        # The GPU check alone: cut the lemma section, rebuild, compare.
        p = os.path.join(d, "proofs", "PtxSubset.v")
        s = open(p).read()
        assert s.count(LEMMAS) == 1, "the lemma marker moved"
        open(p, "w").write(s[: s.index(LEMMAS)])
        b = sh([os.path.join(tools, "build.sh"), os.path.join(d, "proofs"), os.path.join(d, "build")])
        open(os.path.join(d, "build.log"), "w").write(b.stdout + b.stderr)
        if b.returncode != 0:
            rows.append((bid, "sem", what, "BUILD FAILED", first_error(b.stdout + b.stderr), lemma))
            continue
        try:
            c = sh([os.path.join(d, "build", "driver"), "check", cases, "jit"] + (["quick"] if quick else []), timeout=3600)
        except subprocess.TimeoutExpired:
            rows.append((bid, "sem", what, "ERROR", "the check did not finish in 3600 s", lemma))
            print(bid, "ERROR timeout", flush=True)
            write_rows(work, rows)
            continue
        open(os.path.join(d, "check.log"), "w").write(c.stdout + c.stderr)
        summary = (c.stdout.strip().splitlines() or ["(no output)"])[-1]
        bad = [l.split(":")[0] for l in c.stdout.splitlines() if l.startswith(("MISMATCH", "REFUSED"))]
        m = re.search(r"(\d+) cases, (\d+) agree, (\d+) differ, (\d+) refused, (\d+) missing", summary)
        if not m:
            caught = "ERROR"
            summary = first_error(c.stdout + c.stderr)
        elif int(m.group(5)) > 0:
            caught = "ERROR"
        elif int(m.group(3)) + int(m.group(4)) > 0:
            caught = "CAUGHT"
        else:
            caught = "missed"
        rows.append((bid, "sem", what, caught, summary + " | first: " + ", ".join(bad[:4]), lemma))
        print(bid, caught, summary, flush=True)
        write_rows(work, rows)
    for bid, what, f, edits in COQ:
        if only and bid not in only:
            continue
        d = os.path.join(work, bid)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        for g in ("PtxSubset.v", "ExactPvPtx.v"):
            shutil.copy(os.path.join(repo, "proofs", g), os.path.join(d, g))
        err = apply(os.path.join(d, f), edits)
        if err:
            rows.append((bid, "coq", what, "NOT APPLIED", err, ""))
            continue
        ok1, out1 = coqc(d, "PtxSubset.v")
        ok2, out2 = coqc(d, "ExactPvPtx.v") if ok1 else (False, "")
        open(os.path.join(d, "coqc.log"), "w").write(out1 + out2)
        if ok1 and ok2:
            rows.append((bid, "coq", what, "missed", "both files compile", ""))
        else:
            rows.append((bid, "coq", what, "CAUGHT", ("PtxSubset.v: " if not ok1 else "ExactPvPtx.v: ") + first_error(out1 if not ok1 else out2), ""))
        print(bid, rows[-1][3], rows[-1][4][:150], flush=True)
    write_rows(work, rows)


def write_rows(work, rows):
    # Rewritten after every break, so a run that stops keeps what it found.
    with open(os.path.join(work, "breaks.tsv"), "w") as fh:
        fh.write("id\tkind\tbreak\tresult\tdetail\tthe file's own lemmas\n")
        for r in rows:
            fh.write("\t".join(x.replace("\t", " ").replace("\n", " ") for x in r) + "\n")


if __name__ == "__main__":
    main()
