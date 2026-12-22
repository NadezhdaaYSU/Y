#!/usr/bin/env python3
"""Deliberate breaks of proofs/PtxBlock.v: each must be caught, or be shown to
change no answer.

    breaks_block.py REPO OUT WORK [IDS...]

REPO is the repository root (its proofs/ is copied, never edited), OUT a folder
where `run_block.sh OUT quick` ran (its kernels and GPU outputs are reused: a
break changes what Coq predicts, not what the GPU did), WORK a scratch folder.
JOBS (default 8) breaks run at a time; the caller caps memory.

Four kinds:
  sem   a change to what an instruction does.  The file is compiled whole (do
        its own lemmas notice?), then with the lemmas cut off, so the check is
        judged alone, and the driver is rebuilt.  `driver_block hunt` runs the
        58 refusals, and the cases until one differs from the GPU.
  rule  a change to a rule that refuses (races, waits, alignment, stuck
        warps).  Judged the same way; the cases run only if no refusal went
        wrong, since the refusals are what these rules are for.
  coq   a change to the emitted kernel's term or text, the printer or the
        well-formedness check.  Caught = coqc refuses PtxBlock.v or
        Int8GemmPtx.v.
  print a change to how the printer writes a form the committed kernel does
        not use, so no theorem can notice.  The whole path runs again on the
        GPU: print, launch (JIT), compare.

Writes WORK/breaks.tsv and WORK/<id>/*.log.  Each old text must occur exactly
once in its file, or the break is reported as not applied.  A run that stops
without a verdict (a crash, 400 s) is an ERROR, not a catch.
"""
import concurrent.futures
import os
import shutil
import subprocess
import sys

NL = "\n"

SEM = [
    ("S1", "32-bit results wrap at 2^31", "Definition u32 (z : Z) : Z := z mod two32.", "Definition u32 (z : Z) : Z := z mod 2147483648."),
    ("S2", "64-bit sums wrap at 2^63", "Definition u64 (z : Z) : Z := z mod two64.", "Definition u64 (z : Z) : Z := z mod 9223372036854775808."),
    ("S3", "sub with its operands swapped", "Ok (u32 (x - y))", "Ok (u32 (y - x))"),
    ("S4", "mul.hi rounds up", "Ok (x * y / two32)", "Ok ((x * y + 4294967295) / two32)"),
    ("S5", "div rounds up", "Ok (x / y)", "Ok ((x + y - 1) / y)"),
    ("S6", "rem gives the quotient", "Ok (x mod y)", "Ok (x / y)"),
    ("S7", "min of the signed readings", "Ok (Z.min x y)", "Ok (if sgn32 x <? sgn32 y then x else y)"),
    ("S8", "and is or", "Ok (Z.land x y)", "Ok (Z.lor x y)"),
    ("S9", "xor is or", "Ok (Z.lxor x y)", "Ok (Z.lor x y)"),
    ("S10", "shl takes the amount mod 32 (as x86 does)", "Ok (if y <? 32 then u32 (x * 2 ^ y) else 0)", "Ok (u32 (x * 2 ^ (y mod 32)))"),
    ("S11", "shr takes the amount mod 32", "Ok (if y <? 32 then x / 2 ^ y else 0)", "Ok (x / 2 ^ (y mod 32))"),
    ("S12", "shr copies the sign bit", "Ok (if y <? 32 then x / 2 ^ y else 0)", "Ok (if y <? 32 then u32 (sgn32 x / 2 ^ y) else 0)"),
    ("S13", "setp lt is le", "| CLt => x <? y |", "| CLt => x <=? y |"),
    ("S14", "setp ge is gt", "CGe => y <=? x", "CGe => y <? x"),
    ("S15", "setp .u32 compares the signed readings", "ret (topr th q (cmp_val c' u v))", "ret (topr th q (cmp_val c' (sgn32 u) (sgn32 v)))"),
    ("S16", "setp .u64 looks at the low 32 bits", "ret (topr th q (cmp_val c' u z))", "ret (topr th q (cmp_val c' (u32 u) z))"),
    ("S17", "selp with its operands swapped", "(if b then u else v)", "(if b then v else u)"),
    ("S18", "mad.lo drops the addend", "(u32 (u * v + w))", "(u32 (u * v))"),
    ("S19", "mul.wide keeps 32 bits", "ret (to64 th d (u * v))", "ret (to64 th d (u32 (u * v)))"),
    ("S20", "cvt.u64.u32 sign-extends", "do v <- get (rs th) a; ret (to64 th d v)", "do v <- get (rs th) a; ret (to64 th d (u64 (sgn32 v)))"),
    ("S21", "and.pred is or", "ret (topr th d (u && v))", "ret (topr th d (u || v))"),
    ("S22", "@!%p acts as @%p", "Ok true => Skips | Ok false => Runs o", "Ok true => Runs o | Ok false => Skips"),
    ("S23", "%tid.x counts across the whole block", "| TidX => tz mod x_of b", "| TidX => tz"),
    ("S24", "%ctaid.x and %ctaid.y exchanged", "| CtaidX => cz mod x_of g\n  | CtaidY => (cz / x_of g) mod y_of g", "| CtaidY => cz mod x_of g\n  | CtaidX => (cz / x_of g) mod y_of g"),
    ("S25", "blocks counted z before y", "| CtaidZ => cz / (x_of g * y_of g)", "| CtaidZ => (cz / x_of g) mod z_of g"),
    ("S26", "%nctaid.z reads 1", "NctaidZ => z_of g", "NctaidZ => 1"),
    ("S27", "%ntid.y and %ntid.z exchanged", "NtidY => y_of b | NtidZ => z_of b", "NtidY => z_of b | NtidZ => y_of b"),
    ("S28", "arguments matched from the last parameter", "arg_of p (k_params k) (l_args L)", "arg_of p (rev (k_params k)) (l_args L)"),
    ("S29", "memory is big-endian", "b + 256 * of_bytes rest end", "b * 256 ^ Z.of_nat (List.length rest) + of_bytes rest end"),
    ("S30", "the signed reading of byte 128 is 128", "if z <? 128 then z else z - 256", "if z <? 129 then z else z - 256"),
    ("S31", "a copy of size 0 copies its bytes", "else if m =? 0 then Ok (repeat 0 16, gl)", "else if m =? 0 then read_global_bytes L gl ga' 16"),
    ("S32", "a copy ignores its global offset", "let ga' := g + go in", "let ga' := g in"),
    ("S33", "a copy ignores its shared offset", "let sa := s + o in", "let sa := s in"),
    ("S34", "ldmatrix ignores its offset", "do v <- get (rs t) a; Ok (v + off)", "do v <- get (rs t) a; Ok v"),
    ("S35", "ldmatrix: a register gets elements of row [l mod 4]", "let row := nthl rows (8 * m + l / 4) in\n  of_bytes (map (fun b => nthz row (4 * (l mod 4) + b))", "let row := nthl rows (8 * m + l mod 4) in\n  of_bytes (map (fun b => nthz row (4 * (l / 4 mod 4) + b))"),
    ("S36", "ldmatrix: registers 1 and 2 exchanged", "nthl rows (8 * m + l / 4)", "nthl rows (8 * (match m with 1%nat => 2%nat | 2%nat => 1%nat | _ => m end) + l / 4)"),
    ("S37", "ldmatrix writes its registers backwards", "(ldmatrix_reg (fst r) l)", "(fun m => ldmatrix_reg (fst r) l (3 - m))"),
    ("S38", "mma: A's row halves exchanged (registers 1 and 2)", "4 * (2 * (k / 16) + i / 8) + k mod 4", "4 * (k / 16 + 2 * (i / 8)) + k mod 4"),
    ("S39", "mma: A's lanes counted the other way", "nthl ra (4 * (i mod 8) + (k mod 16) / 4)", "nthl ra (i mod 8 + 8 * ((k mod 16) / 4))"),
    ("S40", "mma: B's two registers exchanged", "(4 * (k / 16) + k mod 4)", "(4 * (1 - k / 16) + k mod 4)"),
    ("S41", "mma: B's lanes counted the other way", "nthl rb (4 * j + (k mod 16) / 4)", "nthl rb (j + 8 * ((k mod 16) / 4))"),
    ("S42", "mma: B's bytes read as unsigned", "let bs := map lane_bytes rb in", "let bs := map (flat_map (to_bytes 4)) rb in"),
    ("S43", "mma: the output's rows and columns exchanged within a register pair", "(nthl rows (l / 4 + 8 * (d / 2))) (nthl cols (2 * (l mod 4) + d mod 2))", "(nthl rows (l / 4 + 8 * (d mod 2))) (nthl cols (2 * (l mod 4) + d / 2))"),
    ("S44", "mma forgets the accumulator", "u32 (nthz rc d + dot", "u32 (0 * nthz rc d + dot"),
    ("S45", "mma saturates at 2^31 - 1", "u32 (nthz rc d + dot (nthl rows (l / 4 + 8 * (d / 2))) (nthl cols (2 * (l mod 4) + d mod 2)))",
     "u32 (Z.min 2147483647 (sgn32 (nthz rc d) + dot (nthl rows (l / 4 + 8 * (d / 2))) (nthl cols (2 * (l mod 4) + d mod 2))))"),
    ("S46", "mma saturates at -2^31", "u32 (nthz rc d + dot (nthl rows (l / 4 + 8 * (d / 2))) (nthl cols (2 * (l mod 4) + d mod 2)))",
     "u32 (Z.max (-2147483648) (sgn32 (nthz rc d) + dot (nthl rows (l / 4 + 8 * (d / 2))) (nthl cols (2 * (l mod 4) + d mod 2))))"),
    ("S47", "an atomic add forgets what was there", "(u32 (of_bytes bs + x))", "(u32 (0 * of_bytes bs + x))"),
    ("S48", "an atomic add starts from the memory of the launch every time", "| Some _, Some (GAdded v) => Ok v", "| Some v, Some (GAdded _) => Ok v"),
    ("S49", "what atomic adds left is not in the final memory", "| Some (GStored _ v) | Some (GAdded v) => Some v", "| Some (GStored _ v) => Some v"),
    ("S50", "st.global.v2 stores its registers in the other order", "(to_bytes 4 x ++ to_bytes 4 y)", "(to_bytes 4 y ++ to_bytes 4 x)"),
    ("S51", "st.global.v2 ignores its offset", "do gl' <- store_global_bytes L (c, t) gl (g + o)", "do gl' <- store_global_bytes L (c, t) gl g"),
    ("S52", "a warp is lanes 32 w + 1 on", "firstn 32 (skipn (32 * w) ts)", "firstn 32 (skipn (32 * w + 1) ts)"),
    ("S53", "a copy lands one row further on", "land_flight t done (land_bytes t sh a bs) rest", "land_flight t done (land_bytes t sh (a + 16) bs) rest"),
    # Expected to change no answer: a label line does nothing.
    ("S54", "a branch lands on the line after its label (no answer changes)", "| Some i => ret (go th i)", "| Some i => ret (go th (S i))"),
]

RULE = [
    ("R1", "a byte in flight may be read (as 0)", "| InFlight => Bad \"a shared byte is read before its copy was waited for\"%string", "| InFlight => Ok (0, sh)"),
    ("R2", "a byte never written may be read (as 0)", "| Byte None _ _ => Bad \"a shared byte is read before it is written\"%string", "| Byte None _ _ => Ok (0, sh)"),
    ("R3", "a byte another thread wrote may be read before a barrier", "need mine t w else \"a shared byte is read that another thread wrote since the last barrier\";", ""),
    ("R4", "two copies in flight may share a byte", "| InFlight => Bad \"two copies in flight write one shared byte\"%string", "| InFlight => Ok sh"),
    ("R5", "a copy may cover what another thread wrote", "need mine t w else \"a copy writes a shared byte another thread wrote since the last barrier\";", ""),
    ("R6", "a copy may cover what another thread read", "need only_mine t r else \"a copy writes a shared byte another thread read since the last barrier\";", ""),
    ("R7", "a barrier does not clear the marks", "(tmap settle (smem b))", "(smem b)"),
    ("R8", "a barrier also ends copies in flight", "match c with InFlight => InFlight |", "match c with InFlight => fresh |"),
    ("R9", "wait_group covers the open group", "Nat.ltb (g + n) (commits th)", "Nat.leb (g + n) (commits th)"),
    ("R10", "wait_group n leaves n + 1 groups", "Nat.ltb (g + n) (commits th)", "Nat.ltb (g + n + 1) (commits th)"),
    ("R11", "commit_group closes nothing", "(ps th) (S (commits th)) (flight th))", "(ps th) (commits th) (flight th))"),
    ("R12", "shared memory ends one row late", "(a <? l_shared_at L + l_shared_bytes L)", "(a <? l_shared_at L + l_shared_bytes L + 16)"),
    ("R13", "a load may follow another thread's store", "| Some _, Some _ => Bad \"a global byte is read after a thread wrote it\"%string", "| Some v, Some _ => Ok (v, gl)"),
    ("R14", "two threads may store to one byte", "need same_thread w who else \"two threads store to one global byte\";", ""),
    ("R15", "only the thread number is compared, not the block", "Nat.eqb (fst a) (fst b) && Nat.eqb (snd a) (snd b)", "Nat.eqb (snd a) (snd b)"),
    ("R16", "a store may follow a load", "| Some _, Some GRead => Bad \"a store to a global byte that was read\"%string", "| Some _, Some GRead => Ok (tset (key a) (GStored who v) gl)"),
    ("R17", "a store may follow an atomic add", "| Some _, Some (GAdded _) => Bad \"a store to a global byte an atomic add changed\"%string", "| Some _, Some (GAdded _) => Ok (tset (key a) (GStored who v) gl)"),
    ("R18", "an atomic add may follow a load", "| Some _, Some GRead => Bad \"an atomic add to a global byte that was read\"%string", "| Some v, Some GRead => Ok v"),
    ("R19", "an atomic add may follow a store", "| Some _, Some (GStored _ _) => Bad \"an atomic add to a global byte that was stored\"%string", "| Some _, Some (GStored _ v) => Ok v"),
    ("R20", "a load from nowhere gives 0", "| None, _ => Bad \"a load from global memory that is not there\"%string", "| None, _ => Ok (0, gl)"),
    ("R21", "a store to nowhere is ignored", "| None, _ => Bad \"a store to global memory that is not there\"%string", "| None, _ => Ok gl"),
    ("R22", "an atomic add to nowhere finds 0", "| None, _ => Bad \"an atomic add to global memory that is not there\"%string", "| None, _ => Ok 0"),
    ("R23", "a division by 0 gives 2^32 - 1", "| Div => if y =? 0 then Bad \"a division by 0\"%string else Ok (x / y)", "| Div => if y =? 0 then Ok 4294967295 else Ok (x / y)"),
    ("R24", "alignment is never checked", "Definition aligned (a n : Z) : bool := a mod n =? 0.", "Definition aligned (a n : Z) : bool := true."),
    ("R25", "a copy may have any size (as 16)", "else if m =? 0 then Ok (repeat 0 16, gl)\n               else Bad \"a copy of a size other than 0 or 16\"%string)", "else if m =? 0 then Ok (repeat 0 16, gl)\n               else read_global_bytes L gl ga' 16)"),
    ("R26", "trap does nothing", "| Trap => Bad \"trap\"%string", "| Trap => ret (next th)"),
    ("R27", "32-bit registers start at 0", "(repeat None (count (n32 k)))", "(repeat (Some 0) (count (n32 k)))"),
    ("R28", "a short warp may run mma", "if negb (Nat.eqb (List.length ts) 32) then Faults \"a warp with fewer than 32 threads\"%string", "if false then Faults \"a warp with fewer than 32 threads\"%string"),
    ("R29", "threads that ended do not hold up the others", "forallb (fun t => live t && Nat.eqb (pc t) (pc t0)) ts", "forallb (fun t => negb (live t) || Nat.eqb (pc t) (pc t0)) ts"),
    ("R30", "lanes at different lines may run a warp instruction together", "forallb (fun t => live t && Nat.eqb (pc t) (pc t0)) ts", "forallb (fun t => live t) ts"),
    ("R31", "a launch with too few arguments may start", "Nat.eqb (List.length (l_args L)) (List.length (k_params k))", "true"),
    ("R32", "a grid of no blocks may start", "&& pos (l_grid L) && pos (l_block L)", "&& pos (l_block L)"),
    ("R33", "a guard may stand before a warp-wide instruction", "match kind_of o with OneThread => true | _ => false end\n", "true\n"),
]

K = "Int8GemmPtx.v"
COQ = [
    ("C1", "the text changes one byte (mma's accumulator register), the term does not", K, "FIRST_TEXT", ("mma.sync.aligned.m16n8k32", "mma.sync.aligned.m16n8k16")),
    ("C2", "a reader that drops a barrier", K, "FIRST_TERM", ("    Ins Always BarSync;" + NL, "")),
    ("C3", "a reader that drops a commit", K, "FIRST_TERM", ("    Ins Always CpCommit;" + NL, "")),
    ("C4", "a reader that reads wait_group 2 as wait_all", K, "FIRST_TERM", ("(CpWaitGroup 2)", "CpWaitAll")),
    ("C5", "a reader that misreads a guard: the first @%p as @!%p", K, "FIRST_TERM", ("Ins (GIf ", "Ins (GIfNot ")),
    ("C6", "a reader that misreads an operation: shr as shl", K, "FIRST_TERM", ("(Bin Shr ", "(Bin Shl ")),
    ("C7", "a reader that swaps a kernel's first two parameters", K, "PARAMS", None),
    ("C8", "the printer writes st.global.v2.s32 as .u32", "PtxBlock.v", "ONCE", ('"st.global.v2.s32 " ++', '"st.global.v2.u32 " ++')),
    ("C9", "the printer writes shr as shl", "PtxBlock.v", "ONCE", ('"shr.u32"', '"shl.b32"')),
    ("C10", "a branch to a label that is not there (term and text)", K, "LABEL", None),
    ("C11", "one register too few declared (term and text)", K, "DECL", None),
    ("C12", "a 32-bit address size (term and text)", K, "BOTH", [("k_address_size := 64%nat", "k_address_size := 32%nat"), (".address_size 64", ".address_size 32")]),
]

# Forms no committed kernel uses, so no print-back theorem can notice them.
PRINT = [
    ("P1", "the printer drops the guard's !", '| GIfNot p => "@!" ++', '| GIfNot p => "@" ++'),
    ("P2", "the printer writes min as max", '"min.u32"', '"max.u32"'),
    ("P3", "the printer writes rem as div", '"rem.u32"', '"div.u32"'),
    ("P4", "the printer writes mul.hi as mul.lo", '"mul.hi.u32"', '"mul.lo.u32"'),
]

LEMMAS = "(* ------------------------------------------------------------------ *)\n(** ** Small facts the semantics rests on"


def sh(cmd, cwd=None, timeout=400):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)


def coqc(d, f):
    r = sh(["coqc", "-w", "none", "-Q", ".", "", f], cwd=d)
    return r.returncode == 0, r.stdout + r.stderr


def first_error(text):
    lines = [l for l in text.splitlines() if l.strip()]
    for i, l in enumerate(lines):
        if l.startswith("Error"):
            return " ".join(lines[max(0, i - 1):i + 3])[:260]
    return " ".join(lines[-3:])[:260]


def once(s, old, new):
    if s.count(old) != 1:
        raise LookupError(f"old text occurs {s.count(old)} times: {old!r}")
    return s.replace(old, new)


def break_sem(repo, out, work, kind, bid, what, old, new):
    d = os.path.join(work, bid)
    proofs = os.path.join(d, "proofs")
    os.makedirs(proofs)
    for f in ("PtxSubset.v", "PtxBlock.v"):
        shutil.copy(os.path.join(repo, "proofs", f), proofs)
    p = os.path.join(proofs, "PtxBlock.v")
    s = once(open(p).read(), old, new)
    open(p, "w").write(s)
    ok, log = coqc(proofs, "PtxSubset.v")
    assert ok, log
    ok, log = coqc(proofs, "PtxBlock.v")
    open(os.path.join(d, "coqc_whole_file.log"), "w").write(log)
    lemma = "lemmas still prove" if ok else "coqc refuses: " + first_error(log)
    assert s.count(LEMMAS) == 1, "the lemma marker moved"
    open(p, "w").write(s[: s.index(LEMMAS)])
    b = sh([os.path.join(repo, "tools/ptx_coq/build_block.sh"), proofs, os.path.join(out, "kernels"), os.path.join(d, "build")])
    open(os.path.join(d, "build.log"), "w").write(b.stdout + b.stderr)
    if b.returncode != 0:
        return "BUILD FAILED", first_error(b.stdout + b.stderr), lemma
    try:
        h = sh([os.path.join(d, "build/driver_block"), "hunt", os.path.join(out, "cases"), "jit", "quick"] + (["both"] if kind == "sem" else []))
    except subprocess.TimeoutExpired:
        return "ERROR", "the hunt did not finish in 400 s", lemma
    open(os.path.join(d, "hunt.log"), "w").write(h.stdout + h.stderr)
    found = [l for l in h.stdout.splitlines() if l.startswith("FOUND ")]
    if not h.stdout.endswith("hunt ended\n"):
        return "ERROR", first_error(h.stdout + h.stderr), lemma
    if not found:
        return "missed", h.stdout.splitlines()[0], lemma
    kinds = f"{sum(l.startswith('FOUND refusal') for l in found)} refusals, {sum(l.startswith('FOUND case') for l in found)} case; "
    return "CAUGHT", (kinds + " | ".join(l[6:] for l in (found[:2] + found[-1:] if len(found) > 3 else found)))[:400], lemma


def break_print(repo, out, work, bid, what, old, new):
    """The whole path: the kernels are printed, run and compared again."""
    d = os.path.join(work, bid)
    proofs, cases = os.path.join(d, "proofs"), os.path.join(d, "cases")
    os.makedirs(proofs)
    os.makedirs(cases)
    for f in ("PtxSubset.v", "PtxBlock.v"):
        shutil.copy(os.path.join(repo, "proofs", f), proofs)
    p = os.path.join(proofs, "PtxBlock.v")
    s = once(open(p).read(), old, new)
    open(p, "w").write(s)
    # The kernels whose print-back theorem the change does not break; if it
    # breaks one, coqc has caught it already.
    b = sh([os.path.join(repo, "tools/ptx_coq/build_block.sh"), proofs, os.path.join(out, "kernels"), os.path.join(d, "build")])
    open(os.path.join(d, "build.log"), "w").write(b.stdout + b.stderr)
    if b.returncode != 0:
        return "CAUGHT", "coqc: " + first_error(b.stdout + b.stderr), ""
    driver = os.path.join(d, "build/driver_block")
    g = sh([driver, "gen", cases, "quick"])
    r = sh([sys.executable, os.path.join(repo, "tools/ptx_coq/gpu_run.py"), cases, "jit"])
    if g.returncode or r.returncode:
        return "ERROR", first_error(g.stderr + r.stdout + r.stderr), ""
    h = sh([driver, "hunt", cases, "jit", "both", "quick"])
    open(os.path.join(d, "hunt.log"), "w").write(h.stdout + h.stderr)
    found = [l[6:] for l in h.stdout.splitlines() if l.startswith("FOUND ")]
    if not h.stdout.endswith("hunt ended\n"):
        return "ERROR", first_error(h.stdout + h.stderr), ""
    return ("CAUGHT", " | ".join(found)[:400], "") if found else ("missed", h.stdout.splitlines()[0], "")


def break_coq(repo, work, bid, what, f, how, edit):
    d = os.path.join(work, bid)
    os.makedirs(d)
    for g in ("PtxSubset.v", "PtxBlock.v", K):
        shutil.copy(os.path.join(repo, "proofs", g), d)
    p = os.path.join(d, f)
    s = open(p).read()
    if f == K:                                 # the term is before, the text after
        i = s.index("Definition int8_gemm_text")
        term, text = s[:i], s[i:]
    if how == "ONCE":
        s = once(s, *edit)
    elif how == "FIRST_TERM":
        assert edit[0] in term, edit[0]
        s = term.replace(edit[0], edit[1], 1) + text
    elif how == "FIRST_TEXT":
        assert edit[0] in text, edit[0]
        s = term + text.replace(edit[0], edit[1], 1)
    elif how == "BOTH":
        for e in edit:
            s = once(s, *e)
    elif how == "PARAMS":
        line = next(l for l in term.splitlines() if "k_params :=" in l)
        a, b, c = line.split('"')[1::2]
        s = once(s, line, line.replace(f'"{a}"', "@").replace(f'"{b}"', f'"{a}"').replace("@", f'"{b}"'))
    elif how == "LABEL":
        label = next(l for l in term.splitlines() if "Bra " in l).split('"')[1]
        s = term.replace(f'Bra "{label}"', 'Bra "$NOWHERE"') + text.replace(f"bra {label};", "bra $NOWHERE;")
    elif how == "DECL":
        n = int(term.split("DeclB32 ")[1].split(";")[0].rstrip("%nat "))
        s = once(once(s, f"DeclB32 {n}", f"DeclB32 {n - 1}"), f"%r<{n}>", f"%r<{n - 1}>")
    open(p, "w").write(s)
    logs = ""
    for g in ("PtxSubset.v", "PtxBlock.v", K):
        ok, log = coqc(d, g)
        logs += log
        if not ok:
            open(os.path.join(d, "coqc.log"), "w").write(logs)
            return "CAUGHT", f"{g}: {first_error(log)}", ""
    return "missed", "all three files compile", ""


def main():
    repo, out, work = (os.path.abspath(a) for a in sys.argv[1:4])
    only = set(sys.argv[4:])
    todo = [(b[0], "sem", b[1], lambda b=b: break_sem(repo, out, work, "sem", *b)) for b in SEM]
    todo += [(b[0], "rule", b[1], lambda b=b: break_sem(repo, out, work, "rule", *b)) for b in RULE]
    todo += [(b[0], "coq", b[1], lambda b=b: break_coq(repo, work, *b)) for b in COQ]
    todo += [(b[0], "print", b[1], lambda b=b: break_print(repo, out, work, *b)) for b in PRINT]
    todo = [t for t in todo if not only or t[0] in only]
    if only - {t[0] for t in todo}:
        sys.exit(f"no such break: {sorted(only - {t[0] for t in todo})}")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)

    def run(t):
        try:
            return t[2], t[3]()
        except LookupError as e:
            return t[2], ("NOT APPLIED", str(e), "")
        except Exception as e:  # a break that cannot be judged is not a catch
            return t[2], ("ERROR", repr(e)[:300], "")

    rows = {}
    with concurrent.futures.ThreadPoolExecutor(int(os.environ.get("JOBS", "8"))) as pool:
        futures = {pool.submit(run, t): t for t in todo}
        for f in concurrent.futures.as_completed(futures):
            t = futures[f]
            rows[t[0]] = (t[0], t[1], t[2], *f.result()[1])
            print(t[0], rows[t[0]][3], rows[t[0]][4][:170], flush=True)
            with open(os.path.join(work, "breaks.tsv"), "w") as fh:
                fh.write("id\tkind\tbreak\tresult\tdetail\tthe file's own lemmas\n")
                for u in todo:
                    if u[0] in rows:
                        fh.write("\t".join(x.replace("\t", " ").replace("\n", " ") for x in rows[u[0]]) + "\n")
    counts = {}
    for r in rows.values():
        counts[r[3]] = counts.get(r[3], 0) + 1
    print(f"breaks: {len(rows)}: " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items())))


if __name__ == "__main__":
    main()
