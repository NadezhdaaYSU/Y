#!/usr/bin/env python3
"""Checks of the theorem about every launch of an int8 GEMM, from outside.

    python3 tools/ptx_coq/launch_checks.py OUTDIR [--part NAME ...] [--every N]
                                           [--only NAME ...] [--jobs N]
                                           [--kernels DIR] [--proofs DIR]

from the repository root, after `cargo build --bin Y --example ptx_to_coq`
(Y and PTX_TO_COQ name the two programs). With --kernels, the NAME.v files
there are used and nothing is emitted. --only picks breaks of the last two
parts by name.

proofs/PtxBlockLaunch.v proves: a kernel that PtxBlockSym.v's [check] accepts
gives the matrix product on every launch that meets a contract, in every order.
Coq has checked that. What Coq cannot say is whether the words of the theorem
mean what they seem to, and whether the check is any use. So:

- shapes: is [check] a yes for what Y emits? Fourteen shapes and tiles, up to
  4096 x 4096 x 4096 (only the check runs; no launch of that size does).
- changes: every one-step change of two emitted kernels: each line gone, twice,
  or swapped with the next, each register, constant, operation, comparison,
  guard and special register changed, each branch sent elsewhere, and the
  header. For each: is it accepted, and does it still give the product, run on
  up to five grids by the semantics and compared with a product written in
  OCaml? "Accepted, but wrong" must never happen. --every N takes one in N.
- wrong: the two kernels said to have another shape, the same two questions.
- contract: each condition of the contract dropped, and the theorem's words
  changed. The proof must stop each time.
- rules: a rule of [check] weakened. The proof about it must stop. That says
  the proof uses the rule, not that the theorem is false without it: the proof
  may stop only because it spells the rule out.

OUTDIR gets one .tsv for each part and summary.txt. Exit status 0 only if every
answer is as it should be. A time or memory limit counts as "not proved" and is
named. Wrap this in a memory limit; each coqc also has its own.
"""
import argparse
import os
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
ROOT = HERE.parents[1]
CHAIN = ["PtxSubset", "PtxBlock", "PtxBlockOrders", "PtxBlockSym", "PtxBlockSymValues", "PtxBlockSymRuns", "PtxBlockLaunch"]
SECONDS = 60
MEMORY = 4 << 30

# name: M N K, the tile (M N K), threads, tile rows visited together, stages,
# and the tile override that makes Y use it, if it needs one.
SHAPES = {
    "g1": ("64 32 128 64 64 64 128 16 4", None),
    "g2": ("16 8 32 64 64 64 128 16 4", None),
    "g3": ("48 24 96 64 64 64 128 16 4", None),
    "g4": ("128 136 160 64 64 64 128 16 4", None),
    "g5": ("128 128 160 128 128 64 128 32 3", "128,128,64,2,2,3,2,32"),
    "g6": ("64 64 96 64 64 32 128 16 4", "64,64,32,2,2,4,4,16"),
    "g7": ("64 64 256 64 64 128 128 16 2", "64,64,128,2,2,2,4,16"),
    "g8": ("64 128 128 64 128 64 128 16 3", "64,128,64,2,2,3,3,16"),
    "g9": ("32 32 1024 64 64 64 128 16 4", None),
    "h1": ("4096 4096 4096 128 128 64 128 32 3", "128,128,64,2,2,3,2,32"),
    "h2": ("896 896 896 64 128 64 128 16 3", "64,128,64,2,2,3,3,16"),
    "h3": ("2048 896 3584 128 128 64 128 32 3", "128,128,64,2,2,3,2,32"),
    "h4": ("80 1000 4864 64 64 64 128 16 4", None),
    # Two tiles each way, the last ones cut, and three K tiles of 32.
    "c1": ("80 72 96 64 64 32 128 16 4", "64,64,32,2,2,4,4,16"),
}
CHANGED = ["g3", "c1"]


def limits():
    resource.setrlimit(resource.RLIMIT_DATA, (MEMORY, MEMORY))


def coqc(directory, name):
    """('ok' | 'fails' | 'time' | 'memory', what it said)."""
    try:
        run = subprocess.run(["coqc", "-w", "none", "-Q", ".", "", f"{name}.v"], cwd=directory,
                             capture_output=True, text=True, timeout=SECONDS, preexec_fn=limits)
    except subprocess.TimeoutExpired:
        return "time", f"over {SECONDS} s on {name}.v"
    said = " ".join((run.stdout + run.stderr).split())
    if run.returncode == 0:
        return ("ok", said) if "Axioms:" not in said else ("fails", "rests on an axiom")
    if run.returncode < 0 or "ut of memory" in said or "not enough memory" in said:
        return "memory", f"over {MEMORY >> 30} GB on {name}.v"
    where = re.search(r"line (\d+)", said)
    return "fails", f"{name}.v:{where[1] if where else '?'}: {said.split('Error:', 1)[-1].strip()[:120]}"


def need(directory, name):
    state, said = coqc(directory, name)
    if state != "ok":
        sys.exit(f"{name}.v: {state}: {said}")


# ---- Building: the kernels, the proofs, the driver ------------------------

def emit(folder, name):
    """Y's PTX for one shape, read into Coq. A folder of its own with a pinned
    profile, so no GPU is probed and no tuned tile is picked up."""
    numbers, tile = SHAPES[name]
    m, n, k = numbers.split()[:3]
    d = folder / f"emit_{name}"
    d.mkdir(parents=True)
    (d / ".ysu_hw_profile").write_text(
        "SM_VERSION=8.9\nCOMPUTE_CAPABILITY=8.9\nGPU_NAME=NVIDIA GeForce RTX 4070 Ti SUPER\nSM_COUNT=66\n")
    (d / "g.ysu").write_text(f"@tile({m}, {n}, {k})\nkernel {name}(A: GlobalMemory<I8>, B: GlobalMemory<I8>, "
                             "C: GlobalMemory<I32>) {\n}\n\nfn main() {}\n")
    env = {k: v for k, v in os.environ.items() if k not in ("Y_INT8_TILE", "Y_CTA_OVERRIDE")}
    if tile:
        env["Y_INT8_TILE"] = tile
    y = os.environ.get("Y", str(ROOT / "target/debug/Y"))
    to_coq = os.environ.get("PTX_TO_COQ", str(ROOT / "target/debug/examples/ptx_to_coq"))
    subprocess.run([y, "g.ysu", "--emit-ptx"], cwd=d, env=env, check=True, capture_output=True)
    return subprocess.run([to_coq, name, str(d / "g.ptx")], check=True, capture_output=True, text=True).stdout


def build_driver(proofs, work, names, jobs, given):
    kernels, d = work / "kernels", work / "driver"
    d.mkdir()
    for f in ("PtxSubset", "PtxBlock", "PtxBlockSym"):
        shutil.copy(proofs / f"{f}.v", d)
        need(d, f)
    with ThreadPoolExecutor(jobs) as pool:
        text_of = (lambda n: (given / f"{n}.v").read_text()) if given else (lambda n: emit(kernels, n))
        for name, text in zip(names, pool.map(text_of, names)):
            (d / f"{name}.v").write_text(text)
        list(pool.map(lambda n: need(d, n), names))
    (d / "Kernels.v").write_text(
        "From Stdlib Require Import List String.\nRequire " + " ".join(names) + ".\nDefinition kernels := ("
        + "".join(f'("{n}"%string, {n}.{n}) :: ' for n in names) + "nil)%list.\n")
    shutil.copy(HERE / "ExtractLaunch.v", d)
    shutil.copy(HERE / "driver_launch.ml", d)
    need(d, "Kernels")
    need(d, "ExtractLaunch")
    made = subprocess.run(["ocamlfind", "ocamlopt", "-O3", "-package", "zarith,unix", "-linkpkg", "-w", "-a", "ptxlaunch.mli",
                           "ptxlaunch.ml", "driver_launch.ml", "-o", "driver_launch"], cwd=d, capture_output=True, text=True)
    if made.returncode:
        sys.exit(made.stdout + made.stderr)
    return d / "driver_launch"


def ask(driver, *words):
    run = subprocess.run([str(driver), *map(str, words)], capture_output=True, text=True, preexec_fn=limits)
    if run.returncode:
        sys.exit(f"driver_launch {' '.join(map(str, words))}: exit {run.returncode}: {run.stderr[-400:]}")
    return [line.split("\t") for line in run.stdout.splitlines()]


# ---- The contract, the theorem's words, the check's rules -----------------

LAUNCH, SYM = "PtxBlockLaunch", "PtxBlockSym"
MUST, HARMLESS = "must fail", "must pass"

WORDS = [
    ("W.checked", LAUNCH, "any kernel, not only one the check accepts", "check k S rounds fuel tl h = true ->\n  forall L gx", "True ->\n  forall L gx", MUST),
    ("W.signed", LAUNCH, "the bytes of A and B read as unsigned", "Z := sbyte (mbyte L (at_ + i)).", "Z := mbyte L (at_ + i).", MUST),
    ("W.B_row", LAUNCH, "B read at row r, not row n", "entry L (pb BB) (n * sK S + x)) (Z.to_nat (sK S))", "entry L (pb BB) (r * sK S + x)) (Z.to_nat (sK S))", MUST),
    ("W.K_short", LAUNCH, "a sum of K - 1 terms", "(n * sK S + x)) (Z.to_nat (sK S)).", "(n * sK S + x)) (Z.to_nat (sK S - 1)).", MUST),
    ("W.C_place", LAUNCH, "C[r][c] looked for at C[r][c + 1]", "            word_at (final_byte L (gmem m)) (pb BC + 4 * (r * sN S + c))", "            word_at (final_byte L (gmem m)) (pb BC + 4 * (r * sN S + c + 1))", MUST),
    ("W.not_added", LAUNCH, "what C held is never in the sum", "(u32 ((if gz =? 1 then 0 else held L (pb BC + 4 * (r * sN S + c))) + product", "(u32 (0 + product", MUST),
    ("W.added", LAUNCH, "what C held is always in the sum", "(u32 ((if gz =? 1 then 0 else held L (pb BC + 4 * (r * sN S + c))) + product", "(u32 (held L (pb BC + 4 * (r * sN S + c)) + product", MUST),
    ("W.C_kept", LAUNCH, "C's first word has not changed either", "         /\\ (forall a, a < pb BC \\/", "         /\\ (forall a, a < pb BC + 4 \\/", MUST),
    ("W.steps", LAUNCH, "one step fewer", "    (j <= n)%nat\n    /\\ (forall a w, act k L a m <> Faults w)\n    /\\ (exists mE, msteps k L m mE", "    (j < n)%nat\n    /\\ (forall a w, act k L a m <> Faults w)\n    /\\ (exists mE, msteps k L m mE", MUST),
    ("H.comment", LAUNCH, "a comment changed", "(** Entry [i] of a buffer of signed bytes. *)", "(** Entry i of a buffer of signed bytes. *)", HARMLESS),
    ("H.nothing", SYM, "a comment of the check changed", "(** ** Every word of the tile once ", "(** ** Every word of a tile once ", HARMLESS),
]

RULES = [
    ("R.copy_base", "a copy's base register may be outside shared memory", "if tiled m && in_smem c && (off mod 16 =? 0) then", "if tiled m && (off mod 16 =? 0) then"),
    ("R.load_base", "an ldmatrix base register may be outside shared memory", "if in_smem c then Some (c + off) else None", "if true then Some (c + off) else None"),
    ("R.copy_align", "a copy to an address that is not a multiple of 16", "if tiled m && in_smem c && (off mod 16 =? 0) then", "if tiled m && in_smem c then"),
    ("R.load_align", "an ldmatrix row at an address that is not a multiple of 16", "      if o mod 16 =? 0 then\n        try r <- sread_n", "      if true then\n        try r <- sread_n"),
    ("R.copy_tiled", "a copy before the block has a tile", "if tiled m && in_smem c && (off mod 16 =? 0) then", "if in_smem c && (off mod 16 =? 0) then"),
    ("R.guard", "a warp-wide line may have a guard", "  | Some (Ins Always o) => match kind_of o with OneThread => None", "  | Some (Ins _ o) => match kind_of o with OneThread => None"),
    ("R.same_line", "threads at different lines run one warp-wide instruction", "if same_line th0 ts then", "if true then"),
    ("R.wait", "wait_group leaves one group too few in flight", "Nat.ltb (g + n) (scm th)", "Nat.leb (g + n) (scm th)"),
    ("R.distinct", "a word may be written twice", "forallb in_tile l && distinct Leaf l && ", "forallb in_tile l && "),
    ("R.all_words", "a word may be left out", " && (Z.of_nat (List.length (filter possible l)) =? words).", "."),
    ("R.in_tile", "a word outside the tile may be written", "forallb in_tile l && distinct", "distinct"),
    ("R.over_store", "a store before the last K tile", "if over m && (snd e1 mod 2 =? 0) then", "if (snd e1 mod 2 =? 0) then"),
    ("R.over_add", "an atomic add before the last K tile", "Some e => if over m then Some [e] else None", "Some e => Some [e]"),
    ("R.store_split", "a store when K is split", "      | Some ga, Some x, Some y, Some true =>", "      | Some ga, Some x, Some y, _ =>"),
    ("R.add_alone", "an atomic add when K is not split", "      | Some ga, Some x, Some false =>", "      | Some ga, Some x, _ =>"),
    ("R.write_guard", "a write's guard may say anything", "&& (0 <=? cst) && (0 <=? o) && covers_out r n l", "&& (0 <=? cst) && (0 <=? o)"),
    ("R.sum_order", "sums of different numbers of K steps are added up", "(h =? h') && (h =? h2) then", "(h =? h2) then"),
    ("R.sum_start", "a 0 counts as an empty sum at any K tile", "if m_it0 m then Some (Acc r n 1) else None", "Some (Acc r n 1)"),
    ("R.sum_whole", "a K tile may add less than all of itself", "if h * 32 =? sCK S then Some (Acc r n 0) else None", "Some (Acc r n 0)"),
    ("R.no_tile_ends", "a block with no tile need not end", "         | Some b => forallb (fun t => negb (slive t)) (sts b)\n", "         | Some b => true\n"),
    ("R.no_k_silent", "a block with no K tile may write", "(if nk0 then match e with [] => true | _ => false end else once_each e)", "(if nk0 then true else once_each e)"),
    ("R.last_tile_ends", "a block after its last tile need not end", "(if wrap then forallb (fun t => negb (slive t)) (sts b')", "(if wrap then true"),
    ("R.one_exit", "one of the eight ways out is not looked at", "\n  && exit_ok st b false true false && exit_ok", "\n  && exit_ok"),
    ("R.invariant_kept", "the K loop need not come back to its invariant", "  | O => sle m_start b inv0\n", "  | O => true\n"),
    ("R.invariant_met", "the K loop need not start in its invariant", "Some s2, Some inv0 => sle m_enter s2 inv0 && loop_ok", "Some s2, Some inv0 => loop_ok"),
    ("R.tile_top", "the tile loop need not start in its invariant", "      sle (mk_mode false true None None None None None) s1 st\n      && match", "      match"),
    ("R.wf", "the kernel need not be well formed", "  shape_ok && wf_kernel k &&\n", "  shape_ok &&\n"),
    ("R.zero_is_k_tile", "0 is the K tile's number at any K tile", "  | C 0, L VIT 0 => m_it0 m\n", "  | C 0, L VIT 0 => true\n"),
    ("R.readers", "who read a shared byte is forgotten", "ole sb_eqb v v' && oeqb Nat.eqb w w' && readers_eqb r r'", "ole sb_eqb v v' && oeqb Nat.eqb w w'"),
    ("R.writer", "who wrote a shared byte is forgotten", "ole sb_eqb v v' && oeqb Nat.eqb w w' && readers_eqb r r'", "ole sb_eqb v v' && readers_eqb r r'"),
    ("R.next_tile", "a guard about the K tile is kept for the next tile", "RLt v _ _ => tile_free v | _ => false end) l then Some (All l)", "RLt v _ _ => true | _ => false end) l then Some (All l)"),
]


def contract_fields(text):
    """Every field of the record: (name, its text)."""
    record = text[text.index("Record contract"):]
    record = record[record.index("{") + 1:record.index("\n}.")]
    return re.findall(r"(\bc_\w+) : (.*?)(?=;\s+c_\w+ :|$)", record, re.S)


def breaks(proofs):
    for name, what in contract_fields((proofs / f"{LAUNCH}.v").read_text()):
        yield "contract", (f"C.{name}", LAUNCH, f"dropped: {' '.join(what.split())}", f"{name} : {what}", f"{name} : True", MUST)
    for w in WORDS:
        yield "contract", w
    for name, what, find, new in RULES:
        yield "rules", (name, SYM, what, find, new, MUST)


def run_break(base, work, item):
    name, file, what, find, new, want = item
    d = Path(tempfile.mkdtemp(prefix=name + "_", dir=work))
    shutil.copytree(base, d, dirs_exist_ok=True)
    text = (d / f"{file}.v").read_text()
    if text.count(find) != 1:
        return name, what, "NOT APPLIED", f"`{find[:50]}` is {text.count(find)} times in {file}.v", want, False
    (d / f"{file}.v").write_text(text.replace(find, new))
    rest = CHAIN[CHAIN.index(file):]
    for f in rest:
        (d / f"{f}.vo").unlink()
    for f in rest:
        state, said = coqc(d, f)
        if state != "ok":
            break
    shutil.rmtree(d)
    good = (state != "ok") == (want == MUST)
    # A change that Coq cannot even read tests nothing.
    if "yntax error" in said or f == SYM and state != "ok":
        good, said = False, "the change itself is refused: " + said
    return name, what, "proved" if state == "ok" else "not proved", "" if state == "ok" else said, want, good


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--part", nargs="+", default=["shapes", "changes", "wrong", "contract", "rules"])
    parser.add_argument("--every", type=int, default=1, help="of the one-step changes, one in N")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) * 3 // 4))
    parser.add_argument("--only", nargs="+", help="of the contract and rules parts, these breaks")
    parser.add_argument("--kernels", type=Path, help="a folder of NAME.v files instead of emitting")
    parser.add_argument("--proofs", type=Path, default=ROOT / "proofs")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    say, wrong, started = [], [], time.time()

    def table(part, head, rows):
        with open(args.outdir / f"{part}.tsv", "w") as f:
            for row in [head, *rows]:
                f.write("\t".join(str(x).replace("\t", " ").replace("\n", " ") for x in row) + "\n")

    with tempfile.TemporaryDirectory(prefix="y_launch_checks_") as tmp:
        work = Path(tmp)
        pool = ThreadPoolExecutor(args.jobs)
        kernel_parts = [p for p in ("shapes", "changes", "wrong") if p in args.part]
        if kernel_parts:
            names = list(SHAPES) if "shapes" in args.part else CHANGED
            if args.kernels:
                names = [n for n in names if (args.kernels / f"{n}.v").exists()]
            changed = [n for n in CHANGED if n in names]
            driver = build_driver(args.proofs, work, names, args.jobs, args.kernels)
        if "shapes" in args.part:
            rows = [r[0] for r in pool.map(lambda n: ask(driver, "shapes", n, *SHAPES[n][0].split()), names)]
            table("shapes", ("kernel", "M N K tile_M tile_N tile_K threads rows stages", "check", "time"), rows)
            wrong += [f"shapes: {r}" for r in rows if r[2] != "accepted"]
            say.append(f"shapes: {sum(r[2] == 'accepted' for r in rows)} of {len(rows)} emitted kernels accepted")
        for part in ("changes", "wrong"):
            if part not in args.part:
                continue
            split = args.jobs * 4 if part == "changes" else 6
            every = split * args.every if part == "changes" else split
            asked = [(part, n, *SHAPES[n][0].split(), i, every) for n in changed for i in range(split)]
            rows = [r for rs in pool.map(lambda a: ask(driver, *a), asked) for r in rs]
            if part == "changes":
                same = [r for r in rows if r[1] == "nothing"]
                rows = [r for r in rows if r[1] != "nothing"]
                wrong += [f"{part}: unchanged: {r}" for r in same if r[2:] != ["accepted", "right"]]
            table(part, ("kernel", "change", "check", "run"), sorted(rows, key=lambda r: (r[0], [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", r[1])])))
            for n in changed:
                mine = [r for r in rows if r[0] == n]
                right = [r for r in mine if r[3] == "right"]
                bad = [r for r in mine if r[2] == "accepted" and r[3] != "right"]
                wrong += [f"{part}: ACCEPTED, BUT WRONG: {r}" for r in bad]
                say.append(f"{part}, {n}: {len(mine)}, of which {len(mine) - len(right)} give a wrong answer or are refused by the machine: "
                           f"{len(mine) - len(right) - len(bad)} refused by the check, {len(bad)} ACCEPTED (must be 0); of the {len(right)} that are "
                           f"right on these launches the check accepts {sum(r[2] == 'accepted' for r in right)}")
        if {"contract", "rules"} & set(args.part):
            base = work / "base"
            base.mkdir()
            for f in CHAIN:
                shutil.copy(args.proofs / f"{f}.v", base)
                need(base, f)
            for junk in base.iterdir():
                if junk.suffix not in (".v", ".vo"):
                    junk.unlink()
            jobs = [b for b in breaks(args.proofs) if b[0] in args.part and (not args.only or b[1][0] in args.only)]
            done = list(ThreadPoolExecutor(max(1, args.jobs * 2 // 3)).map(lambda b: (b[0], run_break(base, work, b[1])), jobs))
            for part in ("contract", "rules"):
                rows = [r for p, r in done if p == part]
                if not rows:
                    continue
                table(part, ("name", "change", "the proof", "why not", "expected", "as it should be"), [(*r[:5], "yes" if r[5] else "NO") for r in rows])
                wrong += [f"{part}: {r}" for r in rows if not r[5]]
                for want in (MUST, HARMLESS):
                    of = [r for r in rows if r[4] == want]
                    if of:
                        say.append(f"{part}, {want}: {len(of)}, not proved {sum(r[2] == 'not proved' for r in of)}, proved {sum(r[2] == 'proved' for r in of)}")
                over = [r[0] for r in rows if r[3].startswith("over ")]
                say.append(f"{part}, stopped by the {SECONDS} s or {MEMORY >> 30} GB limit (counted as not proved): {len(over)} {' '.join(over)}")
    say.append(f"not as they should be: {len(wrong)}" + "".join("\n  " + w for w in wrong))
    say.append(f"{time.time() - started:.0f} s with {args.jobs} jobs, one in {args.every} of the changes")
    (args.outdir / "summary.txt").write_text("\n".join(say) + "\n")
    print("\n".join(say))
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
