#!/usr/bin/env python3
"""The verified check on many shapes the compiler emits, and launches of some
of them judged against a product written here.

    python3 tools/ptx_coq/shape_sweep.py OUTDIR --set NAME [--jobs N] [--runs]

from the repository root, after `cargo build --release --bin Y --example
ptx_to_coq` (Y and PTX_TO_COQ name the two programs) and with coqc and
ocamlfind (zarith, unix) on the PATH.  OUTDIR must be new.

proofs/PtxBlockLaunch.v proves: a kernel that PtxBlockSym.check accepts gives
the product on every launch that meets the contract, in every order.  Which
kernels the compiler emits is not in Coq.  So for each shape of a set:

- Y emits the PTX with its own tile rule (no Y_INT8_TILE, a pinned sm_89
  profile, so nothing about this machine is read);
- the tile Y names in the PTX header must be the one `tile_rule` below says,
  which mirrors int8_staged_tile and proofs/Int8GemmShapes.v's tile_rule;
- shapes Y refuses must be the ones `supported` below refuses (the mirror of
  emit_int8_gemm_kernel's and emit_int8_staged_gemm_kernel's refusals);
- the check, extracted from the proofs, runs on the kernel.  Accepted means:
  if the extraction is faithful, the theorem holds for this kernel.

With --runs, kernels of the set with few enough tiles are also RUN by
PtxBlock.run_launch (extracted) on several grids, K split or not, over C that
holds nonzero words, with bytes from several patterns (all -128, all 127,
mixed signs, random), and C is compared with `reference` below: plain Python
integers, wrapped to 32 bits only at the end, the wrap written out.

A passing sweep is not a proof.  It is a search for a kernel the compiler
emits that the check refuses (a hole in what is proved) or that runs wrong
(a hole in the proof, or in the extraction).

Sets: see SETS.  OUTDIR gets sweep.tsv, runs.tsv and summary.txt.  Exit 0 only
if every emitted kernel is accepted, every tile and refusal agrees with the
mirrors, and every run is right.
"""
import argparse
import os
import random
import re
import resource
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
U32 = (1 << 32) - 1
I32 = (1 << 31) - 1
MAX_K = 131_040

# cta_m, cta_n, warps_m, warps_n, cta_k, stages, group_m (int8_staged_gemm.rs)
LARGE = (128, 128, 2, 2, 64, 3, 32)
MID = (64, 128, 2, 2, 64, 3, 16)
SMALL = (64, 64, 2, 2, 64, 4, 16)


def cdiv(a, b):
    return (a + b - 1) // b


def tile_rule(m, n):
    """int8_staged_tile for sm_80 and later, no Y_INT8_TILE."""
    for t in (LARGE, MID):
        if t[0] <= m and t[1] <= n and cdiv(m, t[0]) * cdiv(n, t[1]) >= 64:
            return t
    return SMALL


def supported(m, n, k):
    """None if Y emits the unscaled int8 GEMM for @tile(m, n, k) on sm_80+,
    else why not (the compiler's own refusals, in its order)."""
    if not (0 < m <= U32 and 0 < n <= U32 and 0 < k <= U32):
        return "not a positive 32-bit literal"
    if k > MAX_K:
        return "K past the exact range"
    if m % 16 or n % 8 or k % 32:
        return "not whole m16n8k32 blocks"
    cm, cn, wm, wn, ck, st, g = tile_rule(m, n)
    threads = wm * wn * 32
    rows_per_pass = threads // (ck // 16)
    if cdiv(m, cm) * cdiv(n, cn) > U32 or 4 * n > U32:
        return "32-bit tile ids and row strides"
    widest = [max(cm // rows_per_pass, cn // rows_per_pass) * rows_per_pass * k, ((cm // wm) * n + cn // wn) * 4]
    if any(w > I32 for w in widest):
        return "an offset past a 32-bit immediate"
    return None


def shape_numbers(m, n, k):
    cm, cn, wm, wn, ck, st, g = tile_rule(m, n)
    return [m, n, k, cm, cn, ck, wm * wn * 32, g, st]


def reference(a, b, c0, m, n, k, gz, bend=None):
    """C as int32 words after the launch: sum over x of A[r][x] * B[q][x], A
    and B signed bytes, plus C's old word when K is split (gz > 1), wrapped to
    32 bits two's complement once, at the end."""
    out = []
    val = (lambda v: v) if bend == "unsigned" else sx
    for r in range(m):
        ar = a[r * k:(r + 1) * k]
        for q in range(n):
            qb = r if bend == "B row r" else q
            bq = b[qb * k:(qb + 1) * k]
            if bend == "K - 1 terms":
                bq = bq[:-1]
            s = sum(val(x) * val(y) for x, y in zip(ar, bq))
            old = int.from_bytes(c0[4 * (r * n + q):4 * (r * n + q) + 4], "little", signed=True)
            if (gz > 1 and bend != "old C never added") or bend == "old C always added":
                s += old
            s &= 0xFFFFFFFF
            out.append(s - (1 << 32) if s >= 1 << 31 else s)
    return out


def sx(v):
    return v - 256 if v >= 128 else v


def stack():
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))


# ---- the sets of shapes ------------------------------------------------------

def box():
    """Every combination of edges of the small tile (64x64x64, 4 stages,
    groups of 16 tile rows): M cut after 16, 32 or 48 rows of a tile or not,
    one to four tile rows; N cut after 8 to 56 columns or not, one or two
    tile columns; K a whole or half K tile, one to six K tiles (fewer than,
    as many as and more than the stages); and tile rows past a group of 16."""
    s = [(m, n, k) for m in (16, 32, 48, 64, 80, 112, 128, 192, 240, 256) for n in (8, 16, 32, 56, 64, 72, 104, 120, 128)
         for k in (32, 64, 96, 160, 352)]
    s += [(m, n, k) for m in (1040, 1088) for n in (8, 56, 64, 72) for k in (32, 96)]
    return s


def small_runs():
    """Shapes small enough to RUN in the semantics with several grids: each
    edge of the small tile once at least."""
    return [(m, n, k) for m in (16, 48, 64, 80, 128) for n in (8, 24, 64, 72, 136) for k in (32, 64, 96, 160)]


def big():
    """The mid and large tiles at their edges, and shapes at the compiler's
    limits: the largest K, the widest immediates, very many tiles."""
    s = set()
    for m in (512, 528, 1008, 1024, 1040, 1072, 2048, 2064, 4096):
        for n in (512, 520, 1016, 1024, 1032, 1096, 2048, 4096):
            for k in (32, 64, 96, 4096, 4128):
                s.add((m, n, k))
    for m, n in ((64, 8192), (80, 8192), (96, 8200), (64, 65536), (128, 131072), (1024, 128), (8192, 128), (8192, 136), (8192, 8)):
        for k in (32, 96, 4096, MAX_K - 32, MAX_K):
            s.add((m, n, k))
    # Largest K with each tile, and more K tiles than 2^11.
    for m, n in ((16, 8), (64, 128), (1024, 1024), (4096, 11008), (11008, 4096)):
        s.add((m, n, MAX_K))
    # Very many tiles; offsets near 2^31 (N at the widest immediate: (64 n + 64) * 4 <= 2^31 - 1).
    s |= {(16 * 65536, 8, 32), (2 ** 24, 2 ** 20, 64), (16, 8388592, 32), (64, 8388544, 64), (2 ** 20 + 16, 8388544 - 8, 96)}
    # M at the top of 32 bits: the check's shape facts ask for TM * CM < 2^32.
    s |= {(2 ** 32 - 64, 8, 32), (2 ** 32 - 16, 8, 32), (2 ** 32 - 128, 128, 32), (2 ** 32 - 16, 128, 32)}
    return sorted(s)


def llm():
    """Shapes of LLM layers (M = tokens, N x K = a weight)."""
    s = set()
    for m in (16, 32, 128, 512, 2048, 8192):
        for n, k in ((4096, 4096), (11008, 4096), (4096, 11008), (14336, 4096), (4096, 14336), (896, 896), (4864, 896), (896, 4864),
                     (1024, 4096), (151936, 896), (128256, 4096)):
            s.add((m, n, k))
    return sorted(s)


def refusals():
    """Shapes at and past each limit: Y must refuse exactly those the mirror
    refuses (two of these are inside the limits and are emitted)."""
    return [(16, 8, MAX_K + 32), (17, 8, 32), (16, 9, 32), (16, 8, 48), (16, 2 ** 30, 32), (16, 8388600, 32),
            (2 ** 22, 2 ** 22, 32), (16 * 2 ** 27, 2 ** 25, 64), (2 ** 32 - 16, 8, 2 ** 20)]


SETS = {"box": box, "runs": small_runs, "big": big, "llm": llm, "refusals": refusals,
        "quick": lambda: box()[::97] + big()[::9] + refusals(),
        "controls": lambda: [(16, 8, 64), (48, 24, 96), (80, 72, 160)]}


# ---- emitting ------------------------------------------------------------------

def y_bin():
    return os.environ.get("Y", str(ROOT / "target/release/Y"))


def emit(folder, i, m, n, k):
    d = folder / f"e{i}"
    d.mkdir(parents=True)
    (d / ".ysu_hw_profile").write_text("SM_VERSION=8.9\nCOMPUTE_CAPABILITY=8.9\nGPU_NAME=NVIDIA GeForce RTX 4070 Ti SUPER\nSM_COUNT=66\n")
    (d / "g.ysu").write_text(f"@tile({m}, {n}, {k})\nkernel g(A: GlobalMemory<I8>, B: GlobalMemory<I8>, C: GlobalMemory<I32>) {{\n}}\n\nfn main() {{}}\n")
    env = {x: v for x, v in os.environ.items() if x not in ("Y_INT8_TILE", "Y_CTA_OVERRIDE")}
    r = subprocess.run([y_bin(), "g.ysu", "--emit-ptx"], cwd=d, env=env, capture_output=True, text=True)
    p = d / "g.ptx"
    if r.returncode or not p.exists():
        said = re.sub(r"\x1b\[[0-9;]*m", "", r.stdout + r.stderr).strip().splitlines()
        return None, said[-1:] or ["no PTX"]
    return p, None


def header_tile(ptx):
    """The tile the PTX header names: (cta_m, cta_n, cta_k, warps_m, warps_n, stages)."""
    for line in ptx.read_text().splitlines():
        if "[Y INT8 TENSOR CORE GEMM]" in line:
            parts = [x.strip() for x in line.split("|")]
            cta = parts[2].split()[1].split("x")
            warps = parts[3].split()[0].split("x")
            st = parts[4].split()[0]
            return (int(cta[0]), int(cta[1]), int(cta[2]), int(warps[0]), int(warps[1]), int(st))
    return None


def to_coq(ptx, name):
    """ptx_to_coq's file up to the kernel's definition (the printed text and
    the print-back theorem are left out: proofs/Int8GemmShapes.v keeps them
    for the kernels it proves)."""
    tool = os.environ.get("PTX_TO_COQ", str(ROOT / "target/release/examples/ptx_to_coq"))
    text = subprocess.run([tool, name, str(ptx)], check=True, capture_output=True, text=True).stdout
    cut = text.index(f"\nDefinition {name}_text")
    return text[:cut] + "\n"


def coqc(d, f):
    r = subprocess.run(["coqc", "-w", "none", "-Q", ".", "", f"{f}.v"], cwd=d, capture_output=True, text=True, preexec_fn=stack)
    if r.returncode:
        sys.exit(f"coqc {f}: {r.stdout[-2000:]}{r.stderr[-2000:]}")


BATCH = 10  # kernels per driver: ocamlopt runs out of memory on big extracted files


def base_proofs(work):
    d = work / "base"
    if not d.exists():
        d.mkdir()
        for f in ("PtxSubset", "PtxBlock", "PtxBlockSym"):
            shutil.copy(ROOT / "proofs" / f"{f}.v", d)
            coqc(d, f)
    return d


def build(work, names, jobs, tag):
    d = work / f"driver{tag}"
    d.mkdir()
    for f in base_proofs(work).iterdir():
        shutil.copy(f, d)
    for name in names:
        shutil.copy(work / "coq" / f"{name}.v", d)
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(lambda n: coqc(d, n), names))
    (d / "Kernels.v").write_text("From Stdlib Require Import List String.\nRequire " + " ".join(names) + ".\nDefinition kernels := ("
                                 + "".join(f'("{n}"%string, {n}.{n}) :: ' for n in names) + "nil)%list.\n")
    shutil.copy(HERE / "ExtractSweep.v", d)
    shutil.copy(HERE / "driver_sweep.ml", d)
    coqc(d, "Kernels")
    coqc(d, "ExtractSweep")
    r = subprocess.run(["ocamlfind", "ocamlopt", "-package", "zarith,unix", "-linkpkg", "-w", "-a", "ptxsweep.mli", "ptxsweep.ml",
                        "driver_sweep.ml", "-o", "driver_sweep"], cwd=d, capture_output=True, text=True, preexec_fn=stack)
    if r.returncode:
        r = subprocess.run(["ocamlfind", "ocamlopt", "-package", "zarith,unix", "-linkpkg", "-w", "-a", "ptxsweep.mli", "ptxsweep.ml",
                            "driver_sweep.ml", "-o", "driver_sweep"], cwd=d, capture_output=True, text=True, preexec_fn=stack)
    if r.returncode:
        sys.exit(r.stdout + r.stderr)
    for f in d.iterdir():
        if f.name != "driver_sweep":
            f.unlink()
    return d / "driver_sweep"


# ---- launches --------------------------------------------------------------------

PATTERNS = ["min", "max", "signs", "random"]


def inputs(pattern, m, n, k, seed):
    g = random.Random(f"{pattern}/{m}/{n}/{k}/{seed}")
    if pattern == "min":
        a, b = bytes([128]) * (m * k), bytes([128]) * (n * k)
    elif pattern == "max":
        a, b = bytes([127]) * (m * k), bytes([128]) * (n * k)  # 127 * -128: the most negative product
    elif pattern == "signs":
        a = bytes(127 if (i // k + i) % 3 else 128 for i in range(m * k))
        b = bytes(128 if (i // k * 7 + i) % 5 else 127 for i in range(n * k))
    else:
        a, b = bytes(g.randrange(256) for _ in range(m * k)), bytes(g.randrange(256) for _ in range(n * k))
    # C: nonzero old words, the margins included (they must not change).
    c = bytes(g.randrange(256) for _ in range(4 * m * n + 32))
    return a, b, c


def grids(m, n, k, numbers):
    tiles = cdiv(m, numbers[3]) * cdiv(n, numbers[4])
    kt = cdiv(k, numbers[5])
    gs = {(1, 1, 1), (tiles, 1, 1), (1, 1, 2), (1, 1, kt), (1, 1, kt + 1), (2, 2, 3), (tiles + 1, 1, 1)}
    if tiles > 1:
        gs.add((max(1, tiles // 2), 1, 2))
    return sorted(gs, key=lambda g: (g[0] * g[1] * g[2], g))


BENDS = ["unsigned", "B row r", "K - 1 terms", "old C never added", "old C always added", "C transposed"]


def run_one(driver, work, name, m, n, k, numbers, grid, pattern, seed, bend=None):
    d = work / "runs" / f"{name}_{grid[0]}x{grid[1]}x{grid[2]}_{pattern}_{(bend or 'none').replace(' ', '_')}"
    d.mkdir(parents=True)
    a, b, c = inputs(pattern, m, n, k, seed)
    for f, v in (("a", a), ("b", b), ("c", c)):
        (d / f).write_bytes(v)
    try:
        r = subprocess.run([str(driver), "run", name, *map(str, numbers), *map(str, grid), str(d)], capture_output=True, text=True,
                           preexec_fn=stack, timeout=1200)
    except subprocess.TimeoutExpired:
        return "no answer: over 1200 s"
    line = (r.stdout.strip() or r.stderr.strip()[-200:])
    if r.returncode or line != "ok":
        return f"no answer: {line}"
    out = (d / "out").read_bytes()
    want = reference(a, b, c[16:-16], m, n, k, grid[2], bend)
    if bend == "C transposed" and m == n:
        want = [want[(i % n) * n + i // n] for i in range(m * n)]
    elif bend == "C transposed":
        want = want[1:] + want[:1]
    got = [int.from_bytes(out[16 + 4 * i:20 + 4 * i], "little", signed=True) for i in range(m * n)]
    margins_kept = out[:16] == c[:16] and out[-16:] == c[-16:]
    shutil.rmtree(d)
    if got != want:
        bad = next(i for i in range(m * n) if got[i] != want[i])
        return f"wrong at C[{bad // n}][{bad % n}]: {got[bad]} for {want[bad]}"
    return "right" if margins_kept else "a byte beside C changed"


# ---- main ------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--set", required=True, choices=sorted(SETS))
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--runs", action="store_true")
    ap.add_argument("--max-run-words", type=int, default=64 * 72)
    ap.add_argument("--controls", action="store_true",
                    help="with --runs: each of BENDS, a wrong specification, must be caught by some run of each kernel")
    args = ap.parse_args()
    out = Path(args.outdir).resolve()
    out.mkdir(parents=True)
    work = out / "work"
    (work / "coq").mkdir(parents=True)
    shapes = SETS[args.set]()
    rows, kept, problems = [], [], []

    def one(item):
        i, (m, n, k) = item
        why = supported(m, n, k)
        ptx, err = emit(work / "emit", i, m, n, k)
        return i, m, n, k, why, ptx, err

    with ThreadPoolExecutor(args.jobs) as pool:
        emitted = list(pool.map(one, enumerate(shapes)))
    for i, m, n, k, why, ptx, err in emitted:
        if ptx is None:
            ok = why is not None
            rows.append([m, n, k, "-", "refused by Y", err[0] if err else "", "agrees" if ok else "Y REFUSED A SHAPE THE MIRROR CALLS SUPPORTED"])
            if not ok:
                problems.append(f"{m} {n} {k}: Y refused, mirror supports")
            continue
        if why is not None:
            rows.append([m, n, k, "-", "emitted by Y", "", f"Y EMITTED A SHAPE THE MIRROR REFUSES ({why})"])
            problems.append(f"{m} {n} {k}: Y emitted, mirror refuses ({why})")
            continue
        t = tile_rule(m, n)
        ht = header_tile(ptx)
        if ht != (t[0], t[1], t[4], t[2], t[3], t[5]):
            problems.append(f"{m} {n} {k}: header tile {ht}, mirror {t}")
        name = f"s{i}"
        (work / "coq" / f"{name}.v").write_text(to_coq(ptx, name))
        kept.append((name, m, n, k))
        shutil.rmtree(ptx.parent)

    drivers = {}
    if kept:
        batches = [kept[i:i + BATCH] for i in range(0, len(kept), BATCH)]
        base_proofs(work)
        with ThreadPoolExecutor(1) as pool:  # one ocamlopt at a time: each can take 6 GB
            built = list(pool.map(lambda b: build(work, [x[0] for x in b[1]], 1, b[0]), enumerate(batches)))
        for (_, b), drv in zip(enumerate(batches), built):
            for x in b:
                drivers[x[0]] = drv

        def acc(item):
            name, m, n, k = item
            r = subprocess.run([str(drivers[name]), "accept", name, *map(str, shape_numbers(m, n, k))], capture_output=True, text=True, preexec_fn=stack)
            return item, (r.stdout.split("\t") + ["", ""])[1:3] if r.returncode == 0 else ["crashed: " + r.stderr[-200:], ""]

        with ThreadPoolExecutor(args.jobs) as pool:
            for (name, m, n, k), (verdict, secs) in pool.map(acc, kept):
                t = tile_rule(m, n)
                rows.append([m, n, k, f"{t[0]}x{t[1]}x{t[4]}/{t[5]}", "emitted by Y", f"{verdict} {secs.strip()} s", ""])
                if verdict != "accepted":
                    problems.append(f"{m} {n} {k}: check says {verdict}")
    with open(out / "sweep.tsv", "w") as f:
        f.write("M\tN\tK\ttile/stages\tY\tcheck\tnote\n")
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")

    run_rows = []
    if args.runs and kept:
        jobs = []
        for name, m, n, k in kept:
            if m * n > args.max_run_words or k > 1024:
                continue
            nums = shape_numbers(m, n, k)
            for gi, grid in enumerate(grids(m, n, k, nums)):
                for pat in (PATTERNS if gi == 0 else [PATTERNS[gi % len(PATTERNS)]]):
                    jobs.append((name, m, n, k, nums, grid, pat, gi))
        with ThreadPoolExecutor(args.jobs) as pool:
            for j, verdict in zip(jobs, pool.map(lambda j: run_one(drivers[j[0]], work, *j), jobs)):
                name, m, n, k, nums, grid, pat, _ = j
                run_rows.append([m, n, k, "x".join(map(str, grid)), pat, verdict])
                if verdict != "right":
                    problems.append(f"run {m} {n} {k} grid {grid} {pat}: {verdict}")
        if args.controls:
            for bend in BENDS:
                caught_all = True
                for name in sorted({j[0] for j in jobs}):
                    mine = [j for j in jobs if j[0] == name]
                    with ThreadPoolExecutor(args.jobs) as pool:
                        verdicts = list(pool.map(lambda j: run_one(drivers[j[0]], work, *j, bend=bend), mine))
                    caught = sum(1 for v in verdicts if v.startswith("wrong"))
                    run_rows.append(["control", name, bend, "", "", f"{caught} of {len(mine)} runs caught it"])
                    if caught == 0:
                        caught_all = False
                        problems.append(f"control {bend}: no run of {name} caught it")
        with open(out / "runs.tsv", "w") as f:
            f.write("M\tN\tK\tgrid\tbytes\tC after the launch\n")
            for r in run_rows:
                f.write("\t".join(map(str, r)) + "\n")

    n_emit = len(kept)
    n_acc = sum(1 for r in rows if str(r[5]).startswith("accepted"))
    plain = [r for r in run_rows if r[0] != "control"]
    summary = [f"set {args.set}: {len(shapes)} shapes, {n_emit} emitted by Y, {n_acc} accepted by the check, "
               f"{len(shapes) - n_emit} refused by Y; {len(plain)} runs, {sum(1 for r in plain if r[-1] == 'right')} right"
               + (f"; controls: {sum(1 for r in run_rows if r[0] == 'control')} (wrong specification, kernel) pairs, "
                  f"{sum(1 for r in run_rows if r[0] == 'control' and not r[-1].startswith('0 of'))} caught" if args.controls else ""),
               f"problems: {len(problems)}"] + problems
    (out / "summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary[:2 + 40]))
    shutil.rmtree(work / "emit", ignore_errors=True)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
