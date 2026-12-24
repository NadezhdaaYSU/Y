#!/usr/bin/env python3
"""Every one-step change of emitted kernels of the MID and LARGE tiles: is any
accepted by the check and wrong when run?

    python3 tools/ptx_coq/mutants_other_tiles.py OUTDIR [--every N] [--jobs N] [--kernels NAME ...]

launch_checks.py's `changes` part did this for two kernels of the small tile
(64x64x64).  The compiler picks the 64x128x64 and 128x128x64 tiles for every
shape with at least 64 such tiles, too big to run in the semantics, so the
kernels here are those tiles forced onto small shapes with Y_INT8_TILE (the
same emitter code, with the tile given).  The changes are driver_launch.ml's;
a change the check accepts is run on up to five grids and compared with the
product (driver_mutants.ml).  OUTDIR/changes.tsv, summary.txt.  Exit 0 only if
no change is accepted and wrong.
"""
import argparse
import resource
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import launch_checks as lc  # noqa: E402

KERNELS = {
    "m1": ("64 128 128 64 128 64 128 16 3", "64,128,64,2,2,3,3,16"),
    "m2": ("80 136 96 64 128 64 128 16 3", "64,128,64,2,2,3,3,16"),
    "l1": ("144 136 96 128 128 64 128 32 3", "128,128,64,2,2,3,2,32"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--kernels", nargs="*", default=None, help="names from KERNELS; all if left out")
    args = ap.parse_args()
    # The large tile's printed text overflows coqc's default 8 MB stack.
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    out = Path(args.outdir).resolve()
    out.mkdir(parents=True)
    lc.SHAPES.update(KERNELS)
    d = out / "driver"
    d.mkdir()
    for f in ("PtxSubset", "PtxBlock", "PtxBlockSym"):
        shutil.copy(lc.ROOT / "proofs" / f"{f}.v", d)
        lc.need(d, f)
    names = args.kernels or list(KERNELS)
    for n in names:
        (d / f"{n}.v").write_text(lc.emit(out / "kernels", n))
        lc.need(d, n)
    (d / "Kernels.v").write_text("From Stdlib Require Import List String.\nRequire " + " ".join(names) + ".\nDefinition kernels := ("
                                 + "".join(f'("{n}"%string, {n}.{n}) :: ' for n in names) + "nil)%list.\n")
    shutil.copy(HERE / "ExtractLaunch.v", d)
    shutil.copy(HERE / "driver_mutants.ml", d)
    lc.need(d, "Kernels")
    lc.need(d, "ExtractLaunch")
    r = subprocess.run(["ocamlfind", "ocamlopt", "-package", "zarith,unix", "-linkpkg", "-w", "-a", "ptxlaunch.mli", "ptxlaunch.ml",
                        "driver_mutants.ml", "-o", "driver_mutants"], cwd=d, capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stdout + r.stderr)
    drv = d / "driver_mutants"
    parts = [(n, i) for n in names for i in range(args.every * 4) if i % args.every == 0]
    # each kernel's changes, in args.every * 4 strides of which every args.every-th is taken
    stride = args.every * 4

    def go(p):
        n, first = p
        return lc.ask(drv, "changes", n, *KERNELS[n][0].split(), first, stride)

    rows = []
    with open(out / "changes.tsv", "w") as f:  # written as each part ends, so a stopped run keeps what it did
        f.write("kernel\tchange\tcheck\twhen run\n")
        with ThreadPoolExecutor(args.jobs) as pool:
            for got in pool.map(go, parts):
                rows += got
                for r in got:
                    f.write("\t".join(r) + "\n")
                f.flush()
    bad = [r for r in rows if r[2] == "accepted" and r[3] != "right"]
    lines = []
    for n in names:
        mine = [r for r in rows if r[0] == n]
        acc = [r for r in mine if r[2] == "accepted"]
        lines.append(f"{n} {KERNELS[n][0]}: {len(mine)} changes, {len(acc)} accepted "
                     f"({sum(1 for r in acc if r[3] == 'right')} right when run, {sum(1 for r in acc if r[3] != 'right')} wrong)")
    lines.append(f"accepted and wrong: {len(bad)}")
    lines += ["\t".join(r) for r in bad]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
