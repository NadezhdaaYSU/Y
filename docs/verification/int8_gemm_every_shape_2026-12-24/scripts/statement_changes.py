#!/usr/bin/env python3
"""statement_changes.py WORK: WORK is check.sh's folder (compiled). Each change
to a new file's statement or definitions is made in a copy and coqc asked again.
"must fail" changes must stop the proof; the control must not."""
import resource, shutil, subprocess, sys
from pathlib import Path

work = Path(sys.argv[1])
resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
CHANGES = [
    ("Int8GemmShapes", "the top-rows hypothesis dropped",
     "  cdiv m (cta_m (tile_rule m n)) * cta_m (tile_rule m n) < two32 ->\n  List.length (k_params kn) = 3%nat ->\n  shape_ok", "  List.length (k_params kn) = 3%nat ->\n  shape_ok", "must fail"),
    ("Int8GemmShapes", "K up to 131,072 (one more K tile of 32)", "Definition max_k : Z := 131040.", "Definition max_k : Z := 131072.", "must fail"),
    ("Int8GemmShapes", "B read at row r", "entry L (pb BB) (c * k + x)) (Z.to_nat k)))\n            /\\ (gz = 1", "entry L (pb BB) (r * k + x)) (Z.to_nat k)))\n            /\\ (gz = 1", "must fail"),
    ("Int8GemmShapes", "C's old word never added", "= Some (u32 ((if gz =? 1 then 0 else held L (pb BC + 4 * (r * n + c)))\n", "= Some (u32 (0\n", "must fail"),
    ("Int8GemmShapes", "the mid tile said to be 64x64", "Definition mid : tile := mk_tile 64 128 2 2 64 3 16.", "Definition mid : tile := mk_tile 64 64 2 2 64 3 16.", "must fail"),
    ("Int8GemmShapesFamily", "a kernel said to have K = 128", "(80, 72, 96, Int8GemmAt_80_72_96", "(80, 72, 128, Int8GemmAt_80_72_96", "must fail"),
    ("Int8GemmShapesFamily", "the large tile's kernel said to be the mid tile's shape", "(2048, 4096, 4096, Int8GemmAt_2048_4096_4096", "(528, 1032, 96, Int8GemmAt_2048_4096_4096", "must fail"),
    ("Int8GemmShapes", "a comment changed (control)", "(** The top rows: M = 2^32 - 16", "(** The top rows: M is 2^32 - 16", "must pass"),
]
rows, bad = [], 0
for i, (f, what, old, new, want) in enumerate(CHANGES):
    d = work.parent / f"{work.name}_change{i}"
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(work, d)
    src = (d / f"{f}.v").read_text()
    assert src.count(old) == 1, (f, what)
    (d / f"{f}.v").write_text(src.replace(old, new))
    files = [f] + (["Int8GemmShapesFamily"] if f == "Int8GemmShapes" else [])
    ok = all(subprocess.run(["coqc", "-w", "none", "-Q", ".", "", f"{x}.v"], cwd=d, capture_output=True, timeout=1800).returncode == 0
             for x in files)
    got = "proved" if ok else "stops"
    right = (want == "must pass") == ok
    bad += not right
    rows.append(f"{f}\t{what}\t{want}\t{got}\t{'as it should' if right else 'WRONG'}")
    shutil.rmtree(d)
print("\n".join(rows))
print(f"{len(CHANGES)} changes, {bad} not as they should be")
sys.exit(1 if bad else 0)
