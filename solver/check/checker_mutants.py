"""Mutants of solver/lrat_check.ysu: each built with Y and run through
mutate.py (20 proof mutants per example proof). Caught when mutate.py
fails: a disagreement with ref_lrat.py, a satisfiable formula verified, a
rule case verified, or an example proof refused.

usage: checker_mutants.py Y_COMPILER EXAMPLES_DIR"""
import os, subprocess, sys, tempfile

D = os.path.dirname(os.path.abspath(__file__))
Y, EX = sys.argv[1], sys.argv[2]
SRC = open(os.path.join(D, "..", "lrat_check.ysu")).read()
M = [
    ("coverage never fails", "                    if c >= ratm.len() || ratm[c] != mark {\n                        return 0;", "                    if c >= ratm.len() && ratm[c] != mark {\n                        return 0;"),
    ("empty lemma without conflict", "    if lem.len() == 0 {\n        return 0;\n    }\n    let np", "    if lem.len() == 0 {\n        return 1;\n    }\n    let np"),
    ("candidate need not hold the pivot", "        if has_np == 0 {\n            return 0;", "        if has_np == 2 {\n            return 0;"),
    ("two free literals pass", "            if cand >= 0 && cand != x {\n                return 0;", "            if cand >= 0 && cand != x {\n                return 1;"),
    ("everything a tautology", "        if mask[x ^ 1] >= tp {\n            return 1;", "        if mask[x ^ 1] >= 0 {\n            return 1;"),
    ("group needs no conflict", "        if done == 0 {\n            return 0;\n        }\n    }", "        if done == 2 {\n            return 0;\n        }\n    }"),
    ("ids need not increase", "            if lid <= g[1] {", "            if lid < 0 {"),
    ("deletion ignored", "                    start[c] = 0 - 1;\n", ""),
    ("deleted hint usable", "    let s: I64 = start[cid];\n    if s < 0 {\n        return 0;\n    }\n    let mut p: I64 = s;\n    let mut cand", "    let s: I64 = start[cid];\n    if s < 0 - 5 {\n        return 0;\n    }\n    let mut p: I64 = s;\n    let mut cand"),
    ("group assignments leak", "        let t: I64 = base + k;", "        let t: I64 = base;"),
    ("unit sets the wrong polarity", "    if mask[cand ^ 1] < t {\n        mask[cand ^ 1] = t;", "    if mask[cand] < t {\n        mask[cand] = t;"),
    ("prefix failure ignored", "        let r: I64 = unit(hints[i], tp, lits, start, mask);\n        if r == 0 {\n            return 0;", "        let r: I64 = unit(hints[i], tp, lits, start, mask);\n        if r == 0 {\n            return 1;"),
    ("no empty clause needed", "    if g[7] == 0 {\n        println(\"c the proof never", "    if g[7] == 5 {\n        println(\"c the proof never"),
    ("formula literal range unchecked", "            if l == 0 || x > nv || x < 0 - nv {", "            if l == 0 {"),
    ("stale stamps count", "    let base: I64 = g[0] + 1;", "    let base: I64 = 1;"),
]
work = tempfile.mkdtemp(prefix="lrat_checker_mutants_")
for name, a, b in M:
    assert SRC.count(a) == 1, name
    src = os.path.join(work, "mut.ysu")
    open(src, "w").write(SRC.replace(a, b))
    exe = os.path.join(work, "mut_bin")
    if os.path.exists(exe):
        os.remove(exe)
    subprocess.run([Y, src, "-o", exe], capture_output=True, text=True, cwd=work)
    if not os.path.exists(exe):
        print(f"{name}: DID NOT BUILD", flush=True)
        continue
    r = subprocess.run([sys.executable, os.path.join(D, "mutate.py"), exe, EX, "20"], capture_output=True,
                       text=True, env=dict(os.environ, TMPDIR=work))
    out = r.stdout + r.stderr
    summary = [l for l in out.splitlines() if l.startswith("mutants:")]
    first_error = [l for l in out.splitlines() if "Error" in l]
    what = summary[0] if summary else (first_error[-1] if first_error else "no summary")
    print(f"{name}: {'CAUGHT' if r.returncode else 'SURVIVED'} ({what})", flush=True)
