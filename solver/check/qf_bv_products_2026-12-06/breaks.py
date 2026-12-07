"""Deliberate breaks of the product keys in solver/bvblast.ysu, one at a time.

    python3 -I breaks.py REPO OUT_TXT [NAME...]

Each break replaces one piece of text (which must occur exactly once) in the
repo's solver/bvblast.ysu, runs every test of tests/bvblast.rs (cargo test
-j1, one test thread, its own systemd scope, CPU 31, nice 19), records which
tests fail, and puts the file back byte for byte (checked). "head" runs the
tests with the bvblast.ysu of commit 234ce4a (no keys) as a control.
"""
import os, re, subprocess, sys, time

REPO, OUT = sys.argv[1], sys.argv[2]
ONLY = set(sys.argv[3:])
SRC = os.path.join(REPO, "solver/bvblast.ysu")

BREAKS = [
    ("B1 key coefficient dropped in pnf_push", "        return c * tval(tm, k);\n    }\n    sc.push(2 * u);", "        return c;\n    }\n    sc.push(2 * u);"),
    ("B2 a scaled term's coefficient dropped", "        c = tcf(tm, ta, t, 0);\n        u = targ(tm, ta, t, 0);", "        c = 1;\n        u = targ(tm, ta, t, 0);"),
    ("B3 a scaled term pushed whole and its coefficient counted", "    sc.push(2 * u);\n    return c;", "    sc.push(2 * t);\n    return c;"),
    ("B4 a shift amount entered as a factor", "        sc.push(2 * fb + 1);", "        sc.push(2 * fb);"),
    ("B5 entries not sorted", "    let mut i: I64 = s + 1;\n    @invariant(true)\n    while i < e {", "    let mut i: I64 = s + 1;\n    @invariant(true)\n    while i < s {"),
    ("B6 no key made (cap 0)", "    if n > 32 {", "    if n > 0 {"),
    ("B7 no cap", "    if n > 32 {", "    if n > 1000000000 {"),
    ("B8 coefficient not reduced mod 2^w in the key", "    return tget(83, w, 0, n, 0, 0, c & wmask(w), sc, s, tm, ta, th);", "    return tget(83, w, 0, n, 0, 0, c, sc, s, tm, ta, th);"),
    ("B9 width left out of the key", "    return tget(83, w, 0, n, 0, 0, c & wmask(w), sc, s, tm, ta, th);", "    return tget(83, 1, 0, n, 0, 0, c & wmask(w), sc, s, tm, ta, th);"),
    ("B10 a key's stand-in never set", "    if tm[9 * k + 8] < 0 {\n        tm[9 * k + 8] = p;\n    }", "    if tm[9 * k + 8] < 0 {\n    }"),
    ("B11 a product's key never set", "    if tm[9 * p + 8] < 0 {\n        tm[9 * p + 8] = k;\n    }", "    if tm[9 * p + 8] < 0 {\n    }"),
    ("B12 mk_mul: a zero coefficient gives x", "        if ((cx * cy) & wmask(w)) == 0 {\n            cut(sc, s);\n            return mkc(w, 0, 0, sc, tm, ta, th);", "        if ((cx * cy) & wmask(w)) == 0 {\n            cut(sc, s);\n            return x;"),
    ("B13 mk_mul: zero-coefficient check removed", "        if ((cx * cy) & wmask(w)) == 0 {\n            cut(sc, s);\n            return mkc(w, 0, 0, sc, tm, ta, th);\n        }\n        let k: I64 = pkey(w, cx * cy,", "        let k: I64 = pkey(w, cx * cy,"),
    ("B14 mk_mul: the key's coefficient from the stripped coefficients", "        let k: I64 = pkey(w, cx * cy, s, sc, tm, ta, th);", "        let k: I64 = pkey(w, ca * cb, s, sc, tm, ta, th);"),
    ("B15 mk_mul: the stand-in never looked up", "        if k >= 0 && tm[9 * k + 8] >= 0 {\n            p = tm[9 * k + 8];", "        if false && k >= 0 && tm[9 * k + 8] >= 0 {\n            p = tm[9 * k + 8];"),
    ("B16 mk_shift: the stand-in never looked up", "        if k >= 0 && tm[9 * k + 8] >= 0 {\n            return tm[9 * k + 8];", "        if false && k >= 0 && tm[9 * k + 8] >= 0 {\n            return tm[9 * k + 8];"),
    ("B17 mk_shift: right shifts too", "    if op == 56 && rules_on(tm) && w <= 64 {", "    if op >= 56 && rules_on(tm) && w <= 64 {"),
    ("B18 mk_shift: wider than 64 bits too", "    if op == 56 && rules_on(tm) && w <= 64 {", "    if op == 56 && rules_on(tm) && w <= 128 {"),
    ("B19 mk_shift: with the rules off too", "    if op == 56 && rules_on(tm) && w <= 64 {", "    if op == 56 && w <= 64 {"),
    ("B20 mk_shift: a zero coefficient gives a", "        if (c & wmask(w)) == 0 {\n            cut(sc, s);\n            return mkc(w, 0, 0, sc, tm, ta, th);\n        }\n        sc.push(2 * fb + 1);", "        if (c & wmask(w)) == 0 {\n            cut(sc, s);\n            return a;\n        }\n        sc.push(2 * fb + 1);"),
    ("B21 mk_shift: zero-coefficient check removed", "        if (c & wmask(w)) == 0 {\n            cut(sc, s);\n            return mkc(w, 0, 0, sc, tm, ta, th);\n        }\n        sc.push(2 * fb + 1);", "        sc.push(2 * fb + 1);"),
    ("B22 shifts' keys not read as factors", "    if (op == 50 || op == 56) && k >= 0 && top(tm, k) == 83 {", "    if op == 50 && k >= 0 && top(tm, k) == 83 {"),
    ("B23 products' keys not read as factors", "    if (op == 50 || op == 56) && k >= 0 && top(tm, k) == 83 {", "    if op == 56 && k >= 0 && top(tm, k) == 83 {"),
    ("B24 the key's op not checked", "    if (op == 50 || op == 56) && k >= 0 && top(tm, k) == 83 {", "    if (op == 50 || op == 56) && k >= 0 {"),
    ("B25 a scaled term with a constant part read as scaled", "    if top(tm, t) == 80 && tval(tm, t) == 0 && tna(tm, t) == 1 {\n        c = tcf", "    if top(tm, t) == 80 && tna(tm, t) == 1 {\n        c = tcf"),
    ("B26 absorption returns the other side", "        if ob == dual && (targ(tm, ta, b, 0) == a || targ(tm, ta, b, 1) == a) {\n            return a;", "        if ob == dual && (targ(tm, ta, b, 0) == a || targ(tm, ta, b, 1) == a) {\n            return b;"),
    ("B27 absorption with the same operator", "        let dual: I64 = 83 - op;", "        let dual: I64 = op;"),
    ("B28 absorption: only the first argument of b", "        if ob == dual && (targ(tm, ta, b, 0) == a || targ(tm, ta, b, 1) == a) {", "        if ob == dual && targ(tm, ta, b, 0) == a {"),
    ("B29 absorption: only the second argument of a", "        if oa == dual && (targ(tm, ta, a, 0) == b || targ(tm, ta, a, 1) == b) {", "        if oa == dual && targ(tm, ta, a, 1) == b {"),
    ("B30 absorption: a's side never", "        if oa == dual && (targ(tm, ta, a, 0) == b || targ(tm, ta, a, 1) == b) {\n            return b;", "        if false && oa == dual && (targ(tm, ta, a, 0) == b || targ(tm, ta, a, 1) == b) {\n            return b;"),
    ("B31 absorption: b's side never", "        if ob == dual && (targ(tm, ta, b, 0) == a || targ(tm, ta, b, 1) == a) {\n            return a;", "        if false && ob == dual && (targ(tm, ta, b, 0) == a || targ(tm, ta, b, 1) == a) {\n            return a;"),
    ("B32 pfac: -s for ~s", "        let k: I64 = lin_push(t, 1, sc, tm, ta);\n        let n: I64 = lin_norm(s, w, sc);", "        let k: I64 = lin_push(targ(tm, ta, t, 0), 0 - 1, sc, tm, ta);\n        let n: I64 = lin_norm(s, w, sc);"),
    ("B33 pfac: wider than 64 bits too", "    if top(tm, t) == 40 && top(tm, targ(tm, ta, t, 0)) == 80 && twd(tm, t) <= 64 {", "    if top(tm, t) == 40 && top(tm, targ(tm, ta, t, 0)) == 80 && twd(tm, t) <= 128 {"),
    ("B34 pfac: ~t of any t", "    if top(tm, t) == 40 && top(tm, targ(tm, ta, t, 0)) == 80 && twd(tm, t) <= 64 {", "    if top(tm, t) == 40 && twd(tm, t) <= 64 {"),
    ("B35 pfac never", "    if top(tm, t) == 40 && top(tm, targ(tm, ta, t, 0)) == 80 && twd(tm, t) <= 64 {", "    if false && top(tm, t) == 40 && top(tm, targ(tm, ta, t, 0)) == 80 && twd(tm, t) <= 64 {"),
    ("B36 mk_mul: no stand-in for x", "        let fx: I64 = pfac(x, sc, tm, ta, th);", "        let fx: I64 = x;"),
    ("B37 mk_mul: no stand-in for y", "        let fy: I64 = pfac(y, sc, tm, ta, th);", "        let fy: I64 = y;"),
    ("B38 mk_shift: no stand-in for a", "        let fa: I64 = pfac(a, sc, tm, ta, th);", "        let fa: I64 = a;"),
    ("B39 mk_shift: no stand-in for b", "        let fb: I64 = pfac(b, sc, tm, ta, th);", "        let fb: I64 = b;"),
    ("B40 mk_shift: the stand-in made but the written b entered", "        sc.push(2 * fb + 1);", "        sc.push(2 * b + 1);"),
]

pristine = open(SRC, "rb").read()
text = pristine.decode()


def run_tests():
    cmd = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=12G", "-p", "MemorySwapMax=0",
           "-p", "OOMPolicy=continue", "taskset", "-c", "31", "nice", "-n", "19",
           "cargo", "test", "-j1", "--test", "bvblast", "--", "--test-threads=1"]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=3600)
    out = r.stdout + r.stderr
    failed = sorted(set(re.findall(r"^test (\S+) \.\.\. FAILED", out, re.M)))
    ok = re.search(r"test result: ok\. (\d+) passed", out)
    return failed, ok is not None, time.time() - t0, out


with open(OUT, "a") as fo:
    fo.write(f"# {time.strftime('%Y-%m-%d %H:%M')} breaks of the product keys\n")
    todo = [("head", None, None)] + BREAKS
    for name, old, new in todo:
        if ONLY and name.split()[0] not in ONLY:
            continue
        if name == "head":
            mutated = subprocess.run(["git", "show", "234ce4a:solver/bvblast.ysu"], cwd=REPO,
                                     capture_output=True, check=True).stdout
        else:
            assert text.count(old) == 1, f"{name}: the text to replace occurs {text.count(old)} times"
            mutated = text.replace(old, new).encode()
        try:
            open(SRC, "wb").write(mutated)
            failed, ok, dt, out = run_tests()
        finally:
            open(SRC, "wb").write(pristine)
            assert open(SRC, "rb").read() == pristine, "restore failed"
        built = "did not build" not in out
        line = f"{name}: {'PASSES ALL' if ok else 'fails ' + ' '.join(failed) if failed else 'ERROR'}" \
               f"{'' if built else ' (Y refuses to build it)'} [{dt:.0f}s]"
        print(line, flush=True)
        fo.write(line + "\n")
        fo.flush()
