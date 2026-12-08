"""Deliberate breaks of the watch order in solver/cdcl.ysu, one at a time.

    python3 -I watch_breaks.py REPO OUT_TXT [NAME...]

Each break replaces pieces of text (each must occur exactly once) in the repo's
solver/cdcl.ysu, runs every test of tests/cdcl.rs (cargo test -j8, four test
threads, its own systemd scope, CPUs 0-11, nice 19, killed after 300 s: a
run of all of them takes about 30 s, so a kill means a break made cdcl hang),
records which tests fail, and puts the file back byte for byte (checked).
"head" runs the tests with the cdcl.ysu of commit a3c7922 (watches at the front)
as a control.
"""
import os, re, subprocess, sys, time

REPO, OUT = sys.argv[1], sys.argv[2]
ONLY = set(sys.argv[3:])
SRC = os.path.join(REPO, "solver/cdcl.ysu")
A0 = ("    let t0: I64 = head[hn + l0] as I64;\n    if t0 >= 0 {\n        nxt[t0] = (2 * c) as I32;\n    } else {\n"
      "        head[l0] = (2 * c) as I32;\n    }\n    head[hn + l0] = (2 * c) as I32;\n")
A1 = ("    let t1: I64 = head[hn + l1] as I64;\n    if t1 >= 0 {\n        nxt[t1] = (2 * c + 1) as I32;\n    } else {\n"
      "        head[l1] = (2 * c + 1) as I32;\n    }\n    head[hn + l1] = (2 * c + 1) as I32;\n")
# at the front, the tail kept right (set when the list was empty)
A0F = ("    nxt[2 * c] = head[l0];\n    if head[l0] < 0 {\n        head[hn + l0] = (2 * c) as I32;\n    }\n"
       "    head[l0] = (2 * c) as I32;\n")
A1F = ("    nxt[2 * c + 1] = head[l1];\n    if head[l1] < 0 {\n        head[hn + l1] = (2 * c + 1) as I32;\n    }\n"
       "    head[l1] = (2 * c + 1) as I32;\n")
MV = ("                        nxt[s] = 0 - 1;\n                        let tx: I64 = head[hn + x] as I64;\n"
      "                        if tx >= 0 {\n                            nxt[tx] = s as I32;\n                        } else {\n"
      "                            head[x] = s as I32;\n                        }\n                        head[hn + x] = s as I32;\n")
MVF = ("                        nxt[s] = head[x];\n                        if head[x] < 0 {\n"
       "                            head[hn + x] = s as I32;\n                        }\n                        head[x] = s as I32;\n")
MVT = ("                        if nx < 0 {\n                            head[hn + fl] = prev as I32;\n                        }\n"
       "                        // the watch moves to the end of x's list\n")
DT = ("                if nx < 0 {\n                    head[hn + fl] = prev as I32;\n                }\n                s = nx;\n")
BREAKS = [
    ("W1 new clauses at the front (tails kept right)", [(A0, A0F), (A1, A1F)]),
    ("W2 moved watches to the front (tails kept right)", [(MV, MVF)]),
    ("W3 both at the front (the old order, tails kept)", [(A0, A0F), (A1, A1F), (MV, MVF)]),
    ("W4 a moved watch's list keeps a stale last slot", [(MVT, "                        // the watch moves to the end of x's list\n")]),
    ("W5 an unlinked deleted slot stays the last slot", [(DT, "                s = nx;\n")]),
    ("W6 a moved watch keeps its old next slot", [("                        nxt[s] = 0 - 1;\n                        let tx", "                        let tx")]),
    ("W7 a new clause's first watch: no last slot kept", [("    head[hn + l0] = (2 * c) as I32;\n", "")]),
    ("W8 a moved watch appended after the old list's last", [("                        let tx: I64 = head[hn + x] as I64;\n", "                        let tx: I64 = head[hn + fl] as I64;\n")]),
    ("W9 the unlinked slot's next made the last", [(DT, "                if nx < 0 {\n                    head[hn + fl] = nx as I32;\n                }\n                s = nx;\n")]),
    ("W10 the second half of head never made", [("    // the second half of head: each list's last slot\n    i = 0;\n    @invariant(i >= 0)\n    while i < nl {\n        head.push(0 - 1);\n        i = i + 1;\n    }\n", "")]),
]

pristine = open(SRC, "rb").read()
text = pristine.decode()


def run_tests(tag):
    unit = f"wbrk-{os.getpid()}-{tag}"
    cmd = ["systemd-run", "--user", "--scope", "-q", f"--unit={unit}", "-p", "MemoryMax=16G", "-p", "MemorySwapMax=0",
           "-p", "OOMPolicy=continue", "taskset", "-c", "0-11", "nice", "-n", "19",
           "cargo", "test", "-j8", "--test", "cdcl", "--", "--test-threads=4"]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=300)
        out = r.stdout + r.stderr
    except subprocess.TimeoutExpired as e:
        subprocess.run(["systemctl", "--user", "kill", "-s", "KILL", f"{unit}.scope"], capture_output=True)
        out = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        out += "\nHANGS: KILLED AFTER 300 s"
    failed = sorted(set(re.findall(r"^test (\S+) \.\.\. FAILED", out, re.M)))
    ok = re.search(r"test result: ok\. (\d+) passed", out)
    why = re.findall(r"(median \d+ conflicts[^\n]*|HANGS: KILLED AFTER 300 s)", out)
    return failed, ok is not None, time.time() - t0, out, why


with open(OUT, "a") as fo:
    fo.write(f"# {time.strftime('%Y-%m-%d %H:%M')} breaks of the watch order\n")
    for k, (name, reps) in enumerate([("head", None)] + BREAKS):
        if ONLY and name.split()[0] not in ONLY:
            continue
        if reps is None:
            mutated = subprocess.run(["git", "show", "a3c7922:solver/cdcl.ysu"], cwd=REPO,
                                     capture_output=True, check=True).stdout
        else:
            s = text
            for o, n in reps:
                assert s.count(o) == 1, f"{name}: the text to replace occurs {s.count(o)} times"
                s = s.replace(o, n)
            mutated = s.encode()
        try:
            open(SRC, "wb").write(mutated)
            failed, ok, dt, out, why = run_tests(k)
        finally:
            open(SRC, "wb").write(pristine)
            os.utime(SRC)
            assert open(SRC, "rb").read() == pristine, "restore failed"
        built = "did not build" not in out
        line = f"{name}: {'PASSES ALL' if ok else 'fails ' + ' '.join(failed) if failed else 'ERROR'}" \
               f"{'' if built else ' (Y refuses to build it)'}{' (' + '; '.join(why[:2]) + ')' if why else ''} [{dt:.0f}s]"
        print(line, flush=True)
        fo.write(line + "\n")
        fo.flush()
