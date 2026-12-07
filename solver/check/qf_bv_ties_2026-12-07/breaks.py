"""Deliberate breaks of the decision heap's tie rule in solver/cdcl.ysu, one at a time.

    python3 -I breaks.py REPO OUT_TXT [NAME...]

Each break replaces one piece of text (which must occur exactly once) in the
repo's solver/cdcl.ysu, runs every test of tests/cdcl.rs (cargo test -j2,
two test threads, its own systemd scope, CPUs 16-19, nice 19), records which
tests fail, and puts the file back byte for byte (checked). "head" runs the
tests with the cdcl.ysu of commit ca0bd80 (before the tie rule) as a control.
"""
import os, re, subprocess, sys, time

REPO, OUT = sys.argv[1], sys.argv[2]
ONLY = set(sys.argv[3:])
SRC = os.path.join(REPO, "solver/cdcl.ysu")
UP = "        if act[pv] > act[v] || (act[pv] == act[v] && pv < v) {"
CH = "            if act[ca] > act[cb] || (act[ca] == act[cb] && ca < cb) {"
ST = "        if act[cv] < act[v] || (act[cv] == act[v] && cv > v) {"
BREAKS = [
    ("T1 sift up: an equal parent stays (the old rule)", UP, "        if act[pv] >= act[v] {"),
    ("T2 sift up: past an equal parent always", UP, "        if act[pv] > act[v] {"),
    ("T3 sift up: tie reversed", UP, "        if act[pv] > act[v] || (act[pv] == act[v] && pv > v) {"),
    ("T4 sift down: the right child only if higher (the old rule)", CH, "            if act[ca] > act[cb] {"),
    ("T5 sift down: the right child on any tie", CH, "            if act[ca] >= act[cb] {"),
    ("T6 sift down: child tie reversed", CH, "            if act[ca] > act[cb] || (act[ca] == act[cb] && ca > cb) {"),
    ("T7 sift down: stop at an equal child (the old rule)", ST, "        if act[cv] <= act[v] {"),
    ("T8 sift down: past an equal child always", ST, "        if act[cv] < act[v] {"),
    ("T9 sift down: stop tie reversed", ST, "        if act[cv] < act[v] || (act[cv] == act[v] && cv < v) {"),
    ("T10 all three ties reversed", None, [(UP, "        if act[pv] > act[v] || (act[pv] == act[v] && pv > v) {"),
                                            (CH, "            if act[ca] > act[cb] || (act[ca] == act[cb] && ca > cb) {"),
                                            (ST, "        if act[cv] < act[v] || (act[cv] == act[v] && cv < v) {")]),
]

pristine = open(SRC, "rb").read()
text = pristine.decode()


def run_tests():
    cmd = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=16G", "-p", "MemorySwapMax=0",
           "-p", "OOMPolicy=continue", "taskset", "-c", "16-19", "nice", "-n", "19",
           "cargo", "test", "-j2", "--test", "cdcl", "--", "--test-threads=2"]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=7200)
    out = r.stdout + r.stderr
    failed = sorted(set(re.findall(r"^test (\S+) \.\.\. FAILED", out, re.M)))
    ok = re.search(r"test result: ok\. (\d+) passed", out)
    why = re.findall(r"(median \d+ conflicts[^\n]*|\d+ conflicts in all[^\n]*)", out)
    return failed, ok is not None, time.time() - t0, out, why


with open(OUT, "a") as fo:
    fo.write(f"# {time.strftime('%Y-%m-%d %H:%M')} breaks of the decision heap's tie rule\n")
    for name, old, new in [("head", None, None)] + BREAKS:
        if ONLY and name.split()[0] not in ONLY:
            continue
        if name == "head":
            mutated = subprocess.run(["git", "show", "ca0bd80:solver/cdcl.ysu"], cwd=REPO,
                                     capture_output=True, check=True).stdout
        else:
            s = text
            for o, n in ([(old, new)] if old is not None else new):
                assert s.count(o) == 1, f"{name}: the text to replace occurs {s.count(o)} times"
                s = s.replace(o, n)
            mutated = s.encode()
        try:
            open(SRC, "wb").write(mutated)
            failed, ok, dt, out, why = run_tests()
        finally:
            open(SRC, "wb").write(pristine)
            assert open(SRC, "rb").read() == pristine, "restore failed"
        built = "did not build" not in out
        line = f"{name}: {'PASSES ALL' if ok else 'fails ' + ' '.join(failed) if failed else 'ERROR'}" \
               f"{'' if built else ' (Y refuses to build it)'}{' (' + why[0] + ')' if why else ''} [{dt:.0f}s]"
        print(line, flush=True)
        fo.write(line + "\n")
        fo.flush()
