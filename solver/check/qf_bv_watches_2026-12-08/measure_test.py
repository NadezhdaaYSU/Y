"""The conflict counts of the watch-order test's 16 problems, with this tree's cdcl.ysu and with
a3c7922's: the test's limit is set to 0 for the run so that it fails and prints them; both files
are put back byte for byte (checked) with a fresh mtime. LIMIT is the test's limit line as it was
when this ran (13,000; the test now says 16,000): change both numbers to run it again.
    python3 -I measure_test.py REPO OUT_TXT"""
import os, re, subprocess, sys, time

REPO, OUT = sys.argv[1], sys.argv[2]
TEST = os.path.join(REPO, "tests/cdcl.rs")
SRC = os.path.join(REPO, "solver/cdcl.ysu")
test0, src0 = open(TEST, "rb").read(), open(SRC, "rb").read()
LIMIT = 'assert!(median <= 13_000, "median {median} conflicts, more than 13,000: {counts:?}");'
assert test0.decode().count(LIMIT) == 1
old = subprocess.run(["git", "show", "a3c7922:solver/cdcl.ysu"], cwd=REPO, capture_output=True, check=True).stdout


def run(tag):
    cmd = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=16G", "-p", "MemorySwapMax=0",
           "-p", "OOMPolicy=continue", "nice", "-n", "19", "cargo", "test", "-j8", "--test", "cdcl",
           "propagation_visits_the_oldest_watches_first", "--", "--test-threads=1"]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=3600)
    out = r.stdout + r.stderr
    m = re.search(r"median (\d+) conflicts, more than 0: \[([\d, ]+)\]", out)
    return (f"{tag}: [{m.group(2)}] median {m.group(1)} ({time.time() - t0:.0f} s)" if m
            else f"{tag}: NO COUNTS\n{out[-3000:]}")


lines = [f"# {time.strftime('%Y-%m-%d %H:%M')} the test's 16 conflict counts"]
try:
    open(TEST, "wb").write(test0.replace(LIMIT.encode(), LIMIT.replace("13_000", "0").replace("13,000", "0").encode()))
    lines.append(run("this_commit"))
    print(lines[-1], flush=True)
    open(SRC, "wb").write(old)
    lines.append(run("a3c7922"))
    print(lines[-1], flush=True)
finally:
    open(TEST, "wb").write(test0)
    open(SRC, "wb").write(src0)
    os.utime(TEST)
    os.utime(SRC)
    assert open(TEST, "rb").read() == test0 and open(SRC, "rb").read() == src0, "restore failed"
open(OUT, "w").write("\n".join(lines) + "\n")
print("restored")
