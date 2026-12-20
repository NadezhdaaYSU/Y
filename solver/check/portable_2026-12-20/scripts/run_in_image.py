#!/usr/bin/env python3
"""Run the NamingFeltTooHard upload on benchmark files, each in a fresh Docker container.

    run_in_image.py PKG BENCH LIST OUT.csv SLOTS IMAGE MODE

PKG    the unpacked upload (the folder holding bin/), mounted read-only at /solver
BENCH  the folder the LIST paths are relative to, mounted read-only at /bench
LIST   tab-separated lines: path, expected answer (sat, unsat or -), group, time limit in seconds
MODE   `command`: run bin/NamingFeltTooHard as the competition does (its answer is the first
       line of standard output); `direct`: run bvblast and then cdcl with no shell script (for
       images without bash 5.1), the answer from cdcl's exit code (10 sat, 20 unsat)

Each container: no network, no GPU device, the image's file system read-only with a RAM disk at
/tmp (counted in the memory limit, as the competition's writable layer is), 6 GB of memory and no
swap, 4 CPUs, user 65534 (nobody), no new privileges. A row's verdict: ok (the expected answer),
WRONG (sat or unsat, not the expected one), ERROR (a crash, a missing library, an exit code the
solver does not give, or anything on standard output but an answer), none (no answer within the
limit: unknown, or stopped by the limit).
"""
import csv
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

CRASH_WORDS = ("Illegal instruction", "Segmentation fault", "cannot open shared object",
               "GLIBC_", "not found", "Bus error", "core dumped", "Aborted", "No such file")


def docker_cmd(pkg, bench, image, cpus, mode, rel, limit):
    base = ["docker", "run", "--rm", "--network", "none", "--read-only",
            "--tmpfs", "/tmp:rw,exec,nosuid,size=6g", "--memory", "6g", "--memory-swap", "6g",
            "--cpuset-cpus", cpus, "--pids-limit", "4096", "--user", "65534:65534",
            "--security-opt", "no-new-privileges", "-e", "TMPDIR=/tmp",
            "-v", f"{pkg}:/solver:ro", "-v", f"{bench}:/bench:ro", image]
    if mode == "command":
        return base + ["timeout", "-k", "5", str(limit), "/solver/bin/NamingFeltTooHard", f"/bench/{rel}"]
    script = ('/solver/bin/bvblast "$1" /tmp/f.cnf /tmp/f.map > /dev/null; r=$?; '
              'if [ $r -ne 0 ]; then echo "bvblast exit $r" >&2; exit 0; fi; '
              '/solver/bin/cdcl /tmp/f.cnf /tmp/p.lrat 0 > /tmp/o.txt; r=$?; '
              'echo "cdcl exit $r" >&2; '
              'if [ $r -eq 10 ]; then echo sat; elif [ $r -eq 20 ]; then echo unsat; else echo unknown; fi')
    return base + ["timeout", "-k", "5", str(limit), "sh", "-c", script, "sh", f"/bench/{rel}"]


def run_one(args):
    pkg, bench, image, mode, cpus, (rel, expected, group, limit) = args
    t0 = time.time()
    p = subprocess.run(docker_cmd(pkg, bench, image, cpus, mode, rel, limit),
                       capture_output=True, text=True, errors="replace")
    wall = time.time() - t0
    out = p.stdout.strip().splitlines()
    answer = out[0].strip() if out else ""
    err = p.stderr.strip().replace("\n", " | ")
    if any(w in p.stderr for w in CRASH_WORDS) or len(out) > 1 or answer not in ("", "sat", "unsat", "unknown"):
        verdict = "ERROR"
    elif p.returncode not in (0, 124, 137):
        verdict = "ERROR"
    elif answer in ("sat", "unsat"):
        verdict = "ok" if expected in ("-", answer) else "WRONG"
    else:
        verdict = "none"
    return [rel, group, expected, answer, p.returncode, f"{wall:.2f}", verdict, err[-300:]]


def main():
    pkg, bench, lst, out_csv, slots, image, mode = sys.argv[1:8]
    slots = int(slots)
    rows = [l.rstrip("\n").split("\t") for l in open(lst) if l.strip()]
    cpusets = [f"{4 * i}-{4 * i + 3}" for i in range(slots)]
    jobs = []
    for i, r in enumerate(rows):
        jobs.append((pkg, bench, image, mode, cpusets[i % slots], (r[0], r[1], r[2], int(r[3]))))
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "group", "expected", "answer", "exit", "wall_s", "verdict", "stderr"])
        with ThreadPoolExecutor(max_workers=slots) as ex:
            # one job per slot at a time: job i runs on cpuset i % slots
            for k in range(0, len(jobs), slots):
                for res in ex.map(run_one, jobs[k:k + slots]):
                    w.writerow(res)
                    f.flush()
    counts = {}
    for r in csv.reader(open(out_csv)):
        if r[0] == "file":
            continue
        counts[(r[1], r[6])] = counts.get((r[1], r[6]), 0) + 1
    for k in sorted(counts):
        print(f"{k[0]:>8} {k[1]:>6} {counts[k]}")


if __name__ == "__main__":
    main()
