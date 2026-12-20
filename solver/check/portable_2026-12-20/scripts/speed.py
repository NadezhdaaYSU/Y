#!/usr/bin/env python3
"""The upload's programs against this machine's own build, on the same files.

    speed.py NATIVE_BIN UPLOAD_BIN BENCH LIST OUT.csv ROUNDS LIMIT

For each LIST file (tab-separated: path, answer, ...) and each build, in an order shuffled every
round: bvblast makes the CNF, then cdcl (setting 0, one copy, no portfolio) solves it, its proof
sent to /dev/null as the competition's command does; both are timed. cdcl's search does not
depend on the build, so its conflict count must be the same for both, which the analysis checks.
Each run is held to LIMIT seconds.
"""
import csv
import os
import random
import re
import subprocess
import sys
import tempfile
import time


def timed(cmd, limit):
    t = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=limit)
        return time.perf_counter() - t, p.returncode, p.stdout
    except subprocess.TimeoutExpired:
        return time.perf_counter() - t, "timeout", ""


def main():
    native, upload, bench, lst, out_csv, rounds, limit = sys.argv[1:8]
    rounds, limit = int(rounds), float(limit)
    builds = {"native": native, "upload": upload}
    files = [l.rstrip("\n").split("\t") for l in open(lst) if l.strip()]
    rng = random.Random(20261220)
    work = tempfile.mkdtemp(prefix="ntfh_speed_")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "file", "build", "expected", "blast_s", "cdcl_s", "cdcl_exit", "conflicts"])
        for rnd in range(1, rounds + 1):
            order = [(fi, b) for fi in range(len(files)) for b in builds]
            rng.shuffle(order)
            for fi, b in order:
                rel, expected = files[fi][0], files[fi][1]
                cnf = os.path.join(work, f"{b}.cnf")
                bt, brc, _ = timed([os.path.join(builds[b], "bvblast"), os.path.join(bench, rel), cnf,
                                    os.path.join(work, f"{b}.map")], limit)
                ct, crc, out = timed([os.path.join(builds[b], "cdcl"), cnf, "/dev/null", "0"], limit)
                m = re.search(r"c conflicts (\d+)", out)
                w.writerow([rnd, rel, b, expected, f"{bt:.3f}", f"{ct:.3f}", crc, m.group(1) if m else ""])
                f.flush()
    for name in os.listdir(work):
        os.remove(os.path.join(work, name))
    os.rmdir(work)


if __name__ == "__main__":
    main()
