#!/usr/bin/env python3
"""devices.py Y PROFILE OUT_DIR ROUNDS: the prover's own time on the CPU (one
thread, all threads), the GPU and both, for a few large proofs.

Each (statement, device) pair runs once per round; the order of the pairs is
shuffled in every round (seeded), so slow drift falls on all of them. Each run
is a fresh compile in its own folder with the pinned profile, under a memory
cap. The prover prints its own time (from the first evaluation to the last
piece, the GPU's start included); the certificate's SHA-256 is kept so that
runs can be compared byte for byte. Rows go to OUT_DIR/devices.csv.
"""
import csv
import hashlib
import os
import random
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = [
    # name, program, statement, extra flags
    ("heart_widest", "../problems/literature/heart.ysu", "heart", ["--prove-split=widest"]),
    ("delta_lower_widest", "../problems/fpbench/fptaylor_extra_delta.ysu", "lower", ["--prove-split=widest"]),
    ("caprasse_best", "../problems/literature/caprasse.ysu", "caprasse", []),
    ("camel6_best", "../problems/literature/camel6.ysu", "camel6", []),
]
DEVICES = {
    "cpu_1_thread": ["--prove-on=cpu", "--prove-threads=1"],
    "cpu": ["--prove-on=cpu"],
    "gpu": ["--prove-on=gpu"],
    "both": ["--prove-on=both"],
    "default": [],
}


def main():
    y, profile, out, rounds = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    os.makedirs(out, exist_ok=True)
    cap = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=24G", "-p", "MemorySwapMax=0",
           "-p", "OOMPolicy=continue", "nice"]
    rng = random.Random(20261213)
    rows = []
    for r in range(rounds):
        pairs = [(c, d) for c in CASES for d in DEVICES]
        rng.shuffle(pairs)
        for (name, prog, stmt, flags), dev in pairs:
            d = os.path.join(out, "work", f"{name}_{dev}_r{r}")
            os.makedirs(d)
            stem = os.path.basename(prog)[:-4]
            shutil.copy(os.path.join(HERE, prog), os.path.join(d, stem + ".ysu"))
            shutil.copy(profile, os.path.join(d, ".ysu_hw_profile"))
            t = time.monotonic()
            p = subprocess.run(cap + [y, stem + ".ysu", "--emit-guarantees", "--prove-boxes=20000000"]
                               + flags + DEVICES[dev], cwd=d, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
            wall = time.monotonic() - t
            m = re.search(rf"prove {stmt}: proved: (\d+) pieces evaluated, (\d+) leaves, depth (\d+), "
                          rf"([\d.]+) s \(on the CPU: (\d+), on the GPU: (\d+)\)", p.stdout)
            cert = os.path.join(d, f"{stem}.{stmt}.ycert")
            sha = ""
            if m and os.path.exists(cert):
                h = hashlib.sha256()
                with open(cert, "rb") as f:
                    for block in iter(lambda: f.read(1 << 20), b""):
                        h.update(block)
                sha = h.hexdigest()[:16]
                os.remove(cert)  # large; its hash is kept
            row = {"round": r, "case": name, "device": dev, "exit": p.returncode,
                   "pieces": m[1] if m else "", "prover_s": m[4] if m else "",
                   "on_cpu": m[5] if m else "", "on_gpu": m[6] if m else "",
                   "wall_s": f"{wall:.3f}", "cert_sha256_16": sha}
            rows.append(row)
            print(row, flush=True)
    with open(os.path.join(out, "devices.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
