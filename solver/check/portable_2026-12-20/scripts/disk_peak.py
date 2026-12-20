#!/usr/bin/env python3
"""How much the portfolio writes into its temporary folder while it runs.

    disk_peak.py BIN BENCH LIST OUT.csv LIMIT

Runs BIN/portfolio.sh on each LIST file (tab-separated: path, answer, ...) with a fresh folder,
sums the sizes of the files in it every 0.2 s, and records the largest sum, the answer and the
time. In SMT-COMP that folder is in RAM and counted in the memory limit. NTFH_PROOFS from the
environment is passed on and recorded in each row (on when unset).
"""
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import time


def folder_bytes(d):
    total = 0
    try:
        for e in os.scandir(d):
            try:
                total += e.stat(follow_symlinks=False).st_size
            except FileNotFoundError:
                pass
    except FileNotFoundError:
        pass
    return total


def main():
    bin_dir, bench, lst, out_csv, limit = sys.argv[1:6]
    limit = float(limit)
    rows = [l.rstrip("\n").split("\t") for l in open(lst) if l.strip()]
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        proofs = os.environ.get("NTFH_PROOFS") or "on"
        w.writerow(["file", "expected", "answer", "exit", "seconds", "peak_bytes", "end_bytes", "proofs"])
        for rel, expected, *_ in rows:
            wd = tempfile.mkdtemp(prefix="ntfh_disk_")
            env = dict(os.environ, NTFH_BIN=bin_dir)
            t0 = time.time()
            p = subprocess.Popen([os.path.join(bin_dir, "portfolio.sh"), os.path.join(bench, rel), wd],
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
                                 start_new_session=True, text=True)
            peak = 0
            while p.poll() is None:
                peak = max(peak, folder_bytes(wd))
                if time.time() - t0 > limit:
                    os.killpg(p.pid, 9)
                    break
                time.sleep(0.2)
            out = p.communicate()[0].strip()
            secs = time.time() - t0
            end = folder_bytes(wd)
            peak = max(peak, end)
            subprocess.run(["pkill", "-9", "-f", wd], stderr=subprocess.DEVNULL)
            shutil.rmtree(wd, ignore_errors=True)
            w.writerow([rel, expected, out, p.returncode, f"{secs:.1f}", peak, end, proofs])
            f.flush()
            print(rel[-50:], expected, out, f"{secs:.1f}s", f"peak {peak / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
