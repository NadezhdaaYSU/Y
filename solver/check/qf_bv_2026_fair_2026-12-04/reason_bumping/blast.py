"""bvblast every file of a list into OUTD/NNN.cnf.

    python3 -I blast.py OURSDIR LIBDIR LIST OUTD CPUS

LIST lines: NNN KIND PATH (hard200.txt).
"""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
OD, LIB, LIST, OUTD = sys.argv[1:5]
CPUS = sys.argv[5].split(",")
items = [l.split() for l in open(LIST) if l.strip()]
def one(i_item):
    i, (k, t, rel) = i_item
    out = os.path.join(OUTD, f"{k}.cnf")
    if os.path.exists(out):
        return k, "exists"
    cpu = CPUS[i % len(CPUS)]
    r = subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=6G", "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue",
                        "taskset", "-c", cpu, "nice", "-n", "10", "timeout", "-s", "KILL", "120", os.path.join(OD, "bvblast"), os.path.join(LIB, rel), out + ".part"],
                       capture_output=True)
    if r.returncode == 0:
        os.rename(out + ".part", out)
        return k, "ok"
    if os.path.exists(out + ".part"):
        os.remove(out + ".part")
    return k, f"exit {r.returncode}"
with ThreadPoolExecutor(len(CPUS)) as ex:
    for k, st in ex.map(one, enumerate(items)):
        if st != "ok": print(k, st, flush=True)
print("done")
