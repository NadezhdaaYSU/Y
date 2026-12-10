"""Do two cdcl builds make the same search? For each CNF in CNFDIR and each setting (none, 0, 1),
run both builds (16 at a time, one core each, 6 GB, TIMEOUT s) and compare what they print and the
bytes of their proofs.

    python3 -I same_cfg.py OLD_CDCL NEW_CDCL CNFDIR OUT.csv [TIMEOUT]
"""
import csv, hashlib, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
old, new, cnfdir, out = sys.argv[1:5]
T = sys.argv[5] if len(sys.argv) > 5 else "300"
files = sorted(f for f in os.listdir(cnfdir) if f.endswith(".cnf"))
jobs = [(f, s, b) for f in files for s in ("none", "0", "1") for b in ("old", "new")]
tmp = tempfile.mkdtemp(dir=".")


def run(i_job):
    i, (f, s, b) = i_job
    proof = os.path.join(tmp, f"p{i}.lrat")
    exe = old if b == "old" else new
    cmd = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=6G", "-p", "MemorySwapMax=0",
           "-p", "OOMPolicy=continue", "taskset", "-c", str(i % 16), "nice", "-n", "10", "timeout", T,
           exe, os.path.join(cnfdir, f), proof] + ([] if s == "none" else [s])
    p = subprocess.run(cmd, capture_output=True)
    h = hashlib.sha256(open(proof, "rb").read()).hexdigest() if os.path.exists(proof) else ""
    if os.path.exists(proof):
        os.remove(proof)
    confl = ""
    for line in p.stdout.decode(errors="replace").split("\n"):
        if line.startswith("c conflicts "):
            confl = line.split()[2]
    return (f, s, b), dict(code=p.returncode, out=hashlib.sha256(p.stdout).hexdigest(), proof=h, conflicts=confl)


with ThreadPoolExecutor(16) as ex:
    res = dict(ex.map(run, enumerate(jobs)))
os.rmdir(tmp)
rows = []
for f in files:
    for s in ("none", "0", "1"):
        o, n = res[(f, s, "old")], res[(f, s, "new")]
        same = "same" if (o["code"], o["out"], o["proof"]) == (n["code"], n["out"], n["proof"]) else "DIFFERENT"
        rows.append(dict(file=f, setting=s, old_exit=o["code"], new_exit=n["code"], old_conflicts=o["conflicts"],
                         new_conflicts=n["conflicts"], output_and_proof=same))
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(sum(r["output_and_proof"] == "same" for r in rows), "of", len(rows), "the same;",
      sum(r["new_exit"] == 124 for r in rows), "new out of time")
