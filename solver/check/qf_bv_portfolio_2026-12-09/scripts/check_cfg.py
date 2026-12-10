"""Check the settings build on the 24 CNFs of the index-check timing: with no setting and with 0
it must make the same search as 0cf0420 (the same answer and conflicts as t24.csv); with every
setting the answer must be the same, each model is checked by cdcl itself, and each proof of
UNSAT goes through lrat_check. 16 at a time, one core each, 6 GB, 300 s.

    python3 -I check_cfg.py CDCL LRAT_CHECK CNFDIR T24_CSV OUT.csv
"""
import csv, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
cdcl, lrat, cnfdir, t24, out = sys.argv[1:6]
ref = {}
for r in csv.DictReader(open(t24)):
    ref[r["file"]] = (r["answer"], r["conflicts"])
sets = ["none", "0", "1", "2", "3", "4"]
jobs = [(f, s) for f in sorted(ref) for s in sets]
tmp = tempfile.mkdtemp(dir=".")


def run(i_job):
    i, (f, s) = i_job
    proof = os.path.join(tmp, f"p{i}.lrat")
    cmd = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=6G", "-p", "MemorySwapMax=0",
           "-p", "OOMPolicy=continue", "taskset", "-c", str(i % 16), "nice", "-n", "10", "timeout", "300",
           cdcl, os.path.join(cnfdir, f), proof] + ([] if s == "none" else [s])
    p = subprocess.run(cmd, capture_output=True, text=True)
    ans, confl = f"exit{p.returncode}", ""
    for line in p.stdout.split("\n"):
        if line.startswith("s SATISFIABLE"): ans = "sat"
        elif line.startswith("s UNSATISFIABLE"): ans = "unsat"
        elif line.startswith("c conflicts "): confl = line.split()[2]
    chk = ""
    if ans == "unsat":
        c = subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=8G", "-p",
                            "MemorySwapMax=0", "-p", "OOMPolicy=continue", "nice", "-n", "10", "timeout",
                            "900", lrat, os.path.join(cnfdir, f), proof], capture_output=True, text=True)
        chk = "proof ok" if c.returncode == 0 else f"PROOF REFUSED {c.returncode}"
    if os.path.exists(proof):
        os.remove(proof)
    return dict(file=f, setting=s, answer=ans, conflicts=confl, check=chk)


with ThreadPoolExecutor(16) as ex:
    rows = list(ex.map(run, enumerate(jobs)))
os.rmdir(tmp)
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, ["file", "setting", "answer", "conflicts", "check"])
    w.writeheader(); w.writerows(rows)
same = all((r["answer"], r["conflicts"]) == ref[r["file"]] for r in rows if r["setting"] in ("none", "0"))
agree = all(r["answer"] == ref[r["file"]][0] for r in rows if r["answer"] in ("sat", "unsat"))
proofs = [r["check"] for r in rows if r["answer"] == "unsat"]
print("setting none and 0 make 0cf0420's search:", same)
print("every answer is the file's answer:", agree, "; answered", sum(r["answer"] in ("sat", "unsat") for r in rows),
      "of", len(rows))
print("proofs:", len(proofs), "all accepted:", all(x == "proof ok" for x in proofs))
for s in sets:
    print(" setting", s, "answered", sum(r["answer"] in ("sat", "unsat") for r in rows if r["setting"] == s),
          "conflicts in all", sum(int(r["conflicts"] or 0) for r in rows if r["setting"] == s))
