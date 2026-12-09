"""Both builds on each CNF: same stdout and same proof bytes? (correctness, not timing)"""
import hashlib, os, subprocess, sys, concurrent.futures as cf
cnfdir, a_bin, b_bin, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
files = sorted(os.listdir(cnfdir))
def one(job):
    f, tag, binary = job
    proof = os.path.join(out, f"{f}.{tag}.lrat")
    cmd = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=6G", "-p", "MemorySwapMax=0",
           "-p", "OOMPolicy=continue", "nice", "-n", "10", "timeout", "300", binary, os.path.join(cnfdir, f), proof]
    p = subprocess.run(cmd, capture_output=True, text=True)
    h = hashlib.sha256(open(proof, "rb").read()).hexdigest() if os.path.exists(proof) else "-"
    os.remove(proof) if os.path.exists(proof) else None
    return f, tag, p.returncode, p.stdout, h
jobs = [(f, t, b) for f in files for t, b in (("a", a_bin), ("b", b_bin))]
res = {}
with cf.ThreadPoolExecutor(4) as ex:
    for f, tag, rc, so, h in ex.map(one, jobs):
        res[(f, tag)] = (rc, so, h)
allsame = True
for f in files:
    a, b = res[(f, "a")], res[(f, "b")]
    same = a == b
    allsame &= same
    ans = next((l for l in a[1].split("\n") if l.startswith("s ")), f"exit {a[0]}")
    confl = next((l.split()[2] for l in a[1].split("\n") if l.startswith("c conflicts ")), "")
    print(f"{'same' if same else 'DIFF'} {ans:18s} {confl:>9s} {a[2][:12]} {f}")
print("all same:", allsame)
