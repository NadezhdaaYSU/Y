"""Conflicts CaDiCaL ("near cdcl" + extra flags) needs on a few CNFs.
    python3 -I probe.py CADICAL OUT_CSV LIMIT_S CNF... -- VARIANT=flags,flags ...
3 runs at a time on CPUs 4-7, 8-11, 12-15, each in a 6 GB scope, nice 10."""
import csv, os, queue, re, subprocess, sys, threading, time
CAD, OUT, LIMIT = sys.argv[1], sys.argv[2], float(sys.argv[3])
k = sys.argv.index("--")
cnfs = sys.argv[4:k]
variants = {a.split("=", 1)[0]: [f for f in a.split("=", 1)[1].split(",") if f] for a in sys.argv[k + 1:]}
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../qf_bv_gap_2026-12-06/engine.py")).read()
NEAR = re.findall(r'"(--[^"]+)"', re.search(r"NEAR = \[(.*?)\]", src, re.S).group(1))
q = queue.Queue()
for c in cnfs:
    for v in variants:
        q.put((c, v))
lock = threading.Lock()
fh = open(OUT, "w", newline="")
w = csv.writer(fh)
w.writerow(["cnf", "variant", "answer", "seconds", "conflicts", "decisions", "propagations"])
seq = [0]

def worker(cpus):
    while True:
        try:
            c, v = q.get_nowait()
        except queue.Empty:
            return
        with lock:
            seq[0] += 1
            unit = f"probe-{os.getpid()}-{seq[0]}"
        flags = [f for f in NEAR if f.split("=")[0] not in {x.split("=")[0] for x in variants[v]}] + variants[v]
        cmd = ["systemd-run", "--user", "--scope", "-q", f"--unit={unit}", "-p", "MemoryMax=6G", "-p", "MemorySwapMax=0",
               "-p", "OOMPolicy=continue", "taskset", "-c", cpus, "nice", "-n", "10", CAD, "-n"] + flags + [c]
        t0 = time.perf_counter()
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=LIMIT)
            out, rc = r.stdout, r.returncode
        except subprocess.TimeoutExpired:
            subprocess.run(["systemctl", "--user", "kill", "-s", "KILL", f"{unit}.scope"], stderr=subprocess.DEVNULL)
            out, rc = "", -1
        dt = time.perf_counter() - t0
        num = lambda pat: (re.search(pat, out, re.M) or [None, ""])[1]
        ans = {10: "sat", 20: "unsat"}.get(rc, "timeout" if rc == -1 else f"exit {rc}")
        row = [os.path.basename(c).replace(".smt2.cnf", ""), v, ans, f"{dt:.2f}", num(r"^c conflicts:\s+(\d+)"),
               num(r"^c decisions:\s+(\d+)"), num(r"^c propagations:\s+(\d+)")]
        with lock:
            w.writerow(row); fh.flush(); print(*row, flush=True)

ts = [threading.Thread(target=worker, args=(c,)) for c in ("4-7", "8-11", "12-15")]
for t in ts: t.start()
for t in ts: t.join()
