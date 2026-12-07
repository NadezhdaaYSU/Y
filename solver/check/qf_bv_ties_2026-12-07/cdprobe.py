"""Conflicts of cdcl builds: python3 -I cdprobe.py OUT_CSV LIMIT_S BIN... -- CNF...
3 runs at a time on CPUs 4-7, 8-11, 12-15, each in a 6 GB scope, nice 10; proof to /dev/null."""
import csv, os, queue, re, subprocess, sys, threading, time
OUT, LIMIT = sys.argv[1], float(sys.argv[2])
k = sys.argv.index("--")
bins, cnfs = sys.argv[3:k], sys.argv[k + 1:]
q = queue.Queue()
for c in cnfs:
    for b in bins:
        q.put((c, b))
lock = threading.Lock(); seq = [0]
fh = open(OUT, "w", newline=""); w = csv.writer(fh)
w.writerow(["cnf", "build", "answer", "seconds", "conflicts", "propagations"])

def worker(cpus):
    while True:
        try:
            c, b = q.get_nowait()
        except queue.Empty:
            return
        with lock:
            seq[0] += 1; unit = f"cdprobe-{os.getpid()}-{seq[0]}"
        cmd = ["systemd-run", "--user", "--scope", "-q", f"--unit={unit}", "-p", "MemoryMax=6G", "-p", "MemorySwapMax=0",
               "-p", "OOMPolicy=continue", "taskset", "-c", cpus, "nice", "-n", "10", os.path.abspath(b), c, "/dev/null"]
        t0 = time.perf_counter()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        try:
            out, _ = p.communicate(timeout=LIMIT); rc = p.returncode
        except subprocess.TimeoutExpired:
            subprocess.run(["systemctl", "--user", "kill", "-s", "KILL", f"{unit}.scope"], stderr=subprocess.DEVNULL)
            out, _ = p.communicate(); rc = -1
        dt = time.perf_counter() - t0
        m = re.search(r"^c conflicts (\d+) propagations (\d+)", out, re.M)
        ans = {10: "sat", 20: "unsat", -1: "timeout"}.get(rc, f"exit {rc}")
        row = [os.path.basename(c).replace(".smt2.cnf", ""), os.path.basename(b), ans, f"{dt:.2f}",
               m.group(1) if m else "", m.group(2) if m else ""]
        with lock:
            w.writerow(row); fh.flush(); print(*row, flush=True)

ts = [threading.Thread(target=worker, args=(c,)) for c in ("4-7", "8-11", "12-15")]
for t in ts: t.start()
for t in ts: t.join()
