"""run_blast.py QF_BV_DIR OLD_BIN_DIR NEW_BIN_DIR LIST OUT_CSV WORK_DIR CPU[,CPU...]

Each file of LIST (paths relative to QF_BV_DIR) through three bit-blasters:
NEW_BIN_DIR/bvblast -raw (every term blasted as written: mode raw),
OLD_BIN_DIR/bvblast (the rules without the sums' forms: mode rules) and
NEW_BIN_DIR/bvblast (the rules and the forms: mode forms): 60 s wall
clock, 8 GB, one process a CPU, a worker for each CPU given. A row a file
and mode: exit status (137 killed at 60 s or at 8 GB), seconds, peak
resident memory in MB, the CNF's variables and clauses."""
import csv, os, queue, subprocess, sys, threading

top, old, new, lst, out, work, cpus = sys.argv[1:8]
files = [l.strip() for l in open(lst) if l.strip()]
MODES = (("raw", [os.path.join(new, "bvblast"), "-raw"]), ("rules", [os.path.join(old, "bvblast")]),
         ("forms", [os.path.join(new, "bvblast")]))
RSS = r'''
import resource, subprocess, sys, time
t = time.time(); r = subprocess.run(sys.argv[1:], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(r.returncode, "%.3f" % (time.time() - t), resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024)
'''
q = queue.Queue()
for f in files:
    q.put(f)
rows = []
lock = threading.Lock()

def worker(cpu):
    d = os.path.join(work, "cpu" + cpu)
    os.makedirs(d, exist_ok=True)
    while True:
        try:
            f = q.get_nowait()
        except queue.Empty:
            return
        for mode, prog in MODES:
            cnf = os.path.join(d, "f.cnf")
            if os.path.exists(cnf):
                os.remove(cnf)
            cmd = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0",
                   "-p", "OOMPolicy=continue", "taskset", "-c", cpu, "nice", "-n", "10", "python3", "-I", "-c", RSS,
                   "timeout", "-s", "KILL", "60"] + prog + [os.path.join(top, f), cnf]
            r = subprocess.run(cmd, capture_output=True, text=True).stdout.split()
            code, secs, rss = (r + ["", "", ""])[:3]
            v = c = ""
            if code == "0" and os.path.exists(cnf):
                h = open(cnf).readline().split()
                v, c = h[2], h[3]
            with lock:
                rows.append({"file": f, "mode": mode, "exit": code, "seconds": secs, "rss_mb": rss, "vars": v, "clauses": c})
            if os.path.exists(cnf):
                os.remove(cnf)

ts = [threading.Thread(target=worker, args=(c,)) for c in cpus.split(",")]
for t in ts:
    t.start()
for t in ts:
    t.join()
rows.sort(key=lambda r: (r["file"], r["mode"]))
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["file", "mode", "exit", "seconds", "rss_mb", "vars", "clauses"])
    w.writeheader()
    w.writerows(rows)
print(len(rows), "rows")
