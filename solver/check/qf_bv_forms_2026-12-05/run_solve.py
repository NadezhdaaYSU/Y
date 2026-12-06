"""run_solve.py QF_BV_DIR OLD_BIN_DIR NEW_BIN_DIR CADICAL LIST OUT_CSV WORK_DIR SECONDS CPU[,CPU...]

Each file of LIST blasted by OLD_BIN_DIR/bvblast (mode rules) and by
NEW_BIN_DIR/bvblast (mode forms), then each CNF given to CaDiCaL (`-q`)
and to NEW_BIN_DIR/cdcl, SECONDS of wall clock each, 5 GB, one process a
CPU, a worker for each CPU given. A row a file, mode and solver: the CNF's
size, the answer (sat, unsat or - for none in time) and seconds; status is
the file's (set-info :status)."""
import csv, os, queue, subprocess, sys, threading, time

top, old, new, cad, lst, out, work, T, cpus = sys.argv[1:10]
files = [l.strip() for l in open(lst) if l.strip()]
q = queue.Queue()
for f in files:
    q.put(f)
rows = []
lock = threading.Lock()

def run(cpu, cmd, t):
    c = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=5G", "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue",
         "taskset", "-c", cpu, "nice", "-n", "10", "timeout", "-s", "KILL", str(t)] + cmd
    t0 = time.time()
    r = subprocess.run(c, capture_output=True, text=True)
    return time.time() - t0, r

def answer(r):
    for l in r.stdout.split("\n"):
        l = l.strip()
        if l in ("s SATISFIABLE", "sat"):
            return "sat"
        if l in ("s UNSATISFIABLE", "unsat"):
            return "unsat"
    return "-"

def status(path):
    for l in open(path, errors="replace"):
        if ":status" in l:
            return l.split(":status")[1].strip().rstrip(")").strip()
    return "unknown"

def worker(cpu):
    d = os.path.join(work, "cpu" + cpu)
    os.makedirs(d, exist_ok=True)
    while True:
        try:
            f = q.get_nowait()
        except queue.Empty:
            return
        st = status(os.path.join(top, f))
        for mode, bb in (("rules", os.path.join(old, "bvblast")), ("forms", os.path.join(new, "bvblast"))):
            cnf = os.path.join(d, "f.cnf")
            if os.path.exists(cnf):
                os.remove(cnf)
            dt, r = run(cpu, [bb, os.path.join(top, f), cnf], 300)
            v = c = ""
            if r.returncode == 0 and os.path.exists(cnf):
                h = open(cnf).readline().split()
                v, c = h[2], h[3]
            for solver, cmd in (("cadical", [cad, "-q", cnf]), ("ours", [os.path.join(new, "cdcl"), cnf, "/dev/null"])):
                if v:
                    st_dt, sr = run(cpu, cmd, float(T))
                    a, secs = answer(sr), "%.2f" % st_dt
                else:
                    a, secs = "-", ""
                with lock:
                    rows.append({"file": f, "status": st, "mode": mode, "blast_seconds": "%.2f" % dt, "vars": v, "clauses": c,
                                 "solver": solver, "answer": a, "seconds": secs})
            if os.path.exists(cnf):
                os.remove(cnf)

ts = [threading.Thread(target=worker, args=(c,)) for c in cpus.split(",")]
for t in ts:
    t.start()
for t in ts:
    t.join()
rows.sort(key=lambda r: (r["file"], r["mode"], r["solver"]))
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["file", "status", "mode", "blast_seconds", "vars", "clauses", "solver", "answer", "seconds"])
    w.writeheader()
    w.writerows(rows)
print(len(rows), "rows")
