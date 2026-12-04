"""Every build on every CNF in cnf/, one job per CPU (bruttomesso_20s.csv).

    python3 -I run_cnfs.py LIMIT CPUS OUT.csv BUILD...

BUILD is a folder holding a cdcl binary; CPUS like 0,1,2,3. Answers are
not checked here (run_checked.py checks them).
"""
import csv, glob, os, queue, subprocess, sys, threading, time
T, cpus, out, builds = float(sys.argv[1]), sys.argv[2].split(","), sys.argv[3], sys.argv[4:]
q = queue.Queue()
for f in sorted(glob.glob("cnf/*.cnf")):
    for b in builds:
        q.put((b, f))
rows, lock = [], threading.Lock()
def w(cpu):
    while True:
        try: b, f = q.get_nowait()
        except queue.Empty: return
        t0 = time.perf_counter()
        r = subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=6G", "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue",
                            "timeout", "-s", "KILL", str(T), "taskset", "-c", cpu, "nice", "-n", "10", b + "/cdcl", f, "/dev/null"], capture_output=True)
        dt = time.perf_counter() - t0
        a = {10: "sat", 20: "unsat"}.get(r.returncode, "timeout" if r.returncode in (137, -9) else f"exit {r.returncode}")
        with lock: rows.append(dict(build=b, file=os.path.basename(f), answer=a, seconds=round(dt, 2)))
ths = [threading.Thread(target=w, args=(c,)) for c in cpus]
[t.start() for t in ths]; [t.join() for t in ths]
with open(out, "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=["build", "file", "answer", "seconds"]); wr.writeheader(); wr.writerows(rows)
for b in builds:
    rs = [r for r in rows if r["build"] == b]
    s = [r for r in rs if r["answer"] in ("sat", "unsat")]
    print(f"{b:12s} solved {len(s):3d}/{len(rs)}  time on solved {sum(r['seconds'] for r in s):7.1f}")
