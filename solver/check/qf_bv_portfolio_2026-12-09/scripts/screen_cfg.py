"""Each search setting of cdcl alone on each CNF, as the copies of a portfolio would run them.

    python3 -I screen_cfg.py CDCL LIST CNFDIR OUT.csv JOBS SETTING...

LIST: lines `NAME BUDGET`, BUDGET the seconds cdcl has (60 less the full run's blast time).
JOBS at a time, job k pinned to logical cpu k mod JOBS (cpus 0 to 15 are the 16 physical
cores), each in its own systemd scope (MemoryMax=6G, no swap, OOMPolicy=continue) inside portscreen.slice
(which holds all of them to 34G: `systemctl --user set-property --runtime portscreen.slice MemoryMax=34G
MemorySwapMax=0`), nice 10,
killed at its budget; the proof goes to /dev/null; wait4 gives the peak resident memory (KB).
Jobs in a shuffled order (seed 20261209). Rows are written as they finish; rows already in
OUT.csv are skipped, so the screen can be resumed.
"""
import csv, os, queue, random, subprocess, sys, threading, time

cdcl, lst, cnfdir, out, jobs = sys.argv[1:6]
jobs = int(jobs)
sets = sys.argv[6:]
files = [l.split() for l in open(lst) if l.strip()]
done = set()
if os.path.exists(out):
    done = {(r["file"], r["setting"]) for r in csv.DictReader(open(out))}
todo = [(f, float(b), s) for f, b in files for s in sets if (f, s) not in done]
random.Random(20261209).shuffle(todo)
q = queue.Queue()
for t in todo:
    q.put(t)
lock = threading.Lock()
new = not os.path.exists(out)
fh = open(out, "a", newline="")
w = csv.DictWriter(fh, ["file", "setting", "answer", "conflicts", "secs", "maxrss_kb", "budget"])
if new:
    w.writeheader()
count = [0]


def worker(k):
    while True:
        try:
            f, budget, s = q.get_nowait()
        except queue.Empty:
            return
        cmd = ["systemd-run", "--user", "--scope", "-q", "--slice=portscreen.slice", "-p", "MemoryMax=6G",
               "-p", "MemorySwapMax=0",
               "-p", "OOMPolicy=continue", "taskset", "-c", str(k), "nice", "-n", "10",
               "timeout", f"{budget:.2f}", cdcl,
               os.path.join(cnfdir, f), "/dev/null", s]
        t0 = time.perf_counter()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        stdout = p.stdout.read()
        _, status, ru = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
        secs = time.perf_counter() - t0
        # wait4 gives the largest resident size of the child and every descendant it waited for
        rss = str(ru.ru_maxrss)
        ans, confl = f"exit{p.returncode}", ""
        for line in stdout.split("\n"):
            if line.startswith("s SATISFIABLE"): ans = "sat"
            elif line.startswith("s UNSATISFIABLE"): ans = "unsat"
            elif line.startswith("c conflicts "): confl = line.split()[2]
            elif "MODEL CHECK FAILED" in line: ans = "MODEL_CHECK_FAILED"
        if p.returncode == 124: ans = "timeout"
        row = dict(file=f, setting=s, answer=ans, conflicts=confl, secs=f"{secs:.2f}", maxrss_kb=rss,
                   budget=f"{budget:.2f}")
        with lock:
            w.writerow(row); fh.flush()
            count[0] += 1
            print(f"{count[0]:4d}/{len(todo)} s{s} {ans:8s} {secs:7.2f}s {rss:>9s}KB {f}", flush=True)


ts = [threading.Thread(target=worker, args=(k,)) for k in range(jobs)]
for t in ts: t.start()
for t in ts: t.join()
