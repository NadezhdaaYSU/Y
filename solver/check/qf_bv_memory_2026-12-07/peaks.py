"""Peak memory of two cdcl builds on the CNFs cdcl ran out of 6 GB on.

    python3 -I peaks.py MEMPROF OUT_CSV LIMIT_S MEMMAX NAME=BINARY... -- CNF...

Each (CNF, binary) job runs through memprof.py (its own systemd scope with
MemoryMax=MEMMAX and no swap, pinned to 4 physical cores, nice 10, killed at
LIMIT_S of wall clock), 3 jobs at a time on CPUs 0-3, 4-7 and 8-11, in a
shuffled order (fixed seed). The proof goes to /dev/null. Peak = the most
memory.current of the scope seen (sampled every 0.25 s), which counts the
page cache of the file read too, as MemoryMax does.
"""
import csv, os, queue, random, re, subprocess, sys, threading, time

MP, OUT, LIMIT, MEMMAX = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
k = sys.argv.index("--")
bins = dict(a.split("=", 1) for a in sys.argv[5:k])
cnfs = sys.argv[k + 1:]
jobs = [(c, n) for c in cnfs for n in bins]
random.Random(20261206).shuffle(jobs)
q = queue.Queue()
for j in jobs:
    q.put(j)
lock = threading.Lock()
fh = open(OUT, "w", newline="")
w = csv.DictWriter(fh, fieldnames=["cnf", "build", "answer", "seconds", "peak_gib", "oom_kill", "rounds", "start"])
w.writeheader()


def worker(cpus):
    while True:
        try:
            cnf, name = q.get_nowait()
        except queue.Empty:
            return
        start = time.strftime("%Y-%m-%d %H:%M:%S")
        r = subprocess.run([sys.executable, "-I", MP, cpus, LIMIT, MEMMAX, os.path.abspath(bins[name]),
                            os.path.abspath(cnf), "/dev/null"], capture_output=True, text=True)
        end = [l for l in r.stdout.splitlines() if l.startswith("end ")][-1]
        m = re.match(r"end ([\d.]+)s exit (-?\d+|None) peak ([\d.]+) GiB oom_kill (\d+)", end)
        ans = "sat" if "out: s SATISFIABLE" in r.stdout else "unsat" if "out: s UNSATISFIABLE" in r.stdout else \
            "memout" if int(m.group(4)) > 0 else "timeout" if float(m.group(1)) >= float(LIMIT) - 0.5 else f"exit {m.group(2)}"
        row = dict(cnf=os.path.basename(cnf), build=name, answer=ans, seconds=m.group(1), peak_gib=m.group(3),
                   oom_kill=m.group(4), rounds=r.stdout.count("c eliminated "), start=start)
        with lock:
            w.writerow(row)
            fh.flush()
            print(row, flush=True)


ths = [threading.Thread(target=worker, args=(f"{4 * s}-{4 * s + 3}",)) for s in range(3)]
for t in ths:
    t.start()
for t in ths:
    t.join()
print("done", time.strftime("%Y-%m-%d %H:%M"))
