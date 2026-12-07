"""blast_pair.py QF_BV_DIR LIST OUT_CSV WORK_DIR CPU[,CPU...] NAME=BVBLAST...

Each file of LIST (paths relative to QF_BV_DIR; a leading
non-incremental/QF_BV/ is dropped) through each bvblast given, with its
default mode (the word-level rules): 60 s wall clock, 8 GB (its own systemd
scope, MemoryMax=8G, no swap), nice 10, one process a CPU, a worker for each
CPU given, the files in a shuffled order (fixed seed). A row a file and
build: exit status (137 killed at 60 s or at 8 GB), seconds, peak resident
memory in MB, the CNF's variables and clauses, and the sha256 of the CNF and
of the map, so the files whose CNF a change touches can be told apart.
"""
import csv, hashlib, os, queue, random, subprocess, sys, threading

top, lst, out, work, cpus = sys.argv[1:6]
bins = dict(a.split("=", 1) for a in sys.argv[6:])
PFX = "non-incremental/QF_BV/"
files = []
for l in open(lst):
    l = l.strip()
    if l:
        files.append(l[len(PFX):] if l.startswith(PFX) else l)
files = sorted(set(files))
RSS = r'''
import resource, subprocess, sys, time
t = time.time(); r = subprocess.run(sys.argv[1:], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(r.returncode, "%.3f" % (time.time() - t), resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024)
'''
jobs = [(f, n) for f in files for n in bins]
random.Random(20261206).shuffle(jobs)
q = queue.Queue()
for j in jobs:
    q.put(j)
rows = []
lock = threading.Lock()


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def worker(cpu):
    d = os.path.join(work, "cpu" + cpu)
    os.makedirs(d, exist_ok=True)
    while True:
        try:
            f, name = q.get_nowait()
        except queue.Empty:
            return
        cnf, mp = os.path.join(d, "f.cnf"), os.path.join(d, "m.txt")
        for p in (cnf, mp):
            if os.path.exists(p):
                os.remove(p)
        cmd = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0",
               "-p", "OOMPolicy=continue", "taskset", "-c", cpu, "nice", "-n", "10", "python3", "-I", "-c", RSS,
               "timeout", "-s", "KILL", "60", os.path.abspath(bins[name]), os.path.join(top, f), cnf, mp]
        r = subprocess.run(cmd, capture_output=True, text=True).stdout.split()
        code, secs, rss = (r + ["", "", ""])[:3]
        v = c = hc = hm = ""
        if code == "0" and os.path.exists(cnf):
            h = open(cnf).readline().split()
            v, c = h[2], h[3]
            hc, hm = sha(cnf), sha(mp)
        with lock:
            rows.append({"file": f, "build": name, "exit": code, "seconds": secs, "rss_mb": rss, "vars": v,
                         "clauses": c, "cnf_sha256": hc, "map_sha256": hm})
        for p in (cnf, mp):
            if os.path.exists(p):
                os.remove(p)


ts = [threading.Thread(target=worker, args=(c,)) for c in cpus.split(",")]
for t in ts:
    t.start()
for t in ts:
    t.join()
rows.sort(key=lambda r: (r["file"], r["build"]))
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["file", "build", "exit", "seconds", "rss_mb", "vars", "clauses",
                                       "cnf_sha256", "map_sha256"])
    w.writeheader()
    w.writerows(rows)
print(len(rows), "rows")
