"""Search speed of cdcl against CaDiCaL on the same CNFs.

    python3 -I engine.py CADICAL CDCL LIST OUT_CSV LIMIT_S [SLOTS] [MEM]

LIST lines: a CNF path. Each CNF runs through cdcl (its LRAT proof written
to a scratch file, then deleted; not checked here) and through CaDiCaL in
three configurations: full ("default"), with all inprocessing off ("plain",
--inprocessing=false) and cut down to about what cdcl has ("near cdcl",
the NEAR flags of ablate.py, copied below). Each run in its own systemd
scope (MemoryMax=MEM, no swap), pinned to the 4 physical cores of one
slot, nice 10, killed at LIMIT_S of wall clock, in a shuffled order (fixed
seed). A row a run: answer, seconds, conflicts, decisions (CaDiCaL only)
and propagations (both print them when they answer; none on a timeout),
and propagations per second.
"""
import csv, os, queue, random, re, subprocess, sys, tempfile, threading, time

CAD, CDCL, LIST, OUT, LIMIT = sys.argv[1:6]
SLOTS = int(sys.argv[6]) if len(sys.argv) > 6 else 4
MEM = sys.argv[7] if len(sys.argv) > 7 else "6G"
LIMIT = float(LIMIT)
CAD, CDCL = os.path.abspath(CAD), os.path.abspath(CDCL)
CPUS = os.environ["CPUS"].split() if "CPUS" in os.environ else [f"{4 * k}-{4 * k + 3}" for k in range(SLOTS)]
NEAR = ["--chrono=0", "--shrink=0", "--vivify=false", "--subsume=false", "--eagersubsume=false",
        "--decompose=false", "--congruence=false", "--sweep=false", "--ternary=false", "--backbone=0",
        "--transred=false", "--otfs=false", "--deduplicate=false", "--reducetier2glue=2",
        "--recomputetier=0", "--elimands=false", "--elimequivs=false", "--elimites=false",
        "--elimxors=false", "--elimsubst=false", "--elimocclim=48", "--elimclslim=24",
        "--fastelimocclim=48", "--fastelimclslim=24", "--walk=false", "--warmup=false",
        "--probehbr=false", "--restartreusetrail=false", "--chronoreusetrail=false"]
CONFIGS = {"cdcl": None, "default": [], "plain": ["--inprocessing=false"], "near cdcl": NEAR}
cnfs = [l.strip() for l in open(LIST) if l.strip()]
jobs = [(c, k) for c in cnfs for k in CONFIGS]
random.Random(20261207).shuffle(jobs)
q = queue.Queue()
for j in jobs:
    q.put(j)
lock = threading.Lock()
seq = [0]
fh = open(OUT, "w", newline="")
FIELDS = ["cnf", "solver", "answer", "seconds", "conflicts", "decisions", "propagations", "props_per_s", "start"]
w = csv.DictWriter(fh, fieldnames=FIELDS)
w.writeheader()


def run(cpus, cmd):
    with lock:
        seq[0] += 1
        unit = f"engine-{os.getpid()}-{seq[0]}"
    full = ["systemd-run", "--user", "--scope", "-q", f"--unit={unit}", "-p", f"MemoryMax={MEM}",
            "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue", "taskset", "-c", cpus, "nice", "-n", "10"] + cmd
    events = f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{unit}.scope/memory.events"
    t0 = time.perf_counter()
    p = subprocess.Popen(full, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    chunks = []
    rd = threading.Thread(target=lambda: chunks.append(p.stdout.read()))
    rd.start()
    oom = False
    while True:
        try:
            p.wait(timeout=0.25)
            break
        except subprocess.TimeoutExpired:
            pass
        try:
            with open(events) as ev:
                oom = any(l.split()[0] == "oom_kill" and int(l.split()[1]) > 0 for l in ev)
        except (OSError, ValueError, IndexError):
            pass
        if oom or time.perf_counter() - t0 >= LIMIT:
            break
    dt = time.perf_counter() - t0
    if p.poll() is None:
        subprocess.run(["systemctl", "--user", "kill", "-s", "KILL", f"{unit}.scope"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        p.kill()
        p.wait()
        rd.join()
        return ("memout" if oom else "timeout"), dt, ""
    rd.join()
    out = chunks[0] if chunks else ""
    ans = "sat" if "s SATISFIABLE" in out else "unsat" if "s UNSATISFIABLE" in out else f"exit {p.returncode}"
    return ans, dt, out


def num(pat, out):
    m = re.search(pat, out, re.M)
    return int(m.group(1)) if m else ""


def worker(cpus):
    while True:
        try:
            cnf, k = q.get_nowait()
        except queue.Empty:
            return
        start = time.strftime("%Y-%m-%d %H:%M:%S")
        if k == "cdcl":
            with tempfile.TemporaryDirectory() as d:
                ans, dt, out = run(cpus, [CDCL, cnf, os.path.join(d, "p.lrat")])
            c, dec, pr = num(r"^c conflicts (\d+)", out), "", num(r"^c conflicts \d+ propagations (\d+)", out)
        else:
            ans, dt, out = run(cpus, [CAD, cnf] + CONFIGS[k])
            c, dec, pr = (num(r"^c conflicts:\s+(\d+)", out), num(r"^c decisions:\s+(\d+)", out),
                          num(r"^c propagations:\s+(\d+)", out))
        row = dict(cnf=os.path.basename(cnf), solver=k, answer=ans, seconds=round(dt, 3), conflicts=c,
                   decisions=dec, propagations=pr, props_per_s=round(pr / dt) if pr != "" else "", start=start)
        with lock:
            w.writerow(row)
            fh.flush()
            print(row, flush=True)


ths = [threading.Thread(target=worker, args=(c,)) for c in CPUS]
for t in ths:
    t.start()
for t in ths:
    t.join()
print("done", time.strftime("%Y-%m-%d %H:%M"))
