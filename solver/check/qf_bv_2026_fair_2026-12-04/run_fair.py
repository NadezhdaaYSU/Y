"""Every solver on every file, same machine, same limits, interleaved.

    python3 -I run_fair.py SOLVERDIR OURSDIR LIBDIR LIST OUT_CSV [TIMEOUT] [SLOTS] [MEM]

SOLVERDIR holds the unpacked SMT-COMP 2026 submissions (x_*), OURSDIR holds
bvblast, cdcl and lrat_check. LIST names the files (relative to LIBDIR).
Each (file, solver) job runs in its own systemd scope (MemoryMax=MEM, no
swap), pinned with taskset to the 4 physical cores of one slot, its
working directory the solver's own folder (the competition runs commands
like bin/bitwuzla from there), killed (the whole scope) at TIMEOUT s of
wall clock. Jobs run in a shuffled order (fixed seed) so that any outside
load falls on every solver alike. Ours: bvblast then cdcl under one limit;
every UNSAT proof then checked by lrat_check (not timed). Rows already in
OUT_CSV are skipped, so the run can be resumed. ONLY=a,b in the
environment runs just those solvers.
"""
import csv, os, queue, random, re, subprocess, sys, tempfile, threading, time

SD, OD, LIB, LIST, OUT = sys.argv[1:6]
T = float(sys.argv[6]) if len(sys.argv) > 6 else 60.0
SLOTS = int(sys.argv[7]) if len(sys.argv) > 7 else 4
MEM = sys.argv[8] if len(sys.argv) > 8 else "6G"

LEAN_FLAGS = ["--disableEmbeddedConstraintSubst", "--expthreshold=32768", "--acnf", "--timeout=1200",
              "--maxSteps=100000000", "--maxHeartbeats=200000000", "--maxRecDepth=1048576"]
SOLVERS = {  # name: (folder, command), commands as in each submission's JSON for QF_BV single query
    "Bitwuzla-MachBV": ("x_Bitwuzla-MachBV", ["./bin/SMTStabilizer"]),
    "Bitwuzla": ("x_bitwuzla-submission-smtcomp-2026", ["bin/bitwuzla"]),
    "Yices2": ("x_yices2-smtcomp-2026", ["./yices_smt2", "--delegate=cadical"]),
    "cvc5": ("x_cvc5-default", ["bin/starexec_run_sq"]),
    "Z3-GEX": ("x_Z3_GEX", ["./z3gex"]),
    "bv_decide": ("x_bv_decide", ["./leanwuzla.sh"] + LEAN_FLAGS),
    "ours": None,
}
if os.environ.get("ONLY"):  # e.g. ONLY=ours: run just these solvers
    SOLVERS = {k: v for k, v in SOLVERS.items() if k in os.environ["ONLY"].split(",")}
CPUS = [f"{4 * k}-{4 * k + 3}" for k in range(SLOTS)]  # cpu i and i+16 share a core here
seq = [0]
lock = threading.Lock()


def job(cpus, cwd, cmd, limit):
    """Run cmd in its own scope; return (exit code or None on timeout, stdout, seconds)."""
    with lock:
        seq[0] += 1
        unit = f"fair-{os.getpid()}-{seq[0]}"
    # OOMPolicy=continue: the kernel still kills at MemoryMax, but the unit does not end in
    # 'oom-kill' (which makes the desktop pop up a notice each time). To keep BenchExec's rule
    # (over the memory limit = the whole run is stopped), we watch the scope's oom_kill count
    # and kill the whole scope ourselves.
    full = ["systemd-run", "--user", "--scope", "-q", f"--unit={unit}", "-p", f"MemoryMax={MEM}",
            "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue",
            "taskset", "-c", cpus, "nice", "-n", "10"] + cmd
    events = f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{unit}.scope/memory.events"
    t0 = time.perf_counter()
    p = subprocess.Popen(full, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    chunks = []
    reader = threading.Thread(target=lambda: chunks.append(p.stdout.read()))
    reader.start()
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
        if oom or time.perf_counter() - t0 >= limit:
            break
    dt = time.perf_counter() - t0
    if p.poll() is None:
        subprocess.run(["systemctl", "--user", "kill", "-s", "KILL", f"{unit}.scope"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        p.kill()
        p.wait()
        reader.join()
        return ("memout" if oom else None), "", dt
    reader.join()
    return p.returncode, b"".join(chunks).decode(errors="replace"), dt


def answer(code, out):
    if code is None:
        return "timeout"
    if code == "memout" or code in (137, -9):
        return "memout"
    lines = [l.strip() for l in out.splitlines() if l.strip()]
    if lines and lines[0] in ("sat", "unsat"):
        return lines[0]
    return "unknown" if code == 0 else f"exit {code}"


def run_ours(cpus, path, tmp):
    cnf, lrat = os.path.join(tmp, "f.cnf"), os.path.join(tmp, "p.lrat")
    c, out, tb = job(cpus, OD, [os.path.join(OD, "bvblast"), path, cnf], T)
    if c is None:
        return "timeout", tb, ""
    if c == "memout" or c in (137, -9):
        return "memout", tb, ""
    if c != 0:
        return f"exit {c}", tb, ""
    c2, _, ts = job(cpus, OD, [os.path.join(OD, "cdcl"), cnf, lrat], max(0.1, T - tb))
    if c2 == 10:
        return "sat", tb + ts, ""
    if c2 == 20:
        c3, _, _ = job(cpus, OD, [os.path.join(OD, "lrat_check"), cnf, lrat], 600)
        return "unsat", tb + ts, ("verified" if c3 == 0 else "timeout" if c3 is None else "REFUSED")
    if c2 == "memout" or c2 in (137, -9):
        return "memout", tb + ts, ""
    return ("timeout" if c2 is None else f"cdcl exit {c2}"), tb + ts, ""


def one(slot, rel, solver):
    path = os.path.join(LIB, rel)
    proof = ""
    if solver == "ours":
        with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(OUT))) as tmp:
            ans, dt, proof = run_ours(CPUS[slot], path, tmp)
    else:
        folder, cmd = SOLVERS[solver]
        c, out, dt = job(CPUS[slot], os.path.join(SD, folder), cmd + [path], T)
        ans = answer(c, out)
    head = open(path, "rb").read(1 << 16).decode(errors="replace")
    m = re.search(r"\(set-info :status (\w+)\)", head)
    return dict(file=rel, family=rel.split("/")[2], solver=solver, status=m.group(1) if m else "?",
                answer=ans, seconds=round(dt, 3), proof=proof)


files = [l.strip() for l in open(LIST) if l.strip()]
done = set()
if os.path.exists(OUT):
    done = {(r["file"], r["solver"]) for r in csv.DictReader(open(OUT))}
tasks = [(f, s) for f in files for s in SOLVERS if (f, s) not in done]
random.Random(20261204).shuffle(tasks)
cols = ["file", "family", "solver", "status", "answer", "seconds", "proof"]
new = not os.path.exists(OUT)
fh = open(OUT, "a", newline="")
w = csv.DictWriter(fh, fieldnames=cols)
if new:
    w.writeheader()
q = queue.Queue()
for t in tasks:
    q.put(t)
count = [len(done)]
total = len(files) * len(SOLVERS)


def worker(slot):
    while True:
        try:
            rel, s = q.get_nowait()
        except queue.Empty:
            return
        row = one(slot, rel, s)
        with lock:
            w.writerow(row)
            fh.flush()
            count[0] += 1
            bad = row["status"] in ("sat", "unsat") and row["answer"] in ("sat", "unsat") and row["answer"] != row["status"]
            print(f"{count[0]:6d}/{total} {s:16s} {row['answer']:8s} {row['seconds']:7.2f}s"
                  f"{' WRONG' if bad else ''}{' PROOF ' + row['proof'] if row['proof'] not in ('', 'verified') else ''}"
                  f" {rel}", flush=True)


ths = [threading.Thread(target=worker, args=(k,)) for k in range(SLOTS)]
for th in ths:
    th.start()
for th in ths:
    th.join()
fh.close()
print("done", time.strftime("%H:%M"))
