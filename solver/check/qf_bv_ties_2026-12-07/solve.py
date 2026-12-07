"""Step 1: where the gap to Bitwuzla stands now, on the files ours-3 left unsolved.

    python3 -I solve.py OURSDIR CADICAL Z3 LIBDIR LIST RACE_CSV OUT_CSV CNFDIR [TIMEOUT] [SLOTS] [MEM]

CADICAL "-": CaDiCaL is not run and no CNF is kept.

For each file in LIST (relative to LIBDIR), under the fair race's limits (one systemd
scope per step, MemoryMax=MEM, no swap, pinned with taskset to the 4 physical cores of
one slot, nice 10, killed at TIMEOUT s of wall clock, jobs in a shuffled order):

1. bvblast writes the CNF and the map; cdcl gets what is left of TIMEOUT.
2. unsat: lrat_check checks the proof (600 s, not timed).
   sat: the model is read back through the map and z3 is asked about the original
   file with those values asserted (600 s, not timed); "sat" there means the model is right.
3. not solved by ours and a CNF exists: CaDiCaL runs on our CNF with what was left of
   TIMEOUT after bvblast (the same budget cdcl had), under the same limits.

The CNF of every file ours does not solve is kept in CNFDIR (for step 2).
Rows already in OUT_CSV are skipped, so the run can be resumed.
"""
import csv, os, queue, random, re, subprocess, sys, tempfile, threading, time

OD, CAD, Z3, LIB, LIST, RACE, OUT, CNFDIR = sys.argv[1:9]
T = float(sys.argv[9]) if len(sys.argv) > 9 else 60.0
SLOTS = int(sys.argv[10]) if len(sys.argv) > 10 else 4
MEM = sys.argv[11] if len(sys.argv) > 11 else "6G"
OD, CAD, Z3, LIB, CNFDIR = (os.path.abspath(x) for x in (OD, CAD, Z3, LIB, CNFDIR))
CPUS = os.environ["CPUS"].split() if "CPUS" in os.environ else [f"{4 * k}-{4 * k + 3}" for k in range(SLOTS)]  # cpu i and i+16 share a core here; CPUS="a b" sets the slots
seq = [0]
lock = threading.Lock()


def job(cpus, cwd, cmd, limit, keep_out=True):
    """Run cmd in its own scope; return (exit code, 'memout' or None on timeout, stdout, seconds)."""
    with lock:
        seq[0] += 1
        unit = f"step1-{os.getpid()}-{seq[0]}"
    full = ["systemd-run", "--user", "--scope", "-q", f"--unit={unit}", "-p", f"MemoryMax={MEM}",
            "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue",
            "taskset", "-c", cpus, "nice", "-n", "10"] + cmd
    events = f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{unit}.scope/memory.events"
    t0 = time.perf_counter()
    p = subprocess.Popen(full, cwd=cwd, stdout=subprocess.PIPE if keep_out else subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    chunks = []
    reader = threading.Thread(target=lambda: chunks.append(p.stdout.read() if keep_out else b""))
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
    out = b"".join(chunks).decode(errors="replace")
    if p.returncode in (137, -9):
        return "memout", out, dt
    return p.returncode, out, dt


def check_model(cpus, path, mp, out, tmp):
    """Read cdcl's model back through the map; ask z3 whether the original holds under it."""
    true = set()
    for line in out.splitlines():
        if line.startswith("v"):
            true.update(int(t) for t in line.split()[1:] if t != "0")
    lit = lambda x: x in true if x > 0 else -x not in true
    fix = []
    for line in open(mp):
        line = line.rstrip("\n")
        w, rest = line.split(" ", 1)
        w = int(w)
        parts = rest.split(" ", max(w, 1))
        bits = [lit(int(x)) for x in parts[:max(w, 1)]]
        name = "|" + parts[max(w, 1)] + "|"
        if w == 0:
            fix.append(f"(assert {name})" if bits[0] else f"(assert (not {name}))")
        else:
            fix.append(f"(assert (= {name} #b{''.join('1' if b else '0' for b in reversed(bits))}))")
    text = open(path, "rb").read().decode()
    k = text.find("(check-sat)")
    if k < 0:
        return "no check-sat"
    chk = os.path.join(tmp, "c.smt2")
    open(chk, "w").write(text[:k] + "\n".join(fix) + "\n" + text[k:])
    c, zout, _ = job(cpus, tmp, [Z3, chk], 600)
    words = zout.split()
    return ("model ok" if words[:1] == ["sat"] else "MODEL BAD" if words[:1] == ["unsat"]
            else f"z3 {words[0] if words else c}")


def one(slot, rel):
    path = os.path.join(LIB, rel)
    cpus = CPUS[slot]
    row = dict(file=rel, family=rel.split("/")[2])
    with tempfile.TemporaryDirectory(dir=CNFDIR) as tmp:
        cnf, mp, lrat = (os.path.join(tmp, n) for n in ("f.cnf", "m.txt", "p.lrat"))
        c, _, tb = job(cpus, tmp, [os.path.join(OD, "bvblast"), path, cnf, mp], T, keep_out=False)
        row["blast_s"] = round(tb, 3)
        if c != 0:
            row["ours"] = "timeout" if c is None else "memout" if c == "memout" else f"bvblast exit {c}"
            row["ours_s"] = round(tb, 3)
            row["where"] = "bvblast"
            return row
        hdr = open(cnf).readline().split()
        row["vars"], row["clauses"] = hdr[2], hdr[3]
        c2, out, ts = job(cpus, tmp, [os.path.join(OD, "cdcl"), cnf, lrat], max(0.1, T - tb))
        row["ours_s"] = round(tb + ts, 3)
        row["where"] = "cdcl"
        if c2 == 10:
            row["ours"] = "sat"
            row["check"] = check_model(cpus, path, mp, out, tmp)
            return row
        if c2 == 20:
            row["ours"] = "unsat"
            c3, _, _ = job(cpus, tmp, [os.path.join(OD, "lrat_check"), cnf, lrat], 600, keep_out=False)
            row["check"] = "proof ok" if c3 == 0 else "PROOF timeout" if c3 is None else f"PROOF REFUSED {c3}"
            return row
        row["ours"] = "timeout" if c2 is None else "memout" if c2 == "memout" else f"cdcl exit {c2}"
        if os.path.exists(lrat):
            os.remove(lrat)
        if CAD == os.path.abspath("-"):
            # CADICAL given as "-": no CaDiCaL run, no CNF kept
            os.remove(cnf)
            return row
        keep = os.path.join(CNFDIR, rel.replace("/", "__").replace("non-incremental__QF_BV__", "") + ".cnf")
        os.replace(cnf, keep)
        c4, cout, tc = job(cpus, tmp, [CAD, "-q", "-n", keep], max(0.1, T - tb))
        row["cadical"] = {10: "sat", 20: "unsat"}.get(c4, "timeout" if c4 is None else "memout" if c4 == "memout" else f"exit {c4}")
        row["cadical_s"] = round(tc, 3)
        return row


race = {}
for r in csv.DictReader(open(RACE)):
    race.setdefault(r["file"], {})[r["solver"]] = r["answer"]
files = [l.strip() for l in open(LIST) if l.strip()]
done = set()
if os.path.exists(OUT):
    done = {r["file"] for r in csv.DictReader(open(OUT))}
tasks = [f for f in files if f not in done]
random.Random(20261206).shuffle(tasks)
cols = ["file", "family", "status", "ours", "ours_s", "where", "blast_s", "vars", "clauses", "check",
        "cadical", "cadical_s", "bitwuzla_machbv", "bitwuzla", "cvc5", "start"]
new = not os.path.exists(OUT)
fh = open(OUT, "a", newline="")
w = csv.DictWriter(fh, fieldnames=cols)
if new:
    w.writeheader()
q = queue.Queue()
for t in tasks:
    q.put(t)
count = [len(done)]


def worker(slot):
    while True:
        try:
            rel = q.get_nowait()
        except queue.Empty:
            return
        start = time.strftime("%Y-%m-%d %H:%M:%S")
        row = one(slot, rel)
        head = open(os.path.join(LIB, rel), "rb").read(1 << 16).decode(errors="replace")
        m = re.search(r"\(set-info :status (\w+)\)", head)
        row["status"] = m.group(1) if m else "?"
        rr = race.get(rel, {})
        row["bitwuzla_machbv"], row["bitwuzla"], row["cvc5"] = (rr.get("Bitwuzla-MachBV", ""),
                                                                 rr.get("Bitwuzla", ""), rr.get("cvc5", ""))
        row["start"] = start
        answers = {row.get("ours"), row.get("cadical"), row["bitwuzla_machbv"], row["bitwuzla"], row["status"]}
        dispute = {"sat", "unsat"} <= answers
        with lock:
            w.writerow(row)
            fh.flush()
            count[0] += 1
            print(f"{count[0]:4d}/{len(files)} ours {row['ours']:8s} {row['ours_s']:6.2f}s"
                  f" cad {row.get('cadical', '-'):8s} {row.get('check', '')}"
                  f"{' DISPUTE' if dispute else ''} {rel}", flush=True)


ths = [threading.Thread(target=worker, args=(k,)) for k in range(SLOTS)]
for th in ths:
    th.start()
for th in ths:
    th.join()
fh.close()
print("done", time.strftime("%Y-%m-%d %H:%M"))
