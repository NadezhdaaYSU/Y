"""Step 2: which CaDiCaL features solve our CNFs that cdcl does not.

    python3 -I ablate.py CADICAL LIST OUT_CSV [SLOTS] [MEM]

LIST lines: CNF path, then the seconds CaDiCaL may take on it (60 s minus
bvblast's time on the file, the budget cdcl had in step 1). Every variant
below runs on every CNF: full CaDiCaL ("default", twice, so timing noise
shows) and full CaDiCaL with one feature turned off. Each run in its own
systemd scope (MemoryMax=MEM, no swap), pinned to the 4 physical cores of one
slot, nice 10, in a shuffled order (fixed seed). Rows already in OUT_CSV are
skipped, so the run can be resumed.
"""
import csv, os, queue, random, subprocess, sys, threading, time

CAD, LIST, OUT = sys.argv[1:4]
SLOTS = int(sys.argv[4]) if len(sys.argv) > 4 else 4
MEM = sys.argv[5] if len(sys.argv) > 5 else "6G"
CAD = os.path.abspath(CAD)
CPUS = [f"{4 * k}-{4 * k + 3}" for k in range(SLOTS)]
VARIANTS = {
    "default": [],
    "default again": [],
    "- chrono": ["--chrono=0"],
    "- shrink": ["--shrink=0"],
    "- minimize": ["--minimize=false"],
    "- vivify": ["--vivify=false"],
    "- subsume": ["--subsume=false"],
    "- eagersubsume": ["--eagersubsume=false"],
    "- decompose (ELS)": ["--decompose=false"],
    "- congruence": ["--congruence=false"],
    "- sweep": ["--sweep=false"],
    "- elim": ["--elim=false", "--fastelim=false"],
    "- probe": ["--probe=false"],
    "- ternary": ["--ternary=false"],
    "- factor (BVA)": ["--factor=false"],
    "- backbone": ["--backbone=0"],
    "- transred": ["--transred=false"],
    "- otfs": ["--otfs=false"],
    "- flush": ["--flush=false"],
    "- deduplicate": ["--deduplicate=false"],
    "- tier2 (glue 6 -> 2)": ["--reducetier2glue=2"],
    "- tier recompute": ["--recomputetier=0"],
    "- lucky": ["--lucky=false"],
    "- rephase": ["--rephase=0"],
    "- target": ["--target=0"],
    "- stabilize": ["--stabilize=false"],
    "- reluctant": ["--reluctant=false"],
    "- bumpreason": ["--bumpreason=false"],
    "- all inprocessing": ["--inprocessing=false"],
}
# SET=near: CaDiCaL cut down to about what cdcl.ysu has (BVE without gates,
# with cdcl's limits of 48 occurrences and 24 literals; probing without hyper
# binaries; lucky phases, both modes, target phases, rephasing without walks,
# reason-side bumping, minimisation; learnt clauses kept only at glue 2),
# then that with one feature group given back. "default" again, so the two
# runs can be compared on the same day.
NEAR = ["--chrono=0", "--shrink=0", "--vivify=false", "--subsume=false", "--eagersubsume=false",
        "--decompose=false", "--congruence=false", "--sweep=false", "--ternary=false", "--backbone=0",
        "--transred=false", "--otfs=false", "--deduplicate=false", "--reducetier2glue=2",
        "--recomputetier=0", "--elimands=false", "--elimequivs=false", "--elimites=false",
        "--elimxors=false", "--elimsubst=false", "--elimocclim=48", "--elimclslim=24",
        "--fastelimocclim=48", "--fastelimclslim=24", "--walk=false", "--warmup=false",
        "--probehbr=false", "--restartreusetrail=false", "--chronoreusetrail=false"]
GIVE_BACK = {
    "chrono": ["--chrono=0", "--chronoreusetrail=false"],
    "shrink": ["--shrink=0"],
    "vivify": ["--vivify=false"],
    "subsume": ["--subsume=false", "--eagersubsume=false", "--otfs=false"],
    "ELS + BIG": ["--decompose=false", "--transred=false", "--deduplicate=false", "--ternary=false", "--backbone=0"],
    "gates in BVE": ["--elimands=false", "--elimequivs=false", "--elimites=false", "--elimxors=false",
                     "--elimsubst=false"],
    "BVE limits": ["--elimocclim=48", "--elimclslim=24", "--fastelimocclim=48", "--fastelimclslim=24"],
    "congruence + sweep": ["--congruence=false", "--sweep=false"],
    "tier2": ["--reducetier2glue=2", "--recomputetier=0"],
    "walk": ["--walk=false", "--warmup=false"],
    "hyper binaries": ["--probehbr=false"],
    "trail reuse": ["--restartreusetrail=false"],
}
if os.environ.get("SET") == "near":
    VARIANTS = {"default": [], "near cdcl": NEAR}
    for k, off in GIVE_BACK.items():
        VARIANTS["near cdcl + " + k] = [f for f in NEAR if f not in off]
if os.environ.get("ONLY"):
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in os.environ["ONLY"].split(",")}
seq = [0]
lock = threading.Lock()


def job(cpus, cmd, limit):
    with lock:
        seq[0] += 1
        unit = f"abl-{os.getpid()}-{seq[0]}"
    full = ["systemd-run", "--user", "--scope", "-q", f"--unit={unit}", "-p", f"MemoryMax={MEM}",
            "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue",
            "taskset", "-c", cpus, "nice", "-n", "10"] + cmd
    events = f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{unit}.scope/memory.events"
    t0 = time.perf_counter()
    p = subprocess.Popen(full, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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
        return ("memout" if oom else "timeout"), dt
    c = p.returncode
    return {10: "sat", 20: "unsat"}.get(c, "memout" if c in (137, -9) else f"exit {c}"), dt


items = []
for line in open(LIST):
    if line.strip():
        path, budget = line.split()
        items.append((os.path.abspath(path), float(budget)))
done = set()
if os.path.exists(OUT):
    done = {(r["cnf"], r["variant"]) for r in csv.DictReader(open(OUT))}
tasks = [(p, b, v) for p, b in items for v in VARIANTS if (p, v) not in done]
random.Random(20261206).shuffle(tasks)
new = not os.path.exists(OUT)
fh = open(OUT, "a", newline="")
w = csv.DictWriter(fh, fieldnames=["cnf", "variant", "flags", "budget", "answer", "seconds", "start"])
if new:
    w.writeheader()
q = queue.Queue()
for t in tasks:
    q.put(t)
count = [len(done)]
total = len(items) * len(VARIANTS)


def worker(slot):
    while True:
        try:
            path, budget, v = q.get_nowait()
        except queue.Empty:
            return
        start = time.strftime("%Y-%m-%d %H:%M:%S")
        ans, dt = job(CPUS[slot], [CAD, "-q", "-n"] + VARIANTS[v] + [path], budget)
        with lock:
            w.writerow(dict(cnf=path, variant=v, flags=" ".join(VARIANTS[v]), budget=budget, answer=ans,
                            seconds=round(dt, 3), start=start))
            fh.flush()
            count[0] += 1
            print(f"{count[0]:5d}/{total} {v:24s} {ans:8s} {dt:6.2f}s {os.path.basename(path)}", flush=True)


ths = [threading.Thread(target=worker, args=(k,)) for k in range(SLOTS)]
for th in ths:
    th.start()
for th in ths:
    th.join()
fh.close()
print("done", time.strftime("%Y-%m-%d %H:%M"))
