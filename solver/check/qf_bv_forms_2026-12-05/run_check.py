"""run_check.py QF_BV_DIR BIN_DIR CADICAL Z3 LIST OUT_CSV WORK_DIR SECONDS CPU[,CPU...]

Each file of LIST blasted by BIN_DIR/bvblast with MAP (60 s, 8 GB), the
CNF given to CaDiCaL (`-q --modelalllits=true`, so every variable is in
the model) for SECONDS. An UNSAT answer is compared with the file's
status. For a SAT answer the model must make every clause of the CNF
true, and the values MAP gives every declared constant are asserted in
the original problem, which z3 must then find satisfiable (120 s). A row
a file: its status, the answer (sat, unsat, - for none in time, or
blastfail) and the verdict (ok, WRONG, CNFMODELBAD, or MODELBAD and
z3's answer)."""
import csv, os, queue, re, subprocess, sys, threading

top, bindir, cad, z3, lst, out, work, T, cpus = sys.argv[1:10]
files = [l.strip() for l in open(lst) if l.strip()]
q = queue.Queue()
for f in files:
    q.put(f)
rows = []
lock = threading.Lock()
SIMPLE = re.compile(r'^[A-Za-z~!@$%^&*_+=<>.?/\-][A-Za-z0-9~!@$%^&*_+=<>.?/\-]*$')


def scope(cpu, cmd, t, mem="8G"):
    c = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=" + mem, "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue",
         "taskset", "-c", cpu, "nice", "-n", "10", "timeout", "-s", "KILL", str(t)] + cmd
    return subprocess.run(c, capture_output=True, text=True)


def worker(cpu):
    d = os.path.join(work, "c" + cpu)
    os.makedirs(d, exist_ok=True)
    cnf, mp = os.path.join(d, "f.cnf"), os.path.join(d, "f.map")
    while True:
        try:
            f = q.get_nowait()
        except queue.Empty:
            return
        path = os.path.join(top, f)
        txt = open(path, errors="replace").read()
        m = re.search(r':status\s+(sat|unsat|unknown)', txt)
        status = m.group(1) if m else "unknown"
        for p in (cnf, mp):
            if os.path.exists(p):
                os.remove(p)
        r = scope(cpu, [os.path.join(bindir, "bvblast"), path, cnf, mp], 60)
        if r.returncode != 0:
            ans, verdict = "blastfail", "exit %d" % r.returncode
        else:
            r = scope(cpu, [cad, "-q", "--modelalllits=true", cnf], T)
            ans, model = "-", {}
            for l in r.stdout.split("\n"):
                if l.startswith("s SATISFIABLE"):
                    ans = "sat"
                elif l.startswith("s UNSATISFIABLE"):
                    ans = "unsat"
                elif l.startswith("v "):
                    for x in l.split()[1:]:
                        v = int(x)
                        if v != 0:
                            model[abs(v)] = v > 0
            verdict = "ok"
            if ans != "-" and status in ("sat", "unsat") and ans != status:
                verdict = "WRONG"
            if ans == "sat":
                for l in open(cnf):
                    if l[0] in "pc":
                        continue
                    ls = [int(x) for x in l.split()[:-1]]
                    if ls and not any(model.get(abs(x), False) == (x > 0) for x in ls):
                        verdict = "CNFMODELBAD"
                        break
                asserts = []
                for l in open(mp):
                    p = l.split()
                    if not p:
                        continue
                    w = int(p[0])
                    lits = [int(x) for x in p[1:1 + max(w, 1)]]
                    name = " ".join(p[1 + max(w, 1):])
                    if not SIMPLE.match(name):
                        name = "|" + name + "|"

                    def val(li):
                        if li == 1:
                            return True
                        if li == -1:
                            return False
                        b = model.get(abs(li), False)
                        return b if li > 0 else not b
                    if w == 0:
                        asserts.append("(assert %s)" % name if val(lits[0]) else "(assert (not %s))" % name)
                    else:
                        asserts.append("(assert (= %s #b%s))" % (name, "".join("1" if val(li) else "0" for li in reversed(lits))))
                i = txt.find("(check-sat)")
                zf = os.path.join(d, "m.smt2")
                open(zf, "w").write(txt[:i] + "\n".join(asserts) + "\n" + txt[i:])
                zr = scope(cpu, [z3, "-T:120", zf], 130)
                zo = zr.stdout.strip().split("\n")[0] if zr.stdout.strip() else "none"
                if zo != "sat":
                    verdict = "MODELBAD " + zo
        with lock:
            rows.append({"file": f, "status": status, "answer": ans, "verdict": verdict})


ts = [threading.Thread(target=worker, args=(c,)) for c in cpus.split(",")]
for t in ts:
    t.start()
for t in ts:
    t.join()
rows.sort(key=lambda r: r["file"])
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["file", "status", "answer", "verdict"])
    w.writeheader()
    w.writerows(rows)
print(len(rows), "rows")
