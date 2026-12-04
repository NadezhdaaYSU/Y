"""Run cdcl on every CNF in a folder, checking each answer (hard200_60s.csv).

    python3 -I run_checked.py CDCL LRAT_CHECK DIR OUT.csv CPU [TIMEOUT]

A model must satisfy every clause of the CNF; an UNSAT proof must pass
lrat_check. The hard 200 were split into 5 folders, one per CPU.
"""
import subprocess, sys, os, time, glob
cd, chk, d, out, cpu = sys.argv[1:6]
T = float(sys.argv[6]) if len(sys.argv) > 6 else 60
with open(out, "w") as fh:
    fh.write("cnf,answer,seconds,elim,check\n")
    for p in sorted(glob.glob(os.path.join(d, "*.cnf"))):
        q = os.path.join(os.path.dirname(out), "p_" + cpu + ".lrat")
        t0 = time.perf_counter()
        r = subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=6G", "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue",
                            "timeout", "-s", "KILL", str(T), "taskset", "-c", cpu, "nice", "-n", "19", cd, p, q], capture_output=True)
        dt = time.perf_counter() - t0
        o = r.stdout.decode()
        el = next((l.split()[2] for l in o.splitlines() if l.startswith("c eliminated")), "")
        a = {10: "sat", 20: "unsat"}.get(r.returncode, "timeout" if r.returncode in (137, -9) else f"exit {r.returncode}")
        ck = ""
        if a == "sat":
            model = set(int(t) for l in o.splitlines() if l.startswith("v") for t in l.split()[1:])
            ok = True
            with open(p) as h:
                cl = []
                for line in h:
                    if line[0] in "pc": continue
                    for t in line.split():
                        x = int(t)
                        if x == 0:
                            if not any(y in model for y in cl): ok = False
                            cl = []
                        else: cl.append(x)
            ck = "model ok" if ok else "MODEL BAD"
        elif a == "unsat":
            c = subprocess.run(["taskset", "-c", cpu, "nice", "-n", "19", chk, p, q], capture_output=True)
            ck = "proof ok" if c.returncode == 0 else "PROOF BAD"
        fh.write(f"{os.path.basename(p)},{a},{dt:.2f},{el},{ck}\n"); fh.flush()
        print(os.path.basename(p), a, f"{dt:.2f}", el, ck, flush=True)
