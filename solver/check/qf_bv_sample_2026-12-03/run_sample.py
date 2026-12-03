"""bvblast + cdcl (+ lrat_check) against z3 on a sample of SMT-LIB QF_BV.

    python3 -I run_sample.py BVBLAST CDCL LRAT_CHECK Z3 SAMPLE_DIR OUT_CSV [TIMEOUT] [JOBS]

Per file: bvblast then cdcl under one wall-clock limit, z3 under the same
limit (-T), each process limited to 6 GB of address space. Every UNSAT
proof goes to lrat_check (300 s, not counted in the time); every answer is
compared with the file's :status and with z3.
"""
import csv
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

BVB, CDCL, CHK, Z3, DIR, OUT = sys.argv[1:7]
T = float(sys.argv[7]) if len(sys.argv) > 7 else 60.0
JOBS = int(sys.argv[8]) if len(sys.argv) > 8 else 4
MEM = 6 << 30


def limit():
    resource.setrlimit(resource.RLIMIT_AS, (MEM, MEM))


def run(cmd, timeout):
    t0 = time.perf_counter()
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout, preexec_fn=limit)
        return r.returncode, r.stdout.decode(errors="replace"), time.perf_counter() - t0
    except subprocess.TimeoutExpired:
        return None, "", time.perf_counter() - t0


def one(path):
    rel = os.path.relpath(path, DIR)
    fam = rel.split(os.sep)[2] if rel.startswith("non-incremental") else rel.split(os.sep)[1]
    head = open(path, "rb").read(1 << 16).decode(errors="replace")
    m = re.search(r"\(set-info :status (\w+)\)", head)
    status = m.group(1) if m else "?"
    row = dict(family=fam, file=rel, bytes=os.path.getsize(path), status=status)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(OUT)) as tmp:
        cnf, lrat = os.path.join(tmp, "f.cnf"), os.path.join(tmp, "p.lrat")
        c, out, tb = run([BVB, path, cnf], T)
        row["blast_s"] = round(tb, 3)
        if c is None:
            row["ours"] = "timeout(blast)"
        elif c != 0:
            reason = out.strip().splitlines()[-1][:120] if out.strip() else f"exit {c}"
            row["ours"] = {3: "unsupported", 1: "refused"}.get(c, f"crash {c}")
            row["note"] = reason
        else:
            m = re.search(r"variables (\d+) clauses (\d+)", out)
            if m:
                row["vars"], row["clauses"] = int(m.group(1)), int(m.group(2))
            c2, out2, ts = run([CDCL, cnf, lrat], max(0.1, T - tb))
            row["solve_s"] = round(ts, 3)
            row["total_s"] = round(tb + ts, 3)
            if c2 == 10:
                row["ours"] = "sat"
            elif c2 == 20:
                row["ours"] = "unsat"
                c3, out3, tc = run([CHK, cnf, lrat], 300)
                row["check_s"] = round(tc, 3)
                row["proof"] = "verified" if c3 == 0 else ("timeout" if c3 is None else "REFUSED")
            elif c2 is None:
                row["ours"] = "timeout"
            else:
                row["ours"] = f"cdcl exit {c2}"
    c, out, tz = run([Z3, f"-T:{int(T)}", path], T + 10)
    first = out.strip().splitlines()[0] if out.strip() else ""
    row["z3"] = first if first in ("sat", "unsat") else ("timeout" if c is None or "timeout" in out or first == "unknown" else f"error: {first[:60]}")
    row["z3_s"] = round(tz, 3)
    ours = row["ours"]
    wrong = (ours in ("sat", "unsat") and ((status in ("sat", "unsat") and ours != status)
                                           or (row["z3"] in ("sat", "unsat") and ours != row["z3"])))
    row["wrong"] = int(wrong)
    print(f"{fam:28s} {ours:16s} z3 {row['z3']:8s} {row.get('total_s', row['blast_s']):8.2f}s {row['z3_s']:7.2f}s"
          f"{' WRONG' if wrong else ''} {rel}", flush=True)
    return row


files = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(DIR) for f in fs if f.endswith(".smt2"))
cols = ["family", "file", "bytes", "status", "ours", "note", "vars", "clauses", "blast_s", "solve_s",
        "total_s", "proof", "check_s", "z3", "z3_s", "wrong"]
with ThreadPoolExecutor(JOBS) as ex:
    rows = list(ex.map(one, files))
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
n = len(rows)
solved = sum(r["ours"] in ("sat", "unsat") for r in rows)
z3s = sum(r["z3"] in ("sat", "unsat") for r in rows)
print(f"{n} files: ours solved {solved}, z3 solved {z3s}, wrong {sum(r['wrong'] for r in rows)}, "
      f"unsupported {sum(r['ours'] == 'unsupported' for r in rows)}, refused {sum(r['ours'] == 'refused' for r in rows)}, "
      f"proofs refused {sum(r.get('proof') == 'REFUSED' for r in rows)}")
