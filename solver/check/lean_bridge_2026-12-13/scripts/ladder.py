#!/usr/bin/env python3
"""ladder.py: Lean's checking time against certificate size.

  ladder.py interval OUT Y PROFILE LIMIT_S FILE.ysu:NAME:SPLIT ...
  ladder.py lrat     OUT CDCL LIMIT_S CNF ...

interval: compiles each program with --prove-lean and the split rule, then runs
tools/lean_gate.py on the statement's .lean file. lrat: solves each CNF with
cdcl (which writes an LRAT proof), converts it with tools/lrat_to_lean.py, then
runs tools/lean_gate.py --cnf. Each gate runs alone in its own memory-capped
scope (12 GB, no swap) under `timeout LIMIT_S`, measured by timed.py (wall
seconds, largest process's peak RSS, CPU seconds). A ladder stops at its first
failed gate. Writes OUT/results.csv (appending) and OUT/logs/.

Run from the repository root."""
import csv, hashlib, os, re, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAP = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=12G", "-p", "MemorySwapMax=0",
       "-p", "OOMPolicy=continue", "nice"]
FIELDS = ["kind", "problem", "statement", "split", "size_label", "size", "source_bytes",
          "lean_bytes", "lean_sha256", "parts", "make_s", "gate_rc", "gate_s", "lake_build_s",
          "leanchecker_s", "max_rss_kb", "cpu_s", "result", "when", "sober", "steam"]


def games():
    def r(n):
        return "running" if subprocess.run(["pgrep", "-x", n], capture_output=True).returncode == 0 else "none"
    return r("sober"), r("steam")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gate(out, label, args, limit):
    log = out / "logs" / f"{label}.gate.log"
    cmd = CAP + [sys.executable, str(HERE / "timed.py"), label, "timeout", str(limit),
                 sys.executable, "tools/lean_gate.py"] + args
    p = subprocess.run(cmd, capture_output=True, text=True)
    text = p.stdout + p.stderr
    log.write_text(text)
    m = re.search(r"rc=(-?\d+) seconds=([\d.]+) max_rss_kb=(\d+) cpu_s=([\d.]+)", text)
    rc, secs, rss, cpu = (m.group(1), m.group(2), m.group(3), m.group(4)) if m else ("?", "", "", "")
    lb = re.search(r"lake build ([\d.]+) s", text)
    lc = re.search(r"leanchecker replayed it in ([\d.]+) s", text)
    if "lean_gate: OK" in text:
        result = "OK"
    elif rc == "124":
        result = f"time limit {limit} s"
    elif rc == "137" or "Killed" in text or "out of memory" in text.lower():
        result = "killed (memory cap)"
    else:
        r = re.search(r"lean_gate: REJECTED: (.*)", text)
        result = "REJECTED: " + (r.group(1) if r else f"rc {rc}")
    return dict(gate_rc=rc, gate_s=secs, max_rss_kb=rss, cpu_s=cpu, result=result,
                lake_build_s=lb.group(1) if lb else "", leanchecker_s=lc.group(1) if lc else "")


def write_row(out, row):
    f = out / "results.csv"
    new = not f.exists()
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})
    print(",".join(str(row.get(k, "")) for k in FIELDS), flush=True)


def interval(out, y, profile, limit, items):
    for it in items:
        path, name, split = it.rsplit(":", 2)
        prog = Path(path).stem
        label = f"{prog}.{name}.{split}"
        work = out / "work" / label
        work.mkdir(parents=True)
        shutil.copyfile(profile, work / ".ysu_hw_profile")
        shutil.copyfile(path, work / f"{prog}.ysu")
        t0 = time.monotonic()
        p = subprocess.run(CAP + [y, f"{prog}.ysu", "--prove-lean", f"--prove-split={split}",
                                  "--prove-boxes=20000000", "--prove-seconds=600", "--emit-guarantees",
                                  "-o", "prog.bin"],
                           cwd=work, capture_output=True, text=True)
        make = time.monotonic() - t0
        (out / "logs" / f"{label}.compile.log").write_text(p.stdout + p.stderr)
        lean = work / f"{prog}.{name}.lean"
        cert = work / f"{prog}.{name}.ycert"
        sober, steam = games()
        row = dict(kind="interval", problem=prog, statement=name, split=split, make_s=f"{make:.2f}",
                   when=time.strftime("%F %T"), sober=sober, steam=steam)
        if not lean.exists():
            row["result"] = "no .lean written (see compile log)"
            write_row(out, row)
            return
        text = lean.read_text()
        row.update(size_label="leaves", size=text.count(".L ["), source_bytes=cert.stat().st_size,
                   lean_bytes=lean.stat().st_size, lean_sha256=sha(lean),
                   parts=len(re.findall(r"^theorem part\d+", text, re.M)))
        row.update(gate(out, label, [str(work / f"{prog}.ysu"), name, str(lean)], limit))
        write_row(out, row)
        for f in work.iterdir():
            if f.suffix in (".lean", ".ycert", ".bin") or f.name == "prog.bin":
                f.unlink()
        if row["result"] != "OK":
            return


def lrat(out, cdcl, limit, cnfs):
    for cnf in cnfs:
        prob = Path(cnf).stem
        work = out / "work" / prob
        work.mkdir(parents=True)
        shutil.copyfile(cnf, work / f"{prob}.cnf")
        t0 = time.monotonic()
        p = subprocess.run(CAP + [cdcl, str(work / f"{prob}.cnf"), str(work / f"{prob}.lrat")],
                           capture_output=True, text=True)
        solve = time.monotonic() - t0
        (out / "logs" / f"{prob}.cdcl.log").write_text(p.stdout + p.stderr)
        t0 = time.monotonic()
        q = subprocess.run(CAP + [sys.executable, "tools/lrat_to_lean.py", str(work / f"{prob}.cnf"),
                                  str(work / f"{prob}.lrat"), str(work / f"{prob}.lean")],
                           capture_output=True, text=True)
        conv = time.monotonic() - t0
        (out / "logs" / f"{prob}.convert.log").write_text(q.stdout + q.stderr)
        sober, steam = games()
        row = dict(kind="lrat", problem=prob, when=time.strftime("%F %T"), sober=sober, steam=steam,
                   make_s=f"{conv:.2f}")
        lean = work / f"{prob}.lean"
        if "UNSATISFIABLE" not in p.stdout or not lean.exists():
            row["result"] = "no .lean written (see logs)"
            write_row(out, row)
            return
        lr = (work / f"{prob}.lrat").read_text().splitlines()
        adds = [l for l in lr if l.split() and l.split()[1] != "d"]
        text = lean.read_text()
        row.update(size_label="lemmas", size=len(adds), source_bytes=(work / f"{prob}.lrat").stat().st_size,
                   lean_bytes=lean.stat().st_size, lean_sha256=sha(lean),
                   parts=len(re.findall(r"^theorem part\d+", text, re.M)),
                   statement=f"solve {solve:.2f} s")
        row.update(gate(out, prob, ["--cnf", str(work / f"{prob}.cnf"), str(lean)], limit))
        write_row(out, row)
        for f in work.iterdir():
            if f.suffix in (".lean", ".lrat"):
                f.unlink()
        if row["result"] != "OK":
            return


def main(a):
    kind, out = a[0], Path(a[1])
    (out / "logs").mkdir(parents=True, exist_ok=True)
    if kind == "interval":
        interval(out, a[2], a[3], int(a[4]), a[5:])
    elif kind == "lrat":
        lrat(out, a[2], int(a[3]), a[4:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
