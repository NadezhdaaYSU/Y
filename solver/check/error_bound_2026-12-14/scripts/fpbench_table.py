#!/usr/bin/env python3
"""fpbench_table.py FPB_DIR RUN_DIR: join the comparison's results into one
table and count which tool wins where.

Reads FPB_DIR/benchmarks.csv (fpbench_to_eb.py) and, from RUN_DIR,
fptaylor.csv (fptaylor_run.py), y_default.csv and y_threads1.csv
(y_tightest.py) and gappa.csv (gappa_bound.py). Writes RUN_DIR/table.csv
(one row per benchmark), RUN_DIR/table.md (the same as a Markdown table) and
RUN_DIR/summary.txt (the counts).

Y's least bound comes from a search that stops when the bound proved and the
bound refused are within 1%, so the least bound Y can prove lies in
(least / 1.01, least]. A comparison is called only where that interval is on
one side of the other tool's number; otherwise it is "within 1%".

Which computations are the same:
- FPTaylor rounds every operation of the FPBench expression in the stated
  precision (rnd64 or rnd32) and fuses nothing. Y's LLVM backend fuses
  nothing either and computes an F64 function exactly that way, so for
  binary64 the LLVM bound and FPTaylor's are bounds on the same computation.
  For binary32 the LLVM backend computes an operation with a literal in F64,
  and the PTX backend fuses a * b + c into one fma.rn and divides F32 with
  div.approx.f32, so those rows bound different computations and are
  counted apart.
- Gappa is run on the script Y writes for the instructions Y read back, so
  Gappa's bound and Y's are bounds on the same computation on both backends.
"""
import csv
import os
import statistics
import sys
from decimal import Decimal


def read(path, key):
    if not os.path.exists(path):
        return {}
    out = {}
    for row in csv.DictReader(open(path)):
        out[key(row)] = row
    return out


def num(s):
    return Decimal(s) if s not in ("", None) else None


def sig(x, digits=3):
    return "" if x is None else f"{float(x):.{digits - 1}e}"


def secs(s):
    if s in ("", None):
        return ""
    v = float(s)
    return f"{v:.2f}" if v < 10 else f"{v:.0f}"


def verdict(y_least, other):
    """'Y', 'other' or 'within 1%' for Y's least proved bound against another
    tool's bound, given that Y's true least lies in (y_least/1.01, y_least]."""
    if y_least is None or other is None:
        return ""
    if y_least < other:
        return "Y"
    if other <= y_least / Decimal("1.01"):
        return "other"
    return "within 1%"


def main():
    fpb, run = sys.argv[1], sys.argv[2]
    bench = [r for r in csv.DictReader(open(os.path.join(fpb, "benchmarks.csv"))) if not r["skipped"]]
    fpt = read(os.path.join(run, "fptaylor.csv"), lambda r: r["id"])
    yd = read(os.path.join(run, "y_default.csv"), lambda r: (r["id"], r["backend"]))
    y1 = read(os.path.join(run, "y_threads1.csv"), lambda r: (r["id"], r["backend"]))
    gp = read(os.path.join(run, "gappa.csv"), lambda r: (r["id"], r["backend"]))

    rows = []
    for b in bench:
        i = b["id"]
        prec = "f64" if b["precision"] == "binary64" else "f32"
        nvars = len(b["variables"].split())
        f = fpt.get(i, {})
        row = {"id": i, "precision": prec, "variables": nvars,
               "fptaylor_bound": f.get("bound", ""), "fptaylor_wall_s": f.get("wall_s", "")}
        for be in ("llvm", "ptx"):
            d, t, g = yd.get((i, be), {}), y1.get((i, be), {}), gp.get((i, be), {})
            row.update({
                f"y_{be}_least": d.get("least_proved", ""),
                f"y_{be}_wall_s": d.get("wall_s", ""),
                f"y_{be}_prover_s": d.get("prover_s", ""),
                f"y_{be}_pieces": d.get("pieces", ""),
                f"y_{be}_refused": d.get("refused", "") if not d.get("least_proved") else "",
                f"y_{be}_why": d.get("why", "") if not d.get("least_proved") else "",
                f"y_{be}_threads1_least": t.get("least_proved", ""),
                f"y_{be}_threads1_wall_s": t.get("wall_s", ""),
                f"y_{be}_threads1_prover_s": t.get("prover_s", ""),
                f"gappa_{be}_bound": g.get("gappa_bound", ""),
                f"gappa_{be}_s": g.get("gappa_s", ""),
                f"gappa_{be}_checks_y_least": g.get("check_y_least_ok", ""),
                f"gappa_{be}_check_s": g.get("check_s", ""),
                f"gappa_{be}_note": g.get("note", ""),
            })
        row["tighter_llvm_vs_fptaylor"] = verdict(num(row["y_llvm_least"]), num(row["fptaylor_bound"]))
        row["tighter_ptx_vs_fptaylor"] = verdict(num(row["y_ptx_least"]), num(row["fptaylor_bound"]))
        row["tighter_llvm_vs_gappa"] = verdict(num(row["y_llvm_least"]), num(row["gappa_llvm_bound"]))
        row["tighter_ptx_vs_gappa"] = verdict(num(row["y_ptx_least"]), num(row["gappa_ptx_bound"]))
        rows.append(row)

    with open(os.path.join(run, "table.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def cell(bound, s):
        return f"{sig(num(bound))} ({secs(s)} s)" if bound else "-"

    md = ["| benchmark | prec | vars | FPTaylor | Y LLVM | Gappa, Y's LLVM script | Y PTX | Gappa, Y's PTX script |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            r["id"], r["precision"], r["variables"],
            cell(r["fptaylor_bound"], r["fptaylor_wall_s"]),
            cell(r["y_llvm_least"], r["y_llvm_wall_s"]) if r["y_llvm_least"] else "not proved",
            cell(r["gappa_llvm_bound"], r["gappa_llvm_s"]) if r["gappa_llvm_bound"] else ("-" if not r["y_llvm_least"] else "no bound"),
            cell(r["y_ptx_least"], r["y_ptx_wall_s"]) if r["y_ptx_least"] else "not proved",
            cell(r["gappa_ptx_bound"], r["gappa_ptx_s"]) if r["gappa_ptx_bound"] else ("-" if not r["y_ptx_least"] else "no bound"),
        ))
    open(os.path.join(run, "table.md"), "w").write("\n".join(md) + "\n")

    out = []

    def say(s=""):
        out.append(s)

    def count(sel, col):
        c = {"Y": 0, "other": 0, "within 1%": 0}
        for r in sel:
            if r[col]:
                c[r[col]] += 1
        return c

    def ratios(sel, a, b):
        v = [float(num(r[a]) / num(r[b])) for r in sel if r[a] and r[b] and num(r[b]) > 0]
        return v

    def describe(v):
        if not v:
            return "none"
        return f"median {statistics.median(v):.3g}, least {min(v):.3g}, largest {max(v):.3g} (n = {len(v)})"

    f64 = [r for r in rows if r["precision"] == "f64"]
    f32 = [r for r in rows if r["precision"] == "f32"]
    say(f"benchmarks: {len(rows)} ({len(f64)} binary64, {len(f32)} binary32)")
    for be in ("llvm", "ptx"):
        proved = [r for r in rows if r[f"y_{be}_least"]]
        say(f"Y {be}: least bound found for {len(proved)} of {len(rows)}")
        for r in rows:
            if not r[f"y_{be}_least"]:
                say(f"  not proved: {r['id']}: refused at {r[f'y_{be}_refused']}: {r[f'y_{be}_why'][:160]}")
    fp = [r for r in rows if r["fptaylor_bound"]]
    say(f"FPTaylor: bound for {len(fp)} of {len(rows)}")
    say()
    say("Tightness, the same computation (binary64, Y LLVM against FPTaylor):")
    c = count(f64, "tighter_llvm_vs_fptaylor")
    say(f"  Y tighter {c['Y']}, FPTaylor tighter {c['other']}, within 1% {c['within 1%']}")
    say(f"  Y / FPTaylor: {describe(ratios(f64, 'y_llvm_least', 'fptaylor_bound'))}")
    say("Tightness, different computations (counted apart):")
    c = count(f64, "tighter_ptx_vs_fptaylor")
    say(f"  binary64, Y PTX (fma.rn) against FPTaylor: Y tighter {c['Y']}, FPTaylor tighter {c['other']}, within 1% {c['within 1%']}")
    say(f"    Y / FPTaylor: {describe(ratios(f64, 'y_ptx_least', 'fptaylor_bound'))}")
    for be in ("llvm", "ptx"):
        c = count(f32, f"tighter_{be}_vs_fptaylor")
        say(f"  binary32, Y {be} against FPTaylor: Y tighter {c['Y']}, FPTaylor tighter {c['other']}, within 1% {c['within 1%']}")
        say(f"    Y / FPTaylor: {describe(ratios(f32, f'y_{be}_least', 'fptaylor_bound'))}")
    say()
    say("Tightness against Gappa on Y's own script (the same computation):")
    for be in ("llvm", "ptx"):
        sel = [r for r in rows if r[f"y_{be}_least"]]
        got = [r for r in sel if r[f"gappa_{be}_bound"]]
        c = count(sel, f"tighter_{be}_vs_gappa")
        say(f"  {be}: Gappa gave a bound for {len(got)} of {len(sel)}; Y tighter {c['Y']}, Gappa tighter {c['other']}, within 1% {c['within 1%']}")
        say(f"    Y / Gappa: {describe(ratios(sel, f'y_{be}_least', f'gappa_{be}_bound'))}")
        ok = [r for r in sel if r[f"gappa_{be}_checks_y_least"] == "yes"]
        bad = [r for r in sel if r[f"gappa_{be}_checks_y_least"] not in ("yes", "")]
        say(f"    Gappa checked Y's least bound with Y's script: passed {len(ok)}, did not pass {len(bad)}")
        for r in bad:
            say(f"      not passed: {r['id']}")
        for r in sel:
            if r[f"gappa_{be}_note"]:
                say(f"      note {r['id']}: {r[f'gappa_{be}_note'][:200]}")
    say()
    say("Time, wall seconds of one run (Y: one compile at its least bound, which also emits the code):")
    t = [float(r["fptaylor_wall_s"]) for r in rows if r["fptaylor_wall_s"]]
    say(f"  FPTaylor: {describe(t)}")
    for be in ("llvm", "ptx"):
        t = [float(r[f"y_{be}_wall_s"]) for r in rows if r[f"y_{be}_wall_s"]]
        p = [float(r[f"y_{be}_prover_s"]) for r in rows if r[f"y_{be}_prover_s"]]
        t1 = [float(r[f"y_{be}_threads1_wall_s"]) for r in rows if r[f"y_{be}_threads1_wall_s"]]
        g = [float(r[f"gappa_{be}_s"]) for r in rows if r[f"gappa_{be}_s"] and r[f"gappa_{be}_bound"]]
        gc = [float(r[f"gappa_{be}_check_s"]) for r in rows if r[f"gappa_{be}_check_s"]]
        say(f"  Y {be}, default: {describe(t)}; prover alone {describe(p)}")
        say(f"  Y {be}, --prove-threads=1: {describe(t1)}")
        say(f"  Gappa {be}, its own bound: {describe(g)}")
        say(f"  Gappa {be}, checking Y's least bound: {describe(gc)}")
        both = [r for r in rows if r[f"y_{be}_wall_s"] and r["fptaylor_wall_s"]]
        faster = sum(1 for r in both if float(r[f"y_{be}_wall_s"]) < float(r["fptaylor_wall_s"]))
        say(f"  Y {be} faster than FPTaylor on {faster} of {len(both)}; FPTaylor / Y: "
            f"{describe([float(r['fptaylor_wall_s']) / float(r[f'y_{be}_wall_s']) for r in both])}")
        same = [r for r in rows if r[f"y_{be}_least"] and r[f"y_{be}_threads1_least"]]
        diff = [r["id"] for r in same if r[f"y_{be}_least"] != r[f"y_{be}_threads1_least"]]
        say(f"  Y {be}: one thread found the same least bound on {len(same) - len(diff)} of {len(same)}"
            + (f"; different: {', '.join(diff)}" if diff else ""))
    say()
    say("By number of variables (Y LLVM against FPTaylor, binary64; wall seconds, medians):")
    for n in sorted({r["variables"] for r in f64}):
        sel = [r for r in f64 if r["variables"] == n]
        c = count(sel, "tighter_llvm_vs_fptaylor")
        ty = [float(r["y_llvm_wall_s"]) for r in sel if r["y_llvm_wall_s"]]
        tf = [float(r["fptaylor_wall_s"]) for r in sel if r["fptaylor_wall_s"]]
        say(f"  {n} variables, {len(sel)} benchmarks: Y tighter {c['Y']}, FPTaylor tighter {c['other']}, "
            f"within 1% {c['within 1%']}; Y {statistics.median(ty) if ty else float('nan'):.3g} s, "
            f"FPTaylor {statistics.median(tf) if tf else float('nan'):.3g} s")
    text = "\n".join(out) + "\n"
    open(os.path.join(run, "summary.txt"), "w").write(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
