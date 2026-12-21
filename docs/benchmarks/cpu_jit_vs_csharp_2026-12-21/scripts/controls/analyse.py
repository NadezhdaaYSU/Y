#!/usr/bin/env python3
"""Tables for the README of the fair Y CPU JIT / C# record.

Usage: analyse.py RUN2_DIR RUN1_DIR

Reads only the two runs' summary.json and raw/*.json. The "published" column
is copied from docs/cpu_jit_vs_ryujit_all_workloads_2026-10-08.md (RyuJIT /
Y normal, ratio of separate medians; .NET 8, tiering off, one CPU) and is not
recomputed here.
"""
import json
import statistics
import sys
from pathlib import Path

run2, run1 = Path(sys.argv[1]), Path(sys.argv[2])
s2 = json.loads((run2 / "summary.json").read_text())
s1 = json.loads((run1 / "summary.json").read_text())
KERNELS = ["integer_branch", "recursive_fib", "float_recurrence", "indexed_memory", "unsigned_mix",
           "float_dot", "short_circuit", "binary_search", "string_scan", "vec_scan_append",
           "vec_dynamic_byte", "vec_dynamic_i64", "string_bulk_append", "string_scan_helper",
           "vec_scan_append_helper"]
PUBLISHED = {"integer_branch": 1.846, "recursive_fib": 2.484, "float_recurrence": 1.010, "indexed_memory": 1.572,
             "unsigned_mix": 0.998, "float_dot": 0.980, "short_circuit": 1.096, "binary_search": 0.965,
             "string_scan": 9.211, "vec_scan_append": 1.479, "vec_dynamic_byte": 1.616, "vec_dynamic_i64": 2.734,
             "string_bulk_append": 12.223, "string_scan_helper": 9.711, "vec_scan_append_helper": 1.544}
ARMS = s2["metadata"]["arms"]


def pair(key):
    v = s2["paired"].get(key)
    return f"{v['median']:.2f} ({v['low']:.2f}-{v['high']:.2f}, {v['y_faster']}/{v['pairs']})" if v else "-"


print("1. Paired C# / Y, run 2: median (lowest-highest pair, pairs Y won). Above 1: Y faster.\n")
print("| kernel | both PGO: cs10_pgo / y_pgo | neither: cs10_nopgo / y_default | each default: cs10_pgo / y_default | .NET 11: cs11_pgo / y_pgo |")
print("|---|---:|---:|---:|---:|")
for k in KERNELS:
    print(f"| {k} | {pair(f'cs10_pgo/y_pgo/{k}')} | {pair(f'cs10_nopgo/y_default/{k}')} | "
          f"{pair(f'cs10_pgo/y_default/{k}')} | {pair(f'cs11_pgo/y_pgo/{k}')} |")


def classify(key):
    v = s2["paired"][key]
    if v["low"] > 1.02:
        return "Y"
    if v["high"] < 0.98:
        return "C#"
    return "tie"


print("\nCounts (Y: every pair above 1.02; C#: every pair below 0.98; else tie):")
for c, y in [("cs10_pgo", "y_pgo"), ("cs10_nopgo", "y_default"), ("cs10_pgo", "y_default"), ("cs11_pgo", "y_pgo"), ("cs8_old", "y_pgo")]:
    got = [classify(f"{c}/{y}/{k}") for k in KERNELS]
    print(f"  {c} / {y}: Y {got.count('Y')}, tie {got.count('tie')}, C# {got.count('C#')}"
          + (f"  (C#: {[k for k, g in zip(KERNELS, got) if g == 'C#']})" if 'C#' in got else ""))

print("\n2. Published 2026-10-08 ratio against this record's paired ratio (cs10_pgo / y_pgo), and the C# StringBuilder rows.\n")
print("| kernel | published RyuJIT / Y | fair cs10_pgo / y_pgo | old C# settings today: cs8_old / y_pgo |")
print("|---|---:|---:|---:|")
for k in KERNELS:
    print(f"| {k} | {PUBLISHED[k]:.2f} | {s2['paired'][f'cs10_pgo/y_pgo/{k}']['median']:.2f} | "
          f"{s2['paired'][f'cs8_old/y_pgo/{k}']['median']:.2f} |")
t = s2["table"]
print("\nStringBuilder rows (C# only) divided by Y PGO's median of the matching kernel:")
for sb, base in [("string_scan_stringbuilder", "string_scan"), ("string_bulk_append_stringbuilder", "string_bulk_append"),
                 ("string_scan_helper_stringbuilder", "string_scan_helper")]:
    y = t[f"y_pgo/{base}"]["median_ms"]
    cells = ", ".join(f"{a} {t[f'{a}/{sb}']['median_ms'] / y:.2f}x" for a in ("cs8_old", "cs10_pgo", "cs11_pgo"))
    print(f"  {sb}: {cells}")

print("\n3. Y with a profile against Y without one (median ms, run 2):\n")
for k in KERNELS:
    d, p = t[f"y_default/{k}"]["median_ms"], t[f"y_pgo/{k}"]["median_ms"]
    print(f"  {k:24s} default {d:.4f}  pgo {p:.4f}  default/pgo {d / p:.3f}")

print("\n4. Run 1 against run 2 (median of medians, ms; only arm/kernel cells valid in both runs):\n")
worst = (1.0, None)
for a in ARMS:
    for k in KERNELS:
        x, y = s1["table"].get(f"{a}/{k}"), s2["table"].get(f"{a}/{k}")
        if x and y:
            r = x["median_ms"] / y["median_ms"]
            if abs(r - 1) > abs(worst[0] - 1):
                worst = (r, f"{a}/{k}")
cells = sum(1 for a in ARMS for k in KERNELS if f"{a}/{k}" in s1["table"] and f"{a}/{k}" in s2["table"])
print(f"  {cells} cells; largest run1/run2 difference {worst[0]:.3f} at {worst[1]}")
for a in ARMS:
    rs = [s1["table"][f"{a}/{k}"]["median_ms"] / s2["table"][f"{a}/{k}"]["median_ms"]
          for k in KERNELS if f"{a}/{k}" in s1["table"] and f"{a}/{k}" in s2["table"]]
    print(f"  {a:10s} {len(rs):2d} cells, run1/run2 from {min(rs):.3f} to {max(rs):.3f}")

print("\n5. C# allocation and collections inside the timed rounds (run 2, cs10_pgo; per process: bytes per call, gen0/1/2 counts):\n")
alloc = {}
for f in sorted((run2 / "raw").glob("*_cs10_pgo.json")):
    for item in json.loads(f.read_text())["results"]:
        calls = len(item["round_ms"]) * s2["metadata"]["calls"]
        alloc.setdefault(item["name"], []).append((item["allocated_bytes"] / calls, item["gc_collections"]))
for name, rows in alloc.items():
    per_call = statistics.median(r[0] for r in rows)
    gcs = [sum(r[1][g] for r in rows) for g in range(3)]
    print(f"  {name:34s} {per_call:12.0f} B/call  collections over 7 processes gen0 {gcs[0]} gen1 {gcs[1]} gen2 {gcs[2]}")
