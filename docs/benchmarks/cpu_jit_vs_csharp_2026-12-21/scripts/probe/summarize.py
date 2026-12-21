"""Summarize the C# probe: per kernel and arm, the median over rounds of each
process's median (ms per call), the minimum over rounds of each process's
minimum, JIT compiles seen during timing, and each kernel's last JIT tier in
the default arm. The Y column is the published 2026-10-08 "Y normal" median
(docs/cpu_jit_vs_ryujit_all_workloads_2026-10-08.md), NOT rerun with this probe."""
import glob, os, re, statistics, sys

O = sys.argv[1]
Y = {"integer_branch": 0.708031, "recursive_fib": 0.154563, "float_recurrence": 1.425498,
     "indexed_memory": 0.109822, "unsigned_mix": 0.571519, "float_dot": 0.098231,
     "short_circuit": 2.246555, "binary_search": 1.860434, "string_scan": 0.038327,
     "vec_scan_append": 0.064214, "vec_dynamic_byte": 0.064140, "vec_dynamic_i64": 0.040775,
     "string_bulk_append": 0.029492, "string_scan_helper": 0.036789, "vec_scan_append_helper": 0.061916}
OLD_CS = {"integer_branch": 1.307292, "recursive_fib": 0.383958, "float_recurrence": 1.439791,
          "indexed_memory": 0.172652, "unsigned_mix": 0.570414, "float_dot": 0.096230,
          "short_circuit": 2.462689, "binary_search": 1.795827, "string_scan": 0.353015,
          "vec_scan_append": 0.094949, "vec_dynamic_byte": 0.103651, "vec_dynamic_i64": 0.111461,
          "string_bulk_append": 0.360473, "string_scan_helper": 0.357248, "vec_scan_append_helper": 0.095615}
METHOD = {"integer_branch": "IntegerBranch", "recursive_fib": "RecursiveFib", "float_recurrence": "FloatRecurrence",
          "indexed_memory": "IndexedMemory", "unsigned_mix": "UnsignedMix", "float_dot": "FloatDot",
          "short_circuit": "ShortCircuit", "binary_search": "BinarySearch", "string_scan": "StringScan",
          "string_scan_tostring": "StringScanToString", "vec_scan_append": "VecScanAppend",
          "vec_dynamic_byte": "VecDynamicByte", "vec_dynamic_i64": "VecDynamicI64",
          "string_bulk_append": "StringBulkAppend", "string_bulk_append_tostring": "StringBulkAppendToString",
          "string_scan_helper": "StringScanHelper", "vec_scan_append_helper": "VecScanAppendHelper"}

data = {}   # (arm, kernel) -> list of (median, min, jit_during)
runtimes = {}
for path in sorted(glob.glob(os.path.join(O, "out_*.txt"))):
    _, rnd, mode, tfm = os.path.basename(path)[:-4].split("_", 3)
    arm = f"{mode}_{tfm}"
    for line in open(path):
        if line.startswith("runtime "):
            runtimes[arm] = line.split(" ", 1)[1].strip()
        m = re.match(r"(\S+) min_ms (\S+) median_ms (\S+) warm_calls (\d+) jit_during_timing (\d+)", line)
        if m:
            data.setdefault((arm, m[1]), []).append((float(m[3]), float(m[2]), int(m[5])))

arms = ["old_net8.0", "default_net8.0", "old_net10.0", "default_net10.0", "old_net11.0", "default_net11.0"]
print("runtimes:", {a: runtimes.get(a) for a in arms})
kernels = list(METHOD)
print("\nmedian of per-process medians, ms per call (3 processes each)")
print(f"{'kernel':30s}" + "".join(f"{a:>17s}" for a in arms) + f"{'Y 10-08':>10s}{'C# 10-08':>10s}")
for k in kernels:
    row = f"{k:30s}"
    for a in arms:
        v = data.get((a, k))
        row += f"{statistics.median(x[0] for x in v):17.4f}" if v else f"{'-':>17s}"
    row += f"{Y[k]:10.4f}{OLD_CS[k]:10.4f}" if k in Y else f"{'':10s}{'':10s}"
    print(row)

print("\nJIT compiles during timing windows (sum over processes), any nonzero listed:")
bad = [(a, k, sum(x[2] for x in v)) for (a, k), v in sorted(data.items()) if sum(x[2] for x in v)]
print(bad or "none")

print("\nlast JIT tier of each kernel in each default process:")
for path in sorted(glob.glob(os.path.join(O, "jit_*_default_*.txt"))):
    last = {}
    for line in open(path):
        m = re.search(r"Program:(\w+)\(.*?\[(.*?)(, IL size|$)", line)
        if m:
            last[m[1]] = m[2]
    notfull = {k: last.get(METHOD[k]) for k in kernels if not (last.get(METHOD[k], "").startswith("Tier1 "))}
    print(os.path.basename(path), "all Tier1 (not OSR)" if not notfull else notfull)

print("\nC# speed-up from the old setting to the default setting (old median / default median):")
for k in kernels:
    row = f"{k:30s}"
    for t in ["net8.0", "net10.0", "net11.0"]:
        o, d = data.get((f"old_{t}", k)), data.get((f"default_{t}", k))
        if o and d:
            row += f"{t:>9s} {statistics.median(x[0] for x in o) / statistics.median(x[0] for x in d):6.2f}x"
    print(row)

print("\nEstimated C# / Y with the published Y medians (above 1 favours Y). 'old 8' = this probe's old setting;")
print("'best C#' = the fastest default arm, with the ToString kernels standing in for string_scan/string_bulk_append:")
for k in Y:
    o = statistics.median(x[0] for x in data[("old_net8.0", k)])
    alt = {"string_scan": "string_scan_tostring", "string_bulk_append": "string_bulk_append_tostring"}.get(k, k)
    best = min(statistics.median(x[0] for x in data[(f"default_{t}", kk)])
               for t in ["net8.0", "net10.0", "net11.0"] for kk in {k, alt})
    print(f"{k:30s} published {OLD_CS[k] / Y[k]:6.2f}x   old 8 {o / Y[k]:6.2f}x   best C# {best / Y[k]:6.2f}x")
