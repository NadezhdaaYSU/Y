#!/usr/bin/env python3
"""For each tiered C# process, check in the JIT log (compile order) that every
kernel method's last compile comes before the first compile of the method of
the kernel timed after it. A Tier1 compile that finished after its kernel's
timing ended would show up after the next kernel's first compile.
Usage: order_check.py RUN_DIR"""
import json, re, sys
from pathlib import Path
run = Path(sys.argv[1])
ORDER = ["IntegerBranch", "RecursiveFib", "FloatRecurrence", "IndexedMemory", "UnsignedMix", "FloatDot",
         "ShortCircuit", "BinarySearch", "StringScan", "VecScanAppend", "VecDynamicByte", "VecDynamicI64",
         "StringBulkAppend", "StringScanHelper", "VecScanAppendHelper", "StringScanStringBuilder",
         "StringBulkAppendStringBuilder", "StringScanHelperStringBuilder"]
bad = checked = 0
for log in sorted((run / "jit").glob("*.txt")):
    arm = log.stem.split("_", 1)[1]
    if arm not in ("cs10_pgo", "cs11_pgo"):
        continue
    first, last = {}, {}
    for n, line in enumerate(log.read_text().splitlines()):
        m = re.search(r"JIT compiled Program:(\w+)\(", line)
        if m:
            first.setdefault(m[1], n)
            last[m[1]] = n
    for a, b in zip(ORDER, ORDER[1:]):
        checked += 1
        if last[a] > first[b]:
            bad += 1
            print(f"{log.name}: {a} last compiled at line {last[a]}, after {b} first compiled at {first[b]}")
print(f"{checked} kernel pairs checked, {bad} out of order")
sys.exit(1 if bad else 0)
