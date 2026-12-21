#!/usr/bin/env python3
"""Show that the fair runner's output checks and drop rules can fail.

Usage: tamper_check.py REPO RUN_DIR

Loads tools/benchmark_cpu_jit_fair.py from REPO, re-checks every saved record
of RUN_DIR as it is (it must give the same kept samples and no drops), then
checks copies broken in one way each: every break must be refused (an error)
or dropped (a C# sample left out, with the reason). Prints one line per case
and exits 1 if any break got through.
"""
import copy
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

repo, run = Path(sys.argv[1]), Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("fair", repo / "tools" / "benchmark_cpu_jit_fair.py")
fair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fair)
summary = json.loads((run / "summary.json").read_text())
calls = summary["metadata"]["calls"]
module, refs = fair.load_references(calls)

records = sorted(p.stem for p in (run / "raw").glob("*.json"))
same = 0
for tag in records:
    arm = tag.split("_", 1)[1]
    record = json.loads((run / "raw" / f"{tag}.json").read_text())
    kept, drops, _ = fair.check(module, refs, record, arm, tag, run)
    if drops:
        sys.exit(f"untouched {tag} dropped {drops}")
    same += 1
print(f"untouched: {same} of {len(records)} records pass with no drops")

failures = 0


def case(name, tag, edit_record=None, edit_log=None):
    """Check a broken copy of record TAG; it must raise or drop."""
    global failures
    arm = tag.split("_", 1)[1]
    record = json.loads((run / "raw" / f"{tag}.json").read_text())
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        (scratch / "jit").mkdir()
        log = run / "jit" / f"{tag}.txt"
        if log.exists():
            shutil.copy(log, scratch / "jit" / f"{tag}.txt")
        if edit_record:
            record = copy.deepcopy(record)
            edit_record(record)
        if edit_log:
            path = scratch / "jit" / f"{tag}.txt"
            path.write_text(edit_log(path.read_text()))
        try:
            _, drops, _ = fair.check(module, refs, record, arm, tag, scratch)
        except (ValueError, KeyError) as error:
            print(f"refused  {name}: {error}")
            return
    if drops:
        print(f"dropped  {name}: {drops[0]['kernel']}: {'; '.join(drops[0]['reasons'])}")
    else:
        failures += 1
        print(f"MISSED   {name}")


def item(record, name):
    return next(i for i in record["results"] if i["name"] == name)


def bump_int(name, index=0):
    def edit(record):
        outputs = item(record, name)["outputs"]
        outputs[index] = str(int(outputs[index]) + 1)
    return edit


def scale_float(name, factor):
    def edit(record):
        outputs = item(record, name)["outputs"]
        outputs[0] = outputs[0] * factor
    return edit


case("Y integer_branch output + 1", "0_y_default", bump_int("integer_branch"))
case("C# recursive_fib last output + 1", "0_cs10_pgo", bump_int("recursive_fib", calls - 1))
case("C# StringBuilder row output + 1 (checked against its ToString twin's reference)",
     "0_cs10_pgo", bump_int("string_scan_stringbuilder"))
case("Y float_recurrence output times (1 + 1e-11)", "0_y_pgo", scale_float("float_recurrence", 1 + 1e-11))
case("C# float_dot output times (1 - 1e-11)", "0_cs11_pgo", scale_float("float_dot", 1 - 1e-11))
case("Y indexed_memory memory hash changed", "0_y_pgo",
     lambda r: item(r, "indexed_memory").__setitem__("memory_hash", "0" * 16))
case("C# short_circuit counters changed", "0_cs8_old",
     lambda r: item(r, "short_circuit").__setitem__("counters", [c + 1 for c in item(r, "short_circuit")["counters"]]))
case("Y one kernel missing", "0_y_default", lambda r: r["results"].pop())
case("C# one output missing", "0_cs10_nopgo", lambda r: item(r, "binary_search")["outputs"].pop())
case("C# 1 JIT compile while timed", "0_cs10_nopgo",
     lambda r: item(r, "unsigned_mix").__setitem__("jit_during_timing", 1))
case("C# warmup capped", "0_cs8_old", lambda r: item(r, "float_dot").__setitem__("warm_capped", True))
case("C# tiered: last JIT log line for IntegerBranch made Tier1-OSR", "0_cs10_pgo",
     edit_log=lambda text: text + "   1: JIT compiled Program:IntegerBranch(long,long) [Tier1-OSR @0x31 with Synthesized PGO, IL size=55, code size=123]\n")
print(f"{failures} break(s) got through")
sys.exit(1 if failures else 0)
