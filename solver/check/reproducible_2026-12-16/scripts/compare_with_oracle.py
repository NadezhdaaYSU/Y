#!/usr/bin/env python3
"""compare_with_oracle.py HASHES DIR: checks each run record in DIR against
the oracle's hashes (oracle_hashes.py's JSON). Prints one line per record:
the record, whether each result the oracle computes is the same, and
exits 1 if any is not. sum.yrun is checked to have stopped (its terms add
to more than its @bounds) instead.
"""
import json
import sys

want = json.load(open(sys.argv[1]))
d = sys.argv[2]
bad = 0


def say(name, ok, how):
    global bad
    bad += 0 if ok else 1
    print(f"{name}: {'same as the oracle' if ok else 'DIFFERS from the oracle'} ({how})")


for name, key in [("values_native.yrun", "values"), ("values_jit.yrun", "values")]:
    r = json.load(open(f"{d}/{name}"))["result"]
    say(name, r["stdout_sha256"] == want[key]["stdout_sha256"] and r["stdout_bytes"] == want[key]["stdout_bytes"] and r["exit"] == "0",
        f"stdout {r['stdout_bytes']} bytes, exit {r['exit']}")
for name, key in [("kvalues.yrun", "kvalues"), ("kinline.yrun", "kinline")]:
    r = json.load(open(f"{d}/{name}"))["result"]
    got = [o["sha256"] for o in r["outputs"]]
    say(name, r["stopped"] == "" and got == want[key], f"{sum(a == b for a, b in zip(got, want[key]))} of 9 buffers")
r = json.load(open(f"{d}/scale.yrun"))["result"]
say("scale.yrun", r["stopped"] == "" and [o["sha256"] for o in r["outputs"]] == [want["scale"]], "buffer Y")
r = json.load(open(f"{d}/sum_big.yrun"))["result"]
outs = {o["param"]: o["sha256"] for o in r["outputs"]}
say("sum_big.yrun", r["stopped"] == "" and outs.get("OUT") == want["sum_big"], "buffer OUT, the exact total")
r = json.load(open(f"{d}/sum.yrun"))["result"]
print(f"sum.yrun: stopped {r['stopped']!r}")
bad += 0 if r["stopped"] else 1
sys.exit(1 if bad else 0)
