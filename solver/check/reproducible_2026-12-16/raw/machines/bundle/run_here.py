#!/usr/bin/env python3
"""run_here.py OUT: run in the bundle folder, on any machine with clang, LLVM,
z3 and an NVIDIA GPU. Writes OUT/reruns.json and OUT/controls.json and each
rerun's output to OUT/rerun_*.txt.

Reruns: every record of the bundle with `Y --rerun`, as recorded and on the
other backends, optimization levels and block sizes.

Controls: the `_plain` twins (no @reproducible, so they cannot be recorded),
run directly: values_plain natively and under the JIT, kinline_plain and
scale_plain on the GPU at two block sizes. Their outputs' SHA-256 are
compared between machines afterwards; nothing here says what they should be.
"""
import hashlib
import json
import os
import subprocess
import sys
import time

OUT = os.path.abspath(sys.argv[1])
os.makedirs(OUT, exist_ok=True)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


RERUNS = [
    ("values_native.yrun", []), ("values_native.yrun", ["--jit"]), ("values_native.yrun", ["-O0"]),
    ("values_native.yrun", ["-O3"]), ("values_native.yrun", ["--jit", "-O0"]),
    ("values_jit.yrun", []), ("values_jit.yrun", ["--native"]),
]
for rec in ["kvalues", "kinline", "scale", "sum", "sum_big"]:
    for flags in [[], ["--block=128"], ["--block=1024"], ["--block=33"], ["--block=1"]]:
        RERUNS.append((rec + ".yrun", flags))
results = []
for rec, flags in RERUNS:
    t0 = time.time()
    p = subprocess.run(["./Y", "--rerun", rec] + flags, capture_output=True, text=True)
    text = p.stdout + p.stderr
    tag = (rec + " " + " ".join(flags)).strip()
    open(os.path.join(OUT, "rerun_" + tag.replace(" ", "_").replace("=", "") + ".txt"), "w").write(text)
    results.append({"record": rec, "flags": flags, "exit": p.returncode, "seconds": round(time.time() - t0, 1),
                    "same_bits": "result: the same bits" in text})
    print(f"{tag:34s} exit {p.returncode} {time.time() - t0:6.1f} s", flush=True)
json.dump(results, open(os.path.join(OUT, "reruns.json"), "w"), indent=1)

ctl = {}
p = subprocess.run(["./Y", "values_plain.ysu", "-o", "vp"], capture_output=True, text=True)
if p.returncode == 0:
    r = subprocess.run(["./vp"], capture_output=True)
    ctl["values_plain native"] = [r.returncode, hashlib.sha256(r.stdout).hexdigest()]
else:
    ctl["values_plain native"] = ["did not build", p.stdout[-500:] + p.stderr[-500:]]
p = subprocess.run(["./Y", "values_plain.ysu", "--jit"], capture_output=True)
marker = b"Running main...\n"
ctl["values_plain jit"] = [p.returncode, hashlib.sha256(p.stdout.split(marker, 1)[1]).hexdigest() if marker in p.stdout else "no output"]
subprocess.run(["gcc", "-O1", "-o", "launch", "launch.c", "-ldl"], check=True)


def outs9(n):
    a = []
    for k in range(9):
        a += [f"z:{n * (8 if k >= 5 else 4)}", f"o:o{k}.bin"]
    return a


for block in [256, 128]:
    n = 200000
    grid = (n + block - 1) // block
    subprocess.run(["./Y", "kinline_plain.ysu", "--emit-ptx", "-o", "kinline_plain.ptx"], capture_output=True, check=True)
    r = subprocess.run(["./launch", "kinline_plain.ptx", "inline_values", str(grid), "1", "1", str(block), "1", "1",
                        "f:x.bin", "f:y.bin", "f:k.bin", "f:xd.bin", "f:yd.bin"] + outs9(n) + [f"s:{n}"], capture_output=True, text=True)
    ctl[f"kinline_plain block {block}"] = [r.returncode, r.stderr.strip()] + ([sha(f"o{k}.bin") for k in range(9)] if r.returncode == 0 else [])
    n = 1000000
    grid = (n + block - 1) // block
    subprocess.run(["./Y", "scale_plain.ysu", "--emit-ptx", "-o", "scale_plain.ptx"], capture_output=True, check=True)
    r = subprocess.run(["./launch", "scale_plain.ptx", "scale", str(grid), "1", "1", str(block), "1", "1",
                        "f:terms.bin", f"z:{4 * n}", "o:sp.bin", f"s:{n}"], capture_output=True, text=True)
    ctl[f"scale_plain block {block}"] = [r.returncode, r.stderr.strip()] + ([sha("sp.bin")] if r.returncode == 0 else [])
json.dump(ctl, open(os.path.join(OUT, "controls.json"), "w"), indent=1)
print(json.dumps(ctl, indent=1))
