"""Y's float functions against CUDA's own on the GPU, in turn, `ROUNDS`
rounds; the least time counts. usage: speed_gpu.py ROUNDS"""
import ctypes
import subprocess
import sys

import numpy as np
from cuda import Gpu

rounds, n = int(sys.argv[1]), 1 << 16
names = [f + s for f in ("none", "exp", "log", "sin", "cos", "pow", "sqrt") for s in ("", "f")]


def state():
    q = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,temperature.gpu,power.draw,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    running = [p for p in ("sober", "steam") if subprocess.run(["pgrep", "-x", p], capture_output=True).returncode == 0]
    return f"# {q}; running: {', '.join(running) or 'no game'}"


g = Gpu("speed_y.ptx")
other = g.load("speed_cuda.ptx")
out = np.zeros(n, np.uint64)
s = g.buffer(out)
least, sums = {}, {}
print("GPU:", g.name)
print(state(), flush=True)
for r in range(rounds):
    for f in names:
        order = (("Y", g.m), ("CUDA", other)) if r % 2 == 0 else (("CUDA", other), ("Y", g.m))
        for who, module in order:
            t = g.run("s_" + f, [s, ctypes.c_int(n)], n, 256, module)
            least[f, who] = min(t, least.get((f, who), 1e9))
            if r == 0:
                g.read(s, out)
                sums[f, who] = int(out.sum(dtype=np.uint64))
    print(state(), flush=True)
# How often CUDA's result is not the rounded one, on 2^22 more arguments of the
# same kind. Y's is (the other programs of this record).
wrong, count, rng = {}, 1 << 22, np.random.default_rng(2)
mine = g.load("kernels.ptx")
for f in names[2:]:
    t, word, bits, bias = (np.float32, np.uint32, 23, 127) if f.endswith("f") else (np.float64, np.uint64, 52, 1023)
    low = lambda: rng.integers(0, 1 << bits, count, dtype=np.uint64)
    sign = lambda: rng.integers(0, 2, count, dtype=np.uint64) << np.uint64(8 * t().nbytes - 1)
    power = lambda lo: rng.integers(bias + lo, bias + lo + 8, count, dtype=np.uint64) << np.uint64(bits)
    x = low() | power(-3)
    if f[:3] in ("exp", "sin", "cos"):
        x |= sign()
    y = low() | power(-5) | sign()
    xs, ys = (g.buffer(v.astype(word)) for v in (x, y))
    r = [np.zeros(count, word), np.zeros(count, word)]
    o = g.buffer(r[0])
    g.run("k_" + f, [xs, *([ys] if f.startswith("pow") else []), o, ctypes.c_int(count)], count, 256, mine)
    g.read(o, r[0])
    g.run("b_" + f, [xs, ys, o, ctypes.c_int(count)], count, 256, other)
    g.read(o, r[1])
    wrong[f] = int((r[0] != r[1]).sum())
    for b in (xs, ys, o):
        g.l.cuMemFree_v2(b)
calls = n * 4096
for f in names:
    a, b = (least[f, w] / calls * 1e12 for w in ("Y", "CUDA"))
    same = "the same sum" if sums[f, "Y"] == sums[f, "CUDA"] else "other bits"
    if f in wrong:
        same += f"; CUDA rounds {wrong[f]} of {count} wrongly"
    print(f"{f:6} Y {a:9.2f} ps  CUDA {b:9.2f} ps per call, {b / a:6.3f} times as fast; {same}")
