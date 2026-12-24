"""Runs kernels.ptx on the GPU: `buffers` over the inputs of buffers.c, `all`
over every F32 argument, `text` over 4,000,000 texts of each type.
usage: gpu_bits.py buffers|all|text [N]"""
import ctypes
import sys

import numpy as np
from cuda import Gpu

what = sys.argv[1]
if what == "all":
    g, n = Gpu("kernels.ptx"), 1 << 20
    out = np.zeros(n, np.uint64)
    s = g.buffer(out)
    for f in ("exp", "log", "sin", "cos", "sqrt"):
        g.run("all_" + f, [s, ctypes.c_int(n)], n)
        g.read(s, out)
        print(f"{f}: all 2^32 F32 arguments on the GPU, sum {int(out.sum(dtype=np.uint64)):016x}", flush=True)
elif what == "buffers":
    n = int(sys.argv[2])
    g = Gpu("kernels.ptx")
    print("GPU:", g.name)
    for f, args in (("exp", "x"), ("log", "x"), ("sin", "x"), ("cos", "x"), ("pow", "xy"), ("sqrt", "x"), ("fma", "xyz"), ("powf", "xy"), ("fmaf", "xyz")):
        t = np.float32 if f in ("powf", "fmaf") else np.float64
        bufs = [g.buffer(np.fromfile(f"{f}.{p}", t)) for p in args]
        out = np.zeros(n, t)
        o = g.buffer(out)
        g.run("k_" + f, [*bufs, o, ctypes.c_int(n)], n)
        g.read(o, out)
        out.tofile(f + ".gpu")
        for b in (*bufs, o):
            g.l.cuMemFree_v2(b)
else:
    rng, n = np.random.default_rng(1), 4_000_000
    q = rng.integers(0, 2**64, n, dtype=np.uint64)
    k = rng.integers(0, 6, n)
    few = (rng.integers(0, 10**6, n).astype(np.float64) * 10.0 ** rng.integers(-20, 20, n)).view(np.uint64)
    two = (rng.integers(0, 2047, n).astype(np.uint64) << np.uint64(52)) + rng.integers(0, 3, n).astype(np.uint64)
    tiny = (q >> np.uint64(12)) >> rng.integers(0, 52, n).astype(np.uint64)
    whole = (rng.integers(0, 2**62, n) >> rng.integers(0, 62, n)).astype(np.float64).view(np.uint64)
    x = np.select([k < 2, k == 2, k == 3, k == 4], [q, few, two, tiny], whole)
    x ^= rng.integers(0, 2, n).astype(np.uint64) << np.uint64(63)
    f = rng.integers(0, 2**32, n, dtype=np.uint32)
    g, cpu = Gpu("hashgpu.ptx"), ctypes.CDLL("./libhash.so")
    for name, a, t in (("64", x, ctypes.c_uint64), ("32", f, ctypes.c_uint32)):
        out = np.zeros(n, np.uint64)
        h = g.buffer(out)
        g.run("t" + name, [g.buffer(a), h, ctypes.c_int(n)], n, 250)
        g.read(h, out)
        host = np.zeros(n, np.uint64)
        cpu.many(int(name), ctypes.c_long(n), a.ctypes.data_as(ctypes.c_void_p), host.ctypes.data_as(ctypes.c_void_p))
        print(f"text of F{name}: {n} values, {int((host != out).sum())} differ between the CPU and the GPU")
