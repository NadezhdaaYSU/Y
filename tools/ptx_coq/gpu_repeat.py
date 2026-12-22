#!/usr/bin/env python3
"""Launch the kernels `driver_block races` wrote again and again, and count
wrong answers.

    gpu_repeat.py DIR EMITTED_SECONDS CHANGED_SECONDS [NAME...]

Each kernel runs for that many seconds: the emitted GEMMs for the first
number, the ones with one line changed for the second.  Launches go out in
batches of 1024 over 16 streams, so many are on the GPU at once and blocks of
different launches share its cores.  Before that, 4096 launches go out one at
a time, each finished before the next, which is how a test would do it.  Four sets of inputs take turns, and every
output is filled with 0xa5 (or its start value, where the kernel adds) before
each batch: bytes left in shared memory or in C by an earlier launch are then
wrong bytes, not right ones.

Every byte of every C is compared with the matrix product, from the driver.
What must hold:
  an emitted GEMM, or a changed one Coq accepts:  never a wrong launch
  a changed one Coq refuses:                      nothing; it has a race
Writes DIR/repeat.tsv (wrong launches in the first batch are also counted by
themselves: a race that shows only in a cold start is not one in N) and exits 1 if the first line is broken.

Needs numpy.  The driver compiles the PTX.
"""
import ctypes
import glob
import json
import os
import sys
import time

import numpy as np

BATCH, STREAMS, ALONE = 1024, 16, 4


def check(result, what):
    if result != 0:
        raise RuntimeError(f"{what} failed with CUresult {result}")


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    root, emitted_s, changed_s, only = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4:]
    cases = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(root, "*.json")))]
    cases = [c for c in cases if not only or c["name"] in only]
    if not cases:
        sys.exit("no cases")
    cases.sort(key=lambda c: (not c["emitted"], c["name"]))

    cuda = ctypes.CDLL("libcuda.so.1")
    u64, size_t, vp = ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p
    cuda.cuLaunchKernel.argtypes = [vp] + [ctypes.c_uint] * 7 + [vp, vp, vp]
    cuda.cuMemcpyDtoDAsync_v2.argtypes = [u64, u64, size_t, vp]
    cuda.cuMemsetD8_v2.argtypes = [u64, ctypes.c_ubyte, size_t]
    cuda.cuMemcpyDtoH_v2.argtypes = [vp, u64, size_t]
    cuda.cuMemcpyHtoD_v2.argtypes = [u64, vp, size_t]
    cuda.cuMemFree_v2.argtypes = [u64]
    check(cuda.cuInit(0), "cuInit")
    dev = ctypes.c_int()
    check(cuda.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
    name = ctypes.create_string_buffer(256)
    check(cuda.cuDeviceGetName(name, 256, dev), "cuDeviceGetName")
    version = ctypes.c_int()
    check(cuda.cuDriverGetVersion(ctypes.byref(version)), "cuDriverGetVersion")
    ctx = vp()
    check(cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
    check(cuda.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
    streams = []
    for _ in range(STREAMS):
        s = vp()
        check(cuda.cuStreamCreate(ctypes.byref(s), 0), "cuStreamCreate")
        streams.append(s)

    def alloc(size):
        p = u64()
        check(cuda.cuMemAlloc_v2(ctypes.byref(p), size_t(size)), "cuMemAlloc")
        return p.value

    rows = [f"# {name.value.decode()}, driver API version {version.value}",
            "name\tcoq\tlaunches\twrong launches\twrong words\twrong in the first batch\tlaunched alone\twrong alone\tseconds"]
    broken = 0
    for c in cases:
        n = c["name"]
        read = lambda ext: open(os.path.join(root, n + ext), "rb").read()
        image = read(".ptx") + b"\0"
        mod, fn = vp(), vp()
        check(cuda.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(image)), f"{n}: cuModuleLoadData")
        check(cuda.cuModuleGetFunction(ctypes.byref(fn), mod, c["kernel"].encode()), "cuModuleGetFunction")
        sets = c["sets"]
        want = [np.frombuffer(read(f".{q}.want"), np.int32) for q in range(sets)]
        size = want[0].nbytes
        if len({w.tobytes() for w in want}) != sets:
            sys.exit(f"{n}: two input sets have one answer")
        ins = {}
        for q in range(sets):
            for x in "ABC":
                data = read(f".{q}.{x}.in")
                ins[q, x] = alloc(len(data))
                check(cuda.cuMemcpyHtoD_v2(ins[q, x], data, len(data)), "cuMemcpyHtoD")
        out = alloc(size * BATCH)
        # A stream's launches follow one another: they take different inputs.
        turn = [(i // STREAMS + i) % sets for i in range(BATCH)]
        expect = np.stack([want[q] for q in turn])
        host = np.empty_like(expect)
        keep, packs = [], []
        for i in range(BATCH):
            v = [u64(ins[turn[i], "A"]), u64(ins[turn[i], "B"]), u64(out + size * i)]
            packs.append((vp * 3)(*[ctypes.cast(ctypes.pointer(x), vp) for x in v]))
            keep.append(v)
        shape = [*c["grid"], *c["block"], c["smem"]]
        launch, copy = cuda.cuLaunchKernel, cuda.cuMemcpyDtoDAsync_v2
        def batch(alone):
            """1024 launches: how many were wrong, and in how many words."""
            if not c["adds"]:
                check(cuda.cuMemsetD8_v2(out, 0xA5, size * BATCH), "cuMemsetD8")
            r = 0
            for i in range(BATCH):
                s = streams[0 if alone else i % STREAMS]
                if c["adds"]:
                    r |= copy(out + size * i, ins[turn[i], "C"], size, s)
                r |= launch(fn, *shape, s, packs[i], None)
                if alone:
                    r |= cuda.cuStreamSynchronize(s)
            check(r, f"{n}: a launch")
            check(cuda.cuCtxSynchronize(), f"{n}: the kernels")
            check(cuda.cuMemcpyDtoH_v2(host.ctypes.data, out, size * BATCH), "cuMemcpyDtoH")
            if np.array_equal(host, expect):
                return 0, 0
            bad = host != expect
            return int(bad.any(axis=1).sum()), int(bad.sum())

        start = time.monotonic()
        alone = sum(batch(True)[0] for _ in range(ALONE))
        launches = wrong = words = first = 0
        seconds = emitted_s if c["emitted"] else changed_s
        while launches == 0 or time.monotonic() - start < seconds:
            w, k = batch(False)
            first = first if launches else w
            launches += BATCH
            wrong += w
            words += k
        took = time.monotonic() - start
        rows.append(f"{n}\t{c['coq']}\t{launches}\t{wrong}\t{words}\t{first}\t{ALONE * BATCH}\t{alone}\t{took:.1f}")
        if not c["coq"].startswith("refused") and (wrong or alone or c["coq"] != "accepted"):
            broken += 1
            print(f"BROKEN {rows[-1]}")
        for p in [*ins.values(), out]:
            check(cuda.cuMemFree_v2(p), "cuMemFree")
        check(cuda.cuModuleUnload(mod), "cuModuleUnload")
        with open(os.path.join(root, "repeat.tsv"), "w") as f:
            f.write("\n".join(rows) + "\n")
    split = [r.split("\t") for r in rows[2:]]
    must = [r for r in split if not r[1].startswith("refused")]
    may = [r for r in split if r[1].startswith("refused")]
    total = lambda rs, k: sum(int(r[k]) for r in rs)
    print(f"{name.value.decode()}: {len(must)} kernels Coq accepts, {total(must, 2) + total(must, 6)} launches, "
          f"{total(must, 3) + total(must, 7)} wrong; {len(may)} it refuses, {total(may, 2) + total(may, 6)} launches, "
          f"{total(may, 3) + total(may, 7)} wrong, {sum(int(r[3]) + int(r[7]) == 0 for r in may)} of the {len(may)} never seen wrong, "
          f"{sum(int(r[7]) == 0 for r in may)} not seen wrong in {ALONE * BATCH} launches one at a time")
    sys.exit(1 if broken else 0)


if __name__ == "__main__":
    main()
