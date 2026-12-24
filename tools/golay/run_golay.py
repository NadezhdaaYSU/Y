"""Run the Golay searches natively and on the GPU and compare with known counts.

    run_golay.py METHOD WHERE N_LO N_HI D [options]

METHOD is `plain` (golay_search.ysu, from both ends inwards, lengths up to
100), `hv` (golay_hv.ysu, the quad method of Borwein and Ferguson walked one
quad at a time, lengths up to 126), `elim` (golay_elim.ysu, the same method
with Gaussian elimination, lengths up to 126) or `aff` (golay_aff.ysu, the
same walk keeping the solutions V as an affine set, and on the GPU splitting
heavy prefixes into slices; lengths up to 126). WHERE is `cpu` (native, through
LLVM) or `gpu` (one thread per prefix). Lengths N_LO .. N_HI (even), prefixes of depth D (cut to what the
length allows). Options:

    --jobs J      cpu: split the prefixes of each length over J processes
    --chunk C     gpu: at most C threads per launch (default 2^22)
    --launch-times T
                  gpu: also print each launch that took T seconds or more
                  (its first prefix, its thread count, its time); a launch
                  ends when its slowest thread does
    --budget B    aff on the gpu: a thread gives up after B units (8 per V
                  solution, 1 per sign word tested; default 2^16, below 2^30)
                  and its prefix is run again deeper or in more slices
    --split K     aff on the gpu: a prefix that gave up runs again as its
                  2^K children (K levels deeper), down to subtrees of 16
                  complete H, then with 2^K times as many V slices or S
                  slices each time (default 6), at most --chunk slices in
                  all; past that, with 16 times the budget each time
    --prefixes A:B
                  aff on the gpu, one length: only prefixes A .. B-1 of
                  depth D; the line then gives the packed sum of that part
                  (parts add like prefixes; the known count is not asked)

Prints one line per length: n, the number of ordered Golay pairs, the packed
sum in hex, the known count where there is one, and the time; and a GPU line
naming the card and what else held the GPU. The compiler is the repository's
target/release/Y, built from the current sources; each run compiles into a
fresh folder.

Known counts: OEIS A208924 (ordered pairs, lengths 1 to 80, from Dokovic 1998
and Borwein and Ferguson 2004; their length-80 count comes from composition,
their search there was restricted). Every length up to 126 not of the form
2^a 10^b 26^c has no pair: Eliahou, Kervaire and Saffari (1990) for lengths
with a prime factor 3 mod 4, and searches for 34, 50, 58, 68, 74 and 82 (Andres
1977, James 1987, Borwein and Ferguson 2004). Lengths 100 and 104 have pairs;
no complete count of them is known to this script; 106, 116 and 122 are open
here (2026 preprints claim none).
"""

import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
# A test runs this with Y_BIN set to Cargo's own build of the compiler and
# Y_GOLAY_PROFILE to a hardware profile it pinned; by hand, the release build
# and the repository's profile (if there is one).
YBIN = Path(os.environ.get("Y_BIN") or REPO / "target" / "release" / "Y")
PROFILE = Path(os.environ.get("Y_GOLAY_PROFILE") or REPO / ".ysu_hw_profile")

A208924 = {1: 4, 2: 8, 4: 32, 8: 192, 10: 128, 16: 1536, 20: 1088, 26: 64, 32: 15360,
           40: 9728, 52: 512, 64: 184320, 80: 102912}
EXIST = {1, 2, 4, 8, 10, 16, 20, 26, 32, 40, 52, 64, 80, 100, 104}
OPEN = {106, 116, 122}
M64 = (1 << 64) - 1

METHODS = {
    "plain": dict(files=("golay_bits.ysu", "golay_search.ysu", "golay_cpu.ysu", "golay_gpu.ysu"),
                  cpu="golay_cpu.ysu", gpu="golay_gpu.ysu", kernel="golay_search", bits=20,
                  factor=4, nmax=100, depth=lambda n, d: min(d, n // 2),
                  prefixes=lambda dd: 2 * 8 ** (dd - 1), base_arg=False, stride=False),
    "hv": dict(files=("golay_bits.ysu", "golay_hv.ysu", "golay_hv_cpu.ysu", "golay_hv_gpu.ysu"),
               cpu="golay_hv_cpu.ysu", gpu="golay_hv_gpu.ysu", kernel="golay_hv", bits=32,
               factor=8, nmax=126, depth=lambda n, d: min(d, n // 2 - 1),
               prefixes=lambda dd: 4 ** dd, base_arg=True, stride=True),
    "elim": dict(files=("golay_bits.ysu", "golay_hv.ysu", "golay_elim.ysu", "golay_elim_cpu.ysu", "golay_elim_gpu.ysu"),
                 cpu="golay_elim_cpu.ysu", gpu="golay_elim_gpu.ysu", kernel="golay_elim", bits=32,
                 factor=8, nmax=126, depth=lambda n, d: min(d, n // 2 - 1),
                 prefixes=lambda dd: 2 ** dd, base_arg=True, stride=True),
    "aff": dict(files=("golay_bits.ysu", "golay_hv.ysu", "golay_elim.ysu", "golay_aff.ysu", "golay_aff_cpu.ysu",
                       "golay_aff_gpu.ysu"),
                cpu="golay_aff_cpu.ysu", gpu="golay_aff_gpu.ysu", kernel="golay_aff", bits=32,
                factor=8, nmax=126, depth=lambda n, d: min(d, n // 2 - 1),
                prefixes=lambda dd: 2 ** dd, base_arg=True, stride=True),
}


def known(n):
    if n in A208924:
        return A208924[n]
    if n in OPEN or n in EXIST:
        return None
    return 0


def compile_y(folder, args):
    out = subprocess.run([str(YBIN), *args], cwd=folder, capture_output=True, text=True, timeout=1200)
    text = out.stdout + out.stderr
    lines = text.splitlines()
    errs = [l + (" " + lines[i + 1].strip() if i + 1 < len(lines) else "")
            for i, l in enumerate(lines) if "[!]" in l or "rror" in l]
    if out.returncode != 0 or errs or "Compilation Successful" not in text:
        raise SystemExit("compile failed:\n" + "\n".join(errs or text.splitlines()[-20:]))


def fresh_folder(meth):
    folder = Path(tempfile.mkdtemp(prefix="golay_"))
    for name in meth["files"]:
        shutil.copy(HERE / name, folder / name)
    if PROFILE.exists():
        shutil.copy(PROFILE, folder / ".ysu_hw_profile")
    return folder


def set_returns(path, values):
    text = path.read_text()
    for fn, value in values.items():
        i = text.index(f"fn {fn}() -> ")
        j = text.index("return ", i)
        k = text.index(";", j)
        text = text[:j] + f"return {value}" + text[k:]
    path.write_text(text)


class Sum:
    """Packed values added the way the host must: counts exactly, checksums modulo 2^(64-bits)."""

    def __init__(self, bits):
        self.bits = bits
        self.count = 0
        self.check = 0

    def add(self, packed):
        self.count += packed & ((1 << self.bits) - 1)
        self.check = (self.check + (packed >> self.bits)) & ((1 << (64 - self.bits)) - 1)

    def packed(self):
        return ((self.check << self.bits) + self.count) & M64


def report(meth, n, s, seconds, extra=""):
    if s.count >= (1 << s.bits):
        print(f"{n:4d} COUNT {s.count} DOES NOT FIT THE PACKING", flush=True)
        return False
    count = meth["factor"] * s.count
    want = known(n)
    verdict = "-" if want is None else ("ok" if want == count else "WRONG")
    shown = want if want is not None else "?"
    print(f"{n:4d} {count:9d} {s.packed():016x} known={shown:>7} {verdict:5s} {seconds:10.2f} s{extra}", flush=True)
    return verdict != "WRONG"


def job_folder(folder, meth, name, settings):
    sub = folder / name
    sub.mkdir()
    for f in meth["files"]:
        shutil.copy(folder / f, sub / f)
    if (folder / ".ysu_hw_profile").exists():
        shutil.copy(folder / ".ysu_hw_profile", sub / ".ysu_hw_profile")
    set_returns(sub / meth["cpu"], settings)
    compile_y(sub, [meth["cpu"], "-o", "run"])
    return sub


def run_cpu_strided(meth, n_lo, n_hi, d, jobs):
    """One program per process for all lengths; process j takes prefixes j, j + jobs, ...
    A length's time runs from when the previous length was finished by every
    process to when this one is (the processes drift apart, so it is approximate)."""
    folder = fresh_folder(meth)
    procs = []
    try:
        return strided_in(folder, meth, n_lo, n_hi, d, jobs, procs)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()
        shutil.rmtree(folder, ignore_errors=True)


def strided_in(folder, meth, n_lo, n_hi, d, jobs, procs):
    import queue
    import threading

    subs = [job_folder(folder, meth, f"j{j}", {"n_lo": n_lo, "n_hi": n_hi, "d_fix": d, "pre_lo": j,
                                               "pre_hi": -1, "pre_step": jobs}) for j in range(jobs)]
    events = queue.Queue()

    def reader(j, proc):
        words = []
        for line in proc.stdout:
            words += line.split()
            while len(words) >= 3:
                events.put((j, int(words[0]), (int(words[1]) << 32) | int(words[2]), time.perf_counter()))
                words = words[3:]
        events.put((j, None, proc.wait(), time.perf_counter()))

    t0 = time.perf_counter()
    for p in subs:
        procs.append(subprocess.Popen([str(p / "run")], stdout=subprocess.PIPE, text=True))
    for j, p in enumerate(procs):
        threading.Thread(target=reader, args=(j, p), daemon=True).start()
    lengths = list(range(n_lo, n_hi + 1, 2))
    sums = {n: Sum(meth["bits"]) for n in lengths}
    seen = {n: 0 for n in lengths}
    done = 0
    ok = True
    nxt = 0
    last = t0
    while done < jobs:
        j, n, val, when = events.get()
        if n is None:
            if val != 0:
                raise SystemExit(f"CPU process {j} exited {val}")
            done += 1
            continue
        if n not in sums:
            raise SystemExit(f"unexpected length {n} from process {j}")
        sums[n].add(val)
        seen[n] += 1
        while nxt < len(lengths) and seen[lengths[nxt]] == jobs:
            m = lengths[nxt]
            dd = meth["depth"](m, d)
            ok &= report(meth, m, sums[m], when - last, f"  d={dd} prefixes={meth['prefixes'](dd)} jobs={jobs}")
            last = when
            nxt += 1
    if nxt != len(lengths):
        raise SystemExit("some length was not reported by every process")
    return ok


def run_cpu(meth, n_lo, n_hi, d, jobs):
    """The plain method: per length, contiguous blocks of prefixes, one program each."""
    if meth["stride"]:
        return run_cpu_strided(meth, n_lo, n_hi, d, jobs)
    folder = fresh_folder(meth)
    try:
        ok = True
        for n in range(n_lo, n_hi + 1, 2):
            dd = meth["depth"](n, d)
            npre = meth["prefixes"](dd)
            subs = []
            for j in range(jobs):
                lo, hi = npre * j // jobs, npre * (j + 1) // jobs
                if lo < hi:
                    subs.append(job_folder(folder, meth, f"n{n}_j{j}",
                                           {"n_lo": n, "n_hi": n, "d_fix": d, "pre_lo": lo, "pre_hi": hi}))
            t0 = time.perf_counter()
            running = [subprocess.Popen([str(p / "run")], stdout=subprocess.PIPE, text=True) for p in subs]
            s = Sum(meth["bits"])
            for p in running:
                out, _ = p.communicate()
                if p.returncode != 0:
                    raise SystemExit(f"a CPU run exited {p.returncode}")
                words = out.split()
                if len(words) != 3 or int(words[0]) != n:
                    raise SystemExit(f"unexpected CPU output {out!r}")
                s.add((int(words[1]) << 32) | int(words[2]))
            ok &= report(meth, n, s, time.perf_counter() - t0, f"  d={dd} prefixes={npre} jobs={len(subs)}")
        return ok
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def gpu_neighbours():
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
        procs = subprocess.run(["ps", "-eo", "comm"], capture_output=True, text=True, timeout=30).stdout.split()
    except Exception as e:  # noqa: BLE001 - only a note in the output
        return f"(could not ask: {e})"
    names = sorted({line.split(",")[-1].strip().split("/")[-1].split()[0] for line in out.splitlines() if line.strip()})
    games = sorted({g for g in procs if g.lower() in ("sober", "steam", "roblox", "gamescope")})
    return f"compute apps: {', '.join(names) or 'none'}; games running: {', '.join(games) or 'none seen'}"


class Cuda:
    """The CUDA driver through ctypes: load a PTX module, launch, copy back.
    Every call's status is checked; a Y stop in the kernel comes back as
    CUDA_ERROR_ASSERT (710) and ends the run."""

    def __init__(self, ptx, kernel):
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.ok(self.lib.cuInit(0), "cuInit")
        dev = ctypes.c_int()
        self.ok(self.lib.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        name = ctypes.create_string_buffer(256)
        self.ok(self.lib.cuDeviceGetName(name, 256, dev), "cuDeviceGetName")
        self.name = name.value.decode()
        self.ctx = ctypes.c_void_p()
        self.ok(self.lib.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), dev), "cuDevicePrimaryCtxRetain")
        self.ok(self.lib.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")
        self.mod = ctypes.c_void_p()
        self.ok(self.lib.cuModuleLoadData(ctypes.byref(self.mod), ctypes.c_char_p(ptx.encode() + b"\0")),
                "cuModuleLoadData")
        self.fn = ctypes.c_void_p()
        self.ok(self.lib.cuModuleGetFunction(ctypes.byref(self.fn), self.mod, kernel.encode()), "cuModuleGetFunction")
        self.lib.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 6 + [
            ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.lib.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        self.lib.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        self.lib.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
        self.lib.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]

    @staticmethod
    def ok(status, what):
        if status != 0:
            raise SystemExit(f"{what} failed with CUDA error {status}")

    def run(self, cnt, scalars):
        """One thread per output word: cnt U64 words, then the scalar arguments (ctypes values)."""
        import numpy as np
        nbytes = 8 * cnt
        dptr = ctypes.c_uint64()
        self.ok(self.lib.cuMemAlloc_v2(ctypes.byref(dptr), nbytes), "cuMemAlloc")
        try:
            self.ok(self.lib.cuMemsetD8_v2(dptr, 0, nbytes), "cuMemsetD8")
            vals = [dptr] + list(scalars)
            params = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
            self.ok(self.lib.cuLaunchKernel(self.fn, (cnt + 255) // 256, 1, 1, 256, 1, 1, 0, None, params, None),
                    "cuLaunchKernel")
            self.ok(self.lib.cuCtxSynchronize(), "the launch (cuCtxSynchronize)")
            host = np.zeros(cnt, dtype=np.uint64)
            self.ok(self.lib.cuMemcpyDtoH_v2(host.ctypes.data, dptr, nbytes), "cuMemcpyDtoH")
        finally:
            self.lib.cuMemFree_v2(dptr)
        return host

    def run_aff(self, cnt, pre_list, scalars):
        """The aff kernel: cnt threads, outputs Out and Work (cnt U64 words each),
        input Pre (the prefix list, or one unused word), then the scalars."""
        import numpy as np
        self.lib.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        pre = np.ascontiguousarray(pre_list if len(pre_list) else np.zeros(1), dtype=np.int64)
        ptrs = [ctypes.c_uint64() for _ in range(3)]
        sizes = [8 * cnt, 8 * cnt, 8 * len(pre)]
        try:
            for ptr, size in zip(ptrs, sizes):
                self.ok(self.lib.cuMemAlloc_v2(ctypes.byref(ptr), size), "cuMemAlloc")
            for ptr, size in zip(ptrs[:2], sizes[:2]):
                self.ok(self.lib.cuMemsetD8_v2(ptr, 0, size), "cuMemsetD8")
            self.ok(self.lib.cuMemcpyHtoD_v2(ptrs[2], pre.ctypes.data, sizes[2]), "cuMemcpyHtoD")
            vals = ptrs + list(scalars)
            params = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
            self.ok(self.lib.cuLaunchKernel(self.fn, (cnt + 255) // 256, 1, 1, 256, 1, 1, 0, None, params, None),
                    "cuLaunchKernel")
            self.ok(self.lib.cuCtxSynchronize(), "the launch (cuCtxSynchronize)")
            out = np.zeros(cnt, dtype=np.uint64)
            work = np.zeros(cnt, dtype=np.uint64)
            self.ok(self.lib.cuMemcpyDtoH_v2(out.ctypes.data, ptrs[0], sizes[0]), "cuMemcpyDtoH")
            self.ok(self.lib.cuMemcpyDtoH_v2(work.ctypes.data, ptrs[1], sizes[1]), "cuMemcpyDtoH")
        finally:
            for ptr in ptrs:
                if ptr.value:
                    self.lib.cuMemFree_v2(ptr)
        return out, work


GAVE_UP = 1 << 63
REFUSED = 1 << 62
UNITS = (1 << 31) - 1
V_WEIGHT = 8  # golay_aff.ysu's v_weight(): a V unit against a sign word


def aff_length(cuda, meth, n, d, chunk, launch_times, budget, split, part=None):
    """One length (or prefixes part[0] .. part[1]-1 of it) on the GPU: every
    prefix once (one slice, the budget). A prefix with a slice that gave up is
    run again, its earlier slices thrown away: first as its children (see
    redo), then with 2^split times as many V slices or S slices, whichever
    cost its slices that gave up more, and when that would pass 2^kmax
    slices, with 16 times the budget instead, until none gives up. Returns
    the Sum, the seconds, and a note of the launches, units and splits."""
    import numpy as np

    # One prefix's slices go in one launch, so at most --chunk of them.
    kmax = min(30, chunk.bit_length() - 1)
    dd = meth["depth"](n, d)
    npre = meth["prefixes"](dd)
    s = Sum(meth["bits"])
    t0 = time.perf_counter()
    launches = 0
    units = 0

    def launch(cnt, pre_list, base, depth, kvb, ksb, bud):
        nonlocal launches
        scalars = [ctypes.c_int32(cnt), ctypes.c_int32(len(pre_list)), ctypes.c_int32(n), ctypes.c_int32(depth),
                   ctypes.c_int64(base), ctypes.c_int32(kvb), ctypes.c_int32(ksb), ctypes.c_uint64(bud)]
        t1 = time.perf_counter()
        out, work = cuda.run_aff(cnt, pre_list, scalars)
        t1 = time.perf_counter() - t1
        launches += 1
        first = pre_list[0] if len(pre_list) else base
        if launch_times is not None and t1 >= launch_times:
            print(f"     launch: first prefix {first} of depth {depth}, {cnt} threads, 2^{kvb} V x 2^{ksb} S slices, "
                  f"budget {bud}, {t1:.3f} s", flush=True)
        if (work & np.uint64(REFUSED)).any():
            raise SystemExit(f"aff_search refused its arguments at length {n}")
        return out, work

    def add(out, work):
        nonlocal units
        low_mask = np.uint64((1 << s.bits) - 1)
        s.count += int((out & low_mask).sum(dtype=np.uint64))
        s.check = (s.check + int((out >> np.uint64(s.bits)).sum(dtype=np.uint64))) & ((1 << (64 - s.bits)) - 1)
        units += int((work & np.uint64(UNITS)).sum(dtype=np.uint64))
        units += int(((work >> np.uint64(31)) & np.uint64(UNITS)).sum(dtype=np.uint64))

    def more(kvb, ksb, bud, work_rows):
        """The next try for a prefix whose slices (rows) gave up: 2^split times
        as many V slices or S slices, whichever cost them more (a V weighs
        V_WEIGHT sign words); when that would pass 2^kmax slices, the same
        slices with 16 times the budget."""
        gave = (work_rows & np.uint64(GAVE_UP)) != 0
        vu = int(((work_rows[gave] >> np.uint64(31)) & np.uint64(UNITS)).max())
        su = int((work_rows[gave] & np.uint64(UNITS)).max())
        nk = (kvb + split, ksb) if V_WEIGHT * vu >= su else (kvb, ksb + split)
        if nk[0] + nk[1] <= kmax and max(nk) <= 30:
            return (nk[0], nk[1], bud)
        if 16 * bud >= 1 << 30:
            raise SystemExit(f"length {n}: a prefix still over the budget with 2^{kvb} V x 2^{ksb} S slices and "
                             f"budget {bud} (the most V and S units in one of its slices that gave up: {vu}, {su})")
        return (kvb, ksb, 16 * bud)

    # A prefix that gives up is first replaced by its 2^split children
    # (deeper prefixes, one slice each), down to subtrees of 2^4 complete
    # H; only below that is it cut into slices, each of which walks its
    # whole subtree again.
    deepest = max(dd, n // 2 - 1 - 4)

    def redo(pre, depth, kvb, ksb, bud, work_rows):
        if (kvb, ksb) == (0, 0) and depth < deepest:
            nd = min(depth + split, deepest)
            return [((pre | (c << depth), nd), (0, 0, bud)) for c in range(1 << (nd - depth))]
        return [((pre, depth), more(kvb, ksb, bud, work_rows))]

    again = {}
    base, top = (0, npre) if part is None else part
    if not 0 <= base < top <= npre:
        raise SystemExit(f"--prefixes must lie in 0:{npre} at length {n}, depth {dd}")
    while base < top:
        cnt = min(chunk, top - base)
        out, work = launch(cnt, [], base, dd, 0, 0, budget)
        gave = (work & np.uint64(GAVE_UP)) != 0
        add(out[~gave], work[~gave])
        for i in np.nonzero(gave)[0]:
            again.update(redo(base + int(i), dd, 0, 0, budget, work[i:i + 1]))
        base += cnt
    finals = {}
    while again:
        groups = {}
        for (pre, depth), kk in again.items():
            groups.setdefault((depth, kk), []).append(pre)
        again = {}
        for (depth, (kvb, ksb, bud)), pres in sorted(groups.items()):
            per = 1 << (kvb + ksb)
            items = max(1, chunk // per)
            pres.sort()
            for i in range(0, len(pres), items):
                part = np.array(pres[i:i + items], dtype=np.int64)
                out, work = launch(len(part) * per, part, 0, depth, kvb, ksb, bud)
                rows = work.reshape(len(part), per)
                gave = ((rows & np.uint64(GAVE_UP)) != 0).any(axis=1)
                keep = np.repeat(~gave, per)
                add(out[keep], work[keep])
                for p, g, r in zip(part, gave, rows):
                    if g:
                        again.update(redo(int(p), depth, kvb, ksb, bud, r))
                    else:
                        key = (depth, kvb, ksb, bud)
                        finals[key] = finals.get(key, 0) + 1
    splits = ", ".join(f"{c} at d={dp} in 2^{kv}V x 2^{ks}S" + (f" budget {bd}" if bd != budget else "")
                       for (dp, kv, ks, bd), c in sorted(finals.items())) or "none"
    extra = f"  d={dd} threads={npre} launches={launches} units={units} split: {splits}"
    return s, time.perf_counter() - t0, extra


def run_gpu_aff(meth, n_lo, n_hi, d, chunk, launch_times, budget, split, part=None):
    """aff_length for each length, with the kernel compiled once."""
    folder = fresh_folder(meth)
    try:
        compile_y(folder, [meth["gpu"], "--emit-ptx", "-o", "kernel.ptx"])
        ptx = (folder / "kernel.ptx").read_text()
    finally:
        shutil.rmtree(folder)
    cuda = Cuda(ptx, meth["kernel"])
    print(f"# GPU: {cuda.name}; {gpu_neighbours()}; budget {budget} units, split 2^{split}", flush=True)
    ok = True
    for n in range(n_lo, n_hi + 1, 2):
        s, secs, extra = aff_length(cuda, meth, n, d, chunk, launch_times, budget, split, part)
        if part is None:
            ok &= report(meth, n, s, secs, extra)
        else:
            print(f"{n:4d} part {part[0]}:{part[1]} count {meth['factor'] * s.count} packed {s.packed():016x} "
                  f"{secs:10.2f} s{extra}", flush=True)
    print(f"# GPU after: {gpu_neighbours()}", flush=True)
    return ok


def run_gpu(meth, n_lo, n_hi, d, chunk, launch_times=None):
    import numpy as np

    folder = fresh_folder(meth)
    try:
        compile_y(folder, [meth["gpu"], "--emit-ptx", "-o", "kernel.ptx"])
        ptx = (folder / "kernel.ptx").read_text()
    finally:
        shutil.rmtree(folder)
    cuda = Cuda(ptx, meth["kernel"])
    print(f"# GPU: {cuda.name}; {gpu_neighbours()}", flush=True)
    ok = True
    for n in range(n_lo, n_hi + 1, 2):
        dd = meth["depth"](n, d)
        npre = meth["prefixes"](dd)
        s = Sum(meth["bits"])
        t0 = time.perf_counter()
        base = 0
        launches = 0
        while base < npre:
            cnt = min(chunk, npre - base)
            if not meth["base_arg"] and (base != 0 or cnt != npre):
                raise SystemExit("the plain kernel takes no base: raise --chunk above the prefix count")
            scalars = [ctypes.c_int32(cnt), ctypes.c_int32(n), ctypes.c_int32(dd)]
            if meth["base_arg"]:
                scalars.append(ctypes.c_int64(base))
            t1 = time.perf_counter()
            vals = cuda.run(cnt, scalars)
            t1 = time.perf_counter() - t1
            if launch_times is not None and t1 >= launch_times:
                print(f"     launch: first prefix {base}, {cnt} threads, {t1:.3f} s", flush=True)
            low_mask = np.uint64((1 << s.bits) - 1)
            # numpy adds uint64 modulo 2^64: exact for the counts (far below
            # 2^64), and the checksum is only wanted modulo 2^(64 - bits).
            s.count += int((vals & low_mask).sum(dtype=np.uint64))
            s.check = (s.check + int((vals >> np.uint64(s.bits)).sum(dtype=np.uint64))) & ((1 << (64 - s.bits)) - 1)
            base += cnt
            launches += 1
        ok &= report(meth, n, s, time.perf_counter() - t0, f"  d={dd} threads={npre} launches={launches}")
    print(f"# GPU after: {gpu_neighbours()}", flush=True)
    return ok


def main():
    args = sys.argv[1:]
    opts = {"--jobs": 1, "--chunk": 1 << 22, "--launch-times": None, "--budget": 1 << 16, "--split": 6, "--prefixes": None}
    for key in list(opts):
        if key in args:
            i = args.index(key)
            if key == "--launch-times":
                opts[key] = float(args[i + 1])
            elif key == "--prefixes":
                a, b = args[i + 1].split(":")
                opts[key] = (int(a), int(b))
            else:
                opts[key] = int(args[i + 1])
            del args[i:i + 2]
    if len(args) != 5 or args[0] not in METHODS or args[1] not in ("cpu", "gpu"):
        raise SystemExit(__doc__)
    method, where = args[0], args[1]
    n_lo, n_hi, d = (int(x) for x in args[2:5])
    meth = METHODS[method]
    if opts["--prefixes"] is not None and (method, where) != ("aff", "gpu"):
        raise SystemExit("--prefixes is for aff on the gpu")
    if where == "gpu" and meth["gpu"] is None:
        raise SystemExit(f"method {method} runs natively only (its rows are in local arrays)")
    if not (4 <= n_lo <= n_hi <= meth["nmax"] and n_lo % 2 == 0 and d >= 1):
        raise SystemExit(f"lengths must be even, 4 to {meth['nmax']}, and D at least 1")
    print(f"# method {method} on {where}; lengths {n_lo}..{n_hi}, depth {d}", flush=True)
    print("   n     pairs packed           known         verdict        time", flush=True)
    if where == "cpu":
        ok = run_cpu(meth, n_lo, n_hi, d, opts["--jobs"])
    elif method == "aff":
        if not 1 <= opts["--budget"] < (1 << 30) or not 1 <= opts["--split"] <= 30:
            raise SystemExit("--budget must be 1 to 2^30 - 1 and --split 1 to 30")
        if opts["--prefixes"] is not None and n_lo != n_hi:
            raise SystemExit("--prefixes takes one length")
        ok = run_gpu_aff(meth, n_lo, n_hi, d, opts["--chunk"], opts["--launch-times"], opts["--budget"], opts["--split"],
                         opts["--prefixes"])
    else:
        ok = run_gpu(meth, n_lo, n_hi, d, opts["--chunk"], opts["--launch-times"])
    if opts["--prefixes"] is not None:
        print("a part of one length: its count is not compared with the known one", flush=True)
    else:
        print("all as known" if ok else "SOME COUNT DIFFERS FROM THE KNOWN ONE", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
