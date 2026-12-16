# Times one whole radix-2 NTT (log2(n) launches of bn254_ntt_stage) with two
# builds of the kernel, interleaved round by round. Data: random limbs below
# 2^252 (below the BN254 modulus); both builds see the same buffers.
import ctypes, sys, random, statistics
cu = ctypes.CDLL("libcuda.so.1")
def ck(r, what):
    if r != 0:
        s = ctypes.c_char_p(); cu.cuGetErrorName(r, ctypes.byref(s)); sys.exit(f"{what}: {r} {s.value.decode()}")
ck(cu.cuInit(0), "init")
dev = ctypes.c_int(); ck(cu.cuDeviceGet(ctypes.byref(dev), 0), "dev")
name = ctypes.create_string_buffer(100); cu.cuDeviceGetName(name, 100, dev)
ctx = ctypes.c_void_p(); ck(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "ctx")
def load(path):
    mod = ctypes.c_void_p(); ck(cu.cuModuleLoadData(ctypes.byref(mod), open(path, "rb").read() + b"\0"), "load " + path)
    fn = ctypes.c_void_p(); ck(cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"bn254_ntt_stage"), "getfn")
    return fn
fns = {"old": load(sys.argv[1]), "new": load(sys.argv[2])}
log_n = int(sys.argv[3]); rounds = int(sys.argv[4]); n = 1 << log_n
random.seed(1)
def rand_planar(count):
    words = []
    for limb in range(8):
        mask = 0x0FFFFFFF if limb == 7 else 0xFFFFFFFF
        words.extend(random.getrandbits(32) & mask for _ in range(count))
    return (ctypes.c_uint32 * len(words))(*words)
x_host = rand_planar(n); tw_host = rand_planar(n // 2)
dx = ctypes.c_uint64(); ck(cu.cuMemAlloc_v2(ctypes.byref(dx), ctypes.c_size_t(n * 32)), "alloc x")
dtw = ctypes.c_uint64(); ck(cu.cuMemAlloc_v2(ctypes.byref(dtw), ctypes.c_size_t(n * 16)), "alloc tw")
ck(cu.cuMemcpyHtoD_v2(dtw, tw_host, ctypes.c_size_t(n * 16)), "copy tw")
e0 = ctypes.c_void_p(); e1 = ctypes.c_void_p()
ck(cu.cuEventCreate(ctypes.byref(e0), 0), "ev"); ck(cu.cuEventCreate(ctypes.byref(e1), 0), "ev")
def transform(fn):
    ck(cu.cuMemcpyHtoD_v2(dx, x_host, ctypes.c_size_t(n * 32)), "copy x")
    ck(cu.cuEventRecord(e0, None), "rec")
    pairs = n // 2
    for s in range(1, log_n + 1):
        half = 1 << (s - 1)
        a = [ctypes.c_uint64(dx.value), ctypes.c_uint64(dtw.value), ctypes.c_int32(half), ctypes.c_int32(pairs), ctypes.c_int32(n)]
        ptrs = (ctypes.c_void_p * 5)(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in a])
        ck(cu.cuLaunchKernel(fn, (pairs + 255) // 256, 1, 1, 256, 1, 1, 0, None, ptrs, None), "launch")
    ck(cu.cuEventRecord(e1, None), "rec"); ck(cu.cuEventSynchronize(e1), "sync")
    ms = ctypes.c_float(); ck(cu.cuEventElapsedTime(ctypes.byref(ms), e0, e1), "elapsed")
    out = (ctypes.c_uint32 * (n * 8))(); ck(cu.cuMemcpyDtoH_v2(out, dx, ctypes.c_size_t(n * 32)), "back")
    return ms.value, hash(bytes(out))
for k in fns: transform(fns[k])  # warm up
times = {k: [] for k in fns}; digests = {k: set() for k in fns}
order = list(fns)
for r in range(rounds):
    random.shuffle(order)
    for k in order:
        t, h = transform(fns[k]); times[k].append(t); digests[k].add(h)
print(f"device,{name.value.decode()}")
print(f"log_n,{log_n},rounds,{rounds}")
for k in fns:
    print(f"{k},min_ms,{min(times[k]):.4f},median_ms,{statistics.median(times[k]):.4f},outputs_identical_across_rounds,{len(digests[k])==1}")
print(f"old_and_new_same_output,{digests['old']==digests['new']}")
print("raw_old," + ",".join(f"{t:.4f}" for t in times["old"]))
print("raw_new," + ",".join(f"{t:.4f}" for t in times["new"]))
