"""A small launcher on the CUDA driver API: load a PTX file, launch, copy."""
import ctypes
import time


class Gpu:
    def __init__(self, ptx, options=()):
        self.l = ctypes.CDLL("libcuda.so.1")
        self.ok(self.l.cuInit(0))
        d = ctypes.c_int()
        self.ok(self.l.cuDeviceGet(ctypes.byref(d), 0))
        self.c = ctypes.c_void_p()
        self.ok(self.l.cuCtxCreate_v2(ctypes.byref(self.c), 0, d))
        name = ctypes.create_string_buffer(100)
        self.l.cuDeviceGetName(name, 100, d)
        self.name = name.value.decode()
        self.m = self.load(ptx)

    def load(self, ptx):
        text = ptx if isinstance(ptx, bytes) else open(ptx, "rb").read()
        m = ctypes.c_void_p()
        self.ok(self.l.cuModuleLoadData(ctypes.byref(m), text + b"\0"))
        return m

    def ok(self, r):
        if r:
            raise SystemExit(f"CUDA error {r}")

    def buffer(self, a):
        p = ctypes.c_uint64()
        self.ok(self.l.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(a.nbytes)))
        self.ok(self.l.cuMemcpyHtoD_v2(p, a.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(a.nbytes)))
        return p

    def read(self, p, a):
        self.ok(self.l.cuMemcpyDtoH_v2(a.ctypes.data_as(ctypes.c_void_p), p, ctypes.c_size_t(a.nbytes)))
        return a

    def run(self, name, args, threads, block=256, module=None):
        """Seconds from the launch to its end."""
        f = ctypes.c_void_p()
        self.ok(self.l.cuModuleGetFunction(ctypes.byref(f), module or self.m, name.encode()))
        ps = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
        t = time.perf_counter()
        self.ok(self.l.cuLaunchKernel(f, (threads + block - 1) // block, 1, 1, block, 1, 1, 0, None, ps, None))
        self.ok(self.l.cuCtxSynchronize())
        return time.perf_counter() - t
