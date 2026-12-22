#!/usr/bin/env python3
"""Run the cases driver.ml or driver_block.ml wrote on the GPU, and save what each kernel stored.

    gpu_run.py DIR MODES [PTXAS]

MODES is a comma list of:
  jit  the driver compiles the PTX itself (cuModuleLoadData on the text)
  O3   ptxas -arch=<target> -O3, then the cubin is loaded
  O0   ptxas -arch=<target> -O0, then the cubin is loaded

If DIR/<case>.<mode>.cubin is there already (cubins.sh made it, for a machine
without ptxas), it is loaded as it is.

For each case and mode it writes DIR/<case>.<mode>.<buffer>.bin for every
output buffer, and DIR/gpu_<mode>.txt with the device, the driver version and
one line per case. Nothing here decides right or wrong: the driver compares
these bytes with Coq's semantics.

A kernel that faults poisons the CUDA context, so the first launch error stops
the run with a message rather than letting later cases read a dead context.
"""
import ctypes
import json
import os
import subprocess
import sys


def check(result, what):
    if result != 0:
        raise RuntimeError(f"{what} failed with CUresult {result}")


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    root = sys.argv[1]
    modes = sys.argv[2].split(",")
    ptxas = sys.argv[3] if len(sys.argv) == 4 else "ptxas"
    names = [n for n in open(os.path.join(root, "cases.txt")).read().split("\n") if n]

    cuda = ctypes.CDLL("libcuda.so.1")
    check(cuda.cuInit(0), "cuInit")
    dev = ctypes.c_int()
    check(cuda.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
    name = ctypes.create_string_buffer(256)
    check(cuda.cuDeviceGetName(name, 256, dev), "cuDeviceGetName")
    version = ctypes.c_int()
    check(cuda.cuDriverGetVersion(ctypes.byref(version)), "cuDriverGetVersion")
    ctx = ctypes.c_void_p()
    check(cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
    check(cuda.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
    made = os.path.join(root, "cubins.txt")
    if os.path.exists(made):
        ptxas_version = open(made).read().strip()
    elif modes == ["jit"]:
        ptxas_version = ""
    else:
        ptxas_version = subprocess.run([ptxas, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]

    for mode in modes:
        log = [f"device {name.value.decode()}", f"driver API version {version.value}",
               f"mode {mode}", f"ptxas {ptxas_version}" if mode != "jit" else "ptxas (not used: the driver compiles)"]
        for n in names:
            case = json.load(open(os.path.join(root, n + ".json")))
            ptx_path = os.path.join(root, case["ptx"])
            ptx = open(ptx_path, "rb").read()
            target = next(l.split()[1] for l in ptx.decode().splitlines() if l.startswith(".target "))
            if mode == "jit":
                image = ctypes.c_char_p(ptx)
            elif mode in ("O3", "O0"):
                cubin = os.path.join(root, f"{n}.{mode}.cubin")
                ready = os.path.exists(cubin)
                if not ready:
                    r = subprocess.run([ptxas, f"-arch={target}", f"-{mode}", ptx_path, "-o", cubin],
                                       capture_output=True, text=True)
                    if r.returncode != 0:
                        log.append(f"{n} ptxas refused: {r.stderr.strip()}")
                        continue
                image = ctypes.c_char_p(open(cubin, "rb").read())
                if not ready:
                    os.remove(cubin)
            else:
                sys.exit(f"unknown mode {mode}")
            mod = ctypes.c_void_p()
            r = cuda.cuModuleLoadData(ctypes.byref(mod), image)
            if r != 0:
                log.append(f"{n} module load refused: CUresult {r}")
                continue
            fn = ctypes.c_void_p()
            check(cuda.cuModuleGetFunction(ctypes.byref(fn), mod, case["kernel"].encode()), "cuModuleGetFunction")
            ptrs = {}
            for b in case["bufs"]:
                p = ctypes.c_uint64()
                check(cuda.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(b["size"])), "cuMemAlloc")
                data = open(os.path.join(root, f"{n}.{b['name']}.in"), "rb").read()
                assert len(data) == b["size"]
                check(cuda.cuMemcpyHtoD_v2(p, data, ctypes.c_size_t(len(data))), "cuMemcpyHtoD")
                ptrs[b["name"]] = p
            vals = []
            for a in case["args"]:
                if "buf" in a:
                    vals.append(ctypes.c_uint64(ptrs[a["buf"]].value))
                else:
                    vals.append(ctypes.c_uint32(a["b32"]))
            params = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
            # driver.ml writes a 2-D grid and one block size, driver_block.ml three
            # of each and the dynamic shared memory.
            grid = (case["grid"] + [1])[:3]
            block = case["block"] if isinstance(case["block"], list) else [case["block"], 1, 1]
            check(cuda.cuLaunchKernel(fn, *grid, *block, case.get("smem", 0), None, params, None), f"{n}: cuLaunchKernel")
            check(cuda.cuCtxSynchronize(), f"{n}: the kernel")
            for o in case["outs"]:
                size = next(b["size"] for b in case["bufs"] if b["name"] == o)
                host = ctypes.create_string_buffer(size)
                check(cuda.cuMemcpyDtoH_v2(host, ptrs[o], ctypes.c_size_t(size)), "cuMemcpyDtoH")
                with open(os.path.join(root, f"{n}.{mode}.{o}.bin"), "wb") as f:
                    f.write(host.raw)
            for p in ptrs.values():
                check(cuda.cuMemFree_v2(p), "cuMemFree")
            check(cuda.cuModuleUnload(mod), "cuModuleUnload")
            log.append(f"{n} ran")
        with open(os.path.join(root, f"gpu_{mode}.txt"), "w") as f:
            f.write("\n".join(log) + "\n")
        print(f"{mode}: {sum(1 for l in log if l.endswith(' ran'))} of {len(names)} cases ran")
    check(cuda.cuDevicePrimaryCtxRelease_v2(dev), "cuDevicePrimaryCtxRelease")


if __name__ == "__main__":
    main()
