"""Writes the speed kernels: speed.ysu (Y) and speed.cu (CUDA C, its own
math functions), the same loops. Each thread calls the function on 4,096
arguments, made from the thread's number with integer instructions
(|x| from 1/8 to 32, any sign where the function takes one; pow's y from -8
to 8), and adds up the results' bits. `none` is the loop without a call. The kernels b_NAME
of speed.cu are CUDA's functions over a buffer."""
import sys

FUNCTIONS = (("none", 1), ("exp", 1), ("log", 1), ("sin", 1), ("cos", 1), ("pow", 2), ("sqrt", 1))
y = "@reproducible\nfn c(h: U64, l: U64) -> U64 { return (h << 32) | l; }\n"
cu = "#include <stdint.h>\n#include <string.h>\n#define K extern \"C\" __global__ void\n"
for name, n in FUNCTIONS:
    positive = name in ("log", "pow", "sqrt")
    for bits in (64, 32):
        t, w = f"F{bits}", f"U{bits}"
        f = name + ("f" if bits == 32 else "")
        if bits == 64:
            x = "(((h & 7) + 1020) << 52) | (h >> 12)" + ("" if positive else " | ((h & 8) << 60)")
            p = "(((g & 7) + 1018) << 52) | (g >> 12) | ((g & 8) << 60)"
        else:
            x = "(((h & 7) + 124) << 23) | (h >> 41)" + ("" if positive else " | ((h & 8) << 28)")
            p = "(((g & 7) + 122) << 23) | (g >> 41) | ((g & 8) << 28)"
        args = "a, b" if n == 2 else "a"
        value = "a" if name == "none" else f"{name}({args})"
        second = ""
        if n == 2:
            second = f"        let g: U64 = h * m + 1;\n        let q: {w} = ({p}) as {w};\n        let b: {t} = f{bits}_from_bits(q);\n"
        y += f"""@reproducible
@unsafe
fn sum_{f}(i: I32) -> U64 {{
    let m: U64 = c(2654435769, 2135587861);
    let mut s: U64 = 0;
    let mut k: I32 = 0;
    while k < 4096 {{
        let j: U64 = (((i as U32) << 12) | (k as U32)) as U64;
        let h: U64 = (j + 1) * m;
        let u: {w} = ({x}) as {w};
        let a: {t} = f{bits}_from_bits(u);
{second}        let r: {t} = {value};
        s = s + (f{bits}_to_bits(r) as U64);
        k = k + 1;
    }}
    return s;
}}
@reproducible
kernel s_{f}(@min_len(n) S: GlobalMemory<U64>, n: I32) {{
    let i = global_thread_id();
    if i < n {{ S[i] = sum_{f}(i); }}
}}
"""
        ct, cw = ("double", "uint64_t") if bits == 64 else ("float", "uint32_t")
        call = "a" if name == "none" else f"{f}({args})"
        cx = x.replace("(h & 8) << 60", "(h & 8ull) << 60")
        csecond = f"        uint64_t g = h * m + 1;\n        {cw} q = ({cw})({p});\n        {ct} b;\n        memcpy(&b, &q, sizeof b);\n" if n == 2 else ""
        cu += f"""K s_{f}(uint64_t *S, int n) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint64_t m = 0x9E3779B97F4A7C15ull;
    uint64_t s = 0;
    for (int k = 0; k < 4096; k++) {{
        uint64_t j = ((uint32_t)i << 12) | (uint32_t)k;
        uint64_t h = (j + 1) * m;
        {cw} u = ({cw})({cx});
        {ct} a;
        memcpy(&a, &u, sizeof a);
{csecond}        {ct} r = {call};
        {cw} v;
        memcpy(&v, &r, sizeof v);
        s += v;
    }}
    S[i] = s;
}}
"""
for name, n in FUNCTIONS[1:]:
    for t, f in (("double", name), ("float", name + "f")):
        cu += f"""K b_{f}(const {t} *x, const {t} *y, {t} *r, int n) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) r[i] = {f}({'x[i], y[i]' if n == 2 else 'x[i]'});
}}
"""
open("speed.ysu", "w").write(y)
open("speed.cu", "w").write(cu)
