"""Writes kernels.ysu: every function as a kernel over a buffer, and for the
F32 functions of one argument a kernel that adds up a hash of (argument,
result) over 4,096 arguments per thread, to run all 2^32."""
out = """@reproducible
fn mix(w: U32, r: U32) -> U64 {
    let gh: U64 = 2654435769; let gl: U64 = 2135587861;
    let ah: U64 = 3210233709; let al: U64 = 484763065;
    let bh: U64 = 2496678331; let bl: U64 = 321982955;
    let mut m: U64 = (((w as U64) << 32) | (r as U64)) + ((gh << 32) | gl);
    m = (m ^ (m >> 30)) * ((ah << 32) | al);
    m = (m ^ (m >> 27)) * ((bh << 32) | bl);
    return m ^ (m >> 31);
}
"""
for f in ("exp", "log", "sin", "cos", "sqrt"):
    out += f"""@reproducible
@unsafe
fn sum_{f}(i: I32) -> U64 {{
    let mut s: U64 = 0;
    let mut k: I32 = 0;
    while k < 4096 {{
        let w: U32 = ((i as U32) << 12) | (k as U32);
        let x: F32 = f32_from_bits(w);
        s = s + mix(w, f32_to_bits({f}(x)));
        k = k + 1;
    }}
    return s;
}}
@reproducible
kernel all_{f}(@min_len(n) S: GlobalMemory<U64>, n: I32) {{
    let i = global_thread_id();
    if i < n {{ S[i] = sum_{f}(i); }}
}}
"""
for f, n in (("exp", 1), ("log", 1), ("sin", 1), ("cos", 1), ("sqrt", 1), ("pow", 2), ("fma", 3)):
    for t in ("F64", "F32"):
        names = ["A", "B", "C"][:n]
        params = "".join(f"@min_len(n) {p}: GlobalMemory<{t}>, " for p in names)
        args = ", ".join(f"{p}[i]" for p in names)
        out += f"""@reproducible
kernel k_{f}{'f' if t == 'F32' else ''}({params}@min_len(n) Y: GlobalMemory<{t}>, n: I32) {{
    let i = global_thread_id();
    if i < n {{ Y[i] = {f}({args}); }}
}}
"""
open("kernels.ysu", "w").write(out)
