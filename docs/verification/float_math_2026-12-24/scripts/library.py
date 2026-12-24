"""The library's own source (src/stdlib/math.ysu) as programs, for what a
call cannot show. usage: library.py REPO

forced.ysu  every fast path undecided, so all results come from the 320-bit path
scan.ysu    every slow path replaced by a marker, so a caller sees which arguments need it
fast.ysu    the fast path decides always (its functions are fast_ and not lib_)
text.ysu    the text functions of print_f64 and print_f32
hash.ysu    one hash of each text, as host functions and as kernels
"""
import re
import sys

source = open(sys.argv[1] + "/src/stdlib/math.ysu").read()
STOP = '\nfn lib_math_undecided() -> I32 { println("undecided"); return 0; }\n'
TEST = "if fr - (__y_top() - eb) <= eb + eb {"
functions = source[: source.index("fn __y_print_f64")]
functions = functions[: functions.rindex("@reproducible")]


def program(text):
    # The stop is an ordinary function here, so nothing that calls it can be @reproducible.
    return text.replace("__y_", "lib_").replace("@reproducible\n", "") + STOP


assert functions.count(TEST) == 2
forced = program(functions.replace(TEST, "if eb != 0 {"))
for name, n in (("exp", 1), ("log", 1), ("sin", 1), ("cos", 1), ("pow", 2)):
    params = ["x", "y"][:n]
    forced += (
        f"fn y_{name}({', '.join(p + ': F64' for p in params)}) -> F64 {{ return f64_from_bits(lib_{name}_f64("
        f"{', '.join(f'f64_to_bits({p})' for p in params)})); }}\n"
    )
open("forced.ysu", "w").write(forced)

scan = functions
for f in ("exp", "log", "sincos", "pow"):
    m = re.search(r"(fn __y_%s_slow\([^)]*\) -> U64 \{\n)([\s\S]*?)\n}\n" % f, scan)
    scan = scan[: m.start(2)] + "    return 9221120237041090561;" + scan[m.end(2) :]
open("scan.ysu", "w").write(program(scan))
fast = functions.replace(TEST, "if eb == 0 {").replace("__y_", "fast_").replace("@reproducible\n", "")
open("fast.ysu", "w").write(fast + STOP.replace("lib_", "fast_"))
open("text.ysu", "w").write(program(functions))

parts = {m[2]: m[1] for m in re.finditer(r"(@reproducible\n@unsafe\nfn (__y_\w+)[\s\S]*?\n}\n)", functions)}
wanted = set()


def need(name):
    if name not in wanted:
        wanted.add(name)
        for callee in re.findall(r"__y_\w+", parts[name]):
            need(callee)


need("__y_text64")
need("__y_text32")
text = "".join(parts[n] for n in parts if n in wanted).replace("__y_", "lib_")
for bits, word in ((64, "U64"), (32, "U32")):
    text += f"""@reproducible
@unsafe
fn hash{bits}(x: {word}) -> U64 {{
    let t: [U64; 48] = {{}};
    let mut h: U64 = lib_text{bits}(&mut t, x);
    let mut k: I32 = 0;
    while k < 48 {{ h = h * 1099511628211 + t[k]; k = k + 1; }}
    return h;
}}
"""
open("hash.ysu", "w").write(text)
for bits, word in ((64, "U64"), (32, "U32")):
    text += f"""@reproducible
kernel t{bits}(@min_len(n) X: GlobalMemory<{word}>, @min_len(n) H: GlobalMemory<U64>, n: I32) {{
    let i = global_thread_id();
    if i < n {{ H[i] = hash{bits}(X[i]); }}
}}
"""
open("hashgpu.ysu", "w").write(text)
