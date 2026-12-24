"""Reads every raw file of this record and fails (exit 1) if one of them
does not say what the README says: nothing wrong, every part there, all
2^32 F32 arguments covered, and the same sums on the CPU and the GPU.
usage: compare.py RAW [--markdown]"""
import re
import sys

raw = sys.argv[1]
problems = []


def bad(text):
    problems.append(text)
    print("PROBLEM", text)


def lines(name):
    try:
        text = open(f"{raw}/{name}").read()
    except OSError:
        bad(f"{name} is missing")
        return []
    all_lines = text.splitlines()
    for line in all_lines:
        if "BAD" in line or "failed" in line or "error" in line.lower():
            bad(f"{name}: {line}")
    return [l for l in all_lines if not l.startswith("#")]


def rows(name, pattern, expected):
    """The lines of a file, each of which must match; and how many there must be."""
    found = []
    for line in lines(name):
        m = re.fullmatch(pattern, line)
        if m:
            found.append(m.groups())
        else:
            bad(f"{name}: a line that is not one of its results: {line}")
    if len(found) != expected:
        bad(f"{name}: {len(found)} results, not {expected}")
    return found


FIVE = ("exp", "log", "sin", "cos", "pow")
total = {}
JOBS = 30

# F64 against MPFR: as the program calls them, and by the slow path alone.
for name in ("f64.txt", "f64_slow_path.txt"):
    seen = set()
    for f, seed, n, wrong in rows(name, r"(\w+) seed (\d+): (\d+) checked, (\d+) wrong", JOBS):
        total[name, f] = total.get((name, f), 0) + int(n)
        seen.add((f, seed))
        if int(wrong) or int(n) < 100_000:
            bad(f"{name}: {f} seed {seed}: {n} checked, {wrong} wrong")
    if seen != {(f, str(s)) for f in FIVE for s in range(1, JOBS // 5 + 1)}:
        bad(f"{name}: not every function and seed")

# How often the fast path does not decide.
pattern = r"(?:(\w+) seed (\d+)|(given)): (\d+) calls, (\d+) not decided, (\d+) of them wrong without the slow path, (\d+) wrong with it"
slow, alone = {}, {}
for f, seed, given, n, s, a, w in rows("rate.txt", pattern, JOBS + 1):
    if int(w):
        bad(f"rate.txt: {f or given} seed {seed}: {w} wrong with the slow path")
    if given:
        if (n, s, a) != ("52", "52", "52"):
            bad(f"rate.txt: the 52 arguments of oracle.py: {n} calls, {s} not decided, {a} wrong")
        continue
    total["rate", f] = total.get(("rate", f), 0) + int(n)
    slow[f] = slow.get(f, 0) + int(s)
    alone[f] = alone.get(f, 0) + int(a)
if set(slow) != set(FIVE):
    bad("rate.txt: not every function")

# F32: every argument, and pow on made-up ones.
sums = {}
for f, slice_, n, asked, wrong, s in rows("f32_all.txt", r"(\w+) slice (\d+): (\d+) checked, (\d+) by MPFR, (\d+) wrong, sum ([0-9a-f]{16})", 5 * JOBS):
    total["f32", f] = total.get(("f32", f), 0) + int(n)
    sums[f] = (sums.get(f, 0) + int(s, 16)) % 2**64
    if int(wrong):
        bad(f"f32_all.txt: {f} slice {slice_}: {wrong} wrong")
for f in ("exp", "log", "sin", "cos", "sqrt"):
    if total.get(("f32", f)) != 2**32:
        bad(f"f32_all.txt: {f}: {total.get(('f32', f))} arguments, not 2^32")
for seed, n, asked, wrong in rows("f32_pow.txt", r"powf seed (\d+): (\d+) checked, (\d+) by MPFR, (\d+) wrong", JOBS):
    total["f32", "pow"] = total.get(("f32", "pow"), 0) + int(n)
    if int(wrong) or int(n) < 1_000_000:
        bad(f"f32_pow.txt: seed {seed}: {n} checked, {wrong} wrong")

# The GPU: the same sums over all F32 arguments, the same bits on buffers.
gpu, buffers, texts = {}, {}, {}
for line in lines("gpu_bits.txt"):
    if m := re.fullmatch(r"(\w+): all 2\^32 F32 arguments on the GPU, sum ([0-9a-f]{16})", line):
        gpu[m[1]] = int(m[2], 16)
    elif m := re.fullmatch(r"(\w+): (\d+) calls, (\d+) differ between the CPU and the GPU(?:, (\d+) differ from MPFR)?", line):
        buffers[m[1]] = m.groups()[1:]
        if m[2] != "4194304" or m[3] != "0" or m[4] not in (None, "0"):
            bad(f"gpu_bits.txt: {line}")
    elif m := re.fullmatch(r"text of (F\d\d): (\d+) values, (\d+) differ between the CPU and the GPU", line):
        texts[m[1]] = m[2]
        if m[2] != "4000000" or m[3] != "0":
            bad(f"gpu_bits.txt: {line}")
    elif not line.startswith("GPU: "):
        bad(f"gpu_bits.txt: {line}")
if gpu != sums or len(gpu) != 5:
    bad(f"the sums over all F32 arguments differ: CPU {sums}, GPU {gpu}")
if set(buffers) != {*FIVE, "sqrt", "fma", "powf", "fmaf"} or any(buffers[f][2] is None for f in ("sqrt", "fma", "powf", "fmaf") if f in buffers):
    bad("gpu_bits.txt: not every function")
if set(texts) != {"F64", "F32"}:
    bad("gpu_bits.txt: not both texts")

# Printing against Rust's `{}`.
n64 = n32 = 0
for seed, n, wrong, longest in rows("text64.txt", r"text 64 \d+ (\d+): (\d+) values, (\d+) wrong, longest text (\d+)", JOBS):
    n64 += int(n)
    if int(wrong) or longest != "327":
        bad(f"text64.txt: seed {seed}: {wrong} wrong, longest {longest}")
places = []
for lo, hi, n, wrong, longest in rows("text32.txt", r"text 32 (\d+) (\d+): (\d+) values, (\d+) wrong, longest text (\d+)", 256):
    n32 += int(n)
    places.append((int(lo), int(hi)))
    if int(wrong) or int(n) != int(hi) - int(lo):
        bad(f"text32.txt: {lo} to {hi}: {n} values, {wrong} wrong")
if n32 != 2**32 or sorted(places) != [(i << 24, (i + 1) << 24) for i in range(256)]:
    bad(f"text32.txt: {n32} values, not all 2^32")

# Speed: every function there; the GPU's two sums may differ only where
# CUDA's function is not correctly rounded.
names = [f + s for f in FIVE for s in ("", "f")]
cpu = {f: (float(y), float(c), float(m), int(w)) for f, y, c, m, w in rows("speed_cpu.txt", r"(\w+) +Y +([\d.]+) ns  C library +([\d.]+) ns  MPFR +([\d.]+) ns per call; the C library rounds (\d+) of 8388608 wrongly", 10)}
if set(cpu) != set(names):
    bad("speed_cpu.txt: not every function")
g = {}
for line in lines("speed_gpu.txt"):
    if m := re.fullmatch(r"(\w+) +Y +([\d.]+) ps  CUDA +([\d.]+) ps per call, +([\d.]+) times as fast; (the same sum|other bits)(?:; CUDA rounds (\d+) of 4194304 wrongly)?", line):
        g[m[1]] = (float(m[2]), float(m[3]), m[5], m[6])
    elif not line.startswith("GPU: "):
        bad(f"speed_gpu.txt: {line}")
if set(g) != {*names, "none", "nonef", "sqrt", "sqrtf"}:
    bad("speed_gpu.txt: not every function")
for f in ("none", "nonef", "sqrt", "sqrtf"):
    if f in g and (g[f][2] != "the same sum" or g[f][3] not in (None, "0")):
        bad(f"speed_gpu.txt: {f}: the two programs do not compute the same")
for f in names:
    if f in g and g[f][3] is None:
        bad(f"speed_gpu.txt: {f}: no count of CUDA's wrong results")
shape = [l for l in lines("shape.txt") if not l.startswith("==")]
if len(shape) != 59 or not all(re.fullmatch(r"\w+ +\d+ registers, +\d+ bytes of stack, 0 bytes of spills, +\d+ instructions", l) for l in shape):
    bad("shape.txt: not 59 kernels without spills")

if "--markdown" in sys.argv:
    million = lambda n: f"{n / 1e6:,.1f} million"
    print("| F64 | against MPFR | slow path alone, against MPFR | calls timed for the rate | not decided | 1 in | wrong without the slow path |")
    print("|---|---|---|---|---|---|---|")
    for f in FIVE:
        n = total["rate", f]
        print(f"| `{f}` | {million(total['f64.txt', f])} | {million(total['f64_slow_path.txt', f])} | {n / 1e9:.2f} billion | {slow[f]:,} | {n // slow[f]:,} | {alone[f]:,} |")
    print(f"\nF32 pow: {million(total['f32', 'pow'])}; text of F64: {million(n64)}; rate: {sum(total['rate', f] for f in FIVE) / 1e9:.1f} billion calls\n")
    print("| CPU, ns per call | Y | C library | it rounds wrongly | MPFR |")
    print("|---|---|---|---|---|")
    for f in names:
        y, c, m, w = cpu[f]
        print(f"| `{f}` | {y:.1f} | {c:.1f} | {w / 2**23:.2%} | {m:,.0f} |")
    print("\n| GPU, ps per call | Y | CUDA | Y takes | CUDA rounds wrongly |")
    print("|---|---|---|---|---|")
    for f in (*names, "sqrt", "sqrtf", "none", "nonef"):
        y, c, _, w = g[f]
        print(f"| `{f}` | {y:.1f} | {c:.1f} | {y / c:.2f} x | {'-' if w is None else format(int(w) / 2**22, '.2%')} |")
print(f"{len(problems)} problems")
sys.exit(1 if problems else 0)
