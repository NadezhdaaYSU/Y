"""Estimate a whole aff run on the GPU from a sample of chunks, and time the
old elimination search against it on the same chunks.

    sample_aff.py TOOLS_DIR N DEPTH CHUNK_BITS SAMPLES SEED PAIRED [--chunks a,b,...]

Prefixes of depth DEPTH are cut into chunks of 2^CHUNK_BITS; SAMPLES chunks
are drawn with random.Random(SEED).sample. The
first PAIRED drawn chunks run as elim, aff, elim, aff (the minimum of each
kept) and the two packed sums of a chunk must be equal; the others run aff
once. --chunks runs those chunks with aff only, after the sample (an
extra chunk that still gives up after every split stops the script). The
estimate is (number of chunks) x (mean aff time per chunk): a model, which
does not see heavy chunks the sample missed. Budget 2^16 and split 2^6, as
run_golay.py's defaults.
"""
import ctypes, importlib.util, math, random, shutil, sys, time
from pathlib import Path

argv = sys.argv[1:]
extra = []
if "--chunks" in argv:
    i = argv.index("--chunks"); extra = [int(x, 0) for x in argv[i + 1].split(",")]; del argv[i:i + 2]
tools, n, depth, cbits, samples, seed, paired = Path(argv[0]), *map(int, argv[1:7])
spec = importlib.util.spec_from_file_location("run_golay", tools / "run_golay.py")
rg = importlib.util.module_from_spec(spec); spec.loader.exec_module(rg)

def kernel(name):
    meth = rg.METHODS[name]
    folder = rg.fresh_folder(meth)
    try:
        rg.compile_y(folder, [meth["gpu"], "--emit-ptx", "-o", "kernel.ptx"])
        return meth, rg.Cuda((folder / "kernel.ptx").read_text(), meth["kernel"])
    finally:
        shutil.rmtree(folder)

aff_m, aff = kernel("aff")
elim_m, elim = kernel("elim") if paired else (None, None)
print(f"# {time.strftime('%F %T')} GPU: {aff.name}; {rg.gpu_neighbours()}", flush=True)
chunks, cnt = 1 << (depth - cbits), 1 << cbits
picks = random.Random(seed).sample(range(chunks), samples)
print(f"# length {n}, depth {depth}: {chunks} chunks of {cnt} prefixes; {samples} drawn with seed {seed}; "
      f"first {paired} paired with elim; budget {1 << 16}, split 6", flush=True)
print(f"# extra chunks: {','.join(hex(c) for c in extra)}", flush=True)

def run_aff(c):
    s, secs, note = rg.aff_length(aff, aff_m, n, depth, 1 << 22, None, 1 << 16, 6, (c * cnt, (c + 1) * cnt))
    return s, secs, note

def run_elim(c):
    s = rg.Sum(32)
    t0 = time.perf_counter()
    vals = elim.run(cnt, [ctypes.c_int32(cnt), ctypes.c_int32(n), ctypes.c_int32(depth), ctypes.c_int64(c * cnt)])
    t = time.perf_counter() - t0
    for v in vals.tolist():
        s.add(int(v))
    return s, t

times, ratios, pairs = [], [], 0
for k, c in enumerate(picks):
    if k < paired:
        se1, te1 = run_elim(c); sa1, ta1, note = run_aff(c); se2, te2 = run_elim(c); sa2, ta2, _ = run_aff(c)
        if not (se1.packed() == se2.packed() == sa1.packed() == sa2.packed()):
            raise SystemExit(f"chunk {c}: sums differ: elim {se1.packed():016x} {se2.packed():016x}, "
                             f"aff {sa1.packed():016x} {sa2.packed():016x}")
        ta, te = min(ta1, ta2), min(te1, te2)
        ratios.append(te / ta)
        print(f"chunk {c} elim {te1:.3f} {te2:.3f} s, aff {ta1:.3f} {ta2:.3f} s, min ratio {te / ta:.2f}, "
              f"packed {sa1.packed():016x}{note}", flush=True)
        s = sa1
    else:
        s, ta, note = run_aff(c)
        print(f"chunk {c} aff {ta:.3f} s packed {s.packed():016x}{note}", flush=True)
    times.append(ta); pairs += 8 * s.count
mean = sum(times) / len(times)
sd = math.sqrt(sum((t - mean) ** 2 for t in times) / max(1, len(times) - 1))
est = chunks * mean
print(f"# aff per chunk: mean {mean:.3f} s, sd {sd:.3f} s, min {min(times):.3f}, max {max(times):.3f}; pairs in the sample {pairs}", flush=True)
if ratios:
    print(f"# elim / aff on the paired chunks (minimum of two each): {', '.join(f'{r:.2f}' for r in ratios)}", flush=True)
print(f"# estimate of a whole run (a model): {est:.0f} s = {est / 86400:.2f} days (standard error "
      f"{chunks * sd / math.sqrt(len(times)) / 86400:.2f} days from the spread; heavy chunks missed by the sample are not in it)", flush=True)
for c in extra:
    s, ta, note = run_aff(c)
    print(f"extra chunk {c:#x} aff {ta:.3f} s count {8 * s.count} packed {s.packed():016x}{note}", flush=True)
print(f"# {time.strftime('%F %T')} GPU after: {rg.gpu_neighbours()}", flush=True)
