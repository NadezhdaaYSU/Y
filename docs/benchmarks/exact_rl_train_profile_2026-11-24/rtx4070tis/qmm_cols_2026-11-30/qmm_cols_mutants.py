"""Mutants of qmm_cols: each copy of python/y_lang changes one step, and the
check must fail on it (the control, unchanged, must pass). Kernel mutants run
test_exact_qmm_cols's COMPARE (on the cases given); lora mutants run its
test_exact_mm_tokens_is_exact_mm_of_the_transposes.
    python qmm_cols_mutants.py REPO OUTDIR [cuda|cpu]"""
import os, shutil, subprocess, sys

REPO, OUT = sys.argv[1], sys.argv[2]
DEV = sys.argv[3] if len(sys.argv) > 3 else "cuda"
QC = "y_lang/exact/qmm_cols.py"
LO = "y_lang/exact/lora.py"
AMAX_LOAD = ("mask=(mk[:, None] < M) & mn[None, :], other=0.0) * mul\n            amax")
MUTANTS = {
    "control": None,
    "the sign bit kept in the maximum": (QC, "amax = tl.maximum(amax, tl.max(x.to(tl.int32, bitcast=True) & 0x7FFFFFFF, 0))",
                                         "amax = tl.maximum(amax, tl.max(x.to(tl.int32, bitcast=True), 0))"),
    "the maximum misses the last block": (QC, "for m0 in range(0, M, BK):\n            mk = m0 + tl.arange(0, BK)\n            x = tl.load(x_ptr + mk[:, None] * s_xm + rn[None, :] * s_xn,\n                        mask=(mk[:, None] < M)",
                                          "for m0 in range(0, M - BK, BK):\n            mk = m0 + tl.arange(0, BK)\n            x = tl.load(x_ptr + mk[:, None] * s_xm + rn[None, :] * s_xn,\n                        mask=(mk[:, None] < M)"),
    "masked rows load 1 in the maximum": (QC, AMAX_LOAD, AMAX_LOAD.replace("other=0.0", "other=1.0")),
    "mul left out of the maximum": (QC, AMAX_LOAD, AMAX_LOAD.replace(" * mul", "")),
    "mul left out of the quantizer": (QC, "mask=km[:, None] & mn[None, :], other=0.0) * mul",
                                      "mask=km[:, None] & mn[None, :], other=0.0)"),
    "exponent bias 127": (QC, "sx = tl.where(amax == 0, 0, (amax >> 23) - 126)", "sx = tl.where(amax == 0, 0, (amax >> 23) - 127)"),
    "scale one bit short": (QC, "- (BITS_X - 1)\n", "- (BITS_X - 2)\n"),
    "no second factor 2^b": (QC, "y = (x * _pow2f(a)) * _pow2f(b)", "y = x * _pow2f(a)"),
    "truncation, not rounding": (QC, "return tl.where(x < 8388608.0, (x + 8388608.0) - 8388608.0, x)",
                                 "return tl.where(x < 8388608.0, x.to(tl.int32).to(tl.float32), x)"),
    "negatives rounded as they are": (QC, "y = tl.where(y < 0, -_rne_nonneg(-y), _rne_nonneg(y))", "y = _rne_nonneg(y)"),
    "the clamp one past the top": (QC, "return tl.minimum(tl.maximum(y, -TOP), TOP).to(tl.int32)",
                                   "return tl.minimum(tl.maximum(y, -TOP - 1), TOP + 1).to(tl.int32)"),
    "x's high digit not the carry": (QC, "hi = (q - lo) >> 7                          # exact", "hi = q >> 7                          # exact"),
    "y's digits swapped": (QC, "hi_acc += tl.dot(qb, yhi.to(tl.int8), out_dtype=tl.int32)",
                           "hi_acc += tl.dot(qb, ylo.to(tl.int8), out_dtype=tl.int32)"),
    "y's scale subtracted": (QC, "out = _scaled(c, sx.to(tl.int64)[:, None] + sy.to(tl.int64)[None, :])",
                             "out = _scaled(c, sx.to(tl.int64)[:, None] - sy.to(tl.int64)[None, :])"),
    "the float64 branch never taken": (QC, "if tl.max((ok == 0).to(tl.int32)) > 0:", "if tl.max((ok == 0).to(tl.int32)) > 1 << 30:"),
    "the transposed strides swapped": (QC, "(out.stride(1), out.stride(0)) if transposed else (out.stride(0), out.stride(1))",
                                       "(out.stride(0), out.stride(1)) if transposed else (out.stride(0), out.stride(1))"),
    "lora: x's checks dropped": (LO, "bad.extend(nx + ny if wide_a else ny + nx)", "bad.extend(ny)"),
    "lora: checks in the other order": (LO, "bad.extend(nx + ny if wide_a else ny + nx)", "bad.extend(ny + nx if wide_a else nx + ny)"),
    "lora: b's width for the wide b": (LO, "else (b, bits_b, a, bits_a)", "else (b, bits_a, a, bits_b)"),
    "lora: transposed the other way": (LO, "transposed=not wide_a, mul=mul)", "transposed=wide_a, mul=mul)"),
}
sys.path.insert(0, os.path.join(REPO, "python", "tests"))
import test_exact_qmm_cols as T  # noqa: E402
cases = T.TRAINING if DEV == "cuda" else T.SMALL
code = T.COMPARE.replace("DEVICE", repr(DEV)).replace("CASES", repr(cases))
bad = 0
for name, sub in MUTANTS.items():
    d = os.path.join(OUT, "m_" + "".join(c if c.isalnum() else "_" for c in name))
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(os.path.join(REPO, "python", "y_lang"), os.path.join(d, "y_lang"), symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    if sub is not None:
        f = os.path.join(d, sub[0]); s = open(f).read()
        assert s.count(sub[1]) == 1, (name, s.count(sub[1]))
        open(f, "w").write(s.replace(sub[1], sub[2]))
    env = dict(os.environ, PYTHONPATH=d, TRITON_CACHE_DIR=os.path.join(d, "tri"))
    if DEV == "cpu":
        env["TRITON_INTERPRET"] = "1"
    runs = []
    if sub is None or sub[0] == QC:
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=3000)
        runs.append(r.returncode == 0 and "same bits" in r.stdout)
    if (sub is None or sub[0] == LO) and DEV == "cuda":
        r = subprocess.run([sys.executable, "-m", "unittest",
                            "test_exact_qmm_cols.OnTheGpu.test_exact_mm_tokens_is_exact_mm_of_the_transposes"],
                           env=env, cwd=os.path.join(REPO, "python", "tests"), capture_output=True, text=True,
                           timeout=3000)
        runs.append(r.returncode == 0)
    passed = all(runs)
    why = "" if passed else (r.stderr.strip().splitlines() or ["?"])[-1][:150]
    ok = passed if sub is None else not passed
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {name:40} {'passed' if passed else 'failed: ' + why}", flush=True)
print("all mutants caught, control passed" if bad == 0 else f"{bad} wrong")
