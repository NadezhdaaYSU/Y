"""qmm_sum with a's 12-bit values as two int8 digit planes (made by the quantizer),
against the current kernel (the digits split in its main loop): bits and time.

Ran 2026-12-01 at 5270059, where `Q.qmm_sum` split the digits in its main loop
(microbench.txt). From the commit that takes the digits, `Q.qmm_sum` is that
kernel, so a rerun compares it with this copy of itself."""
import sys, torch, triton, triton.language as tl
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), *[".."] * 5, "python"))
from y_lang.exact import qmm as Q

CONFIGS = [triton.Config({"BM": bm, "BN": bn, "BK": bk}, num_warps=w, num_stages=s)
           for bm, bn, bk, w, s in ((64, 64, 64, 4, 3), (128, 64, 64, 4, 3), (64, 128, 64, 4, 3),
                                    (128, 128, 64, 8, 3), (128, 128, 128, 8, 3), (128, 256, 64, 8, 3),
                                    (256, 128, 64, 8, 3), (64, 64, 128, 4, 4), (128, 64, 128, 4, 4),
                                    (32, 64, 128, 4, 3), (64, 32, 128, 4, 3))]

@triton.jit
def _dot2(lo_ptr, hi_ptr, b_ptr, rm, rn, M, N, K, s_am, s_ak, s_bn, s_bk,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rk = tl.arange(0, BK)
    lo_acc = tl.zeros((BM, BN), dtype=tl.int32)
    hi_acc = tl.zeros((BM, BN), dtype=tl.int32)
    for k0 in range(0, K, BK):
        kk = k0 + rk
        am = (rm[:, None] < M) & (kk[None, :] < K)
        lo = tl.load(lo_ptr + rm[:, None] * s_am + kk[None, :] * s_ak, mask=am, other=0)
        hi = tl.load(hi_ptr + rm[:, None] * s_am + kk[None, :] * s_ak, mask=am, other=0)
        b = tl.load(b_ptr + rn[:, None] * s_bn + kk[None, :] * s_bk,
                    mask=(rn[:, None] < N) & (kk[None, :] < K), other=0)
        bt = tl.trans(b)
        lo_acc += tl.dot(lo, bt, out_dtype=tl.int32)
        hi_acc += tl.dot(hi, bt, out_dtype=tl.int32)
    return hi_acc.to(tl.int64) * 128 + lo_acc.to(tl.int64)

@triton.autotune(configs=CONFIGS, key=["M", "N", "K", "R"])
@triton.jit
def _sum2_kernel(alo, ahi, b, sa, sb, clo, chi, d, sc, sd, o, M, N, K, R,
                 s_am, s_ak, s_bn, s_bk, s_cm, s_ck, s_dn, s_dk, s_om, s_on,
                 BR: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    c1 = _dot2(alo, ahi, b, rm, rn, M, N, K, s_am, s_ak, s_bn, s_bk, BM, BN, BK)
    out = Q._scaled(c1, sa, sb, rm, rn, M, N, 1, 1)
    c2 = _dot2(clo, chi, d, rm, rn, M, N, R, s_cm, s_ck, s_dn, s_dk, BM, BN, BR)
    out = out + Q._scaled(c2, sc, sd, rm, rn, M, N, 1, 1)
    tl.store(o + rm[:, None] * s_om + rn[None, :] * s_on, out, mask=(rm[:, None] < M) & (rn[None, :] < N))

def planes(q):
    q = q.to(torch.int32)
    lo = ((q + 64) & 127) - 64
    return lo.to(torch.int8).contiguous(), ((q - lo) >> 7).to(torch.int8).contiguous()

def qmm_sum2(alo, ahi, sa, qb, sb, clo, chi, sc, qd, sd):
    M, K = alo.shape; N = qb.shape[0]; R = clo.shape[1]
    out = torch.empty((M, N), dtype=torch.float32, device=alo.device)
    grid = lambda m: (triton.cdiv(M, m["BM"]), triton.cdiv(N, m["BN"]))
    _sum2_kernel[grid](alo, ahi, qb, sa, sb, clo, chi, qd, sc, sd, out, M, N, K, R,
                       alo.stride(0), alo.stride(1), qb.stride(0), qb.stride(1),
                       clo.stride(0), clo.stride(1), qd.stride(0), qd.stride(1), out.stride(0), out.stride(1),
                       BR=max(32, triton.next_power_of_2(R)), enable_fp_fusion=False)
    return out

def timeit(fn, reps=50):
    for _ in range(5): fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
    ts.sort(); return ts[len(ts) // 2]

dev = "cuda"; g = torch.Generator(device=dev).manual_seed(0)
for M, K, N in ((512, 4864, 896), (512, 896, 4864), (512, 896, 1152), (512, 896, 896), (300, 4864, 896)):
    R = 16
    qa = torch.randint(-2047, 2048, (M, K), device=dev, generator=g, dtype=torch.int16)
    sa = torch.randint(-30, -10, (M,), device=dev, generator=g, dtype=torch.int32)
    qb = torch.randint(-127, 128, (N, K), device=dev, generator=g, dtype=torch.int8)
    sb = torch.randint(-3, 3, (N,), device=dev, generator=g, dtype=torch.int32)
    qc = torch.randint(-2047, 2048, (M, R), device=dev, generator=g, dtype=torch.int16)
    sc = torch.randint(-30, -10, (M,), device=dev, generator=g, dtype=torch.int32)
    qd = torch.randint(-127, 128, (N, R), device=dev, generator=g, dtype=torch.int8)
    sd = torch.randint(-12, -4, (N,), device=dev, generator=g, dtype=torch.int32)
    alo, ahi = planes(qa); clo, chi = planes(qc)
    ref = Q.qmm_sum(qa, sa, qb, sb, 12, 8, qc, sc, qd, sd, 12, 8)
    got = qmm_sum2(alo, ahi, sa, qb, sb, clo, chi, sc, qd, sd)
    same = torch.equal(ref.view(torch.int32), got.view(torch.int32))
    t0 = timeit(lambda: Q.qmm_sum(qa, sa, qb, sb, 12, 8, qc, sc, qd, sd, 12, 8))
    t1 = timeit(lambda: qmm_sum2(alo, ahi, sa, qb, sb, clo, chi, sc, qd, sd))
    print(f"M {M:4d} K {K:5d} N {N:5d}: now {t0:7.1f} us, planes {t1:7.1f} us ({t0 / t1:4.2f}x), "
          f"same bits {same}, config {_sum2_kernel.best_config}")
