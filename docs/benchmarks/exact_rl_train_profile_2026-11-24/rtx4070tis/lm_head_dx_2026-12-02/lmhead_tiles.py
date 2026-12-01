"""qmm's tiles on the LM head's dX (M rows x N = 896 over K = 151,936, two
digits): the autotuner's first call at each row count (what `_qmm` did
before it took a fixed tile past MAX_K), `_qmm`'s fixed tile, each config's
median time, and that every config gives the same bits."""
import time, torch, triton
from y_lang.exact import qmm as Q

torch.manual_seed(0)
K, N = 151936, 896
qb = torch.randint(-127, 128, (N, K), dtype=torch.int8, device="cuda")
sb = torch.zeros(N, dtype=torch.int64, device="cuda")
cfgs = Q._qmm_kernel.configs
kern = Q._qmm_kernel.fn


def run(cfg, lo, hi, sa, M):
    out = torch.empty(M, N, dtype=torch.float32, device="cuda")
    kw = dict(cfg.kwargs)
    grid = (triton.cdiv(M, kw["BM"]), triton.cdiv(N, kw["BN"]))
    kern[grid](lo, hi, qb, sa, sb, out, M, N, K, lo.stride(0), lo.stride(1), qb.stride(0), qb.stride(1),
               sa.stride(0), sb.stride(0), out.stride(0), out.stride(1), Q._bucket(M), Q._bucket(N), Q._bucket(K),
               TWO=True, num_warps=cfg.num_warps, num_stages=cfg.num_stages, **kw)
    return out


def med(f, n=7):
    f(); torch.cuda.synchronize(); ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2] * 1e6


for M in (64, 200, 400, 700):
    qa = torch.randint(-2047, 2048, (M, K), dtype=torch.int32, device="cuda")
    lo, hi = Q.digit_planes(qa)
    sa = torch.zeros(M, dtype=torch.int64, device="cuda")
    ref = torch.empty(M, N, dtype=torch.float32, device="cuda")
    grid = lambda meta: (triton.cdiv(M, meta["BM"]), triton.cdiv(N, meta["BN"]))  # noqa: E731
    torch.cuda.synchronize(); t = time.perf_counter()
    Q._qmm_kernel[grid](lo, hi, qb, sa, sb, ref, M, N, K, lo.stride(0), lo.stride(1), qb.stride(0), qb.stride(1),
                        sa.stride(0), sb.stride(0), ref.stride(0), ref.stride(1), Q._bucket(M), Q._bucket(N),
                        Q._bucket(K), TWO=True)
    torch.cuda.synchronize()
    first = (time.perf_counter() - t) * 1e3
    fixed = Q._qmm(lo, hi, sa, qb, sb, True)
    assert torch.equal(fixed.view(torch.int32), ref.view(torch.int32))
    again = med(lambda: Q._qmm(lo, hi, sa, qb, sb, True))
    row = []
    for c in cfgs:
        if c.kwargs["BN"] > 896: continue
        o = run(c, lo, hi, sa, M)
        assert torch.equal(o.view(torch.int32), ref.view(torch.int32)), c
        row.append((med(lambda: run(c, lo, hi, sa, M)), f"{c.kwargs['BM']}x{c.kwargs['BN']}x{c.kwargs['BK']} w{c.num_warps} s{c.num_stages}"))
    row.sort()
    print(f"M {M}: autotuner's first call {first:.0f} ms; _qmm's fixed tile {again:.0f} us; best: " +
          ", ".join(f"{n} {t:.0f}" for t, n in row[:4]) + f"; worst {row[-1][1]} {row[-1][0]:.0f}", flush=True)
