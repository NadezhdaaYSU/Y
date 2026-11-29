"""Kernel time at training shapes: the p kernel (then Inductor's fold, not
timed here), the folding kernel. Minimum over interleaved rounds."""
import math, sys, torch
sys.path.insert(0, sys.argv[1])
from y_lang.exact import attention as A, attn_weights_kernel as K
dev = "cuda"; table = A._table(dev); g = torch.Generator(device=dev).manual_seed(0)
def ev(fn, n=20):
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    fn(); torch.cuda.synchronize(); s.record()
    for _ in range(n): fn()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / n * 1e3
for R, T, Q in ((14196, 507, 507), (6132, 438, 438), (13664, 976, 976)):
    NH = 14
    s = torch.randint(-1032256, 1032257, (R, T), device=dev, generator=g).float()
    a = (torch.rand(R, device=dev, generator=g, dtype=torch.float64) * 0.02 + 1e-5) / 8 * math.log2(math.e) * 65536
    sk = torch.rand(R // Q, T, device=dev, generator=g) * 0.03 + 1e-5
    sv = (torch.rand(R // Q, T, device=dev, generator=g) * 0.03 + 1e-5).double()
    mask = torch.triu(torch.full((Q, T), -1e9, device=dev), diagonal=1).repeat(R // (NH * Q), 1)
    best = {"p kernel": 9e9, "fold kernel": 9e9}
    for _ in range(5):
        best["p kernel"] = min(best["p kernel"], ev(lambda: K.launch(s, a, sk, mask, table, Q, NH, A.LN2_Q30, A.RECIP6_Q32)))
        best["fold kernel"] = min(best["fold kernel"], ev(lambda: K.launch_fold(s, a, sk, sv, mask, table, Q, NH, A.LN2_Q30, A.RECIP6_Q32)))
    print(f"R {R} T {T}: " + ", ".join(f"{k} {v:.1f} us" for k, v in best.items()))
