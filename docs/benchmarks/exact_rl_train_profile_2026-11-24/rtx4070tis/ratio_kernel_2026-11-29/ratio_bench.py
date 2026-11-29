"""Kernel time at training shapes: the p kernel, the ratio kernel (P = p / l
as float32 in the kernel) and the compiled float64 Python path the
backward ran before (0f80e6b). Minimum over interleaved rounds; bits checked.
    python ratio_bench.py PYTHON_DIR"""
import math, sys, torch
sys.path.insert(0, sys.argv[1])
from y_lang.exact import attention as A, attn_weights_kernel as K, model as _m  # noqa: model sets Inductor flags
dev = "cuda"; table = A._table(dev); g = torch.Generator(device=dev).manual_seed(0)
def ev(fn, n=20):
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    fn(); torch.cuda.synchronize(); s.record()
    for _ in range(n): fn()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / n * 1e3

def py(s_int, a, sk, mask):
    s_int = s_int.to(torch.float64); sk = sk.to(torch.float64)
    blocked = mask < -1.0
    logit = s_int * a * sk
    m = torch.where(blocked, torch.full_like(logit, torch.finfo(torch.float64).min), logit).amax(dim=-1, keepdim=True)
    tq = torch.round(m - logit)
    tq = torch.where(blocked, torch.full_like(tq, 1 << 30), tq).clamp(0, 1 << 30)
    p = A.exp2_neg_q16_16(tq, table)
    p = torch.where(blocked, torch.zeros_like(p), p)
    l = p.sum(dim=-1, keepdim=True)
    return (p.to(torch.float64) / l.to(torch.float64).clamp(min=1.0)).to(torch.float32)
cpy = torch.compile(py, dynamic=True)
for R, T, Q in ((14196, 507, 507), (6132, 438, 438), (13664, 976, 976), (14 * 128, 128, 128)):
    NH = 14; b = R // (NH * Q)
    s = torch.randint(-1032256, 1032257, (R, T), device=dev, generator=g).float()
    a = (torch.rand(R, device=dev, generator=g, dtype=torch.float64) * 0.02 + 1e-5) / 8 * math.log2(math.e) * 65536
    sk = torch.rand(R // Q, T, device=dev, generator=g) * 0.03 + 1e-5
    mask = torch.triu(torch.full((Q, T), -1e9, device=dev), diagonal=1).repeat(b, 1)
    P, l, fb = K.launch_ratio(s, a, sk, mask, table, Q, NH, A.LN2_Q30, A.RECIP6_Q32)
    p, l2, fb2 = K.launch(s, a, sk, mask, table, Q, NH, A.LN2_Q30, A.RECIP6_Q32)
    ref = (p.double() / l2.double().clamp(min=1.0)[:, None]).float()
    P64, _, fb64 = K.launch_ratio(s, a, sk, mask, table, Q, NH, A.LN2_Q30, A.RECIP6_Q32, force64=True)
    s4 = s.reshape(b, NH, Q, T); a4 = a.reshape(b, NH, Q, 1); sk4 = sk.reshape(b, NH, 1, T); m4 = mask.reshape(b, 1, Q, T)
    Pc = cpy(s4, a4, sk4, m4).reshape(R, T)
    same = torch.equal(P.view(torch.int32), ref.view(torch.int32)) and torch.equal(l, l2) and torch.equal(P64.view(torch.int32), ref.view(torch.int32)) and torch.equal(Pc.view(torch.int32), ref.view(torch.int32))
    best = {"p kernel": 9e9, "ratio kernel": 9e9, "compiled f64 path": 9e9}
    for _ in range(5):
        best["p kernel"] = min(best["p kernel"], ev(lambda: K.launch(s, a, sk, mask, table, Q, NH, A.LN2_Q30, A.RECIP6_Q32)))
        best["ratio kernel"] = min(best["ratio kernel"], ev(lambda: K.launch_ratio(s, a, sk, mask, table, Q, NH, A.LN2_Q30, A.RECIP6_Q32)))
        best["compiled f64 path"] = min(best["compiled f64 path"], ev(lambda: cpy(s4, a4, sk4, m4)))
    print(f"R {R} T {T}: same bits {same}, ratio fallback rows {int((fb & 2).ne(0).sum())}, softmax fallback {int((fb & 1).ne(0).sum())}; " + ", ".join(f"{k} {v:.1f} us" for k, v in best.items()), flush=True)
