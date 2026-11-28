import random, torch, triton
from y_lang.exact import qmm as Q, train_lm as T
torch.manual_seed(0)
dev = "cuda"
# dx shapes per projection, M ~ one GRPO piece of tokens: (name, M, N = in features, K = out features), rank 16
shapes = [("q", 400, 896, 1152), ("o", 400, 896, 896), ("gate/up", 400, 896, 4864), ("down", 400, 4864, 896),
          ("down 3000", 3000, 4864, 896), ("gate 3000", 3000, 896, 4864)]
R = 16
def ops(M, N, K):
    a = torch.randn(M, K, device=dev)
    qa, sa = T.q8(a, bits=12)
    b = torch.randint(-127, 128, (N, K), device=dev).to(torch.int8)
    sb = torch.zeros(N, 1, dtype=torch.int64, device=dev)
    c = torch.randn(M, R, device=dev)
    qc, sc = T.q8(c, bits=12)
    d = torch.randn(N, R, device=dev, dtype=torch.float64) * 0.03
    qd, sd = T.q8(d, bits=8)
    return qa, sa, b, sb, qc, sc, qd, sd
for name, M, N, K in shapes:
    qa, sa, b, sb, qc, sc, qd, sd = ops(M, N, K)
    fused = lambda: Q.qmm_sum(qa, sa, b, sb, 12, 8, qc, sc, qd, sd, 12, 8)
    sep = lambda: Q.qmm(qa, sa, b, sb, 12, 8) + Q.qmm(qc, sc, qd, sd, 12, 8)
    f1 = lambda: Q.qmm(qa, sa, b, sb, 12, 8)
    assert torch.equal(fused().view(torch.int32), sep().view(torch.int32))
    arms = {"fused": fused, "two+add": sep, "frozen only": f1}
    best = {k: float("inf") for k in arms}
    for _ in range(7):
        order = list(arms); random.shuffle(order)
        for k in order:
            best[k] = min(best[k], triton.testing.do_bench(arms[k], warmup=10, rep=40))
    print(f"{name:10s} M={M} N={N} K={K}: " + "  ".join(f"{k} {v*1000:7.1f} us" for k, v in best.items()), flush=True)
