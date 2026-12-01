"""The LM head's dX: Frozen.dx_base's old path (an eager multiply, then the
compiled `exact_product` on Y's GEMM in K pieces) against `_frozen_dx`
(one compiled call through `qmm`), bits and time, on [n][151936] gradients
shaped like the loss's (P - onehot) * w."""
import sys, time, torch
from y_lang.exact import lora, train_lm

torch.manual_seed(0)
V, H = 151936, 896
dev = "cuda"
ops = lora.make_ops(dev, compile=True)
ops.bad = []
w = torch.randint(-127, 128, (H, V), dtype=torch.int8, device=dev)
s0 = torch.zeros(H, 1, dtype=torch.int64, device=dev)
sw = (torch.rand(V, device=dev) * 0.02 + 0.001).float()


def old(dy):
    g = dy.reshape(-1, V).to(torch.float32) * sw
    return ops.matmul(g, w, grad="a", qb=(w, s0))


def new(dy):
    return lora._run(ops, lora._frozen_dx, lora._static(dy.detach(), -1), lora._static(sw), lora._static(w),
                     lora._static(s0), *lora._widths(ops))


def timeit(f, dy, n=20):
    for _ in range(3): f(dy)
    torch.cuda.synchronize(); ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); f(dy); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2] * 1e6


for n in (64, 300, 600):
    P = torch.softmax(torch.randn(n, V, device=dev) * 3, -1)
    tgt = torch.randint(0, V, (n,), device=dev)
    wt = torch.randn(n, device=dev) * 0.01
    dy = (P - torch.zeros_like(P).scatter_(1, tgt[:, None], 1.0)) * wt[:, None]
    dy[0] = 0
    a, b = old(dy), new(dy)
    same = torch.equal(a.view(torch.int32), b.view(torch.int32))
    print(f"n {n}: same bits {same} ({int((a.view(torch.int32) != b.view(torch.int32)).sum())} differ); "
          f"old {timeit(old, dy):.0f} us, new {timeit(new, dy):.0f} us", flush=True)
print("checks recorded:", len(ops.bad))
