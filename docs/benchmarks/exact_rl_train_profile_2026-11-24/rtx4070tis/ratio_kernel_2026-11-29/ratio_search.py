"""Find 3-key rows (tq 0, t1, t2, so p = 2^28 and two exp2 weights) whose
float32(p * (1/L)) differs from float32(p / L), and count the elements a
guard of 8 (an earlier draft's; the kernel's is 3) sends to the divide.
    python ratio_search.py PYTHON_DIR SEED ITERATIONS TOP_N STOP_AFTER
(t1, t2 uniform in 0 .. TOP_N * 2^16; 2^24 rows an iteration.)"""
import sys, torch
sys.path.insert(0, sys.argv[1])
from y_lang.exact import attention as A
dev = "cuda"; table = A._table(dev); g = torch.Generator(device=dev).manual_seed(int(sys.argv[2]))
TOP = int(sys.argv[4]) * 65536
found = []; guard = 0; total = 0
import time; t0 = time.time()
for it in range(int(sys.argv[3])):
    n = 1 << 24
    t = torch.randint(0, TOP, (n, 2), device=dev, generator=g)
    t = torch.cat([torch.zeros(n, 1, dtype=torch.int64, device=dev), t], 1)
    p = A.exp2_neg_q16_16(t, table)
    L = p.sum(1, keepdim=True).clamp(min=1).double()
    pf = p.double()
    z = pf * (1.0 / L)
    ref = (pf / L).float()
    fast = z.float()
    low = z.view(torch.int64) & ((1 << 29) - 1)
    near = (low - (1 << 28)).abs() <= 8
    guard += int(near.sum()); total += n * 3
    bad = (fast.view(torch.int32) != ref.view(torch.int32)).any(1)
    if bad.any():
        for i in bad.nonzero().flatten().tolist()[:4]:
            j = int((fast[i].view(torch.int32) != ref[i].view(torch.int32)).nonzero()[0])
            found.append((t[i].tolist(), p[i].tolist(), bool(near[i].any()), int(low[i, j]) - (1 << 28)))
            print("tq", found[-1][0], "p", found[-1][1], "guard", found[-1][2], "offset", found[-1][3], flush=True)
    if len(found) >= int(sys.argv[5]): break
print(f"{time.time() - t0:.0f} s, elements {total}, guard fired {guard} ({guard / total:.2e}), mismatches {len(found)}")
