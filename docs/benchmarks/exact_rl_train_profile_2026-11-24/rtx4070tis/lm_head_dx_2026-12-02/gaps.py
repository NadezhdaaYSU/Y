"""GPU time of an nsys step trace by kind, and the GPU's idle gaps by size and by
the NVTX ranges (innermost and outermost) open on the launching thread when the
kernel after the gap was launched.  python gaps.py TRACE.sqlite"""
import sqlite3, sys, collections, bisect, re

db = sqlite3.connect(sys.argv[1]); q = lambda s: db.execute(s).fetchall()
S = dict(q("select id, value from StringIds"))
api = {c: (s, t) for s, t, c in q("select start, globalTid, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME")}
rng = collections.defaultdict(list)
for s, e, t, txt, tid in q("select start, end, globalTid, text, textId from NVTX_EVENTS where eventType = 59 and end is not null"):
    rng[t].append((s, e, re.sub(r":\d+$", "", txt or S.get(tid, "?"))))
for t in rng: rng[t].sort()

def stack(t, ts):
    return [r[2] for r in rng.get(t, ()) if r[0] <= ts <= r[1]]

def cat(n):
    if re.match(r"(_qmm|_mlp_kernel|y_int8_mm|_int8_bmm_kernel|exact_pv|_attn_|_norm|_qmm_cols)", n) \
            or "cutlass" in n or "gemm" in n or "Kernel2" in n: return "products" if not n.startswith("_norm") else "kernels"
    if n.startswith("triton_"): return "glue"
    if n.startswith("_"): return "kernels"
    return "eager"

ks = sorted(q("select start, end, demangledName, correlationId from CUPTI_ACTIVITY_KIND_KERNEL"))
t0, t1 = ks[0][0], max(k[1] for k in ks)
kinds = collections.defaultdict(int)
for s, e, n, c in ks:
    kinds[cat(S[n].split("(")[0].replace("void ", "").strip())] += e - s
print(f"{len(ks)} kernels, span {(t1 - t0) / 1e6:.1f} ms")
print("by kind:", {k: f"{v / 1e6:.1f}" for k, v in sorted(kinds.items())})
# idle: span minus the union of kernel intervals
gaps = []; end = ks[0][1]
for s, e, n, c in ks[1:]:
    if s > end:
        a = api.get(c)
        st = stack(a[1], a[0]) if a else []
        gaps.append((s - end, st, a[0] - end if a else None))
    end = max(end, e)
idle = sum(g[0] for g in gaps)
print(f"idle {idle / 1e6:.1f} ms in {len(gaps)} gaps")
bins = [(0, 2e3), (2e3, 5e3), (5e3, 2e4), (2e4, 1e5), (1e5, 1e6), (1e6, 1e12)]
for lo, hi in bins:
    g = [x for x in gaps if lo <= x[0] < hi]
    print(f"  {lo / 1e3:7.0f}-{hi / 1e3:<7.0f} us: {len(g):6d} gaps, {sum(x[0] for x in g) / 1e6:6.1f} ms")
by = collections.defaultdict(lambda: [0, 0])
for d, st, _ in gaps:
    if d < 5e3: continue
    k = (st[0] if st else "-") + " > " + (st[-1] if st else "-")
    by[k][0] += d; by[k][1] += 1
print("gaps of 5 us or more, by (outermost > innermost) range of the next launch:")
for k, (d, n) in sorted(by.items(), key=lambda x: -x[1][0])[:25]:
    print(f"  {d / 1e6:6.1f} ms {n:5d}  {k[:110]}")
by2 = collections.defaultdict(lambda: [0, 0])
for d, st, _ in gaps:
    if d >= 5e3: continue
    k = st[-1] if st else "-"
    by2[k][0] += d; by2[k][1] += 1
print("gaps under 5 us, by innermost range:")
for k, (d, n) in sorted(by2.items(), key=lambda x: -x[1][0])[:12]:
    print(f"  {d / 1e6:6.1f} ms {n:5d}  {k[:110]}")
