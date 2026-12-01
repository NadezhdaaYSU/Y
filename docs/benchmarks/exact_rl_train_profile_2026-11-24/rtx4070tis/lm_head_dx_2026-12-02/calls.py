"""Per lora._run call (NVTX run:<fn>) of an nsys step trace: the CPU's time in
the call, the GPU busy time of the kernels it launched, their count, and the CPU
time from the call's start to its first launch.  python calls.py TRACE.sqlite"""
import sqlite3, sys, collections, bisect, re

db = sqlite3.connect(sys.argv[1]); q = lambda s: db.execute(s).fetchall()
S = dict(q("select id, value from StringIds"))
runs = []
for s, e, t, txt, tid in q("select start, end, globalTid, text, textId from NVTX_EVENTS where eventType = 59 and end is not null"):
    n = txt or S.get(tid, "?")
    if n.startswith("run:"): runs.append([s, e, t, n, 0, 0, None, None, None])
runs.sort()
starts = [r[0] for r in runs]
ks = q("select k.start, k.end, r.start, r.globalTid from CUPTI_ACTIVITY_KIND_KERNEL k join CUPTI_ACTIVITY_KIND_RUNTIME r on k.correlationId = r.correlationId")
for ks_, ke, ls, t in ks:
    i = bisect.bisect_right(starts, ls) - 1
    while i >= 0 and not (runs[i][0] <= ls <= runs[i][1] and runs[i][2] == t): i -= 1
    if i < 0: continue
    r = runs[i]; r[4] += ke - ks_; r[5] += 1
    r[6] = ls if r[6] is None else min(r[6], ls)
    r[7] = ks_ if r[7] is None else min(r[7], ks_)
    r[8] = ke if r[8] is None else max(r[8], ke)
agg = collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0])
for s, e, t, n, busy, cnt, first, g0, g1 in runs:
    a = agg[n]; a[0] += 1; a[1] += e - s; a[2] += busy; a[3] += cnt
    a[4] += (first - s) if first else 0; a[5] += (g1 - g0) if g0 else 0
print("calls  CPU ms  GPU busy ms  GPU span ms  kernels  CPU to 1st launch ms   fn")
for n, (c, cpu, busy, cnt, pre, span) in sorted(agg.items(), key=lambda x: -x[1][1]):
    print(f"{c:5d} {cpu / 1e6:7.1f} {busy / 1e6:12.1f} {span / 1e6:12.1f} {cnt:8d} {pre / 1e6:12.1f}            {n}")
# the slowest forward calls: CPU against GPU
for fn in ("run:_layer_forward", "run:_layer_backward"):
    rs = [r for r in runs if r[3] == fn]
    if not rs: continue
    print(f"\n{fn}: per call CPU us / GPU busy us / kernels / CPU before 1st launch us (first 6, then the median)")
    for r in rs[:6]:
        print(f"  {(r[1] - r[0]) / 1e3:8.0f} {r[4] / 1e3:8.0f} {r[5]:5d} {((r[6] or r[0]) - r[0]) / 1e3:8.0f}")
    m = sorted(rs, key=lambda r: r[1] - r[0])[len(rs) // 2]
    print(f"  median: {(m[1] - m[0]) / 1e3:8.0f} {m[4] / 1e3:8.0f} {m[5]:5d} {((m[6] or m[0]) - m[0]) / 1e3:8.0f}")
