import re, sys, collections
# stop_sites.py PTX SOURCE: each stop call in PTX, with the source line it names.
ptx = open(sys.argv[1]).read().split("\n"); src = open(sys.argv[2]).read().split("\n")
sites = collections.Counter()
for i, l in enumerate(ptx):
    m = re.search(r"call (__y_stop_\w+), \(", l)
    if not m: continue
    # the line number is the first argument, an immediate moved into a register just before
    for j in range(i - 1, max(0, i - 30), -1):
        mm = re.search(r"st\.param\.b32 \[__y_c0\], (%r\d+);", ptx[j])
        if mm:
            reg = mm.group(1)
            for k in range(j - 1, max(0, j - 30), -1):
                m3 = re.search(r"mov\.b32 " + re.escape(reg) + r", (\d+);", ptx[k])
                if m3:
                    line = int(m3.group(1)); sites[(m.group(1), line)] += 1; break
            break
for (kind, line), n in sorted(sites.items(), key=lambda x: x[0][1]):
    print(f"  line {line:5} {kind:22} x{n}  {src[line-1].strip()[:110]}")
