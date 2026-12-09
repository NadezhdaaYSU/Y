"""Count how often each run-time check left after clang -O2 runs (an experiment build, not shipped).

    python3 -I count_all.py OPT.ll OUT.ll

OPT.ll is the module after `clang -O2 -S -emit-llvm` (the checks clang did not remove). Every
conditional branch with a target block that calls __y_vec_oob (an index against a length),
__y_fact_fail (a value against its @elems or @bounds) or __y_vec_short (a length against its
@min_len) gets a counter, incremented just before the branch; at exit (llvm.global_dtors) the
counters are written to stderr, one line a site: `check LINE COUNT`, LINE the source line the
failing call names, prefixed `fact:` or `vec_:` for the last two kinds. Build OUT.ll with
clang -O0 so nothing moves the counters; the counts depend only on the path the program takes,
not on its speed.
"""
import re
import sys

text = open(sys.argv[1]).read().split("\n")
fail_line = {}  # label of a block calling __y_vec_oob -> source line (or "?")
cur = None
for ln in text:
    m = re.match(r"^([\w.$-]+):", ln)
    if m:
        cur = m.group(1)
        continue
    m = re.search(r"call fastcc void @__y_(vec_oob|fact_fail|vec_short)\(i32 (?:noundef )?(\S+?),", ln)
    if m and cur is not None:
        v = m.group(1)[:4] + ":" + m.group(2) if m.group(1) != "vec_oob" else m.group(2)
        fail_line[cur] = v
br = re.compile(r"^(\s*)br i1 (\S+), label %([\w.$-]+), label %([\w.$-]+)")
out, sites = [], []
for ln in text:
    m = br.match(ln)
    if m and (m.group(3) in fail_line or m.group(4) in fail_line):
        k = len(sites)
        tgt = m.group(3) if m.group(3) in fail_line else m.group(4)
        sites.append(fail_line[tgt])
        ind = m.group(1)
        out.append(f"{ind}%ckl.{k} = load i64, ptr @ck.{k}, align 8")
        out.append(f"{ind}%ckn.{k} = add i64 %ckl.{k}, 1")
        out.append(f"{ind}store i64 %ckn.{k}, ptr @ck.{k}, align 8")
    out.append(ln)
glob = [f"@ck.{k} = internal global i64 0, align 8" for k in range(len(sites))]
fmt = "check %s %llu\n"
glob.append(f'@ck.fmt = private unnamed_addr constant [{len(fmt) + 1} x i8] c"check %s %llu\\0A\\00"')
for k, s in enumerate(sites):
    glob.append(f'@ck.line.{k} = private unnamed_addr constant [{len(s) + 1} x i8] c"{s}\\00"')
dump = ["define internal void @ck.dump() {", "entry:"]
for k in range(len(sites)):
    dump.append(f"  %v.{k} = load i64, ptr @ck.{k}, align 8")
    dump.append(f"  %r.{k} = call i32 (i32, ptr, ...) @dprintf(i32 2, ptr @ck.fmt, ptr @ck.line.{k}, i64 %v.{k})")
dump += ["  ret void", "}",
         "declare i32 @dprintf(i32, ptr, ...)",
         "@llvm.global_dtors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @ck.dump, ptr null }]"]
body = "\n".join(out)
if "@llvm.global_dtors" in body:
    sys.exit("the module already has global destructors")
open(sys.argv[2], "w").write(body + "\n" + "\n".join(glob) + "\n" + "\n".join(dump) + "\n")
print(f"{len(sites)} check sites instrumented, {len(fail_line)} failing blocks, "
      f"{sum(1 for s in sites if s == '?')} without a constant line")
