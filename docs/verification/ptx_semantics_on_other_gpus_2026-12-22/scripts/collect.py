#!/usr/bin/env python3
"""collect.py RESULTS RECORD: one folder per GPU in RECORD/raw, and the tables.

RESULTS/<gpu>/ holds result.tar (from on_gpu.py) and judge.txt (what
`other_gpus.sh judge` said).  RECORD/raw/<gpu>/ gets log.txt, judge.txt,
repeat.tsv, the first lines of each gpu_<mode>.txt (device, driver, ptxas) with
how many cases ran, and one SHA-256 a mode over every output of every case, in
name order: equal hashes are equal bytes.  RECORD/raw/summary.tsv and
races.tsv put the GPUs side by side; a cell of races.tsv is "wrong/launches"
with many launches at once, then the same for launches one at a time.
"""
import hashlib
import os
import sys
import tarfile

results, record = sys.argv[1:]
order = ["rtx4070tis", "t4", "a100", "a10", "l4", "l40s", "h100", "h200", "b200", "b300", "rtxpro6000"]
summary, races = [], {}
for gpu in order:
    d = os.path.join(results, gpu)
    if not os.path.exists(os.path.join(d, "result.tar")) or os.path.getsize(os.path.join(d, "result.tar")) == 0:
        print("no result for", gpu)
        continue
    out = os.path.join(record, "raw", gpu)
    os.makedirs(out, exist_ok=True)
    hashes, heads, count = {}, [], {}
    with tarfile.open(os.path.join(d, "result.tar")) as t:
        members = {m.name: m for m in t.getmembers()}
        read = lambda n: t.extractfile(members[n]).read()
        for n in sorted(members):
            if n.endswith(".bin"):
                part, f = n.split("/")[0], os.path.basename(n)
                mode = f.split(".")[-3]
                h = hashes.setdefault((part, mode), hashlib.sha256())
                data = read(n)
                h.update(f"{f.replace('.' + mode + '.', '.')} {len(data)}\n".encode() + data)
                count[part, mode] = count.get((part, mode), 0) + 1
            elif os.path.basename(n).startswith("gpu_"):
                lines = read(n).decode().splitlines()
                heads.append(f"{n}: " + "; ".join(lines[:4]) + f"; {sum(l.endswith(' ran') for l in lines)} cases ran, {sum('refused' in l for l in lines)} refused")
        log = read("log.txt").decode()
        repeat = read("block/races/repeat.tsv").decode() if "block/races/repeat.tsv" in members else ""
    open(os.path.join(out, "log.txt"), "w").write(log)
    open(os.path.join(out, "gpu.txt"), "w").write("\n".join(heads) + "\n")
    judge = open(os.path.join(d, "judge.txt")).read()
    open(os.path.join(out, "judge.txt"), "w").write(judge)
    with open(os.path.join(out, "outputs.sha256"), "w") as f:
        for (part, mode), h in sorted(hashes.items()):
            f.write(f"{h.hexdigest()}  {part} {mode} ({count[part, mode]} outputs)\n")
    if repeat:
        open(os.path.join(out, "repeat.tsv"), "w").write(repeat)
        for l in repeat.splitlines()[2:]:
            f = l.split("\t")
            races.setdefault((f[0], f[1]), {})[gpu] = [int(x) for x in f[2:8]]
    agree = [l.split(", ")[1].split()[0] + "/" + l.split(": ")[1].split()[0] for l in judge.splitlines() if l.startswith("mode ")]
    rows = [v[gpu] for (n, c), v in races.items() if gpu in v and c == "accepted"]
    bad = [v[gpu] for (n, c), v in races.items() if gpu in v and c.startswith("refused")]
    s = lambda rs, *k: sum(r[i] for r in rs for i in k)
    summary.append([gpu, log.splitlines()[0], " ".join(agree[:3]), " ".join(agree[3:]), len(rows), s(rows, 0, 4), s(rows, 1, 5),
                    len(bad), s(bad, 0, 4), sum(r[1] + r[5] > 0 for r in bad), sum(r[5] > 0 for r in bad),
                    hashes["pv", "jit"].hexdigest()[:12], hashes["block", "jit"].hexdigest()[:12] if ("block", "jit") in hashes else ""])
with open(os.path.join(record, "raw", "summary.tsv"), "w") as f:
    f.write("gpu\tcard\texact_pv cases (jit O3 O0)\tint8 GEMM cases (jit O3 O0)\taccepted kernels\ttheir launches\twrong\trefused kernels\ttheir launches\tseen wrong\tseen wrong in 4096 launches one at a time\texact_pv outputs\tGEMM outputs\n")
    for r in summary:
        f.write("\t".join(map(str, r)) + "\n")
gpus = [r[0] for r in summary if r[7]]
with open(os.path.join(record, "raw", "races.tsv"), "w") as f:
    f.write("kernel\tCoq\t" + "\t".join(gpus) + "\n")
    for (n, c), v in sorted(races.items(), key=lambda x: (x[0][1] != "accepted", x[0][0])):
        f.write(f"{n}\t{c}\t" + "\t".join(f"{v[g][1]}/{v[g][0]} {v[g][5]}/{v[g][4]}" if g in v else "" for g in gpus) + "\n")
print(open(os.path.join(record, "raw", "summary.tsv")).read())
