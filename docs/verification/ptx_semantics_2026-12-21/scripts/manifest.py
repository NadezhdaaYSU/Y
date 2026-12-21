#!/usr/bin/env python3
"""Summarise a run.sh case directory without copying its binaries.

    manifest.py CASES OUT_TSV OUT_WRAP

OUT_TSV: one line per case: its launch, the SHA-256 of its PTX (printed by
Coq's printer; the PTX itself is not kept), of each input buffer and of each
mode's output buffer, and whether the three modes stored the same bytes.
OUT_WRAP: exact_pv's index-wrap cases decoded, as the device returned them.
"""
import hashlib
import json
import os
import struct
import sys


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    cases, out_tsv, out_wrap = sys.argv[1:4]
    names = [n for n in open(os.path.join(cases, "cases.txt")).read().split("\n") if n]
    modes = ("jit", "O3", "O0")
    rows = ["case\tgrid\tblock\tptx_sha256\tinputs_sha256\t" + "\t".join(f"{m}_out_sha256" for m in modes) + "\tmodes_identical"]
    same = 0
    for n in names:
        c = json.load(open(os.path.join(cases, n + ".json")))
        ins = ",".join(f"{b['name']}:{sha(os.path.join(cases, f'{n}.{b['name']}.in'))}" for b in c["bufs"])
        outs = []
        for m in modes:
            outs.append(",".join(f"{o}:{sha(os.path.join(cases, f'{n}.{m}.{o}.bin'))}" for o in c["outs"]))
        ident = len(set(outs)) == 1
        same += ident
        rows.append("\t".join([n, "x".join(map(str, c["grid"])), str(c["block"]), sha(os.path.join(cases, c["ptx"])), ins] + outs + [str(ident)]))
    open(out_tsv, "w").write("\n".join(rows) + "\n")
    lines = ["exact_pv, D = 2^30, NV = 1, P[t] = t + 1, V = [1], one thread: Out[0] as int64"]
    for t in (3, 4, 5, 6):
        vals = [struct.unpack("<q", open(os.path.join(cases, f"pv_wrap_T{t}.{m}.Out.bin"), "rb").read())[0] for m in modes]
        lines.append(f"T = {t}: " + ", ".join(f"{m} {v}" for m, v in zip(modes, vals)))
    open(out_wrap, "w").write("\n".join(lines) + "\n")
    print(f"{len(names)} cases, {same} with the same bytes in all three modes")


if __name__ == "__main__":
    main()
