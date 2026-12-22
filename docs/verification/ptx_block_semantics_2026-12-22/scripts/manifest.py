#!/usr/bin/env python3
"""Summarise a run_block.sh OUT folder without copying its binaries.

    manifest.py OUT OUT_TSV

One line per case: its launch, the SHA-256 of its PTX (printed by Coq's
printer; the PTX itself is not kept), of each input buffer, of Coq's answer
and of each mode's output, and whether all four are the same bytes.
"""
import hashlib
import json
import os
import sys


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    out, tsv = sys.argv[1:3]
    cases, coq = os.path.join(out, "cases"), os.path.join(out, "coq")
    names = [n for n in open(os.path.join(cases, "cases.txt")).read().split("\n") if n]
    modes = ("jit", "O3", "O0")
    rows = ["case\tgrid\tblock\tshared_bytes\tptx_sha256\tinputs_sha256\tcoq_out_sha256\t"
            + "\t".join(f"{m}_out_sha256" for m in modes) + "\tall_identical"]
    same = 0
    for n in names:
        c = json.load(open(os.path.join(cases, n + ".json")))
        ins = ",".join(f"{b['name']}:{sha(os.path.join(cases, n + '.' + b['name'] + '.in'))}" for b in c["bufs"])
        outs = [",".join(f"{o}:{sha(os.path.join(coq, f'{n}.{o}.bin'))}" for o in c["outs"])]
        for m in modes:
            outs.append(",".join(f"{o}:{sha(os.path.join(cases, f'{n}.{m}.{o}.bin'))}" for o in c["outs"]))
        ident = len(set(outs)) == 1
        same += ident
        rows.append("\t".join([n, "x".join(map(str, c["grid"])), "x".join(map(str, c["block"])), str(c["smem"]),
                               sha(os.path.join(cases, c["ptx"])), ins] + outs + [str(ident)]))
    open(tsv, "w").write("\n".join(rows) + "\n")
    print(f"{len(names)} cases, {same} with the same bytes from Coq and in all three modes")


if __name__ == "__main__":
    main()
