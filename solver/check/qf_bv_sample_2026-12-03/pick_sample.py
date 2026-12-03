"""The sample: at most 6 files of each family of SMT-LIB 2025's
non-incremental QF_BV, chosen at random with a fixed seed.

    tar --zstd -tvf QF_BV.tar.zst > list.txt
    python3 -I pick_sample.py list.txt > sample.txt

QF_BV.tar.zst: Zenodo record 15493090, 1,732,883,333 bytes,
md5 9bb268ced812a004edfd9876aea025bb.
"""
import collections
import random
import sys

fam = collections.defaultdict(list)
for line in open(sys.argv[1]):
    p = line.split()
    name = p[5]
    if name.endswith(".smt2"):
        fam[name.split("/")[2]].append(name)
r = random.Random(20261203)
for f in sorted(fam):
    xs = sorted(fam[f])
    r.shuffle(xs)
    for name in xs[:6]:
        print(name)
