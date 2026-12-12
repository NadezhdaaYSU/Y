"""select_blast.py <full run csv> <out list>: the 30 files of the timing
sample, drawn (seed 20261212) from the files whose blast took 0.3 to 20 s
in the full run of 0cf0420 (solver/check/.. full_0cf0420.csv, 2026-12-09)."""
import csv, random, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r['blast_s'] and 0.3 <= float(r['blast_s']) <= 20]
random.seed(20261212)
pick = sorted(random.sample(rows, 30), key=lambda r: r['file'])
with open(sys.argv[2], 'w') as f:
    for r in pick:
        f.write(f"{r['file']},{r['blast_s']}\n")
