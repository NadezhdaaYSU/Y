"""summarize.py <cpu run csv> <gpu run csv>: the least, median and greatest
time per element of each work and variant over the rounds, as CSV."""
import csv, sys
from collections import defaultdict

def table(rows, key, val):
    d = defaultdict(list)
    for r in rows:
        d[key(r)].append(float(val(r)))
    return {k: (min(v), sorted(v)[len(v) // 2], max(v), len(v)) for k, v in d.items()}

cpu = [r for r in csv.reader(open(sys.argv[1])) if r and r[0] == "run" and r[1].isdigit()]
gpu = [r for r in csv.reader(open(sys.argv[2])) if len(r) == 7 and r[0].isdigit()]
w = csv.writer(sys.stdout)
w.writerow(["device", "work", "variant", "n", "rounds", "min_ns_per_element", "median_ns_per_element", "max_ns_per_element"])
for (work, var, n), (lo, med, hi, k) in sorted(table(cpu, lambda r: (r[3], r[4], r[5]), lambda r: r[7]).items()):
    w.writerow(["cpu", work, var, n, k, f"{lo:.4f}", f"{med:.4f}", f"{hi:.4f}"])
for (var, n), (lo, med, hi, k) in sorted(table(gpu, lambda r: (r[2], r[3]), lambda r: r[6]).items()):
    w.writerow(["gpu", "poly", var, n, k, f"{lo:.4f}", f"{med:.4f}", f"{hi:.4f}"])
