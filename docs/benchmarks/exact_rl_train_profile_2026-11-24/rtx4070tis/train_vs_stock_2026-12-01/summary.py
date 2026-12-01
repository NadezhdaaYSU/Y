"""Per-step minima: Y (base, norm) from profile_train outputs, stock from its records."""
import json, re, glob, os, sys
O = os.path.dirname(os.path.abspath(__file__))
best = {}
def keep(arm, step, s): best[(arm, step)] = min(s, best.get((arm, step), float("inf")))
for arm in ("base", "norm"):
    for f in sorted(glob.glob(f"{O}/{arm}[0-9].txt")):
        for m in re.finditer(r"^step (\d+): ([0-9.]+) s, (\d+) tokens, mismatch (\d+), (.*)$", open(f).read(), re.M):
            if m.group(4) != "0" or "the record" not in m.group(5): sys.exit(f"{f} step {m.group(1)}: not the record")
            keep(arm, int(m.group(1)), float(m.group(2)))
for f in sorted(glob.glob(f"{O}/stock[0-9].json")):
    for t in json.load(open(f))["times"]:
        keep(t["arm"], t["step"], t["s"])
arms = sorted({a for a, _ in best})
for lo, hi in ((2, 9), (4, 9)):
    steps = range(lo, hi + 1)
    tot = {a: sum(best[(a, s)] for s in steps) for a in arms if all((a, s) in best for s in steps)}
    print(f"steps {lo}-{hi}, sum of per-step minima (s):", {a: round(v, 3) for a, v in tot.items()})
    if "train_compile" in tot:
        for a in ("base", "norm"):
            if a in tot: print(f"  {a} takes {tot[a] / tot['train_compile']:.2f}x train_compile, {tot[a] / tot.get('train_eager', float('nan')):.2f}x train_eager")
    if "base" in tot and "norm" in tot:
        print(f"  norm against base: {100 * (1 - tot['norm'] / tot['base']):.1f}% less")
print("per step (base, norm, train_compile):")
for s in range(1, 11):
    print(f"  {s:2d}", *(f"{best.get((a, s), float('nan')):7.3f}" for a in ("base", "norm", "train_compile")))
