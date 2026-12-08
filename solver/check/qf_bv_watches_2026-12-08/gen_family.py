"""minXOR family for the test: problem s (seed) at width 9 + s % 3, with two random bits of a, b, c
or d fixed (each fix keeps it unsat).
    python3 -I gen_family.py SEED OUT"""
import random, subprocess, sys
s, OUT = int(sys.argv[1]), sys.argv[2]
W = 9 + s % 3
subprocess.run([sys.executable, "-I", __file__.replace("gen_family.py", "gen_minxor.py"), str(W), OUT], check=True)
rng = random.Random(0x5EED ^ s)
lines = open(OUT).read().splitlines()
fix = []
for _ in range(2):
    v = rng.choice("abcd"); i = rng.randrange(W); bit = rng.randrange(2)
    fix.append(f"(assert (= ((_ extract {i} {i}) {v}) #b{bit}))")
k = lines.index("(check-sat)")
open(OUT, "w").write("\n".join(lines[:k] + fix + lines[k:]) + "\n")
