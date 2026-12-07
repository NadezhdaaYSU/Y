"""Planted bit-vector problems: N inputs of width W, M assertions term == value, each term a random
tree over the inputs (depth D) evaluated at a random planted assignment. usage: gen_planted.py SEED N W M D OUT"""
import random, sys
seed, N, W, M, D, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
r = random.Random(seed); mask = (1 << W) - 1
val = [r.getrandbits(W) for _ in range(N)]
def h(x): return f"#x{x:0{W//4}x}"
def term(d):
    if d == 0 or r.random() < 0.2:
        i = r.randrange(N); return f"x{i}", val[i]
    op = r.choice(["bvadd", "bvmul", "bvxor", "bvand", "bvor", "bvsub", "bvadd", "bvxor"])
    a, av = term(d - 1)
    if op == "bvmul" and r.random() < 0.5:
        c = r.getrandbits(W) | 1; return f"(bvmul {a} {h(c)})", (av * c) & mask
    b, bv = term(d - 1)
    f = {"bvadd": lambda: av + bv, "bvmul": lambda: av * bv, "bvxor": lambda: av ^ bv, "bvand": lambda: av & bv,
         "bvor": lambda: av | bv, "bvsub": lambda: av - bv}[op]
    return f"({op} {a} {b})", f() & mask
lines = ["(set-logic QF_BV)"] + [f"(declare-fun x{i} () (_ BitVec {W}))" for i in range(N)]
for _ in range(M):
    t, v = term(D)
    lines.append(f"(assert (= {t} {h(v)}))")
lines.append("(check-sat)")
open(out, "w").write("\n".join(lines) + "\n")
