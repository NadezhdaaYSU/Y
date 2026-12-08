"""minXOR(a, b, c, d) of Hacker's Delight unrolled at width W: for a <= x <= b and c <= y <= d,
x ^ y < minXOR is asserted, which no values satisfy (unsat). Our own encoding.
    python3 -I gen_minxor.py W OUT"""
import sys
W, OUT = int(sys.argv[1]), sys.argv[2]
bv = lambda v: f"(_ bv{v} {W})"
L = ["(set-logic QF_BV)"] + [f"(declare-fun {n} () (_ BitVec {W}))" for n in "abcdxy"]
a, c = "a", "c"
for k, i in enumerate(range(W - 1, -1, -1)):
    m = bv(1 << i); negm = bv((1 << W) - (1 << i))
    L += [f"(declare-fun a{k} () (_ BitVec {W}))", f"(declare-fun c{k} () (_ BitVec {W}))"]
    c1 = f"(not (= (bvand (bvand (bvnot {a}) {c}) {m}) {bv(0)}))"
    c2 = f"(not (= (bvand (bvand {a} (bvnot {c})) {m}) {bv(0)}))"
    ta = f"(bvand (bvor {a} {m}) {negm})"
    tc = f"(bvand (bvor {c} {m}) {negm})"
    L.append(f"(assert (= a{k} (ite {c1} (ite (bvule {ta} b) {ta} {a}) {a})))")
    L.append(f"(assert (= c{k} (ite {c1} {c} (ite {c2} (ite (bvule {tc} d) {tc} {c}) {c}))))")
    a, c = f"a{k}", f"c{k}"
L += ["(assert (bvule a x))", "(assert (bvule x b))", "(assert (bvule c y))", "(assert (bvule y d))",
      f"(assert (bvult (bvxor x y) (bvxor {a} {c})))", "(check-sat)"]
open(OUT, "w").write("\n".join(L) + "\n")
