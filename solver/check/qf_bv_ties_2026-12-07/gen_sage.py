"""Problems shaped like Sage2's: N input bytes, read as 32-bit little-endian words; M assertions
(bvule A B), each A and B a sum of up to 2 words or of a product (w1 - w2) * w3, the order chosen so
the assertion holds at a random planted assignment (so the problem is SAT).
usage: gen_sage.py SEED NWORDS M PROD EQ OUT  (PROD, EQ: per mille of terms that are products, of
assertions that are equalities to the planted value)"""
import random, sys
seed, K, M, P, E, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
r = random.Random(seed); m32 = 0xffffffff
b = [r.getrandbits(8) for _ in range(4 * K)]
wv = [b[4*j] | b[4*j+1] << 8 | b[4*j+2] << 16 | b[4*j+3] << 24 for j in range(K)]
def zx(i): return f"((_ zero_extend 24) x{i})"
def word(j):
    return (f"(bvadd (bvadd (bvadd {zx(4*j)} (bvshl {zx(4*j+1)} (_ bv8 32))) (bvshl {zx(4*j+2)} (_ bv16 32)))"
            f" (bvshl {zx(4*j+3)} (_ bv24 32)))"), wv[j]
def term():
    if r.randrange(1000) < P:
        (a, av), (c, cv), (d, dv) = word(r.randrange(K)), word(r.randrange(K)), word(r.randrange(K))
        return f"(bvmul (bvadd {a} (bvmul (_ bv4294967295 32) {c})) {d})", ((av - cv) * dv) & m32
    t, tv = word(r.randrange(K))
    if r.random() < 0.5:
        u, uv = word(r.randrange(K)); t, tv = f"(bvadd {t} {u})", (tv + uv) & m32
    return t, tv
L = ["(set-logic QF_BV)"] + [f"(declare-fun x{i} () (_ BitVec 8))" for i in range(4 * K)]
for _ in range(M):
    (a, av), (c, cv) = term(), term()
    if r.randrange(1000) < E:
        L.append(f"(assert (= {a} (_ bv{av} 32)))"); continue
    L.append(f"(assert (bvule {a} {c}))" if av <= cv else f"(assert (bvule {c} {a}))")
L.append("(check-sat)")
open(out, "w").write("\n".join(L) + "\n")
