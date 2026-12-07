"""The generator of tests/cdcl.rs's sage_like, with the test's xorshift Rng, so its problems
can be made outside the test. usage: sage_like.py SEED WORDS M PROD EQ OUT"""
import sys
M64 = (1 << 64) - 1
class Rng:
    def __init__(s, x): s.x = x & M64
    def next(s):
        s.x ^= (s.x << 13) & M64; s.x ^= s.x >> 7; s.x ^= (s.x << 17) & M64; return s.x
    def below(s, n): return s.next() % n
seed, words, m, prod, eq, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
rng = Rng(0x9e3779b97f4a7c15 ^ seed)
b = [rng.below(256) for _ in range(4 * words)]
val = lambda j: b[4*j] | b[4*j+1] << 8 | b[4*j+2] << 16 | b[4*j+3] << 24
zx = lambda i: f"((_ zero_extend 24) x{i})"
word = lambda j: f"(bvadd (bvadd (bvadd {zx(4*j)} (bvshl {zx(4*j+1)} (_ bv8 32))) (bvshl {zx(4*j+2)} (_ bv16 32))) (bvshl {zx(4*j+3)} (_ bv24 32)))"
def term():
    if rng.below(1000) < prod:
        a = rng.below(words); c = rng.below(words); d = rng.below(words)
        return f"(bvmul (bvadd {word(a)} (bvmul (_ bv4294967295 32) {word(c)})) {word(d)})", ((val(a) - val(c)) * val(d)) & 0xffffffff
    a = rng.below(words)
    if rng.below(2) == 0:
        c = rng.below(words); return f"(bvadd {word(a)} {word(c)})", (val(a) + val(c)) & 0xffffffff
    return word(a), val(a)
s = "(set-logic QF_BV)\n" + "".join(f"(declare-fun x{i} () (_ BitVec 8))\n" for i in range(4 * words))
for _ in range(m):
    a, av = term(); c, cv = term()
    if rng.below(1000) < eq: s += f"(assert (= {a} (_ bv{av} 32)))\n"
    elif av <= cv: s += f"(assert (bvule {a} {c}))\n"
    else: s += f"(assert (bvule {c} {a}))\n"
s += "(check-sat)\n"
open(out, "w").write(s)
