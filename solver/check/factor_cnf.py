"""CNF of "a * b == N, a > 1, b > 1" for w-bit a and b (array multiplier,
Tseitin gates): what a bit-blaster makes of a bit-vector multiply. N prime:
unsatisfiable. usage: factor_cnf.py W N OUT"""
import sys

w, N, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
nv = 0
cls = []


def new():
    global nv
    nv += 1
    return nv


def AND(x, y):
    z = new()
    cls.extend([[-z, x], [-z, y], [z, -x, -y]])
    return z


def XOR(x, y):
    z = new()
    cls.extend([[-z, x, y], [-z, -x, -y], [z, -x, y], [z, x, -y]])
    return z


def OR(x, y):
    z = new()
    cls.extend([[z, -x], [z, -y], [-z, x, y]])
    return z


def full_add(x, y, c):
    s1 = XOR(x, y)
    s = XOR(s1, c)
    co = OR(AND(x, y), AND(s1, c))
    return s, co


a = [new() for _ in range(w)]
b = [new() for _ in range(w)]
F = new()
cls.append([-F])  # the constant false
acc = [F] * (2 * w)
for i in range(w):
    row = [F] * i + [AND(a[j], b[i]) for j in range(w)] + [F] * (w - i)
    c = F
    nxt = []
    for k in range(2 * w):
        s, c = full_add(acc[k], row[k], c)
        nxt.append(s)
    acc = nxt
for k in range(2 * w):
    cls.append([acc[k]] if (N >> k) & 1 else [-acc[k]])
cls.append(a[1:])  # a > 1: some bit above bit 0
cls.append(b[1:])
with open(out, "w") as f:
    f.write(f"p cnf {nv} {len(cls)}\n")
    for c in cls:
        f.write(" ".join(map(str, c)) + " 0\n")
