#!/usr/bin/env python3
"""Turns a one-k refutation Q_a1b{B}k{k}g{g}U{U}r3.cnf (the engine's upper(): element i is the integer i in [0, U],
variable 3i+q+1 says "i has colour q", clauses: every element has a colour, every listed solution set is not all one
colour, and 0 has colour 0) into a rado-symbolic-1 certificate with constant polynomials (k = [k, 0]), so that
gen_class.py can write the Lean theorem. For each solution set it finds one solution of u1+...+uk + g = B*u0 whose
values all lie in the set (a small dynamic program); Lean checks that solution, not this program.
usage: perk_cert.py Q.cnf B k g U OUT.json"""
import sys, json
cnf, B, k, g, U, outp = sys.argv[1], *map(int, sys.argv[2:6]), sys.argv[6]
sets, seen = [], set()
for line in open(cnf):
    if line.startswith('p') or line.startswith('c'): continue
    lits = [int(x) for x in line.split()[:-1]]
    if lits and all(l < 0 for l in lits):
        S = tuple(sorted({(-l - 1) // 3 for l in lits}))      # the same set for each colour; a trimmed formula may keep only some
        if S not in seen: seen.add(S); sets.append(list(S))
def realise(S):
    # a multiset of k values from S (repetition allowed) with sum T = B*z - g, for some z in S
    for z in S:
        T = B * z - g
        if T < 0: continue
        # reach[n][s]: can n values from S sum to s; keep one predecessor
        reach = [dict() for _ in range(k + 1)]; reach[0][0] = None
        for n in range(k):
            for s in reach[n]:
                for v in S:
                    if s + v <= T and s + v not in reach[n + 1]: reach[n + 1][s + v] = v
        if T in reach[k]:
            mult = {}; s = T
            for n in range(k, 0, -1):
                v = reach[n][s]; mult[v] = mult.get(v, 0) + 1; s -= v
            return z, mult
    return None
sols = []
for S in sets:
    r = realise(S)
    if r is None: sys.exit(f'no solution inside set {S}')
    z, mult = r
    sols.append(dict(parts=[[[m], v] for v, m in sorted(mult.items())], z=z))
assert g % B == 0, 'g/B must be an integer element'
T, D = ([3, 3, 1], 1) if B == 1 else ([2 * B * B, B, 1], B ** 3)     # the formula's U/g = T(k)/D
if g * (T[0] + T[1] * k + T[2] * k * k) != U * D: sys.exit(f'U = {U} is not g*T(k)/D for this family')
sols.append(dict(parts=[[[k], 0]], z=g // B))                 # 0,...,0 + g = B*(g/B), for Cert.check
C = dict(format='rado-symbolic-1', colours=3, k=[k, 0], g=g, j0=0, b=B, top=T, top_den=D,
         elements=[[i] for i in range(U + 1)], solutions=sols, zero=0, gg=g // B)
json.dump(C, open(outp, 'w'))
print(f'{len(sets)} solution sets realised, U = {U}')
