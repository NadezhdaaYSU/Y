#!/usr/bin/env python3
"""Writes a class theorem: a class certificate (rado-symbolic-1 JSON) as a Lean `Cert`, the hints that match each clause of
the class's CNF (YGate<PREFIX>.cnf, read again from the DIMACS file by tools/lean_gate.py) to its reason, and the theorem for
the equation x1 + ... + xk + c = B*y itself. Not trusted: Lean checks what it writes. build.py calls it.
usage: class_theorem.py CERT.json EXPECTED.lean NAME PREFIX OUT.lean"""
import sys, json, re
cert, expected, name, prefix, target = sys.argv[1:6]        # the gate modules are G<PREFIX>.*, their namespaces YGate<PREFIX>
C = json.load(open(cert))
def add(p, q): n = max(len(p), len(q)); return [(p[i] if i < len(p) else 0) + (q[i] if i < len(q) else 0) for i in range(n)]
def mul(p, q):
    r = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q): r[i + j] += a * b
    return r
def shift(p, s):
    out = []
    for c in reversed(p): out = add(mul(out, [s, 1]), [c]) if out else [c]
    return out
def ev(p, x): return sum(c * x ** i for i, c in enumerate(p))
def need_shift(p, j0):
    for s in range(j0, j0 + 1000):
        if ev(p, s) < 0: raise SystemExit(f'negative {p} at {s}')
        if all(c >= 0 for c in shift(p, s)): return s
    raise SystemExit(f'no shift for {p}')
k, g, j0, E = C['k'], C['g'], C['j0'], C['elements']
T, D, B = C.get('top', [3, 3, 1]), C.get('top_den', 1), C.get('b', 1)
kp, topj = [1], [0]
for cf in T: topj = add(topj, [cf * x for x in kp]); kp = mul(kp, k)
top = [g * x for x in topj]; assert all(x % D == 0 for x in top); top = [x // D for x in top]
polys = [k, top] + E + [add(top, [-x for x in e]) for e in E] + [m for s in C['solutions'] for m, _ in s['parts']]
sh = max(need_shift(p, j0) for p in polys)
# the CNF as Lean has it
txt = open(expected).read()
body = txt[txt.index('def cnf'):txt.index('def stmt')]
cnf = []
for line in body.splitlines():
    if line.strip().startswith('['):
        lits = [int(x) if x.startswith('-') else int(x) for x in re.findall(r'Int\.(?:ofNat|negSucc) \(?(\d+)\)?|(-?\d+)', line) and []]
        toks = re.findall(r'Int\.ofNat (\d+)|Int\.negSucc (\d+)|-(\d+)', line)
        lits = [int(a) if a else (-(int(b) + 1) if b else -int(c)) for a, b, c in toks]
        if lits: cnf.append(lits)
supp = [frozenset({i for _, i in s['parts']} | {s['z']}) for s in C['solutions']]
first = {}
for idx, t in enumerate(supp): first.setdefault(t, idx)
zero, gg = C['zero'], C['gg']
hints, seq = [], []      # clauses checked in order (chkClauses2): hint 3 = current solution, 4 = next one in the list
for cl in cnf:
    if len(cl) == 3 and all(l > 0 for l in cl) and cl == [cl[0], cl[0] + 1, cl[0] + 2] and (cl[0] - 1) % 3 == 0: hints.append(0)
    elif cl == [3 * zero + 1]: hints.append(1)
    elif cl == [3 * gg + 2]: hints.append(2)
    else:
        assert all(l < 0 for l in cl), cl
        t = frozenset((-l - 1) // 3 for l in cl)
        idx = first.get(t)
        if idx is None: idx = next(i for i, u in enumerate(supp) if u <= t)   # a solution inside the clause's set
        if seq and seq[-1] == idx: hints.append(3)
        elif not seq: seq.append(idx); hints.append(3)
        else: seq.append(idx); hints.append(4)
C['solutions'] = [C['solutions'][i] for i in seq] or C['solutions'][:1]
L = lambda p: '[' + ', '.join(str(x) for x in p) + ']'
sols = ',\n    '.join('{ parts := [' + ', '.join(f'{{ m := {L(m)}, i := {i} }}' for m, i in s['parts']) + f'], z := {s["z"]} }}' for s in C['solutions'])
print(f'{name}: {len(cnf)} clauses, {len(E)} elements, {len(C["solutions"])} solutions, shift {sh}, k = {k[0]} + {k[1]} j, j >= {j0}', file=sys.stderr)
kmin = k[0] + k[1] * j0
hk_str = f'(hk : kk = {k[0]})' if k[1] == 0 else f'(hk : kk % {k[1]} = {k[0] % k[1]})'
ob_str = '⟨0, by omega⟩' if k[1] == 0 else f'⟨kk / {k[1]}, by omega⟩'
cls_str = f'k = {k[0]}' if k[1] == 0 else f'k ≡ {k[0] % k[1]} (mod {k[1]})'
def poly_str(var):
    terms = []
    for i in reversed(range(len(T))):
        cf = T[i]
        if cf == 0: continue
        base = var if i == 1 else (f'{var} ^ {i}' if i > 1 else '')
        if i == 0: terms.append(str(cf))
        elif cf == 1: terms.append(base)
        else: terms.append(f'{cf} * {base}')
    return ' + '.join(terms)
general = B >= 2 and T == [2 * B * B, B, 1] and D == B ** 3 and kmin >= B * B
kj = f"((({k[0]} + {k[1]} * j : Nat) : Int))"
exact = '' if not general else f'''
/-- The exact value: with N0 = (k - {B} + c)/{g} · ({g}·({poly_str("k")})/{D}), every 3-colouring of 1 .. N0 + 1 has a
monochromatic solution of x1 + ... + xk + c = {B}·y, and some 3-colouring of 1 .. N0 has none
(the colouring of `lower`). So the Rado number is N0 + 1, for {cls_str}, k ≥ {kmin}, {g} ∣ k - {B} + c ≥ 1. -/
theorem exact (kk : Nat) {hk_str} (hk0 : {kmin} ≤ kk) (c : Int)
    (ht : 1 ≤ (kk : Int) - {B} + c) (hg : ({g} : Int) ∣ (kk : Int) - {B} + c) :
    (∀ χ : Int → Fin 3, MonoE χ kk (1 + ((kk : Int) - {B} + c) / {g} * ({g} * ({poly_str("(kk : Int)")}) / {D})) c {B}) ∧
    (∃ χ : Int → Fin 3, ¬ MonoE χ kk (((kk : Int) - {B} + c) / {g} * ({g} * ({poly_str("(kk : Int)")}) / {D})) c {B}) := by
  refine ⟨fun χ => rado kk hk hk0 c (by omega) hg χ, ?_⟩
  obtain ⟨d, hd⟩ := hg
  obtain ⟨j, rfl⟩ : ∃ j : Nat, kk = {k[0]} + {k[1]} * j := {ob_str}
  have h2 : ({g} * ({poly_str(kj)})) = {D} * ev C.top j := by rw [C_top]; simp [ev] <;> grind
  have edd : ({kj} - {B} + c) / {g} = d := by rw [hd, Int.mul_ediv_cancel_left _ (by decide)]
  rw [h2, Int.mul_ediv_cancel_left _ (by decide), edd]
  refine ⟨fun x => cell {B} {kj} ({kj} - {B} + c) (d * ev C.top j) (x - 1), ?_⟩
  apply lower {B} _ _ _ c ({k[0]} + {k[1]} * j) rfl (by decide) (by omega) ht rfl
  · rw [hd]; grind
  · have hk9 : ({kmin} : Int) ≤ {kj} := by omega
    have := Int.mul_le_mul_of_nonneg_right hk9 (by omega : (0 : Int) ≤ {kj})
    omega
'''
general1 = B == 1 and T == [3, 3, 1] and D == 1 and kmin >= 1
if general1:
    exact = f'''
/-- The exact value: with N0 = (k - 1 + c)/{g} · ({g}·(k^2 + 3k + 3)), every 3-colouring of 1 .. N0 + 1 has a
monochromatic solution of x1 + ... + xk + c = y, and some 3-colouring of 1 .. N0 has none (the colouring of
`lower1`). So the Rado number is N0 + 1 = 1 + (k - 1 + c)(k^2 + 3k + 3), for {cls_str}, k ≥ {kmin},
{g} ∣ k - 1 + c ≥ 1. -/
theorem exact (kk : Nat) {hk_str} (hk0 : {kmin} ≤ kk) (c : Int)
    (ht : 1 ≤ (kk : Int) - 1 + c) (hg : ({g} : Int) ∣ (kk : Int) - 1 + c) :
    (∀ χ : Int → Fin 3, MonoE χ kk (1 + ((kk : Int) - 1 + c) / {g} * ({g} * ({poly_str("(kk : Int)")}) / 1)) c 1) ∧
    (∃ χ : Int → Fin 3, ¬ MonoE χ kk (((kk : Int) - 1 + c) / {g} * ({g} * ({poly_str("(kk : Int)")}) / 1)) c 1) := by
  refine ⟨fun χ => rado kk hk hk0 c (by omega) hg χ, ?_⟩
  obtain ⟨d, hd⟩ := hg
  obtain ⟨j, rfl⟩ : ∃ j : Nat, kk = {k[0]} + {k[1]} * j := {ob_str}
  have h2 : ({g} * ({poly_str(kj)})) = 1 * ev C.top j := by rw [C_top]; simp [ev] <;> grind
  have edd : ({kj} - 1 + c) / {g} = d := by rw [hd, Int.mul_ediv_cancel_left _ (by decide)]
  rw [h2, Int.mul_ediv_cancel_left _ (by decide), edd]
  refine ⟨fun x => cell1 {kj} ({kj} - 1 + c) (x - 1), ?_⟩
  apply lower1 _ _ _ c ({k[0]} + {k[1]} * j) rfl (by omega) ht rfl
  rw [hd]; grind
'''
if general or general1:
    exact += f'''
/-- The same, with N0 named: {D}·N0 = (k - {B} + c)·({poly_str("k")}). -/
theorem exact2 (kk : Nat) {hk_str} (hk0 : {kmin} ≤ kk) (c : Int)
    (ht : 1 ≤ (kk : Int) - {B} + c) (hg : ({g} : Int) ∣ (kk : Int) - {B} + c) :
    ∃ N0 : Int, {D} * N0 = ((kk : Int) - {B} + c) * ({poly_str("(kk : Int)")}) ∧
      (∀ χ : Int → Fin 3, MonoE χ kk (1 + N0) c {B}) ∧ (∃ χ : Int → Fin 3, ¬ MonoE χ kk N0 c {B}) := by
  have hex := exact kk hk hk0 c ht hg
  refine ⟨((kk : Int) - {B} + c) / {g} * ({g} * ({poly_str("(kk : Int)")}) / {D}), ?_, hex.1, hex.2⟩
  obtain ⟨d, hd⟩ := hg
  obtain ⟨j, rfl⟩ : ∃ j : Nat, kk = {k[0]} + {k[1]} * j := {ob_str}
  have h2 : ({g} * ({poly_str(kj)})) = {D} * ev C.top j := by rw [C_top]; simp [ev] <;> grind
  rw [h2, Int.mul_ediv_cancel_left _ (by decide), hd, Int.mul_ediv_cancel_left _ (by decide)]
  grind
'''
# very large certificates: the compiler's check of the certificate's definition can pass the default time limit (a time limit only)
hb = 'set_option maxHeartbeats 0\n' if len(C['solutions']) > 6000 else ''
# and no compiled code for the two large definitions (decide +kernel never runs compiled code; the compiler needed over 10 GB at k = 23)
nc = 'noncomputable ' if len(C['solutions']) > 6000 else ''
exact_ax = f'#print axioms YRado.{name}.exact\n#print axioms YRado.{name}.exact2' if (general or general1) else ''
out = f'''import Rado.Lower1
import G{prefix}.Check

set_option autoImplicit false
set_option maxRecDepth 1000000
{hb}
namespace YRado.{name}
open YRado

/-- The class certificate {cert.split("/")[-1]}, as written by the engine. -/
{nc}def C : Cert := {{
  k := {L(k)}, g := {g}, B := {B}, j0 := {j0}, sh := {sh},
  top := {L(top)},
  E := [{", ".join(L(e) for e in E)}],
  sols := [
    {sols}],
  zero := {zero}, gg := {gg} }}

{nc}def hints : List Nat := {L(hints)}

theorem check_ok : C.check = true := by decide +kernel

theorem clauses_ok : chkClauses2 C YGate{prefix}.cnf hints C.sols = true := by decide +kernel

theorem unsat : ¬ ∃ a : Nat → Bool, ∀ c ∈ YGate{prefix}.cnf, ∃ l ∈ c, a l.natAbs = decide (0 < l) := by
  have h := YGate{prefix}.check_stmt; unfold YGate{prefix}.stmt at h; exact h

theorem Q (j : Nat) (hj : C.j0 ≤ j) (χ : Int → Fin 3) : MonoQ χ (ev C.k j).toNat (ev C.top j) C.g C.B :=
  C.sound2 check_ok YGate{prefix}.cnf hints clauses_ok unsat j hj χ

theorem C_k : C.k = {L(k)} := rfl
theorem C_top : C.top = {L(top)} := rfl
theorem C_g : C.g = {g} := rfl
theorem C_B : C.B = {B} := rfl
theorem C_j0 : C.j0 = {j0} := rfl

/-- x1 + ... + xk + c = {B}·y in 3 colours, for {cls_str} with k ≥ {kmin}, and c with
{g} ∣ k - {B} + c ≥ 0: every 3-colouring of the integers 1 .. N has a monochromatic solution, where
N = 1 + (k - {B} + c)/{g} · ({g}·({poly_str("k")}) / {D}). -/
theorem rado (kk : Nat) {hk_str} (hk0 : {kmin} ≤ kk) (c : Int)
    (ht : 0 ≤ (kk : Int) - {B} + c) (hg : ({g} : Int) ∣ (kk : Int) - {B} + c) (χ : Int → Fin 3) :
    MonoE χ kk (1 + ((kk : Int) - {B} + c) / {g} * ({g} * ({poly_str("(kk : Int)")}) / {D})) c {B} := by
  obtain ⟨d, hd⟩ := hg
  have hd0 : 0 ≤ d := by omega
  obtain ⟨j, rfl⟩ : ∃ j : Nat, kk = {k[0]} + {k[1]} * j := {ob_str}
  have hj : C.j0 ≤ j := by rw [C_j0]; omega
  have hQ := Q j hj
  have ek : ev C.k j = (({k[0]} + {k[1]} * j : Nat) : Int) := by rw [C_k]; simp [ev] <;> omega
  have ekn : (ev C.k j).toNat = {k[0]} + {k[1]} * j := by rw [ek]; omega
  have etop : ({g} * ({poly_str(f"(({k[0]} + {k[1]} * j : Nat) : Int)")}) / {D}) = ev C.top j := by
    have h2 : ({g} * ({poly_str(f"(({k[0]} + {k[1]} * j : Nat) : Int)")})) = {D} * ev C.top j := by
      rw [C_top]; simp [ev] <;> grind
    rw [h2, Int.mul_ediv_cancel_left _ (by decide)]
  have edd : ((({k[0]} + {k[1]} * j : Nat) : Int) - {B} + c) / {g} = d := by
    rw [hd, Int.mul_ediv_cancel_left _ (by decide)]
  rw [edd, etop]
  rw [ekn, C_g, C_B] at hQ
  exact subst hd0 (by rw [hd]) hQ χ

{exact}
end YRado.{name}

#print axioms YRado.{name}.rado
{exact_ax}'''
open(target, 'w').write(out)
