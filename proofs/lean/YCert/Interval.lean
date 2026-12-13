import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Rat.Cast.Lemmas
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Data.List.Forall2
import Mathlib.Tactic.FieldSimp

/-!
# Checking a `prove` block's certificate in Lean

A Y `prove` block states that `lhs REL rhs` holds at every real point of a box.
Y proves it by splitting the box and evaluating with rounded interval
arithmetic, and writes a certificate: the split tree, and for each leaf the
bounds of every square root. `partOk` re-does each leaf of a part of the tree
in exact rational interval arithmetic (square roots excepted: their bounds
come from the certificate and are checked by squaring), and `partOk_sound`
and `holds_start` prove, once, that parts that check make the statement true
over the reals.

`decide +kernel` evaluates `partOk` in Lean's kernel: no compiled code, no
`native_decide`, no `Lean.ofReduceBool`. Everything it calls computes with
the natural-number functions the kernel runs with GMP (`Nat.add`, `Nat.mul`,
`Nat.ble` and so on, called directly rather than through `+` or `≤`, whose
instances the kernel would unfold at every step). The numbers are fractions
`(p - q) / (d + 1)` that are never reduced: each operation is a few products,
where `ℚ` would also take a gcd, which made the kernel several times slower.
-/

namespace YCert

/-! ## Statements -/

/-- An expression of a `prove` block: `var i` is the i-th variable, `letv j`
the j-th let (which may use the variables and the lets before it). -/
inductive E where
  | var (i : Nat)
  | letv (j : Nat)
  | const (q : ℚ)
  | add (a b : E)
  | sub (a b : E)
  | mul (a b : E)
  | div (a b : E)
  | neg (a : E)
  | sqrt (a : E)
  | abs (a : E)
  | square (a : E)
  | pow (a : E) (n : Nat)
  | min (a b : E)
  | max (a b : E)

/-- The real value of an expression: `xs` the variables, `lv` the lets. -/
noncomputable def E.eval (xs : List ℝ) (lv : List ℝ) : E → ℝ
  | .var i => xs.getD i 0
  | .letv j => lv.getD j 0
  | .const q => (q : ℝ)
  | .add a b => a.eval xs lv + b.eval xs lv
  | .sub a b => a.eval xs lv - b.eval xs lv
  | .mul a b => a.eval xs lv * b.eval xs lv
  | .div a b => a.eval xs lv / b.eval xs lv
  | .neg a => -a.eval xs lv
  | .sqrt a => Real.sqrt (a.eval xs lv)
  | .abs a => |a.eval xs lv|
  | .square a => a.eval xs lv ^ 2
  | .pow a n => a.eval xs lv ^ n
  | .min a b => Min.min (a.eval xs lv) (b.eval xs lv)
  | .max a b => Max.max (a.eval xs lv) (b.eval xs lv)

/-- The lets' values, in order, each seeing the ones before it. -/
noncomputable def letVals (xs : List ℝ) : List E → List ℝ → List ℝ
  | [], acc => acc
  | e :: es, acc => letVals xs es (acc ++ [e.eval xs acc])

/-- Every division's divisor is not 0 and every square root's argument is at
least 0, so Lean's conventions `y / 0 = 0` and `√y = 0` for `y < 0` are not
used. The conditions are listed in post-order (operands first, left before
right). -/
noncomputable def E.ok (xs : List ℝ) (lv : List ℝ) : E → Prop
  | .var _ => True
  | .letv _ => True
  | .const _ => True
  | .add a b => a.ok xs lv ∧ b.ok xs lv
  | .sub a b => a.ok xs lv ∧ b.ok xs lv
  | .mul a b => a.ok xs lv ∧ b.ok xs lv
  | .div a b => a.ok xs lv ∧ b.ok xs lv ∧ b.eval xs lv ≠ 0
  | .neg a => a.ok xs lv
  | .sqrt a => a.ok xs lv ∧ 0 ≤ a.eval xs lv
  | .abs a => a.ok xs lv
  | .square a => a.ok xs lv
  | .pow a _ => a.ok xs lv
  | .min a b => a.ok xs lv ∧ b.ok xs lv
  | .max a b => a.ok xs lv ∧ b.ok xs lv

/-- The lets are defined, each where it is computed. -/
def letsOk (xs : List ℝ) : List E → List ℝ → Prop
  | [], _ => True
  | e :: es, acc => e.ok xs acc ∧ letsOk xs es (acc ++ [e.eval xs acc])

inductive Rel where
  | gt
  | ge
  | lt
  | le

def Rel.holds : Rel → ℝ → ℝ → Prop
  | .gt, a, b => a > b
  | .ge, a, b => a ≥ b
  | .lt, a, b => a < b
  | .le, a, b => a ≤ b

/-- A statement: its lets, both sides and the relation between them. -/
structure Prog where
  lets : List E
  lhs : E
  rhs : E
  rel : Rel

/-- The statement holds at the point `xs`. -/
def Prog.holds (p : Prog) (xs : List ℝ) : Prop :=
  let lv := letVals xs p.lets []
  p.rel.holds (p.lhs.eval xs lv) (p.rhs.eval xs lv)

/-- Every division and square root of the statement is defined at `xs`. -/
def Prog.defined (p : Prog) (xs : List ℝ) : Prop :=
  let lv := letVals xs p.lets []
  letsOk xs p.lets [] ∧ p.lhs.ok xs lv ∧ p.rhs.ok xs lv

/-! ## Facts about the kernel's tests on `Nat` -/

theorem ble_false {a b : Nat} (h : Nat.ble a b = false) : b < a := by
  rcases Nat.lt_or_ge b a with h' | h'
  · exact h'
  · rw [Nat.ble_eq_true_of_le h'] at h; cases h
theorem blt_true {a b : Nat} (h : Nat.blt a b = true) : a < b := by
  rw [Nat.blt_eq] at h; exact h
theorem blt_false {a b : Nat} (h : Nat.blt a b = false) : b ≤ a := by
  rcases Nat.lt_or_ge a b with h' | h'
  · have : Nat.blt a b = true := by rw [Nat.blt_eq]; exact h'
    rw [this] at h; cases h
  · exact h'
theorem blt_eq_true {a b : Nat} (h : a < b) : Nat.blt a b = true := by
  rw [Nat.blt_eq]; exact h
theorem blt_eq_false {a b : Nat} (h : b ≤ a) : Nat.blt a b = false := by
  cases hb : Nat.blt a b
  · rfl
  · exact absurd (blt_true hb) (by omega)
theorem beq_true {a b : Nat} (h : Nat.beq a b = true) : a = b := Nat.eq_of_beq_eq_true h
theorem beq_false {a b : Nat} (h : Nat.beq a b = false) : a ≠ b := Nat.ne_of_beq_eq_false h
theorem beq_eq_true {a b : Nat} (h : a = b) : Nat.beq a b = true := by
  cases hb : Nat.beq a b
  · exact absurd h (beq_false hb)
  · rfl
theorem beq_eq_false {a b : Nat} (h : a ≠ b) : Nat.beq a b = false := by
  cases hb : Nat.beq a b
  · rfl
  · exact absurd (beq_true hb) h
theorem mod_def (k : Nat) : Nat.mod k 2 = k % 2 := rfl

/-! ## Fractions the kernel computes quickly -/

/-- The rational `(p - q) / (d + 1)`; the denominator is never 0. -/
structure Q where
  p : Nat
  q : Nat
  d : Nat
deriving DecidableEq

namespace Q

noncomputable def toReal (a : Q) : ℝ := ((a.p : ℝ) - (a.q : ℝ)) / ((a.d : ℝ) + 1)

/-- `(a - b) / (d + 1)`, with one of the two parts 0. -/
def norm (a b d : Nat) : Q := ⟨Nat.sub a b, Nat.sub b a, d⟩
/-- The denominator of a product, less 1. -/
def dd (a b : Q) : Nat := Nat.sub (Nat.mul (Nat.succ a.d) (Nat.succ b.d)) 1

def zero : Q := ⟨0, 0, 0⟩
def one : Q := ⟨1, 0, 0⟩
def ofRat (r : ℚ) : Q := ⟨r.num.toNat, (-r.num).toNat, Nat.sub r.den 1⟩
def neg (a : Q) : Q := ⟨a.q, a.p, a.d⟩
def add (a b : Q) : Q :=
  norm (Nat.add (Nat.mul a.p (Nat.succ b.d)) (Nat.mul b.p (Nat.succ a.d)))
    (Nat.add (Nat.mul a.q (Nat.succ b.d)) (Nat.mul b.q (Nat.succ a.d))) (dd a b)
def sub (a b : Q) : Q := add a (neg b)
def mul (a b : Q) : Q :=
  norm (Nat.add (Nat.mul a.p b.p) (Nat.mul a.q b.q)) (Nat.add (Nat.mul a.p b.q) (Nat.mul a.q b.p))
    (dd a b)
def le (a b : Q) : Bool :=
  Nat.ble (Nat.add (Nat.mul a.p (Nat.succ b.d)) (Nat.mul b.q (Nat.succ a.d)))
    (Nat.add (Nat.mul b.p (Nat.succ a.d)) (Nat.mul a.q (Nat.succ b.d)))
def isPos (a : Q) : Bool := Nat.blt a.q a.p
def isNonneg (a : Q) : Bool := Nat.ble a.q a.p
def isNeg (a : Q) : Bool := Nat.blt a.p a.q
def isNonpos (a : Q) : Bool := Nat.ble a.p a.q
/-- `1 / a`, for `a` not 0. -/
def inv (a : Q) : Q :=
  cond (Nat.blt a.q a.p) ⟨Nat.succ a.d, 0, Nat.sub (Nat.sub a.p a.q) 1⟩
    ⟨0, Nat.succ a.d, Nat.sub (Nat.sub a.q a.p) 1⟩
/-- `a ^ k`: `|p - q| ^ k`, negative when `p < q` and `k` is odd. -/
def pow (a : Q) (k : Nat) : Q :=
  let m := Nat.pow (Nat.add (Nat.sub a.p a.q) (Nat.sub a.q a.p)) k
  let e := Nat.sub (Nat.pow (Nat.succ a.d) k) 1
  cond (Nat.blt a.p a.q && Nat.beq (Nat.mod k 2) 1) ⟨0, m, e⟩ ⟨m, 0, e⟩
def min (a b : Q) : Q := cond (le a b) a b
def max (a b : Q) : Q := cond (le a b) b a

theorem den_pos (a : Q) : (0 : ℝ) < (a.d : ℝ) + 1 := by positivity

theorem cast_pred (x : Nat) (h : 1 ≤ x) : ((Nat.sub x 1 : ℕ) : ℝ) + 1 = (x : ℝ) := by
  rw [Nat.sub_eq, ← Nat.cast_add_one, Nat.sub_add_cancel h]

theorem cast_subs (a b : Nat) : ((Nat.sub a b : ℕ) : ℝ) - ((Nat.sub b a : ℕ) : ℝ) = (a : ℝ) - b := by
  simp only [Nat.sub_eq]
  rcases le_total a b with h | h
  · rw [Nat.sub_eq_zero_of_le h, Nat.cast_sub h]
    push_cast
    ring
  · rw [Nat.sub_eq_zero_of_le h, Nat.cast_sub h]
    push_cast
    ring

theorem toReal_norm (a b d : Nat) : (norm a b d).toReal = ((a : ℝ) - b) / ((d : ℝ) + 1) := by
  unfold norm toReal
  rw [cast_subs]

theorem cast_dd (a b : Q) : ((dd a b : ℕ) : ℝ) + 1 = ((a.d : ℝ) + 1) * ((b.d : ℝ) + 1) := by
  unfold dd
  have h1 : 1 ≤ Nat.mul (Nat.succ a.d) (Nat.succ b.d) := by
    rw [Nat.mul_eq]
    exact Nat.one_le_iff_ne_zero.mpr (Nat.mul_ne_zero (Nat.succ_ne_zero _) (Nat.succ_ne_zero _))
  rw [cast_pred _ h1, Nat.mul_eq, Nat.succ_eq_add_one, Nat.succ_eq_add_one]
  push_cast
  ring

theorem toReal_zero : zero.toReal = 0 := by simp [zero, toReal]
theorem toReal_one : one.toReal = 1 := by simp [one, toReal]

theorem toNat_sub (a : ℤ) : ((a.toNat : ℕ) : ℝ) - (((-a).toNat : ℕ) : ℝ) = (a : ℝ) := by
  have h := congrArg (Int.cast (R := ℝ)) (Int.toNat_sub_toNat_neg a)
  push_cast at h
  exact h

theorem toReal_ofRat (r : ℚ) : (ofRat r).toReal = (r : ℝ) := by
  unfold ofRat toReal
  dsimp only
  rw [cast_pred _ r.pos, Rat.cast_def, toNat_sub]

theorem toReal_neg (a : Q) : (neg a).toReal = -a.toReal := by
  unfold neg toReal
  ring

theorem toReal_add (a b : Q) : (add a b).toReal = a.toReal + b.toReal := by
  unfold add
  rw [toReal_norm, cast_dd]
  unfold toReal
  have ha := den_pos a
  have hb := den_pos b
  simp only [Nat.add_eq, Nat.mul_eq, Nat.succ_eq_add_one]
  push_cast
  field_simp
  ring

theorem toReal_sub (a b : Q) : (sub a b).toReal = a.toReal - b.toReal := by
  unfold sub
  rw [toReal_add, toReal_neg]
  ring

theorem toReal_mul (a b : Q) : (mul a b).toReal = a.toReal * b.toReal := by
  unfold mul
  rw [toReal_norm, cast_dd]
  unfold toReal
  have ha := den_pos a
  have hb := den_pos b
  simp only [Nat.add_eq, Nat.mul_eq]
  push_cast
  field_simp
  ring

theorem toReal_pow (a : Q) (k : Nat) : (pow a k).toReal = a.toReal ^ k := by
  have e1 : ((Nat.sub (Nat.pow (Nat.succ a.d) k) 1 : ℕ) : ℝ) + 1 = ((a.d : ℝ) + 1) ^ k := by
    have h1 : 1 ≤ Nat.pow (Nat.succ a.d) k := by
      rw [Nat.pow_eq]; exact Nat.one_le_pow _ _ (Nat.succ_pos _)
    rw [cast_pred _ h1, Nat.pow_eq, Nat.succ_eq_add_one]
    push_cast
    ring
  unfold pow
  dsimp only
  unfold toReal
  rw [div_pow]
  rcases lt_or_ge a.p a.q with h | h
  · have hm : ((Nat.pow (Nat.add (Nat.sub a.p a.q) (Nat.sub a.q a.p)) k : ℕ) : ℝ)
        = ((a.q : ℝ) - a.p) ^ k := by
      rw [Nat.pow_eq, Nat.add_eq, Nat.sub_eq, Nat.sub_eq, Nat.sub_eq_zero_of_le h.le, Nat.zero_add]
      push_cast [Nat.cast_sub h.le]
      ring
    have e2 : ((a.p : ℝ) - a.q) = -((a.q : ℝ) - a.p) := by ring
    rcases Nat.even_or_odd k with hk | hk
    · have hc : (Nat.blt a.p a.q && Nat.beq (Nat.mod k 2) 1) = false := by
        have : Nat.mod k 2 ≠ 1 := by rw [mod_def, Nat.even_iff.mp hk]; decide
        rw [beq_eq_false this, Bool.and_false]
      rw [hc, Bool.cond_false]
      dsimp only
      rw [e1, hm, e2, hk.neg_pow]
      simp
    · have hc : (Nat.blt a.p a.q && Nat.beq (Nat.mod k 2) 1) = true := by
        rw [blt_eq_true h, beq_eq_true (by rw [mod_def]; exact Nat.odd_iff.mp hk)]
        rfl
      rw [hc, Bool.cond_true]
      dsimp only
      rw [e1, hm, e2, hk.neg_pow]
      simp only [Nat.cast_zero, zero_sub, neg_div]
  · have hm : ((Nat.pow (Nat.add (Nat.sub a.p a.q) (Nat.sub a.q a.p)) k : ℕ) : ℝ)
        = ((a.p : ℝ) - a.q) ^ k := by
      rw [Nat.pow_eq, Nat.add_eq, Nat.sub_eq, Nat.sub_eq, Nat.sub_eq_zero_of_le h, Nat.add_zero]
      push_cast [Nat.cast_sub h]
      ring
    have hc : (Nat.blt a.p a.q && Nat.beq (Nat.mod k 2) 1) = false := by
      rw [blt_eq_false h, Bool.false_and]
    rw [hc, Bool.cond_false]
    dsimp only
    rw [e1, hm]
    simp

theorem ne_zero_of_toReal {a : Q} (h : a.toReal ≠ 0) : a.p ≠ a.q := by
  intro hn
  apply h
  simp [toReal, hn]

theorem toReal_inv (a : Q) (h : a.p ≠ a.q) : (inv a).toReal = a.toReal⁻¹ := by
  unfold inv
  have hd := den_pos a
  cases hb : Nat.blt a.q a.p
  · rw [Bool.cond_false]
    have hlt : a.p < a.q := lt_of_le_of_ne (blt_false hb) h
    unfold toReal
    dsimp only
    rw [cast_pred _ (by simp only [Nat.sub_eq]; omega)]
    simp only [Nat.sub_eq, Nat.succ_eq_add_one]
    rw [Nat.cast_sub hlt.le, inv_div]
    push_cast
    rw [div_eq_div_iff (by linarith [(show (a.p : ℝ) < a.q by exact_mod_cast hlt)])
      (by linarith [(show (a.p : ℝ) < a.q by exact_mod_cast hlt)])]
    ring
  · rw [Bool.cond_true]
    have hlt : a.q < a.p := blt_true hb
    unfold toReal
    dsimp only
    rw [cast_pred _ (by simp only [Nat.sub_eq]; omega)]
    simp only [Nat.sub_eq, Nat.succ_eq_add_one]
    rw [Nat.cast_sub hlt.le, inv_div]
    push_cast
    ring

theorem le_iff (a b : Q) : le a b = true ↔ a.toReal ≤ b.toReal := by
  unfold le toReal
  rw [Nat.ble_eq, div_le_div_iff₀ (den_pos a) (den_pos b)]
  simp only [Nat.add_eq, Nat.mul_eq, Nat.succ_eq_add_one]
  constructor
  · intro h
    have := (Nat.cast_le (α := ℝ)).mpr h
    push_cast at this
    nlinarith
  · intro h
    have : (((a.p * (b.d + 1) + b.q * (a.d + 1) : ℕ)) : ℝ) ≤
        ((b.p * (a.d + 1) + a.q * (b.d + 1) : ℕ) : ℝ) := by
      push_cast
      nlinarith
    exact_mod_cast this

theorem toReal_min (a b : Q) : (Q.min a b).toReal = Min.min a.toReal b.toReal := by
  unfold Q.min
  cases h : le a b
  · rw [Bool.cond_false, min_eq_right]
    have := mt (le_iff a b).mpr (by simp [h])
    linarith [not_le.mp this]
  · rw [Bool.cond_true, min_eq_left ((le_iff a b).mp h)]

theorem toReal_max (a b : Q) : (Q.max a b).toReal = Max.max a.toReal b.toReal := by
  unfold Q.max
  cases h : le a b
  · rw [Bool.cond_false, max_eq_left]
    have := mt (le_iff a b).mpr (by simp [h])
    linarith [not_le.mp this]
  · rw [Bool.cond_true, max_eq_right ((le_iff a b).mp h)]

theorem num_cast (a : Q) : ((a.p : ℝ) - a.q) = a.toReal * ((a.d : ℝ) + 1) := by
  unfold toReal
  field_simp [(den_pos a).ne']

theorem pos_of {a : Q} (h : isPos a = true) : 0 < a.toReal := by
  unfold isPos at h
  rw [Nat.blt_eq] at h
  unfold toReal
  exact div_pos (by have : (a.q : ℝ) < a.p := by exact_mod_cast h
                    linarith) (den_pos a)
theorem nonneg_of {a : Q} (h : isNonneg a = true) : 0 ≤ a.toReal := by
  unfold isNonneg at h
  rw [Nat.ble_eq] at h
  unfold toReal
  exact div_nonneg (by have : (a.q : ℝ) ≤ a.p := by exact_mod_cast h
                       linarith) (den_pos a).le
theorem neg_of {a : Q} (h : isNeg a = true) : a.toReal < 0 := by
  unfold isNeg at h
  rw [Nat.blt_eq] at h
  unfold toReal
  exact div_neg_of_neg_of_pos (by have : (a.p : ℝ) < a.q := by exact_mod_cast h
                                  linarith) (den_pos a)
theorem nonpos_of {a : Q} (h : isNonpos a = true) : a.toReal ≤ 0 := by
  unfold isNonpos at h
  rw [Nat.ble_eq] at h
  unfold toReal
  exact div_nonpos_of_nonpos_of_nonneg (by have : (a.p : ℝ) ≤ a.q := by exact_mod_cast h
                                           linarith) (den_pos a).le

end Q

/-! ## Interval arithmetic -/

/-- An interval `[lo, hi]`. -/
abbrev I := Q × Q

/-- The real `y` lies in the interval. -/
def InI (y : ℝ) (r : I) : Prop := r.1.toReal ≤ y ∧ y ≤ r.2.toReal

def iadd (a b : I) : I := (Q.add a.1 b.1, Q.add a.2 b.2)
def isub (a b : I) : I := (Q.sub a.1 b.2, Q.sub a.2 b.1)
def ineg (a : I) : I := (Q.neg a.2, Q.neg a.1)
def imul (a b : I) : I :=
  (Q.min (Q.min (Q.mul a.1 b.1) (Q.mul a.1 b.2)) (Q.min (Q.mul a.2 b.1) (Q.mul a.2 b.2)),
   Q.max (Q.max (Q.mul a.1 b.1) (Q.mul a.1 b.2)) (Q.max (Q.mul a.2 b.1) (Q.mul a.2 b.2)))
/-- Division, when the divisor holds no 0: the four end quotients. -/
def idiv (a b : I) : Option I :=
  cond (Q.isPos b.1 || Q.isNeg b.2) (some (imul a (Q.inv b.2, Q.inv b.1))) none
def iabs (a : I) : I :=
  cond (Q.isNonneg a.1) a
    (cond (Q.isNonpos a.2) (Q.neg a.2, Q.neg a.1) (Q.zero, Q.max (Q.neg a.1) a.2))
def isquare (a : I) : I := let m := iabs a; (Q.mul m.1 m.1, Q.mul m.2 m.2)
def ipow (a : I) (n : Nat) : I :=
  cond (Nat.beq n 0) (Q.one, Q.one)
    (cond (Nat.beq (Nat.mod n 2) 1) (Q.pow a.1 n, Q.pow a.2 n)
      (let m := iabs a; (Q.pow m.1 n, Q.pow m.2 n)))
def imin (a b : I) : I := (Q.min a.1 b.1, Q.min a.2 b.2)
def imax (a b : I) : I := (Q.max a.1 b.1, Q.max a.2 b.2)

/-- A square root `[l, h]` from the certificate holds `√y` for every `y` in
`[a.1, a.2]`: `a.1 ≥ 0`, `l ≤ 0` or `l * l ≤ a.1`, and `0 ≤ h`, `a.2 ≤ h * h`. -/
def sqrtOk (a s : I) : Bool :=
  Q.isNonneg a.1 && (Q.isNonpos s.1 || Q.le (Q.mul s.1 s.1) a.1) &&
    Q.isNonneg s.2 && Q.le a.2 (Q.mul s.2 s.2)

/-- The `i`-th element. -/
def nth : List I → Nat → Option I
  | [], _ => none
  | x :: _, 0 => some x
  | _ :: xs, n + 1 => nth xs n

/-- The list with its `i`-th element replaced. -/
def setAt : List I → Nat → I → List I
  | [], _, _ => []
  | _ :: xs, 0, r => r :: xs
  | x :: xs, n + 1, r => x :: setAt xs n r

/-- Runs `ra`, then `kb` on the square roots it left, and joins the two
intervals with `f` (`none` if `f` refuses). -/
def bin2 (ra : Option (I × List I)) (kb : List I → Option (I × List I))
    (f : I → I → Option I) : Option (I × List I) :=
  match ra with
  | none => none
  | some (x, s1) =>
    match kb s1 with
    | none => none
    | some (y, s2) =>
      match f x y with
      | none => none
      | some r => some (r, s2)

/-- Evaluates `e` on the box: the variables' intervals `box`, the lets' `lv`;
`s` holds the certificate's square-root bounds still to be used, taken in
post-order. `none` when a check fails. -/
def ieval (box lv : List I) : E → List I → Option (I × List I)
  | .var i, s => (nth box i).map (fun r => (r, s))
  | .letv j, s => (nth lv j).map (fun r => (r, s))
  | .const q, s => some ((Q.ofRat q, Q.ofRat q), s)
  | .add a b, s => bin2 (ieval box lv a s) (ieval box lv b) (fun x y => some (iadd x y))
  | .sub a b, s => bin2 (ieval box lv a s) (ieval box lv b) (fun x y => some (isub x y))
  | .mul a b, s => bin2 (ieval box lv a s) (ieval box lv b) (fun x y => some (imul x y))
  | .div a b, s => bin2 (ieval box lv a s) (ieval box lv b) idiv
  | .neg a, s => (ieval box lv a s).map (fun p => (ineg p.1, p.2))
  | .sqrt a, s =>
    match ieval box lv a s with
    | none => none
    | some (_, []) => none
    | some (ra, r :: s1) => cond (sqrtOk ra r) (some (r, s1)) none
  | .abs a, s => (ieval box lv a s).map (fun p => (iabs p.1, p.2))
  | .square a, s => (ieval box lv a s).map (fun p => (isquare p.1, p.2))
  | .pow a n, s => (ieval box lv a s).map (fun p => (ipow p.1 n, p.2))
  | .min a b, s => bin2 (ieval box lv a s) (ieval box lv b) (fun x y => some (imin x y))
  | .max a b, s => bin2 (ieval box lv a s) (ieval box lv b) (fun x y => some (imax x y))

/-- The lets' intervals, in order. -/
def ilets (box : List I) : List E → List I → List I → Option (List I × List I)
  | [], acc, s => some (acc, s)
  | e :: es, acc, s =>
    match ieval box acc e s with
    | none => none
    | some (r, s1) => ilets box es (acc ++ [r]) s1

/-- The interval `d` of `lhs - rhs` decides the relation. -/
def decides : Rel → I → Bool
  | .gt, d => Q.isPos d.1
  | .ge, d => Q.isNonneg d.1
  | .lt, d => Q.isNeg d.2
  | .le, d => Q.isNonpos d.2

/-! ## Certificates -/

/-- One leaf: the exact interval of `lhs - rhs` decides the relation, and
every square-root bound is used and holds. (Y's own bound of `lhs - rhs`, which
the certificate file holds, is not needed: the interval computed here lies
inside it.) -/
def leafOk (p : Prog) (box : List I) (sq : List I) : Bool :=
  match ilets box p.lets [] sq with
  | none => false
  | some (lv, s1) =>
    match ieval box lv p.lhs s1 with
    | none => false
    | some (rl, s2) =>
      match ieval box lv p.rhs s2 with
      | none => false
      | some (rr, []) => decides p.rel (isub rl rr)
      | some (_, _ :: _) => false

/-- `m / 2 ^ e`. -/
def dp (m e : Nat) : Q := ⟨m, 0, Nat.sub (Nat.pow 2 e) 1⟩
/-- `-m / 2 ^ e`. -/
def dn (m e : Nat) : Q := ⟨0, m, Nat.sub (Nat.pow 2 e) 1⟩
/-- `m * 2 ^ e`. -/
def dP (m e : Nat) : Q := ⟨Nat.mul m (Nat.pow 2 e), 0, 0⟩
/-- `-m * 2 ^ e`. -/
def dN (m e : Nat) : Q := ⟨0, Nat.mul m (Nat.pow 2 e), 0⟩

/-- The split tree in preorder, as Y writes it: `S v m` is a split of side
`v` at `m`, followed by its part below `m`, then its part above; `L sq` is a
leaf, with the bounds of its square roots; `X` is a subtree checked by
another part. A flat list is read by Lean much faster than a nested term. -/
inductive Tok where
  | S (v : Nat) (m : Q)
  | L (sq : List I)
  | X

/-! ## Checking in parts

A large tree is checked in parts, each its own theorem, so that the kernel's
memory (it keeps every term it computes until the theorem is checked) stays
bounded by one part. A part is a subtree, written in preorder, with some of
its subtrees cut out (`X`), each of them a part of its own. It is run as a
stack machine: the stack holds the boxes still to be checked, the next on
top; `S v m` replaces the top box by its two halves, `L sq` checks it as a
leaf and pops it, `X` pops it into the list of boxes left to other parts. -/

/-- The boxes still to be checked, the next first. -/
abbrev Stack := List (List I)

/-- Runs the tokens from the stack `st`, with `acc` the boxes left to other
parts so far (the last first); `none` when a check fails or the stack runs
out. Written with the recursors, so the kernel's reduction neither builds nor
keeps the tables of structural recursion. -/
noncomputable def runSeg (p : Prog) (ts : List Tok) : Stack → Stack → Option (Stack × Stack) :=
  @List.rec Tok (fun _ => Stack → Stack → Option (Stack × Stack)) (fun st acc => some (st, acc))
    (fun t _ ih st acc =>
      @List.casesOn (List I) (fun _ => Option (Stack × Stack)) st none
        (fun box rest =>
          @Tok.casesOn (fun _ => Option (Stack × Stack)) t
            (fun v m => @Option.casesOn I (fun _ => Option (Stack × Stack)) (nth box v) none
              (fun r => ih (setAt box v (r.1, m) :: setAt box v (m, r.2) :: rest) acc))
            (fun sq => cond (leafOk p box sq) (ih rest acc) none)
            (ih rest (box :: acc))))
    ts

/-- The part `ts` checks the box `b`, leaving the boxes `ext` (the last
first) to other parts. -/
noncomputable def partOk (p : Prog) (b : List I) (ts : List Tok) (ext : Stack) : Bool :=
  @Option.casesOn (Stack × Stack) (fun _ => Bool) (runSeg p ts [b] []) false
    (fun r => decide (r = ([], ext)))

/-- The box of the domain (each variable's domain as written). -/
def rootBox (dom : List (ℚ × ℚ)) : List I := dom.map fun r => (Q.ofRat r.1, Q.ofRat r.2)

/-! ## Soundness of each operation -/

theorem inI_const (q : ℚ) : InI (q : ℝ) (Q.ofRat q, Q.ofRat q) := by
  unfold InI
  rw [Q.toReal_ofRat]
  exact ⟨le_refl _, le_refl _⟩

theorem inI_add {y z : ℝ} {a b : I} (hy : InI y a) (hz : InI z b) : InI (y + z) (iadd a b) := by
  unfold InI iadd at *
  rw [Q.toReal_add, Q.toReal_add]
  constructor <;> linarith [hy.1, hy.2, hz.1, hz.2]

theorem inI_sub {y z : ℝ} {a b : I} (hy : InI y a) (hz : InI z b) : InI (y - z) (isub a b) := by
  unfold InI isub at *
  rw [Q.toReal_sub, Q.toReal_sub]
  constructor <;> linarith [hy.1, hy.2, hz.1, hz.2]

theorem inI_neg {y : ℝ} {a : I} (hy : InI y a) : InI (-y) (ineg a) := by
  unfold InI ineg at *
  rw [Q.toReal_neg, Q.toReal_neg]
  constructor <;> linarith [hy.1, hy.2]

/-- `y * z` lies between the products of the ends. -/
theorem mul_bounds {a1 a2 b1 b2 y z : ℝ} (h1 : a1 ≤ y) (h2 : y ≤ a2) (h3 : b1 ≤ z) (h4 : z ≤ b2) :
    min (min (a1 * b1) (a1 * b2)) (min (a2 * b1) (a2 * b2)) ≤ y * z ∧
    y * z ≤ max (max (a1 * b1) (a1 * b2)) (max (a2 * b1) (a2 * b2)) := by
  constructor
  · rcases le_total 0 z with hz | hz
    · have : a1 * z ≤ y * z := mul_le_mul_of_nonneg_right h1 hz
      rcases le_total 0 a1 with ha | ha
      · have : a1 * b1 ≤ a1 * z := mul_le_mul_of_nonneg_left h3 ha
        exact le_trans (min_le_left _ _) (le_trans (min_le_left _ _) (by linarith))
      · have : a1 * b2 ≤ a1 * z := by nlinarith
        exact le_trans (min_le_left _ _) (le_trans (min_le_right _ _) (by linarith))
    · have : a2 * z ≤ y * z := by nlinarith
      rcases le_total 0 a2 with ha | ha
      · have : a2 * b1 ≤ a2 * z := mul_le_mul_of_nonneg_left h3 ha
        exact le_trans (min_le_right _ _) (le_trans (min_le_left _ _) (by linarith))
      · have : a2 * b2 ≤ a2 * z := by nlinarith
        exact le_trans (min_le_right _ _) (le_trans (min_le_right _ _) (by linarith))
  · rcases le_total 0 z with hz | hz
    · have : y * z ≤ a2 * z := mul_le_mul_of_nonneg_right h2 hz
      rcases le_total 0 a2 with ha | ha
      · have : a2 * z ≤ a2 * b2 := mul_le_mul_of_nonneg_left h4 ha
        exact le_trans (by linarith) (le_trans (le_max_right _ _) (le_max_right _ _))
      · have : a2 * z ≤ a2 * b1 := by nlinarith
        exact le_trans (by linarith) (le_trans (le_max_left _ _) (le_max_right _ _))
    · have : y * z ≤ a1 * z := by nlinarith
      rcases le_total 0 a1 with ha | ha
      · have : a1 * z ≤ a1 * b2 := by nlinarith
        exact le_trans (by linarith) (le_trans (le_max_right _ _) (le_max_left _ _))
      · have : a1 * z ≤ a1 * b1 := by nlinarith
        exact le_trans (by linarith) (le_trans (le_max_left _ _) (le_max_left _ _))

theorem inI_mul {y z : ℝ} {a b : I} (hy : InI y a) (hz : InI z b) : InI (y * z) (imul a b) := by
  unfold InI imul at *
  simp only [Q.toReal_min, Q.toReal_max, Q.toReal_mul]
  exact mul_bounds hy.1 hy.2 hz.1 hz.2

theorem inI_inv {z : ℝ} {b : I} (hz : InI z b) (h : Q.isPos b.1 = true ∨ Q.isNeg b.2 = true) :
    InI z⁻¹ (Q.inv b.2, Q.inv b.1) := by
  unfold InI at *
  obtain ⟨h1, h2⟩ := hz
  rcases h with h | h
  · have hb1 : 0 < b.1.toReal := Q.pos_of h
    have hz0 : 0 < z := lt_of_lt_of_le hb1 h1
    have hb2 : 0 < b.2.toReal := lt_of_lt_of_le hz0 h2
    rw [Q.toReal_inv _ (Q.ne_zero_of_toReal hb1.ne'), Q.toReal_inv _ (Q.ne_zero_of_toReal hb2.ne')]
    exact ⟨inv_anti₀ hz0 h2, inv_anti₀ hb1 h1⟩
  · have hb2 : b.2.toReal < 0 := Q.neg_of h
    have hz0 : z < 0 := lt_of_le_of_lt h2 hb2
    have hb1 : b.1.toReal < 0 := lt_of_le_of_lt h1 hz0
    rw [Q.toReal_inv _ (Q.ne_zero_of_toReal hb1.ne), Q.toReal_inv _ (Q.ne_zero_of_toReal hb2.ne)]
    constructor
    · rw [inv_le_inv_of_neg hb2 hz0]; exact h2
    · rw [inv_le_inv_of_neg hz0 hb1]; exact h1

theorem idiv_some {a b r : I} (h : idiv a b = some r) :
    (Q.isPos b.1 = true ∨ Q.isNeg b.2 = true) ∧ r = imul a (Q.inv b.2, Q.inv b.1) := by
  unfold idiv at h
  cases hc : (Q.isPos b.1 || Q.isNeg b.2)
  · rw [hc, Bool.cond_false] at h; cases h
  · rw [hc, Bool.cond_true] at h
    cases h
    exact ⟨by simpa [Bool.or_eq_true] using hc, rfl⟩

theorem inI_div {y z : ℝ} {a b r : I} (hy : InI y a) (hz : InI z b) (h : idiv a b = some r) :
    InI (y / z) r := by
  obtain ⟨hc, rfl⟩ := idiv_some h
  rw [div_eq_mul_inv]
  exact inI_mul hy (inI_inv hz hc)

theorem idiv_ne_zero {z : ℝ} {a b r : I} (hz : InI z b) (h : idiv a b = some r) : z ≠ 0 := by
  obtain ⟨hc, _⟩ := idiv_some h
  unfold InI at hz
  rcases hc with hc | hc
  · exact ne_of_gt (lt_of_lt_of_le (Q.pos_of hc) hz.1)
  · exact ne_of_lt (lt_of_le_of_lt hz.2 (Q.neg_of hc))

theorem iabs_spec {y : ℝ} {a : I} (hy : InI y a) : InI |y| (iabs a) ∧ 0 ≤ (iabs a).1.toReal := by
  unfold InI at *
  obtain ⟨h1, h2⟩ := hy
  cases ha : Q.isNonneg a.1
  · have ha'' : a.1.toReal < 0 := by
      apply Q.neg_of
      unfold Q.isNonneg at ha
      unfold Q.isNeg
      exact blt_eq_true (ble_false ha)
    cases hb : Q.isNonpos a.2
    · have e : iabs a = (Q.zero, Q.max (Q.neg a.1) a.2) := by simp [iabs, ha, hb]
      rw [e]
      simp only [Q.toReal_zero, Q.toReal_max, Q.toReal_neg]
      refine ⟨⟨abs_nonneg y, ?_⟩, le_refl 0⟩
      rcases le_total 0 y with hy0 | hy0
      · rw [abs_of_nonneg hy0]; exact le_trans h2 (le_max_right _ _)
      · rw [abs_of_nonpos hy0]; exact le_trans (by linarith) (le_max_left _ _)
    · have hb' : a.2.toReal ≤ 0 := Q.nonpos_of hb
      have e : iabs a = (Q.neg a.2, Q.neg a.1) := by simp [iabs, ha, hb]
      rw [e, abs_of_nonpos (le_trans h2 hb')]
      simp only [Q.toReal_neg]
      exact ⟨⟨by linarith, by linarith⟩, by linarith⟩
  · have ha' : 0 ≤ a.1.toReal := Q.nonneg_of ha
    have e : iabs a = a := by simp [iabs, ha]
    rw [e, abs_of_nonneg (le_trans ha' h1)]
    exact ⟨⟨h1, h2⟩, ha'⟩

theorem inI_abs {y : ℝ} {a : I} (hy : InI y a) : InI |y| (iabs a) := (iabs_spec hy).1

theorem inI_square {y : ℝ} {a : I} (hy : InI y a) : InI (y ^ 2) (isquare a) := by
  rw [sq]
  obtain ⟨⟨h1, h2⟩, h0⟩ := iabs_spec hy
  unfold isquare InI
  simp only [Q.toReal_mul]
  rw [← abs_mul_abs_self y]
  exact ⟨mul_le_mul h1 h1 h0 (abs_nonneg y),
    mul_le_mul h2 h2 (abs_nonneg y) (le_trans (abs_nonneg y) h2)⟩

theorem inI_pow {y : ℝ} {a : I} (hy : InI y a) (n : Nat) : InI (y ^ n) (ipow a n) := by
  unfold ipow
  cases hn : Nat.beq n 0
  · rw [Bool.cond_false]
    have hn' : n ≠ 0 := beq_false hn
    cases ho : Nat.beq (Nat.mod n 2) 1
    · rw [Bool.cond_false]
      have hev : Even n := by
        have : n % 2 ≠ 1 := by rw [← mod_def]; exact beq_false ho
        exact Nat.even_iff.mpr (by omega)
      obtain ⟨⟨h1, h2⟩, h0⟩ := iabs_spec hy
      unfold InI
      dsimp only
      simp only [Q.toReal_pow]
      rw [← hev.pow_abs y]
      exact ⟨pow_le_pow_left₀ h0 h1 n, pow_le_pow_left₀ (abs_nonneg y) h2 n⟩
    · rw [Bool.cond_true]
      have hodd : Odd n := Nat.odd_iff.mpr (by rw [← mod_def]; exact beq_true ho)
      have hm := hodd.strictMono_pow (R := ℝ)
      unfold InI at *
      simp only [Q.toReal_pow]
      exact ⟨hm.monotone hy.1, hm.monotone hy.2⟩
  · rw [Bool.cond_true]
    have hn' : n = 0 := beq_true hn
    subst hn'
    unfold InI
    simp only [Q.toReal_one, pow_zero]
    exact ⟨le_refl _, le_refl _⟩

theorem inI_min {y z : ℝ} {a b : I} (hy : InI y a) (hz : InI z b) :
    InI (min y z) (imin a b) := by
  unfold InI imin at *
  simp only [Q.toReal_min]
  exact ⟨min_le_min hy.1 hz.1, min_le_min hy.2 hz.2⟩

theorem inI_max {y z : ℝ} {a b : I} (hy : InI y a) (hz : InI z b) :
    InI (max y z) (imax a b) := by
  unfold InI imax at *
  simp only [Q.toReal_max]
  exact ⟨max_le_max hy.1 hz.1, max_le_max hy.2 hz.2⟩

theorem inI_sqrt {y : ℝ} {a s : I} (hy : InI y a) (h : sqrtOk a s = true) :
    InI (Real.sqrt y) s := by
  unfold sqrtOk at h
  simp only [Bool.and_eq_true, Bool.or_eq_true] at h
  obtain ⟨⟨⟨ha, hl⟩, hh⟩, hb⟩ := h
  obtain ⟨h1, h2⟩ := hy
  have hh' : 0 ≤ s.2.toReal := Q.nonneg_of hh
  have hb' : a.2.toReal ≤ s.2.toReal * s.2.toReal := by
    rw [← Q.toReal_mul]; exact (Q.le_iff _ _).mp hb
  constructor
  · rcases hl with hl | hl
    · exact le_trans (Q.nonpos_of hl) (Real.sqrt_nonneg y)
    · by_cases hs : s.1.toReal ≤ 0
      · exact le_trans hs (Real.sqrt_nonneg y)
      · push_neg at hs
        have hl' : s.1.toReal * s.1.toReal ≤ a.1.toReal := by
          rw [← Q.toReal_mul]; exact (Q.le_iff _ _).mp hl
        rw [Real.le_sqrt' hs]
        nlinarith
  · calc Real.sqrt y ≤ Real.sqrt (s.2.toReal * s.2.toReal) := Real.sqrt_le_sqrt (by linarith)
      _ = s.2.toReal := Real.sqrt_mul_self hh'

theorem sqrtOk_nonneg {y : ℝ} {a s : I} (hy : InI y a) (h : sqrtOk a s = true) : 0 ≤ y := by
  unfold sqrtOk at h
  simp only [Bool.and_eq_true] at h
  exact le_trans (Q.nonneg_of h.1.1.1) hy.1

/-! ## Soundness of evaluation -/

theorem getD_of_forall₂ {R : ℝ → I → Prop} :
    ∀ {xs : List ℝ} {box : List I}, List.Forall₂ R xs box →
      ∀ {i : Nat} {r : I}, nth box i = some r → R (xs.getD i 0) r
  | _, _, .nil, i, r, h => by simp [nth] at h
  | x :: xs, b :: bs, .cons hxb hrest, i, r, h => by
    cases i with
    | zero => simp [nth] at h; subst h; simpa using hxb
    | succ i => simp only [nth] at h; simpa using getD_of_forall₂ hrest h

theorem bin2_inv {ra : Option (I × List I)} {kb : List I → Option (I × List I)}
    {f : I → I → Option I} {r : I} {s' : List I} (h : bin2 ra kb f = some (r, s')) :
    ∃ x s1 z s2, ra = some (x, s1) ∧ kb s1 = some (z, s2) ∧ f x z = some r := by
  cases ra with
  | none => simp [bin2] at h
  | some p =>
    obtain ⟨x, s1⟩ := p
    cases hkb : kb s1 with
    | none => simp [bin2, hkb] at h
    | some q =>
      obtain ⟨z, s2⟩ := q
      cases hfx : f x z with
      | none => simp [bin2, hkb, hfx] at h
      | some r' =>
        simp only [bin2, hkb, hfx, Option.some.injEq, Prod.mk.injEq] at h
        exact ⟨x, s1, z, s2, rfl, hkb, h.1 ▸ hfx⟩

theorem ieval_sound {xs : List ℝ} {box : List I} (hbox : List.Forall₂ InI xs box)
    {lv : List ℝ} {lvI : List I} (hlv : List.Forall₂ InI lv lvI) :
    ∀ (e : E) (s : List I) (r : I) (s' : List I),
      ieval box lvI e s = some (r, s') → InI (e.eval xs lv) r ∧ e.ok xs lv := by
  intro e
  induction e with
  | var i =>
    intro s r s' h
    simp only [ieval, Option.map_eq_some_iff, Prod.mk.injEq] at h
    obtain ⟨r', hr', rfl, rfl⟩ := h
    exact ⟨getD_of_forall₂ hbox hr', trivial⟩
  | letv j =>
    intro s r s' h
    simp only [ieval, Option.map_eq_some_iff, Prod.mk.injEq] at h
    obtain ⟨r', hr', rfl, rfl⟩ := h
    exact ⟨getD_of_forall₂ hlv hr', trivial⟩
  | const q =>
    intro s r s' h
    simp only [ieval, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨inI_const q, trivial⟩
  | add a b iha ihb =>
    intro s r s' h
    obtain ⟨x, s1, z, s2, h1, h2, hf⟩ := bin2_inv h
    cases hf
    exact ⟨inI_add (iha s x s1 h1).1 (ihb s1 z s2 h2).1, (iha s x s1 h1).2, (ihb s1 z s2 h2).2⟩
  | sub a b iha ihb =>
    intro s r s' h
    obtain ⟨x, s1, z, s2, h1, h2, hf⟩ := bin2_inv h
    cases hf
    exact ⟨inI_sub (iha s x s1 h1).1 (ihb s1 z s2 h2).1, (iha s x s1 h1).2, (ihb s1 z s2 h2).2⟩
  | mul a b iha ihb =>
    intro s r s' h
    obtain ⟨x, s1, z, s2, h1, h2, hf⟩ := bin2_inv h
    cases hf
    exact ⟨inI_mul (iha s x s1 h1).1 (ihb s1 z s2 h2).1, (iha s x s1 h1).2, (ihb s1 z s2 h2).2⟩
  | div a b iha ihb =>
    intro s r s' h
    obtain ⟨x, s1, z, s2, h1, h2, hf⟩ := bin2_inv h
    have hz := (ihb s1 z s2 h2).1
    refine ⟨inI_div (iha s x s1 h1).1 hz hf, (iha s x s1 h1).2, (ihb s1 z s2 h2).2, ?_⟩
    exact idiv_ne_zero hz hf
  | neg a iha =>
    intro s r s' h
    simp only [ieval, Option.map_eq_some_iff, Prod.mk.injEq] at h
    obtain ⟨⟨ra, s1⟩, h1, rfl, rfl⟩ := h
    exact ⟨inI_neg (iha s ra s1 h1).1, (iha s ra s1 h1).2⟩
  | sqrt a iha =>
    intro s r s' h
    simp only [ieval] at h
    split at h
    · cases h
    · cases h
    · rename_i ra r0 s1 h1
      cases hok : sqrtOk ra r0
      · rw [hok, Bool.cond_false] at h; cases h
      · rw [hok, Bool.cond_true] at h
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        have ha := iha s ra (r0 :: s1) h1
        exact ⟨inI_sqrt ha.1 hok, ha.2, sqrtOk_nonneg ha.1 hok⟩
  | abs a iha =>
    intro s r s' h
    simp only [ieval, Option.map_eq_some_iff, Prod.mk.injEq] at h
    obtain ⟨⟨ra, s1⟩, h1, rfl, rfl⟩ := h
    exact ⟨inI_abs (iha s ra s1 h1).1, (iha s ra s1 h1).2⟩
  | square a iha =>
    intro s r s' h
    simp only [ieval, Option.map_eq_some_iff, Prod.mk.injEq] at h
    obtain ⟨⟨ra, s1⟩, h1, rfl, rfl⟩ := h
    exact ⟨inI_square (iha s ra s1 h1).1, (iha s ra s1 h1).2⟩
  | pow a n iha =>
    intro s r s' h
    simp only [ieval, Option.map_eq_some_iff, Prod.mk.injEq] at h
    obtain ⟨⟨ra, s1⟩, h1, rfl, rfl⟩ := h
    exact ⟨inI_pow (iha s ra s1 h1).1 n, (iha s ra s1 h1).2⟩
  | min a b iha ihb =>
    intro s r s' h
    obtain ⟨x, s1, z, s2, h1, h2, hf⟩ := bin2_inv h
    cases hf
    exact ⟨inI_min (iha s x s1 h1).1 (ihb s1 z s2 h2).1, (iha s x s1 h1).2, (ihb s1 z s2 h2).2⟩
  | max a b iha ihb =>
    intro s r s' h
    obtain ⟨x, s1, z, s2, h1, h2, hf⟩ := bin2_inv h
    cases hf
    exact ⟨inI_max (iha s x s1 h1).1 (ihb s1 z s2 h2).1, (iha s x s1 h1).2, (ihb s1 z s2 h2).2⟩

theorem ilets_sound {xs : List ℝ} {box : List I} (hbox : List.Forall₂ InI xs box) :
    ∀ (es : List E) (acc : List ℝ) (accI : List I) (s : List I) (lvI : List I) (s' : List I),
      List.Forall₂ InI acc accI → ilets box es accI s = some (lvI, s') →
      List.Forall₂ InI (letVals xs es acc) lvI ∧ letsOk xs es acc
  | [], acc, accI, s, lvI, s', hacc, h => by
    simp only [ilets, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨hacc, trivial⟩
  | e :: es, acc, accI, s, lvI, s', hacc, h => by
    simp only [ilets] at h
    split at h
    · cases h
    · rename_i r s1 h1
      have hr := ieval_sound hbox hacc e s r s1 h1
      have ih := ilets_sound hbox es (acc ++ [e.eval xs acc]) (accI ++ [r]) s1 lvI s'
        (List.rel_append hacc (List.Forall₂.cons hr.1 List.Forall₂.nil)) h
      exact ⟨ih.1, hr.2, ih.2⟩

theorem decides_sound {rel : Rel} {b : I} {y z : ℝ} (hd : InI (y - z) b)
    (h : decides rel b = true) : rel.holds y z := by
  unfold InI at hd
  cases rel <;> simp only [decides, decide_eq_true_eq] at h <;> simp only [Rel.holds]
  · linarith [hd.1, Q.pos_of h]
  · linarith [hd.1, Q.nonneg_of h]
  · linarith [hd.2, Q.neg_of h]
  · linarith [hd.2, Q.nonpos_of h]

theorem leafOk_sound {p : Prog} {xs : List ℝ} {box : List I} (hbox : List.Forall₂ InI xs box)
    {sq : List I} (h : leafOk p box sq = true) : p.holds xs ∧ p.defined xs := by
  unfold leafOk at h
  split at h
  · cases h
  · rename_i lvI s1 h1
    split at h
    · cases h
    · rename_i rl s2 h2
      split at h
      · cases h
      · rename_i rr h3
        have hlv := ilets_sound hbox p.lets [] [] sq lvI s1 List.Forall₂.nil h1
        have hl := ieval_sound hbox hlv.1 p.lhs s1 rl s2 h2
        have hr := ieval_sound hbox hlv.1 p.rhs s2 rr [] h3
        exact ⟨decides_sound (inI_sub hl.1 hr.1) h, hlv.2, hl.2, hr.2⟩
      · cases h

theorem forall₂_set {xs : List ℝ} {box : List I} (h : List.Forall₂ InI xs box) :
    ∀ {v : Nat} {r : I}, InI (xs.getD v 0) r → List.Forall₂ InI xs (setAt box v r) := by
  induction h with
  | nil => intro v r _; simp [setAt]
  | cons hxb _ ih =>
    intro v r hr
    cases v with
    | zero => simp only [setAt]; exact List.Forall₂.cons (by simpa using hr) ‹_›
    | succ v =>
      simp only [setAt]
      exact List.Forall₂.cons hxb (ih (by simpa using hr))

/-- A point of the box `dom` (each side `[a, b]` with rational ends). -/
def InR (y : ℝ) (r : ℚ × ℚ) : Prop := (r.1 : ℝ) ≤ y ∧ y ≤ (r.2 : ℝ)

theorem forall₂_map {xs : List ℝ} {dom : List (ℚ × ℚ)} (h : List.Forall₂ InR xs dom) :
    List.Forall₂ InI xs (dom.map fun r => (Q.ofRat r.1, Q.ofRat r.2)) := by
  induction h with
  | nil => exact List.Forall₂.nil
  | cons hx _ ih =>
    refine List.Forall₂.cons ?_ ih
    unfold InI
    simp only [Q.toReal_ofRat]
    exact hx

/-- The statement holds, and is defined, at every point of every box of the
stack. -/
def Holds (p : Prog) (st : Stack) : Prop :=
  ∀ box ∈ st, ∀ xs : List ℝ, List.Forall₂ InI xs box → p.holds xs ∧ p.defined xs

theorem holds_nil (p : Prog) : Holds p [] := by
  intro box h
  cases h

theorem holds_cons {p : Prog} {b : List I} {st : Stack} (hb : Holds p [b]) (hs : Holds p st) :
    Holds p (b :: st) := by
  intro c hc
  rcases List.mem_cons.mp hc with rfl | hc
  · exact hb c List.mem_cons_self
  · exact hs c hc

theorem holds_tail {p : Prog} {b : List I} {st : Stack} (h : Holds p (b :: st)) : Holds p st :=
  fun c hc => h c (List.mem_cons_of_mem _ hc)

theorem runSeg_sound {p : Prog} :
    ∀ (ts : List Tok) (st acc st' acc' : Stack), runSeg p ts st acc = some (st', acc') →
      Holds p st' → Holds p acc' → Holds p st ∧ Holds p acc := by
  intro ts
  induction ts with
  | nil =>
    intro st acc st' acc' h hs ha
    have e : (st, acc) = (st', acc') := Option.some.inj h
    cases e
    exact ⟨hs, ha⟩
  | cons t ts ih =>
    intro st acc st' acc' h hs ha
    cases st with
    | nil => cases h
    | cons box rest =>
      cases t with
      | S v m =>
        cases hv : nth box v with
        | none =>
          have : runSeg p (.S v m :: ts) (box :: rest) acc = none := by
            show @Option.casesOn I (fun _ => Option (Stack × Stack)) (nth box v) none _ = none
            rw [hv]
          rw [this] at h
          cases h
        | some r =>
          have e : runSeg p (.S v m :: ts) (box :: rest) acc =
              runSeg p ts (setAt box v (r.1, m) :: setAt box v (m, r.2) :: rest) acc := by
            show @Option.casesOn I (fun _ => Option (Stack × Stack)) (nth box v) none _ = _
            rw [hv]
            rfl
          rw [e] at h
          obtain ⟨hn, hacc⟩ := ih _ _ _ _ h hs ha
          refine ⟨?_, hacc⟩
          intro b hb xs hxs
          rcases List.mem_cons.mp hb with rfl | hb
          · have hx := getD_of_forall₂ hxs hv
            unfold InI at hx
            rcases le_total (xs.getD v 0) m.toReal with hm | hm
            · exact hn _ List.mem_cons_self xs (forall₂_set hxs (r := (r.1, m)) ⟨hx.1, hm⟩)
            · exact hn _ (List.mem_cons_of_mem _ List.mem_cons_self) xs
                (forall₂_set hxs (r := (m, r.2)) ⟨hm, hx.2⟩)
          · exact hn b (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hb)) xs hxs
      | L sq =>
        cases hok : leafOk p box sq with
        | false =>
          have : runSeg p (.L sq :: ts) (box :: rest) acc = none := by
            show cond (leafOk p box sq) _ none = none
            rw [hok]
            rfl
          rw [this] at h
          cases h
        | true =>
          have e : runSeg p (.L sq :: ts) (box :: rest) acc = runSeg p ts rest acc := by
            show cond (leafOk p box sq) _ none = _
            rw [hok]
            rfl
          rw [e] at h
          obtain ⟨hn, hacc⟩ := ih _ _ _ _ h hs ha
          refine ⟨?_, hacc⟩
          intro b hb xs hxs
          rcases List.mem_cons.mp hb with rfl | hb
          · exact leafOk_sound hxs hok
          · exact hn b hb xs hxs
      | X =>
        have e : runSeg p (.X :: ts) (box :: rest) acc = runSeg p ts rest (box :: acc) := rfl
        rw [e] at h
        obtain ⟨hn, hacc⟩ := ih _ _ _ _ h hs ha
        exact ⟨holds_cons (fun c hc => hacc c (by
          rcases List.mem_cons.mp hc with rfl | hc
          · exact List.mem_cons_self
          · cases hc)) hn, holds_tail hacc⟩

/-- A part that checks: its box holds once the boxes it leaves do. -/
theorem partOk_sound {p : Prog} {b : List I} {ts : List Tok} {ext : Stack}
    (h : partOk p b ts ext = true) (he : Holds p ext) : Holds p [b] := by
  unfold partOk at h
  cases hr : runSeg p ts [b] [] with
  | none => rw [hr] at h; cases h
  | some r =>
    rw [hr] at h
    have e : r = ([], ext) := of_decide_eq_true h
    subst e
    exact (runSeg_sound ts [b] [] [] ext hr (holds_nil p) he).1

/-- Soundness: if the root box holds, the statement holds, and is defined,
at every point `xs` of the box `dom`. -/
theorem holds_start {p : Prog} {dom : List (ℚ × ℚ)} (h : Holds p [rootBox dom]) (xs : List ℝ)
    (hxs : List.Forall₂ InR xs dom) : p.holds xs ∧ p.defined xs :=
  h _ List.mem_cons_self xs (forall₂_map hxs)

/-- A point of `Set.Icc a' b'` lies in `(a, b)` when `a` and `b` are `a'` and
`b'` as rationals. -/
theorem inR_of_mem {x a' b' : ℝ} {a b : ℚ} (ha : (a : ℝ) = a') (hb : (b : ℝ) = b')
    (h : x ∈ Set.Icc a' b') : InR x (a, b) := by
  unfold InR
  rw [ha, hb]
  exact h

end YCert
