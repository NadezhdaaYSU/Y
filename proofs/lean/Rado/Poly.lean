/-!
# Integer polynomials as coefficient lists (constant term first), with evaluation lemmas

Everything here is Lean core: no Mathlib. The functions are computed by the kernel in
`decide +kernel` checks; the lemmas say what the computed answers mean.
-/

set_option autoImplicit false

namespace YRado

/-- Value of the polynomial `p` at `x`. -/
def ev : List Int → Int → Int
  | [], _ => 0
  | c :: p, x => c + x * ev p x

def padd : List Int → List Int → List Int
  | [], q => q
  | a :: p, [] => a :: p
  | a :: p, b :: q => (a + b) :: padd p q

theorem ev_padd : ∀ (p q : List Int) (x : Int), ev (padd p q) x = ev p x + ev q x
  | [], q, x => by simp [padd, ev]
  | a :: p, [], x => by simp [padd, ev]
  | a :: p, b :: q, x => by
      simp only [padd, ev, ev_padd p q x]; grind

def psmul (s : Int) : List Int → List Int
  | [] => []
  | a :: p => (s * a) :: psmul s p

theorem ev_psmul (s : Int) : ∀ (p : List Int) (x : Int), ev (psmul s p) x = s * ev p x
  | [], x => by simp [psmul, ev]
  | a :: p, x => by simp only [psmul, ev, ev_psmul s p x]; grind

def pmul : List Int → List Int → List Int
  | [], _ => []
  | a :: p, q => padd (psmul a q) (0 :: pmul p q)

theorem ev_pmul : ∀ (p q : List Int) (x : Int), ev (pmul p q) x = ev p x * ev q x
  | [], q, x => by simp [pmul, ev]
  | a :: p, q, x => by
      simp only [pmul, ev, ev_padd, ev_psmul, ev_pmul p q x]; grind

/-- `p(x + s)`. -/
def pshift (s : Int) : List Int → List Int
  | [] => []
  | c :: p => padd [c] (pmul [s, 1] (pshift s p))

theorem ev_pshift (s : Int) : ∀ (p : List Int) (x : Int), ev (pshift s p) x = ev p (x + s)
  | [], x => by simp [pshift, ev]
  | c :: p, x => by
      simp only [pshift, ev_padd, ev_pmul, ev_pshift s p x, ev]; grind

def allNonneg : List Int → Bool
  | [] => true
  | a :: p => decide (0 ≤ a) && allNonneg p

theorem ev_nonneg : ∀ (p : List Int) (x : Int), allNonneg p = true → 0 ≤ x → 0 ≤ ev p x
  | [], x, _, _ => by simp [ev]
  | a :: p, x, h, hx => by
      simp only [allNonneg, Bool.and_eq_true, decide_eq_true_eq] at h
      have ih := ev_nonneg p x h.2 hx
      simp only [ev]
      have := Int.mul_nonneg hx ih
      omega

def allZero : List Int → Bool
  | [] => true
  | a :: p => decide (a = 0) && allZero p

theorem ev_zero : ∀ (p : List Int) (x : Int), allZero p = true → ev p x = 0
  | [], x, _ => by simp [ev]
  | a :: p, x, h => by
      simp only [allZero, Bool.and_eq_true, decide_eq_true_eq] at h
      simp [ev, h.1, ev_zero p x h.2]

/-- `p - q`. -/
def psub (p q : List Int) : List Int := padd p (psmul (-1) q)

theorem ev_psub (p q : List Int) (x : Int) : ev (psub p q) x = ev p x - ev q x := by
  simp only [psub, ev_padd, ev_psmul]; omega

/-- `p` and `q` are the same polynomial (so the same function). -/
def peq (p q : List Int) : Bool := allZero (psub p q)

theorem ev_peq {p q : List Int} (h : peq p q = true) (x : Int) : ev p x = ev q x := by
  have := ev_zero _ x h; rw [ev_psub] at this; omega

/-- `p(j) ≥ 0` for every integer `j ≥ j0`: values at `j0, ..., s - 1` and the coefficients of `p(· + s)`. -/
def nonnegFrom (p : List Int) (j0 s : Nat) : Bool :=
  (List.range (s - j0)).all (fun i => decide (0 ≤ ev p ((j0 + i : Nat) : Int))) && allNonneg (pshift s p)

theorem nonnegFrom_sound {p : List Int} {j0 s : Nat} (h : nonnegFrom p j0 s = true) :
    ∀ j : Nat, j0 ≤ j → 0 ≤ ev p (j : Int) := by
  intro j hj
  simp only [nonnegFrom, Bool.and_eq_true, List.all_eq_true, List.mem_range, decide_eq_true_eq] at h
  by_cases hs : j < s
  · have := h.1 (j - j0) (by omega)
    have e : j0 + (j - j0) = j := by omega
    rw [e] at this; exact this
  · have := ev_nonneg (pshift s p) ((j : Int) - s) h.2 (by omega)
    rw [ev_pshift] at this
    have e : (j : Int) - s + s = j := by omega
    rw [e] at this; exact this

end YRado
