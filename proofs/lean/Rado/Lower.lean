import Rado.Cert

/-!
# The lower bound: a colouring with no monochromatic solution

For `b ≥ 2`, `k ≥ 1` with `b(b-1)(k+b) ≤ k^2`, `t = k - b + c ≥ 1` and `N` with `b^3·N = t·(k^2 + bk + 2b^2)`,
colour `x` by the cell of `u = x - 1`: cell 0 if `b·u < t` or `b·N - t ≤ b·u`, cell 1 if not and `b^2·u < t(k+b)`,
cell 2 otherwise. No cell holds a solution of `x1 + ... + xk + c = b·y` with every value in `[1, N]`.
This is the proof in docs/rado_numbers.md, in integers (u in [0, N-1] in place of s in [0, V)).
-/

set_option autoImplicit false

namespace YRado

def cell (b k t N u : Int) : Fin 3 :=
  if b * u < t ∨ b * N - t ≤ b * u then 0 else if b * b * u < t * (k + b) then 1 else 2

theorem sum_lb (a L : Int) : ∀ us : List Int, (∀ u ∈ us, L ≤ a * u) → (us.length : Int) * L ≤ a * us.sum
  | [], _ => by simp
  | u :: us, h => by
      have h1 := h u (by simp)
      have ih := sum_lb a L us (fun v hv => h v (by simp [hv]))
      simp only [List.length_cons, List.sum_cons]; push_cast; grind

theorem sum_ub (a H : Int) : ∀ us : List Int, (∀ u ∈ us, a * u ≤ H) → a * us.sum ≤ (us.length : Int) * H
  | [], _ => by simp
  | u :: us, h => by
      have h1 := h u (by simp)
      have ih := sum_ub a H us (fun v hv => h v (by simp [hv]))
      simp only [List.length_cons, List.sum_cons]; push_cast; grind

theorem sum_nonneg : ∀ us : List Int, (∀ u ∈ us, 0 ≤ u) → 0 ≤ us.sum
  | [], _ => by simp
  | u :: us, h => by
      have h1 := h u (by simp)
      have ih := sum_nonneg us (fun v hv => h v (by simp [hv]))
      simp only [List.sum_cons]; omega

theorem filter_split (f : Int → Bool) : ∀ us : List Int,
    us.sum = (us.filter f).sum + (us.filter (fun u => !f u)).sum ∧
    us.length = (us.filter f).length + (us.filter (fun u => !f u)).length
  | [] => by simp
  | u :: us => by
      obtain ⟨ih1, ih2⟩ := filter_split f us
      cases h : f u <;> simp [List.filter_cons, h] <;> omega

theorem map_sub_sum : ∀ xs : List Int, (xs.map (fun x => x - 1)).sum = xs.sum - xs.length
  | [] => by simp
  | x :: xs => by simp only [List.map_cons, List.sum_cons, List.length_cons, map_sub_sum xs]; push_cast; omega

/-- 0 < m and 0 ≤ m·x give 0 ≤ x. -/
theorem nonneg_of_mul {m x : Int} (hm : 0 < m) (h : 0 ≤ m * x) : 0 ≤ x := by
  apply Classical.byContradiction; intro hx
  have := Int.mul_neg_of_pos_of_neg hm (by omega : x < 0); omega

/-- The case where every value lies in cell 0 and `y` in its top part (P values on top, K - P below). -/
theorem caseA (b K t N P St Sb u0 : Int) (hb : 2 ≤ b) (hK : 1 ≤ K) (ht : 1 ≤ t)
    (hN : b * b * b * N = t * (K * K + b * K + 2 * b * b)) (hcond : b * (b - 1) * (K + b) ≤ K * K)
    (hP0 : 0 ≤ P) (hPK : P ≤ K) (hSt1 : P * (b * N - t) ≤ b * St) (hSt2 : b * St ≤ P * (b * N - b))
    (hSb1 : 0 ≤ Sb) (hSb2 : b * Sb ≤ (K - P) * (t - 1)) (hu0a : b * N - t ≤ b * u0) (hu0b : u0 ≤ N - 1)
    (hsum : St + Sb + t = b * u0) : False := by
  have hb0 : 0 ≤ b := by omega
  have hbb : 0 < b * b := Int.mul_pos (by omega) (by omega)
  have hKK : 0 ≤ K * K := Int.mul_nonneg (by omega) (by omega)
  have hbK : 0 ≤ b * K := Int.mul_nonneg hb0 (by omega)
  -- b·N - t ≥ 0
  have hbN : 0 ≤ b * N - t := by
    have e : b * b * (b * N - t) = t * (K * K + b * K + b * b) := by grind
    have : 0 ≤ t * (K * K + b * K + b * b) := Int.mul_nonneg (by omega) (by omega)
    exact nonneg_of_mul hbb (by rw [e]; exact this)
  have hbu0 : b * u0 ≤ b * N - b := by
    have := Int.mul_le_mul_of_nonneg_left hu0b hb0; grind
  by_cases h1 : b ≤ P
  · have m1 := Int.mul_le_mul_of_nonneg_right h1 hbN
    have : b * (b * N - t) ≤ b * St := by omega
    have : b * N - t ≤ St := Int.le_of_mul_le_mul_left this (by omega)
    omega
  by_cases h0 : P = 0
  · subst h0
    have e1 : b * (b * u0) = b * St + b * Sb + b * t := by rw [← hsum]; grind
    have e2 : St = 0 := by
      have : b * St = 0 := by simp at hSt1 hSt2; omega
      rcases Int.mul_eq_zero.mp this with h | h <;> omega
    have m2 := Int.mul_le_mul_of_nonneg_left hu0a hb0
    -- b^2 N - b t ≤ b Sb + b t ≤ K (t - 1) + b t, then times b
    have m3 : b * (b * (b * N - t)) ≤ b * (K * (t - 1) + b * t) := by
      apply Int.mul_le_mul_of_nonneg_left _ hb0
      have : b * St = 0 := by rw [e2]; simp
      simp at hSb2; omega
    have hpos : 0 ≤ t * (K * K) := Int.mul_nonneg (by omega) hKK
    have hbK1 : 1 ≤ b * K := by
      have := Int.mul_le_mul_of_nonneg_left hK hb0; omega
    grind
  · have hq : 1 ≤ b - P := by omega
    have hP1 : 1 ≤ P := by omega
    -- (b - P) b N ≤ 2 b t + (K - P)(t - 1) - P b
    have m2 := Int.mul_le_mul_of_nonneg_left hu0a hb0
    have m4 : (b - P) * (b * N) ≤ 2 * b * t + (K - P) * (t - 1) - P * b := by
      have e1 : b * (b * u0) = b * St + b * Sb + b * t := by rw [← hsum]; grind
      have : b * (b * N - t) ≤ P * (b * N - b) + (K - P) * (t - 1) + b * t := by omega
      grind
    have m5 := Int.mul_le_mul_of_nonneg_left m4 (Int.le_of_lt hbb)
    -- left side is (b - P) t (K^2 + bK + 2b^2)
    have e3 : b * b * ((b - P) * (b * N)) = (b - P) * (t * (K * K + b * K + 2 * b * b)) := by
      rw [← hN]; grind
    -- q (K^2 + bK + 2 b^2) ≥ b^2 (b + K + q), q = b - P
    have c1 : b * b * (b + K) ≤ K * K + b * K + b * b := by grind
    have hX : 0 ≤ K * K + b * K + b * b := by omega
    have c2 : K * K + b * K + b * b ≤ (b - P) * (K * K + b * K + b * b) := by
      have := Int.mul_le_mul_of_nonneg_right hq hX; omega
    have c3 : b * b * (b + K + (b - P)) ≤ (b - P) * (K * K + b * K + 2 * b * b) := by grind
    have c4 := Int.mul_le_mul_of_nonneg_left c3 (by omega : (0 : Int) ≤ t)
    -- right side is below b^2 (b + K + q) t
    have hKP : 0 ≤ K - P := by omega
    have hPb : 2 ≤ P * b := by have := Int.mul_le_mul_of_nonneg_right hP1 hb0; omega
    have c5 : 2 * b * t + (K - P) * (t - 1) - P * b < (b + K + (b - P)) * t := by grind
    have c6 := Int.mul_lt_mul_of_pos_left c5 hbb
    grind

theorem lower (b k t N c : Int) (kn : Nat) (hkn : (kn : Int) = k) (hb : 2 ≤ b) (hk : 1 ≤ k) (ht : 1 ≤ t)
    (htc : t = k - b + c) (hN : b * b * b * N = t * (k * k + b * k + 2 * b * b))
    (hcond : b * (b - 1) * (k + b) ≤ k * k) :
    ¬ MonoE (fun x => cell b k t N (x - 1)) kn N c b := by
  rintro ⟨xs, y, hl, hr, hy1, hyN, hm, hs⟩
  let us := xs.map (fun x => x - 1)
  have hus : us.sum + t = b * (y - 1) := by
    have := map_sub_sum xs; rw [hl, hkn] at this; simp only [us]; rw [this]; grind
  have hrange : ∀ u ∈ us, 0 ≤ u ∧ u ≤ N - 1 := by
    intro u hu; simp only [us, List.mem_map] at hu; obtain ⟨x, hx, rfl⟩ := hu; have := hr x hx; omega
  have hcol : ∀ u ∈ us, cell b k t N u = cell b k t N (y - 1) := by
    intro u hu; simp only [us, List.mem_map] at hu; obtain ⟨x, hx, rfl⟩ := hu; exact hm x hx
  have hlen : (us.length : Int) = k := by simp [us, hl, hkn]
  have hb0 : 0 ≤ b := by omega
  generalize hu0 : y - 1 = u0 at hus hcol
  have hu00 : 0 ≤ u0 := by omega
  have hu0N : u0 ≤ N - 1 := by omega
  have hsn := sum_nonneg us (fun u hu => (hrange u hu).1)
  unfold cell at hcol
  by_cases a0 : b * u0 < t ∨ b * N - t ≤ b * u0
  · simp only [a0, ite_true] at hcol
    rcases a0 with a0 | a0
    · omega
    -- every value in cell 0, y on top: split the values into top and bottom
    let f : Int → Bool := fun u => decide (b * N - t ≤ b * u)
    obtain ⟨s1, s2⟩ := filter_split f us
    have htop : ∀ u ∈ us.filter f, b * N - t ≤ b * u ∧ u ≤ N - 1 := by
      intro u hu; simp only [List.mem_filter, f, decide_eq_true_eq] at hu
      exact ⟨hu.2, (hrange u hu.1).2⟩
    have hbot : ∀ u ∈ us.filter (fun u => !f u), b * u < t ∧ 0 ≤ u := by
      intro u hu; simp only [List.mem_filter, f, Bool.not_eq_true', decide_eq_false_iff_not] at hu
      have hc := hcol u hu.1
      refine ⟨?_, (hrange u hu.1).1⟩
      by_cases e : b * u < t ∨ b * N - t ≤ b * u
      · rcases e with e | e
        · exact e
        · exact absurd e hu.2
      · simp only [e, ite_false] at hc; split at hc <;> simp at hc
    have l1 := sum_lb b (b * N - t) (us.filter f) (fun u hu => (htop u hu).1)
    have l2 := sum_ub b (b * N - b) (us.filter f) (fun u hu => by
      have := Int.mul_le_mul_of_nonneg_left (htop u hu).2 hb0; grind)
    have l3 := sum_ub b (t - 1) (us.filter (fun u => !f u)) (fun u hu => by have := (hbot u hu).1; omega)
    have l4 := sum_nonneg (us.filter (fun u => !f u)) (fun u hu => (hbot u hu).2)
    have hlen2 : ((us.filter (fun u => !f u)).length : Int) = k - (us.filter f).length := by
      rw [← hlen, s2]; push_cast; omega
    rw [hlen2] at l3
    exact caseA b k t N _ _ _ u0 hb hk ht hN hcond (by omega) (by omega) l1 l2 l4 l3 a0 hu0N (by omega)
  · simp only [a0, ite_false] at hcol
    by_cases a1 : b * b * u0 < t * (k + b)
    · -- cell 1: every b·u ≥ t, so b·sum ≥ k t
      simp only [a1, ite_true] at hcol
      have l1 := sum_lb b t us (fun u hu => by
        have hc := hcol u hu
        by_cases e : b * u < t ∨ b * N - t ≤ b * u
        · simp only [e, ite_true] at hc; simp at hc
        · omega)
      rw [hlen] at l1
      have e : b * b * u0 = b * us.sum + b * t := by rw [Int.mul_assoc, ← hus]; grind
      have : k * t + b * t = t * (k + b) := by grind
      omega
    · -- cell 2: every b^2·u ≥ t(k + b)
      simp only [a1, ite_false] at hcol
      have l1 := sum_lb (b * b) (t * (k + b)) us (fun u hu => by
        have hc := hcol u hu
        by_cases e : b * u < t ∨ b * N - t ≤ b * u
        · simp only [e, ite_true] at hc; simp at hc
        · simp only [e, ite_false] at hc
          by_cases e2 : b * b * u < t * (k + b)
          · simp only [e2, ite_true] at hc; simp at hc
          · omega)
      rw [hlen] at l1
      have hbb : 0 ≤ b * b := Int.mul_nonneg hb0 hb0
      have m1 : b * b * (b * u0) ≤ b * b * (b * N - t - 1) :=
        Int.mul_le_mul_of_nonneg_left (by omega) hbb
      have e : b * b * (b * u0) = b * b * us.sum + b * b * t := by rw [← hus]; grind
      have hbb1 : 1 ≤ b * b := by have := Int.mul_le_mul_of_nonneg_left (by omega : (1:Int) ≤ b) hb0; omega
      grind

end YRado
