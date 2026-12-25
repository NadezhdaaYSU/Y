import Rado.Lower

/-!
# The lower bound for b = 1 (docs/rado_numbers.md), in integers

For `k ≥ 1` and `D = k - 1 + c ≥ 1`, with `L = (k+1)^2` and `N = D·(k^2 + 3k + 3) = D·(L + k + 2)`, colour `x` in
`[1, N]` by `u = x - 1`: take `w = u` if `u < D·L`, else `w = u - D·L`; cell 0 if `w < D` or `D(k+1) ≤ w < D(k+2)`,
cell 1 if not and `w < D(k+1)`, cell 2 otherwise. No cell holds a solution of `x1 + ... + xk + c = y`.
-/

set_option autoImplicit false

namespace YRado

def bc (k D w : Int) : Fin 3 :=
  if w < D ∨ (D * (k + 1) ≤ w ∧ w < D * (k + 2)) then 0 else if w < D * (k + 1) then 1 else 2

def cell1 (k D u : Int) : Fin 3 :=
  bc k D (if u < D * ((k + 1) * (k + 1)) then u else u - D * ((k + 1) * (k + 1)))

theorem le_sum_of_mem : ∀ (vs : List Int) (v : Int), v ∈ vs → (∀ x ∈ vs, 0 ≤ x) → v ≤ vs.sum
  | [], _, h, _ => by simp at h
  | x :: xs, v, h, hn => by
      have hx := hn x (by simp)
      have hs := sum_nonneg xs (fun y hy => hn y (by simp [hy]))
      simp only [List.mem_cons] at h
      simp only [List.sum_cons]
      rcases h with rfl | h
      · omega
      · have := le_sum_of_mem xs v h (fun y hy => hn y (by simp [hy])); omega

/-- Values below D(k+2): cells 0 and 1 hold no solution of v1 + ... + vk + D = v0. -/
theorem base (k D : Int) (hk : 1 ≤ k) (hD : 1 ≤ D) (vs : List Int) (v0 : Int)
    (hl : (vs.length : Int) = k) (hr : ∀ v ∈ vs, 0 ≤ v ∧ v < D * (k + 2)) (h0 : 0 ≤ v0) (h0r : v0 < D * (k + 2))
    (hc : ∀ v ∈ vs, bc k D v = bc k D v0) (hs : vs.sum + D = v0) : False := by
  have hsn := sum_nonneg vs (fun v hv => (hr v hv).1)
  have hDk : D * (k + 1) = D * k + D := by grind
  have hDk2 : D * (k + 2) = D * (k + 1) + D := by grind
  unfold bc at hc
  by_cases a0 : v0 < D ∨ (D * (k + 1) ≤ v0 ∧ v0 < D * (k + 2))
  · simp only [a0, ite_true] at hc
    -- every v is below D or at least D(k+1)
    have hv : ∀ v ∈ vs, v < D ∨ D * (k + 1) ≤ v := by
      intro v hv'
      have h := hc v hv'
      by_cases e : v < D ∨ (D * (k + 1) ≤ v ∧ v < D * (k + 2))
      · rcases e with e | e
        · exact Or.inl e
        · exact Or.inr e.1
      · simp only [e, ite_false] at h; split at h <;> simp at h
    by_cases big : ∃ v ∈ vs, D * (k + 1) ≤ v
    · obtain ⟨v, hv1, hv2⟩ := big
      have := le_sum_of_mem vs v hv1 (fun x hx => (hr x hx).1)
      omega
    · have hsm : ∀ v ∈ vs, 1 * v ≤ D - 1 := by
        intro v hv'
        rcases hv v hv' with e | e
        · omega
        · exact absurd ⟨v, hv', e⟩ big
      have := sum_ub 1 (D - 1) vs hsm
      rw [hl] at this
      have hkD : k * (D - 1) = k * D - k := by grind
      have hkD' : D * k = k * D := Int.mul_comm D k
      omega
  · simp only [a0, ite_false] at hc
    by_cases a1 : v0 < D * (k + 1)
    · simp only [a1, ite_true] at hc
      have hge : ∀ v ∈ vs, D ≤ 1 * v := by
        intro v hv'
        have h := hc v hv'
        by_cases e : v < D ∨ (D * (k + 1) ≤ v ∧ v < D * (k + 2))
        · simp only [e, ite_true] at h; simp at h
        · omega
      have := sum_lb 1 D vs hge
      rw [hl] at this
      have hkD' : D * k = k * D := Int.mul_comm D k
      omega
    · omega

theorem lower1 (k D N c : Int) (kn : Nat) (hkn : (kn : Int) = k) (hk : 1 ≤ k) (hD : 1 ≤ D)
    (hDc : D = k - 1 + c) (hN : N = D * (k * k + 3 * k + 3)) :
    ¬ MonoE (fun x => cell1 k D (x - 1)) kn N c 1 := by
  rintro ⟨xs, y, hl, hr, hy1, hyN, hm, hs⟩
  obtain ⟨L, hL⟩ : ∃ L, L = (k + 1) * (k + 1) := ⟨_, rfl⟩
  let us := xs.map (fun x => x - 1)
  have hus : us.sum + D = y - 1 := by
    have := map_sub_sum xs; rw [hl, hkn] at this; simp only [us]; rw [this]; omega
  have hrange : ∀ u ∈ us, 0 ≤ u ∧ u ≤ N - 1 := by
    intro u hu; simp only [us, List.mem_map] at hu; obtain ⟨x, hx, rfl⟩ := hu; have := hr x hx; omega
  have hcol : ∀ u ∈ us, cell1 k D u = cell1 k D (y - 1) := by
    intro u hu; simp only [us, List.mem_map] at hu; obtain ⟨x, hx, rfl⟩ := hu; exact hm x hx
  have hlen : (us.length : Int) = k := by simp [us, hl, hkn]
  generalize hu0 : y - 1 = u0 at hus hcol
  have hu00 : 0 ≤ u0 := by omega
  have hu0N : u0 ≤ N - 1 := by omega
  have hsn := sum_nonneg us (fun u hu => (hrange u hu).1)
  -- sizes
  have hNL : N = D * L + D * (k + 2) := by rw [hL, hN]; grind
  have hDL0 : 0 ≤ D * L := by rw [hL]; exact Int.mul_nonneg (by omega) (Int.mul_nonneg (by omega) (by omega))
  have hDk2 : D * (k + 2) = D * (k + 1) + D := by grind
  have hDk1 : D * (k + 1) = D * k + D := by grind
  have hLk : D * L = D * (k + 2) * k + D := by rw [hL]; grind
  have hDk0 : 0 ≤ D * k := Int.mul_nonneg (by omega) (by omega)
  have hD2k : D * (k + 2) * 1 ≤ D * (k + 2) * k :=
    Int.mul_le_mul_of_nonneg_left hk (Int.mul_nonneg (by omega) (by omega))
  -- split into values at least D·L (high) and below (low)
  let f : Int → Bool := fun u => decide (D * L ≤ u)
  obtain ⟨s1, s2⟩ := filter_split f us
  have hhigh : ∀ u ∈ us.filter f, D * L ≤ u ∧ u ≤ N - 1 := by
    intro u hu; simp only [List.mem_filter, f, decide_eq_true_eq] at hu; exact ⟨hu.2, (hrange u hu.1).2⟩
  have hlow : ∀ u ∈ us.filter (fun u => !f u), 0 ≤ u ∧ u < D * L := by
    intro u hu; simp only [List.mem_filter, f, Bool.not_eq_true', decide_eq_false_iff_not] at hu
    exact ⟨(hrange u hu.1).1, by omega⟩
  have hlows := sum_nonneg _ (fun u hu => (hlow u hu).1)
  have hhs := sum_lb 1 (D * L) (us.filter f) (fun u hu => by have := (hhigh u hu).1; omega)
  -- a low value of cell 0 or 1 is below D(k+2); a high value has cell bc(u - DL) with u - DL < D(k+2)
  have low01 : ∀ u, 0 ≤ u → u < D * L → cell1 k D u ≠ 2 → u < D * (k + 2) := by
    intro u h1 h2 h3
    apply Classical.byContradiction; intro h4
    apply h3; simp only [cell1, bc]; rw [← hL]
    simp only [show u < D * L from h2, ite_true]
    have : ¬ (u < D ∨ (D * (k + 1) ≤ u ∧ u < D * (k + 2))) := by omega
    simp only [this, ite_false]
    have : ¬ (u < D * (k + 1)) := by omega
    simp [this]
  have cell_low : ∀ u, u < D * L → cell1 k D u = bc k D u := by
    intro u h; simp only [cell1]; rw [← hL]; simp only [show u < D * L from h, ite_true]
  have cell_high : ∀ u, D * L ≤ u → cell1 k D u = bc k D (u - D * L) := by
    intro u h; simp only [cell1]; rw [← hL]; simp only [show ¬ (u < D * L) from by omega, ite_false]
  have bc_lt : ∀ w, 0 ≤ w → w < D * (k + 2) → bc k D w ≠ 2 := by
    intro w h1 h2; simp only [bc]; split
    · simp
    · split
      · simp
      · omega
  by_cases hH : 2 ≤ (us.filter f).length
  · -- two high values: y - 1 ≥ 2 D L + D ≥ N
    have : 2 * (D * L) ≤ 1 * (us.filter f).sum := by
      have := Int.mul_le_mul_of_nonneg_right (show (2 : Int) ≤ (us.filter f).length by omega) hDL0; omega
    have hL1 : D * (k + 2) ≤ D * L + D := by omega
    omega
  by_cases hH0 : (us.filter f).length = 0
  · -- no high value
    have hnil : us.filter f = [] := List.length_eq_zero_iff.mp hH0
    have hall : ∀ u ∈ us, u < D * L := by
      intro u hu
      have : u ∈ us.filter (fun u => !f u) := by
        simp only [List.mem_filter, f, Bool.not_eq_true', decide_eq_false_iff_not]
        refine ⟨hu, fun h => ?_⟩
        have : u ∈ us.filter f := by simp only [List.mem_filter, f, decide_eq_true_eq]; exact ⟨hu, h⟩
        rw [hnil] at this; simp at this
      exact (hlow u this).2
    -- some value exists (k ≥ 1)
    obtain ⟨u1, hu1⟩ : ∃ u, u ∈ us := by
      cases h : us with
      | nil => rw [h] at hlen; simp at hlen; omega
      | cons a _ => exact ⟨a, by simp⟩
    by_cases two : cell1 k D u0 = 2
    · -- every value has cell 2: each u ≥ D(k+2), so u0 ≥ D L, and then u0 ≥ N
      have hge : ∀ u ∈ us, D * (k + 2) ≤ 1 * u := by
        intro u hu
        have h := hcol u hu; rw [two, cell_low u (hall u hu)] at h
        simp only [bc] at h
        split at h
        · simp at h
        · split at h
          · simp at h
          · omega
      have := sum_lb 1 (D * (k + 2)) us hge
      rw [hlen] at this
      have hk2 : k * (D * (k + 2)) = D * (k + 2) * k := Int.mul_comm _ _
      have hhi : D * L ≤ u0 := by omega
      have h := cell_high u0 hhi; rw [two] at h
      have := bc_lt (u0 - D * L) (by omega) (by omega)
      exact this h.symm
    · have hlt : ∀ u ∈ us, 0 ≤ u ∧ u < D * (k + 2) := by
        intro u hu
        refine ⟨(hrange u hu).1, low01 u (hrange u hu).1 (hall u hu) ?_⟩
        rw [hcol u hu]; exact two
      have hsm := sum_ub 1 (D * (k + 2) - 1) us (fun u hu => by have := (hlt u hu).2; omega)
      rw [hlen] at hsm
      have e : k * (D * (k + 2) - 1) = D * (k + 2) * k - k := by grind
      have hu0L : u0 < D * L := by omega
      have hu0b : u0 < D * (k + 2) := low01 u0 hu00 hu0L two
      exact base k D hk hD us u0 hlen hlt hu00 hu0b
        (fun u hu => by rw [← cell_low u (hall u hu), ← cell_low u0 hu0L]; exact hcol u hu) hus
  · -- exactly one high value h0
    have hone : (us.filter f).length = 1 := by omega
    obtain ⟨h0, hh0⟩ : ∃ h0, us.filter f = [h0] := by
      cases h : us.filter f with
      | nil => rw [h] at hone; simp at hone
      | cons a t => cases t with
        | nil => exact ⟨a, rfl⟩
        | cons b t' => rw [h] at hone; simp at hone
    have hh0m : h0 ∈ us.filter f := by rw [hh0]; simp
    have ⟨hh0a, hh0b⟩ := hhigh h0 hh0m
    have hh0u : h0 ∈ us := (List.mem_filter.mp hh0m).1
    have hlowmem : ∀ u ∈ us.filter (fun u => !f u), u ∈ us := fun u hu => (List.mem_filter.mp hu).1
    rw [hh0] at s1 s2
    generalize us.filter (fun u => !f u) = low at s1 s2 hlow hlowmem hlows
    have hsum1 : us.sum = h0 + low.sum := by rw [s1]; simp
    have hlen1 : (low.length : Int) = k - 1 := by simp at s2; omega
    have hu0H : D * L ≤ u0 := by omega
    have w0r : u0 - D * L < D * (k + 2) := by omega
    have c0 := cell_high u0 hu0H
    have hcol0 : cell1 k D u0 ≠ 2 := by rw [c0]; exact bc_lt _ (by omega) w0r
    have hlowr : ∀ u ∈ low, 0 ≤ u ∧ u < D * (k + 2) := by
      intro u hu
      have hm := hlowmem u hu
      refine ⟨(hlow u hu).1, low01 u (hlow u hu).1 (hlow u hu).2 ?_⟩
      rw [hcol u hm]; exact hcol0
    apply base k D hk hD ((h0 - D * L) :: low) (u0 - D * L)
    · simp only [List.length_cons]; push_cast; omega
    · intro v hv
      simp only [List.mem_cons] at hv
      rcases hv with rfl | hv
      · omega
      · exact hlowr v hv
    · omega
    · exact w0r
    · intro v hv
      simp only [List.mem_cons] at hv
      rcases hv with rfl | hv
      · rw [← cell_high h0 hh0a, ← c0]; exact hcol h0 hh0u
      · rw [← cell_low v (hlow v hv).2, ← c0]; exact hcol v (hlowmem v hv)
    · simp only [List.sum_cons]; omega

end YRado
