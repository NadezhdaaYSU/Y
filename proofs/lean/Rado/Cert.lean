import Rado.Poly

/-!
# From a parametric certificate to a Rado statement for every k in a class

A certificate (`Cert`) lists elements `e(j)` and solutions as polynomials in `j`, for
`k(j)` and a top `U(j)` that are polynomials in `j` too. `Cert.check` (computed by the
kernel) says: for every integer `j ≥ j0`, each element lies in `[0, U(j)]`, each solution's
multiplicities are `≥ 0` and add up to `k(j)`, and `Σ m·e + g = B·e_z` holds as an identity.
`chkClauses` says that every clause of a formula is one of: "element `i` has a colour",
"element 0 has colour 0", "element g/B has colour 1", or "the elements of solution `s`
are not all of colour `q`".

`Cert.sound`: if the certificate checks, every clause is accounted for, and the formula
is unsatisfiable (Y's Lean LRAT checker proves this), then for every `j ≥ j0` every
3-colouring of the integers has a monochromatic solution of `u1 + ... + uk + g = B·u0` with
every `u` in `[0, U(j)]`.

`subst`: such a statement for `(g, U)` gives one for `x1 + ... + xk + c = B·y` with every
value in `[1, 1 + d·U]`, whenever `k - B + c = g·d` and `d ≥ 0` (put `x = 1 + d·u`).
-/


set_option autoImplicit false

namespace YRado

structure Part where
  m : List Int
  i : Nat

structure Sol where
  parts : List Part
  z : Nat

structure Cert where
  k : List Int
  g : Int
  B : Int
  j0 : Nat
  sh : Nat
  top : List Int
  E : List (List Int)
  sols : List Sol
  zero : Nat
  gg : Nat

def Cert.el (C : Cert) (i : Nat) : List Int := C.E.getD i []

def Cert.inRange (C : Cert) (i : Nat) : Bool :=
  nonnegFrom (C.el i) C.j0 C.sh && nonnegFrom (psub C.top (C.el i)) C.j0 C.sh

def sumM : List Part → List Int
  | [] => []
  | p :: ps => padd p.m (sumM ps)

def sumME (C : Cert) : List Part → List Int
  | [] => []
  | p :: ps => padd (pmul p.m (C.el p.i)) (sumME C ps)

def Cert.solOk (C : Cert) (s : Sol) : Bool :=
  s.parts.all (fun p => nonnegFrom p.m C.j0 C.sh && C.inRange p.i) && C.inRange s.z &&
  peq (sumM s.parts) C.k && peq (padd [C.g] (sumME C s.parts)) (psmul C.B (C.el s.z))

def Cert.check (C : Cert) : Bool :=
  nonnegFrom C.k C.j0 C.sh && C.inRange C.gg && allZero (C.el C.zero) &&
  peq (psmul C.B (C.el C.gg)) [C.g] && nonnegFrom C.top C.j0 C.sh && C.sols.all C.solOk

/-- The variable "element `i` has colour `q`" (q = 0, 1, 2), as a DIMACS literal. -/
def lit (i q : Nat) : Int := ((3 * i + q + 1 : Nat) : Int)

def supp (s : Sol) : List Nat := s.z :: s.parts.map (·.i)

def Cert.clauseOk (C : Cert) (cl : List Int) : Nat → Bool
  | 0 => match cl with
         | l :: _ => decide (cl = [lit ((l.toNat - 1) / 3) 0, lit ((l.toNat - 1) / 3) 1, lit ((l.toNat - 1) / 3) 2])
         | [] => false
  | 1 => decide (cl = [lit C.zero 0])
  | 2 => decide (cl = [lit C.gg 1])
  | h + 3 => match C.sols[h]? with
             | none => false
             | some s => [0, 1, 2].any (fun q => (supp s).all (fun i => decide (-(lit i q) ∈ cl)))

def chkClauses (C : Cert) : List (List Int) → List Nat → Bool
  | [], _ => true
  | cl :: cls, h :: hs => C.clauseOk cl h && chkClauses C cls hs
  | _ :: _, [] => false

theorem chkClauses_mem (C : Cert) : ∀ (cnf : List (List Int)) (hs : List Nat),
    chkClauses C cnf hs = true → ∀ cl ∈ cnf, ∃ h, C.clauseOk cl h = true
  | [], _, _ => by simp
  | cl :: cls, h :: hs, H => by
      simp only [chkClauses, Bool.and_eq_true] at H
      intro c hc
      simp only [List.mem_cons] at hc
      rcases hc with rfl | hc
      · exact ⟨h, H.1⟩
      · exact chkClauses_mem C cls hs H.2 c hc
  | _ :: _, [], H => by simp [chkClauses] at H

/-- A monochromatic solution of `u1 + ... + uk + g = B·u0`, every `u` in `[0, U]`. -/
def MonoQ (χ : Int → Fin 3) (k : Nat) (U g B : Int) : Prop :=
  ∃ us : List Int, ∃ u0 : Int, us.length = k ∧ (∀ u ∈ us, 0 ≤ u ∧ u ≤ U) ∧ 0 ≤ u0 ∧ u0 ≤ U ∧
    (∀ u ∈ us, χ u = χ u0) ∧ us.sum + g = B * u0

/-- A monochromatic solution of `x1 + ... + xk + c = B·y`, every value in `[1, N]`. -/
def MonoE (χ : Int → Fin 3) (k : Nat) (N c B : Int) : Prop :=
  ∃ xs : List Int, ∃ y : Int, xs.length = k ∧ (∀ x ∈ xs, 1 ≤ x ∧ x ≤ N) ∧ 1 ≤ y ∧ y ≤ N ∧
    (∀ x ∈ xs, χ x = χ y) ∧ xs.sum + c = B * y

theorem rep_sum (a : Int) : ∀ n : Nat, (List.replicate n a).sum = (n : Int) * a
  | 0 => by simp
  | n + 1 => by simp only [List.replicate_succ, List.sum_cons, rep_sum a n]; grind

theorem fin3_inj : ∀ (x y z w : Fin 3), z ≠ w →
    (if x = z then 0 else if x = w then 1 else 2 : Nat) = (if y = z then 0 else if y = w then 1 else 2) →
    x = y := by decide

/-- The values of a solution at `j`. -/
def realise (C : Cert) (j : Int) : List Part → List Int
  | [] => []
  | p :: ps => List.replicate (ev p.m j).toNat (ev (C.el p.i) j) ++ realise C j ps

theorem realise_length (C : Cert) (j : Int) : ∀ ps : List Part, (∀ p ∈ ps, 0 ≤ ev p.m j) →
    ((realise C j ps).length : Int) = ev (sumM ps) j
  | [], _ => by simp [realise, sumM, ev]
  | p :: ps, h => by
      have h1 := h p (by simp)
      have ih := realise_length C j ps (fun q hq => h q (by simp [hq]))
      simp only [realise, List.length_append, List.length_replicate, sumM, ev_padd]
      omega

theorem realise_sum (C : Cert) (j : Int) : ∀ ps : List Part, (∀ p ∈ ps, 0 ≤ ev p.m j) →
    (realise C j ps).sum = ev (sumME C ps) j
  | [], _ => by simp [realise, sumME, ev]
  | p :: ps, h => by
      have h1 := h p (by simp)
      have ih := realise_sum C j ps (fun q hq => h q (by simp [hq]))
      simp only [realise, List.sum_append, rep_sum, sumME, ev_padd, ev_pmul, ih]
      have : (((ev p.m j).toNat : Nat) : Int) = ev p.m j := Int.toNat_of_nonneg h1
      rw [this]

theorem realise_mem (C : Cert) (j : Int) : ∀ (ps : List Part) (u : Int), u ∈ realise C j ps →
    ∃ p ∈ ps, u = ev (C.el p.i) j
  | [], u, hu => by simp [realise] at hu
  | p :: ps, u, hu => by
      simp only [realise, List.mem_append, List.mem_replicate] at hu
      rcases hu with ⟨_, rfl⟩ | hu
      · exact ⟨p, by simp, rfl⟩
      · obtain ⟨q, hq, e⟩ := realise_mem C j ps u hu
        exact ⟨q, by simp [hq], e⟩

theorem inRange_sound {C : Cert} {i : Nat} (h : C.inRange i = true) (j : Nat) (hj : C.j0 ≤ j) :
    0 ≤ ev (C.el i) j ∧ ev (C.el i) j ≤ ev C.top j := by
  simp only [Cert.inRange, Bool.and_eq_true] at h
  have a := nonnegFrom_sound h.1 j hj
  have b := nonnegFrom_sound h.2 j hj
  rw [ev_psub] at b
  omega

/-- What a clause may say: an element has a colour, 0 has colour 0, g/B has colour 1, or the elements of a listed
solution are not all of one colour. -/
def Justified (C : Cert) (cl : List Int) : Prop :=
  (∃ i, cl = [lit i 0, lit i 1, lit i 2]) ∨ cl = [lit C.zero 0] ∨ cl = [lit C.gg 1] ∨
    ∃ s ∈ C.sols, ∃ q, q < 3 ∧ ∀ i ∈ supp s, -(lit i q) ∈ cl

theorem clauseOk_just {C : Cert} {cl : List Int} {h : Nat} (hh : C.clauseOk cl h = true) : Justified C cl := by
  match h, hh with
  | 0, hh =>
    cases cl with
    | nil => simp [Cert.clauseOk] at hh
    | cons l rest =>
      simp only [Cert.clauseOk, decide_eq_true_eq] at hh
      exact Or.inl ⟨_, hh⟩
  | 1, hh => simp only [Cert.clauseOk, decide_eq_true_eq] at hh; exact Or.inr (Or.inl hh)
  | 2, hh => simp only [Cert.clauseOk, decide_eq_true_eq] at hh; exact Or.inr (Or.inr (Or.inl hh))
  | h + 3, hh =>
    simp only [Cert.clauseOk] at hh
    split at hh
    · simp at hh
    · rename_i s hs
      simp only [List.any_eq_true, List.all_eq_true, decide_eq_true_eq] at hh
      obtain ⟨q, hq3, hq⟩ := hh
      exact Or.inr (Or.inr (Or.inr ⟨s, List.mem_of_getElem? hs, q, by simp at hq3; omega, hq⟩))

/-- The clause check that walks the solutions in order: hint 3 uses the current solution, hint 4 moves to the next. -/
def solClause (s : Sol) (cl : List Int) : Bool :=
  [0, 1, 2].any (fun q => (supp s).all (fun i => decide (-(lit i q) ∈ cl)))

def aloOk (cl : List Int) : Bool :=
  match cl with
  | l :: _ => decide (cl = [lit ((l.toNat - 1) / 3) 0, lit ((l.toNat - 1) / 3) 1, lit ((l.toNat - 1) / 3) 2])
  | [] => false

def headClause : List Sol → List Int → Bool
  | s :: _, cl => solClause s cl
  | [], _ => false

def chkClauses2 (C : Cert) : List (List Int) → List Nat → List Sol → Bool
  | [], _, _ => true
  | cl :: cls, h :: hs, ss =>
      (if h = 0 then aloOk cl else if h = 1 then decide (cl = [lit C.zero 0])
       else if h = 2 then decide (cl = [lit C.gg 1]) else if h = 3 then headClause ss cl else headClause ss.tail cl) &&
      chkClauses2 C cls hs (if h = 4 then ss.tail else ss)
  | _ :: _, [], _ => false

theorem headClause_just {C : Cert} {ss : List Sol} {cl : List Int} (hss : ∀ s ∈ ss, s ∈ C.sols)
    (h : headClause ss cl = true) : Justified C cl := by
  cases ss with
  | nil => simp [headClause] at h
  | cons s _ =>
    simp only [headClause, solClause, List.any_eq_true, List.all_eq_true, decide_eq_true_eq] at h
    obtain ⟨q, hq3, hq⟩ := h
    exact Or.inr (Or.inr (Or.inr ⟨s, hss s (by simp), q, by simp at hq3; omega, hq⟩))

theorem tail_sub {C : Cert} {ss : List Sol} (hss : ∀ s ∈ ss, s ∈ C.sols) : ∀ s ∈ ss.tail, s ∈ C.sols := by
  intro s hs; cases ss with
  | nil => simp at hs
  | cons a t => exact hss s (List.mem_cons_of_mem a hs)

theorem chkClauses2_just (C : Cert) : ∀ (cnf : List (List Int)) (hs : List Nat) (ss : List Sol),
    (∀ s ∈ ss, s ∈ C.sols) → chkClauses2 C cnf hs ss = true → ∀ cl ∈ cnf, Justified C cl
  | [], _, _, _, _ => by simp
  | cl :: cls, h :: hs, ss, hss, H => by
      simp only [chkClauses2, Bool.and_eq_true] at H
      intro c hc
      simp only [List.mem_cons] at hc
      rcases hc with rfl | hc
      · have H1 := H.1
        split at H1
        · cases c with
          | nil => simp [aloOk] at H1
          | cons l rest => simp only [aloOk, decide_eq_true_eq] at H1; exact Or.inl ⟨_, H1⟩
        · split at H1
          · simp only [decide_eq_true_eq] at H1; exact Or.inr (Or.inl H1)
          · split at H1
            · simp only [decide_eq_true_eq] at H1; exact Or.inr (Or.inr (Or.inl H1))
            · split at H1
              · exact headClause_just hss H1
              · exact headClause_just (tail_sub hss) H1
      · by_cases h4 : h = 4
        · have H2 := H.2; rw [if_pos h4] at H2; exact chkClauses2_just C cls hs ss.tail (tail_sub hss) H2 c hc
        · have H2 := H.2; rw [if_neg h4] at H2; exact chkClauses2_just C cls hs ss hss H2 c hc
  | _ :: _, [], _, _, H => by simp [chkClauses2] at H

theorem Cert.sound_of (C : Cert) (hC : C.check = true) (cnf : List (List Int))
    (hall : ∀ cl ∈ cnf, Justified C cl)
    (hunsat : ¬ ∃ a : Nat → Bool, ∀ c ∈ cnf, ∃ l ∈ c, a l.natAbs = decide (0 < l))
    (j : Nat) (hj : C.j0 ≤ j) (χ : Int → Fin 3) :
    MonoQ χ (ev C.k j).toNat (ev C.top j) C.g C.B := by
  simp only [Cert.check, Bool.and_eq_true, List.all_eq_true] at hC
  obtain ⟨⟨⟨⟨⟨hk, hgg⟩, hz⟩, hggv⟩, htop⟩, hsols⟩ := hC
  have hk0 := nonnegFrom_sound hk j hj
  have hU := nonnegFrom_sound htop j hj
  apply Classical.byContradiction
  intro hno
  let v1 := ev (C.el C.gg) j
  have hv1 := inRange_sound hgg j hj
  have hBv1 : C.B * v1 = C.g := by
    have := ev_peq hggv (j : Int); simp only [ev_psmul, ev] at this; simpa [v1] using this
  have hdiff : χ 0 ≠ χ v1 := by
    intro e; apply hno
    refine ⟨List.replicate (ev C.k j).toNat 0, v1, by simp, ?_, hv1.1, hv1.2, ?_, ?_⟩
    · intro u hu; simp only [List.mem_replicate] at hu; omega
    · intro u hu; simp only [List.mem_replicate] at hu; rw [hu.2]; exact e
    · simp; omega
  let col : Int → Nat := fun u => if χ u = χ 0 then 0 else if χ u = χ v1 then 1 else 2
  have col_lt : ∀ u, col u < 3 := by intro u; simp only [col]; split <;> (try split) <;> omega
  have col_inj : ∀ u w, col u = col w → χ u = χ w := fun u w e => fin3_inj _ _ _ _ hdiff e
  let a : Nat → Bool := fun v => decide (col (ev (C.el ((v - 1) / 3)) j) = (v - 1) % 3)
  have alit : ∀ i q, q < 3 → (a (lit i q).natAbs = true ↔ col (ev (C.el i) j) = q) := by
    intro i q hq
    have e1 : (lit i q).natAbs = 3 * i + q + 1 := by unfold lit; rfl
    have e2 : (3 * i + q + 1 - 1) / 3 = i := by omega
    have e3 : (3 * i + q + 1 - 1) % 3 = q := by omega
    simp only [a, e1, e2, e3, decide_eq_true_eq]
  apply hunsat
  refine ⟨a, ?_⟩
  intro cl hcl'
  rcases hall cl hcl' with ⟨i, rfl⟩ | rfl | rfl | ⟨s, hsm, q, hq3', hq⟩
  · have hc := col_lt (ev (C.el i) j)
    have pos : ∀ q, 0 < lit i q := by intro q; unfold lit; omega
    obtain ⟨q, hq, hcq⟩ : ∃ q, q < 3 ∧ col (ev (C.el i) j) = q := ⟨_, hc, rfl⟩
    refine ⟨lit i q, ?_, ?_⟩
    · have : q = 0 ∨ q = 1 ∨ q = 2 := by omega
      rcases this with rfl | rfl | rfl <;> simp
    · rw [(alit i q hq).2 hcq]; simp [pos q]
  · refine ⟨lit C.zero 0, by simp, ?_⟩
    have e0 : ev (C.el C.zero) j = 0 := ev_zero _ _ hz
    rw [(alit C.zero 0 (by omega)).2 (by simp [col, e0])]
    have : 0 < lit C.zero 0 := by unfold lit; omega
    simp [this]
  · refine ⟨lit C.gg 1, by simp, ?_⟩
    have : col v1 = 1 := by
      show (if χ v1 = χ 0 then 0 else if χ v1 = χ v1 then 1 else 2) = 1
      rw [if_neg (fun e => hdiff e.symm), if_pos rfl]
    rw [(alit C.gg 1 (by omega)).2 this]
    have : 0 < lit C.gg 1 := by unfold lit; omega
    simp [this]
  · have hsok := hsols s hsm
    simp only [Cert.solOk, Bool.and_eq_true, List.all_eq_true] at hsok
    obtain ⟨⟨⟨hparts, hzr⟩, hsum⟩, hid⟩ := hsok
    apply Classical.byContradiction
    intro hnone
    have allq : ∀ i ∈ supp s, col (ev (C.el i) j) = q := by
      intro i hi
      have hm := hq i hi
      apply (alit i q hq3').1
      apply Classical.byContradiction
      intro hf
      apply hnone
      refine ⟨-(lit i q), hm, ?_⟩
      have e : (-(lit i q)).natAbs = (lit i q).natAbs := Int.natAbs_neg _
      rw [e]
      have hp : ¬ (0 < -(lit i q)) := by simp [lit]; omega
      simp only [hp, decide_false]
      simpa using hf
    apply hno
    have hm0 : ∀ p ∈ s.parts, 0 ≤ ev p.m j := by
      intro p hp
      exact nonnegFrom_sound (hparts p hp).1 j hj
    have hzr' := inRange_sound hzr j hj
    refine ⟨realise C j s.parts, ev (C.el s.z) j, ?_, ?_, hzr'.1, hzr'.2, ?_, ?_⟩
    · have := realise_length C j s.parts hm0
      rw [ev_peq hsum] at this
      omega
    · intro u hu
      obtain ⟨p, hp, rfl⟩ := realise_mem C j s.parts u hu
      exact inRange_sound (hparts p hp).2 j hj
    · intro u hu
      obtain ⟨p, hp, rfl⟩ := realise_mem C j s.parts u hu
      apply col_inj
      rw [allq p.i (by simp [supp]; exact Or.inr ⟨p, hp, rfl⟩), allq s.z (by simp [supp])]
    · rw [realise_sum C j s.parts hm0]
      have := ev_peq hid (j : Int)
      simp only [ev_padd, ev_psmul, ev] at this
      omega

theorem Cert.sound (C : Cert) (hC : C.check = true) (cnf : List (List Int)) (hints : List Nat)
    (hcl : chkClauses C cnf hints = true)
    (hunsat : ¬ ∃ a : Nat → Bool, ∀ c ∈ cnf, ∃ l ∈ c, a l.natAbs = decide (0 < l))
    (j : Nat) (hj : C.j0 ≤ j) (χ : Int → Fin 3) :
    MonoQ χ (ev C.k j).toNat (ev C.top j) C.g C.B :=
  C.sound_of hC cnf (fun cl hcl' => by
    obtain ⟨h, hh⟩ := chkClauses_mem C cnf hints hcl cl hcl'; exact clauseOk_just hh) hunsat j hj χ

theorem Cert.sound2 (C : Cert) (hC : C.check = true) (cnf : List (List Int)) (hints : List Nat)
    (hcl : chkClauses2 C cnf hints C.sols = true)
    (hunsat : ¬ ∃ a : Nat → Bool, ∀ c ∈ cnf, ∃ l ∈ c, a l.natAbs = decide (0 < l))
    (j : Nat) (hj : C.j0 ≤ j) (χ : Int → Fin 3) :
    MonoQ χ (ev C.k j).toNat (ev C.top j) C.g C.B :=
  C.sound_of hC cnf (chkClauses2_just C cnf hints C.sols (fun s hs => hs) hcl) hunsat j hj χ

theorem map_sum (d : Int) : ∀ us : List Int, (us.map (fun u => 1 + d * u)).sum = us.length + d * us.sum
  | [] => by simp
  | u :: us => by simp only [List.map_cons, List.sum_cons, List.length_cons, map_sum d us]; grind

/-- Substitution `x = 1 + d·u`. -/
theorem subst {k : Nat} {U g B c d : Int} (hd : 0 ≤ d) (ht : (k : Int) - B + c = g * d)
    (hQ : ∀ χ' : Int → Fin 3, MonoQ χ' k U g B) (χ : Int → Fin 3) : MonoE χ k (1 + d * U) c B := by
  obtain ⟨us, u0, hl, hr, h0, h0U, hm, hs⟩ := hQ (fun u => χ (1 + d * u))
  refine ⟨us.map (fun u => 1 + d * u), 1 + d * u0, by simp [hl], ?_, ?_, ?_, ?_, ?_⟩
  · intro x hx
    simp only [List.mem_map] at hx
    obtain ⟨u, hu, rfl⟩ := hx
    have := hr u hu
    have a := Int.mul_nonneg hd this.1
    have b := Int.mul_le_mul_of_nonneg_left this.2 hd
    omega
  · have := Int.mul_nonneg hd h0; omega
  · have := Int.mul_le_mul_of_nonneg_left h0U hd; omega
  · intro x hx
    simp only [List.mem_map] at hx
    obtain ⟨u, hu, rfl⟩ := hx
    exact hm u hu
  · rw [map_sum, hl]; grind

end YRado
