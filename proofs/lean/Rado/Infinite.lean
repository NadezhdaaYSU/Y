import Rado.Cert

/-!
# The infinite case for b = 1 (docs/rado_numbers.md)

If a prime p in {2, 3} divides k - 1 but not c, colouring x by x mod p leaves no monochromatic solution of
x1 + ... + xk + c = y, for every N.
-/

set_option autoImplicit false

namespace YRado

def modColour (p : Int) (hp0 : 0 < p) (hp : p ≤ 3) (x : Int) : Fin 3 :=
  ⟨(x % p).toNat, by have := Int.emod_nonneg x (by omega : p ≠ 0); have := Int.emod_lt_of_pos x hp0; omega⟩

theorem sum_mod (p r : Int) : ∀ xs : List Int, (∀ x ∈ xs, ∃ q, x = r + p * q) →
    ∃ q, xs.sum = xs.length * r + p * q
  | [], _ => ⟨0, by simp⟩
  | x :: xs, h => by
      obtain ⟨q1, h1⟩ := h x (by simp)
      obtain ⟨q2, h2⟩ := sum_mod p r xs (fun y hy => h y (by simp [hy]))
      refine ⟨q1 + q2, ?_⟩
      simp only [List.sum_cons, List.length_cons, h1, h2]; push_cast; grind

theorem infinite (p : Int) (hp0 : 2 ≤ p) (hp : p ≤ 3) (k c N : Int) (kn : Nat) (hkn : (kn : Int) = k)
    (hk : p ∣ k - 1) (hc : ¬ p ∣ c) : ¬ MonoE (modColour p (by omega) hp) kn N c 1 := by
  rintro ⟨xs, y, hl, _, _, _, hm, hs⟩
  have hp0' : p ≠ 0 := by omega
  have ey : y = y % p + p * (y / p) := (Int.emod_add_mul_ediv y p).symm
  have hx : ∀ x ∈ xs, ∃ q, x = y % p + p * q := by
    intro x hx
    have e := hm x hx
    simp only [modColour, Fin.mk.injEq] at e
    have h1 := Int.emod_nonneg x hp0'; have h2 := Int.emod_nonneg y hp0'
    have e' : x % p = y % p := by omega
    exact ⟨x / p, by have := Int.emod_add_mul_ediv x p; omega⟩
  obtain ⟨q, hq⟩ := sum_mod p (y % p) xs hx
  obtain ⟨m, hm'⟩ := hk
  rw [hl, hkn] at hq
  apply hc
  -- c = y - sum = (y % p + p (y / p)) - (k (y % p) + p q) and k = 1 + p m
  refine ⟨y / p - q - m * (y % p), ?_⟩
  have hk1 : k = 1 + p * m := by omega
  rw [hk1] at hq
  grind

end YRado
