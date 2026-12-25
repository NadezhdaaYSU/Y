import Rado.JK2
import Rado.JA0
import Rado.JA1
import Rado.JA2
import Rado.JA3
import Rado.JA4
import Rado.JA5
import Rado.Infinite

set_option autoImplicit false

namespace YRado

/-- Three-colour Rado numbers of x1 + ... + xk + c = y (docs/rado_numbers.md), for every k ≥ 2 and every c with
k - 1 + c ≥ 1. If gcd(k - 1, 6) divides c (that is: 2 ∣ c when k is odd, and 3 ∣ c when k ≡ 1 mod 3), every
3-colouring of 1 .. 1 + (k-1+c)(k^2+3k+3) has a monochromatic solution and some 3-colouring of 1 .. (k-1+c)(k^2+3k+3)
has none. Otherwise, for every N some 3-colouring of 1 .. N has no monochromatic solution. -/
theorem R3 (k : Nat) (hk : 2 ≤ k) (c : Int) (ht : 1 ≤ (k : Int) - 1 + c) :
    ((k % 2 = 1 → (2 : Int) ∣ c) → (k % 3 = 1 → (3 : Int) ∣ c) →
      (∀ χ : Int → Fin 3, MonoE χ k (1 + ((k : Int) - 1 + c) * ((k : Int) ^ 2 + 3 * (k : Int) + 3)) c 1) ∧
      (∃ χ : Int → Fin 3, ¬ MonoE χ k (((k : Int) - 1 + c) * ((k : Int) ^ 2 + 3 * (k : Int) + 3)) c 1)) ∧
    ((k % 2 = 1 ∧ ¬ (2 : Int) ∣ c) ∨ (k % 3 = 1 ∧ ¬ (3 : Int) ∣ c) →
      ∀ N : Int, ∃ χ : Int → Fin 3, ¬ MonoE χ k N c 1) := by
  constructor
  · intro h2 h3
    -- the class theorem for k mod 6 gives the value with 1 * N0 = (k - 1 + c)(k^2 + 3k + 3)
    have key : ∃ N0 : Int, 1 * N0 = ((k : Int) - 1 + c) * ((k : Int) ^ 2 + 3 * (k : Int) + 3) ∧
        (∀ χ : Int → Fin 3, MonoE χ k (1 + N0) c 1) ∧ (∃ χ : Int → Fin 3, ¬ MonoE χ k N0 c 1) := by
      have hm : k % 6 = 0 ∨ k % 6 = 1 ∨ k % 6 = 2 ∨ k % 6 = 3 ∨ k % 6 = 4 ∨ k % 6 = 5 := by omega
      rcases hm with h | h | h | h | h | h
      · exact JA0.exact2 k h (by omega) c ht (by omega)
      · exact JA1.exact2 k h (by omega) c ht (by omega)
      · by_cases e : k = 2
        · exact JK2.exact2 k e (by omega) c ht (by omega)
        · exact JA2.exact2 k h (by omega) c ht (by omega)
      · exact JA3.exact2 k h (by omega) c ht (by omega)
      · exact JA4.exact2 k h (by omega) c ht (by omega)
      · exact JA5.exact2 k h (by omega) c ht (by omega)
    obtain ⟨N0, hN0, hu, hl⟩ := key
    have e : N0 = ((k : Int) - 1 + c) * ((k : Int) ^ 2 + 3 * (k : Int) + 3) := by omega
    rw [e] at hu hl
    exact ⟨hu, hl⟩
  · intro h N
    rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · exact ⟨_, infinite 2 (by decide) (by decide) k c N k rfl (by omega) h2⟩
    · exact ⟨_, infinite 3 (by decide) (by decide) k c N k rfl (by omega) h2⟩

end YRado

#print axioms YRado.R3
