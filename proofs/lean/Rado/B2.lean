import Rado.JE0
import Rado.JE2
import Rado.JE4
import Rado.JE6
import Rado.JE10
import Rado.JO1
import Rado.JO3
import Rado.JO7
import Rado.JO9

set_option autoImplicit false

namespace YRado

/-- g(k) for the classes certified: 8 for odd k, 6 for k ≡ 2 (mod 6), 4 for k ≡ 0, 4 (mod 6). -/
def gB2 (k : Nat) : Int := if k % 2 = 1 then 8 else if k % 6 = 2 then 6 else 4

/-- Three-colour Rado numbers of x1 + ... + xk + c = 2y (docs/rado_numbers.md), for every k ≥ 9 with
k mod 12 not 5, 8 or 11, and every c with g(k) ∣ k - 2 + c ≥ 1: the Rado number is 1 + N0 with
8·N0 = (k - 2 + c)(k^2 + 2k + 8). -/
theorem B2 (k : Nat) (hk : 9 ≤ k) (hcl : k % 12 ≠ 5 ∧ k % 12 ≠ 8 ∧ k % 12 ≠ 11) (c : Int)
    (ht : 1 ≤ (k : Int) - 2 + c) (hg : gB2 k ∣ (k : Int) - 2 + c) :
    ∃ N0 : Int, 8 * N0 = ((k : Int) - 2 + c) * ((k : Int) ^ 2 + 2 * (k : Int) + 8) ∧
      (∀ χ : Int → Fin 3, MonoE χ k (1 + N0) c 2) ∧ (∃ χ : Int → Fin 3, ¬ MonoE χ k N0 c 2) := by
  have hm : k % 12 = 0 ∨ k % 12 = 1 ∨ k % 12 = 2 ∨ k % 12 = 3 ∨ k % 12 = 4 ∨ k % 12 = 6 ∨
      k % 12 = 7 ∨ k % 12 = 9 ∨ k % 12 = 10 := by omega
  unfold gB2 at hg
  rcases hm with h | h | h | h | h | h | h | h | h
  · rw [if_neg (by omega), if_neg (by omega)] at hg; exact JE0.exact2 k h (by omega) c ht hg
  · rw [if_pos (by omega)] at hg; exact JO1.exact2 k h (by omega) c ht hg
  · rw [if_neg (by omega), if_pos (by omega)] at hg; exact JE2.exact2 k h (by omega) c ht hg
  · rw [if_pos (by omega)] at hg; exact JO3.exact2 k h (by omega) c ht hg
  · rw [if_neg (by omega), if_neg (by omega)] at hg; exact JE4.exact2 k h (by omega) c ht hg
  · rw [if_neg (by omega), if_neg (by omega)] at hg; exact JE6.exact2 k h (by omega) c ht hg
  · rw [if_pos (by omega)] at hg; exact JO7.exact2 k h (by omega) c ht hg
  · rw [if_pos (by omega)] at hg; exact JO9.exact2 k h (by omega) c ht hg
  · rw [if_neg (by omega), if_neg (by omega)] at hg; exact JE10.exact2 k h (by omega) c ht hg

end YRado

#print axioms YRado.B2
