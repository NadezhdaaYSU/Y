import Rado.B2
import Rado.JP2K4
import Rado.JP2K5
import Rado.JP2K6
import Rado.JP2K7
import Rado.JP2K8
import Rado.JP2K11
import Rado.JP2K17
import Rado.JP2K20
import Rado.JP2K32

set_option autoImplicit false

namespace YRado

/-- g(k) for x1 + ... + xk + c = 2y: 24 for k ≡ 5 (mod 6), 8 for other odd k, 6 for k ≡ 2 (mod 6), 4 otherwise. -/
def gB2full (k : Nat) : Int := if k % 6 = 5 then 24 else if k % 2 = 1 then 8 else if k % 6 = 2 then 6 else 4

/-- Three-colour Rado numbers of x1 + ... + xk + c = 2y (docs/rado_numbers.md), in Lean: every k ≥ 4 except
k ≡ 8 (mod 12) from k = 44 on and k ≡ 5 (mod 6) from k = 23 on, every c with g(k) ∣ k - 2 + c ≥ 1: the Rado number is
1 + N0 with 8·N0 = (k - 2 + c)(k^2 + 2k + 8). Nine classes of k mod 12 from class certificates, and k = 4, 5, 6, 7, 8,
11, 17, 20, 32 from one-k proofs. (k = 23, 29, 35 and 44 are proved outside Lean; the Lean file for k = 23
needed more than 15 GB.) -/
theorem B2full (k : Nat) (hk : 4 ≤ k) (h8 : ¬ (k % 12 = 8 ∧ 44 ≤ k)) (h5 : ¬ (k % 6 = 5 ∧ 23 ≤ k)) (c : Int)
    (ht : 1 ≤ (k : Int) - 2 + c) (hg : gB2full k ∣ (k : Int) - 2 + c) :
    ∃ N0 : Int, 8 * N0 = ((k : Int) - 2 + c) * ((k : Int) ^ 2 + 2 * (k : Int) + 8) ∧
      (∀ χ : Int → Fin 3, MonoE χ k (1 + N0) c 2) ∧ (∃ χ : Int → Fin 3, ¬ MonoE χ k N0 c 2) := by
  by_cases hm : 9 ≤ k ∧ k % 12 ≠ 5 ∧ k % 12 ≠ 8 ∧ k % 12 ≠ 11
  · have h6 : ¬ (k % 6 = 5) := by omega
    have e : gB2 k = gB2full k := by unfold gB2 gB2full; rw [if_neg h6]
    exact B2 k hm.1 ⟨hm.2.1, hm.2.2.1, hm.2.2.2⟩ c ht (by rw [e]; exact hg)
  · have : k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 11 ∨ k = 17 ∨ k = 20 ∨ k = 32 := by omega
    rcases this with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · rw [show gB2full 4 = 4 by decide] at hg; exact JP2K4.exact2 4 rfl (by omega) c ht hg
    · rw [show gB2full 5 = 24 by decide] at hg; exact JP2K5.exact2 5 rfl (by omega) c ht hg
    · rw [show gB2full 6 = 4 by decide] at hg; exact JP2K6.exact2 6 rfl (by omega) c ht hg
    · rw [show gB2full 7 = 8 by decide] at hg; exact JP2K7.exact2 7 rfl (by omega) c ht hg
    · rw [show gB2full 8 = 6 by decide] at hg; exact JP2K8.exact2 8 rfl (by omega) c ht hg
    · rw [show gB2full 11 = 24 by decide] at hg; exact JP2K11.exact2 11 rfl (by omega) c ht hg
    · rw [show gB2full 17 = 24 by decide] at hg; exact JP2K17.exact2 17 rfl (by omega) c ht hg
    · rw [show gB2full 20 = 6 by decide] at hg; exact JP2K20.exact2 20 rfl (by omega) c ht hg
    · rw [show gB2full 32 = 6 by decide] at hg; exact JP2K32.exact2 32 rfl (by omega) c ht hg

end YRado

#print axioms YRado.B2full
