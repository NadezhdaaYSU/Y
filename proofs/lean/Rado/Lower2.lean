import Rado.Lower

/-!
# Two colours: the lower bound for every b ≥ 1 (docs/rado_numbers.md)

For `b ≥ 1`, `k ≥ 1`, `t = k - b + c ≥ 1` and `N` with `b^2·N = t·(k + b)`, colour `x` by 0 if `b·(x - 1) < t` and by 1
otherwise. Only the colours 0 and 1 are used, and no colour class holds a solution of `x1 + ... + xk + c = b·y` with every
value in `[1, N]`. This is the two-cell colouring A = [0, 1/b), B = [1/b, V) of the reals, in integers.
-/

set_option autoImplicit false

namespace YRado

def cell2 (b t x : Int) : Fin 3 := if b * (x - 1) < t then 0 else 1

theorem lower2 (b k t N c : Int) (kn : Nat) (hkn : (kn : Int) = k) (hb : 1 ≤ b) (_hk : 1 ≤ k) (_ht : 1 ≤ t)
    (hc : t = k - b + c) (hN : b * b * N = t * (k + b)) :
    (∀ x, cell2 b t x ≠ 2) ∧ ¬ MonoE (cell2 b t) kn N c b := by
  refine ⟨fun x => by unfold cell2; split <;> decide, ?_⟩
  rintro ⟨xs, y, hlen, hrange, hy1, hyN, hcol, hsum⟩
  have hlen' : (xs.length : Int) = k := by rw [hlen]; exact hkn
  by_cases h0 : b * (y - 1) < t
  · -- y in the bottom cell: the sum is at least k, so b·y ≥ k + c = t + b
    have hs : (xs.length : Int) * 1 ≤ 1 * xs.sum := sum_lb 1 1 xs (fun x hx => by have := (hrange x hx).1; omega)
    have : b * (y - 1) = xs.sum + c - b := by rw [Int.mul_sub, Int.mul_one]; omega
    omega
  · -- y in the top cell, so every x is too: b·(x - 1) ≥ t for each x
    have hy : cell2 b t y = 1 := by unfold cell2; simp [h0]
    have hx : ∀ x ∈ xs, t ≤ b * (x - 1) := by
      intro x hxm
      have := hcol x hxm; rw [hy] at this
      unfold cell2 at this; split at this
      · exact absurd this (by decide)
      · omega
    have hm : ∀ u ∈ xs.map (fun x => x - 1), t ≤ b * u := by
      intro u hu; obtain ⟨x, hxm, rfl⟩ := List.mem_map.mp hu; exact hx x hxm
    have hs := sum_lb b t _ hm
    rw [List.length_map, map_sub_sum, hlen'] at hs
    -- k·t ≤ b·(sum - k) = b·(b·(y-1) - t), so b^2·(y - 1) ≥ t·(k + b) = b^2·N
    have e : b * (xs.sum - k) = b * (b * (y - 1) - t) := by congr 1; rw [Int.mul_sub, Int.mul_one]; omega
    have key : b * b * N ≤ b * b * (y - 1) := by
      have : k * t ≤ b * (b * (y - 1) - t) := by rw [← e]; exact hs
      rw [hN]; grind
    have hbb : 0 < b * b := Int.mul_pos (by omega) (by omega)
    have := Int.le_of_mul_le_mul_left key hbb
    omega

end YRado

#print axioms YRado.lower2
