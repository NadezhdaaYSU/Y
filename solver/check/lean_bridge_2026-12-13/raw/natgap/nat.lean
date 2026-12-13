import YCert.Interval

set_option autoImplicit false

namespace YProve

theorem trunc : ∀ x ∈ Set.Icc (0 : ℝ) 1, 1 - 2 ≥ 0 := by
  intro x _
  decide

end YProve
