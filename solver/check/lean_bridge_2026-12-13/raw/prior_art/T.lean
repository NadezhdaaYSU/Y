import Std.Tactic.BVDecide
open Std.Sat Std.Tactic.BVDecide.LRAT

-- (x1 ∨ x2) ∧ (x1 ∨ ¬x2) ∧ (¬x1 ∨ x2) ∧ (¬x1 ∨ ¬x2)
def cnf : CNF Nat := ⟨#[
  CNF.Clause.ofLiterals [(1, true), (2, true)],
  CNF.Clause.ofLiterals [(1, true), (2, false)],
  CNF.Clause.ofLiterals [(1, false), (2, true)],
  CNF.Clause.ofLiterals [(1, false), (2, false)]]⟩

-- LRAT: 5: (x1) from 1 2 ; 6: () from 5 3 4
def proof : Array IntAction := #[
  .addRup 5 #[1] #[1, 2],
  .addEmpty 6 #[5, 3, 4]]

theorem t : cnf.Unsat := check_sound proof cnf (by decide +kernel)
#print axioms t
