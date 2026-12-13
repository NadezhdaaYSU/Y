import Std.Tactic.BVDecide
open Std.Sat Std.Tactic.BVDecide.LRAT Std.Tactic.BVDecide.LRAT.Internal

def cnf : CNF Nat := ⟨#[
  CNF.Clause.ofLiterals [(1, true), (2, true)],
  CNF.Clause.ofLiterals [(1, true), (2, false)],
  CNF.Clause.ofLiterals [(1, false), (2, true)],
  CNF.Clause.ofLiterals [(1, false), (2, false)]]⟩

def proof : Array IntAction := #[
  .addRup 5 #[1] #[1, 2],
  .addEmpty 6 #[5, 3, 4]]

def conv (clause : Array Int) : CNF.Clause Nat :=
  .ofLiterals <| clause.toList.filterMap fun int =>
    if int > 0 then some (int.natAbs - 1, true)
    else if int < 0 then some (int.natAbs - 1, false)
    else none

def goF : Nat → State → List IntAction → Bool
  | 0, _, _ => false
  | _ + 1, _, [] => false
  | n + 1, s, step :: rest =>
    match step with
    | .addEmpty _ rupHints => s.checkEmpty rupHints
    | .addRup _ c rupHints => if s.checkRup (conv c) rupHints then goF n (s.add (conv c)) rest else false
    | .addRat _ c pivot rupHints ratHints =>
      if s.checkRat (conv c) ⟨pivot.1 - 1, pivot.2⟩ rupHints ratHints then goF n (s.add (conv c)) rest else false
    | .del ids => goF n (s.deleteMany ids) rest

example : goF 10 (State.ofCNF cnf) proof.toList = true := by decide +kernel
