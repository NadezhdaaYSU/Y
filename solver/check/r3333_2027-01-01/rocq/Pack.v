(* Proof data written without clause numbers: step k of the proof gets number (size of the formula) + k. *)
Require Import List PArith Bool.
Require Import Rup.
Import ListNotations.
Definition packed := list (list (list positive * list positive)).
Fixpoint unpack1 (i : positive) (l : list (list positive * list positive)) : list step * positive :=
  match l with [] => ([], i) | (c,h) :: l' => let '(r,j) := unpack1 (Pos.succ i) l' in (Add i c h :: r, j) end.
Fixpoint unpack (i : positive) (p : packed) : list (list step) :=
  match p with [] => [] | l :: p' => let '(r,j) := unpack1 i l in r :: unpack j p' end.
Definition check_packed (f : list clause) (p : packed) : bool :=
  check f (unpack (Pos.of_succ_nat (length f)) p).
Lemma check_packed_sound f p : check_packed f p = true -> unsat f.
Proof. apply check_sound. Qed.
