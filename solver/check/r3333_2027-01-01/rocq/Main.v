(* The final statements. *)
Require Import List Bool PArith NArith Arith Lia Permutation.
Require Import Rup Cnf Fast Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps Cover F1data Edata Cover2 Apply Local Ticket GkAll Deg Upper Pair Pair2 Pair3 Strong.
Import ListNotations.
Local Open Scope N_scope.

(* what one accepted proof file establishes: the checker accepts it for the small or for the 59-vertex formula of the case *)
Definition case_checked (c : case) (t : N * N * N) : Prop :=
  let '(a,b,e) := t in
  (exists ids ps, check16 (formula_of c Core) ids ps = true) \/ (exists ids ps, check16 (formula_of c (Big a b e)) ids ps = true).
Lemma case_checked_out c a b e : case_checked c (a,b,e) -> excluded c a b e.
Proof. intros [(ids & ps & C)|(ids & ps & C)]; [left|right]; exact (check16_sound _ _ _ C). Qed.
Definition all_checked : Prop :=
  (forall c, In c f1_cases -> case_checked c (f1_tier c)) /\ (forall c, In c e_cases -> case_checked c (e_tier c)).
Lemma checked_out : all_checked -> F1_out /\ E_out.
Proof.
  intros [A B]. split; intros c I.
  - pose proof (A c I) as Q. unfold f1_tier in *. now apply case_checked_out.
  - pose proof (B c I) as Q. unfold e_tier in *. now apply case_checked_out.
Qed.

(* a colouring of the edges of K60 with colours 0..3 and no triangle of one colour *)
Definition good60 (f : nat -> nat -> N) : Prop :=
  (forall u v, (u < 60)%nat -> (v < 60)%nat -> u <> v -> f u v = f v u /\ f u v < 4) /\
  (forall u v w, (u < 60)%nat -> (v < 60)%nat -> (w < 60)%nat -> u <> v -> u <> w -> v <> w -> ~ (f u v = f u w /\ f u w = f v w)).
Lemma good_host f : good60 f -> exists col, host col.
Proof.
  intros [S G]. exists (fun u v => if (u <? 60)%nat && (v <? 60)%nat && negb (Nat.eqb u v) then f u v else 0).
  constructor.
  - intros u v. destruct (Nat.ltb_spec u 60), (Nat.ltb_spec v 60), (Nat.eqb_spec u v), (Nat.eqb_spec v u); cbn; try reflexivity; try congruence. now apply S.
  - intros u v. destruct (Nat.ltb_spec u 60), (Nat.ltb_spec v 60), (Nat.eqb_spec u v); cbn; try reflexivity. now apply S.
  - intros u v w Hu Hv Hw A B C. apply Nat.ltb_lt in Hu as Hu', Hv as Hv', Hw as Hw'. apply Nat.eqb_neq in A as A', B as B', C as C'. rewrite Hu', Hv', Hw', A', B', C'. cbn. now apply G.
Qed.

(* Main reduction: if every listed case is excluded, a good colouring of K60 forces the balanced pattern *)
Theorem reduction : all_checked -> forall f, good60 f -> exists col r p, world col r p.
Proof.
  intros A f G. apply checked_out in A as [FO EO]. apply good_host in G as [col H].
  destruct (reduce_to_balanced FO EO col H) as [col' B]. exact (strong_pair col' B).
Qed.
Theorem ramsey_3333_le_60 : all_checked -> (forall col r p, ~ world col r p) -> forall f, ~ good60 f.
Proof. intros A B f G. destruct (reduction A f G) as (col & r & p & W). exact (B col r p W). Qed.
Lemma counts : length f1_cases = 4132%nat /\ length e_cases = 7344%nat.
Proof. vm_compute. split; reflexivity. Qed.
Print Assumptions ramsey_3333_le_60.
