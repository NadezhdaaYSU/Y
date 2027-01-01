(* R(3,3,3,3) <= 60, from the accepted proofs of 4,132 + 7,344 + 104 formulas. *)
Require Import List Bool PArith NArith Arith Lia Permutation.
Require Import Rup Cnf Fast Case Words Host Strong Bal BalCase BalWorld Cover2 Upper Main.
Import ListNotations.
Local Open Scope N_scope.

(* the proof files of the 104 balanced formulas are accepted *)
Definition balanced_checked : Prop := forall c, In c bcases -> exists ids ps, check16 (bformula c) ids ps = true.
Theorem no_world : balanced_checked -> forall col r p, ~ world col r p.
Proof. intros B col r p W. destruct (world_sat col r p W) as (c & I & s & S). destruct (B c I) as (ids & ps & C). exact (check16_sound _ _ _ C s S). Qed.
Theorem r3333_le_60 : all_checked -> balanced_checked -> forall f, ~ good60 f.
Proof. intros A B. exact (ramsey_3333_le_60 A (no_world B)). Qed.
(* the same in the usual form: every colouring of the edges of K_60 with four colours has a triangle of one colour *)
Theorem every_colouring_has_a_triangle : all_checked -> balanced_checked ->
  forall f : nat -> nat -> N, (forall u v, (u < 60)%nat -> (v < 60)%nat -> u <> v -> f u v = f v u /\ f u v < 4) ->
  exists u v w, (u < v)%nat /\ (v < w)%nat /\ (w < 60)%nat /\ f u v = f u w /\ f u w = f v w.
Proof.
  intros A B f S.
  set (T := filter (fun '(u,v,w) => (f u v =? f u w) && (f u w =? f v w)) (flat_map (fun w => flat_map (fun v => map (fun u => (u,v,w)) (seq 0 v)) (seq 0 w)) (seq 0 60))).
  assert (Q : forall u v w, In (u,v,w) T <-> (u < v)%nat /\ (v < w)%nat /\ (w < 60)%nat /\ f u v = f u w /\ f u w = f v w).
  { intros u v w. unfold T. rewrite filter_In, andb_true_iff, !N.eqb_eq, in_flat_map. split.
    - intros [(w' & I1 & I2) E]. apply in_flat_map in I2 as (v' & I2 & I3). apply in_map_iff in I3 as (u' & X & I3). injection X as -> -> ->. apply in_seq in I1, I2, I3. repeat split; try lia; tauto.
    - intros (L1 & L2 & L3 & E1 & E2). split; [|auto]. exists w. split; [apply in_seq; lia|]. apply in_flat_map. exists v. split; [apply in_seq; lia|]. apply in_map_iff. exists u. split; [reflexivity|apply in_seq; lia]. }
  destruct T as [|[[u v] w] T'] eqn:ET; [|exists u, v, w; apply Q; now left].
  exfalso. apply (r3333_le_60 A B f). split; [exact S|].
  assert (K : forall u v w, (u < 60)%nat -> (v < 60)%nat -> (w < 60)%nat -> (u < v)%nat -> (v < w)%nat -> f u v = f u w -> f u w = f v w -> False) by (intros u v w Hu Hv Hw L1 L2 E1 E2; apply (Q u v w); repeat split; auto).
  intros u v w Hu Hv Hw D1 D2 D3 [E1 E2].
  destruct (S u v Hu Hv D1) as [S1 _], (S u w Hu Hw D2) as [S2 _], (S v w Hv Hw D3) as [S3 _].
  destruct (Nat.lt_ge_cases u v), (Nat.lt_ge_cases v w), (Nat.lt_ge_cases u w); try lia;
  [apply (K u v w)|apply (K u w v)|apply (K w u v)|apply (K v u w)|apply (K v w u)|apply (K w v u)]; auto; try lia; congruence.
Qed.
Lemma balanced_count : length bcases = 104%nat. Proof. vm_compute. reflexivity. Qed.
Print Assumptions every_colouring_has_a_triangle.
