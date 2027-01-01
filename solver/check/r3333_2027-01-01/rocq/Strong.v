(* In a balanced colouring some edge of a critical colour joins two vertices of degree 16 in that colour. *)
Require Import List Bool PArith NArith Arith Lia Permutation.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps Cover F1data Edata Cover2 Apply Local Ticket GkAll Deg Upper Pair Pair2 Pair3.
Import ListNotations.
Local Open Scope N_scope.

Definition full (col : coloring) (c : N) : list nat := filter (fun v => deg col v c =? 16) V60.
Lemma full_in col c v : In v (full col c) <-> (v < 60)%nat /\ deg col v c = 16.
Proof. unfold full. rewrite filter_In, V60_eq, in_seq, N.eqb_eq. intuition lia. Qed.
Lemma full_vlist col c : vlist (full col c).
Proof. split; [unfold full; apply NoDup_filter; rewrite V60_eq; apply seq_NoDup|]. apply Forall_forall. intros v I. now apply full_in in I. Qed.
Lemma find_edge col c L : host col -> c < 4 -> vlist L -> 16 < len L -> exists x y, In x L /\ In y L /\ x <> y /\ col x y = c.
Proof.
  intros H C V G. destruct (existsb (fun x => existsb (fun y => negb (Nat.eqb x y) && (col x y =? c)) L) L) eqn:E.
  - apply existsb_exists in E as (x & Ix & E). apply existsb_exists in E as (y & Iy & E). apply andb_true_iff in E as [E1 E2].
    apply negb_true_iff, Nat.eqb_neq in E1. apply N.eqb_eq in E2. eauto 8.
  - exfalso. assert (F : len L <= 16); [|lia]. apply (free_le16 col c L H C V). intros x y Ix Iy D X. apply not_true_iff_false in E. apply E.
    apply existsb_exists. exists x. split; [exact Ix|]. apply existsb_exists. exists y. split; [exact Iy|]. apply andb_true_iff. split; [now apply negb_true_iff, Nat.eqb_neq|now apply N.eqb_eq].
Qed.
(* colours: 3 and 2 are the critical ones from here on, 0 and 1 the low ones *)
Record world (col : coloring) (r p : nat) : Prop := { w_host : host col; w_r : (r < 60)%nat; w_p : (p < 60)%nat; w_rp : r <> p; w_c : col r p = 3;
  w_dr : deg col r 3 = 16; w_dp : deg col p 3 = 16; w_2 : forall v, (v < 60)%nat -> 15 <= deg col v 2; w_3 : forall v, (v < 60)%nat -> 15 <= deg col v 3;
  w_0 : forall v, (v < 60)%nat -> deg col v 0 <= 14; w_1 : forall v, (v < 60)%nat -> deg col v 1 <= 14 }.
Theorem strong_pair col : balanced col -> exists col' r p, world col' r p.
Proof.
  intros [H D0 D1 D2 D3].
  assert (Cov : 60 <= len (full col 0) + len (full col 1)).
  { assert (E : (length V60 <= length (full col 0) + length (full col 1))%nat).
    - rewrite <- app_length. apply NoDup_incl_length; [rewrite V60_eq; apply seq_NoDup|]. intros v I. rewrite V60_eq, in_seq in I. assert (Hv : (v < 60)%nat) by lia.
      apply in_or_app. rewrite !full_in. pose proof (deg_sum col v H Hv). pose proof (deg_le16 col v 0 H Hv ltac:(lia)). pose proof (deg_le16 col v 1 H Hv ltac:(lia)).
      specialize (D2 v Hv). specialize (D3 v Hv). lia.
    - rewrite V60_eq, seq_length in E. lia. }
  assert (R : exists c d, (c = 0 /\ d = 1 \/ c = 1 /\ d = 0) /\ 16 < len (full col c)).
  { destruct (N.le_gt_cases (len (full col 0)) 16); [exists 1, 0|exists 0, 1]; split; auto; lia. }
  destruct R as (c & d & Hcd & G). assert (Lc : c < 4) by lia. assert (Ld : d < 4) by lia.
  destruct (find_edge col c _ H Lc (full_vlist col c) G) as (r & p & Ir & Ip & N & E). apply full_in in Ir as [R1 R2]. apply full_in in Ip as [P1 P2].
  assert (Ds : distinct3 2 d c) by (unfold distinct3; lia). pose proof (to123_perm _ _ _ Ds) as P. destruct (to123_v _ _ _ Ds) as (V1 & V2 & V3 & V0). specialize (V0 3 ltac:(lia) ltac:(lia) ltac:(lia) ltac:(lia)).
  assert (Dg : forall v, deg (cperm (to123 2 d c) col) v 3 = deg col v c /\ deg (cperm (to123 2 d c) col) v 2 = deg col v d /\
      deg (cperm (to123 2 d c) col) v 1 = deg col v 2 /\ deg (cperm (to123 2 d c) col) v 0 = deg col v 3).
  { intros v. repeat split.
    - pose proof (proj1 (deg_perm _ col v c H P Lc)) as X. now rewrite V3 in X. - pose proof (proj1 (deg_perm _ col v d H P Ld)) as X. now rewrite V2 in X.
    - pose proof (proj1 (deg_perm _ col v 2 H P ltac:(lia))) as X. now rewrite V1 in X. - pose proof (proj1 (deg_perm _ col v 3 H P ltac:(lia))) as X. now rewrite V0 in X. }
  exists (cperm (to123 2 d c) col), r, p. constructor; auto; try (intros v Hv; destruct (Dg v) as (G1 & G2 & G3 & G4)).
  - now apply host_perm. - unfold cperm. now rewrite E. - rewrite (proj1 (Dg r)). exact R2. - rewrite (proj1 (Dg p)). exact P2.
  - rewrite G2. destruct Hcd as [[-> ->]|[-> ->]]; auto. - rewrite G1. destruct Hcd as [[-> ->]|[-> ->]]; auto.
  - rewrite G4. auto. - rewrite G3. auto.
Qed.
