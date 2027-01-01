(* Classification: every good colouring of K15 or K16 without colour 3 is one of the two templates. *)
Require Import List Bool PArith NArith Arith Lia Permutation.
Require Import Rup Cnf Case Words Host Small.
Require U_w455 U_w545 U_w554 U_w555 U_c4_0f U_c4_0t U_c4_1f U_c4_1t U_c4_2f U_c4_2t.
Import ListNotations.
Local Open Scope N_scope.

Notation len l := (N.of_nat (length l)).
Lemma at_app1 A B i : i < len A -> at_ (A ++ B) i = at_ A i.
Proof. intros. unfold at_. apply app_nth1. lia. Qed.
Lemma at_app2 A B i : at_ (A ++ B) (len A + i) = at_ B i.
Proof. unfold at_. rewrite app_nth2 by lia. f_equal. lia. Qed.
Lemma vlist_app A B : vlist (A ++ B) -> vlist A /\ vlist B /\ (forall x, In x A -> In x B -> False).
Proof.
  intros [H1 H2]. apply Forall_app in H2 as [F1 F2]. repeat split; auto.
  - now apply NoDup_app_remove_r in H1. - now apply NoDup_app_remove_l in H1.
  - intros x Ha Hb. induction A as [|a A IH]; [destruct Ha|]. cbn in H1. inversion H1; subst.
    destruct Ha as [->|Ha]; [match goal with X : ~ In _ _ |- _ => apply X end; apply in_or_app; now right|]. inversion F1; subst. auto.
Qed.
Lemma vlist_perm A B : Permutation A B -> vlist A -> vlist B.
Proof. intros P [H1 H2]. split; [now apply (Permutation_NoDup P)|now apply (Permutation_Forall P)]. Qed.

Definition ref_ok (col : coloring) (S : list nat) (k lo hi : N) : Prop :=
  len S = k /\ forall i j, i < j -> j < k -> wcol col S i j = refcol lo hi k i j.
Definition no3col (col : coloring) (L : list nat) : Prop := forall x y, In x L -> In y L -> x <> y -> col x y <> 3.

Lemma refcol_lt lo hi k i j : lo < 4 -> hi < 4 -> refcol lo hi k i j < 4.
Proof. intros. unfold refcol. now destruct (adj k i j). Qed.
Lemma lo_lt i : lo_of i < 4. Proof. unfold lo_of. destruct (i =? 0); lia. Qed.
Lemma hi_lt i : hi_of i < 4. Proof. unfold hi_of. destruct (i =? 2); lia. Qed.

Section Three.
Variable col : coloring.
Hypothesis H : host col.
Variables S0 S1 S2 : list nat.
Let vs := S0 ++ S1 ++ S2.
Hypothesis V : vlist vs.
Hypothesis N3 : no3col col vs.
Variables k0 k1 k2 : N.
Hypothesis L0 : len S0 = k0.
Hypothesis L1 : len S1 = k1.
Hypothesis L2 : len S2 = k2.
Let sh : shape := (k0,k1,k2).
Lemma vs_len : len vs = size_of sh.
Proof. unfold vs, sh, size_of. rewrite !app_length. lia. Qed.
Lemma at0 i : i < k0 -> at_ vs i = at_ S0 i.
Proof. intros. apply at_app1. lia. Qed.
Lemma at1 i : i < k1 -> at_ vs (k0 + i) = at_ S1 i.
Proof. intros. unfold vs. rewrite <- L0, at_app2. apply at_app1. lia. Qed.
Lemma at2 i : at_ vs (k0 + k1 + i) = at_ S2 i.
Proof. unfold vs. rewrite <- L0, <- L1, <- N.add_assoc, at_app2, at_app2. reflexivity. Qed.

Lemma cross_range u v : In (u,v) (cross_idx sh) -> u < v /\ v < size_of sh.
Proof.
  unfold cross_idx, sup_idx, sh, size_of. intros I. apply in_app_or in I as [I|I]; [|apply in_app_or in I as [I|I]];
    apply in_prod_iff in I as [A B];
    repeat match goal with X : In _ (map _ _) |- _ => apply in_map_iff in X as (? & <- & X) end;
    repeat match goal with X : In _ (range _) |- _ => apply in_range in X end; lia.
Qed.
Lemma cross_no3 : Forall (fact_in col vs) (no3 (cross_idx sh)).
Proof.
  apply Forall_forall. intros f I. unfold no3 in I. apply in_map_iff in I as ([u v] & <- & I).
  apply cross_range in I. rewrite <- vs_len in I. unfold fact_in. cbn [fu fv fc fb]. repeat split; try lia.
  apply N.eqb_neq. unfold wcol. apply N3; try (apply at_in; lia).
  intros E. apply at_inj in E; try apply V; lia.
Qed.
(* facts about one support at offset o *)
Lemma part_facts (S : list nat) o k (pat : N -> N -> N) :
  (forall i, i < k -> at_ vs (o + i) = at_ S i) -> o + k <= len vs ->
  (forall i j, pat i j < 4) -> (forall i j, i < j -> j < k -> wcol col S i j = pat i j) ->
  Forall (fact_in col vs) (map (fun '(i,j) => F (o + i) (o + j) (pat i j) true) (pairs (range k))).
Proof.
  intros A B P C. apply Forall_forall. intros f I. apply in_map_iff in I as ([i j] & <- & I). apply in_pairs in I.
  unfold fact_in. cbn [fu fv fc fb]. repeat split; try lia; [apply P|].
  apply N.eqb_eq. unfold wcol. rewrite !A by lia. apply C; lia.
Qed.

Definition the_word : list N := map (fun '(u,v) => wcol col vs u v) (cross_idx sh).

Lemma block_sat idx : (forall u v, In (u,v) idx -> u < v /\ v < len vs) -> forall w,
  length w = length idx -> forallb (fun k => k <? 4) w = true -> w <> map (fun '(u,v) => wcol col vs u v) idx ->
  csat (sigma (wcol col vs)) (map (fun '((u,v),k) => neg_lit u v k) (combine idx w)).
Proof.
  induction idx as [|[u v] idx IH]; intros R [|k w] E K D; try discriminate E; [now elim D|].
  cbn [map combine]. cbn in K. apply andb_true_iff in K as [K1 K2]. apply N.ltb_lt in K1.
  unfold csat. cbn [existsb]. destruct (R u v (or_introl eq_refl)).
  rewrite (neg_lit_val col H vs V) by lia.
  destruct (N.eqb_spec (wcol col vs u v) k) as [X|X]; [|reflexivity]. cbn [negb orb].
  apply IH; auto. - intros; apply R; now right. - intros ->. apply D. cbn. now rewrite X.
Qed.

Hypothesis R0 : forall i j, i < j -> j < k0 -> wcol col S0 i j = refcol (lo_of 0) (hi_of 0) k0 i j.
Hypothesis R1 : forall i j, i < j -> j < k1 -> wcol col S1 i j = refcol (lo_of 1) (hi_of 1) k1 i j.
Hypothesis R2 : forall i j, i < j -> j < k2 -> wcol col S2 i j = refcol (lo_of 2) (hi_of 2) k2 i j.
Lemma facts_ok : Forall (fact_in col vs) (word_facts sh).
Proof.
  pose proof vs_len as Q. unfold sh, size_of in Q. unfold word_facts, sh, ref_facts. rewrite !Forall_app. split; [|split; [|split]].
  - apply (part_facts S0 0 k0 (refcol (lo_of 0) (hi_of 0) k0)); try lia; auto.
    + intros; rewrite N.add_0_l; now apply at0. + intros; apply refcol_lt; [apply lo_lt|apply hi_lt].
  - apply (part_facts S1 k0 k1 (refcol (lo_of 1) (hi_of 1) k1)); try lia; auto.
    + intros; now apply at1. + intros; apply refcol_lt; [apply lo_lt|apply hi_lt].
  - apply (part_facts S2 (k0+k1) k2 (refcol (lo_of 2) (hi_of 2) k2)); try lia; auto.
    + intros; now apply at2. + intros; apply refcol_lt; [apply lo_lt|apply hi_lt].
  - apply cross_no3.
Qed.
Definition words_fine : bool :=
  forallb (fun w => Nat.eqb (length w) (length (cross_idx sh)) && forallb (fun k => k <? 4) w) (words sh).
Theorem word_known : unsat (word_formula sh) -> words_fine = true -> In the_word (words sh).
Proof.
  intros U W. destruct (in_dec (list_eq_dec N.eq_dec) the_word (words sh)) as [I|I]; [exact I|exfalso].
  unfold word_formula in U. rewrite <- vs_len in U.
  apply (pattern_refuted col H vs V _ _ U facts_ok).
  intros c Hc. apply in_map_iff in Hc as (w & <- & Hw).
  unfold words_fine in W. rewrite forallb_forall in W. specialize (W _ Hw). apply andb_true_iff in W as [W1 W2].
  apply Nat.eqb_eq in W1. unfold block. apply block_sat; auto.
  - intros u v Huv. rewrite vs_len. now apply cross_range.
  - intros ->. now apply I.
Qed.
End Three.

Lemma fine455 : words_fine 4 5 5 = true. Proof. vm_compute. reflexivity. Qed.
Lemma fine545 : words_fine 5 4 5 = true. Proof. vm_compute. reflexivity. Qed.
Lemma fine554 : words_fine 5 5 4 = true. Proof. vm_compute. reflexivity. Qed.
Lemma fine555 : words_fine 5 5 5 = true. Proof. vm_compute. reflexivity. Qed.
