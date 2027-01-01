(* From the words to an isomorphism with a template. *)
Require Import List Bool PArith NArith Arith Lia Permutation.
Require Import Rup Cnf Case Words Host Small Tmpl.
Require U_w455 U_w545 U_w554 U_w555 U_c4_0f U_c4_0t U_c4_1f U_c4_1t U_c4_2f U_c4_2t.
Import ListNotations.
Local Open Scope N_scope.

(* all edge colours of root :: S0 ++ S1 ++ S2, by index *)
Definition struct (sh : shape) (w : list N) : list ((N * N) * N) :=
  let '(k0,k1,k2) := sh in
  let ref o k i := map (fun '(a,b) => ((o + a, o + b), refcol (lo_of i) (hi_of i) k a b)) (pairs (range k)) in
  map (fun j => ((0, 1 + j), 0)) (range k0) ++ map (fun j => ((0, 1 + k0 + j), 1)) (range k1) ++
  map (fun j => ((0, 1 + k0 + k1 + j), 2)) (range k2) ++
  ref 1 k0 0 ++ ref (1 + k0) k1 1 ++ ref (1 + k0 + k1) k2 2 ++
  map (fun '((u,v),c) => ((1 + u, 1 + v), c)) (combine (cross_idx sh) w).
Fixpoint index_of (x : N) (l : list N) : N :=
  match l with [] => 0 | y :: l' => if x =? y then 0 else N.succ (index_of x l') end.
Definition src_ok (n : N) (sh : shape) (s : list N * (bool * list N)) : bool :=
  let '(w,(t,ps)) := s in
  Nat.eqb (length ps) (N.to_nat n) &&
  forallb (fun x => (index_of x ps <? n) && (nthN ps (index_of x ps) =? x)) (range n) &&
  forallb (fun '((i,j),c) => (tcol t (nthN ps i) (nthN ps j) =? c) && (tcol t (nthN ps j) (nthN ps i) =? c)) (struct sh w) &&
  forallb (fun '(i,j) => existsb (fun '((u,v),_) => (u =? i) && (v =? j)) (struct sh w)) (pairs (range n)).
Lemma src455 : forallb (src_ok 15 (4,5,5)) (words_src (4,5,5)) = true. Proof. vm_compute. reflexivity. Qed.
Lemma src545 : forallb (src_ok 15 (5,4,5)) (words_src (5,4,5)) = true. Proof. vm_compute. reflexivity. Qed.
Lemma src554 : forallb (src_ok 15 (5,5,4)) (words_src (5,5,4)) = true. Proof. vm_compute. reflexivity. Qed.
Lemma src555 : forallb (src_ok 16 (5,5,5)) (words_src (5,5,5)) = true. Proof. vm_compute. reflexivity. Qed.

Definition template (col : coloring) (P : list nat) (t : bool) (n : N) : Prop :=
  len P = n /\ forall x y, x < n -> y < n -> x <> y -> wcol col P x y = tcol t x y.

Section Iso.
Variable col : coloring.
Hypothesis H : host col.
Variable r : nat.
Variables S0 S1 S2 : list nat.
Let vs := S0 ++ S1 ++ S2.
Hypothesis V : vlist (r :: vs).
Hypothesis N3 : no3col col (r :: vs).
Variables k0 k1 k2 : N.
Hypothesis L0 : len S0 = k0.
Hypothesis L1 : len S1 = k1.
Hypothesis L2 : len S2 = k2.
Let sh : shape := (k0,k1,k2).
Hypothesis A0 : forall x, In x S0 -> col r x = 0.
Hypothesis A1 : forall x, In x S1 -> col r x = 1.
Hypothesis A2 : forall x, In x S2 -> col r x = 2.
Hypothesis R0 : forall i j, i < j -> j < k0 -> wcol col S0 i j = refcol (lo_of 0) (hi_of 0) k0 i j.
Hypothesis R1 : forall i j, i < j -> j < k1 -> wcol col S1 i j = refcol (lo_of 1) (hi_of 1) k1 i j.
Hypothesis R2 : forall i j, i < j -> j < k2 -> wcol col S2 i j = refcol (lo_of 2) (hi_of 2) k2 i j.
Lemma at_cons x l i : at_ (x :: l) (1 + i) = at_ l i.
Proof. unfold at_. replace (N.to_nat (1 + i)) with (S (N.to_nat i)) by lia. reflexivity. Qed.
Lemma struct_true i j c : In ((i,j),c) (struct sh (the_word col S0 S1 S2 k0 k1 k2)) -> wcol col (r :: vs) i j = c.
Proof.
  unfold struct, sh. rewrite !in_app_iff, !in_map_iff.
  intros [I|[I|[I|[I|[I|[I|I]]]]]].
  - destruct I as (x & E & I). assert (i = 0 /\ j = 1 + x /\ c = 0) as (-> & -> & ->) by (repeat split; congruence).
    apply in_range in I. unfold wcol. rewrite at_cons.
    unfold vs. rewrite (at0 S0 S1 S2 k0 k1 k2) by assumption. apply A0. apply at_in. lia.
  - destruct I as (x & E & I). assert (i = 0 /\ j = 1 + k0 + x /\ c = 1) as (-> & -> & ->) by (repeat split; congruence).
    apply in_range in I. unfold wcol. rewrite <- N.add_assoc, at_cons.
    unfold vs. rewrite (at1 S0 S1 S2 k0 k1 k2) by assumption. apply A1. apply at_in. lia.
  - destruct I as (x & E & I). assert (i = 0 /\ j = 1 + k0 + k1 + x /\ c = 2) as (-> & -> & ->) by (repeat split; congruence).
    apply in_range in I. unfold wcol. replace (1 + k0 + k1 + x) with (1 + (k0 + k1 + x)) by lia. rewrite at_cons.
    unfold vs. rewrite at2 by assumption. apply A2. apply at_in. lia.
  - destruct I as ([a b] & E & I).
    assert (i = 1 + a /\ j = 1 + b /\ c = refcol (lo_of 0) (hi_of 0) k0 a b) as (-> & -> & ->) by (repeat split; congruence).
    apply in_pairs in I. unfold wcol. rewrite !at_cons.
    unfold vs. rewrite !(at0 S0 S1 S2 k0 k1 k2) by (try assumption; lia). apply R0; lia.
  - destruct I as ([a b] & E & I).
    assert (i = 1 + k0 + a /\ j = 1 + k0 + b /\ c = refcol (lo_of 1) (hi_of 1) k1 a b) as (-> & -> & ->) by (repeat split; congruence).
    apply in_pairs in I. unfold wcol. rewrite <- !N.add_assoc, !at_cons.
    unfold vs. rewrite !(at1 S0 S1 S2 k0 k1 k2) by (try assumption; lia). apply R1; lia.
  - destruct I as ([a b] & E & I).
    assert (i = 1 + k0 + k1 + a /\ j = 1 + k0 + k1 + b /\ c = refcol (lo_of 2) (hi_of 2) k2 a b) as (-> & -> & ->) by (repeat split; congruence).
    apply in_pairs in I. unfold wcol. replace (1 + k0 + k1 + a) with (1 + (k0 + k1 + a)) by lia.
    replace (1 + k0 + k1 + b) with (1 + (k0 + k1 + b)) by lia. rewrite !at_cons.
    unfold vs. rewrite !at2 by assumption. apply R2; lia.
  - destruct I as ([[u v] c'] & E & I).
    assert (i = 1 + u /\ j = 1 + v /\ c = c') as (-> & -> & ->) by (repeat split; congruence).
    unfold wcol. rewrite !at_cons.
    unfold the_word in I. fold sh vs in I. revert I. generalize (cross_idx sh). intros idx I.
    induction idx as [|[a b] idx IH]; [destruct I|]. cbn in I. destruct I as [I|I]; [|auto].
    assert (a = u /\ b = v /\ wcol col vs a b = c') as (-> & -> & <-) by (repeat split; congruence). reflexivity.
Qed.
Variable n : N.
Hypothesis Sz : 1 + size_of sh = n.
Theorem iso_from_word : In (the_word col S0 S1 S2 k0 k1 k2) (words sh) -> forallb (src_ok n sh) (words_src sh) = true ->
  exists t P, Permutation (r :: vs) P /\ template col P t n.
Proof.
  intros I C. unfold words in I. apply in_map_iff in I as ([w [t ps]] & E & I). cbn in E. subst w.
  rewrite forallb_forall in C. apply C in I. clear C. unfold src_ok in I.
  apply andb_true_iff in I as [I C4]. apply andb_true_iff in I as [I C3]. apply andb_true_iff in I as [C1 C2].
  apply Nat.eqb_eq in C1. rewrite forallb_forall in C2, C3, C4.
  assert (Lv : len (r :: vs) = n).
  { cbn [length]. pose proof (vs_len S0 S1 S2 k0 k1 k2 L0 L1 L2) as Q. fold vs sh in Q. lia. }
  set (P := map (fun x => at_ (r :: vs) (index_of x ps)) (range n)).
  assert (LP : len P = n) by (unfold P; rewrite map_length, range_length; lia).
  assert (IX : forall x, x < n -> index_of x ps < n /\ nthN ps (index_of x ps) = x).
  { intros x Hx. apply in_range in Hx. apply C2 in Hx. apply andb_true_iff in Hx as [X1 X2].
    apply N.ltb_lt in X1. now apply N.eqb_eq in X2. }
  assert (AP : forall x, x < n -> at_ P x = at_ (r :: vs) (index_of x ps)).
  { intros x Hx. unfold P. unfold at_ at 1. rewrite (nth_indep _ 0%nat (at_ (r :: vs) (index_of 0 ps))) by (rewrite map_length, range_length; lia).
    rewrite (map_nth (fun x => at_ (r :: vs) (index_of x ps))). unfold range. rewrite nth_range_from by lia. do 2 f_equal. lia. }
  exists t, P. split; [|split; [exact LP|]].
  - apply Permutation_sym, NoDup_Permutation_bis.
    + unfold P. apply NoDup_nth with (d := 0%nat). intros a b Ha Hb E.
      fold P in Ha, Hb, E. assert (EA : at_ P (N.of_nat a) = at_ P (N.of_nat b)) by (unfold at_; rewrite !Nat2N.id; exact E).
      rewrite !AP in EA by lia. apply at_inj in EA; [|apply V|rewrite Lv; apply IX; lia|rewrite Lv; apply IX; lia].
      destruct (IX (N.of_nat a) ltac:(lia)) as [_ X1]. destruct (IX (N.of_nat b) ltac:(lia)) as [_ X2]. rewrite EA in X1. lia.
    + lia.
    + intros v Hv. unfold P in Hv. apply in_map_iff in Hv as (x & <- & Hx). apply in_range in Hx. apply at_in. rewrite Lv. now apply IX.
  - assert (Pair : forall i j, i < j -> j < n -> wcol col (r :: vs) i j = tcol t (nthN ps i) (nthN ps j) /\ wcol col (r :: vs) i j = tcol t (nthN ps j) (nthN ps i)).
    { intros i j Hi Hj. specialize (C4 (i,j)). rewrite in_pairs in C4. specialize (C4 (conj Hi Hj)). cbv beta iota in C4.
      apply existsb_exists in C4 as ([[u v] c] & I & E). apply andb_true_iff in E as [E1 E2]. apply N.eqb_eq in E1, E2. subst u v.
      rewrite (struct_true i j c I). apply C3 in I. apply andb_true_iff in I as [I1 I2]. apply N.eqb_eq in I1, I2. auto. }
    intros x y Hx Hy D. unfold wcol. rewrite !AP by assumption.
    destruct (IX x Hx) as [X1 X2]. destruct (IX y Hy) as [Y1 Y2].
    destruct (N.lt_trichotomy (index_of x ps) (index_of y ps)) as [G|[G|G]].
    + destruct (Pair _ _ G Y1) as [E _]. rewrite X2, Y2 in E. exact E.
    + exfalso. apply D. rewrite <- X2, <- Y2. now rewrite G.
    + destruct (Pair _ _ G X1) as [_ E]. rewrite X2, Y2 in E. rewrite (h_sym _ H). exact E.
Qed.
End Iso.
