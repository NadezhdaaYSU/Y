(* Homogeneous critical neighbourhoods, and one common pair of critical colours. *)
Require Import List Bool PArith NArith Arith Lia Permutation.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps Cover F1data Edata Cover2 Apply Local Ticket GkAll Deg Upper Pair.
Import ListNotations.
Local Open Scope N_scope.

(* each colour class of each template is connected *)
Definition step (t : bool) (n j : N) (s : list N) : list N :=
  s ++ filter (fun y => existsb (fun x => negb (x =? y) && (tcol t x y =? j)) s) (range n).
Definition reach (t : bool) (n j : N) : list N := nodup N.eq_dec (step t n j (nodup N.eq_dec (step t n j (nodup N.eq_dec (step t n j [0]))))).
Definition conn_ok : bool := forallb (fun t => forallb (fun n => forallb (fun j => forallb (fun x => memN x (reach t n j)) (range n)) [0;1;2]) [15;16]) [false;true].
Lemma conn_all : conn_ok = true. Proof. vm_compute. reflexivity. Qed.
Lemma step_inv t n j (P : N -> Prop) s : (forall x, In x s -> x < n /\ P x) ->
  (forall x y, x < n -> y < n -> x <> y -> tcol t x y = j -> P x -> P y) -> forall x, In x (step t n j s) -> x < n /\ P x.
Proof.
  intros A B x I. unfold step in I. apply in_app_or in I as [I|I]; [auto|]. apply filter_In in I as [I E]. apply in_range in I.
  apply existsb_exists in E as (y & Iy & E). apply andb_true_iff in E as [E1 E2]. apply negb_true_iff, N.eqb_neq in E1. apply N.eqb_eq in E2.
  destruct (A y Iy). split; [exact I|]. now apply (B y x).
Qed.
Lemma reach_inv t n j (P : N -> Prop) : 0 < n -> P 0 -> (forall x y, x < n -> y < n -> x <> y -> tcol t x y = j -> P x -> P y) ->
  forall x, In x (reach t n j) -> P x.
Proof.
  intros N0 P0 B x I. unfold reach in I. apply nodup_In in I.
  assert (Q : x < n /\ P x); [|tauto]. revert x I. apply step_inv; [|exact B]. intros x I. apply nodup_In in I. revert x I. apply step_inv; [|exact B].
  intros x I. apply nodup_In in I. revert x I. apply step_inv; [|exact B]. intros x [<-|[]]. auto.
Qed.
Lemma conn t n j (P : N -> Prop) : n = 15 \/ n = 16 -> j < 3 -> P 0 -> (forall x y, x < n -> y < n -> x <> y -> tcol t x y = j -> P x -> P y) ->
  forall x, x < n -> P x.
Proof.
  intros Hn Hj P0 B x Hx. apply (reach_inv t n j P); auto; [lia|]. pose proof conn_all as C. unfold conn_ok in C.
  rewrite forallb_forall in C. specialize (C t ltac:(destruct t; cbn; auto)). rewrite forallb_forall in C. specialize (C n ltac:(cbn; lia)).
  rewrite forallb_forall in C. specialize (C j ltac:(cbn; lia)). rewrite forallb_forall in C. specialize (C x ltac:(now apply in_range)).
  unfold memN in C. apply existsb_exists in C as (y & I & E). apply N.eqb_eq in E. now subst.
Qed.
(* some vertex of a 15-vertex template has exactly four neighbours of a given colour *)
Definition deg_at (t : bool) (n j x : N) : N := len (filter (fun y => negb (y =? x) && (tcol t x y =? j)) (range n)).
Lemma four_all : forallb (fun t => forallb (fun j => existsb (fun x => deg_at t 15 j x =? 4) (range 15)) [0;1;2]) [false;true] = true.
Proof. vm_compute. reflexivity. Qed.
Lemma four t j : j < 3 -> exists x, x < 15 /\ deg_at t 15 j x = 4.
Proof.
  intros Hj. pose proof four_all as C. rewrite forallb_forall in C. specialize (C t ltac:(destruct t; cbn; auto)). rewrite forallb_forall in C.
  specialize (C j ltac:(cbn; lia)). apply existsb_exists in C as (x & I & E). apply in_range in I. apply N.eqb_eq in E. eauto.
Qed.
Lemma pal_onto i c : i < 4 -> c < 4 -> c <> i -> exists j, j < 3 /\ pal i j = c.
Proof.
  intros Hi Hc D. exists (if c <? i then c else c - 1). unfold pal. destruct (N.ltb_spec c i).
  - split; [lia|]. destruct (N.ltb_spec c i); lia. - split; [lia|]. destruct (N.ltb_spec (c - 1) i); lia.
Qed.
Lemma perm_filter_len {A} (f : A -> bool) l m : Permutation l m -> len (filter f l) = len (filter f m).
Proof. induction 1; cbn; try reflexivity; [destruct (f x); cbn; lia|destruct (f x), (f y); reflexivity|congruence]. Qed.
Lemma filter_map_len {A B} (g : A -> B) (f : B -> bool) l : len (filter f (map g l)) = len (filter (fun x => f (g x)) l).
Proof. induction l as [|x l IH]; [reflexivity|]. cbn [map filter]. destruct (f (g x)); cbn [length]; lia. Qed.

Section World.
Variable col : coloring.
Hypothesis H : host col.
Hypothesis FO : F1_out.
Hypothesis EO : E_out.
Definition same (u v : nat) : Prop := forall c, c < 4 -> (crit col u c <-> crit col v c).
Lemma same_refl u : same u u. Proof. intros c _. tauto. Qed.
Lemma same_sym u v : same u v -> same v u. Proof. intros S c L. symmetry. auto. Qed.
Lemma same_trans u v w : same u v -> same v w -> same u w. Proof. intros A B c L. rewrite (A c L). auto. Qed.
Lemma homog v c x y : (v < 60)%nat -> c < 4 -> crit col v c -> In x (nb col v c) -> In y (nb col v c) -> same x y.
Proof.
  intros Hv Hc Cv Ix Iy d Hd.
  assert (Hn : deg col v c = 15 \/ deg col v c = 16) by (pose proof (deg_le16 col v c H Hv Hc); unfold crit in Cv; lia).
  destruct (N.eq_dec d c) as [->|Dc].
  { apply nb_in in Ix as (X1 & X2 & X3), Iy as (Y1 & Y2 & Y3).
    pose proof (recip col H FO EO v x Hv X1 ltac:(auto)) as Rx. pose proof (recip col H FO EO v y Hv Y1 ltac:(auto)) as Ry. rewrite X3 in Rx. rewrite Y3 in Ry. tauto. }
  destruct (place col c (nb col v c) (deg col v c) H Hc (nb_vlist col v c) (nbrs_free col v c _ H Hv (nb_nbrs col v c)) eq_refl Hn) as (t & P & PP & [LP CP]).
  destruct (pal_onto c d Hc Hd Dc) as (j & Hj & Ej).
  assert (VP : vlist P) by (apply (vlist_perm _ _ PP), nb_vlist).
  assert (All : forall z, z < deg col v c -> (crit col (at_ P z) d <-> crit col (at_ P 0) d)).
  { apply (conn t (deg col v c) j (fun z => crit col (at_ P z) d <-> crit col (at_ P 0) d) Hn Hj); [tauto|].
    intros a b Ha Hb Dab Eab Pa. rewrite <- Pa. pose proof (CP a b Ha Hb Dab) as W. unfold wcol in W. rewrite Eab, Ej in W.
    assert (N1 : at_ P a <> at_ P b) by (intros E; apply at_inj in E; try apply VP; lia).
    pose proof (recip col H FO EO (at_ P a) (at_ P b) (at_lt P a VP ltac:(lia)) (at_lt P b VP ltac:(lia)) N1) as R. rewrite W in R. exact R. }
  assert (Q : forall z, In z (nb col v c) -> crit col z d <-> crit col (at_ P 0) d).
  { intros z I. apply (Permutation_in _ PP) in I. destruct (pos_in_spec z P I) as [Z1 Z2]. rewrite <- Z2. apply All. lia. }
  rewrite (Q x Ix), (Q y Iy). tauto.
Qed.
Lemma two_crit v : (v < 60)%nat -> forall c, exists d, d < 4 /\ d <> c /\ crit col v d.
Proof.
  intros Hv c. unfold crit. pose proof (deg_sum col v H Hv). pose proof (deg_le16 col v 0 H Hv ltac:(lia)). pose proof (deg_le16 col v 1 H Hv ltac:(lia)).
  pose proof (deg_le16 col v 2 H Hv ltac:(lia)). pose proof (deg_le16 col v 3 H Hv ltac:(lia)).
  assert (D : (15 <= deg col v 0 /\ 0 <> c) \/ (15 <= deg col v 1 /\ 1 <> c) \/ (15 <= deg col v 2 /\ 2 <> c) \/ (15 <= deg col v 3 /\ 3 <> c)).
  { destruct (N.le_gt_cases 15 (deg col v 0)), (N.le_gt_cases 15 (deg col v 1)), (N.le_gt_cases 15 (deg col v 2)), (N.le_gt_cases 15 (deg col v 3)); lia. }
  destruct D as [[D1 D2]|[[D1 D2]|[[D1 D2]|[D1 D2]]]]; [exists 0|exists 1|exists 2|exists 3]; repeat split; auto; lia.
Qed.
Lemma crit_nb r c y : (r < 60)%nat -> c < 4 -> crit col r c -> In y (nb col r c) -> same y r.
Proof.
  intros Hr Hc Cr Iy. destruct (two_crit r Hr c) as (d & Hd & Dd & Cd).
  destruct (pick_one (nb col r d)) as [x Ix]; [unfold crit, deg in Cd; lia|]. pose proof Ix as Ix'. apply nb_in in Ix' as (X1 & X2 & X3).
  assert (Cx : crit col x d) by (pose proof (recip col H FO EO r x Hr X1 ltac:(auto)) as R; rewrite X3 in R; tauto).
  assert (Ir : In r (nb col x d)) by (apply nb_in; rewrite (h_sym _ H); auto).
  destruct (others d Hd) as (l & i & j & Ds & Ll & N1 & N2 & N3 & Al).
  destruct (cls_sizes col H r x l i j d Hr X1 ltac:(auto) Ds Ll N1 N2 N3 X3) as (S1 & S2 & S3 & S4).
  assert (Pc : 0 < cls col r x d c). { unfold crit in Cx. destruct (Al c Hc) as [->|[->|[->| ->]]]; lia. }
  destruct (pick_one _ Pc) as [z Iz]. apply cl_in' in Iz as [Iz Ez]. apply rem_in in Iz as [Iz Dz].
  assert (Szr : same z r) by (apply (homog x d); auto).
  apply (same_trans y z r); [|exact Szr]. apply (homog r c); auto. apply nb_in in Iz. apply nb_in. tauto.
Qed.
Definition cnb (v : nat) : list nat := filter (fun x => negb (Nat.eqb x v) && (15 <=? deg col v (col v x))) V60.
Lemma cnb_len v : (v < 60)%nat -> 31 <= len (cnb v).
Proof.
  intros Hv.
  assert (E : len (cnb v) = (if 15 <=? deg col v 0 then deg col v 0 else 0) + (if 15 <=? deg col v 1 then deg col v 1 else 0) +
              (if 15 <=? deg col v 2 then deg col v 2 else 0) + (if 15 <=? deg col v 3 then deg col v 3 else 0)).
  { unfold cnb. rewrite filter_and. rewrite <- (len4 (col v)) by (intros; apply (h_rng _ H)).
    assert (Q : forall c, len (filter (fun x => col v x =? c) (filter (fun x => 15 <=? deg col v (col v x)) (filter (fun x => negb (Nat.eqb x v)) V60))) =
                  if 15 <=? deg col v c then deg col v c else 0).
    { intros c. rewrite <- !filter_and. destruct (15 <=? deg col v c) eqn:G.
      - unfold deg at 2, nb.
        rewrite (filter_ext _ (fun x => negb (Nat.eqb x v) && (col v x =? c))); [reflexivity|]. intros x.
        destruct (N.eqb_spec (col v x) c) as [->|]; [rewrite G; now destruct (Nat.eqb x v)|now destruct (Nat.eqb x v), (15 <=? deg col v (col v x))].
      - rewrite filter_none; [reflexivity|]. intros x _. destruct (N.eqb_spec (col v x) c) as [->|]; [rewrite G; now destruct (Nat.eqb x v)|now destruct (Nat.eqb x v), (15 <=? deg col v (col v x))]. }
    now rewrite !Q. }
  rewrite E. pose proof (deg_sum col v H Hv). pose proof (deg_le16 col v 0 H Hv ltac:(lia)). pose proof (deg_le16 col v 1 H Hv ltac:(lia)).
  pose proof (deg_le16 col v 2 H Hv ltac:(lia)). pose proof (deg_le16 col v 3 H Hv ltac:(lia)).
  destruct (N.leb_spec 15 (deg col v 0)), (N.leb_spec 15 (deg col v 1)), (N.leb_spec 15 (deg col v 2)), (N.leb_spec 15 (deg col v 3)); lia.
Qed.
Lemma cnb_same v x : (v < 60)%nat -> In x (cnb v) -> (x < 60)%nat /\ same x v.
Proof.
  intros Hv I. unfold cnb in I. rewrite V60_eq, filter_In, in_seq, andb_true_iff, negb_true_iff, Nat.eqb_neq, N.leb_le in I. destruct I as (I1 & I2 & I3).
  split; [lia|]. apply (crit_nb v (col v x)); auto; [apply (h_rng _ H)|]. apply nb_in. repeat split; auto. lia.
Qed.
Theorem all_same u v : (u < 60)%nat -> (v < 60)%nat -> same u v.
Proof.
  intros Hu Hv. destruct (existsb (fun x => if in_dec Nat.eq_dec x (cnb v) then true else false) (cnb u)) eqn:E.
  - apply existsb_exists in E as (x & I & E). destruct (in_dec Nat.eq_dec x (cnb v)) as [J|]; [|discriminate].
    apply cnb_same in I as [_ I]; [|exact Hu]. apply cnb_same in J as [_ J]; [|exact Hv]. apply (same_trans u x v); [now apply same_sym|exact J].
  - exfalso. assert (Dj : forall x, In x (cnb u) -> In x (cnb v) -> False).
    { intros x I J. apply not_true_iff_false in E. apply E. apply existsb_exists. exists x. split; [exact I|]. now destruct (in_dec Nat.eq_dec x (cnb v)). }
    assert (V1 : forall w, (w < 60)%nat -> vlist (cnb w)).
    { intros w Hw. split; [unfold cnb; apply NoDup_filter; rewrite V60_eq; apply seq_NoDup|]. apply Forall_forall. intros x I. now apply cnb_same in I. }
    pose proof (vlist_length _ (vlist_app_intro _ _ (V1 u Hu) (V1 v Hv) Dj)) as L. rewrite app_length in L.
    pose proof (cnb_len u Hu). pose proof (cnb_len v Hv). lia.
Qed.
End World.
