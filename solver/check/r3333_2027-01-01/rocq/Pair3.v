(* No vertex has three critical colours, so the whole colouring is balanced on one pair. *)
Require Import List Bool PArith NArith Arith Lia Permutation.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps Cover F1data Edata Cover2 Apply Local Ticket GkAll Deg Upper Pair Pair2.
Import ListNotations.
Local Open Scope N_scope.

Lemma pal_inj' i a b : pal i a = pal i b -> a = b.
Proof. unfold pal. destruct (N.ltb_spec a i), (N.ltb_spec b i); lia. Qed.
Section World.
Variable col : coloring.
Hypothesis H : host col.
Hypothesis FO : F1_out.
Hypothesis EO : E_out.
Lemma triple15 v i j k : (v < 60)%nat -> distinct3 i j k -> crit col v i -> crit col v j -> crit col v k -> deg col v j = 15.
Proof.
  intros Hv Ds Ci Cj Ck. pose proof Ds as (Li & Lj & Lk & _). pose proof (deg_le16 col v j H Hv Lj). unfold crit in *.
  destruct (N.eq_dec (deg col v j) 15) as [E|E]; [exact E|exfalso].
  destruct (pick_one (nb col v k)) as [p Ip]; [unfold deg in Ck; lia|]. apply nb_in in Ip as (P1 & P2 & P3).
  apply (f1_gen col H FO v p i j k Hv P1 (not_eq_sym P2) Ds P3); [|exact Ci|lia].
  pose proof (recip col H FO EO v p Hv P1 (not_eq_sym P2)) as R. rewrite P3 in R. unfold crit in R. tauto.
Qed.
Lemma d3_rot i j k : distinct3 i j k -> distinct3 j k i /\ distinct3 k i j.
Proof. unfold distinct3. intuition. Qed.
Lemma four_vertex p k l : (p < 60)%nat -> k < 4 -> l < 4 -> l <> k -> deg col p k = 15 -> exists s, (s < 60)%nat /\ s <> p /\ col s p = k /\ cls col s p k l = 4.
Proof.
  intros Hp Hk Hl D E.
  destruct (place col k (nb col p k) 15 H Hk (nb_vlist col p k) (nbrs_free col p k _ H Hp (nb_nbrs col p k)) E (or_introl eq_refl)) as (t & P & PP & [LP CP]).
  destruct (pal_onto k l Hk Hl D) as (j & Hj & Ej). destruct (four t j Hj) as (x & Hx & Dx).
  assert (VP : vlist P) by (apply (vlist_perm _ _ PP), nb_vlist).
  assert (Is : In (at_ P x) (nb col p k)) by (apply (Permutation_in _ (Permutation_sym PP)), at_in; lia).
  exists (at_ P x). apply nb_in in Is as (S1 & S2 & S3). split; [exact S1|]. split; [exact S2|]. split; [now rewrite (h_sym _ H)|].
  unfold cls, cl, rem. rewrite <- filter_and. rewrite (perm_filter_len _ _ _ PP).
  assert (Z : forall f, len (filter f P) = len (filter (fun y => f (at_ P y)) (range 15))).
  { intros f. rewrite <- LP. rewrite <- (filter_map_len (at_ P) f (range (len P))). now rewrite map_at_range. }
  rewrite Z, <- Dx. unfold deg_at.
  rewrite (filter_ext_in _ (fun y => negb (y =? x) && (tcol t x y =? j)) (range 15)); [reflexivity|]. intros y Iy. apply in_range in Iy.
  destruct (N.eqb_spec y x) as [->|N].
  - now rewrite Nat.eqb_refl.
  - destruct (Nat.eqb_spec (at_ P y) (at_ P x)) as [X|_]; [apply at_inj in X; try apply VP; lia|]. cbn [negb andb].
    pose proof (CP x y Hx Iy (not_eq_sym N)) as W. unfold wcol in W. rewrite W, <- Ej. destruct (N.eqb_spec (tcol t x y) j) as [->|M]; [apply N.eqb_refl|].
    apply N.eqb_neq. intros X. now apply pal_inj' in X.
Qed.
Theorem no_triple v i j k : (v < 60)%nat -> distinct3 i j k -> crit col v i -> crit col v j -> crit col v k -> False.
Proof.
  intros Hv Ds Ci Cj Ck. pose proof (d3_rot _ _ _ Ds) as [D1 D2]. pose proof Ds as (Li & Lj & Lk & Nij & Nik & Njk).
  destruct (others i Li) as (a & b & c & _).
  assert (F : forall u, (u < 60)%nat -> deg col u i = 15 /\ deg col u j = 15 /\ deg col u k = 15).
  { intros u Hu. pose proof (all_same col H FO EO u v Hu Hv) as S. pose proof (S i Li). pose proof (S j Lj). pose proof (S k Lk).
    split; [|split]; [apply (triple15 u k i j)|apply (triple15 u i j k)|apply (triple15 u j k i)]; tauto. }
  assert (Q : exists l, l < 4 /\ l <> i /\ l <> j /\ l <> k).
  { exists (6 - i - j - k). repeat split; lia. }
  destruct Q as (l & Ll & N1 & N2 & N3). destruct (F v Hv) as (_ & _ & Dk).
  destruct (four_vertex v k l Hv Lk Ll N3 Dk) as (s & S1 & S2 & S3 & S4). destruct (F s S1) as (E1 & E2 & E3).
  destruct (deg4 col H s l i j k S1 Ds Ll N1 N2 N3) as (Su & _).
  apply (e_gen col H EO s v l i j k S1 Hv S2 Ds Ll N1 N2 N3 S3); try lia.
Qed.
Theorem common_pair : exists a b, a < 4 /\ b < 4 /\ a <> b /\ forall v, (v < 60)%nat -> 15 <= deg col v a /\ 15 <= deg col v b /\
  forall c, c < 4 -> c <> a -> c <> b -> deg col v c <= 14.
Proof.
  destruct (two_crit col H 0 ltac:(lia) 4) as (a & La & _ & Ca). destruct (two_crit col H 0 ltac:(lia) a) as (b & Lb & Nb & Cb).
  exists a, b. repeat split; auto.
  - apply (all_same col H FO EO v 0%nat H0 ltac:(lia) a La). exact Ca.
  - apply (all_same col H FO EO v 0%nat H0 ltac:(lia) b Lb). exact Cb.
  - intros c Lc N1 N2. destruct (N.le_gt_cases 15 (deg col v c)) as [G|G]; [exfalso|lia].
    apply (no_triple v a b c H0); auto; [unfold distinct3; repeat split; auto| |].
    + apply (all_same col H FO EO v 0%nat H0 ltac:(lia) a La). exact Ca. + apply (all_same col H FO EO v 0%nat H0 ltac:(lia) b Lb). exact Cb.
Qed.
End World.

Record balanced (col : coloring) : Prop := { bl_host : host col; bl_0 : forall v, (v < 60)%nat -> 15 <= deg col v 0; bl_1 : forall v, (v < 60)%nat -> 15 <= deg col v 1;
  bl_2 : forall v, (v < 60)%nat -> deg col v 2 <= 14; bl_3 : forall v, (v < 60)%nat -> deg col v 3 <= 14 }.
Theorem reduce_to_balanced : F1_out -> E_out -> forall col, host col -> exists col', balanced col'.
Proof.
  intros FO EO col H. destruct (common_pair col H FO EO) as (a & b & La & Lb & N & Q). destruct (others a La) as (b' & c & d & Ds & Lb' & M1 & M2 & M3 & Al).
  assert (R : exists x y, distinct3 b x y /\ x <> a /\ y <> a).
  { pose proof Ds as (? & ? & ? & ? & ? & ?). unfold distinct3. destruct (Al b Lb) as [->|[->|[->|E]]]; [exists c, d|exists b', d|exists b', c|congruence]; repeat split; auto. }
  destruct R as (x & y & D3 & Nx & Ny). pose proof (to123_perm _ _ _ D3) as P. destruct (to123_v _ _ _ D3) as (V1 & V2 & V3 & V0). pose proof D3 as (_ & Lx & Ly & Bx & By & _).
  specialize (V0 a La N (not_eq_sym Nx) (not_eq_sym Ny)).
  exists (cperm (to123 b x y) col). constructor; [now apply host_perm| | | |]; intros v Hv; destruct (Q v Hv) as (Q1 & Q2 & Q3).
  - pose proof (proj1 (deg_perm _ col v a H P La)) as X. rewrite V0 in X. now rewrite X. - pose proof (proj1 (deg_perm _ col v b H P Lb)) as X. rewrite V1 in X. now rewrite X.
  - pose proof (proj1 (deg_perm _ col v x H P Lx)) as X. rewrite V2 in X. rewrite X. apply Q3; auto.
  - pose proof (proj1 (deg_perm _ col v y H P Ly)) as X. rewrite V3 in X. rewrite X. apply Q3; auto.
Qed.
