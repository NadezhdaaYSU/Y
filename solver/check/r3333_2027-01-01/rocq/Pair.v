(* The whole argument above the case lists: every vertex has the same two critical colours. *)
Require Import List Bool PArith NArith Arith Lia Permutation.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps Cover F1data Edata Cover2 Apply Local Ticket GkAll Deg Upper.
Import ListNotations.
Local Open Scope N_scope.

Definition crit (col : coloring) (v : nat) (c : N) : Prop := 15 <= deg col v c.
Lemma to123_v i j k : distinct3 i j k -> to123 i j k i = 1 /\ to123 i j k j = 2 /\ to123 i j k k = 3 /\ (forall l, l < 4 -> l <> i -> l <> j -> l <> k -> to123 i j k l = 0).
Proof.
  intros (A & B & C & D & E & F). unfold to123. rewrite !N.eqb_refl.
  assert (D' : j <> i) by auto. assert (E' : k <> i) by auto. assert (F' : k <> j) by auto. apply N.eqb_neq in D', E', F'. rewrite D', E', F'.
  repeat split. intros l _ X Y Z. apply N.eqb_neq in X, Y, Z. now rewrite X, Y, Z.
Qed.
Lemma nb_perm col p v c : host col -> perm4 p = true -> c < 4 -> nb (cperm p col) v (p c) = nb col v c.
Proof. intros H P C. now apply (deg_perm p col v c H P C). Qed.

Section Gen.
Variable col : coloring.
Hypothesis H : host col.
Hypothesis FO : F1_out.
Hypothesis EO : E_out.
Lemma f1_gen r p i j k : (r < 60)%nat -> (p < 60)%nat -> r <> p -> distinct3 i j k -> col r p = k -> 15 <= deg col p k -> 15 <= deg col r i -> 16 <= deg col r j -> False.
Proof.
  intros Hr Hp D Ds C Dp Di Dj. pose proof (to123_perm _ _ _ Ds) as P. destruct (to123_v _ _ _ Ds) as (Vi & Vj & Vk & _). pose proof Ds as (Li & Lj & Lk & _).
  apply (f1_fixed (cperm (to123 i j k) col) (host_perm _ _ P H) r p Hr Hp D); auto.
  - unfold cperm. now rewrite C. - rewrite <- Vk, (proj1 (deg_perm _ col p k H P Lk)). exact Dp.
  - pose proof (proj1 (deg_perm _ col r i H P Li)) as X. rewrite Vi in X. now rewrite X.
  - pose proof (proj1 (deg_perm _ col r j H P Lj)) as X. rewrite Vj in X. now rewrite X.
Qed.
Definition cls (r p : nat) (k l : N) : N := len (cl col r (rem r (nb col p k)) l).
Lemma e_gen r p l i j k : (r < 60)%nat -> (p < 60)%nat -> r <> p -> distinct3 i j k -> l < 4 -> l <> i -> l <> j -> l <> k -> col r p = k ->
  15 <= deg col p k -> deg col r i = 15 -> deg col r j = 15 -> 14 <= deg col r l -> 14 <= deg col r k ->
  (cls r p k l = 4 \/ (16 <= deg col p k /\ 15 <= deg col r l)) -> False.
Proof.
  intros Hr Hp D Ds Ll N1 N2 N3 C Dp Di Dj Dl Dk Q. pose proof (to123_perm _ _ _ Ds) as P. destruct (to123_v _ _ _ Ds) as (Vi & Vj & Vk & V0). specialize (V0 l Ll N1 N2 N3).
  pose proof Ds as (Li & Lj & Lk & _). set (pi := to123 i j k) in *.
  assert (Ek : nb (cperm pi col) p 3 = nb col p k) by (rewrite <- Vk; now apply nb_perm).
  assert (Dk' : deg (cperm pi col) p 3 = deg col p k) by (unfold deg; now rewrite Ek).
  assert (C' : cperm pi col r p = 3) by (unfold cperm; now rewrite C).
  assert (Ei : deg (cperm pi col) r 1 = deg col r i) by (rewrite <- Vi; now apply deg_perm).
  assert (Ej : deg (cperm pi col) r 2 = deg col r j) by (rewrite <- Vj; now apply deg_perm).
  assert (El : deg (cperm pi col) r 0 = deg col r l) by (rewrite <- V0; now apply deg_perm).
  assert (E3 : deg (cperm pi col) r 3 = deg col r k) by (rewrite <- Vk; now apply deg_perm).
  apply (e_fixed (cperm pi col) (host_perm _ _ P H) r p Hr Hp D C' EO).
  - now rewrite Dk'.
  - rewrite Ei. exact Di. - rewrite Ej. exact Dj. - rewrite El. exact Dl. - rewrite E3. exact Dk.
  - destruct Q as [Q|[Q1 Q2]]; [left|right].
    + unfold T. rewrite Ek. unfold cls in Q. rewrite <- Q. do 2 f_equal. unfold cl. apply filter_ext. intros x. unfold cperm.
      apply perm4_spec in P as [_ P]. destruct (N.eqb_spec (col r x) l) as [->|X]; [rewrite V0; apply N.eqb_refl|].
      apply N.eqb_neq. intros Y. rewrite <- V0 in Y. apply P in Y; auto. apply (h_rng _ H).
    + split; [|rewrite El; exact Q2].
      pose proof (T_len _ (host_perm _ _ P H) r p Hr D C') as Lt. rewrite Dk' in Lt. pose proof (deg_le16 col p k H Hp Lk). lia.
Qed.
(* sizes of the three classes at r inside a neighbourhood containing r *)
Lemma cls_sizes r p l i j k : (r < 60)%nat -> (p < 60)%nat -> r <> p -> distinct3 i j k -> l < 4 -> l <> i -> l <> j -> l <> k -> col r p = k ->
  cls r p k l <= 5 /\ cls r p k i <= 5 /\ cls r p k j <= 5 /\ cls r p k l + cls r p k i + cls r p k j + 1 = deg col p k.
Proof.
  intros Hr Hp D Ds Ll N1 N2 N3 C. pose proof (to123_perm _ _ _ Ds) as P. destruct (to123_v _ _ _ Ds) as (Vi & Vj & Vk & V0). specialize (V0 l Ll N1 N2 N3).
  pose proof Ds as (Li & Lj & Lk & _). set (pi := to123 i j k) in *.
  assert (Ek : nb (cperm pi col) p 3 = nb col p k) by (rewrite <- Vk; now apply nb_perm).
  assert (Dk' : deg (cperm pi col) p 3 = deg col p k) by (unfold deg; now rewrite Ek).
  assert (C' : cperm pi col r p = 3) by (unfold cperm; now rewrite C). pose proof (host_perm _ _ P H) as H'.
  assert (E : forall a, a < 4 -> cls r p k a = len (cl (cperm pi col) r (T (cperm pi col) r p) (pi a))).
  { intros a La. unfold cls, T. rewrite Ek. do 2 f_equal. unfold cl. apply filter_ext. intros x. unfold cperm.
    pose proof P as P'. apply perm4_spec in P' as [_ P']. destruct (N.eqb_spec (col r x) a) as [->|X]; [now rewrite N.eqb_refl|].
    symmetry. apply N.eqb_neq. intros Y. apply P' in Y; auto. apply (h_rng _ H). }
  rewrite !E by assumption. rewrite V0, Vi, Vj. rewrite <- Dk', <- (T_len _ H' r p Hr D C').
  pose proof (T_cl_sum _ H' r p Hr Hp D C'). pose proof (T_cl_len _ H' r p Hr Hp D C' 0 ltac:(lia)). pose proof (T_cl_len _ H' r p Hr Hp D C' 1 ltac:(lia)).
  pose proof (T_cl_len _ H' r p Hr Hp D C' 2 ltac:(lia)). lia.
Qed.
Lemma others k : k < 4 -> exists l i j, distinct3 i j k /\ l < 4 /\ l <> i /\ l <> j /\ l <> k /\ (forall c, c < 4 -> c = l \/ c = i \/ c = j \/ c = k).
Proof.
  intros. assert (D : k = 0 \/ k = 1 \/ k = 2 \/ k = 3) by lia. unfold distinct3.
  destruct D as [->|[->|[-> | ->]]]; [exists 1, 2, 3|exists 0, 2, 3|exists 0, 1, 3|exists 0, 1, 2]; repeat split; try lia; try discriminate; intros; lia.
Qed.
Lemma deg4 v l i j k : (v < 60)%nat -> distinct3 i j k -> l < 4 -> l <> i -> l <> j -> l <> k ->
  deg col v l + deg col v i + deg col v j + deg col v k = 59 /\ deg col v l <= 16 /\ deg col v i <= 16 /\ deg col v j <= 16 /\ deg col v k <= 16.
Proof.
  intros Hv (A & B & C & D & E & F) G N1 N2 N3. repeat split; try (apply deg_le16; auto; fail). rewrite <- (deg_sum col v H Hv).
  assert (Dl : l = 0 \/ l = 1 \/ l = 2 \/ l = 3) by lia. assert (Di : i = 0 \/ i = 1 \/ i = 2 \/ i = 3) by lia.
  assert (Dj : j = 0 \/ j = 1 \/ j = 2 \/ j = 3) by lia. assert (Dk : k = 0 \/ k = 1 \/ k = 2 \/ k = 3) by lia.
  destruct Dl as [->|[->|[-> | ->]]]; destruct Di as [->|[->|[-> | ->]]]; try (now destruct N1); destruct Dj as [->|[->|[-> | ->]]]; try (now destruct N2); try (now destruct D);
    destruct Dk as [->|[->|[-> | ->]]]; try (now destruct N3); try (now destruct E); try (now destruct F); lia.
Qed.
Lemma d3_swap i j k : distinct3 i j k -> distinct3 j i k. Proof. unfold distinct3. intuition. Qed.
Theorem no_entrance r p : (r < 60)%nat -> (p < 60)%nat -> r <> p -> crit col p (col r p) -> crit col r (col r p).
Proof.
  intros Hr Hp D Cp. unfold crit in *. set (k := col r p) in *. assert (Lk : k < 4) by apply (h_rng _ H).
  destruct (N.le_gt_cases 15 (deg col r k)) as [G|G]; [exact G|exfalso].
  destruct (others k Lk) as (l & i & j & Ds & Ll & N1 & N2 & N3 & _). pose proof Ds as (Li & Lj & _ & Dij & Dik & Djk).
  destruct (deg4 r l i j k Hr Ds Ll N1 N2 N3) as (Su & M1 & M2 & M3 & M4).
  assert (F : forall a b, a < 4 -> b < 4 -> a <> b -> a <> k -> b <> k -> 15 <= deg col r a -> 16 <= deg col r b -> False).
  { intros a b La Lb X1 X2 X3 Ga Gb. apply (f1_gen r p a b k Hr Hp D); auto. unfold distinct3. repeat split; auto. }
  assert (All : deg col r l = 15 /\ deg col r i = 15 /\ deg col r j = 15 /\ deg col r k = 14).
  { destruct (N.le_gt_cases 16 (deg col r l)) as [X|X].
    - exfalso. destruct (N.le_gt_cases 15 (deg col r i)); [apply (F i l); lia|apply (F j l); lia].
    - destruct (N.le_gt_cases 16 (deg col r i)) as [Y|Y].
      + exfalso. destruct (N.le_gt_cases 15 (deg col r l)); [apply (F l i); lia|apply (F j i); lia].
      + destruct (N.le_gt_cases 16 (deg col r j)) as [Z|Z]; [exfalso|lia].
        destruct (N.le_gt_cases 15 (deg col r l)); [apply (F l j); lia|apply (F i j); lia]. }
  destruct All as (A1 & A2 & A3 & A4).
  destruct (cls_sizes r p l i j k Hr Hp D Ds Ll N1 N2 N3 eq_refl) as (S1 & S2 & S3 & S4).
  destruct (N.le_gt_cases 16 (deg col p k)) as [Q|Q].
  - apply (e_gen r p l i j k); auto; lia.
  - assert (W : cls r p k l = 4 \/ cls r p k i = 4 \/ cls r p k j = 4) by lia. destruct W as [W|[W|W]].
    + apply (e_gen r p l i j k); auto; lia.
    + apply (e_gen r p i l j k); auto; try lia. unfold distinct3. repeat split; auto.
    + apply (e_gen r p j i l k); auto; try lia. unfold distinct3. repeat split; auto.
Qed.
Theorem recip r p : (r < 60)%nat -> (p < 60)%nat -> r <> p -> (crit col p (col r p) <-> crit col r (col r p)).
Proof.
  intros Hr Hp D. split; [now apply no_entrance|]. intros C. rewrite (h_sym _ H) in *. apply no_entrance; auto.
Qed.
End Gen.
