(* Degrees in a good colouring of K60, and the two families of excluded marked patterns stated with degrees. *)
Require Import List Bool PArith NArith Arith Lia Permutation.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps Cover F1data Edata Cover2 Apply Local Ticket GkAll.
Import ListNotations.
Local Open Scope N_scope.

(* the 60 vertices, sealed so that filters over them are never unfolded by conversion *)
Definition V60x : { l : list nat | l = seq 0 60 }. Proof. exists (seq 0 60). reflexivity. Qed.
Definition V60 : list nat := proj1_sig V60x.
Lemma V60_eq : V60 = seq 0 60. Proof. exact (proj2_sig V60x). Qed.
Definition nb (col : coloring) (v : nat) (c : N) : list nat := filter (fun x => negb (Nat.eqb x v) && (col v x =? c)) V60.
Definition deg (col : coloring) (v : nat) (c : N) : N := len (nb col v c).
Lemma nb_in col v c x : In x (nb col v c) <-> (x < 60)%nat /\ x <> v /\ col v x = c.
Proof. unfold nb. rewrite V60_eq, filter_In, in_seq, andb_true_iff, negb_true_iff, Nat.eqb_neq, N.eqb_eq. split; intros; intuition lia. Qed.
Lemma nb_vlist col v c : vlist (nb col v c).
Proof. split; [apply NoDup_filter; rewrite V60_eq; apply seq_NoDup|]. apply Forall_forall. intros x I. now apply nb_in in I. Qed.
Lemma nb_nbrs col v c : nbrs col v c (nb col v c).
Proof. split; [apply nb_vlist|]. intros x I. apply nb_in in I as (A & B & C). auto. Qed.
Lemma len4 (f : nat -> N) l : (forall x, In x l -> f x < 4) ->
  len (filter (fun x => f x =? 0) l) + len (filter (fun x => f x =? 1) l) + len (filter (fun x => f x =? 2) l) + len (filter (fun x => f x =? 3) l) = len l.
Proof.
  induction l as [|x l IH]; intros B; [reflexivity|]. cbn [filter length]. specialize (IH (fun y I => B y (or_intror I))).
  pose proof (B x (or_introl eq_refl)) as Bx. assert (D : f x = 0 \/ f x = 1 \/ f x = 2 \/ f x = 3) by lia.
  destruct D as [->|[->|[-> | ->]]]; cbn [N.eqb Pos.eqb length]; lia.
Qed.
Lemma filter_and {A} (f g : A -> bool) l : filter (fun x => f x && g x) l = filter g (filter f l).
Proof. induction l as [|x l IH]; [reflexivity|]. cbn. destruct (f x); cbn; [destruct (g x); now rewrite IH|exact IH]. Qed.
Theorem deg_sum col v : host col -> (v < 60)%nat -> deg col v 0 + deg col v 1 + deg col v 2 + deg col v 3 = 59.
Proof.
  intros H Hv. unfold deg, nb. rewrite V60_eq, !filter_and.
  rewrite (len4 (col v)) by (intros; apply (h_rng _ H)). do 60 (destruct v as [|v]; [reflexivity|]). lia.
Qed.
Lemma no3_le16 col L : host col -> vlist L -> no3col col L -> len L <= 16.
Proof.
  intros H V N3. destruct L as [|r L]; [cbn; lia|]. cbn [length].
  pose proof (Permutation_length (cl_perm col H r L V N3)) as Q. rewrite !app_length in Q.
  pose proof (cl_len col H r L V N3 0 ltac:(lia)). pose proof (cl_len col H r L V N3 1 ltac:(lia)). pose proof (cl_len col H r L V N3 2 ltac:(lia)). lia.
Qed.
(* transpositions with colour 3, and the permutation sending three given colours to 1, 2, 3 *)
Definition tr3 (c : N) : N -> N := fun x => if x =? c then 3 else if x =? 3 then c else x.
Definition to123 (i j k : N) : N -> N := fun x => if x =? i then 1 else if x =? j then 2 else if x =? k then 3 else 0.
Lemma tr3_perm c : c < 4 -> perm4 (tr3 c) = true.
Proof. intros. assert (D : c = 0 \/ c = 1 \/ c = 2 \/ c = 3) by lia. destruct D as [->|[->|[-> | ->]]]; reflexivity. Qed.
Definition distinct3 (i j k : N) : Prop := i < 4 /\ j < 4 /\ k < 4 /\ i <> j /\ i <> k /\ j <> k.
Lemma to123_perm i j k : distinct3 i j k -> perm4 (to123 i j k) = true.
Proof.
  intros (A & B & C & D & E & F). assert (Di : i = 0 \/ i = 1 \/ i = 2 \/ i = 3) by lia. assert (Dj : j = 0 \/ j = 1 \/ j = 2 \/ j = 3) by lia.
  assert (Dk : k = 0 \/ k = 1 \/ k = 2 \/ k = 3) by lia.
  destruct Di as [->|[->|[-> | ->]]]; destruct Dj as [->|[->|[-> | ->]]]; try (now destruct D); destruct Dk as [->|[->|[-> | ->]]]; try (now destruct E); try (now destruct F); reflexivity.
Qed.
Lemma deg_perm p col v c : host col -> perm4 p = true -> c < 4 -> deg (cperm p col) v (p c) = deg col v c /\ nb (cperm p col) v (p c) = nb col v c.
Proof.
  intros H P C. assert (E : nb (cperm p col) v (p c) = nb col v c).
  { unfold nb. apply filter_ext. intros x. f_equal. unfold cperm. apply perm4_spec in P as [_ P]. destruct (N.eqb_spec (col v x) c) as [->|D]; [apply N.eqb_refl|].
    apply N.eqb_neq. intros X. apply D. apply P; auto. apply (h_rng _ H). }
  split; [|exact E]. unfold deg. now rewrite E.
Qed.
Theorem free_le16 col c L : host col -> c < 4 -> vlist L -> (forall x y, In x L -> In y L -> x <> y -> col x y <> c) -> len L <= 16.
Proof.
  intros H C V F. apply (no3_le16 (cperm (tr3 c) col)); auto using host_perm, tr3_perm.
  intros x y Ix Iy D. unfold cperm, tr3. pose proof (F x y Ix Iy D). pose proof (h_rng _ H x y). destruct (N.eqb_spec (col x y) c); [contradiction|].
  destruct (N.eqb_spec (col x y) 3); lia.
Qed.
Theorem deg_le16 col v c : host col -> (v < 60)%nat -> c < 4 -> deg col v c <= 16.
Proof. intros H Hv C. apply (free_le16 col c _ H C (nb_vlist col v c)). apply (nbrs_free col v c _ H Hv (nb_nbrs col v c)). Qed.

(* ---- building a marked pattern from two adjacent vertices ---- *)
Definition rem (d : nat) (l : list nat) : list nat := filter (fun x => negb (Nat.eqb x d)) l.
Lemma rem_in d l x : In x (rem d l) <-> In x l /\ x <> d.
Proof. unfold rem. rewrite filter_In, negb_true_iff, Nat.eqb_neq. reflexivity. Qed.
Lemma rem_vlist d l : vlist l -> vlist (rem d l).
Proof. intros [A B]. split; [now apply NoDup_filter|]. rewrite Forall_forall in *. intros x I. apply rem_in in I. now apply B. Qed.
Lemma rem_cons d x l : rem d (x :: l) = if Nat.eqb x d then rem d l else x :: rem d l.
Proof. unfold rem. cbn. now destruct (Nat.eqb x d). Qed.
Lemma rem_out d l : ~ In d l -> rem d l = l.
Proof.
  induction l as [|x l IH]; intros I; [reflexivity|]. rewrite rem_cons. destruct (Nat.eqb_spec x d) as [->|D]; [exfalso; apply I; now left|].
  now rewrite IH by (intros J; apply I; now right).
Qed.
Lemma rem_len d l : NoDup l -> In d l -> len (rem d l) + 1 = len l.
Proof.
  induction l as [|x l IH]; intros N I; [destruct I|]. inversion N as [|? ? N1 N2]; subst. rewrite rem_cons. destruct (Nat.eqb_spec x d) as [->|D].
  - rewrite rem_out by assumption. cbn [length]. lia.
  - destruct I as [I|I]; [contradiction|]. cbn [length]. specialize (IH N2 I). lia.
Qed.
Lemma rem_filter d (f : nat -> bool) l : rem d (filter f l) = filter f (rem d l).
Proof. unfold rem. rewrite <- !filter_and. apply filter_ext. intros. apply andb_comm. Qed.
Section Build.
Variable col : coloring.
Hypothesis H : host col.
Variables r p : nat.
Hypothesis Hr : (r < 60)%nat.
Hypothesis Hp : (p < 60)%nat.
Hypothesis D : r <> p.
Hypothesis C : col r p = 3.
Definition T := rem r (nb col p 3).
Definition Zof := filter (fun z => negb (Nat.eqb z p) && negb (col p z =? 3)) (nb col r 0 ++ nb col r 3).
Lemma T_in x : In x T <-> (x < 60)%nat /\ x <> p /\ x <> r /\ col p x = 3.
Proof. unfold T. rewrite rem_in, nb_in. tauto. Qed.
Lemma T_len : len T + 1 = deg col p 3.
Proof. unfold T, deg. apply rem_len; [apply nb_vlist|]. apply nb_in. rewrite (h_sym _ H). auto. Qed.
Lemma T_vlist : vlist (r :: T).
Proof.
  assert (VT : vlist T) by exact (rem_vlist r (nb col p 3) (nb_vlist col p 3)). destruct VT as [A B].
  split; [constructor; [|exact A]|constructor; [exact Hr|exact B]]. intros I. apply T_in in I. tauto.
Qed.
Lemma T_no3 : no3col col (r :: T).
Proof.
  assert (Q : forall x, In x (r :: T) -> In x (nb col p 3)).
  { intros x [<-|I]; apply nb_in; [rewrite (h_sym _ H); auto|]. apply T_in in I. tauto. }
  intros x y Ix Iy. apply (nbrs_free col p 3 (nb col p 3) H Hp (nb_nbrs col p 3) x y (Q x Ix) (Q y Iy)).
Qed.
Lemma Z_in z : In z Zof <-> (z < 60)%nat /\ z <> r /\ z <> p /\ col p z <> 3 /\ (col r z = 0 \/ col r z = 3).
Proof.
  unfold Zof. rewrite filter_In, in_app_iff, !nb_in, andb_true_iff, !negb_true_iff, Nat.eqb_neq, N.eqb_neq. tauto.
Qed.
Lemma nb_disj a b x : In x (nb col r a) -> In x (nb col r b) -> a = b.
Proof. rewrite !nb_in. intuition congruence. Qed.
Theorem build d y1 y2 : len (rem d T) = 14 -> (y1 = d \/ ~ In y1 T) -> (In d (nb col r 1) -> y1 = d) ->
  (y2 = d \/ ~ In y2 T) -> (In d (nb col r 2) -> y2 = d) ->
  marked col r p (rem d T) (rem y1 (nb col r 1)) (rem y2 (nb col r 2)) Zof.
Proof.
  intros L A1 A2 A3 A4. pose proof T_vlist as [V1 V2]. inversion V1; subst. inversion V2; subst.
  constructor; auto.
  - apply rem_vlist. now split.
  - rewrite rem_in. tauto.
  - rewrite rem_in. intros [I _]. now apply T_in in I.
  - intros x I. apply rem_in in I as [I _]. now apply T_in in I.
  - split; [apply rem_vlist, nb_vlist|]. intros x I. apply rem_in in I as [I _]. apply nb_in in I. intuition.
  - split; [apply rem_vlist, nb_vlist|]. intros x I. apply rem_in in I as [I _]. apply nb_in in I. intuition.
  - intros x I E. apply rem_in in I as [I X]. apply rem_in. pose proof I as I'. apply T_in in I. split; [apply nb_in; tauto|].
    destruct A1 as [->|A1]; [exact X|]. intros ->. contradiction.
  - intros x I E. apply rem_in in I as [I X]. apply rem_in. pose proof I as I'. apply T_in in I. split; [apply nb_in; tauto|].
    destruct A3 as [->|A3]; [exact X|]. intros ->. contradiction.
  - intros x I E. apply rem_in in I as [I X]. apply rem_in. split; [apply T_in; pose proof I as I'; apply nb_in in I; intuition; subst; congruence|].
    intros ->. apply X. symmetry. now apply A2.
  - intros x I E. apply rem_in in I as [I X]. apply rem_in. split; [apply T_in; pose proof I as I'; apply nb_in in I; intuition; subst; congruence|].
    intros ->. apply X. symmetry. now apply A4.
  - split.
    + unfold Zof. apply NoDup_filter. pose proof (nb_vlist col r 0) as [X1 _]. pose proof (nb_vlist col r 3) as [X2 _].
      assert (Dj : forall x, In x (nb col r 0) -> In x (nb col r 3) -> False) by (intros x I J; discriminate (nb_disj _ _ _ I J)).
      revert X1 Dj. generalize (nb col r 0). induction l as [|x l IH]; intros X1 Dj; [exact X2|]. inversion X1; subst. cbn. constructor.
      * rewrite in_app_iff. intros [I|I]; [contradiction|]. apply (Dj x); [now left|exact I].
      * apply IH; auto. intros z I J. apply (Dj z); [now right|exact J].
    + apply Forall_forall. intros z I. apply Z_in in I. tauto.
  - rewrite Z_in. tauto.
  - rewrite Z_in. tauto.
  - intros z I. apply Z_in in I. tauto.
  - intros z I. apply Z_in in I. tauto.
Qed.
End Build.
Lemma split_len {A} (g : A -> bool) l : len (filter g l) + len (filter (fun x => negb (g x)) l) = len l.
Proof. induction l as [|x l IH]; [reflexivity|]. cbn [filter length]. destruct (g x); cbn [negb length]; lia. Qed.
Lemma same_len (a b : list nat) : NoDup a -> NoDup b -> (forall x, In x a <-> In x b) -> len a = len b.
Proof. intros A B E. now rewrite (Permutation_length (NoDup_Permutation A B E)). Qed.
Lemma filter_all {A} (g : A -> bool) l : (forall x, In x l -> g x = true) -> filter g l = l.
Proof. induction l as [|x l IH]; intros B; [reflexivity|]. cbn. rewrite (B x (or_introl eq_refl)). now rewrite IH by (intros; apply B; now right). Qed.
Lemma filter_none {A} (g : A -> bool) l : (forall x, In x l -> g x = false) -> filter g l = [].
Proof. induction l as [|x l IH]; intros B; [reflexivity|]. cbn. rewrite (B x (or_introl eq_refl)). apply IH. intros; apply B; now right. Qed.
Section Counts.
Variable col : coloring.
Hypothesis H : host col.
Variables r p : nat.
Hypothesis Hr : (r < 60)%nat.
Hypothesis Hp : (p < 60)%nat.
Hypothesis D : r <> p.
Hypothesis C : col r p = 3.
Let g := fun z => negb (Nat.eqb z p) && negb (col p z =? 3).
Lemma count0 : count (fun z => col r z =? 0) (Zof col r p) = len (filter g (nb col r 0)).
Proof.
  unfold count, Zof. fold g. rewrite <- filter_and. rewrite filter_app, app_length.
  rewrite (filter_ext_in _ g (nb col r 0)). 2:{ intros z I. apply nb_in in I as (_ & _ & ->). now rewrite andb_true_r. }
  rewrite (filter_none _ (nb col r 3)). 2:{ intros z I. apply nb_in in I as (_ & _ & ->). now rewrite andb_false_r. }
  cbn [length]. lia.
Qed.
Lemma count3 : count (fun z => col r z =? 3) (Zof col r p) = len (filter g (nb col r 3)).
Proof.
  unfold count, Zof. fold g. rewrite <- filter_and. rewrite filter_app, app_length.
  rewrite (filter_ext_in _ g (nb col r 3)). 2:{ intros z I. apply nb_in in I as (_ & _ & ->). now rewrite andb_true_r. }
  rewrite (filter_none _ (nb col r 0)). 2:{ intros z I. apply nb_in in I as (_ & _ & ->). now rewrite andb_false_r. }
  cbn [length]. lia.
Qed.
Lemma lenZ : len (Zof col r p) = count (fun z => col r z =? 0) (Zof col r p) + count (fun z => col r z =? 3) (Zof col r p).
Proof. rewrite count0, count3. unfold Zof. fold g. rewrite filter_app, app_length. lia. Qed.
Theorem count0_eq : count (fun z => col r z =? 0) (Zof col r p) + len (cl col r (T col r p) 0) = deg col r 0.
Proof.
  rewrite count0. unfold deg. rewrite <- (split_len g (nb col r 0)). f_equal.
  apply same_len.
  - unfold cl. apply NoDup_filter. pose proof (T_vlist col r p Hr) as [X _]. now inversion X.
  - apply NoDup_filter. apply nb_vlist.
  - intros x. rewrite cl_in', filter_In, T_in, nb_in. unfold g. rewrite negb_true_iff, andb_false_iff, !negb_false_iff, Nat.eqb_eq, N.eqb_eq.
    split; [intros ((A1 & A2 & A3 & A4) & A5); repeat split; auto|]. intros ((A1 & A2 & A3) & [->|A4]); [rewrite C in A3; discriminate|].
    repeat split; auto. intros ->. rewrite C in A3. discriminate.
Qed.
Theorem count3_eq : count (fun z => col r z =? 3) (Zof col r p) + 1 = deg col r 3.
Proof.
  rewrite count3. unfold deg. rewrite <- (split_len g (nb col r 3)). f_equal.
  change 1 with (len [p]). apply same_len.
  - constructor; [intros []|constructor].
  - apply NoDup_filter. apply nb_vlist.
  - intros x. rewrite filter_In, nb_in. unfold g. rewrite negb_true_iff, andb_false_iff, !negb_false_iff, Nat.eqb_eq, N.eqb_eq. cbn [In].
    split; [intros [<-|[]]; auto 6|]. intros ((A1 & A2 & A3) & [->|A4]); [auto|].
    destruct (Nat.eq_dec x p) as [->|N]; [auto|]. exfalso. apply (h_good _ H r p x); auto. split; congruence.
Qed.
Lemma T_cl_len i : i < 3 -> len (cl col r (T col r p) i) <= 5.
Proof. intros Hi. pose proof (cl_len col H r _ (T_vlist col r p Hr) (T_no3 col H r p Hr Hp D C) i Hi). lia. Qed.
Lemma T_cl_sum : len (T col r p) = len (cl col r (T col r p) 0) + len (cl col r (T col r p) 1) + len (cl col r (T col r p) 2).
Proof. pose proof (Permutation_length (cl_perm col H r _ (T_vlist col r p Hr) (T_no3 col H r p Hr Hp D C))) as Q. rewrite !app_length in Q. lia. Qed.
End Counts.

Definition f1_tier (c : case) : N * N * N := (11 - ck c, 10, 5).
Definition e_tier (c : case) : N * N * N := (10, 13, 0).
Lemma pick_one (l : list nat) : 0 < len l -> exists d, In d l.
Proof. destruct l as [|x l]; [cbn; lia|]. intros _. exists x. now left. Qed.
Lemma cl_rem d col r L i : cl col r (rem d L) i = rem d (cl col r L i).
Proof. unfold cl. symmetry. apply rem_filter. Qed.
Lemma sixty_out L : vlist L -> ~ In 60%nat L.
Proof. intros [_ F] I. rewrite Forall_forall in F. specialize (F _ I). lia. Qed.
