(* From the excluded families to a common pair of critical colours. *)
Require Import List Bool PArith NArith Arith Lia Permutation.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps Cover F1data Edata Cover2 Apply Local Ticket GkAll Deg.
Import ListNotations.
Local Open Scope N_scope.

Definition F1_out : Prop := family_out 15 16 f1_groups f1_tier.
Definition E_out : Prop := family_out 15 15 e_groups e_tier.

Section Fixed.
Variable col : coloring.
Hypothesis H : host col.
Variables r p : nat.
Hypothesis Hr : (r < 60)%nat.
Hypothesis Hp : (p < 60)%nat.
Hypothesis D : r <> p.
Hypothesis C : col r p = 3.
Notation TT := (T col r p).
Notation ZZ := (Zof col r p).
Lemma T0_len d : NoDup TT -> len (cl col r (rem d TT) 0) = len (cl col r TT 0) \/ (len (cl col r (rem d TT) 0) + 1 = len (cl col r TT 0) /\ In d (cl col r TT 0)).
Proof.
  intros N. rewrite cl_rem. destruct (in_dec Nat.eq_dec d (cl col r TT 0)) as [I|I]; [right; split; [|exact I]|left; now rewrite rem_out].
  apply rem_len; [|exact I]. unfold cl. now apply NoDup_filter.
Qed.
Lemma TT_nodup : NoDup TT.
Proof. pose proof (T_vlist col r p Hr) as [X _]. now inversion X. Qed.

Theorem f1_fixed : F1_out -> 15 <= deg col p 3 -> 15 <= deg col r 1 -> 16 <= deg col r 2 -> False.
Proof.
  intros FO Dp D1 D2.
  pose proof (T_len col H r p Hr D C) as LT. pose proof (deg_le16 col p 3 H Hp ltac:(lia)). pose proof (deg_le16 col r 1 H Hr ltac:(lia)). pose proof (deg_le16 col r 2 H Hr ltac:(lia)).
  pose proof (deg_le16 col r 3 H Hr ltac:(lia)). pose proof (deg_le16 col r 0 H Hr ltac:(lia)). pose proof (deg_sum col r H Hr) as Su.
  pose proof (T_cl_sum col H r p Hr Hp D C) as Ts. pose proof (T_cl_len col H r p Hr Hp D C 0 ltac:(lia)) as T0. pose proof (T_cl_len col H r p Hr Hp D C 1 ltac:(lia)) as T1.
  pose proof (T_cl_len col H r p Hr Hp D C 2 ltac:(lia)) as T2.
  pose proof (count0_eq col r p Hr Hp D C) as C0. pose proof (count3_eq col H r p Hr Hp D C) as C3. pose proof (lenZ col r p Hr Hp D C) as LZ.
  pose proof TT_nodup as NT.
  assert (N60 : ~ In 60%nat TT) by (apply sixty_out; pose proof (T_vlist col r p Hr) as [V1 V2]; inversion V1; inversion V2; split; auto).
  assert (Step : forall d y1, len (rem d TT) = 14 -> (y1 = d \/ ~ In y1 TT) -> (In d (nb col r 1) -> y1 = d) -> ~ In d (nb col r 2) ->
    len (rem y1 (nb col r 1)) = 15 -> (len TT = 14 \/ len (cl col r TT 0) = 5) -> (deg col r 1 = 15 \/ len TT = 14 \/ len (cl col r (rem d TT) 0) = 5) -> False).
  { intros d y1 X1 X2 X3 X4 X5 X6 X7.
    assert (M : marked col r p (rem d TT) (rem y1 (nb col r 1)) (rem 60%nat (nb col r 2)) ZZ).
    { apply (build col r p Hr Hp D C d y1 60%nat X1 X2 X3); [right; exact N60|intros; contradiction]. }
    assert (L2 : len (rem 60%nat (nb col r 2)) = 16) by (rewrite rem_out by apply sixty_out, nb_vlist; change (deg col r 2 = 16); lia).
    apply (marked_false col r p _ _ _ _ 15 16 f1_groups f1_tier H M X5 L2 (or_introl eq_refl) (or_intror eq_refl) f1_present f1_fine FO).
    intros c Kc. unfold f1_tier. rewrite Kc. destruct (T0_len d NT) as [L0|[L0 Id]].
    - rewrite LZ. lia.
    - apply cl_in' in Id as [Id _]. pose proof (rem_len d TT NT Id). rewrite LZ. destruct X7 as [X7|[X7|X7]]; lia. }
  assert (N60' : forall c, ~ In 60%nat (nb col r c)) by (intros; apply sixty_out, nb_vlist).
  assert (Dc : forall x a b, In x (nb col r a) -> In x (nb col r b) -> a = b) by (intros x a b; rewrite !nb_in; intuition congruence).
  assert (Tn : forall x i, In x (cl col r TT i) -> In x (nb col r i) /\ In x TT).
  { intros x i I. apply cl_in' in I as [I E]. split; [|exact I]. apply T_in in I. apply nb_in. tauto. }
  assert (Lt : len TT = 14 \/ len TT = 15) by lia. assert (L1 : deg col r 1 = 15 \/ deg col r 1 = 16) by lia.
  destruct Lt as [Lt|Lt], L1 as [L1|L1].
  - apply (Step 60%nat 60%nat); auto; rewrite rem_out; auto.
  - (* a vertex of N1(r) outside T *)
    destruct (pick_one (filter (fun x => negb (col p x =? 3)) (nb col r 1))) as [y Iy].
    { pose proof (split_len (fun x => col p x =? 3) (nb col r 1)) as Sp. fold (deg col r 1) in Sp.
      assert (E : len (filter (fun x => col p x =? 3) (nb col r 1)) = len (cl col r TT 1)); [|lia].
      apply same_len; [apply NoDup_filter, nb_vlist|unfold cl; now apply NoDup_filter|]. intros x. rewrite cl_in', filter_In, T_in, nb_in, N.eqb_eq.
      split; [intros ((A1 & A2 & A3) & A4); repeat split; auto; intros ->; rewrite C in A3; discriminate|tauto]. }
    apply filter_In in Iy as [Iy E]. apply negb_true_iff, N.eqb_neq in E.
    apply (Step 60%nat y); auto; [rewrite rem_out; auto|right; rewrite T_in; tauto|intros X; now apply N60' in X|].
    pose proof (rem_len y (nb col r 1) (proj1 (nb_vlist col r 1)) Iy). fold (deg col r 1) in *. lia.
  - destruct (pick_one (cl col r TT 0)) as [d Id]; [lia|]. destruct (Tn d 0 Id) as [I1 I2].
    apply (Step d 60%nat); auto.
    + pose proof (rem_len d TT NT I2). lia. + intros X. discriminate (Dc _ _ _ I1 X). + intros X. discriminate (Dc _ _ _ I1 X). + rewrite rem_out; auto. + right. lia.
  - destruct (pick_one (cl col r TT 1)) as [d Id]; [lia|]. destruct (Tn d 1 Id) as [I1 I2].
    apply (Step d d); auto.
    + pose proof (rem_len d TT NT I2). lia. + intros X. discriminate (Dc _ _ _ I1 X).
    + pose proof (rem_len d (nb col r 1) (proj1 (nb_vlist col r 1)) I1). fold (deg col r 1) in *. lia. + right. lia.
    + right. right. rewrite cl_rem, rem_out; [lia|]. intros X. apply Tn in X as [X _]. discriminate (Dc _ _ _ I1 X).
Qed.

Theorem e_fixed : E_out -> 15 <= deg col p 3 -> deg col r 1 = 15 -> deg col r 2 = 15 -> 14 <= deg col r 0 -> 14 <= deg col r 3 ->
  (len (cl col r TT 0) = 4 \/ (len TT = 15 /\ 15 <= deg col r 0)) -> False.
Proof.
  intros FO Dp D1 D2 D0 D3 Q.
  pose proof (T_len col H r p Hr D C) as LT. pose proof (deg_le16 col p 3 H Hp ltac:(lia)).
  pose proof (T_cl_sum col H r p Hr Hp D C) as Ts. pose proof (T_cl_len col H r p Hr Hp D C 0 ltac:(lia)) as T0. pose proof (T_cl_len col H r p Hr Hp D C 1 ltac:(lia)) as T1.
  pose proof (T_cl_len col H r p Hr Hp D C 2 ltac:(lia)) as T2.
  pose proof (count0_eq col r p Hr Hp D C) as C0. pose proof (count3_eq col H r p Hr Hp D C) as C3. pose proof (lenZ col r p Hr Hp D C) as LZ.
  pose proof TT_nodup as NT.
  assert (N60 : ~ In 60%nat TT) by (apply sixty_out; pose proof (T_vlist col r p Hr) as [V1 V2]; inversion V1; inversion V2; split; auto).
  assert (N60' : forall c, ~ In 60%nat (nb col r c)) by (intros; apply sixty_out, nb_vlist).
  assert (Step : forall d, len (rem d TT) = 14 -> ~ In d (nb col r 1) -> ~ In d (nb col r 2) -> len (cl col r (rem d TT) 0) = 4 -> False).
  { intros d X1 X2 X3 X4.
    assert (M : marked col r p (rem d TT) (rem 60%nat (nb col r 1)) (rem 60%nat (nb col r 2)) ZZ).
    { apply (build col r p Hr Hp D C d 60%nat 60%nat X1); [right; exact N60|intros; contradiction|right; exact N60|intros; contradiction]. }
    assert (L1 : len (rem 60%nat (nb col r 1)) = 15) by (rewrite rem_out by apply sixty_out, nb_vlist; exact D1).
    assert (L2 : len (rem 60%nat (nb col r 2)) = 15) by (rewrite rem_out by apply sixty_out, nb_vlist; exact D2).
    apply (marked_false_sym col r p _ _ _ _ 15 e_groups e_tier H M L1 L2 (or_introl eq_refl) X4 e_present e_fine FO).
    intros c Kc. unfold e_tier. destruct (T0_len d NT) as [L0|[L0 _]]; rewrite LZ; lia. }
  assert (Lt : len TT = 14 \/ len TT = 15) by lia. destruct Lt as [Lt|Lt].
  - apply (Step 60%nat); auto; rewrite rem_out; auto. lia.
  - destruct (pick_one (cl col r TT 0)) as [d Id]; [lia|]. pose proof Id as Id'. apply cl_in' in Id as [I2 E].
    apply (Step d).
    + pose proof (rem_len d TT NT I2). lia. + rewrite nb_in. intuition congruence. + rewrite nb_in. intuition congruence.
    + destruct (T0_len d NT) as [L0|[L0 _]]; [|lia]. exfalso. rewrite cl_rem in L0. assert (NoDup (cl col r TT 0)) by (unfold cl; now apply NoDup_filter).
      pose proof (rem_len d _ H1 Id'). lia.
Qed.
End Fixed.
