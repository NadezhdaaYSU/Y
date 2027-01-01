(* Every balanced colouring satisfies one of the 104 balanced formulas. *)
Require Import List Bool PArith NArith Arith Lia Permutation FMapPositive.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps Cover Cover2 Apply Local Ticket Deg Pair2 Strong Chart Bal BalSat BalEmb BalEmb2 BalGuard BalSound BalPlace BalCase Bdata.
Require U_w555.
Import ListNotations.
Local Open Scope N_scope.

Lemma nodup_range n : NoDup (range n).
Proof. unfold range. generalize 0. induction (N.to_nat n) as [|m IH]; intros z; cbn; constructor; auto. rewrite in_range_from. lia. Qed.
Lemma ref_move col S i a : host col -> len S = 5 -> is_ref col S i -> In a (refauts 5) -> Permutation S (map (at_ S) a) /\ is_ref col (map (at_ S) a) i /\ len a = 5 /\ forall x, In x a -> x < 5.
Proof.
  intros H LS R I. apply refauts_in in I as [Pa Aa]. assert (La : len a = 5) by (apply Permutation_length in Pa; rewrite range_length in Pa; lia).
  assert (Ba : forall x, In x a -> x < 5) by (intros x I; apply in_range; now apply (Permutation_in _ (Permutation_sym Pa))).
  split; [rewrite <- (map_at_range S) at 1; rewrite LS; now apply Permutation_map|]. split; [|auto].
  intros x y Hxy Hy. rewrite map_length in *. rewrite La in *. unfold wcol. rewrite !at_map by lia.
  assert (Hn : nthN a x <> nthN a y).
  { intros E. assert (ND : NoDup a) by (apply (Permutation_NoDup Pa), nodup_range). rewrite NoDup_nth in ND. unfold nthN in E. apply ND in E; lia. }
  assert (Bi : nthN a x < 5) by (apply Ba, nthN_in; lia). assert (Bj : nthN a y < 5) by (apply Ba, nthN_in; lia).
  unfold refcol. rewrite <- (Aa x y Hxy Hy). fold (wcol col S (nthN a x) (nthN a y)). unfold is_ref in R. rewrite LS in R.
  destruct (N.lt_ge_cases (nthN a x) (nthN a y)) as [L|L]; [now rewrite R by assumption|].
  assert (L' : nthN a y < nthN a x) by lia. unfold wcol. rewrite (h_sym _ H). fold (wcol col S (nthN a y) (nthN a x)).
  rewrite R by assumption. unfold refcol, adj. destruct (N.ltb_spec (nthN a x) (nthN a y)), (N.ltb_spec (nthN a y) (nthN a x)); try lia; reflexivity.
Qed.
Lemma bword W t n q keys w : bgroup_ok W ((t,n),q,keys) = true -> In w W ->
  exists g c a b k, In (g,c) (stabs t n q) /\ In a (refauts 5) /\ In b (refauts 5) /\ In k keys /\ act s555 w a b c = unkey k.
Proof.
  unfold bgroup_ok. cbv zeta. rewrite forallb_forall. intros Q I. specialize (Q w I). apply existsb_exists in Q as (c & Ic & Q). apply existsb_exists in Q as (a & Ia & Q).
  apply existsb_exists in Q as (b & Ib & Q). apply existsb_exists in Q as (k' & Ik & Q). apply lazy_eq_ok in Q. rewrite <- act_letters in Q.
  apply in_map_iff in Ik as (k & <- & Ik). apply in_map_iff in Ic as ([g c'] & E & Ic). cbn [snd] in E. subst c'. exists g, c, a, b, k. auto.
Qed.
Lemma bgroup_find t n q : (n = 15 \/ n = 16) -> In q (reps t n 5) -> exists keys, In ((t,n),q,keys) bal_groups /\ bgroup_ok (words s555) ((t,n),q,keys) = true.
Proof.
  intros Hn I. pose proof bgroups_all as Q. rewrite forallb_forall in Q. specialize (Q t ltac:(destruct t; cbn; auto)). rewrite forallb_forall in Q. specialize (Q n ltac:(cbn; lia)).
  rewrite forallb_forall in Q. specialize (Q q I). unfold bpresent in Q. apply existsb_exists in Q as ([[[t' n'] q'] keys] & J & Q).
  apply andb_true_iff in Q as [Q Q3]. apply andb_true_iff in Q as [Q1 Q2]. apply eqb_prop in Q1. apply N.eqb_eq in Q2. apply leq_eq in Q3. subst.
  exists keys. split; [exact J|]. pose proof bgroups_ok as B. cbv zeta in B. rewrite forallb_forall in B. exact (B _ J).
Qed.
Theorem world_sat col r p : world col r p -> exists c, In c bcases /\ exists s, sat s (bformula c).
Proof.
  intros [H Hr Hp Drp Crp Dr3 Dp3 D2 D3 _ _].
  assert (Hn : deg col r 2 = 15 \/ deg col r 2 = 16) by (pose proof (deg_le16 col r 2 H Hr ltac:(lia)); specialize (D2 r Hr); lia). set (n := deg col r 2) in *.
  pose proof (T_vlist col r p Hr) as TV. pose proof (T_no3 col H r p Hr Hp Drp Crp) as TN. pose proof (T_len col H r p Hr Drp Crp) as TL.
  destruct (arrange15 col H r (T col r p) TV TN ltac:(lia)) as (S0 & S1 & S2 & A & L0 & L1 & L2). pose proof A as [PP0 PP1 PP2 R0 R1 R2].
  assert (Tn : forall x i, In x (cl col r (T col r p) i) <-> In x (nb col r i) /\ col p x = 3 /\ x <> p).
  { intros x i. rewrite cl_in', T_in, nb_in. intuition. }
  (* Y *)
  destruct (place col 2 (nb col r 2) n H ltac:(lia) (nb_vlist col r 2) (nbrs_free col r 2 _ H Hr (nb_nbrs col r 2)) eq_refl Hn) as (t2 & Qa & Pa & Ta).
  assert (JS : forall x, In x S2 -> In x Qa).
  { intros x I. apply (Permutation_in _ Pa). apply (Permutation_in _ (Permutation_sym PP2)) in I. now apply Tn in I. }
  assert (NS : NoDup S2) by (apply (Permutation_NoDup PP2), (cl_vlist col r _ TV)).
  destruct (norm_support col 2 Qa t2 n S2 5 (or_intror eq_refl) Hn (or_intror eq_refl) (vlist_perm _ _ Pa (nb_vlist col r 2)) Ta L2 NS JS R2)
    as (P2 & q & Pb & Tb & Iq & Lq & Bq & Pq & Rq).
  assert (A' : arranged col r (T col r p) S0 S1 (map (at_ P2) q)) by (constructor; auto; etransitivity; eassumption).
  assert (Lq' : len (map (at_ P2) q) = 5) by (rewrite map_length; exact Lq).
  pose proof (ar_word col H r (T col r p) TV TN S0 S1 _ 5 5 5 A' L0 L1 Lq' U_w555.u_w555 fine555) as IW.
  destruct (bgroup_find t2 n q Hn Iq) as (keys & IG & GO).
  destruct (bword _ _ _ _ _ _ GO IW) as (g & c & a & b & k & Ic & Ia & Ib & Ik & E). clear GO IW.
  rewrite the_word_wd in E by assumption.
  destruct (ref_move col S0 0 a H L0 R0 Ia) as (Pm0 & R0' & La & Ba). destruct (ref_move col S1 1 b H L1 R1 Ib) as (Pm1 & R1' & Lb & Bb).
  apply stabs_in in Ic as (G & Ec & Bc). rewrite Lq in Bc.
  assert (Lc : len c = 5) by (rewrite Ec, map_length; exact Lq).
  unfold s555 in E. rewrite (act_wd col S0 S1 _ 5 5 5 a b c L0 L1 Lq' La Lb Lc Ba Bb Bc) in E.
  assert (VP2 := vlist_perm _ _ Pb (vlist_perm _ _ Pa (nb_vlist col r 2))).
  pose proof (move_perm col 2 P2 t2 n VP2 Tb g G) as MP. pose proof (move_placed col 2 P2 t2 n Tb g G) as MT.
  set (P2' := map (at_ P2) g) in *.
  assert (EQ : map (at_ (map (at_ P2) q)) c = map (at_ P2') q).
  { symmetry. rewrite Ec, map_map. apply map_ext_in. intros x I. unfold P2'. rewrite at_map by (rewrite (g_len t2 n g G); exact (Bq _ I)).
    assert (X : index_of (nthN g x) q < len q) by (rewrite Lq; apply Bc; rewrite Ec; now apply (in_map (fun x => index_of (nthN g x) q))).
    rewrite at_map by exact X. now rewrite index_of_nth by exact X. }
  rewrite EQ in E.
  (* X *)
  destruct (place col 3 (nb col r 3) 16 H ltac:(lia) (nb_vlist col r 3) (nbrs_free col r 3 _ H Hr (nb_nbrs col r 3)) Dr3 (or_intror eq_refl)) as (t3 & Q3 & Pc & Tc).
  assert (Ip : In p Q3) by (apply (Permutation_in _ Pc), nb_in; auto). apply pos_in_spec in Ip as [Ip1 Ip2]. rewrite (proj1 Tc) in Ip1.
  destruct (move_to t3 _ Ip1) as (h & Gh & Eh).
  pose proof (move_perm col 3 Q3 t3 16 (vlist_perm _ _ Pc (nb_vlist col r 3)) Tc h Gh) as MP3. pose proof (move_placed col 3 Q3 t3 16 Tc h Gh) as MT3.
  set (P3 := map (at_ Q3) h) in *.
  assert (Ep : at_ P3 15 = p) by (unfold P3; rewrite at_map by (rewrite (g_len t3 16 h Gh); lia); now rewrite Eh).
  set (S0' := map (at_ S0) a) in *. set (S1' := map (at_ S1) b) in *.
  assert (Pp0 : Permutation (cl col r (T col r p) 0) S0') by (etransitivity; eassumption). assert (Pp1 : Permutation (cl col r (T col r p) 1) S1') by (etransitivity; eassumption).
  assert (Pp2 : Permutation (nb col r 2) P2') by (etransitivity; [exact Pa|etransitivity; eassumption]). assert (Pp3 : Permutation (nb col r 3) P3) by (etransitivity; eassumption).
  assert (I0 : forall x, In x S0' <-> In x (nb col r 0) /\ col p x = 3 /\ x <> p) by (intros x; rewrite <- Tn; split; apply Permutation_in; auto; now symmetry).
  assert (I1 : forall x, In x S1' <-> In x (nb col r 1) /\ col p x = 3 /\ x <> p) by (intros x; rewrite <- Tn; split; apply Permutation_in; auto; now symmetry).
  assert (I2 : forall x, In x P2' <-> In x (nb col r 2)) by (intros x; split; apply Permutation_in; auto; now symmetry).
  assert (I3 : forall x, In x P3 <-> In x (nb col r 3)) by (intros x; split; apply Permutation_in; auto; now symmetry).
  assert (V : vlist (S0' ++ S1' ++ P2' ++ P3 ++ [r])).
  { assert (Dj : forall x i j, In x (nb col r i) -> In x (nb col r j) -> i = j) by (intros x i j X Y; apply nb_in in X, Y; intuition congruence).
    assert (Nr : forall i, ~ In r (nb col r i)) by (intros i X; apply nb_in in X; tauto).
    assert (Vc : forall i, vlist (cl col r (T col r p) i)) by (intros; now apply cl_vlist).
    pose proof (vlist_perm _ _ Pp0 (Vc 0)) as [N0 F0]. pose proof (vlist_perm _ _ Pp1 (Vc 1)) as [N1 F1].
    pose proof (vlist_perm _ _ Pp2 (nb_vlist col r 2)) as [N2 F2]. pose proof (vlist_perm _ _ Pp3 (nb_vlist col r 3)) as [N3 F3].
    split; [|rewrite !Forall_app; repeat split; auto].
    assert (NA : forall (A B : list nat), NoDup A -> NoDup B -> (forall x, In x A -> In x B -> False) -> NoDup (A ++ B)).
    { intros A0 B0. induction A0 as [|x A0 IH]; intros X Y Z; [exact Y|]. inversion X; subst. cbn. constructor; [|apply IH; auto; intros z Z1 Z2; apply (Z z); auto; now right].
      rewrite in_app_iff. intros [U|U]; [contradiction|]. apply (Z x); [now left|exact U]. }
    repeat apply NA; auto; try (constructor; [intros []|constructor]); intros x X Y; rewrite ?in_app_iff in Y; rewrite ?I0, ?I1, ?I2, ?I3 in *; cbn [In] in Y;
      repeat match goal with Z : _ \/ _ |- _ => destruct Z | Z : _ /\ _ |- _ => destruct Z | Z : False |- _ => destruct Z | Z : r = _ |- _ => subst x end;
      try (match goal with X1 : In x (nb col r ?i), X2 : In x (nb col r ?j) |- _ => discriminate (Dj x i j X1 X2) end); try (now apply Nr in X); intuition (now eapply Nr; eauto). }
  exists (B t2 t3 n q (unkey k)). split.
  - unfold bcases. apply in_flat_map. exists ((t2,n),q,keys). split; [exact IG|]. apply in_flat_map. exists k. split; [exact Ik|]. apply in_map_iff. exists t3. split; [reflexivity|]. destruct t3; cbn; auto.
  - apply (placed_sat col H r p S0' S1' P2' P3 t2 t3 n q (unkey k) V); auto.
    + unfold S0'. now rewrite map_length. + unfold S1'. now rewrite map_length.
    + intros x X. apply I0 in X as [X _]. now apply nb_in in X. + intros x X. apply I1 in X as [X _]. now apply nb_in in X.
    + intros x X. apply in_app_or in X as [X|X]; [apply I0 in X|apply I1 in X]; tauto.
    + intros x Hx. assert (Q : In (at_ P2' x) (nb col r 2)) by (apply I2, at_in; rewrite (proj1 MT); exact Hx).
      pose proof (vlist_perm _ _ Pp2 (nb_vlist col r 2)) as [N2 _].
      assert (Cs : forall v, In v (map (at_ P2) q) <-> In v (cl col r (T col r p) 2)) by (intros v; pose proof (ar2 _ _ _ _ _ _ A') as Z; split; apply Permutation_in; auto; now symmetry).
      assert (Sub : incl (map (at_ P2') q) (map (at_ P2) q)).
      { intros v Iv. rewrite <- EQ in Iv. apply in_map_iff in Iv as (y & <- & Iy). apply at_in. rewrite Lq'. now apply Bc. }
      assert (Nq : NoDup q).
      { assert (Z : NoDup (map (at_ P2) q)) by (apply (Permutation_NoDup (ar2 _ _ _ _ _ _ A')), (cl_vlist col r _ TV)). now apply NoDup_map_inv in Z. }
      assert (Nm : NoDup (map (at_ P2') q)).
      { apply map_nodup; [exact Nq|]. intros y z Iy Iz X. apply at_inj in X; auto; rewrite (proj1 MT); now apply Bq. }
      assert (Bus : incl (map (at_ P2) q) (map (at_ P2') q)) by (apply (NoDup_length_incl Nm); [rewrite !map_length; lia|exact Sub]).
      split.
      * intros X. assert (Dp : at_ P2' x <> p) by (intros Y; rewrite Y in Q; apply nb_in in Q as (_ & _ & Q); congruence).
        assert (Z : In (at_ P2' x) (map (at_ P2') q)) by (apply Bus, Cs, Tn; auto). apply in_map_iff in Z as (y & Y & Iy).
        apply at_inj in Y; [now subst|exact N2|rewrite (proj1 MT); now apply Bq|rewrite (proj1 MT); exact Hx].
      * intros X. assert (Z : In (at_ P2' x) (map (at_ P2) q)) by (apply Sub, in_map; exact X). apply Cs, Tn in Z. tauto.
Qed.
