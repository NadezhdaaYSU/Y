(* The vertices of a balanced colouring, put in the order of the formula, satisfy its facts and its guards. *)
Require Import List Bool PArith NArith Arith Lia Permutation FMapPositive.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps Cover Cover2 Apply Local Ticket Deg Pair2 Chart Bal BalSat BalEmb BalEmb2 BalGuard BalSound.
Import ListNotations.
Local Open Scope N_scope.

Section Placed.
Variable col : coloring.
Hypothesis H : host col.
Variables (r p : nat) (S0 S1 P2 P3 : list nat) (t2 t3 : bool) (n : N) (q word : list N).
Let vs := S0 ++ S1 ++ P2 ++ P3 ++ [r].
Let c := B t2 t3 n q word.
Hypothesis V : vlist vs.
Hypothesis L0 : len S0 = 5.
Hypothesis L1 : len S1 = 5.
Hypothesis Hn : n = 15 \/ n = 16.
Hypothesis T2 : placed col 2 P2 t2 n.
Hypothesis T3 : placed col 3 P3 t3 16.
Hypothesis Ep : at_ P3 15 = p.
Hypothesis R0 : is_ref col S0 0.
Hypothesis R1 : is_ref col S1 1.
Hypothesis C0 : forall x, In x S0 -> col r x = 0.
Hypothesis C1 : forall x, In x S1 -> col r x = 1.
Hypothesis C2 : forall x, In x P2 <-> In x (nb col r 2).
Hypothesis C3 : forall x, In x P3 <-> In x (nb col r 3).
Hypothesis Bq : forall x, In x q -> x < n.
Hypothesis W : word = wd col S0 S1 (map (at_ P2) q).
Hypothesis Q01 : forall x, In x (S0 ++ S1) -> col p x = 3.
Hypothesis Q2 : forall x, x < n -> (col p (at_ P2 x) = 3 <-> In x q).
Notation w := (wcol col vs).
Lemma LP2 : len P2 = n. Proof. apply T2. Qed.
Lemma LP3 : len P3 = 16. Proof. apply T3. Qed.
Lemma Lvs : len vs = bm c.
Proof. pose proof LP2. pose proof LP3. unfold vs, bm, c. cbn [bn]. rewrite !app_length. cbn [length]. lia. Qed.
Lemma a0 i : i < 5 -> at_ vs i = at_ S0 i.
Proof. intros. unfold vs. apply at_app1. lia. Qed.
Lemma a1 i : i < 5 -> at_ vs (5 + i) = at_ S1 i.
Proof. intros. unfold vs. rewrite <- L0 at 1. rewrite at_app2. apply at_app1. lia. Qed.
Lemma a2 i : i < n -> at_ vs (10 + i) = at_ P2 i.
Proof. intros. pose proof LP2. unfold vs. replace (10 + i) with (len S0 + (len S1 + i)) by lia. rewrite !at_app2. apply at_app1. lia. Qed.
Lemma a3 i : i < 16 -> at_ vs (10 + n + i) = at_ P3 i.
Proof. intros. pose proof LP2. pose proof LP3. unfold vs. replace (10 + n + i) with (len S0 + (len S1 + (len P2 + i))) by lia. rewrite !at_app2. apply at_app1. lia. Qed.
Lemma ar : at_ vs (26 + n) = r.
Proof. pose proof LP2. pose proof LP3. unfold vs. replace (26 + n) with (len S0 + (len S1 + (len P2 + (len P3 + 0)))) by lia. rewrite !at_app2. reflexivity. Qed.
Lemma ap : at_ vs (25 + n) = p.
Proof. replace (25 + n) with (10 + n + 15) by lia. rewrite a3 by lia. exact Ep. Qed.
Lemma ok_true u v k : u < v -> v < len vs -> k < 4 -> w u v = k -> fact_in col vs (F u v k true).
Proof. intros. unfold fact_in. cbn [fu fv fc fb]. repeat split; try lia. now apply N.eqb_eq. Qed.
Lemma in_S0 i : i < 5 -> In (at_ S0 i) S0. Proof. intros. apply at_in. lia. Qed.
Lemma in_S1 i : i < 5 -> In (at_ S1 i) S1. Proof. intros. apply at_in. lia. Qed.
Lemma in_P2 i : i < n -> In (at_ P2 i) P2. Proof. intros. pose proof LP2. apply at_in. lia. Qed.
Lemma in_P3 i : i < 16 -> In (at_ P3 i) P3. Proof. intros. pose proof LP3. apply at_in. lia. Qed.
Lemma mem_S v : memN v (b0 ++ b1 ++ b2 c) = true <-> v < 10 \/ exists x, v = 10 + x /\ In x q.
Proof.
  rewrite memN_in, !in_app_iff. unfold b0, b1, b2, yo, c. cbn [bS]. rewrite in_range, !in_map_iff. split.
  - intros [I|[(x & <- & I)|(x & <- & I)]]; [left; lia|left; apply in_range in I; lia|right; eauto].
  - intros [I|(x & -> & I)]; [|right; right; eauto]. destruct (N.lt_ge_cases v 5); [now left|]. right. left. exists (v - 5). rewrite in_range. lia.
Qed.
Lemma cross_word : word = map (fun '(u,v) => w u v) (bcross c).
Proof.
  rewrite W. unfold wd, bcross, c, b0, b1, b2, yo. cbn [bS].
  assert (E0 : S0 = map (at_ vs) (range 5)).
  { rewrite <- (map_at_range S0) at 1. rewrite L0. apply map_ext_in. intros i I. apply in_range in I. symmetry. now apply a0. }
  assert (E1 : S1 = map (at_ vs) (map (N.add 5) (range 5))).
  { rewrite map_map. rewrite <- (map_at_range S1) at 1. rewrite L1. apply map_ext_in. intros i I. apply in_range in I. symmetry. now apply a1. }
  assert (E2 : map (at_ P2) q = map (at_ vs) (map (N.add 10) q)).
  { rewrite map_map. apply map_ext_in. intros i I. symmetry. apply a2. auto. }
  rewrite E2. rewrite E0 at 1 2. rewrite E1 at 1 2. rewrite !prod_map, <- !map_app, map_map. apply map_ext. intros [u v]. reflexivity.
Qed.
Lemma cross_lt u v : In (u,v) (bcross c) -> u < v /\ v < 10 + n.
Proof.
  unfold bcross, b0, b1, b2, yo, c. cbn [bS]. rewrite !in_app_iff, !in_prod_iff, !in_map_iff.
  intros [[A (x & <- & B)]|[[A (x & <- & B)]|[(y & <- & A) (x & <- & B)]]]; try apply in_range in A; try apply in_range in B; try apply Bq in B; lia.
Qed.
Lemma facts_hold : Forall (fact_in col vs) (bfacts c).
Proof.
  pose proof Lvs as LV. unfold bm, c in LV. cbn [bn] in LV. pose proof (h_sym _ H) as Sy.
  assert (Gp : forall g x, In x (map (N.add g) (range n)) -> exists i, x = g + i /\ i < n) by (intros g x I; apply in_map_iff in I as (i & <- & I); apply in_range in I; eauto).
  unfold bfacts, c, bp, br, Ys, Xs, xo, yo. cbn [bt2 bt3 bn bw]. rewrite !Forall_app. repeat split; apply Forall_forall; intros f I; apply in_map_iff in I as (x & <- & I).
  - destruct x as [i j]. apply in_pairs in I. apply ok_true; try lia; [apply refcol_lt; lia|]. unfold wcol. rewrite !a0 by lia. fold (wcol col S0 i j). rewrite R0 by lia. now rewrite L0.
  - destruct x as [i j]. apply in_pairs in I. apply ok_true; try lia; [apply refcol_lt; lia|]. unfold wcol. rewrite !a1 by lia. fold (wcol col S1 i j). rewrite R1 by lia. now rewrite L1.
  - destruct x as [i j]. apply in_pairs in I. apply ok_true; try lia; [apply pal_lt4, tcol_lt3|]. unfold wcol. rewrite !a2 by lia. fold (wcol col P2 i j). apply T2; lia.
  - destruct x as [i j]. apply in_pairs in I. apply ok_true; try lia; [apply pal_lt4, tcol_lt3|]. unfold wcol. rewrite !a3 by lia. fold (wcol col P3 i j). apply T3; lia.
  - destruct x as [[u v] k]. rewrite cross_word in I. apply combine_map_in in I as [-> I]. apply cross_lt in I. apply ok_true; try lia; apply (h_rng _ H).
  - assert (X : x < 10 + n /\ (w x (25 + n) = 3 <-> memN x (b0 ++ b1 ++ b2 c) = true)).
    { rewrite mem_S. unfold wcol. rewrite ap, Sy. rewrite !in_app_iff in I. unfold b0, b1 in I. destruct I as [I|[I|I]].
      - apply in_range in I. split; [lia|]. rewrite a0 by lia. split; [intros _; left; lia|intros _]. apply Q01, in_or_app. left. now apply in_S0.
      - apply in_map_iff in I as (i & <- & I). apply in_range in I. split; [lia|]. rewrite a1 by lia. split; [intros _; left; lia|intros _]. apply Q01, in_or_app. right. now apply in_S1.
      - apply Gp in I as (i & -> & I). split; [lia|]. rewrite a2 by lia. rewrite Q2 by exact I. split; [intros J; right; eauto|]. intros [J|(j & E & J)]; [lia|]. now replace i with j by lia. }
    destruct X as [X1 X2]. unfold fact_in. cbn [fu fv fc fb]. repeat split; try lia. change (b0 ++ b1 ++ b2 _) with (b0 ++ b1 ++ b2 c).
    destruct (memN x (b0 ++ b1 ++ b2 c)); [now apply N.eqb_eq, X2|]. apply N.eqb_neq. intros E. apply X2 in E. discriminate.
  - unfold b0 in I. apply in_range in I. apply ok_true; try lia. unfold wcol. rewrite ar, a0, Sy by lia. now apply C0, in_S0.
  - unfold b1 in I. apply in_map_iff in I as (i & <- & I). apply in_range in I. apply ok_true; try lia. unfold wcol. rewrite ar, a1, Sy by lia. now apply C1, in_S1.
  - apply Gp in I as (i & -> & I). apply ok_true; try lia. unfold wcol. rewrite ar, a2, Sy by lia. pose proof (in_P2 i I) as J. apply C2, nb_in in J. tauto.
  - apply in_map_iff in I as (i & <- & I). apply in_range in I. apply ok_true; try lia. unfold wcol. rewrite ar, a3, Sy by lia. pose proof (in_P3 i I) as J. apply C3, nb_in in J. tauto.
Qed.
Lemma Ys_nth x : x < n -> nthN (Ys c) x = 10 + x.
Proof. intros. unfold Ys, yo, c. cbn [bn]. unfold nthN. rewrite (nth_indep _ 0 (10 + 0)) by (rewrite map_length; pose proof (range_length n); lia). rewrite map_nth. unfold range. rewrite nth_range_from by lia. lia. Qed.
Lemma Xs_nth x : x < 16 -> nthN (Xs c) x = 10 + n + x.
Proof. intros. unfold Xs, xo, c. cbn [bn]. unfold nthN. rewrite (nth_indep _ 0 (10 + n + 0)) by (rewrite map_length; pose proof (range_length 16); lia). rewrite map_nth. unfold range. rewrite nth_range_from by lia. lia. Qed.
Lemma Ys_len : len (Ys c) = n. Proof. unfold Ys, c. cbn [bn]. rewrite map_length, range_length. lia. Qed.
Lemma Xs_len : len (Xs c) = 16. Proof. unfold Xs. rewrite map_length, range_length. lia. Qed.
Lemma fam_len t k : k = 15 \/ k = 16 -> len (fam t k) <= 120.
Proof.
  intros Hk. pose proof fam_small as Q. rewrite forallb_forall in Q. specialize (Q t ltac:(destruct t; cbn; auto)). rewrite forallb_forall in Q.
  apply N.leb_le, Q. cbn. lia.
Qed.
Lemma glist_in G : In G (glist c) -> (exists i, i < 15 /\ G = (10 + n + i, 3, Ys c, fam t2 n)) \/ (exists i, i < n /\ G = (10 + i, 2, Xs c, fam t3 16)).
Proof.
  unfold glist. rewrite in_app_iff, !in_map_iff. intros [(u & <- & I)|(u & <- & I)].
  - left. apply in_map_iff in I as (i & <- & I). apply in_range in I. exists i. auto.
  - right. unfold Ys in I. apply in_map_iff in I as (i & <- & I). apply in_range in I. exists i. auto.
Qed.
Lemma glist_len : len (glist c) <= 31.
Proof. unfold glist. rewrite app_length, !map_length. pose proof Ys_len. pose proof (range_length 15). lia. Qed.
Lemma wf_hold G : In G (glist c) -> guard_wf (bm c) G.
Proof.
  intros I. apply glist_in in I as [(i & Hi & ->)|(i & Hi & ->)]; unfold guard_wf, bm; change (bn c) with n; (split; [apply fam_len; auto|]; split; [lia|]; split; [lia|]); intros v I.
  - unfold Ys, yo in I. apply in_map_iff in I as (x & <- & I). change (bn c) with n in I. apply in_range in I. lia.
  - unfold Xs, xo in I. apply in_map_iff in I as (x & <- & I). change (bn c) with n in *. apply in_range in I. lia.
Qed.
Lemma P2_v : vlist P2 /\ vlist P3.
Proof. unfold vs in V. apply vlist_app in V as (_ & V1 & _). apply vlist_app in V1 as (_ & V1 & _). apply vlist_app in V1 as (A & V1 & _). apply vlist_app in V1 as (B' & _ & _). auto. Qed.
Theorem guards_hold : (r < 60)%nat -> (forall v, (v < 60)%nat -> 15 <= deg col v 2) -> (forall v, (v < 60)%nat -> 15 <= deg col v 3) ->
  forall G, In G (glist c) -> exists i, guard_true w G i.
Proof.
  intros Hr D2 D3 G I. destruct P2_v as [V2 V3]. apply glist_in in I as [(i & Hi & ->)|(i & Hi & ->)]; unfold guard_true.
  - pose proof (in_P3 i ltac:(lia)) as J. apply C3, nb_in in J as (J1 & J2 & J3).
    destruct (guard_ex3 col r (at_ P3 i) P2 t2 n H Hr J1 (not_eq_sym J2) J3 (D3 _ J1) Hn V2 T2 C2) as (k & Hk & Q). exists k. split; [exact Hk|].
    intros x Hx. rewrite Ys_len in Hx. rewrite Ys_nth, Q by exact Hx. unfold wcol. now rewrite a3, a2 by lia.
  - pose proof (in_P2 i Hi) as J. apply C2, nb_in in J as (J1 & J2 & J3).
    destruct (guard_ex2 col r (at_ P2 i) P3 t3 16 H Hr J1 (not_eq_sym J2) J3 (D2 _ J1) (or_intror eq_refl) V3 T3 C3) as (k & Hk & Q). exists k. split; [exact Hk|].
    intros x Hx. rewrite Xs_len in Hx. rewrite Xs_nth, Q by exact Hx. unfold wcol. now rewrite a3, a2 by lia.
Qed.
Theorem placed_sat : (r < 60)%nat -> (forall v, (v < 60)%nat -> 15 <= deg col v 2) -> (forall v, (v < 60)%nat -> 15 <= deg col v 3) -> exists s, sat s (bformula c).
Proof.
  intros Hr D2 D3. exact (bformula_sat c col H vs V Lvs facts_hold D2 D3 wf_hold glist_len (guards_hold Hr D2 D3)).
Qed.
End Placed.
