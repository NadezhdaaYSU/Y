(* The marked pattern, its normal form, and the listed case it leads to. *)
Require Import List Bool PArith NArith Arith Lia Permutation FMapPositive.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps Cover F1data Edata Cover2 Apply.
Import ListNotations.
Local Open Scope N_scope.

Definition nbrs (col : coloring) (r : nat) (i : N) (L : list nat) : Prop := vlist L /\ forall x, In x L -> r <> x /\ col r x = i.
Lemma nbrs_free col r i L : host col -> (r < 60)%nat -> nbrs col r i L -> forall x y, In x L -> In y L -> x <> y -> col x y <> i.
Proof.
  intros H Hr [V A] x y Ix Iy D E. destruct (A x Ix) as [A1 A2], (A y Iy) as [B1 B2]. destruct V as [_ V]. rewrite Forall_forall in V.
  apply (h_good _ H r x y); auto. split; congruence.
Qed.

Record normal (col : coloring) (r : nat) (S' R1 R2 : list nat) (t1 t2 : bool) (n1 n2 : N) (S0 P1 P2 : list nat) (q1 q2 : list N) : Prop := {
  nm_p1 : Permutation R1 P1; nm_p2 : Permutation R2 P2;
  nm_t1 : placed col 1 P1 t1 n1; nm_t2 : placed col 2 P2 t2 n2;
  nm_a : arranged col r S' S0 (map (at_ P1) q1) (map (at_ P2) q2);
  nm_r1 : In q1 (reps t1 n1 (len q1)); nm_r2 : In q2 (reps t2 n2 (len q2));
  nm_b1 : forall x, In x q1 -> x < n1; nm_b2 : forall x, In x q2 -> x < n2 }.

Definition good_shape (k0 k1 k2 : N) : Prop :=
  (k0 = 4 /\ k1 = 5 /\ k2 = 5) \/ (k0 = 5 /\ k1 = 4 /\ k2 = 5) \/ (k0 = 5 /\ k1 = 5 /\ k2 = 4).

Section Marked.
Variable col : coloring.
Hypothesis H : host col.
Variables (r : nat) (S' R1 R2 : list nat) (n1 n2 : N).
Hypothesis V : vlist (r :: S').
Hypothesis N3 : no3col col (r :: S').
Hypothesis LS : len S' = 14.
Hypothesis G1 : nbrs col r 1 R1.
Hypothesis G2 : nbrs col r 2 R2.
Hypothesis L1 : len R1 = n1.
Hypothesis L2 : len R2 = n2.
Hypothesis N1 : n1 = 15 \/ n1 = 16.
Hypothesis N2 : n2 = 15 \/ n2 = 16.
Hypothesis I1 : forall x, In x S' -> col r x = 1 -> In x R1.
Hypothesis I2 : forall x, In x S' -> col r x = 2 -> In x R2.
Lemma r60 : (r < 60)%nat. Proof. destruct V as [_ V2]. now inversion V2. Qed.
Theorem to_normal : exists t1 t2 S0 P1 P2 q1 q2, normal col r S' R1 R2 t1 t2 n1 n2 S0 P1 P2 q1 q2 /\ good_shape (len S0) (len q1) (len q2).
Proof.
  destruct (arrange14 col H r S' V N3 LS) as (S0 & S1 & S2 & A & Sz). pose proof A as [P0' P1' P2' D0 D1 D2].
  destruct (ar_col col r S' S0 S1 S2 A) as (C0 & C1 & C2).
  destruct (place col 1 R1 n1 H ltac:(lia) (proj1 G1) (nbrs_free col r 1 R1 H r60 G1) L1 N1) as (t1 & Q1 & Pm1 & T1).
  destruct (place col 2 R2 n2 H ltac:(lia) (proj1 G2) (nbrs_free col r 2 R2 H r60 G2) L2 N2) as (t2 & Q2 & Pm2 & T2).
  assert (J1 : forall x, In x S1 -> In x Q1).
  { intros x I. apply (Permutation_in _ Pm1). apply (Permutation_in _ (Permutation_sym P1')) in I as I'. apply cl_in in I' as [I' E]. auto. }
  assert (J2 : forall x, In x S2 -> In x Q2).
  { intros x I. apply (Permutation_in _ Pm2). apply (Permutation_in _ (Permutation_sym P2')) in I as I'. apply cl_in in I' as [I' E]. auto. }
  assert (ND1 : NoDup S1) by (apply (Permutation_NoDup P1'), (cl_vlist col r S' V)).
  assert (ND2 : NoDup S2) by (apply (Permutation_NoDup P2'), (cl_vlist col r S' V)).
  destruct (norm_support col 1 Q1 t1 n1 S1 (len S1) (or_introl eq_refl) N1 ltac:(lia) (vlist_perm _ _ Pm1 (proj1 G1)) T1 eq_refl ND1 J1 D1)
    as (P1 & q1 & Pa1 & Pb1 & Pc1 & Pd1 & Pe1 & Pf1 & Pg1).
  destruct (norm_support col 2 Q2 t2 n2 S2 (len S2) (or_intror eq_refl) N2 ltac:(lia) (vlist_perm _ _ Pm2 (proj1 G2)) T2 eq_refl ND2 J2 D2)
    as (P2 & q2 & Pa2 & Pb2 & Pc2 & Pd2 & Pe2 & Pf2 & Pg2).
  exists t1, t2, S0, P1, P2, q1, q2. split.
  - constructor; auto; try (now rewrite Pd1); try (now rewrite Pd2); try (etransitivity; eassumption).
    constructor; auto; etransitivity; eassumption.
  - rewrite Pd1, Pd2. unfold good_shape. lia.
Qed.
End Marked.

(* exchanging colours 1 and 2 *)
Definition sw (c : N) : N := match c with 1 => 2 | 2 => 1 | _ => c end.
Lemma sw_perm : perm4 sw = true. Proof. reflexivity. Qed.
Lemma sw_sw c : sw (sw c) = c.
Proof. unfold sw. destruct c as [|[[p|p|]|[p|p|]|]]; reflexivity. Qed.
Lemma sw_eq c d : sw c = d <-> c = sw d.
Proof. split; [intros <-; now rewrite sw_sw|intros ->; apply sw_sw]. Qed.
Lemma cl_sw col r L i : cl (cperm sw col) r L i = cl col r L (sw i).
Proof.
  unfold cl, cperm. apply filter_ext. intros x. destruct (N.eqb_spec (sw (col r x)) i) as [E|E]; symmetry.
  - apply N.eqb_eq. now apply sw_eq. - apply N.eqb_neq. intros X. apply E. now apply sw_eq.
Qed.
Lemma sw_no3 col L : no3col col L -> no3col (cperm sw col) L.
Proof. intros A x y Ix Iy D E. apply (A x y Ix Iy D). unfold cperm in E. now apply sw_eq in E. Qed.
Lemma sw_pal c : c < 3 -> sw (pal 1 c) = pal 2 c /\ sw (pal 2 c) = pal 1 c.
Proof. intros. assert (D : c = 0 \/ c = 1 \/ c = 2) by lia. destruct D as [->|[->| ->]]; split; reflexivity. Qed.
Theorem normal_swap col r S' R1 R2 t1 t2 n1 n2 S0 P1 P2 q1 q2 : host col -> vlist (r :: S') -> no3col col (r :: S') -> len S' = 14 ->
  normal col r S' R1 R2 t1 t2 n1 n2 S0 P1 P2 q1 q2 ->
  exists S0', normal (cperm sw col) r S' R2 R1 t2 t1 n2 n1 S0' P2 P1 q2 q1 /\ len S0' = len S0.
Proof.
  intros H V N3 LS [A1 A2 [T1 T1'] [T2 T2'] [B0 B1 B2 D0 D1 D2] E1 E2 F1 F2].
  pose proof (host_perm sw col sw_perm H) as H'.
  destruct (arrange14 _ H' r S' V (sw_no3 _ _ N3) LS) as (X0 & X1 & X2 & [Y0 Y1 Y2 Z0 Z1 Z2] & _).
  rewrite cl_sw in Y0, Y1, Y2. cbn [sw] in Y0, Y1, Y2.
  exists X0. split.
  - constructor; auto.
    + split; [exact T2|]. intros x y Hx Hy D. unfold wcol, cperm. fold (wcol col P2 x y). rewrite T2' by assumption. apply sw_pal, tcol_lt.
    + split; [exact T1|]. intros x y Hx Hy D. unfold wcol, cperm. fold (wcol col P1 x y). rewrite T1' by assumption. apply sw_pal, tcol_lt.
    + constructor; try (rewrite cl_sw; assumption); auto.
      * intros a b Ha Hb. unfold wcol, cperm. fold (wcol col (map (at_ P2) q2) a b). rewrite D2 by assumption. unfold refcol. now destruct (adj _ a b).
      * intros a b Ha Hb. unfold wcol, cperm. fold (wcol col (map (at_ P1) q1) a b). rewrite D1 by assumption. unfold refcol. now destruct (adj _ a b).
  - apply Permutation_length in B0, Y0. lia.
Qed.

(* the listed case *)
Definition matches (col : coloring) (r : nat) (S' R1 R2 : list nat) (c : case) (S0 P1 P2 : list nat) : Prop :=
  Permutation (cl col r S' 0) S0 /\ Permutation R1 P1 /\ Permutation R2 P2 /\
  Permutation (cl col r S' 1) (map (at_ P1) (cS1 c)) /\ Permutation (cl col r S' 2) (map (at_ P2) (cS2 c)) /\
  len S0 = ck c /\ len P1 = cn1 c /\ len P2 = cn2 c /\
  (forall x, In x (cS1 c) -> x < cn1 c) /\ (forall x, In x (cS2 c) -> x < cn2 c) /\
  Forall (fact_in col (S0 ++ P1 ++ P2)) (core_facts c).
Lemma leq_eq a b : leq a b = true -> a = b.
Proof. unfold leq. destruct (list_eq_dec N.eq_dec a b); [auto|discriminate]. Qed.
Lemma shape_eq_eq a b : shape_eq a b = true -> a = b.
Proof.
  destruct a as [[x y] z], b as [[x' y'] z']. unfold shape_eq. intros E. apply andb_true_iff in E as [E E3]. apply andb_true_iff in E as [E1 E2].
  apply N.eqb_eq in E1, E2, E3. now subst.
Qed.
Lemma wd_lt col A B C' x : host col -> In x (wd col A B C') -> x < 4.
Proof. intros H I. unfold wd in I. apply in_map_iff in I as ([u v] & <- & _). apply (h_rng _ H). Qed.
Theorem to_case col r S' R1 R2 t1 t2 n1 n2 S0 P1 P2 q1 q2 Gs :
  host col -> vlist (r :: S') -> no3col col (r :: S') -> vlist R1 -> vlist R2 ->
  normal col r S' R1 R2 t1 t2 n1 n2 S0 P1 P2 q1 q2 ->
  In (the_word col S0 (map (at_ P1) q1) (map (at_ P2) q2) (len S0) (len q1) (len q2)) (words (len S0, len q1, len q2)) ->
  present Gs t1 t2 (len S0, len q1, len q2) q1 q2 = true ->
  (forall G, In G Gs -> let '((_,_,sh),_,_) := G in group_ok n1 n2 (words sh) G = true) ->
  exists c S0' P1' P2', In c (flat_map (cases_of n1 n2) Gs) /\ matches col r S' R1 R2 c S0' P1' P2'.
Proof.
  intros H V N3 VR1 VR2 [A1 A2 T1 T2 [B0 B1 B2 D0 D1 D2] E1 E2 F1 F2] W Pr Ok.
  unfold present in Pr. apply existsb_exists in Pr as ([[[[u1 u2] sh'] [p1 p2]] keys] & IG & Hd).
  specialize (Ok _ IG). cbv beta iota in Ok.
  unfold hdr_eq in Hd. repeat (apply andb_true_iff in Hd as [Hd ?Hx]).
  apply eqb_prop in Hd, Hx2. apply shape_eq_eq in Hx1. apply leq_eq in Hx0, Hx. subst u1 u2 sh' p1 p2.
  unfold group_ok in Ok. rewrite forallb_forall in Ok. specialize (Ok _ W).
  apply existsb_exists in Ok as (a & Ia & Ok). apply existsb_exists in Ok as ([g1 b] & Ib & Ok). apply existsb_exists in Ok as ([g2 c] & Ic & Ok).
  apply refauts_in in Ia as [Pa Aa]. apply stabs_in in Ib as (G1 & Eb & Bb). apply stabs_in in Ic as (G2 & Ec & Bc).
  assert (VP1 := vlist_perm _ _ A1 VR1). assert (VP2 := vlist_perm _ _ A2 VR2).
  pose proof (move_perm col 1 P1 t1 n1 VP1 T1 g1 G1) as MP1. pose proof (move_placed col 1 P1 t1 n1 T1 g1 G1) as MT1.
  pose proof (move_perm col 2 P2 t2 n2 VP2 T2 g2 G2) as MP2. pose proof (move_placed col 2 P2 t2 n2 T2 g2 G2) as MT2.
  set (P1' := map (at_ P1) g1) in *. set (P2' := map (at_ P2) g2) in *. set (S0' := map (at_ S0) a).
  assert (La : len a = len S0) by (apply Permutation_length in Pa; rewrite range_length in Pa; lia).
  assert (Ba : forall x, In x a -> x < len S0) by (intros x I; apply in_range; now apply (Permutation_in _ (Permutation_sym Pa))).
  assert (Q1 : map (at_ P1') q1 = map (at_ (map (at_ P1) q1)) b).
  { rewrite Eb, map_map. apply map_ext_in. intros x I. unfold P1'. rewrite at_map by (rewrite (g_len t1 n1 g1 G1); auto).
    assert (X : index_of (nthN g1 x) q1 < len q1) by (apply Bb; rewrite Eb; now apply (in_map (fun x => index_of (nthN g1 x) q1))).
    rewrite at_map by exact X. now rewrite index_of_nth by exact X. }
  assert (Q2 : map (at_ P2') q2 = map (at_ (map (at_ P2) q2)) c).
  { rewrite Ec, map_map. apply map_ext_in. intros x I. unfold P2'. rewrite at_map by (rewrite (g_len t2 n2 g2 G2); auto).
    assert (X : index_of (nthN g2 x) q2 < len q2) by (apply Bc; rewrite Ec; now apply (in_map (fun x => index_of (nthN g2 x) q2))).
    rewrite at_map by exact X. now rewrite index_of_nth by exact X. }
  rewrite the_word_wd in Ok by (rewrite ?map_length; reflexivity).
  rewrite act_wd in Ok; try (rewrite ?map_length; reflexivity); try exact La; auto.
  2:{ rewrite Eb, map_length. reflexivity. } 2:{ rewrite Ec, map_length. reflexivity. }
  rewrite <- Q1, <- Q2 in Ok. fold S0' in Ok. set (w := wd col S0' (map (at_ P1') q1) (map (at_ P2') q2)) in *.
  apply has_in in Ok.
  assert (LS0 : len S0' = len S0) by (unfold S0'; rewrite map_length; exact La).
  assert (PS0 : Permutation S0 S0').
  { unfold S0'. rewrite <- (map_at_range S0) at 1. now apply Permutation_map. }
  exists (C t1 t2 n1 n2 (len S0) q1 q2 w), S0', P1', P2'. split.
  - apply in_flat_map. exists ((t1,t2,(len S0,len q1,len q2)),(q1,q2),keys). split; [exact IG|]. cbn [cases_of].
    apply in_map_iff. exists (key w). split; [|exact Ok]. now rewrite unkey_key by (intros x I; now apply (wd_lt col) in I).
  - unfold matches. cbn [ck cn1 cn2 cS1 cS2].
    assert (Sb : Permutation (map (at_ P1) q1) (map (at_ P1') q1)).
    { apply Permutation_sym, NoDup_Permutation_bis.
      - assert (ND : NoDup (map (at_ P1) q1)) by (apply (Permutation_NoDup B1), (cl_vlist col r S' V)).
        rewrite Q1. apply (Permutation_NoDup (l := map (at_ P1') q1)); [now rewrite Q1|].
        apply NoDup_nth with (d := 0%nat). intros i j Hi Hj E. rewrite map_length in Hi, Hj. unfold P1' in E.
        assert (Li : forall z, (z < length q1)%nat -> nth z (map (at_ (map (at_ P1) g1)) q1) 0%nat = at_ P1 (nthN g1 (nth z q1 0))).
        { intros z Hz. rewrite (nth_indep _ 0%nat (at_ (map (at_ P1) g1) 0)) by (now rewrite map_length). rewrite map_nth.
          apply at_map. rewrite (g_len t1 n1 g1 G1). apply F1. now apply nth_In. }
        rewrite !Li in E by assumption. destruct T1 as [LP1 _].
        apply at_inj in E; [|apply VP1|rewrite LP1; apply (g_lt t1 n1 g1 G1), F1, nth_In; assumption|rewrite LP1; apply (g_lt t1 n1 g1 G1), F1, nth_In; assumption].
        destruct (N.eq_dec (nth i q1 0) (nth j q1 0)) as [Eq|Ne].
        + rewrite NoDup_nth in ND. apply (ND i j); rewrite ?map_length; auto.
          rewrite !(nth_indep _ 0%nat (at_ P1 0)) by (now rewrite map_length). rewrite !map_nth. now rewrite Eq.
        + exfalso. now apply (proj1 (g_pair t1 n1 g1 G1 _ _ (F1 _ (nth_In _ _ Hi)) (F1 _ (nth_In _ _ Hj)) Ne)).
      - rewrite !map_length. lia.
      - intros v I. rewrite Q1 in I. apply in_map_iff in I as (x & <- & I). apply at_in. rewrite map_length. apply Bb, I. }
    assert (Sc : Permutation (map (at_ P2) q2) (map (at_ P2') q2)).
    { apply Permutation_sym, NoDup_Permutation_bis.
      - assert (ND : NoDup (map (at_ P2) q2)) by (apply (Permutation_NoDup B2), (cl_vlist col r S' V)).
        apply NoDup_nth with (d := 0%nat). intros i j Hi Hj E. rewrite map_length in Hi, Hj. unfold P2' in E.
        assert (Li : forall z, (z < length q2)%nat -> nth z (map (at_ (map (at_ P2) g2)) q2) 0%nat = at_ P2 (nthN g2 (nth z q2 0))).
        { intros z Hz. rewrite (nth_indep _ 0%nat (at_ (map (at_ P2) g2) 0)) by (now rewrite map_length). rewrite map_nth.
          apply at_map. rewrite (g_len t2 n2 g2 G2). apply F2. now apply nth_In. }
        rewrite !Li in E by assumption. destruct T2 as [LP2 _].
        apply at_inj in E; [|apply VP2|rewrite LP2; apply (g_lt t2 n2 g2 G2), F2, nth_In; assumption|rewrite LP2; apply (g_lt t2 n2 g2 G2), F2, nth_In; assumption].
        destruct (N.eq_dec (nth i q2 0) (nth j q2 0)) as [Eq|Ne].
        + rewrite NoDup_nth in ND. apply (ND i j); rewrite ?map_length; auto.
          rewrite !(nth_indep _ 0%nat (at_ P2 0)) by (now rewrite map_length). rewrite !map_nth. now rewrite Eq.
        + exfalso. now apply (proj1 (g_pair t2 n2 g2 G2 _ _ (F2 _ (nth_In _ _ Hi)) (F2 _ (nth_In _ _ Hj)) Ne)).
      - rewrite !map_length. lia.
      - intros v I. rewrite Q2 in I. apply in_map_iff in I as (x & <- & I). apply at_in. rewrite map_length. apply Bc, I. }
    split; [now rewrite <- PS0|]. split; [now rewrite <- MP1|]. split; [now rewrite <- MP2|].
    split; [now rewrite <- Sb|]. split; [now rewrite <- Sc|]. split; [exact LS0|]. split; [apply MT1|]. split; [apply MT2|].
    split; [exact F1|]. split; [exact F2|].
    apply (core_ok col H S0' P1' P2' t1 t2 n1 n2 (len S0) q1 q2 w LS0); auto.
    intros i j Hi Hj. rewrite LS0 in *. unfold wcol, S0'. rewrite !at_map by lia.
    assert (Hn : nthN a i <> nthN a j).
    { intros E. assert (ND : NoDup a).
      { apply (Permutation_NoDup Pa). unfold range. clear. generalize 0. induction (N.to_nat (len S0)) as [|m IH]; intros z; cbn; constructor; auto.
        rewrite in_range_from. lia. }
      rewrite NoDup_nth in ND. unfold nthN in E. apply ND in E; lia. }
    assert (Bi : nthN a i < len S0) by (apply Ba, nthN_in; lia). assert (Bj : nthN a j < len S0) by (apply Ba, nthN_in; lia).
    unfold refcol. rewrite <- (Aa i j Hi Hj). fold (wcol col S0 (nthN a i) (nthN a j)).
    destruct (N.lt_ge_cases (nthN a i) (nthN a j)) as [L|L].
    + now rewrite D0 by assumption.
    + assert (L' : nthN a j < nthN a i) by lia. unfold wcol. rewrite (h_sym _ H). fold (wcol col S0 (nthN a j) (nthN a i)).
      rewrite D0 by assumption. unfold refcol, adj. destruct (N.ltb_spec (nthN a i) (nthN a j)), (N.ltb_spec (nthN a j) (nthN a i)); try lia; reflexivity.
Qed.
