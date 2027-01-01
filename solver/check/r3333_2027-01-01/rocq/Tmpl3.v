(* Splitting a colour-3-free clique at a vertex, and the classification of K15 and K16. *)
Require Import List Bool PArith NArith Arith Lia Permutation.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2.
Require U_w455 U_w545 U_w554 U_w555 U_c4_0f U_c4_0t U_c4_1f U_c4_1t U_c4_2f U_c4_2t.
Import ListNotations.
Local Open Scope N_scope.

Definition cl (col : coloring) (r : nat) (L : list nat) (i : N) : list nat := filter (fun v => col r v =? i) L.
Definition is_ref (col : coloring) (S : list nat) (i : N) : Prop :=
  forall a b, a < b -> b < len S -> wcol col S a b = refcol (lo_of i) (hi_of i) (len S) a b.

Section Split.
Variable col : coloring.
Hypothesis H : host col.
Variable r : nat.
Variable L : list nat.
Hypothesis V : vlist (r :: L).
Hypothesis N3 : no3col col (r :: L).
Lemma r_notin x : In x L -> r <> x.
Proof. destruct V as [V1 _]. inversion V1; subst. intros I ->. auto. Qed.
Lemma r_lt : (r < 60)%nat. Proof. destruct V as [_ V2]. now inversion V2. Qed.
Lemma L_vlist : vlist L.
Proof. destruct V as [V1 V2]. split; [now inversion V1|now inversion V2]. Qed.
Lemma cl_in i x : In x (cl col r L i) <-> In x L /\ col r x = i.
Proof. unfold cl. rewrite filter_In, N.eqb_eq. reflexivity. Qed.
Lemma cl_vlist i : vlist (cl col r L i).
Proof.
  destruct L_vlist as [V1 V2]. split; [now apply NoDup_filter|].
  apply Forall_forall. intros x I. apply cl_in in I as [I _]. rewrite Forall_forall in V2. auto.
Qed.
Lemma filter_perm3 (l : list nat) : (forall x, In x l -> col r x < 3) ->
  Permutation l (filter (fun v => col r v =? 0) l ++ filter (fun v => col r v =? 1) l ++ filter (fun v => col r v =? 2) l).
Proof.
  induction l as [|x l IH]; intros C; [reflexivity|]. cbn.
  assert (IH' := IH (fun y I => C y (or_intror I))). assert (X := C x (or_introl eq_refl)).
  destruct (N.eq_dec (col r x) 0) as [E|E]; [rewrite E; cbn; now constructor|].
  destruct (N.eq_dec (col r x) 1) as [E1|E1]; [rewrite E1; cbn; rewrite IH' at 1; apply Permutation_middle|].
  assert (E2 : col r x = 2) by lia. rewrite E2; cbn. rewrite IH' at 1. rewrite !app_assoc. apply Permutation_middle.
Qed.
Lemma cl_perm : Permutation L (cl col r L 0 ++ cl col r L 1 ++ cl col r L 2).
Proof.
  apply filter_perm3. intros x I. pose proof (h_rng _ H r x).
  assert (col r x <> 3) by (apply N3; [now left|now right|now apply r_notin]). lia.
Qed.
Lemma cl_two i : i < 3 -> forall a b, a < b -> b < len (cl col r L i) ->
  wcol col (cl col r L i) a b = lo_of i \/ wcol col (cl col r L i) a b = hi_of i.
Proof.
  intros Hi a b A B. unfold wcol. set (C := cl col r L i) in *.
  assert (Ia : In (at_ C a) C) by (apply at_in; lia). assert (Ib : In (at_ C b) C) by (apply at_in; lia).
  assert (D : at_ C a <> at_ C b) by (intros E; apply at_inj in E; try lia; apply cl_vlist).
  apply cl_in in Ia as [Ia Ca]. apply cl_in in Ib as [Ib Cb].
  assert (E3 : col (at_ C a) (at_ C b) <> 3) by (apply N3; try (now right); exact D).
  assert (Ei : col (at_ C a) (at_ C b) <> i).
  { intros E. destruct L_vlist as [_ V2]. rewrite Forall_forall in V2.
    apply (h_good _ H r (at_ C a) (at_ C b)); auto using r_lt, r_notin; try (split; congruence); apply r_notin; auto. }
  pose proof (h_rng _ H (at_ C a) (at_ C b)).
  assert (I3 : i = 0 \/ i = 1 \/ i = 2) by lia.
  destruct I3 as [E|[E|E]]; rewrite E in *; cbn [lo_of hi_of N.eqb Pos.eqb]; lia.
Qed.
Lemma lo_hi i : i < 3 -> lo_of i <> hi_of i.
Proof. intros. assert (I3 : i = 0 \/ i = 1 \/ i = 2) by lia. destruct I3 as [->|[->| ->]]; cbn; lia. Qed.
Lemma cl_len i : i < 3 -> (length (cl col r L i) <= 5)%nat.
Proof. intros. eapply at_most5; [exact H|now apply (lo_hi i)|apply cl_vlist|now apply cl_two]. Qed.

Lemma order5 i : i < 3 -> len (cl col r L i) = 5 -> exists S, Permutation (cl col r L i) S /\ len S = 5 /\ is_ref col S i.
Proof.
  intros Hi E. destruct (reorder col (lo_of i) (hi_of i) (cl col r L i) 5 10 H (lo_hi i Hi) (cl_vlist i) E eq_refl ord5_ok)
    as (S & pat & Ip & P & LS & C).
  { rewrite <- E. now apply cl_two. }
  destruct Ip as [<-|[]]. exists S. assert (LS' : len S = 5) by lia. repeat split; auto.
  intros a b A B. rewrite LS' in *. now apply C.
Qed.
Lemma order4 i : i < 3 -> len (cl col r L i) = 4 -> exists S, Permutation (cl col r L i) S /\ len S = 4 /\
  (is_ref col S i \/ (forall a b, a < b -> b < 4 -> wcol col S a b = if cyc4 a b then lo_of i else hi_of i) \/
   (forall a b, a < b -> b < 4 -> wcol col S a b = if cyc4 a b then hi_of i else lo_of i)).
Proof.
  intros Hi E. destruct (reorder col (lo_of i) (hi_of i) (cl col r L i) 4 6 H (lo_hi i Hi) (cl_vlist i) E eq_refl ord4_ok)
    as (S & pat & Ip & P & LS & C).
  { rewrite <- E. now apply cl_two. }
  exists S. assert (LS' : len S = 4) by lia. repeat split; auto.
  destruct Ip as [<-|[<-|[<-|[]]]].
  - left. intros a b A B. rewrite LS' in *. now apply C.
  - right; left. exact C.
  - right; right. intros a b A B. rewrite C by assumption. now destruct (cyc4 a b).
Qed.

(* the arranged splitting *)
Record arranged (S0 S1 S2 : list nat) : Prop := {
  ar0 : Permutation (cl col r L 0) S0; ar1 : Permutation (cl col r L 1) S1; ar2 : Permutation (cl col r L 2) S2;
  ar_r0 : is_ref col S0 0; ar_r1 : is_ref col S1 1; ar_r2 : is_ref col S2 2 }.
Lemma perm_all S0 S1 S2 : Permutation (cl col r L 0) S0 -> Permutation (cl col r L 1) S1 -> Permutation (cl col r L 2) S2 ->
  Permutation (r :: L) (r :: S0 ++ S1 ++ S2).
Proof. intros P0 P1 P2. constructor. rewrite cl_perm. now rewrite P0, P1, P2. Qed.
Lemma sub_ok S0 S1 S2 : Permutation (cl col r L 0) S0 -> Permutation (cl col r L 1) S1 -> Permutation (cl col r L 2) S2 ->
  vlist (S0 ++ S1 ++ S2) /\ no3col col (S0 ++ S1 ++ S2).
Proof.
  intros P0 P1 P2. pose proof (perm_all _ _ _ P0 P1 P2) as P. split.
  - apply (vlist_perm _ _ P) in V. destruct V as [V1 V2]. split; [now inversion V1|now inversion V2].
  - intros x y Ix Iy. apply N3; apply (Permutation_in _ (Permutation_sym P)); now right.
Qed.

Ltac nocyc S0 S1 S2 k0 k1 k2 P0 P1 P2 U :=
  exfalso; destruct (sub_ok _ _ _ P0 P1 P2) as [W1 W2];
  let Q := fresh in assert (Q : len (S0 ++ S1 ++ S2) = 14) by (rewrite !app_length; lia);
  let Z := fresh in pose proof U as Z; rewrite <- Q in Z at 1.

Lemma cyc_bad S0 S1 S2 k0 k1 k2 (p0 p1 p2 : N -> N -> N) :
  Permutation (cl col r L 0) S0 -> Permutation (cl col r L 1) S1 -> Permutation (cl col r L 2) S2 ->
  len S0 = k0 -> len S1 = k1 -> len S2 = k2 -> k0 + k1 + k2 = 14 ->
  (forall i j, p0 i j < 4) -> (forall i j, p1 i j < 4) -> (forall i j, p2 i j < 4) ->
  (forall i j, i < j -> j < k0 -> wcol col S0 i j = p0 i j) ->
  (forall i j, i < j -> j < k1 -> wcol col S1 i j = p1 i j) ->
  (forall i j, i < j -> j < k2 -> wcol col S2 i j = p2 i j) ->
  unsat (formula 14 (map (fun '(i,j) => F (0 + i) (0 + j) (p0 i j) true) (pairs (range k0)) ++
     map (fun '(i,j) => F (k0 + i) (k0 + j) (p1 i j) true) (pairs (range k1)) ++
     map (fun '(i,j) => F (k0 + k1 + i) (k0 + k1 + j) (p2 i j) true) (pairs (range k2)) ++ no3 (cross_idx (k0,k1,k2))) []) -> False.
Proof.
  intros P0 P1 P2 L0 L1 L2 Sum B0 B1 B2 C0 C1 C2 U.
  destruct (sub_ok _ _ _ P0 P1 P2) as [W1 W2].
  assert (Q : len (S0 ++ S1 ++ S2) = 14) by (rewrite !app_length; lia). rewrite <- Q in U.
  apply (pattern_refuted col H _ W1 _ _ U); [|intros c []].
  rewrite !Forall_app. split; [|split; [|split]].
  - apply (part_facts col S0 S1 S2 k0 k1 k2 L0 L1 L2 S0 0 k0 p0); try lia; auto. intros. rewrite N.add_0_l. now apply (at0 S0 S1 S2 k0 k1 k2).
  - apply (part_facts col S0 S1 S2 k0 k1 k2 L0 L1 L2 S1 k0 k1 p1); try lia; auto. intros. now apply (at1 S0 S1 S2 k0 k1 k2).
  - apply (part_facts col S0 S1 S2 k0 k1 k2 L0 L1 L2 S2 (k0+k1) k2 p2); try lia; auto. intros. now apply (at2 S0 S1 S2 k0 k1).
  - now apply cross_no3.
Qed.
Lemma cyc_lt (a b : N) : a < 4 -> b < 4 -> forall i j, (if cyc4 i j then a else b) < 4.
Proof. intros. now destruct (cyc4 i j). Qed.

Lemma lens14 : len L = 14 ->
  let a := len (cl col r L 0) in let b := len (cl col r L 1) in let c := len (cl col r L 2) in
  (a = 4 /\ b = 5 /\ c = 5) \/ (a = 5 /\ b = 4 /\ c = 5) \/ (a = 5 /\ b = 5 /\ c = 4).
Proof.
  intros E a b c. pose proof (Permutation_length cl_perm) as Q. rewrite !app_length in Q.
  pose proof (cl_len 0 ltac:(lia)). pose proof (cl_len 1 ltac:(lia)). pose proof (cl_len 2 ltac:(lia)). subst a b c. lia.
Qed.
Lemma lens15 : len L = 15 -> len (cl col r L 0) = 5 /\ len (cl col r L 1) = 5 /\ len (cl col r L 2) = 5.
Proof.
  intros E. pose proof (Permutation_length cl_perm) as Q. rewrite !app_length in Q.
  pose proof (cl_len 0 ltac:(lia)). pose proof (cl_len 1 ltac:(lia)). pose proof (cl_len 2 ltac:(lia)). lia.
Qed.

Theorem arrange14 : len L = 14 -> exists S0 S1 S2, arranged S0 S1 S2 /\
  ((len S0 = 4 /\ len S1 = 5 /\ len S2 = 5) \/ (len S0 = 5 /\ len S1 = 4 /\ len S2 = 5) \/ (len S0 = 5 /\ len S1 = 5 /\ len S2 = 4)).
Proof.
  intros E. destruct (lens14 E) as [(A & B & C)|[(A & B & C)|(A & B & C)]].
  - destruct (order4 0 ltac:(lia) A) as (S0 & P0 & L0 & D). destruct (order5 1 ltac:(lia) B) as (S1 & P1 & L1 & D1).
    destruct (order5 2 ltac:(lia) C) as (S2 & P2 & L2 & D2). unfold is_ref in D1, D2. rewrite L1 in D1. rewrite L2 in D2.
    destruct D as [D|[D|D]].
    + exists S0, S1, S2. split; [|auto]. constructor; auto; unfold is_ref; rewrite ?L1, ?L2; auto.
    + exfalso. refine (cyc_bad S0 S1 S2 4 5 5 _ _ _ P0 P1 P2 L0 L1 L2 eq_refl _ _ _ D D1 D2 U_c4_0f.u_c4_0f);
        [apply cyc_lt|intros; apply refcol_lt|intros; apply refcol_lt]; cbn; lia.
    + exfalso. refine (cyc_bad S0 S1 S2 4 5 5 _ _ _ P0 P1 P2 L0 L1 L2 eq_refl _ _ _ D D1 D2 U_c4_0t.u_c4_0t);
        [apply cyc_lt|intros; apply refcol_lt|intros; apply refcol_lt]; cbn; lia.
  - destruct (order5 0 ltac:(lia) A) as (S0 & P0 & L0 & D0). destruct (order4 1 ltac:(lia) B) as (S1 & P1 & L1 & D).
    destruct (order5 2 ltac:(lia) C) as (S2 & P2 & L2 & D2). unfold is_ref in D0, D2. rewrite L0 in D0. rewrite L2 in D2.
    destruct D as [D|[D|D]].
    + exists S0, S1, S2. split; [|auto]. constructor; auto; unfold is_ref; rewrite ?L0, ?L2; auto.
    + exfalso. refine (cyc_bad S0 S1 S2 5 4 5 _ _ _ P0 P1 P2 L0 L1 L2 eq_refl _ _ _ D0 D D2 U_c4_1f.u_c4_1f);
        [intros; apply refcol_lt|apply cyc_lt|intros; apply refcol_lt]; cbn; lia.
    + exfalso. refine (cyc_bad S0 S1 S2 5 4 5 _ _ _ P0 P1 P2 L0 L1 L2 eq_refl _ _ _ D0 D D2 U_c4_1t.u_c4_1t);
        [intros; apply refcol_lt|apply cyc_lt|intros; apply refcol_lt]; cbn; lia.
  - destruct (order5 0 ltac:(lia) A) as (S0 & P0 & L0 & D0). destruct (order5 1 ltac:(lia) B) as (S1 & P1 & L1 & D1).
    destruct (order4 2 ltac:(lia) C) as (S2 & P2 & L2 & D). unfold is_ref in D0, D1. rewrite L0 in D0. rewrite L1 in D1.
    destruct D as [D|[D|D]].
    + exists S0, S1, S2. split; [|auto]. constructor; auto; unfold is_ref; rewrite ?L0, ?L1; auto.
    + exfalso. refine (cyc_bad S0 S1 S2 5 5 4 _ _ _ P0 P1 P2 L0 L1 L2 eq_refl _ _ _ D0 D1 D U_c4_2f.u_c4_2f);
        [intros; apply refcol_lt|intros; apply refcol_lt|apply cyc_lt]; cbn; lia.
    + exfalso. refine (cyc_bad S0 S1 S2 5 5 4 _ _ _ P0 P1 P2 L0 L1 L2 eq_refl _ _ _ D0 D1 D U_c4_2t.u_c4_2t);
        [intros; apply refcol_lt|intros; apply refcol_lt|apply cyc_lt]; cbn; lia.
Qed.
Theorem arrange15 : len L = 15 -> exists S0 S1 S2, arranged S0 S1 S2 /\ len S0 = 5 /\ len S1 = 5 /\ len S2 = 5.
Proof.
  intros E. destruct (lens15 E) as (A & B & C).
  destruct (order5 0 ltac:(lia) A) as (S0 & P0 & L0 & D0). destruct (order5 1 ltac:(lia) B) as (S1 & P1 & L1 & D1).
  destruct (order5 2 ltac:(lia) C) as (S2 & P2 & L2 & D2). exists S0, S1, S2. repeat split; auto.
Qed.
Lemma ar_col S0 S1 S2 : arranged S0 S1 S2 ->
  (forall x, In x S0 -> col r x = 0) /\ (forall x, In x S1 -> col r x = 1) /\ (forall x, In x S2 -> col r x = 2).
Proof.
  intros [P0 P1 P2 _ _ _]. repeat split; intros x I;
    [apply (Permutation_in _ (Permutation_sym P0)) in I|apply (Permutation_in _ (Permutation_sym P1)) in I|apply (Permutation_in _ (Permutation_sym P2)) in I];
    apply cl_in in I; tauto.
Qed.
(* the word of an arranged splitting is one of the 600 *)
Theorem ar_word S0 S1 S2 k0 k1 k2 : arranged S0 S1 S2 -> len S0 = k0 -> len S1 = k1 -> len S2 = k2 ->
  unsat (word_formula (k0,k1,k2)) -> words_fine k0 k1 k2 = true ->
  In (the_word col S0 S1 S2 k0 k1 k2) (words (k0,k1,k2)).
Proof.
  intros [P0 P1 P2 D0 D1 D2] L0 L1 L2 U W. destruct (sub_ok _ _ _ P0 P1 P2) as [W1 W2].
  unfold is_ref in D0, D1, D2. rewrite L0 in D0. rewrite L1 in D1. rewrite L2 in D2.
  apply word_known; auto.
Qed.
Theorem classify15_at : len L = 14 -> exists t P, Permutation (r :: L) P /\ template col P t 15.
Proof.
  intros E. destruct (arrange14 E) as (S0 & S1 & S2 & A & Sz). pose proof A as [P0 P1 P2 D0 D1 D2].
  pose proof (perm_all _ _ _ P0 P1 P2) as P. destruct (ar_col _ _ _ A) as (C0 & C1 & C2).
  assert (W1 := vlist_perm _ _ P V).
  assert (W2 : no3col col (r :: S0 ++ S1 ++ S2)) by (intros x y Ix Iy; apply N3; now apply (Permutation_in _ (Permutation_sym P))).
  unfold is_ref in D0, D1, D2.
  destruct Sz as [(L0 & L1 & L2)|[(L0 & L1 & L2)|(L0 & L1 & L2)]]; rewrite L0 in D0; rewrite L1 in D1; rewrite L2 in D2.
  - destruct (iso_from_word col H r S0 S1 S2 W1 4 5 5 L0 L1 L2 C0 C1 C2 D0 D1 D2 15 eq_refl) as (t & Q & PQ & T).
    + apply ar_word; auto using fine455. exact U_w455.u_w455. + exact src455.
    + exists t, Q. split; [now rewrite P|exact T].
  - destruct (iso_from_word col H r S0 S1 S2 W1 5 4 5 L0 L1 L2 C0 C1 C2 D0 D1 D2 15 eq_refl) as (t & Q & PQ & T).
    + apply ar_word; auto using fine545. exact U_w545.u_w545. + exact src545.
    + exists t, Q. split; [now rewrite P|exact T].
  - destruct (iso_from_word col H r S0 S1 S2 W1 5 5 4 L0 L1 L2 C0 C1 C2 D0 D1 D2 15 eq_refl) as (t & Q & PQ & T).
    + apply ar_word; auto using fine554. exact U_w554.u_w554. + exact src554.
    + exists t, Q. split; [now rewrite P|exact T].
Qed.
Theorem classify16_at : len L = 15 -> exists t P, Permutation (r :: L) P /\ template col P t 16.
Proof.
  intros E. destruct (arrange15 E) as (S0 & S1 & S2 & A & L0 & L1 & L2). pose proof A as [P0 P1 P2 D0 D1 D2].
  pose proof (perm_all _ _ _ P0 P1 P2) as P. destruct (ar_col _ _ _ A) as (C0 & C1 & C2).
  assert (W1 := vlist_perm _ _ P V).
  unfold is_ref in D0, D1, D2. rewrite L0 in D0; rewrite L1 in D1; rewrite L2 in D2.
  destruct (iso_from_word col H r S0 S1 S2 W1 5 5 5 L0 L1 L2 C0 C1 C2 D0 D1 D2 16 eq_refl) as (t & Q & PQ & T).
  - apply ar_word; auto using fine555. exact U_w555.u_w555. - exact src555.
  - exists t, Q. split; [now rewrite P|exact T].
Qed.
End Split.

Theorem classify col L n : host col -> vlist L -> no3col col L -> len L = n -> n = 15 \/ n = 16 ->
  exists t P, Permutation L P /\ template col P t n.
Proof.
  intros H V N3 E D. destruct L as [|r L]; [destruct D; subst; discriminate|]. cbn [length] in E.
  destruct D as [-> | ->]; [apply classify15_at|apply classify16_at]; auto; lia.
Qed.
