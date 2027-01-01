(* The marked pattern inside the whole colouring, and how the listed formulas exclude it. *)
Require Import List Bool PArith NArith Arith Lia Permutation FMapPositive.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps Cover F1data Edata Cover2 Apply Local.
Require U_w455 U_w545 U_w554.
Import ListNotations.
Local Open Scope N_scope.

(* ---- lexicographic ordering clauses ---- *)
Fixpoint lexle (a b : list N) : bool :=
  match a, b with x :: a', y :: b' => (x <? y) || ((x =? y) && lexle a' b') | _, _ => true end.
Lemma lexle_total a : forall b, lexle a b = false -> lexle b a = true.
Proof.
  induction a as [|x a IH]; intros [|y b]; cbn; try discriminate; auto. intros E.
  apply orb_false_iff in E as [E1 E2]. apply N.ltb_ge in E1. destruct (N.ltb_spec y x); [reflexivity|]. assert (x = y) by lia. subst.
  rewrite N.eqb_refl in *. cbn in *. auto.
Qed.
Section Lex.
Variable col : coloring.
Hypothesis H : host col.
Variable vs : list nat.
Hypothesis V : vlist vs.
Let w := wcol col vs.
Lemma csat_app s a b : csat s (a ++ b) <-> csat s a \/ csat s b.
Proof. unfold csat. rewrite existsb_app, orb_true_iff. tauto. Qed.
Lemma neg_ok u v c : u < len vs -> v < len vs -> u <> v -> c < 4 -> w u v <> c -> csat (sigma w) [neg_lit u v c].
Proof.
  intros. unfold csat. cbn [existsb]. unfold w. rewrite (neg_lit_val col H vs V) by assumption. rewrite orb_false_r. now apply negb_true_iff, N.eqb_neq.
Qed.
Lemma lex_sat u v : u < len vs -> v < len vs -> forall ks pre, (forall k, In k ks -> k < len vs /\ k <> u /\ k <> v) ->
  csat (sigma w) pre \/ lexle (map (fun k => w k u) ks) (map (fun k => w k v) ks) = true ->
  forall c, In c (lex_clauses ks u v pre) -> csat (sigma w) c.
Proof.
  intros Hu Hv. induction ks as [|x ks IH]; intros pre K L c I; [destruct I|]. cbn [lex_clauses] in I.
  destruct (K x (or_introl eq_refl)) as (K1 & K2 & K3). apply in_app_or in I as [I|I].
  - apply in_flat_map in I as (k & Ik & I). apply in_map_iff in I as (l & <- & Il). apply in_colours in Ik. apply in_range in Il.
    apply csat_app. destruct L as [L|L]; [now left|right]. cbn [map lexle] in L.
    change [neg_lit x u k; neg_lit x v l] with ([neg_lit x u k] ++ [neg_lit x v l]). apply csat_app.
    destruct (N.eq_dec (w x u) k) as [E|E]; [|left; apply neg_ok; auto]. right. apply neg_ok; auto; [lia|].
    intros E'. rewrite E, E' in L. destruct (N.ltb_spec k l); [lia|]. destruct (N.eqb_spec k l); [lia|]. discriminate.
  - apply in_flat_map in I as (k & Ik & I). apply in_colours in Ik. revert I. apply IH; [intros; apply K; now right|].
    rewrite csat_app. destruct L as [L|L]; [now left; left|]. cbn [map lexle] in L.
    change [neg_lit x u k; neg_lit x v k] with ([neg_lit x u k] ++ [neg_lit x v k]). rewrite csat_app.
    destruct (N.eq_dec (w x u) k) as [E|E]; [|left; right; left; now apply neg_ok].
    destruct (N.eq_dec (w x v) k) as [E'|E']; [|left; right; right; now apply neg_ok].
    right. rewrite E, E', N.ltb_irrefl, N.eqb_refl in L. exact L.
Qed.
Lemma sorted_sat ks l : (forall k, In k ks -> k < len vs) -> (forall x, In x l -> x < len vs /\ ~ In x ks) ->
  (forall a b l1 l2, l = l1 ++ a :: b :: l2 -> lexle (map (fun k => w k a) ks) (map (fun k => w k b) ks) = true) ->
  forall c, In c (sorted_clauses ks l) -> csat (sigma w) c.
Proof.
  intros K. induction l as [|u l IH]; intros B A c I; [destruct I|]. destruct l as [|v l]; [destruct I|].
  cbn [sorted_clauses] in I. apply in_app_or in I as [I|I].
  - destruct (B u (or_introl eq_refl)) as [B1 B2]. destruct (B v (or_intror (or_introl eq_refl))) as [B3 B4].
    revert I. apply lex_sat; auto.
    + intros k Ik. split; [auto|]. split; intros ->; auto.
    + right. now apply (A u v [] l).
  - revert I. apply IH; [intros; apply B; now right|]. intros a b l1 l2 E. apply (A a b (u :: l1) l2). now rewrite E.
Qed.
End Lex.
Arguments lexle : simpl never.

(* insertion sort by a list of colours *)
Section Sort.
Variable key : nat -> list N.
Fixpoint ins (x : nat) (l : list nat) : list nat :=
  match l with [] => [x] | y :: l' => if lexle (key x) (key y) then x :: l else y :: ins x l' end.
Definition isort (l : list nat) : list nat := fold_right ins [] l.
Definition adjs (l : list nat) : Prop := forall a b l1 l2, l = l1 ++ a :: b :: l2 -> lexle (key a) (key b) = true.
Lemma adjs_cons x y l : lexle (key x) (key y) = true -> adjs (y :: l) -> adjs (x :: y :: l).
Proof. intros E A a b [|z l1] l2 Q; cbn in Q; injection Q as; subst; auto. eapply A. exact H0. Qed.
Lemma adjs_tail x l : adjs (x :: l) -> adjs l.
Proof. intros A a b l1 l2 ->. now apply (A a b (x :: l1) l2). Qed.
Lemma adjs_one x : adjs [x].
Proof. intros a b [|z [|? ?]] l2 Q; discriminate. Qed.
Lemma ins_perm x l : Permutation (x :: l) (ins x l).
Proof. induction l as [|y l IH]; cbn; [reflexivity|]. destruct (lexle _ _); [reflexivity|]. rewrite perm_swap. now constructor. Qed.
Lemma ins_adjs x l : adjs l -> adjs (ins x l).
Proof.
  induction l as [|y l IH]; cbn; intros A; [apply adjs_one|]. destruct (lexle (key x) (key y)) eqn:E; [now apply adjs_cons|].
  apply lexle_total in E. specialize (IH (adjs_tail _ _ A)). destruct l as [|z l]; cbn in *; [apply adjs_cons; auto using adjs_one|].
  destruct (lexle (key x) (key z)) eqn:E2; apply adjs_cons; auto. now apply (A y z [] l).
Qed.
Lemma isort_perm l : Permutation l (isort l).
Proof. induction l as [|x l IH]; cbn; [reflexivity|]. rewrite <- ins_perm. now constructor. Qed.
Lemma isort_adjs l : adjs (isort l).
Proof. induction l as [|x l IH]; cbn; [intros a b [|? ?] l2 Q; discriminate|]. now apply ins_adjs. Qed.
End Sort.

(* ---- the marked pattern ---- *)
Record marked (col : coloring) (r p : nat) (S' R1 R2 Z : list nat) : Prop := {
  mk_r : (r < 60)%nat; mk_p : (p < 60)%nat; mk_rp : r <> p; mk_c : col r p = 3;
  mk_S : vlist S'; mk_Sl : len S' = 14; mk_Sr : ~ In r S'; mk_Sp : ~ In p S'; mk_Sc : forall x, In x S' -> col p x = 3;
  mk_1 : nbrs col r 1 R1; mk_2 : nbrs col r 2 R2;
  mk_i1 : forall x, In x S' -> col r x = 1 -> In x R1; mk_i2 : forall x, In x S' -> col r x = 2 -> In x R2;
  mk_o1 : forall x, In x R1 -> col p x = 3 -> In x S'; mk_o2 : forall x, In x R2 -> col p x = 3 -> In x S';
  mk_Z : vlist Z; mk_Zr : ~ In r Z; mk_Zp : ~ In p Z; mk_Zs : forall z, In z Z -> col p z <> 3;
  mk_Zc : forall z, In z Z -> col r z = 0 \/ col r z = 3 }.

Definition excluded (c : case) (a b e : N) : Prop := unsat (core_formula c) \/ unsat (big_formula c a b e).

Lemma marked_no3 col r p S' R1 R2 Z : host col -> marked col r p S' R1 R2 Z -> no3col col (r :: S') /\ vlist (r :: S').
Proof.
  intros H M. pose proof (mk_S _ _ _ _ _ _ _ M) as [S1 S2]. pose proof (mk_c _ _ _ _ _ _ _ M) as C.
  pose proof S2 as S2'. rewrite Forall_forall in S2'.
  assert (Q : forall x, In x (r :: S') -> (x < 60)%nat /\ p <> x /\ col p x = 3).
  { intros x [<-|I].
    - split; [exact (mk_r _ _ _ _ _ _ _ M)|]. split; [intros E; now apply (mk_rp _ _ _ _ _ _ _ M)|]. now rewrite (h_sym _ H).
    - split; [auto|]. split; [intros ->; now apply (mk_Sp _ _ _ _ _ _ _ M)|]. now apply (mk_Sc _ _ _ _ _ _ _ M). }
  split.
  - intros x y Ix Iy D E. destruct (Q x Ix) as (A1 & A2 & A3), (Q y Iy) as (B1 & B2 & B3).
    apply (h_good _ H p x y); auto; [exact (mk_p _ _ _ _ _ _ _ M)|]. split; congruence.
  - split; constructor; auto; [exact (mk_Sr _ _ _ _ _ _ _ M)|exact (mk_r _ _ _ _ _ _ _ M)].
Qed.
Lemma cl_in' col r L i x : In x (cl col r L i) <-> In x L /\ col r x = i.
Proof. unfold cl. rewrite filter_In, N.eqb_eq. reflexivity. Qed.
Lemma in_firstn {A} n (l : list A) x : In x (firstn n l) -> In x l.
Proof. intros I. rewrite <- (firstn_skipn n l). apply in_or_app. now left. Qed.

Section Big.
Variable col : coloring.
Hypothesis H : host col.
Variables (r p : nat) (S' R1 R2 Z : list nat).
Hypothesis M : marked col r p S' R1 R2 Z.
Variables (c : case) (S0 P1 P2 : list nat).
Hypothesis Mt : matches col r S' R1 R2 c S0 P1 P2.
Hypothesis K0 : 0 < ck c.
Let Vq := S0 ++ P1 ++ P2.
Lemma Vq_len : len Vq = q c.
Proof. destruct Mt as (_ & _ & _ & _ & _ & L0 & L1 & L2 & _). unfold Vq, q. rewrite !app_length. lia. Qed.
Lemma P1_nb x : In x P1 -> In x R1. Proof. destruct Mt as (_ & Q & _). apply Permutation_in. now symmetry. Qed.
Lemma P2_nb x : In x P2 -> In x R2. Proof. destruct Mt as (_ & _ & Q & _). apply Permutation_in. now symmetry. Qed.
Lemma S0_nb x : In x S0 -> In x S' /\ col r x = 0.
Proof. destruct Mt as (Q & _). intros I. apply (Permutation_in _ (Permutation_sym Q)) in I. now apply cl_in' in I. Qed.
Lemma Vq_col x : In x Vq -> r <> x /\ p <> x /\ col r x < 3.
Proof.
  unfold Vq. rewrite !in_app_iff. intros [I|[I|I]].
  - apply S0_nb in I as [I E]. repeat split; [intros <-; now apply (mk_Sr _ _ _ _ _ _ _ M)|intros <-; now apply (mk_Sp _ _ _ _ _ _ _ M)|rewrite E; reflexivity].
  - apply P1_nb in I. destruct (proj2 (mk_1 _ _ _ _ _ _ _ M) x I) as [D E]. repeat split; auto; [|rewrite E; reflexivity].
    intros <-. rewrite (mk_c _ _ _ _ _ _ _ M) in E. discriminate.
  - apply P2_nb in I. destruct (proj2 (mk_2 _ _ _ _ _ _ _ M) x I) as [D E]. repeat split; auto; [|rewrite E; reflexivity].
    intros <-. rewrite (mk_c _ _ _ _ _ _ _ M) in E. discriminate.
Qed.
Lemma P_disj : (forall x, In x S0 -> In x (P1 ++ P2) -> False) /\ (forall x, In x P1 -> In x P2 -> False).
Proof.
  split; intros x I J.
  - apply S0_nb in I as [_ E]. apply in_app_or in J as [J|J]; [apply P1_nb, (proj2 (mk_1 _ _ _ _ _ _ _ M)) in J|apply P2_nb, (proj2 (mk_2 _ _ _ _ _ _ _ M)) in J]; destruct J; congruence.
  - apply P1_nb, (proj2 (mk_1 _ _ _ _ _ _ _ M)) in I. apply P2_nb, (proj2 (mk_2 _ _ _ _ _ _ _ M)) in J. destruct I, J. congruence.
Qed.
Lemma vlist_app_intro A B : vlist A -> vlist B -> (forall x, In x A -> In x B -> False) -> vlist (A ++ B).
Proof.
  intros [A1 A2] [B1 B2] D. split; [|apply Forall_app; now split]. induction A as [|x A IH]; [exact B1|]. cbn. inversion A1; inversion A2; subst.
  constructor; [|apply IH; auto; intros y I J; apply (D y); [now right|exact J]]. intros I. apply in_app_or in I as [I|I]; [contradiction|]. apply (D x); [now left|exact I].
Qed.
Lemma Vq_vlist : vlist Vq.
Proof.
  destruct P_disj as [D1 D2]. destruct Mt as (Q0 & Q1 & Q2 & _).
  apply vlist_app_intro; [|apply vlist_app_intro|]; auto.
  - apply (vlist_perm _ _ Q0). unfold cl. destruct (mk_S _ _ _ _ _ _ _ M) as [X Y]. split; [now apply NoDup_filter|].
    rewrite Forall_forall in *. intros x I. apply filter_In in I as [I _]. auto.
  - apply (vlist_perm _ _ Q1). apply (mk_1 _ _ _ _ _ _ _ M).
  - apply (vlist_perm _ _ Q2). apply (mk_2 _ _ _ _ _ _ _ M).
Qed.
Theorem core_out : unsat (core_formula c) -> False.
Proof.
  intros U. unfold core_formula in U. rewrite <- Vq_len in U. apply (pattern_refuted col H Vq Vq_vlist _ _ U).
  - destruct Mt as (_ & _ & _ & _ & _ & _ & _ & _ & _ & _ & F). exact F.
  - intros d [].
Qed.

Variables A0 B0 E0 : list nat.
Hypothesis VZ : vlist (A0 ++ B0 ++ E0).
Hypothesis IZ : forall x, In x (A0 ++ B0 ++ E0) -> In x Z.
Hypothesis CA : forall x, In x A0 -> col r x = 0.
Hypothesis CB : forall x, In x B0 -> col r x = 3.
Let k1 := fun z => [col (at_ S0 0) z; col p z].
Let k2 := fun z => [col r z; col (at_ S0 0) z; col p z].
Let A := isort k1 A0. Let B := isort k1 B0. Let E := isort k2 E0.
Let vs := Vq ++ p :: r :: A ++ B ++ E.
Let a := len A0. Let b := len B0. Let e := len E0.
Lemma LA : len A = a. Proof. unfold A, a. now rewrite <- (Permutation_length (isort_perm k1 A0)). Qed.
Lemma LB : len B = b. Proof. unfold B, b. now rewrite <- (Permutation_length (isort_perm k1 B0)). Qed.
Lemma LE : len E = e. Proof. unfold E, e. now rewrite <- (Permutation_length (isort_perm k2 E0)). Qed.
Lemma ABE : Permutation (A0 ++ B0 ++ E0) (A ++ B ++ E).
Proof. unfold A, B, E. now rewrite <- !isort_perm. Qed.
Lemma Lvs : len vs = q c + 2 + a + b + e.
Proof. unfold vs. rewrite app_length. cbn [length]. rewrite !app_length. pose proof Vq_len. pose proof LA. pose proof LB. pose proof LE. lia. Qed.
Lemma at_q v : v < q c -> at_ vs v = at_ Vq v. Proof. intros. unfold vs. apply at_app1. rewrite Vq_len. exact H0. Qed.
Lemma at_p : at_ vs (q c) = p.
Proof. unfold vs. rewrite <- Vq_len. replace (len Vq) with (len Vq + 0) by lia. now rewrite at_app2. Qed.
Lemma at_r : at_ vs (q c + 1) = r. Proof. unfold vs. rewrite <- Vq_len. now rewrite at_app2. Qed.
Lemma at_rest i : at_ vs (q c + 2 + i) = at_ (A ++ B ++ E) i.
Proof.
  unfold vs. rewrite <- Vq_len, <- N.add_assoc, at_app2. unfold at_. replace (N.to_nat (2 + i)) with (S (S (N.to_nat i))) by lia. reflexivity.
Qed.
Lemma at_A i : i < a -> at_ vs (q c + 2 + i) = at_ A i /\ In (at_ A i) A0.
Proof.
  intros Hi. rewrite at_rest, at_app1 by (rewrite LA; exact Hi). split; [reflexivity|].
  apply (Permutation_in _ (Permutation_sym (isort_perm k1 A0))). apply at_in. fold A. rewrite LA. exact Hi.
Qed.
Lemma at_B i : i < b -> at_ vs (q c + 2 + a + i) = at_ B i /\ In (at_ B i) B0.
Proof.
  intros Hi. replace (q c + 2 + a + i) with (q c + 2 + (a + i)) by lia. rewrite at_rest, <- LA, at_app2, at_app1 by (rewrite LB; exact Hi). split; [reflexivity|].
  apply (Permutation_in _ (Permutation_sym (isort_perm k1 B0))). apply at_in. fold B. rewrite LB. exact Hi.
Qed.
Lemma at_E i : i < e -> at_ vs (q c + 2 + a + b + i) = at_ E i /\ In (at_ E i) E0.
Proof.
  intros Hi. replace (q c + 2 + a + b + i) with (q c + 2 + (a + (b + i))) by lia. rewrite at_rest, <- LA, at_app2, <- LB, at_app2. split; [reflexivity|].
  apply (Permutation_in _ (Permutation_sym (isort_perm k2 E0))). apply at_in. fold E. rewrite LE. exact Hi.
Qed.
Lemma Z_of x : In x A0 \/ In x B0 \/ In x E0 -> r <> x /\ p <> x /\ col p x <> 3 /\ (col r x = 0 \/ col r x = 3) /\ (x < 60)%nat.
Proof.
  intros I. assert (J : In x Z) by (apply IZ; rewrite !in_app_iff; tauto). destruct (mk_Z _ _ _ _ _ _ _ M) as [_ F]. rewrite Forall_forall in F.
  repeat split; auto; [intros <-; now apply (mk_Zr _ _ _ _ _ _ _ M)|intros <-; now apply (mk_Zp _ _ _ _ _ _ _ M)|now apply (mk_Zs _ _ _ _ _ _ _ M)|now apply (mk_Zc _ _ _ _ _ _ _ M)].
Qed.
Lemma Z_not_Vq x : In x A0 \/ In x B0 \/ In x E0 -> In x Vq -> False.
Proof.
  intros I J. destruct (Z_of x I) as (_ & _ & N3 & C & _). destruct (Vq_col x J) as (_ & _ & L). unfold Vq in J. rewrite !in_app_iff in J.
  destruct C as [C|C]; [|rewrite C in L; discriminate]. destruct J as [J|[J|J]].
  - apply S0_nb in J as [J _]. now apply N3, (mk_Sc _ _ _ _ _ _ _ M).
  - apply P1_nb, (proj2 (mk_1 _ _ _ _ _ _ _ M)) in J. destruct J; congruence.
  - apply P2_nb, (proj2 (mk_2 _ _ _ _ _ _ _ M)) in J. destruct J; congruence.
Qed.
Lemma vs_vlist : vlist vs.
Proof.
  unfold vs. assert (R : forall x, In x (A ++ B ++ E) -> In x A0 \/ In x B0 \/ In x E0).
  { intros x I. apply (Permutation_in _ (Permutation_sym ABE)) in I. now rewrite !in_app_iff in I. }
  apply vlist_app_intro; [apply Vq_vlist| |].
  - pose proof (vlist_perm _ _ ABE VZ) as [X Y]. split; [constructor; [|constructor; [|exact X]]|constructor; [exact (mk_p _ _ _ _ _ _ _ M)|constructor; [exact (mk_r _ _ _ _ _ _ _ M)|exact Y]]].
    + intros [E1|I]; [now apply (mk_rp _ _ _ _ _ _ _ M)|]. apply R, Z_of in I. tauto.
    + intros I. apply R, Z_of in I. tauto.
  - intros x I [<-|[<-|J]]; [apply Vq_col in I; tauto|apply Vq_col in I; tauto|]. apply (Z_not_Vq x); auto.
Qed.

Definition wv := wcol col vs.
Lemma fact_mk u v k bb : u < len vs -> v < len vs -> at_ vs u <> at_ vs v -> k < 4 -> (col (at_ vs u) (at_ vs v) =? k) = bb -> fact_in col vs (F u v k bb).
Proof. intros. unfold fact_in. cbn [fu fv fc fb]. repeat split; auto. intros ->. contradiction. Qed.
Lemma in_shift o k v : In v (map (N.add o) (range k)) -> exists i, i < k /\ v = o + i.
Proof. intros I. apply in_map_iff in I as (i & <- & I). apply in_range in I. eauto. Qed.
Lemma region v : v < q c -> In (at_ vs v) Vq /\ col r (at_ vs v) = (if v <? o1 c then 0 else if v <? o2 c then 1 else 2) /\
  (memN v (s0 c ++ s1 c ++ s2 c) = (col (at_ vs v) p =? 3)).
Proof.
  intros Hv. rewrite at_q by exact Hv. pose proof Mt as (Q0 & Q1 & Q2 & Q3 & Q4 & L0 & L1 & L2 & X1 & X2 & _).
  split; [apply at_in; rewrite Vq_len; exact Hv|].
  assert (MI : forall x l, memN x l = true <-> In x l).
  { intros x l. unfold memN. rewrite existsb_exists. split; [intros (y & I & Y); apply N.eqb_eq in Y; now subst|intros I; exists x; split; [exact I|apply N.eqb_refl]]. }
  assert (Bo : forall P : Prop, forall bb, (bb = true <-> P) -> forall x, (x = 3 <-> P) -> bb = (x =? 3)).
  { intros P bb X x Y. destruct bb; destruct (N.eqb_spec x 3); auto; [exfalso; tauto|]. exfalso. assert (HP : P) by tauto. destruct X as [_ X]. discriminate (X HP). }
  unfold q in Hv. assert (Si : forall x, In x S0 -> In x S') by (intros x I; now apply S0_nb in I).
  destruct (N.ltb_spec v (o1 c)) as [G1|G1]; unfold o1, o2 in *.
  - assert (Ev : at_ Vq v = at_ S0 v) by (unfold Vq; apply at_app1; lia).
    assert (Iv : In (at_ S0 v) S0) by (apply at_in; lia). rewrite Ev. split; [now apply S0_nb in Iv|].
    apply (Bo True); [|]. { rewrite MI, !in_app_iff. unfold s0. rewrite in_range. tauto. }
    split; [auto|]. intros _. rewrite (h_sym _ H). apply (mk_Sc _ _ _ _ _ _ _ M). auto.
  - destruct (N.ltb_spec v (ck c + cn1 c)) as [G2|G2].
    + assert (Ev : at_ Vq v = at_ P1 (v - ck c)). { unfold Vq. replace v with (len S0 + (v - ck c)) at 1 by lia. rewrite at_app2. apply at_app1. lia. }
      assert (Iv : In (at_ P1 (v - ck c)) P1) by (apply at_in; lia). rewrite Ev. pose proof (proj2 (mk_1 _ _ _ _ _ _ _ M) _ (P1_nb _ Iv)) as [D1 D2].
      split; [exact D2|]. apply (Bo (In (v - ck c) (cS1 c))).
      * rewrite MI, !in_app_iff. unfold s0, s1, s2, o1, o2. rewrite in_range, !in_map_iff. split.
        -- intros [I|[(x & <- & I)|(x & <- & I)]]; [lia| |exfalso; specialize (X2 _ I); lia]. now replace (ck c + x - ck c) with x by lia.
        -- intros I. right. left. exists (v - ck c). split; [lia|exact I].
      * rewrite (h_sym _ H). split.
        -- intros C3. assert (J : In (at_ P1 (v - ck c)) (cl col r S' 1)) by (apply cl_in'; split; [|exact D2]; apply (mk_o1 _ _ _ _ _ _ _ M); [now apply P1_nb|exact C3]).
           apply (Permutation_in _ Q3) in J. apply in_map_iff in J as (x & Ex & J). apply at_inj in Ex; [now subst| | |].
           ++ pose proof Vq_vlist as VV. unfold Vq in VV. apply vlist_app in VV as (_ & VV & _). apply vlist_app in VV as ([VV _] & _). exact VV.
           ++ specialize (X1 _ J). lia. ++ lia.
        -- intros I. apply (mk_Sc _ _ _ _ _ _ _ M). assert (J : In (at_ P1 (v - ck c)) (cl col r S' 1)) by (apply (Permutation_in _ (Permutation_sym Q3)); now apply in_map).
           now apply cl_in' in J.
    + assert (Ev : at_ Vq v = at_ P2 (v - (ck c + cn1 c))).
      { unfold Vq. replace v with (len S0 + (len P1 + (v - (ck c + cn1 c)))) at 1 by lia. now rewrite !at_app2. }
      set (y := v - (ck c + cn1 c)) in *.
      assert (Iv : In (at_ P2 y) P2) by (apply at_in; lia). rewrite Ev. pose proof (proj2 (mk_2 _ _ _ _ _ _ _ M) _ (P2_nb _ Iv)) as [D1 D2].
      split; [exact D2|]. apply (Bo (In y (cS2 c))).
      * rewrite MI, !in_app_iff. unfold s0, s1, s2, o1, o2. rewrite in_range, !in_map_iff. split.
        -- intros [I|[(x & <- & I)|(x & Ex & I)]]; [lia|exfalso; specialize (X1 _ I); lia|]. unfold y. now replace (v - (ck c + cn1 c)) with x by lia.
        -- intros I. right. right. exists y. split; [unfold y; lia|exact I].
      * rewrite (h_sym _ H). split.
        -- intros C3. assert (J : In (at_ P2 y) (cl col r S' 2)) by (apply cl_in'; split; [|exact D2]; apply (mk_o2 _ _ _ _ _ _ _ M); [now apply P2_nb|exact C3]).
           apply (Permutation_in _ Q4) in J. apply in_map_iff in J as (x & Ex & J). apply at_inj in Ex; [now subst| | |].
           ++ pose proof Vq_vlist as VV. unfold Vq in VV. apply vlist_app in VV as (_ & VV & _). apply vlist_app in VV as (_ & [VV _] & _). exact VV.
           ++ specialize (X2 _ J). lia. ++ unfold y; lia.
        -- intros I. apply (mk_Sc _ _ _ _ _ _ _ M). assert (J : In (at_ P2 y) (cl col r S' 2)) by (apply (Permutation_in _ (Permutation_sym Q4)); now apply in_map).
           now apply cl_in' in J.
Qed.

Theorem big_facts_ok : Forall (fact_in col vs) (big_facts c a b e).
Proof.
  pose proof Lvs as L. unfold big_facts. rewrite !Forall_app. 
  assert (Rg : forall v, v < q c -> r <> at_ vs v /\ p <> at_ vs v) by (intros v Hv; destruct (region v Hv) as [I _]; apply Vq_col in I; tauto).
  assert (Q1 : forall v, In v (map (N.add (q c + 2)) (range a)) -> v < len vs /\ In (at_ vs v) A0).
  { intros v I. apply in_shift in I as (i & Hi & ->). destruct (at_A i Hi) as [-> J]. split; [lia|exact J]. }
  assert (Q2 : forall v, In v (map (N.add (q c + 2 + a)) (range b)) -> v < len vs /\ In (at_ vs v) B0).
  { intros v I. apply in_shift in I as (i & Hi & ->). destruct (at_B i Hi) as [-> J]. split; [lia|exact J]. }
  assert (Q3 : forall v, In v (map (N.add (q c + 2 + a + b)) (range e)) -> v < len vs /\ In (at_ vs v) E0).
  { intros v I. apply in_shift in I as (i & Hi & ->). destruct (at_E i Hi) as [-> J]. split; [lia|exact J]. }
  split; [|split; [|split; [|constructor; [|rewrite !Forall_app; split; [|split; [|split]]]]]].
  - destruct Mt as (_ & _ & _ & _ & _ & _ & _ & _ & _ & _ & F). apply Forall_forall. intros f I. rewrite Forall_forall in F. unfold vs, Vq. apply fact_in_app. now apply F.
  - apply Forall_forall. intros f I. apply in_map_iff in I as (v & <- & I). apply in_range in I. destruct (region v I) as (I1 & I2 & I3).
    apply fact_mk; try lia; [|rewrite at_p; now rewrite I3]. rewrite at_p. intros X. now apply (proj2 (Rg v I)).
  - apply Forall_forall. intros f I. apply in_map_iff in I as (v & <- & I). assert (J : v < len vs /\ (In (at_ vs v) A0 \/ In (at_ vs v) B0 \/ In (at_ vs v) E0)).
    { apply in_app_or in I as [I|I]; [apply Q1 in I; tauto|apply in_app_or in I as [I|I]; [apply Q2 in I|apply Q3 in I]; tauto]. }
    destruct J as [J1 J2]. destruct (Z_of _ J2) as (Z1 & Z2 & Z3 & Z4 & Z5). apply fact_mk; try lia; rewrite at_p; [exact Z2|now apply N.eqb_neq].
  - apply fact_mk; try lia; rewrite at_p, at_r; [intros X; now apply (mk_rp _ _ _ _ _ _ _ M)|]. rewrite (h_sym _ H), (mk_c _ _ _ _ _ _ _ M). reflexivity.
  - apply Forall_forall. intros f I. apply in_map_iff in I as (v & <- & I). apply in_range in I. destruct (region v I) as (I1 & I2 & I3).
    apply fact_mk; try lia; rewrite ?at_r. + intros X. now apply (proj1 (Rg v I)). + destruct (v <? o1 c), (v <? o2 c); lia. + rewrite (h_sym _ H), I2. apply N.eqb_refl.
  - apply Forall_forall. intros f I. apply in_map_iff in I as (v & <- & I). apply Q1 in I as [J1 J2]. destruct (Z_of _ (or_introl J2)) as (Z1 & _).
    apply fact_mk; try lia; rewrite at_r; [exact Z1|]. now rewrite CA.
  - apply Forall_forall. intros f I. apply in_map_iff in I as (v & <- & I). apply Q2 in I as [J1 J2]. destruct (Z_of _ (or_intror (or_introl J2))) as (Z1 & _).
    apply fact_mk; try lia; rewrite at_r; [exact Z1|]. now rewrite CB.
  - apply Forall_forall. intros f I. apply in_flat_map in I as (v & I & J). apply Q3 in I as [J1 J2]. destruct (Z_of _ (or_intror (or_intror J2))) as (Z1 & _ & _ & Z4 & _).
    destruct J as [<-|[<-|[]]]; apply fact_mk; try lia; rewrite at_r; auto; apply N.eqb_neq; destruct Z4; lia.
Qed.
Lemma map_split {X Y} (f : X -> Y) l l1 x y l2 g : map f l = g -> l = l1 ++ x :: y :: l2 -> g = map f l1 ++ f x :: f y :: map f l2.
Proof. intros <- ->. now rewrite map_app. Qed.
Lemma block_map o k L : len L = k -> (forall i, i < k -> at_ vs (o + i) = at_ L i) -> map (at_ vs) (map (N.add o) (range k)) = L.
Proof.
  intros HL A1. rewrite map_map. rewrite <- (map_at_range L), HL. apply map_ext_in. intros i I. apply in_range in I. auto.
Qed.
Theorem big_order_ok d : In d (big_order c a b e) -> csat (sigma wv) d.
Proof.
  pose proof Lvs as L. unfold big_order. intros I.
  assert (K : at_ vs 0 = at_ S0 0). { rewrite at_q by (unfold q; lia). unfold Vq. apply at_app1. destruct Mt as (_ & _ & _ & _ & _ & L0 & _). lia. }
  apply in_app_or in I as [I|I]; [|apply in_app_or in I as [I|I]]; revert I.
  - apply (sorted_sat col H vs vs_vlist [0; q c]).
    + intros k [<-|[<-|[]]]; unfold q in *; lia.
    + intros x Ix. apply in_shift in Ix as (i & Hi & ->). split; [lia|]. intros [X|[X|[]]]; unfold q in *; lia.
    + intros x y l1 l2 El. pose proof (block_map (q c + 2) a A LA (fun i Hi => proj1 (at_A i Hi))) as Bm.
      pose proof (map_split _ _ _ _ _ _ _ Bm El) as Sp. apply (isort_adjs k1 A0) in Sp. unfold k1 in Sp. unfold wcol. cbn [map]. now rewrite K, at_p.
  - apply (sorted_sat col H vs vs_vlist [0; q c]).
    + intros k [<-|[<-|[]]]; unfold q in *; lia.
    + intros x Ix. apply in_shift in Ix as (i & Hi & ->). split; [lia|]. intros [X|[X|[]]]; unfold q in *; lia.
    + intros x y l1 l2 El. pose proof (block_map (q c + 2 + a) b B LB (fun i Hi => proj1 (at_B i Hi))) as Bm.
      pose proof (map_split _ _ _ _ _ _ _ Bm El) as Sp. apply (isort_adjs k1 B0) in Sp. unfold k1 in Sp. unfold wcol. cbn [map]. now rewrite K, at_p.
  - apply (sorted_sat col H vs vs_vlist [q c + 1; 0; q c]).
    + intros k [<-|[<-|[<-|[]]]]; unfold q in *; lia.
    + intros x Ix. apply in_shift in Ix as (i & Hi & ->). split; [lia|]. intros [X|[X|[X|[]]]]; unfold q in *; lia.
    + intros x y l1 l2 El. pose proof (block_map (q c + 2 + a + b) e E LE (fun i Hi => proj1 (at_E i Hi))) as Bm.
      pose proof (map_split _ _ _ _ _ _ _ Bm El) as Sp. apply (isort_adjs k2 E0) in Sp. unfold k2 in Sp. unfold wcol. cbn [map]. now rewrite K, at_p, at_r.
Qed.
Theorem big_out : unsat (big_formula c a b e) -> False.
Proof.
  intros U. unfold big_formula in U. rewrite <- Lvs in U.
  exact (pattern_refuted col H vs vs_vlist _ _ U big_facts_ok big_order_ok).
Qed.
End Big.

(* picking a vertices of colour 0, b of colour 3 and e more from Z *)
Definition count (f : nat -> bool) (l : list nat) : N := len (filter f l).
Lemma pick (f g : nat -> bool) Z a b e : NoDup Z -> (forall z, In z Z -> f z = negb (g z)) -> a <= count f Z -> b <= count g Z -> a + b + e <= len Z ->
  exists A0 B0 E0, NoDup (A0 ++ B0 ++ E0) /\ (forall x, In x (A0 ++ B0 ++ E0) -> In x Z) /\ (forall x, In x A0 -> f x = true) /\
    (forall x, In x B0 -> g x = true) /\ len A0 = a /\ len B0 = b /\ len E0 = e.
Proof.
  intros ND C Ha Hb He. unfold count in *.
  assert (P : Permutation Z (filter f Z ++ filter g Z)).
  { clear -C. induction Z as [|z Z IH]; [reflexivity|]. cbn. rewrite (C z (or_introl eq_refl)). assert (IH' := IH (fun x I => C x (or_intror I))).
    destruct (g z); cbn; [rewrite <- Permutation_middle|]; now constructor. }
  set (F := filter f Z) in *. set (G := filter g Z) in *.
  set (na := N.to_nat a). set (nb := N.to_nat b). set (ne := N.to_nat e).
  exists (firstn na F), (firstn nb G), (firstn ne (skipn na F ++ skipn nb G)).
  assert (P2 : Permutation Z ((firstn na F ++ firstn nb G ++ firstn ne (skipn na F ++ skipn nb G)) ++ skipn ne (skipn na F ++ skipn nb G))).
  { rewrite P. rewrite <- (firstn_skipn na F) at 1. rewrite <- (firstn_skipn nb G) at 1. rewrite <- !app_assoc. apply Permutation_app_head.
    rewrite (firstn_skipn ne). rewrite Permutation_app_swap_app. reflexivity. }
  assert (LZ : length Z = (length F + length G)%nat) by (rewrite (Permutation_length P), app_length; reflexivity).
  assert (ND2 := Permutation_NoDup P2 ND).
  split; [now apply NoDup_app_remove_r in ND2|]. split.
  - intros x I. apply (Permutation_in _ (Permutation_sym P2)). apply in_or_app. now left.
  - split; [intros x I; apply in_firstn, filter_In in I; tauto|]. split; [intros x I; apply in_firstn, filter_In in I; tauto|].
    rewrite !firstn_length, !app_length, !skipn_length. unfold na, nb, ne in *. lia.
Qed.

Lemma len_map {A B} (f : A -> B) l : len (map f l) = len l.
Proof. now rewrite map_length. Qed.
Lemma shape_word col : host col -> forall r S', vlist (r :: S') -> no3col col (r :: S') -> forall S0 S1 S2 k0 k1 k2,
  arranged col r S' S0 S1 S2 -> len S0 = k0 -> len S1 = k1 -> len S2 = k2 -> good_shape k0 k1 k2 ->
  In (the_word col S0 S1 S2 k0 k1 k2) (words (k0,k1,k2)).
Proof.
  intros H r S' V N3 S0 S1 S2 k0 k1 k2 A L0 L1 L2 [(E0 & E1 & E2)|[(E0 & E1 & E2)|(E0 & E1 & E2)]]; subst k0 k1 k2; rewrite E0, E1, E2 in *.
  - exact (ar_word col H r S' V N3 S0 S1 S2 4 5 5 A E0 E1 E2 U_w455.u_w455 fine455).
  - exact (ar_word col H r S' V N3 S0 S1 S2 5 4 5 A E0 E1 E2 U_w545.u_w545 fine545).
  - exact (ar_word col H r S' V N3 S0 S1 S2 5 5 4 A E0 E1 E2 U_w554.u_w554 fine554).
Qed.

(* ---- a marked pattern is impossible once the cases of its family are excluded ---- *)
Definition groups_fine (n1 n2 : N) (Gs : list group) : Prop :=
  forall G, In G Gs -> let '((_,_,sh),_,_) := G in group_ok n1 n2 (words sh) G = true.
Definition family_out (n1 n2 : N) (Gs : list group) (tier : case -> N * N * N) : Prop :=
  forall c, In c (flat_map (cases_of n1 n2) Gs) -> let '(a,b,e) := tier c in excluded c a b e.
Definition room (col : coloring) (r : nat) (Z : list nat) (k : N) (tier : case -> N * N * N) : Prop :=
  forall c, ck c = k -> let '(a,b,e) := tier c in
     a <= count (fun z => col r z =? 0) Z /\ b <= count (fun z => col r z =? 3) Z /\ a + b + e <= len Z.

Theorem normal_false col r p S' R1 R2 Z n1 n2 Gs (tier : case -> N * N * N) t1 t2 S0 P1 P2 q1 q2 :
  host col -> marked col r p S' R1 R2 Z -> normal col r S' R1 R2 t1 t2 n1 n2 S0 P1 P2 q1 q2 -> good_shape (len S0) (len q1) (len q2) ->
  present Gs t1 t2 (len S0,len q1,len q2) q1 q2 = true -> groups_fine n1 n2 Gs -> family_out n1 n2 Gs tier ->
  room col r Z (len S0) tier -> False.
Proof.
  intros H M Nm Sh Pr Gk Ex Tr. destruct (marked_no3 _ _ _ _ _ _ _ H M) as [N3 V].
  assert (Lk : len S0 = len (cl col r S' 0)) by (pose proof (Permutation_length (ar0 _ _ _ _ _ _ (nm_a _ _ _ _ _ _ _ _ _ _ _ _ _ _ Nm))); lia).
  assert (W := shape_word col H r S' V N3 S0 _ _ (len S0) (len q1) (len q2) (nm_a _ _ _ _ _ _ _ _ _ _ _ _ _ _ Nm) eq_refl (len_map _ _) (len_map _ _) Sh).
  destruct (to_case col r S' R1 R2 t1 t2 n1 n2 S0 P1 P2 q1 q2 Gs H V N3 (proj1 (mk_1 _ _ _ _ _ _ _ M)) (proj1 (mk_2 _ _ _ _ _ _ _ M)) Nm W Pr Gk)
    as (c & S0' & P1' & P2' & Ic & Mt).
  assert (Kc : ck c = len S0).
  { pose proof Mt as (Q0 & _ & _ & _ & _ & L0 & _). apply Permutation_length in Q0. lia. }
  assert (K0 : 0 < ck c) by (rewrite Kc; unfold good_shape in Sh; lia).
  specialize (Ex c Ic). specialize (Tr c Kc). destruct (tier c) as [[a b] e]. destruct Tr as (T1 & T2 & T3). destruct Ex as [U|U].
  - exact (core_out col H r p S' R1 R2 Z M c S0' P1' P2' Mt K0 U).
  - destruct (pick (fun z => col r z =? 0) (fun z => col r z =? 3) Z a b e (proj1 (mk_Z _ _ _ _ _ _ _ M))) as (A0 & B0 & E0 & X1 & X2 & X3 & X4 & X5 & X6 & X7); auto.
    { intros z I. destruct (mk_Zc _ _ _ _ _ _ _ M z I) as [-> | ->]; reflexivity. }
    assert (VZ : vlist (A0 ++ B0 ++ E0)).
    { split; [exact X1|]. apply Forall_forall. intros x I. apply X2 in I. destruct (mk_Z _ _ _ _ _ _ _ M) as [_ F]. rewrite Forall_forall in F. auto. }
    rewrite <- X5, <- X6, <- X7 in U.
    apply (big_out col H r p S' R1 R2 Z M c S0' P1' P2' Mt K0 A0 B0 E0 VZ X2); auto; intros x I; apply N.eqb_eq; auto.
Qed.

Definition all_present (Gs : list group) (n1 n2 : N) (shs : list shape) : bool :=
  forallb (fun t1 => forallb (fun t2 => forallb (fun '(k0,k1,k2) => forallb (fun q1 => forallb (fun q2 => present Gs t1 t2 (k0,k1,k2) q1 q2)
    (reps t2 n2 k2)) (reps t1 n1 k1)) shs) [false;true]) [false;true].
Lemma all_present_in Gs n1 n2 shs t1 t2 k0 k1 k2 q1 q2 : all_present Gs n1 n2 shs = true -> In (k0,k1,k2) shs ->
  In q1 (reps t1 n1 k1) -> In q2 (reps t2 n2 k2) -> present Gs t1 t2 (k0,k1,k2) q1 q2 = true.
Proof.
  unfold all_present. intros A I I1 I2. rewrite forallb_forall in A. specialize (A t1 ltac:(destruct t1; cbn; auto)).
  rewrite forallb_forall in A. specialize (A t2 ltac:(destruct t2; cbn; auto)). rewrite forallb_forall in A. specialize (A _ I). cbv beta iota in A.
  rewrite forallb_forall in A. specialize (A _ I1). rewrite forallb_forall in A. exact (A _ I2).
Qed.
Definition shapes3 : list shape := [(4,5,5);(5,4,5);(5,5,4)].
Theorem marked_false col r p S' R1 R2 Z n1 n2 Gs (tier : case -> N * N * N) :
  host col -> marked col r p S' R1 R2 Z -> len R1 = n1 -> len R2 = n2 -> (n1 = 15 \/ n1 = 16) -> (n2 = 15 \/ n2 = 16) ->
  all_present Gs n1 n2 shapes3 = true -> groups_fine n1 n2 Gs -> family_out n1 n2 Gs tier ->
  room col r Z (len (cl col r S' 0)) tier -> False.
Proof.
  intros H M L1 L2 N1 N2 Pr Gk Ex Tr. destruct (marked_no3 _ _ _ _ _ _ _ H M) as [N3 V].
  destruct (to_normal col H r S' R1 R2 n1 n2 V N3 (mk_Sl _ _ _ _ _ _ _ M) (mk_1 _ _ _ _ _ _ _ M) (mk_2 _ _ _ _ _ _ _ M) L1 L2 N1 N2
    (mk_i1 _ _ _ _ _ _ _ M) (mk_i2 _ _ _ _ _ _ _ M)) as (t1 & t2 & S0 & P1 & P2 & q1 & q2 & Nm & Sh).
  assert (Lk : len S0 = len (cl col r S' 0)) by (pose proof (Permutation_length (ar0 _ _ _ _ _ _ (nm_a _ _ _ _ _ _ _ _ _ _ _ _ _ _ Nm))); lia).
  rewrite <- Lk in Tr. eapply (normal_false col r p S' R1 R2 Z n1 n2 Gs tier); eauto.
  apply (all_present_in _ _ _ _ _ _ _ _ _ _ _ Pr); [|exact (nm_r1 _ _ _ _ _ _ _ _ _ _ _ _ _ _ Nm)|exact (nm_r2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ Nm)].
  destruct Sh as [(-> & -> & ->)|[(-> & -> & ->)|(-> & -> & ->)]]; cbn; auto.
Qed.

(* the symmetric family: both foreign groups have 15 vertices, and the two colours may be exchanged *)
Lemma marked_swap col r p S' R1 R2 Z : marked col r p S' R1 R2 Z -> marked (cperm sw col) r p S' R2 R1 Z.
Proof.
  intros [? ? ? C ? ? ? ? Sc [V1 N1'] [V2 N2'] I1 I2 O1 O2 ? ? ? Zs Zc]. unfold cperm. constructor; auto.
  - now rewrite C. - intros x I. now rewrite Sc.
  - split; [exact V2|]. intros x I. destruct (N2' x I) as [D ->]. auto.
  - split; [exact V1|]. intros x I. destruct (N1' x I) as [D ->]. auto.
  - intros x I E. apply sw_eq in E. auto. - intros x I E. apply sw_eq in E. auto.
  - intros x I E. apply sw_eq in E. auto. - intros x I E. apply sw_eq in E. auto.
  - intros z I E. apply sw_eq in E. now apply (Zs z I). - intros z I. destruct (Zc z I) as [-> | ->]; auto.
Qed.
Definition sym_present (Gs : list group) (n : N) (k0 k1 : N) : bool :=
  forallb (fun t1 => forallb (fun t2 => forallb (fun q1 => forallb (fun q2 => present Gs t1 t2 (k0,k1,k1) q1 q2 || present Gs t2 t1 (k0,k1,k1) q2 q1)
    (reps t2 n k1)) (reps t1 n k1)) [false;true]) [false;true].
Theorem marked_false_sym col r p S' R1 R2 Z n Gs (tier : case -> N * N * N) :
  host col -> marked col r p S' R1 R2 Z -> len R1 = n -> len R2 = n -> (n = 15 \/ n = 16) -> len (cl col r S' 0) = 4 ->
  sym_present Gs n 4 5 = true -> groups_fine n n Gs -> family_out n n Gs tier -> room col r Z 4 tier -> False.
Proof.
  intros H M L1 L2 N1 K4 Pr Gk Ex Tr. destruct (marked_no3 _ _ _ _ _ _ _ H M) as [N3 V].
  destruct (to_normal col H r S' R1 R2 n n V N3 (mk_Sl _ _ _ _ _ _ _ M) (mk_1 _ _ _ _ _ _ _ M) (mk_2 _ _ _ _ _ _ _ M) L1 L2 N1 N1
    (mk_i1 _ _ _ _ _ _ _ M) (mk_i2 _ _ _ _ _ _ _ M)) as (t1 & t2 & S0 & P1 & P2 & q1 & q2 & Nm & Sh).
  assert (Lk : len S0 = 4) by (pose proof (Permutation_length (ar0 _ _ _ _ _ _ (nm_a _ _ _ _ _ _ _ _ _ _ _ _ _ _ Nm))); lia).
  assert (K : len q1 = 5 /\ len q2 = 5) by (unfold good_shape in Sh; lia). destruct K as [K1 K2].
  pose proof (nm_r1 _ _ _ _ _ _ _ _ _ _ _ _ _ _ Nm) as J1. pose proof (nm_r2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ Nm) as J2. rewrite K1 in J1. rewrite K2 in J2.
  assert (Pr' : present Gs t1 t2 (4,5,5) q1 q2 || present Gs t2 t1 (4,5,5) q2 q1 = true).
  { unfold sym_present in Pr. rewrite forallb_forall in Pr. specialize (Pr t1 ltac:(destruct t1; cbn; auto)). rewrite forallb_forall in Pr.
    specialize (Pr t2 ltac:(destruct t2; cbn; auto)). rewrite forallb_forall in Pr. specialize (Pr _ J1). rewrite forallb_forall in Pr. exact (Pr _ J2). }
  apply orb_true_iff in Pr' as [Pr'|Pr'].
  - apply (normal_false col r p S' R1 R2 Z n n Gs tier t1 t2 S0 P1 P2 q1 q2 H M Nm Sh); auto; rewrite ?Lk, ?K1, ?K2; auto.
  - destruct (normal_swap col r S' R1 R2 t1 t2 n n S0 P1 P2 q1 q2 H V N3 (mk_Sl _ _ _ _ _ _ _ M) Nm) as (S0' & Nm' & L0').
    apply (normal_false (cperm sw col) r p S' R2 R1 Z n n Gs tier t2 t1 S0' P2 P1 q2 q1 (host_perm _ _ sw_perm H) (marked_swap _ _ _ _ _ _ _ M) Nm').
    + rewrite L0', Lk, K1, K2. left. auto.
    + rewrite L0', Lk, K1, K2. exact Pr'. + exact Gk. + exact Ex.
    + rewrite L0', Lk. intros c E. specialize (Tr c E). destruct (tier c) as [[a b] e].
      assert (Q : forall i, i = 0 \/ i = 3 -> count (fun z => cperm sw col r z =? i) Z = count (fun z => col r z =? i) Z).
      { intros i Hi. unfold count. do 2 f_equal. apply filter_ext. intros z. unfold cperm. destruct (N.eqb_spec (col r z) i) as [->|D].
        - apply N.eqb_eq. destruct Hi as [-> | ->]; reflexivity. - apply N.eqb_neq. intros X. apply sw_eq in X. apply D. rewrite X. destruct Hi as [-> | ->]; reflexivity. }
      rewrite !Q by auto. exact Tr.
Qed.
