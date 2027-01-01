(* A witness satisfies every clause of its block. *)
Require Import List Bool PArith NArith Arith Lia Permutation FMapPositive.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps Cover Cover2 Apply Local Ticket Deg Pair2 Chart Bal BalSat BalEmb.
Import ListNotations.
Local Open Scope N_scope.

Lemma nth_error_map_tables {A} (f : table -> A) k d : k < 6 -> nth (N.to_nat k) (map f tables) d = f (tabof k).
Proof. intros Hk. unfold tabof. rewrite (nth_indep _ d (f dT)) by (rewrite map_length; change (length tables) with 6%nat; lia). apply map_nth. Qed.
Lemma tcol_lt3 t x y : tcol t x y < 3.
Proof.
  unfold tcol. destruct (memN (N.lxor x y) [1;8;10;12;15]); [|destruct (memN (N.lxor x y) [2;3;7;11;13])];
    match goal with |- (if ?b then _ else _) < _ => destruct b end; reflexivity.
Qed.
Lemma pal_lt4 o x : x < 3 -> pal o x < 4.
Proof. intros. unfold pal. destruct (x <? o); lia. Qed.

Section Block.
Variable col : coloring.
Hypothesis H : host col.
Variable vs : list nat.
Variable n : N.
Let w := wcol col vs.
Variable m : PM.t N.
Hypothesis Km : forall u v c, u < n -> v < n -> known m u v = Some c -> w u v = c.
Variables (b u o : N) (A W : list N).
Hypothesis LA : len A = 5.
Hypothesis LW : len W <= 26.
Hypothesis ND : NoDup (u :: A ++ W).
Hypothesis BD : forall v, In v (u :: A ++ W) -> v < n.
Hypothesis Ho : o < 4.
Variables (k0 : N) (rho : N -> N).
Hypothesis Wt : witness col vs u o A W k0 rho.
Variable s : val.
Hypothesis s_var : forall u v c, u < v -> v < n -> c < 4 -> s (var u v c) = (w u v =? c).
Hypothesis s_tab : forall k, k < 6 -> s (tabv b k) = (k0 =? k).
Hypothesis s_role : forall i j, i < 26 -> j < 11 -> s (role b i j) = (rho i =? j).
Lemma w_sym x y : w x y = w y x. Proof. apply (h_sym _ H). Qed.
Lemma w_lt x y : w x y < 4. Proof. apply (h_rng _ H). Qed.
Lemma W_in i x : In (i,x) (numbered W) -> i < len W /\ x = nthN W i /\ In x W /\ x < n /\ x <> u.
Proof.
  intros I. apply numbered_N in I as [I ->]. assert (J : In (nthN W i) W) by now apply nthN_in. repeat split; auto.
  - apply BD. right. apply in_or_app. now right.
  - intros <-. inversion ND; subst. apply H2, in_or_app. now right.
Qed.
Lemma u_lt : u < n. Proof. apply BD. now left. Qed.
Lemma A_in a v : In (a,v) (numbered A) -> a < 5 /\ v = nthN A a /\ v < n /\ forall x, In x W -> v <> x.
Proof.
  intros I. apply numbered_N in I as [I ->]. assert (J : In (nthN A a) A) by now apply nthN_in. repeat split; [lia| |].
  - apply BD. right. apply in_or_app. now left.
  - intros x Ix <-. inversion ND; subst. now apply (NoDup_app_disj H3 J).
Qed.
Lemma role_true i j : i < len W -> j < 11 -> (s (role b i j) = true <-> rho i = j).
Proof. intros Hi Hj. rewrite s_role by lia. apply N.eqb_eq. Qed.
Lemma role_neg i j c : i < len W -> j < 11 -> (rho i = j -> csat s c) -> csat s (xI (role b i j) :: c).
Proof. intros Hi Hj Q. apply csat_cons. cbn [lsat]. rewrite s_role by lia. destruct (N.eqb_spec (rho i) j); [right; auto|left; reflexivity]. Qed.
Lemma tab_neg k c : k < 6 -> (k = k0 -> csat s c) -> csat s (xI (tabv b k) :: c).
Proof. intros Hk Q. apply csat_cons. cbn [lsat]. rewrite s_tab by exact Hk. destruct (N.eqb_spec k0 k); [right; auto|left; reflexivity]. Qed.
Lemma one_pos x y c : x < n -> y < n -> x <> y -> c < 4 -> w x y = c -> csat s [pos_lit x y c].
Proof. intros. unfold csat. cbn [existsb]. rewrite (pos_val w n s w_sym s_var) by assumption. now rewrite orb_false_r, H4, N.eqb_refl. Qed.
Lemma one_neg x y c l : x < n -> y < n -> x <> y -> c < 4 -> (w x y = c -> csat s l) -> csat s (neg_lit x y c :: l).
Proof. intros. apply csat_cons. rewrite (neg_val w n s w_sym s_var) by assumption. destruct (N.eqb_spec (w x y) c); [right; auto|left; reflexivity]. Qed.
Lemma slot_in j : In j slots <-> j < 11. Proof. apply in_range. Qed.

Lemma part_tables c : In c (map xO (map (tabv b) (range 6)) :: amo2 (map (tabv b) (range 6))) -> csat s c.
Proof.
  intros [<-|I].
  - apply (csat_in s _ (xO (tabv b k0))); [apply in_map, in_map, in_range, Wt|]. cbn [lsat]. rewrite s_tab by apply Wt. apply N.eqb_refl.
  - revert c I. apply amo2_ok. intros x y I X Y. apply gpairs_map in I as (i & j & -> & -> & I). apply gpairs_range in I.
    rewrite s_tab in X, Y by lia. apply N.eqb_eq in X, Y. lia.
Qed.
Lemma part_member c : In c (flat_map (fun '(i,x) => (neg_lit u x o :: map (fun j => xO (role b i j)) slots) :: map (fun j => [xI (role b i j); pos_lit u x o]) slots ++ amo2 (map (role b i) slots)) (numbered W)) -> csat s c.
Proof.
  intros I. apply in_flat_map in I as ([i x] & Ix & I). apply W_in in Ix as (Hi & -> & J & B & D). pose proof (wt_a _ _ _ _ _ _ _ _ Wt i Hi) as Wa. fold w in Wa.
  destruct I as [<-|I]; [|apply in_app_or in I as [I|I]].
  - apply one_neg; auto using u_lt. intros E. rewrite E, N.eqb_refl in Wa. symmetry in Wa. apply N.ltb_lt in Wa.
    apply (csat_in s _ (xO (role b i (rho i)))); [apply in_map_iff; exists (rho i); split; [reflexivity|now apply slot_in]|]. cbn [lsat]. now apply role_true.
  - apply in_map_iff in I as (j & <- & Ij). apply slot_in in Ij. apply role_neg; auto. intros E. apply one_pos; auto using u_lt.
    apply N.eqb_eq. rewrite Wa. apply N.ltb_lt. lia.
  - revert c I. apply amo2_ok. intros a b' I X Y. apply gpairs_map in I as (j & j' & -> & -> & I). apply gpairs_range in I.
    apply role_true in X, Y; try lia.
Qed.
Lemma part_distinct c : In c (flat_map (fun '(i,i') => map (fun j => [xI (role b i j); xI (role b i' j)]) slots) (gpairs (range (len W)))) -> csat s c.
Proof.
  intros I. apply in_flat_map in I as ([i i'] & Ip & I). apply gpairs_range in Ip as [P1 P2]. apply in_map_iff in I as (j & <- & Ij). apply slot_in in Ij.
  apply role_neg; [lia|exact Ij|]. intros E. apply role_neg; [exact P2|exact Ij|]. intros E'. exfalso.
  destruct (wt_c _ _ _ _ _ _ _ _ Wt i i' P1 P2 ltac:(lia) ltac:(lia)) as [Q _]. congruence.
Qed.
Lemma acol_lt T a j : acol o T a j < 4. Proof. apply pal_lt4, tcol_lt3. Qed.
Lemma part_anchor c : In c (flat_map (fun '(i,x) => flat_map (fun '(a,v) => anchor_part b x i o v a) (numbered A)) (numbered W)) -> csat s c.
Proof.
  intros I. apply in_flat_map in I as ([i x] & Ix & I). apply W_in in Ix as (Hi & -> & J & B & D). apply in_flat_map in I as ([a v] & Ia & I).
  apply A_in in Ia as (Ha & -> & Bv & Dv). specialize (Dv _ J). unfold anchor_part in I. apply in_flat_map in I as (j & Ij & I). apply slot_in in Ij. cbv zeta in I.
  set (cs := map (fun T => acol o T a j) tables) in *. pose proof (wt_k _ _ _ _ _ _ _ _ Wt) as Hk.
  assert (Lc : len cs = 6) by (unfold cs; rewrite map_length; reflexivity).
  assert (E0 : rho i = j -> w (nthN A a) (nthN W i) = nthN cs k0).
  { intros E. unfold w. rewrite (wt_b _ _ _ _ _ _ _ _ Wt i a Hi ltac:(lia) Ha), E. unfold nthN at 1, cs. now rewrite (nth_error_map_tables _ k0 0 Hk). }
  assert (Bc : forall k, k < 6 -> nthN cs k < 4) by (intros k Hk'; unfold nthN, cs; rewrite (nth_error_map_tables _ k 0 Hk'); apply acol_lt).
  destruct (same_all cs) eqn:SA.
  - destruct I as [<-|[]]. apply role_neg; auto. intros E. rewrite <- (same_all_ok cs SA k0) by lia. apply one_pos; auto.
  - apply in_app_or in I as [I|I].
    + apply in_map_iff in I as (k & <- & Ik). apply filter_In in Ik as [Ik Nk]. apply in_colours in Ik. apply role_neg; auto. intros E. apply one_neg; auto.
      intros X. exfalso. apply negb_true_iff in Nk. assert (Y : memN k cs = true); [|congruence]. apply memN_in. rewrite <- X, E0 by exact E. apply nthN_in. lia.
    + apply in_map_iff in I as ([k q] & <- & Ik). apply numbered_N in Ik as [Ik ->]. rewrite Lc in Ik. apply tab_neg; auto. intros ->. apply role_neg; auto. intros E. apply one_pos; auto.
Qed.
Lemma mslots_in T j q j' : In j' (mslots o T j q) <-> j' < 11 /\ j' <> j /\ scol o T j j' = q.
Proof. unfold mslots. rewrite filter_In, slot_in, andb_true_iff, negb_true_iff, N.eqb_neq, N.eqb_eq. tauto. Qed.
Lemma part_pairs c : In c (flat_map (fun '((i,x),(i',x')) => match known m x x' with
      | Some q => if q =? o then [] else pair_part b i i' (neg_lit u x' o) (nth (N.to_nat q) (map (fun q => map (fun j => (j, map (fun T => mslots o T j q) tables)) slots) colours) [])
      | None => [] end) (gpairs (numbered W))) -> csat s c.
Proof.
  intros I. apply in_flat_map in I as ([[i x] [i' x']] & Ip & I). apply gpairs_numbered in Ip as (Hii & Ix & Ix'). apply W_in in Ix as (Hi & -> & J & B & D).
  apply W_in in Ix' as (Hi' & -> & J' & B' & D'). destruct (known m (nthN W i) (nthN W i')) as [q|] eqn:K; [|destruct I]. destruct (N.eqb_spec q o) as [->|Nq]; [destruct I|].
  apply Km in K; auto. assert (Hq : q < 4) by (rewrite <- K; apply w_lt). rewrite nth_colours in I by exact Hq.
  unfold pair_part in I. apply in_flat_map in I as ([j ls] & Ij & I). apply in_map_iff in Ij as (j0 & E & Ij). assert (E1 := f_equal fst E). assert (E2 := f_equal snd E). cbn [fst snd] in E1, E2. clear E. subst j0 ls. apply slot_in in Ij. cbv beta iota in I.
  set (ls := map (fun T => mslots o T j q) tables) in *. pose proof (wt_k _ _ _ _ _ _ _ _ Wt) as Hk.
  assert (Ll : len ls = 6) by (unfold ls; rewrite map_length; reflexivity).
  assert (Key : rho i = j -> w u (nthN W i') = o -> csat s (map (fun j' => xO (role b i' j')) (nth (N.to_nat k0) ls []))).
  { intros E Ea. pose proof (wt_a _ _ _ _ _ _ _ _ Wt i' Hi') as Wa. fold w in Wa. rewrite Ea, N.eqb_refl in Wa. symmetry in Wa. apply N.ltb_lt in Wa.
    destruct (wt_c _ _ _ _ _ _ _ _ Wt i i' Hii Hi' ltac:(lia) Wa) as [C1 C2]. fold w in C2. rewrite K, E in C2.
    apply (csat_in s _ (xO (role b i' (rho i')))); [|cbn [lsat]; now apply role_true].
    apply in_map_iff. exists (rho i'). split; [reflexivity|]. unfold ls. rewrite (nth_error_map_tables _ k0 [] Hk). apply mslots_in. rewrite <- E. repeat split; auto. now rewrite E. }
  destruct (samel_all ls) eqn:SA.
  - destruct I as [<-|[]]. apply role_neg; auto. intros E. apply one_neg; auto using u_lt. intros Ea. rewrite <- (samel_all_ok ls SA k0) by lia. auto.
  - apply in_map_iff in I as ([k l] & <- & Ik). apply numbered_in in Ik as [Ik El]. rewrite Ll in Ik. apply tab_neg; auto. intros ->. apply role_neg; auto. intros E.
    apply one_neg; auto using u_lt. intros Ea. rewrite <- (nth_error_nth _ _ [] El). auto.
Qed.
Theorem emb_clauses_ok c : In c (emb_clauses m b u o A W) -> csat s c.
Proof.
  unfold emb_clauses. cbv zeta. intros I. apply in_app_or in I as [I|I]; [now apply part_tables|].
  apply in_app_or in I as [I|I]; [now apply part_member|]. apply in_app_or in I as [I|I]; [now apply part_distinct|].
  apply in_app_or in I as [I|I]; [now apply part_anchor|now apply part_pairs].
Qed.
End Block.
