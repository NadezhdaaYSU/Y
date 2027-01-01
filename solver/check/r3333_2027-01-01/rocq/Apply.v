(* From a marked neighbourhood in a good colouring to the facts of a listed case. *)
Require Import List Bool PArith NArith Arith Lia Permutation FMapPositive.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps Cover F1data Edata Cover2.
Import ListNotations.
Local Open Scope N_scope.

(* ---- the enumeration of ordered supports is complete ---- *)
Lemma tuples_complete t V k lo hi rest : forall acc,
  (forall i j, i < j -> j < len (acc ++ rest) -> nthN (acc ++ rest) i <> nthN (acc ++ rest) j /\
     tcol t (nthN (acc ++ rest) i) (nthN (acc ++ rest) j) = refcol lo hi k i j) ->
  (forall x, In x rest -> In x V) -> In (acc ++ rest) (tuples t V k lo hi (length rest) acc).
Proof.
  induction rest as [|v rest IH]; intros acc C I; cbn [length tuples].
  - rewrite app_nil_r. now left.
  - apply in_flat_map. exists v. split; [apply I; now left|].
    assert (E : acc ++ v :: rest = (acc ++ [v]) ++ rest) by (now rewrite <- app_assoc).
    destruct (forallb _ _) eqn:F.
    + rewrite E. apply IH; [rewrite <- E; exact C|]. intros x Hx. apply I. now right.
    + exfalso. apply not_true_iff_false in F. apply F. apply forallb_forall. intros [i u] Iu.
      assert (Q : i < len acc /\ nthN acc i = u).
      { clear - Iu. unfold range in Iu. revert Iu. generalize (N.to_nat k) as m.
        assert (Gn : forall m a, In (i,u) (combine (range_from a m) acc) -> a <= i /\ i < a + len acc /\ nthN acc (i - a) = u).
        { induction acc as [|y acc IHa]; intros m a Iu; [destruct (range_from a m); destruct Iu|].
          destruct m as [|m]; [destruct Iu|]. cbn [range_from combine] in Iu. destruct Iu as [Iu|Iu].
          - injection Iu as <- <-. rewrite N.sub_diag. repeat split; cbn [length]; lia.
          - apply IHa in Iu as (B1 & B2 & B3). repeat split; cbn [length]; try lia.
            rewrite <- B3. unfold nthN. replace (N.to_nat (i - a)) with (S (N.to_nat (i - N.succ a))) by lia. reflexivity. }
        intros m Iu. apply Gn in Iu as (_ & B2 & B3). rewrite N.sub_0_r in B3. split; [lia|exact B3]. }
      destruct Q as [Q1 Q2]. destruct (C i (len acc)) as [C1 C2]; [exact Q1|rewrite app_length; cbn [length]; lia|].
      rewrite nthN_app1 in C1, C2 by exact Q1. rewrite Q2 in C1, C2.
      replace (len acc) with (len acc + 0) in C1, C2 by lia. rewrite nthN_app2 in C1, C2. cbn [nthN N.to_nat nth] in C1, C2.
      change (nthN (v :: rest) 0) with v in C1, C2. rewrite N.add_0_r in C2.
      apply andb_true_iff. split; [now apply negb_true_iff, N.eqb_neq|now apply N.eqb_eq].
Qed.

Fixpoint pos_in (x : nat) (l : list nat) : N := match l with [] => 0 | y :: l' => if Nat.eqb x y then 0 else N.succ (pos_in x l') end.
Lemma pos_in_spec x l : In x l -> pos_in x l < len l /\ at_ l (pos_in x l) = x.
Proof.
  induction l as [|y l IH]; intros I; [destruct I|]. cbn [pos_in length]. destruct (Nat.eqb_spec x y) as [->|D].
  - split; [lia|reflexivity].
  - destruct I as [->|I]; [contradiction|]. destruct (IH I) as [A B]. split; [lia|].
    unfold at_. rewrite N2Nat.inj_succ. exact B.
Qed.
Lemma at_pos S P i : (forall x, In x S -> In x P) -> i < len S -> at_ P (nthN (map (fun x => pos_in x P) S) i) = at_ S i /\ nthN (map (fun x => pos_in x P) S) i < len P.
Proof.
  intros I Hi. assert (Ii : In (at_ S i) S) by now apply at_in.
  assert (E : nthN (map (fun x => pos_in x P) S) i = pos_in (at_ S i) P).
  { unfold nthN, at_. rewrite (nth_indep _ 0 (pos_in 0%nat P)) by (rewrite map_length; lia). now rewrite (map_nth (fun x => pos_in x P)). }
  rewrite E. destruct (pos_in_spec _ _ (I _ Ii)). auto.
Qed.

Lemma at_of_nat L a : at_ L (N.of_nat a) = nth a L 0%nat.
Proof. unfold at_. now rewrite Nat2N.id. Qed.

Section Norm.
Variable col : coloring.
Hypothesis H : host col.
(* one foreign group: colour i in {1,2}, placed template P, ordered support S inside it *)
Lemma refcol_pal i k a b : i = 1 \/ i = 2 -> refcol (lo_of i) (hi_of i) k a b = pal i (refcol 0 1 k a b).
Proof. intros [->| ->]; unfold refcol; destruct (adj k a b); reflexivity. Qed.
Lemma pal_inj i a b : pal i a = pal i b -> a = b.
Proof. unfold pal. destruct (N.ltb_spec a i), (N.ltb_spec b i); lia. Qed.
Theorem norm_support i P t n S k : i = 1 \/ i = 2 -> (n = 15 \/ n = 16) -> (k = 4 \/ k = 5) ->
  vlist P -> placed col i P t n -> len S = k -> NoDup S -> (forall x, In x S -> In x P) -> is_ref col S i ->
  exists P' rp, Permutation P P' /\ placed col i P' t n /\ In rp (reps t n k) /\ len rp = k /\
    (forall x, In x rp -> x < n) /\ Permutation S (map (at_ P') rp) /\ is_ref col (map (at_ P') rp) i.
Proof.
  intros Hi Hn Hk V T LS NS IS RS. pose proof T as [T1 T2].
  set (s := map (fun x => pos_in x P) S).
  assert (Ls : len s = k) by (unfold s; rewrite map_length; exact LS).
  assert (As : forall a, a < k -> at_ P (nthN s a) = at_ S a /\ nthN s a < n).
  { intros a Ha. rewrite <- T1. apply at_pos; [exact IS|lia]. }
  assert (Is : In s (supports t (range n) k 0 1)).
  { unfold supports. replace (N.to_nat k) with (length s) by lia. apply (tuples_complete t (range n) k 0 1 s []).
    - cbn [app]. intros a b Hab Hb. rewrite Ls in Hb. destruct (As a ltac:(lia)) as [A1 A2]. destruct (As b Hb) as [B1 B2].
      assert (D : nthN s a <> nthN s b).
      { intros E. rewrite E, B1 in A1. apply at_inj in A1; try assumption; lia. }
      split; [exact D|]. specialize (T2 _ _ A2 B2 D). unfold wcol in T2. rewrite A1, B1 in T2.
      specialize (RS a b Hab ltac:(lia)). unfold wcol in RS. rewrite T2, LS, refcol_pal in RS by exact Hi. now apply pal_inj in RS.
    - intros x Ix. apply in_range. unfold s in Ix. apply in_map_iff in Ix as (v & <- & Iv). rewrite <- T1. apply pos_in_spec. auto. }
  assert (Ck : sup_check t n k = true /\ rep_check t n k = true).
  { pose proof sup_all as Q. rewrite forallb_forall in Q. specialize (Q t ltac:(destruct t; cbn; auto)).
    rewrite forallb_forall in Q. specialize (Q n ltac:(cbn; lia)). rewrite forallb_forall in Q. specialize (Q k ltac:(cbn; lia)).
    now apply andb_true_iff in Q. }
  destruct Ck as [C1 C2]. unfold sup_check in C1. rewrite forallb_forall in C1. apply C1 in Is. clear C1.
  apply existsb_exists in Is as (g & Ig & Is). apply filter_In in Ig as [_ Ig]. apply existsb_exists in Is as (rp & Ir & Is).
  rewrite forallb_forall in Is. unfold rep_check in C2. rewrite forallb_forall in C2. specialize (C2 _ Ir).
  apply andb_true_iff in C2 as [C2 C3]. apply andb_true_iff in C2 as [C1 C2]. apply N.eqb_eq in C1.
  rewrite forallb_forall in C2, C3.
  assert (Br : forall x, In x rp -> x < n) by (intros x Ix; now apply N.ltb_lt, C2).
  pose proof (move_perm col i P t n V T g Ig) as MP. pose proof (move_placed col i P t n T g Ig) as MT.
  pose proof (vlist_perm _ _ MP V) as VP'. pose proof MT as [M1 M2].
  exists (map (at_ P) g), rp. split; [exact MP|]. split; [exact MT|]. split; [exact Ir|]. split; [exact C1|]. split; [exact Br|].
  assert (Rn : forall a b, a < b -> b < k -> nthN rp a <> nthN rp b /\ tcol t (nthN rp a) (nthN rp b) = refcol 0 1 k a b).
  { intros a b Hab Hb. specialize (C3 (a,b)). rewrite in_pairs in C3. specialize (C3 (conj Hab Hb)). cbv beta iota in C3.
    apply andb_true_iff in C3 as [X Y]. apply negb_true_iff, N.eqb_neq in X. apply N.eqb_eq in Y. auto. }
  assert (Nr : NoDup (map (at_ (map (at_ P) g)) rp)).
  { apply NoDup_nth with (d := 0%nat). intros a b Ha Hb E. rewrite map_length in Ha, Hb.
    assert (E' : at_ (map (at_ (map (at_ P) g)) rp) (N.of_nat a) = at_ (map (at_ (map (at_ P) g)) rp) (N.of_nat b)) by (rewrite !at_of_nat; exact E).
    rewrite !(at_map _ rp) in E' by lia. apply at_inj in E'; [|apply VP'|rewrite M1; apply Br, nthN_in; lia|rewrite M1; apply Br, nthN_in; lia].
    destruct (Nat.lt_trichotomy a b) as [L|[L|L]]; [exfalso|exact L|exfalso].
    - now apply (proj1 (Rn (N.of_nat a) (N.of_nat b) ltac:(lia) ltac:(lia))).
    - now apply (proj1 (Rn (N.of_nat b) (N.of_nat a) ltac:(lia) ltac:(lia))). }
  split.
  - apply Permutation_sym, NoDup_Permutation_bis; [exact Nr|rewrite map_length; lia|].
    intros v Iv. apply in_map_iff in Iv as (x & <- & Ix). specialize (Is _ Ix).
    unfold memN in Is. apply existsb_exists in Is as (y & Iy & E). apply N.eqb_eq in E.
    pose proof (g_len t n g Ig) as GL. rewrite at_map by (rewrite GL; now apply Br). rewrite E.
    unfold s in Iy. apply in_map_iff in Iy as (z & <- & Iz). now rewrite (proj2 (pos_in_spec _ _ (IS _ Iz))).
  - intros a b Hab Hb. rewrite map_length in *. unfold wcol. rewrite !(at_map _ rp) by lia. rewrite C1 in *.
    destruct (Rn a b Hab Hb) as [D E]. rewrite refcol_pal, <- E by exact Hi.
    apply M2; auto; apply Br, nthN_in; lia.
Qed.
End Norm.

(* ---- facts of the core pattern ---- *)
Lemma fact_in_app col vs ws f : fact_in col vs f -> fact_in col (vs ++ ws) f.
Proof.
  intros (A & B & C & D & E). unfold fact_in. rewrite app_length. repeat split; try lia. unfold wcol in *. rewrite !at_app1 by assumption. exact E.
Qed.
Lemma combine_map_in {A B} (f : A -> B) l a x : In (a,x) (combine l (map f l)) -> x = f a /\ In a l.
Proof.
  induction l as [|b l IH]; cbn; [intros []|]. intros [E|I]; [injection E as -> <-; auto|]. destruct (IH I); auto.
Qed.
Section Core.
Variable col : coloring.
Hypothesis H : host col.
Variables S0 P1 P2 : list nat.
Variables (t1 t2 : bool) (n1 n2 k0 : N) (r1 r2 w : list N).
Hypothesis L0 : len S0 = k0.
Hypothesis R0 : is_ref col S0 0.
Hypothesis T1 : placed col 1 P1 t1 n1.
Hypothesis T2 : placed col 2 P2 t2 n2.
Hypothesis B1 : forall x, In x r1 -> x < n1.
Hypothesis B2 : forall x, In x r2 -> x < n2.
Hypothesis W : w = wd col S0 (map (at_ P1) r1) (map (at_ P2) r2).
Let c := C t1 t2 n1 n2 k0 r1 r2 w.
Let vs := S0 ++ P1 ++ P2.
Lemma pal_lt i x : i < 4 -> x < 3 -> pal i x < 4.
Proof. intros. unfold pal. destruct (x <? i); lia. Qed.
Lemma tcol_lt t x y : tcol t x y < 3.
Proof.
  unfold tcol. destruct (memN (N.lxor x y) [1;8;10;12;15]); [|destruct (memN (N.lxor x y) [2;3;7;11;13])];
    match goal with |- (if ?b then _ else _) < _ => destruct b end; reflexivity.
Qed.
Theorem core_ok : Forall (fact_in col vs) (core_facts c).
Proof.
  destruct T1 as [LP1 C1]. destruct T2 as [LP2 C2].
  assert (Lv : len vs = k0 + n1 + n2) by (unfold vs; rewrite !app_length; lia).
  unfold core_facts, c, o1, o2, s0. cbn [ck cn1 cn2 ct1 ct2 cw]. rewrite !Forall_app. split; [|split; [|split]].
  - apply Forall_forall. intros f I. apply in_map_iff in I as ([i j] & <- & I). apply in_pairs in I.
    unfold fact_in. cbn [fu fv fc fb]. repeat split; try lia; [apply refcol_lt; lia|]. apply N.eqb_eq.
    unfold wcol, vs. rewrite !(at0 S0 P1 P2 k0 n1 n2) by (try assumption; lia). fold (wcol col S0 i j).
    rewrite R0 by lia. now rewrite L0.
  - apply (part_facts col S0 P1 P2 k0 n1 n2 L0 LP1 LP2 P1 k0 n1 (fun x y => pal 1 (tcol t1 x y))).
    + intros. now apply (at1 S0 P1 P2 k0 n1 n2). + fold vs. lia. + intros. apply pal_lt; [lia|apply tcol_lt].
    + intros i j Hi Hj. apply C1; lia.
  - apply (part_facts col S0 P1 P2 k0 n1 n2 L0 LP1 LP2 P2 (k0+n1) n2 (fun x y => pal 2 (tcol t2 x y))).
    + intros. now apply (at2 S0 P1 P2 k0 n1). + fold vs. lia. + intros. apply pal_lt; [lia|apply tcol_lt].
    + intros i j Hi Hj. apply C2; lia.
  - assert (E : w = map (fun '(u,v) => wcol col vs u v) (crossing c)).
    { rewrite W. unfold wd, crossing, c, s0, s1, s2, o1, o2. cbn [ck cn1 cS1 cS2].
      assert (E0 : S0 = map (at_ vs) (range k0)).
      { rewrite <- (map_at_range S0) at 1. rewrite L0. apply map_ext_in. intros i I. apply in_range in I. symmetry. now apply (at0 S0 P1 P2 k0 n1 n2). }
      assert (E1 : map (at_ P1) r1 = map (at_ vs) (map (N.add k0) r1)).
      { rewrite map_map. apply map_ext_in. intros i I. symmetry. apply (at1 S0 P1 P2 k0 n1 n2); auto. }
      assert (E2 : map (at_ P2) r2 = map (at_ vs) (map (N.add (k0 + n1)) r2)).
      { rewrite map_map. apply map_ext_in. intros i I. symmetry. now apply (at2 S0 P1 P2 k0 n1). }
      rewrite E1, E2. rewrite E0 at 1 2. rewrite !prod_map, <- !map_app, map_map. apply map_ext. intros [u v]. reflexivity. }
    change (crossing (C t1 t2 n1 n2 k0 r1 r2 w)) with (crossing c). rewrite E.
    apply Forall_forall. intros f I. apply in_map_iff in I as ([[u v] x] & <- & I).
    apply combine_map_in in I as [-> Q].
    unfold fact_in. cbn [fu fv fc fb].
    assert (R : u < v /\ v < len vs).
    { rewrite Lv. unfold crossing, c, s0, s1, s2, o1, o2 in Q. cbn [ck cn1 cS1 cS2] in Q.
      apply in_app_or in Q as [Q|Q]; [|apply in_app_or in Q as [Q|Q]]; apply in_prod_iff in Q as [X Y];
      repeat match goal with Z : In _ (map _ _) |- _ => apply in_map_iff in Z as (? & <- & Z) end;
      repeat match goal with Z : In _ (range _) |- _ => apply in_range in Z | Z : In _ r1 |- _ => apply B1 in Z | Z : In _ r2 |- _ => apply B2 in Z end; lia. }
    repeat split; try lia; [apply (h_rng _ H)|apply N.eqb_refl].
Qed.
End Core.
