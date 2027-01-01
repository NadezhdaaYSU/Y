(* Two-coloured cliques: at most five vertices, and five-cycles or paths (or the 4-cycle type) by exhaustive check. *)
Require Import List Bool PArith NArith Arith Lia Permutation.
Require Import Rup Cnf Case Words Host.
Import ListNotations.
Local Open Scope N_scope.

Lemma in_pairs_from k : forall a i j, In (i,j) (pairs (range_from a k)) <-> a <= i /\ i < j /\ j < a + N.of_nat k.
Proof.
  induction k as [|k IH]; intros a i j; cbn [range_from pairs].
  - cbn. lia.
  - rewrite in_app_iff, in_map_iff, IH. split.
    + intros [(y & E & Hy)|H]; [injection E as -> ->; apply in_range_from in Hy; lia|lia].
    + intros H. destruct (N.eq_dec a i) as [->|n].
      * left. exists j. split; [reflexivity|]. apply in_range_from. lia.
      * right. lia.
Qed.
Lemma in_pairs n i j : In (i,j) (pairs (range n)) <-> i < j /\ j < n.
Proof. unfold range. rewrite in_pairs_from, N2Nat.id. lia. Qed.
Lemma range_length n : length (range n) = N.to_nat n.
Proof. unfold range. generalize 0. induction (N.to_nat n); intros; cbn; auto. Qed.
Lemma nth_range_from k : forall a i d, (i < k)%nat -> nth i (range_from a k) d = a + N.of_nat i.
Proof. induction k; intros a [|i] d H; cbn [range_from nth]; try lia. rewrite IHk by lia. lia. Qed.
Lemma map_at_range L : map (at_ L) (range (N.of_nat (length L))) = L.
Proof.
  apply nth_ext with (d := at_ L 0) (d' := 0%nat).
  - rewrite map_length, range_length. lia.
  - intros i Hi. rewrite map_length, range_length, Nat2N.id in Hi.
    rewrite map_nth. unfold range. rewrite nth_range_from by lia. unfold at_. f_equal. lia.
Qed.

Section Look.
Variable l : list (N * N).
Definition look (bs : list bool) (i j : N) : bool :=
  match find (fun '((u,v),_) => (u =? i) && (v =? j)) (combine l bs) with Some (_,b) => b | None => false end.
End Look.
Lemma look_map l f i j : In (i,j) l -> look l (map f l) i j = f (i,j).
Proof.
  unfold look. induction l as [|[u v] l IH]; [intros []|]. intros H. cbn [map combine find].
  destruct ((u =? i) && (v =? j)) eqn:E.
  - apply andb_true_iff in E as [E1 E2]. apply N.eqb_eq in E1, E2. now subst.
  - destruct H as [H|H]; [|auto]. injection H as -> ->. rewrite !N.eqb_refl in E. discriminate.
Qed.
Fixpoint all_bits (n : nat) : list (list bool) :=
  match n with O => [[]] | S n' => flat_map (fun r => [true :: r; false :: r]) (all_bits n') end.
Lemma in_all_bits bs : In bs (all_bits (length bs)).
Proof.
  induction bs as [|b bs IH]; cbn; [now left|]. apply in_flat_map. exists bs. split; [exact IH|].
  destruct b; cbn; auto.
Qed.
Definition trips (n : N) : list (N * N * N) :=
  flat_map (fun '(i,j) => map (fun k => (i,j,k)) (filter (fun k => j <? k) (range n))) (pairs (range n)).
Definition mono (n : N) (bs : list bool) : bool :=
  existsb (fun '(i,j,k) => let g := look (pairs (range n)) bs in eqb (g i j) (g i k) && eqb (g i k) (g j k)) (trips n).
Lemma in_trips n i j k : In (i,j,k) (trips n) -> i < j /\ j < k /\ k < n.
Proof.
  unfold trips. rewrite in_flat_map. intros ([u v] & H1 & H2). apply in_pairs in H1.
  apply in_map_iff in H2 as (x & E & Hx). injection E as -> -> ->. apply filter_In in Hx as [Hx1 Hx2].
  apply in_range in Hx1. apply N.ltb_lt in Hx2. lia.
Qed.

Section TwoCol.
Variable col : coloring.
Hypothesis H : host col.
Variables a b : N.
Hypothesis ab : a <> b.
Variable L : list nat.
Hypothesis V : vlist L.
Let n := N.of_nat (length L).
Hypothesis C : forall i j, i < j -> j < n -> wcol col L i j = a \/ wcol col L i j = b.
Definition bits : list bool := map (fun '(i,j) => wcol col L i j =? a) (pairs (range n)).

Lemma look_bits i j : i < j -> j < n -> look (pairs (range n)) bits i j = (wcol col L i j =? a).
Proof using Type. clear H ab V C. intros. unfold bits. now rewrite look_map by (apply in_pairs; lia). Qed.
Lemma not_mono : mono n bits = false.
Proof.
  unfold mono. destruct (existsb _ _) eqn:E; [|reflexivity]. exfalso.
  apply existsb_exists in E as ([[i j] k] & I & E). apply in_trips in I as (I1 & I2 & I3).
  apply andb_true_iff in E as [E1 E2]. apply eqb_prop in E1, E2.
  rewrite !look_bits in E1, E2 by lia. apply (h_good _ H (at_ L i) (at_ L j) (at_ L k)).
  1-3: apply at_lt; auto; unfold n in *; lia.
  1-3: intros E; apply at_inj in E; try apply V; unfold n in *; lia.
  fold (wcol col L i j) (wcol col L i k) (wcol col L j k).
  destruct (C i j), (C i k), (C j k); try lia; split; try congruence; exfalso;
    repeat match goal with X : wcol col L _ _ = _ |- _ => rewrite X in * end;
    rewrite ?N.eqb_refl in *; rewrite ?(proj2 (N.eqb_neq b a)) in * by auto; congruence.
Qed.
End TwoCol.

(* R(3,3) <= 6 *)
Lemma mono6 : forallb (mono 6) (all_bits 15) = true.
Proof. vm_compute. reflexivity. Qed.
Theorem at_most5 col a b L : host col -> a <> b -> vlist L ->
  (forall i j, i < j -> j < N.of_nat (length L) -> wcol col L i j = a \/ wcol col L i j = b) -> (length L <= 5)%nat.
Proof.
  intros H ab V C. destruct (le_lt_dec (length L) 5) as [|G]; [assumption|exfalso].
  set (L' := firstn 6 L). assert (E : length L' = 6%nat) by (unfold L'; rewrite firstn_length; lia).
  assert (A : forall i, i < 6 -> at_ L' i = at_ L i).
  { intros i Hi. unfold at_, L'. rewrite <- (firstn_skipn 6 L) at 2. rewrite app_nth1; [reflexivity|]. fold L'. lia. }
  assert (V' : vlist L').
  { destruct V as [V1 V2]. rewrite <- (firstn_skipn 6 L) in V1, V2. split.
    - now apply NoDup_app_remove_r in V1. - apply Forall_app in V2. apply V2. }
  assert (N1 : mono (N.of_nat (length L')) (bits col a L') = false).
  { apply (not_mono col H a b ab L' V'). intros i j Hi Hj. rewrite E in Hj. unfold wcol. rewrite !A by lia. apply C; lia. }
  pose proof mono6 as M. rewrite forallb_forall in M. rewrite E in N1.
  assert (I : In (bits col a L') (all_bits 15)).
  { replace 15%nat with (length (bits col a L')); [apply in_all_bits|]. unfold bits. rewrite map_length, E. reflexivity. }
  apply M in I. change (N.of_nat 6) with 6 in N1. congruence.
Qed.

(* permutations *)
Fixpoint inserts (x : N) (l : list N) : list (list N) :=
  match l with [] => [[x]] | y :: l' => (x :: l) :: map (cons y) (inserts x l') end.
Fixpoint perms (l : list N) : list (list N) :=
  match l with [] => [[]] | x :: l' => flat_map (inserts x) (perms l') end.
Lemma inserts_perm x l p : In p (inserts x l) -> Permutation (x :: l) p.
Proof.
  revert p. induction l as [|y l IH]; cbn; intros p.
  - intros [<-|[]]. reflexivity.
  - intros [<-|H]; [reflexivity|]. apply in_map_iff in H as (q & <- & Hq). apply IH in Hq.
    rewrite <- Hq. apply perm_swap.
Qed.
Lemma perms_perm l p : In p (perms l) -> Permutation l p.
Proof.
  revert p. induction l as [|x l IH]; cbn; intros p.
  - intros [<-|[]]. reflexivity.
  - intros H. apply in_flat_map in H as (q & Hq & Hp). apply IH in Hq. apply inserts_perm in Hp. now rewrite Hq.
Qed.

Definition nthN (p : list N) (i : N) : N := nth (N.to_nat i) p 0.
Definition slook (n : N) (bs : list bool) (u v : N) : bool :=
  if u <? v then look (pairs (range n)) bs u v else look (pairs (range n)) bs v u.
Definition fits (n : N) (pat : N -> N -> bool) (bs : list bool) (p : list N) : bool :=
  forallb (fun '(i,j) => eqb (slook n bs (nthN p i) (nthN p j)) (pat i j)) (pairs (range n)).
Definition pats (n : N) : list (N -> N -> bool) :=
  if n =? 5 then [adj 5] else [adj 4; cyc4; fun i j => negb (cyc4 i j)].
Definition ord_check (n : N) (k : nat) : bool :=
  forallb (fun bs => mono n bs || existsb (fun pat => existsb (fits n pat bs) (perms (range n))) (pats n)) (all_bits k).
Lemma ord5_ok : ord_check 5 10 = true. Proof. vm_compute. reflexivity. Qed.
Lemma ord4_ok : ord_check 4 6 = true. Proof. vm_compute. reflexivity. Qed.

Theorem reorder col a b L n k : host col -> a <> b -> vlist L -> N.of_nat (length L) = n ->
  length (pairs (range n)) = k -> ord_check n k = true ->
  (forall i j, i < j -> j < n -> wcol col L i j = a \/ wcol col L i j = b) ->
  exists L' pat, In pat (pats n) /\ Permutation L L' /\ length L' = length L /\
    forall i j, i < j -> j < n -> wcol col L' i j = if pat i j then a else b.
Proof.
  intros H ab V E K O C. subst n. set (n := N.of_nat (length L)) in *.
  pose proof (not_mono col H a b ab L V C) as M. fold n in M.
  unfold ord_check in O. rewrite forallb_forall in O.
  assert (I : In (bits col a L) (all_bits k)).
  { rewrite <- K. replace (length (pairs (range n))) with (length (bits col a L)); [apply in_all_bits|].
    unfold bits. now rewrite map_length. }
  apply O in I. rewrite M in I. cbn [orb] in I. apply existsb_exists in I as (pat & Ip & I).
  apply existsb_exists in I as (p & Hp & I). apply perms_perm in Hp.
  assert (Lp : length p = length L).
  { apply Permutation_length in Hp. rewrite <- Hp, range_length. unfold n. lia. }
  assert (Bp : forall i, i < n -> nthN p i < n).
  { intros i Hi. apply in_range. apply (Permutation_in _ (Permutation_sym Hp)). unfold nthN. apply nth_In. unfold n in Hi. lia. }
  assert (A : forall i, i < n -> at_ (map (at_ L) p) i = at_ L (nthN p i)).
  { intros i Hi. unfold at_ at 1. rewrite (nth_indep _ 0%nat (at_ L 0)) by (rewrite map_length; unfold n in Hi; lia).
    rewrite map_nth. reflexivity. }
  exists (map (at_ L) p), pat. split; [exact Ip|]. split; [|split].
  - rewrite <- (map_at_range L) at 1. now apply Permutation_map.
  - now rewrite map_length.
  - intros i j Hi Hj. unfold fits in I. rewrite forallb_forall in I.
    specialize (I (i,j)). cbv beta iota in I. rewrite in_pairs in I. specialize (I (conj Hi Hj)).
    apply eqb_prop in I. rewrite <- I. unfold wcol. rewrite !A by lia.
    assert (Bi := Bp i ltac:(lia)). assert (Bj := Bp j ltac:(lia)).
    assert (D : nthN p i <> nthN p j).
    { unfold nthN. intros E. assert (ND : NoDup p).
      { apply (Permutation_NoDup Hp). rewrite <- (map_id (range n)). unfold range. clear.
        rewrite map_id. generalize 0. induction (N.to_nat n) as [|m IH]; intros z; cbn; constructor; auto.
        rewrite in_range_from. lia. }
      rewrite NoDup_nth in ND. apply ND in E; unfold n in *; lia. }
    unfold slook. destruct (N.ltb_spec (nthN p i) (nthN p j)).
    + rewrite (look_bits col a L) by (unfold n in *; lia). fold (wcol col L (nthN p i) (nthN p j)).
      destruct (C (nthN p i) (nthN p j)) as [X|X]; try lia; rewrite X;
        [rewrite N.eqb_refl|rewrite (proj2 (N.eqb_neq b a)) by auto]; reflexivity.
    + rewrite (look_bits col a L) by (unfold n in *; lia). rewrite (h_sym _ H). fold (wcol col L (nthN p j) (nthN p i)).
      destruct (C (nthN p j) (nthN p i)) as [X|X]; try lia; rewrite X;
        [rewrite N.eqb_refl|rewrite (proj2 (N.eqb_neq b a)) by auto]; reflexivity.
Qed.
