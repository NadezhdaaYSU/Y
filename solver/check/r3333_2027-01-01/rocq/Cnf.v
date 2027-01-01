(* The formula of a partial colouring of K_m, and what its unsatisfiability says about good colourings. *)
Require Import List Bool PArith NArith Arith Lia FMapPositive.
Require Import Rup.
Import ListNotations.
Local Open Scope N_scope.

(* variable "edge uv (u < v) has colour c" *)
Definition var (u v c : N) : positive := N.succ_pos (4 * (v * (v - 1) / 2 + u) + c).
Definition pos_lit u v c : lit := xO (if u <? v then var u v c else var v u c).
Definition neg_lit u v c : lit := xI (if u <? v then var u v c else var v u c).

Fixpoint range_from (a : N) (k : nat) : list N :=
  match k with O => [] | S k' => a :: range_from (N.succ a) k' end.
Definition range (n : N) : list N := range_from 0 (N.to_nat n).
Definition colours : list N := [0;1;2;3].

Definition alo (m : N) : list clause :=
  flat_map (fun v => map (fun u => map (fun c => xO (var u v c)) colours) (range v)) (range m).
Definition tri (m : N) : list clause :=
  flat_map (fun x => flat_map (fun v => flat_map (fun u =>
    map (fun c => [xI (var u v c); xI (var u x c); xI (var v x c)]) colours) (range v)) (range x)) (range m).
Definition base (m : N) : list clause := alo m ++ tri m.

(* A fact: edge uv has (true) or does not have (false) colour c. *)
Record fact := F { fu : N; fv : N; fc : N; fb : bool }.
Definition unit_of (f : fact) : clause :=
  [if fb f then pos_lit (fu f) (fv f) (fc f) else neg_lit (fu f) (fv f) (fc f)].

Definition formula (m : N) (facts : list fact) (extra : list clause) : list clause :=
  map unit_of facts ++ extra ++ base m.

(* decoding table for variables on at most 60 vertices *)
Definition triples : list (N * N * N) :=
  flat_map (fun v => flat_map (fun u => map (fun c => (u,v,c)) colours) (range v)) (range 60).
Definition table : PM.t (N * N * N) :=
  fold_left (fun t '(u,v,c) => PM.add (var u v c) (u,v,c) t) triples (PM.empty _).
Definition teq (a b : N * N * N) : bool :=
  let '(u,v,c) := a in let '(u',v',c') := b in (u =? u') && (v =? v') && (c =? c').
Lemma table_ok : forallb (fun '(u,v,c) => match PM.find (var u v c) table with
    Some t => teq t (u,v,c) | None => false end) triples = true.
Proof. vm_compute. reflexivity. Qed.

Lemma in_range_from k : forall a x, In x (range_from a k) <-> a <= x < a + N.of_nat k.
Proof.
  induction k as [|k IH]; intros a x; cbn [range_from In].
  - lia.
  - rewrite IH. lia.
Qed.
Lemma in_range n x : In x (range n) <-> x < n.
Proof. unfold range. rewrite in_range_from, N2Nat.id. lia. Qed.
Lemma in_colours c : In c colours <-> c < 4.
Proof. cbn. lia. Qed.

Lemma table_find u v c : u < v -> v < 60 -> c < 4 -> PM.find (var u v c) table = Some (u,v,c).
Proof.
  intros H1 H2 H3. pose proof table_ok as T. rewrite forallb_forall in T.
  specialize (T (u,v,c)). cbv beta iota in T.
  destruct (PM.find (var u v c) table) as [[[u' v'] c']|].
  - unfold teq in T. f_equal. symmetry.
    assert (I : In (u,v,c) triples).
    { unfold triples. apply in_flat_map. exists v. split; [now apply in_range|].
      apply in_flat_map. exists u. split; [now apply in_range|].
      apply in_map_iff. exists c. split; [reflexivity|now apply in_colours]. }
    apply T in I. apply andb_true_iff in I as [I I3]. apply andb_true_iff in I as [I1 I2].
    apply N.eqb_eq in I1, I2, I3. now subst.
  - exfalso. discriminate T. unfold triples. apply in_flat_map. exists v. split; [now apply in_range|].
    apply in_flat_map. exists u. split; [now apply in_range|].
    apply in_map_iff. exists c. split; [reflexivity|now apply in_colours].
Qed.

Section Sem.
(* w u v is the colour of the edge between the u-th and v-th chosen vertices *)
Variable w : N -> N -> N.
Variable m : N.
Hypothesis m60 : m <= 60.
Hypothesis w_sym : forall u v, u < m -> v < m -> w u v = w v u.
Hypothesis w_col : forall u v, u < v -> v < m -> w u v < 4.
Hypothesis w_good : forall u v x, u < v -> v < x -> x < m -> ~ (w u v = w u x /\ w u x = w v x).

Definition sigma : val := fun x => match PM.find x table with
  | Some (u,v,c) => w u v =? c | None => false end.
Lemma sigma_var u v c : u < v -> v < m -> c < 4 -> sigma (var u v c) = (w u v =? c).
Proof. intros. unfold sigma. rewrite table_find by lia. reflexivity. Qed.

Definition fact_ok (f : fact) : Prop :=
  fu f < m /\ fv f < m /\ fu f <> fv f /\ fc f < 4 /\ (w (fu f) (fv f) =? fc f) = fb f.

Lemma unit_ok f : fact_ok f -> csat sigma (unit_of f).
Proof.
  destruct f as [u v c b]. intros (Hu & Hv & Hn & Hc & Hb). cbn in *.
  unfold csat, unit_of, pos_lit, neg_lit. cbn. rewrite orb_false_r.
  destruct (N.ltb_spec u v); destruct b; cbn; rewrite sigma_var by lia;
    try rewrite (w_sym v u) by lia; rewrite Hb; reflexivity.
Qed.
Lemma alo_ok c : In c (alo m) -> csat sigma c.
Proof.
  unfold alo. rewrite in_flat_map. intros (v & Hv & H). apply in_map_iff in H as (u & <- & Hu).
  apply in_range in Hv, Hu. unfold csat, colours. cbn [map existsb lsat].
  rewrite !sigma_var by lia. pose proof (w_col u v Hu Hv).
  assert (E : w u v = 0 \/ w u v = 1 \/ w u v = 2 \/ w u v = 3) by lia.
  destruct E as [->|[->|[->| ->]]]; reflexivity.
Qed.
Lemma tri_ok c : In c (tri m) -> csat sigma c.
Proof.
  unfold tri. rewrite in_flat_map. intros (x & Hx & H). apply in_flat_map in H as (v & Hv & H).
  apply in_flat_map in H as (u & Hu & H). apply in_map_iff in H as (k & <- & Hk).
  apply in_range in Hx, Hv, Hu. apply in_colours in Hk.
  unfold csat. cbn [existsb lsat]. rewrite !sigma_var by lia.
  pose proof (w_good u v x Hu Hv Hx).
  destruct (N.eqb_spec (w u v) k), (N.eqb_spec (w u x) k), (N.eqb_spec (w v x) k); cbn; auto.
  exfalso. apply H. split; congruence.
Qed.

Theorem formula_sat facts extra :
  Forall fact_ok facts -> (forall c, In c extra -> csat sigma c) -> sat sigma (formula m facts extra).
Proof.
  intros HF HE c H. unfold formula in H. apply in_app_or in H as [H|H].
  - apply in_map_iff in H as (f & <- & Hf). apply unit_ok. rewrite Forall_forall in HF. auto.
  - apply in_app_or in H as [H|H]; [auto|]. unfold base in H. apply in_app_or in H as [H|H].
    + now apply alo_ok. + now apply tri_ok.
Qed.
Theorem refute facts extra :
  unsat (formula m facts extra) -> Forall fact_ok facts -> (forall c, In c extra -> csat sigma c) -> False.
Proof. intros U HF HE. exact (U sigma (formula_sat facts extra HF HE)). Qed.
End Sem.
