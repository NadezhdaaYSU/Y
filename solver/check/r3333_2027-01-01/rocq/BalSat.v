(* Meaning of the auxiliary variables, and soundness of the embedding clauses. *)
Require Import List Bool PArith NArith Arith Lia Permutation FMapPositive.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps Cover Cover2 Apply Local Ticket Deg Pair2 Chart Bal.
Import ListNotations.
Local Open Scope N_scope.

(* ---- any valuation that reads the colours on the edge variables satisfies the base ---- *)
Section Phys.
Variable w : N -> N -> N.
Variable m : N.
Variable s : val.
Hypothesis w_sym : forall u v, w u v = w v u.
Hypothesis w_col : forall u v, w u v < 4.
Hypothesis w_good : forall u v x, u < v -> v < x -> x < m -> ~ (w u v = w u x /\ w u x = w v x).
Hypothesis s_var : forall u v c, u < v -> v < m -> c < 4 -> s (var u v c) = (w u v =? c).
Lemma pos_val u v c : u < m -> v < m -> u <> v -> c < 4 -> lsat s (pos_lit u v c) = (w u v =? c).
Proof. intros. unfold pos_lit. cbn. destruct (N.ltb_spec u v); rewrite s_var by lia; [reflexivity|]. now rewrite w_sym. Qed.
Lemma neg_val u v c : u < m -> v < m -> u <> v -> c < 4 -> lsat s (neg_lit u v c) = negb (w u v =? c).
Proof. intros. unfold neg_lit. cbn. destruct (N.ltb_spec u v); rewrite s_var by lia; [reflexivity|]. now rewrite w_sym. Qed.
Lemma base_ok c : In c (base m) -> csat s c.
Proof.
  unfold base. intros I. apply in_app_or in I as [I|I].
  - unfold alo in I. apply in_flat_map in I as (v & Hv & I). apply in_map_iff in I as (u & <- & Hu). apply in_range in Hv, Hu.
    unfold csat, colours. cbn [map existsb lsat]. rewrite !s_var by lia. pose proof (w_col u v).
    assert (E : w u v = 0 \/ w u v = 1 \/ w u v = 2 \/ w u v = 3) by lia. destruct E as [->|[->|[->| ->]]]; reflexivity.
  - unfold tri in I. apply in_flat_map in I as (x & Hx & I). apply in_flat_map in I as (v & Hv & I). apply in_flat_map in I as (u & Hu & I).
    apply in_map_iff in I as (k & <- & Hk). apply in_range in Hx, Hv, Hu. apply in_colours in Hk.
    unfold csat. cbn [existsb lsat]. rewrite !s_var by lia. pose proof (w_good u v x Hu Hv Hx).
    destruct (N.eqb_spec (w u v) k), (N.eqb_spec (w u x) k), (N.eqb_spec (w v x) k); cbn; auto. exfalso. apply H. split; congruence.
Qed.
Lemma amo_edges_ok c : In c (amo_edges m) -> csat s c.
Proof.
  unfold amo_edges. intros I. apply in_flat_map in I as (v & Hv & I). apply in_flat_map in I as (u & Hu & I). apply in_range in Hv, Hu.
  unfold amo2, colours in I. cbn in I. unfold csat.
  repeat (destruct I as [<-|I]; [cbn [existsb lsat]; rewrite !s_var by lia; rewrite orb_false_r; apply orb_true_iff; rewrite !negb_true_iff, !N.eqb_neq; lia|]).
  destruct I.
Qed.
End Phys.

(* ---- lists ---- *)
Lemma gpairs_map {A B} (f : A -> B) l x y : In (x,y) (gpairs (map f l)) -> exists a b, x = f a /\ y = f b /\ In (a,b) (gpairs l).
Proof.
  induction l as [|a l IH]; intros I; [destruct I|]. cbn [map gpairs] in I |- *. apply in_app_or in I as [I|I].
  - rewrite map_map in I. apply in_map_iff in I as (b & E & I). injection E as <- <-. exists a, b. repeat split; auto. apply in_or_app. left. now apply in_map.
  - destruct (IH I) as (c & d & E1 & E2 & J). exists c, d. repeat split; auto. apply in_or_app. now right.
Qed.
Lemma gpairs_range_from k : forall a i j, In (i,j) (gpairs (range_from a k)) -> a <= i /\ i < j /\ j < a + N.of_nat k.
Proof.
  induction k as [|k IH]; intros a i j; cbn [range_from gpairs]; [intros []|]. rewrite in_app_iff, in_map_iff. intros [(y & E & I)|I].
  - injection E as <- <-. apply in_range_from in I. lia. - apply IH in I. lia.
Qed.
Lemma gpairs_range n i j : In (i,j) (gpairs (range n)) -> i < j /\ j < n.
Proof. intros I. apply gpairs_range_from in I. lia. Qed.
Lemma numbered_from {A} (l : list A) : forall a k i x, In (i,x) (combine (range_from a k) l) -> a <= i /\ i < a + len l /\ nth_error l (N.to_nat (i - a)) = Some x.
Proof.
  induction l as [|y l IH]; intros a k i x I; [destruct (range_from a k); destruct I|]. destruct k as [|k]; [destruct I|]. cbn [range_from combine] in I. destruct I as [I|I].
  - injection I as <- <-. rewrite N.sub_diag. cbn [length nth_error N.to_nat]. repeat split; lia.
  - apply IH in I as (I1 & I2 & I3). cbn [length]. repeat split; try lia. replace (N.to_nat (i - a)) with (S (N.to_nat (i - N.succ a))) by lia. exact I3.
Qed.
Lemma numbered_in {A} (l : list A) i x : In (i,x) (numbered l) -> i < len l /\ nth_error l (N.to_nat i) = Some x.
Proof. intros I. apply numbered_from in I as (_ & I2 & I3). rewrite N.sub_0_r in I3. split; [lia|exact I3]. Qed.
Lemma numbered_N l i x : In (i,x) (numbered l) -> i < len l /\ x = nthN l i.
Proof. intros I. apply numbered_in in I as [I E]. split; [exact I|]. symmetry. unfold nthN. now apply nth_error_nth. Qed.
Lemma gpairs_numbered {A} (l : list A) i x j y : In ((i,x),(j,y)) (gpairs (numbered l)) -> i < j /\ In (i,x) (numbered l) /\ In (j,y) (numbered l).
Proof.
  unfold numbered, range. generalize (N.to_nat (len l)) as k. generalize 0 as a.
  assert (G : forall a k, In ((i,x),(j,y)) (gpairs (combine (range_from a k) l)) -> i < j /\ In (i,x) (combine (range_from a k) l) /\ In (j,y) (combine (range_from a k) l)).
  { induction l as [|z l IH]; intros a k I; [destruct (range_from a k); destruct I|]. destruct k as [|k]; [destruct I|]. cbn [range_from combine gpairs] in I |- *.
    apply in_app_or in I as [I|I].
    - apply in_map_iff in I as ([j' y'] & E & I). injection E as <- <- <- <-. split; [|split; [now left|now right]]. apply numbered_from in I. lia.
    - apply IH in I as (I1 & I2 & I3). split; [exact I1|split; now right]. }
  intros a k. apply G.
Qed.
Lemma amo2_ok s l : (forall x y, In (x,y) (gpairs l) -> s x = true -> s y = true -> False) -> forall c, In c (amo2 l) -> csat s c.
Proof.
  intros A c I. unfold amo2 in I. apply in_map_iff in I as ([x y] & <- & I). specialize (A x y I). unfold csat. cbn. destruct (s x), (s y); auto.
Qed.
Lemma csat_cons s l c : csat s (l :: c) <-> lsat s l = true \/ csat s c.
Proof. unfold csat. cbn. apply orb_true_iff. Qed.
Lemma csat_in s c l : In l c -> lsat s l = true -> csat s c.
Proof. intros I E. unfold csat. apply existsb_exists. eauto. Qed.

(* ---- tables ---- *)
Definition tables_ok : bool := forallb (fun T => (len (tanc T) =? 5) && (len (trest T) =? 11) &&
  forallb (fun p => memN p (tanc T) || memN p (trest T)) (range 16)) tables &&
  forallb (fun K => existsb (fun T => eqb (tty T) (fst K) && eqlb (tanc T) (snd K)) tables) anchors.
Lemma tables_fine : tables_ok = true. Proof. vm_compute. reflexivity. Qed.
Lemma memN_in x l : memN x l = true <-> In x l.
Proof. unfold memN. rewrite existsb_exists. split; [intros (y & I & Y); apply N.eqb_eq in Y; now subst|intros I; exists x; split; [exact I|apply N.eqb_refl]]. Qed.
Lemma table_props T : In T tables -> len (tanc T) = 5 /\ len (trest T) = 11 /\ forall p, p < 16 -> In p (tanc T) \/ In p (trest T).
Proof.
  intros I. pose proof tables_fine as Q. unfold tables_ok in Q. apply andb_true_iff in Q as [Q _]. rewrite forallb_forall in Q. specialize (Q T I).
  apply andb_true_iff in Q as [Q Q3]. apply andb_true_iff in Q as [Q1 Q2]. apply N.eqb_eq in Q1, Q2. split; [exact Q1|split; [exact Q2|]]. intros p Hp.
  rewrite forallb_forall in Q3. specialize (Q3 p ltac:(now apply in_range)). apply orb_true_iff in Q3. now rewrite !memN_in in Q3.
Qed.
Lemma anchor_table K : In K anchors -> exists T, In T tables /\ tty T = fst K /\ tanc T = snd K.
Proof.
  intros I. pose proof tables_fine as Q. unfold tables_ok in Q. apply andb_true_iff in Q as [_ Q]. rewrite forallb_forall in Q. specialize (Q K I).
  apply existsb_exists in Q as (T & IT & Q). apply andb_true_iff in Q as [Q1 Q2]. apply eqb_prop in Q1. unfold eqlb in Q2. destruct (list_eq_dec N.eq_dec (tanc T) (snd K)); [eauto|discriminate].
Qed.
