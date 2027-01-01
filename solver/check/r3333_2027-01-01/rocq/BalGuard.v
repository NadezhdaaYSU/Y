(* Soundness of the guard clauses. *)
Require Import List Bool PArith NArith Arith Lia Permutation FMapPositive.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps Cover Cover2 Apply Local Ticket Deg Pair2 Chart Bal BalSat BalEmb.
Import ListNotations.
Local Open Scope N_scope.

Lemma mask_bit l x : N.testbit (mask l) x = memN x l.
Proof.
  induction l as [|y l IH]; [apply N.bits_0|]. cbn [mask fold_right]. fold (mask l). rewrite N.lor_spec, IH, N.shiftl_1_l, N.pow2_bits_eqb.
  unfold memN. cbn [existsb]. now rewrite (N.eqb_sym y x).
Qed.
Definition sw23 (c : N) : N := match c with 2 => 3 | 3 => 2 | _ => c end.
Lemma sw23_perm : perm4 sw23 = true. Proof. reflexivity. Qed.
Lemma sw23_eq a b : a < 4 -> b < 4 -> (sw23 a =? b) = (a =? sw23 b).
Proof.
  intros A B. assert (Da : a = 0 \/ a = 1 \/ a = 2 \/ a = 3) by lia. assert (Db : b = 0 \/ b = 1 \/ b = 2 \/ b = 3) by lia.
  destruct Da as [->|[->|[-> | ->]]]; destruct Db as [->|[->|[-> | ->]]]; reflexivity.
Qed.
(* positions of an ordered reference support inside a placed template *)
Lemma pos_supports col P t n S k : (n = 15 \/ n = 16) -> (k = 4 \/ k = 5) -> vlist P -> placed col 2 P t n -> len S = k -> NoDup S ->
  (forall x, In x S -> In x P) -> is_ref col S 2 -> In (map (fun x => pos_in x P) S) (supports t (range n) k 0 1).
Proof.
  intros Hn Hk V [T1 T2] LS NS IS RS. set (s := map (fun x => pos_in x P) S).
  assert (Ls : len s = k) by (unfold s; rewrite map_length; exact LS).
  assert (As : forall a, a < k -> at_ P (nthN s a) = at_ S a /\ nthN s a < n) by (intros a Ha; rewrite <- T1; apply at_pos; [exact IS|lia]).
  unfold supports. replace (N.to_nat k) with (length s) by lia. apply (tuples_complete t (range n) k 0 1 s []).
  - cbn [app]. intros a b Hab Hb. rewrite Ls in Hb. destruct (As a ltac:(lia)) as [A1 A2]. destruct (As b Hb) as [B1 B2].
    assert (D : nthN s a <> nthN s b) by (intros E; rewrite E, B1 in A1; apply at_inj in A1; try assumption; lia).
    split; [exact D|]. specialize (T2 _ _ A2 B2 D). unfold wcol in T2. rewrite A1, B1 in T2.
    specialize (RS a b Hab ltac:(lia)). unfold wcol in RS. rewrite T2, LS in RS. unfold refcol in *. change (lo_of 2) with 0 in RS. change (hi_of 2) with 1 in RS.
    pose proof (tcol_lt t (nthN s a) (nthN s b)) as Lt. unfold pal in RS. destruct (N.ltb_spec (tcol t (nthN s a) (nthN s b)) 2); destruct (adj k a b); lia.
  - intros x Ix. apply in_range. unfold s in Ix. apply in_map_iff in Ix as (v & <- & Iv). rewrite <- T1. apply pos_in_spec. auto.
Qed.

Lemma guard_ex3 col r u P t n : host col -> (r < 60)%nat -> (u < 60)%nat -> r <> u -> col r u = 3 -> 15 <= deg col u 3 ->
  (n = 15 \/ n = 16) -> vlist P -> placed col 2 P t n -> (forall x, In x P <-> In x (nb col r 2)) ->
  exists i, i < len (fam t n) /\ forall x, x < n -> N.testbit (nthN (fam t n) i) x = (col u (at_ P x) =? 3).
Proof.
  intros H Hr Hu D C Du Hn V Pl IP.
  pose proof (T_len col H r u Hr D C) as LT. pose proof (deg_le16 col u 3 H Hu ltac:(lia)).
  assert (Ar : exists S0 S1 S2, arranged col r (T col r u) S0 S1 S2 /\ (len S2 = 4 \/ len S2 = 5)).
  { pose proof (T_vlist col r u Hr) as TV. pose proof (T_no3 col H r u Hr Hu D C) as TN. assert (Lt : len (T col r u) = 14 \/ len (T col r u) = 15) by lia. destruct Lt as [Lt|Lt].
    - destruct (arrange14 col H r _ TV TN Lt) as (S0 & S1 & S2 & A & Sz). exists S0, S1, S2. split; [exact A|]. destruct Sz as [(_ & _ & ->)|[(_ & _ & ->)|(_ & _ & ->)]]; auto.
    - destruct (arrange15 col H r _ TV TN Lt) as (S0 & S1 & S2 & A & _ & _ & L2). exists S0, S1, S2. auto. }
  destruct Ar as (S0 & S1 & S2 & A & L2).
  assert (I2 : forall x, In x S2 <-> (x < 60)%nat /\ x <> u /\ x <> r /\ col u x = 3 /\ col r x = 2).
  { intros x. pose proof (ar2 _ _ _ _ _ _ A) as Q. split; intros I.
    - apply (Permutation_in _ (Permutation_sym Q)) in I. apply cl_in' in I as [I E]. apply T_in in I. tauto.
    - apply (Permutation_in _ Q). apply cl_in'. split; [apply T_in|]; tauto. }
  assert (N2 : NoDup S2) by (apply (Permutation_NoDup (ar2 _ _ _ _ _ _ A)); apply NoDup_filter; pose proof (T_vlist col r u Hr) as [X _]; now inversion X).
  assert (IS : forall x, In x S2 -> In x P) by (intros x I; apply IP, nb_in; apply I2 in I; tauto).
  pose proof (pos_supports col P t n S2 (len S2) Hn L2 V Pl eq_refl N2 IS (ar_r2 _ _ _ _ _ _ A)) as Is.
  set (s := map (fun x => pos_in x P) S2) in *.
  assert (IF : In (mask s) (fam t n)).
  { unfold fam. apply nodup_In, in_or_app. destruct L2 as [L2|L2]; rewrite L2 in Is; [right|left]; now apply in_map. }
  destruct (In_nth _ _ 0 IF) as (i & Hi & Ei). exists (N.of_nat i). split; [lia|]. intros x Hx. unfold nthN. rewrite Nat2N.id, Ei, mask_bit.
  assert (Ixp : In (at_ P x) P) by (apply at_in; rewrite (proj1 Pl); exact Hx). pose proof Ixp as Ixr. apply IP in Ixr. apply nb_in in Ixr as (X1 & X2 & X3).
  assert (Iff : In x s <-> col u (at_ P x) = 3).
  { unfold s. rewrite in_map_iff. split.
    - intros (v & E & I). pose proof (proj2 (pos_in_spec v P (IS v I))) as Q. rewrite E in Q. rewrite Q. now apply I2 in I.
    - intros E. assert (Dv : at_ P x <> u) by (intros Y; rewrite Y in X3; congruence).
      assert (Iv : In (at_ P x) S2) by (apply I2; repeat split; auto). exists (at_ P x). split; [|exact Iv].
      destruct (pos_in_spec (at_ P x) P Ixp) as [Q1 Q2]. apply at_inj in Q2; auto; [apply V|rewrite (proj1 Pl); exact Hx]. }
  destruct (N.eqb_spec (col u (at_ P x)) 3) as [E|E]; [now apply memN_in, Iff|]. apply not_true_iff_false. intros Q. now apply memN_in, Iff in Q.
Qed.
Lemma placed_23 col P t n : placed col 3 P t n -> placed (cperm sw23 col) 2 P t n.
Proof.
  intros [L C]. split; [exact L|]. intros x y Hx Hy D. unfold wcol, cperm. fold (wcol col P x y). rewrite C by assumption.
  pose proof (tcol_lt t x y) as Lt. assert (E : tcol t x y = 0 \/ tcol t x y = 1 \/ tcol t x y = 2) by lia. destruct E as [->|[-> | ->]]; reflexivity.
Qed.
Lemma guard_ex2 col r u P t n : host col -> (r < 60)%nat -> (u < 60)%nat -> r <> u -> col r u = 2 -> 15 <= deg col u 2 ->
  (n = 15 \/ n = 16) -> vlist P -> placed col 3 P t n -> (forall x, In x P <-> In x (nb col r 3)) ->
  exists i, i < len (fam t n) /\ forall x, x < n -> N.testbit (nthN (fam t n) i) x = (col u (at_ P x) =? 2).
Proof.
  intros H Hr Hu D C Du Hn V Pl IP. destruct (guard_ex3 (cperm sw23 col) r u P t n (host_perm _ _ sw23_perm H) Hr Hu D) as (i & Hi & Q); auto.
  - unfold cperm. now rewrite C. - pose proof (proj1 (deg_perm sw23 col u 2 H sw23_perm ltac:(lia))) as E. cbn [sw23] in E. now rewrite E. - now apply placed_23.
  - intros x. rewrite IP. pose proof (proj2 (deg_perm sw23 col r 3 H sw23_perm ltac:(lia))) as E. cbn [sw23] in E. now rewrite E.
  - exists i. split; [exact Hi|]. intros x Hx. rewrite Q by exact Hx. unfold cperm. now rewrite sw23_eq by (try apply (h_rng _ H); lia).
Qed.

Section Clauses.
Variable w : N -> N -> N.
Variable n : N.
Variable s : val.
Hypothesis w_sym : forall u v, w u v = w v u.
Hypothesis s_var : forall u v c, u < v -> v < n -> c < 4 -> s (var u v c) = (w u v =? c).
Theorem guard_clauses_ok g u k W FM i : i < len FM -> len FM <= 120 -> k < 4 -> u < n -> (forall v, In v W -> v < n /\ v <> u) ->
  (forall x, x < len W -> N.testbit (nthN FM i) x = (w u (nthN W x) =? k)) -> (forall j, j < 120 -> s (selv g j) = (i =? j)) ->
  forall c, In c (guard_clauses g u k W FM) -> csat s c.
Proof.
  intros Hi HF Hk Hu BW Q Ss c I. unfold guard_clauses in I. destruct I as [<-|I].
  - apply (csat_in s _ (xO (selv g i))); [apply in_map_iff; exists i; split; [reflexivity|now apply in_range]|]. cbn [lsat]. rewrite Ss by lia. apply N.eqb_refl.
  - apply in_flat_map in I as ([j z] & Ij & I). apply numbered_N in Ij as [Ij ->]. apply in_map_iff in I as ([x v] & <- & Ix). apply numbered_N in Ix as [Ix ->].
    apply csat_cons. cbn [lsat]. rewrite Ss by lia. destruct (N.eqb_spec i j) as [<-|D]; [right|left; reflexivity].
    destruct (BW (nthN W x) ltac:(now apply nthN_in)) as [B1 B2]. specialize (Q x Ix). unfold csat. cbn [existsb]. rewrite orb_false_r.
    destruct (N.testbit (nthN FM i) x); [rewrite (pos_val w n s w_sym s_var)|rewrite (neg_val w n s w_sym s_var)]; auto; now rewrite <- Q.
Qed.
End Clauses.
Lemma fam_small : forallb (fun t => forallb (fun n => len (fam t n) <=? 120) [15;16]) [false;true] = true.
Proof. vm_compute. reflexivity. Qed.
