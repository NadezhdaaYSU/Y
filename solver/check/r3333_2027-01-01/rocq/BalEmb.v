(* Soundness of one embedding block. *)
Require Import List Bool PArith NArith Arith Lia Permutation FMapPositive.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps Cover Cover2 Apply Local Ticket Deg Pair2 Chart Bal BalSat.
Import ListNotations.
Local Open Scope N_scope.

Lemma nodupb_ok l : nodupb l = true -> NoDup l.
Proof.
  induction l as [|x l IH]; cbn; intros E; [constructor|]. apply andb_true_iff in E as [E1 E2]. constructor; [|auto].
  apply negb_true_iff in E1. intros I. apply memN_in in I. congruence.
Qed.
Lemma nth_colours {A} (f : N -> A) q d : q < 4 -> nth (N.to_nat q) (map f colours) d = f q.
Proof. intros. assert (D : q = 0 \/ q = 1 \/ q = 2 \/ q = 3) by lia. destruct D as [->|[->|[->| ->]]]; reflexivity. Qed.
Lemma same_all_ok l : same_all l = true -> forall i, i < len l -> nthN l i = hd 0 l.
Proof.
  destruct l as [|x l]; [discriminate|]. cbn [same_all hd]. rewrite forallb_forall. intros A i Hi. unfold nthN.
  destruct (N.to_nat i) as [|k] eqn:E; [reflexivity|]. cbn. symmetry. apply N.eqb_eq, A, nth_In. cbn [length] in Hi. lia.
Qed.
Lemma samel_all_ok l : samel_all l = true -> forall i, i < len l -> nth (N.to_nat i) l [] = hd [] l.
Proof.
  destruct l as [|x l]; [discriminate|]. cbn [samel_all hd]. rewrite forallb_forall. intros A i Hi.
  destruct (N.to_nat i) as [|k] eqn:E; [reflexivity|]. cbn. assert (I : In (nth k l []) l) by (apply nth_In; cbn [length] in Hi; lia).
  apply A in I. unfold eqlb in I. now destruct (list_eq_dec N.eq_dec x (nth k l [])).
Qed.

Lemma map_nodup {A B} (f : A -> B) l : NoDup l -> (forall x y, In x l -> In y l -> f x = f y -> x = y) -> NoDup (map f l).
Proof.
  induction l as [|x l IH]; intros N I; [constructor|]. inversion N; subst. cbn. constructor; [|apply IH; auto; intros; apply I; auto; now right].
  intros J. apply in_map_iff in J as (y & E & J). apply I in E; [subst; contradiction|now right|now left].
Qed.
Lemma NoDup_app_disj {A} {a b : list A} {x} : NoDup (a ++ b) -> In x a -> In x b -> False.
Proof.
  induction a as [|y a IH]; cbn; intros N I J; [destruct I|]. inversion N; subst. destruct I as [->|I]; [apply H1, in_or_app; now right|auto].
Qed.
Lemma index_of_in x l : In x l -> index_of x l < len l.
Proof.
  induction l as [|y l IH]; intros I; [destruct I|]. cbn [index_of length]. destruct (N.eqb_spec x y); [lia|]. destruct I as [I|I]; [congruence|]. specialize (IH I). lia.
Qed.
Section Block.
Variable col : coloring.
Hypothesis H : host col.
Variable vs : list nat.
Hypothesis V : vlist vs.
Variable n : N.
Hypothesis Hn : len vs = n.
Let w := wcol col vs.
Variable m : PM.t N.
Hypothesis Km : forall u v c, u < n -> v < n -> known m u v = Some c -> w u v = c.
Variables (u o : N) (A W : list N).
Hypothesis Ok : block_ok m n u o A W = true.
Hypothesis Ho : o = 2 \/ o = 3.
Hypothesis Hd15 : 15 <= deg col (at_ vs u) o.

Definition dT : table := (false, [], []).
Definition tabof (k : N) : table := nth (N.to_nat k) tables dT.
Record witness (k0 : N) (rho : N -> N) : Prop := {
  wt_k : k0 < 6;
  wt_a : forall i, i < len W -> (w u (nthN W i) =? o) = (rho i <? 11);
  wt_b : forall i a, i < len W -> rho i < 11 -> a < 5 -> w (nthN A a) (nthN W i) = acol o (tabof k0) a (rho i);
  wt_c : forall i i', i < i' -> i' < len W -> rho i < 11 -> rho i' < 11 -> rho i <> rho i' /\ w (nthN W i) (nthN W i') = scol o (tabof k0) (rho i) (rho i') }.

Lemma ok_parts : len A = 5 /\ len W <= 26 /\ (forall a, In a A -> w u a = o) /\
  (forall i j, i < j -> j < 5 -> w (nthN A i) (nthN A j) = pal o (refcol 0 1 5 i j)) /\ NoDup (u :: A ++ W) /\ (forall v, In v (u :: A ++ W) -> v < n).
Proof.
  unfold block_ok in Ok. repeat (apply andb_true_iff in Ok as [Ok ?Q]). apply N.eqb_eq in Ok. apply N.leb_le in Q3. rewrite forallb_forall in Q, Q2.
  assert (B : forall v, In v (u :: A ++ W) -> v < n) by (intros v I; now apply N.ltb_lt, Q).
  assert (Bu : u < n) by (apply B; now left). assert (BA : forall a, In a A -> a < n) by (intros a I; apply B; right; apply in_or_app; now left).
  assert (KK : forall x y c, x < n -> y < n -> kis m x y c = true -> w x y = c).
  { intros x y c Hx Hy E. unfold kis in E. destruct (known m x y) as [k|] eqn:F; [|discriminate]. apply N.eqb_eq in E. subst. now apply Km. }
  split; [exact Ok|]. split; [exact Q3|]. split; [intros a I; apply KK; auto|]. split; [|split; [now apply nodupb_ok|exact B]].
  intros i j Hij Hj. unfold pent in Q1. rewrite forallb_forall in Q1. specialize (Q1 (i,j)). rewrite in_pairs in Q1. specialize (Q1 (conj Hij Hj)). cbv beta iota in Q1.
  apply KK; auto; apply BA, nthN_in; lia.
Qed.
Theorem witness_ex : exists k0 rho, witness k0 rho.
Proof.
  destruct ok_parts as (LA & LW & UA & PA & ND & BD). inversion ND as [|? ? ND1 ND2]; subst.
  assert (Bu : u < len vs) by (apply BD; now left). assert (Hu : (at_ vs u < 60)%nat) by now apply at_lt.
  assert (Ho4 : o < 4) by lia.
  assert (NDA : NoDup A) by now apply NoDup_app_remove_r in ND2.
  assert (Dv : forall x, In x (A ++ W) -> at_ vs x <> at_ vs u).
  { intros x I E. apply at_inj in E; [|apply V|apply BD; now right|exact Bu]. subst. contradiction. }
  assert (Inb : forall x, In x (A ++ W) -> w u x = o -> In (at_ vs x) (nb col (at_ vs u) o)).
  { intros x I E. apply nb_in. split; [apply at_lt; [exact V|apply BD; now right]|]. split; [now apply Dv|exact E]. }
  destruct (chart_ex col (at_ vs u) o H Hu Ho4 Hd15) as (t & rho & C).
  assert (IA : forall x, In x A -> In x (A ++ W)) by (intros; apply in_or_app; now left).
  assert (IW : forall x, In x W -> In x (A ++ W)) by (intros; apply in_or_app; now right).
  assert (EA : forall i, i < 5 -> at_ (map (at_ vs) A) i = at_ vs (nthN A i)) by (intros; apply at_map; lia).
  destruct (anchored col (at_ vs u) o t rho (map (at_ vs) A) C) as (K & rho' & IK & C' & RA).
  - now rewrite map_length.
  - intros v I. apply in_map_iff in I as (x & <- & I). auto.
  - apply map_nodup; [exact NDA|]. intros x y Ix Iy E. apply at_inj in E; auto; [apply V| |]; apply BD; right; auto.
  - intros i j Hij Hj. rewrite !EA by lia. now apply PA.
  - destruct (anchor_table K IK) as (T & IT & T1 & T2). destruct (table_props T IT) as (P1 & P2 & P3).
    destruct (In_nth tables T dT IT) as (kn & Hkn & Ekn).
    destruct C' as [CR CC].
    assert (Rs : forall i, i < len W -> w u (nthN W i) = o -> index_of (rho' (at_ vs (nthN W i))) (trest T) < 11 /\
              nthN (trest T) (index_of (rho' (at_ vs (nthN W i))) (trest T)) = rho' (at_ vs (nthN W i))).
    { intros i Hi E. set (x := nthN W i) in *. assert (Ix : In x W) by now apply nthN_in. assert (Jx := Inb x (IW x Ix) E). pose proof (CR _ Jx) as Rx.
      assert (Q : In (rho' (at_ vs x)) (trest T)).
      { destruct (P3 _ Rx) as [Z|Z]; [exfalso|exact Z]. apply (In_nth _ _ 0) in Z as (a & Ha & Ea). rewrite T2 in *.
        assert (Ha5 : N.of_nat a < 5) by lia. specialize (RA (N.of_nat a) Ha5). unfold nthN in RA at 1. rewrite Nat2N.id, Ea in RA. rewrite EA in RA by exact Ha5.
        assert (Iy : In (nthN A (N.of_nat a)) A) by (apply nthN_in; lia).
        assert (Dxy : at_ vs (nthN A (N.of_nat a)) <> at_ vs x).
        { intros X. apply at_inj in X; [|apply V|apply BD; right; auto|apply BD; right; auto]. rewrite X in Iy. now apply (NoDup_app_disj ND2 Iy). }
        apply (CC _ _ (Inb _ (IA _ Iy) (UA _ Iy)) Jx Dxy). exact RA. }
      apply (index_of_in _ _) in Q. rewrite P2 in Q. split; [exact Q|]. apply index_of_nth. rewrite P2. exact Q. }
    exists (N.of_nat kn), (fun i => if w u (nthN W i) =? o then index_of (rho' (at_ vs (nthN W i))) (trest T) else 11).
    assert (ET : tabof (N.of_nat kn) = T) by (unfold tabof; now rewrite Nat2N.id).
    constructor.
    + change (length tables) with 6%nat in Hkn. lia.
    + intros i Hi. destruct (N.eqb_spec (w u (nthN W i)) o) as [E|E]; [|reflexivity]. symmetry. apply N.ltb_lt. now apply Rs.
    + intros i a Hi Hr Ha. rewrite ET. destruct (N.eqb_spec (w u (nthN W i)) o) as [E|E]; [|lia]. destruct (Rs i Hi E) as [R1 R2]. unfold acol. rewrite R2, T1, T2.
      rewrite <- RA by exact Ha. rewrite EA by exact Ha. assert (Iy : In (nthN A a) A) by (apply nthN_in; lia). assert (Ix : In (nthN W i) W) by now apply nthN_in.
      apply CC; auto. intros X. apply at_inj in X; [|apply V|apply BD; right; auto|apply BD; right; auto]. rewrite X in Iy. now apply (NoDup_app_disj ND2 Iy).
    + intros i i' Hi Hi' Hr Hr'. rewrite ET. destruct (N.eqb_spec (w u (nthN W i)) o) as [E|E]; [|lia]. destruct (N.eqb_spec (w u (nthN W i')) o) as [E'|E']; [|lia].
      destruct (Rs i ltac:(lia) E) as [R1 R2]. destruct (Rs i' Hi' E') as [R1' R2']. unfold scol. rewrite R2, R2', T1.
      assert (Ix : In (nthN W i) W) by (apply nthN_in; lia). assert (Ix' : In (nthN W i') W) by now apply nthN_in.
      assert (NW : NoDup W) by now apply NoDup_app_remove_l in ND2.
      assert (Dn : nthN W i <> nthN W i') by (unfold nthN; intros X; rewrite NoDup_nth in NW; apply NW in X; lia).
      assert (Dx : at_ vs (nthN W i) <> at_ vs (nthN W i')) by (intros X; apply at_inj in X; [contradiction|apply V|apply BD; right; auto|apply BD; right; auto]).
      destruct (CC _ _ (Inb _ (IW _ Ix) E) (Inb _ (IW _ Ix') E') Dx) as [C1 C2]. split; [|exact C2]. intros X. apply C1. now rewrite <- R2, X, R2'.
Qed.
End Block.
