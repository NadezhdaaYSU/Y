(* A critical neighbourhood read through the six ordered anchor tables. *)
Require Import List Bool PArith NArith Arith Lia Permutation.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps Cover Cover2 Apply Local Ticket Deg Pair2.
Import ListNotations.
Local Open Scope N_scope.

(* a chart sends the vertices of a neighbourhood to distinct positions of a 16-vertex template, colours preserved *)
Definition chart (col : coloring) (u : nat) (o : N) (t : bool) (rho : nat -> N) : Prop :=
  (forall v, In v (nb col u o) -> rho v < 16) /\
  (forall v w, In v (nb col u o) -> In w (nb col u o) -> v <> w -> rho v <> rho w /\ col v w = pal o (tcol t (rho v) (rho w))).
Theorem chart_ex col u o : host col -> (u < 60)%nat -> o < 4 -> 15 <= deg col u o -> exists t rho, chart col u o t rho.
Proof.
  intros H Hu Ho D. pose proof (deg_le16 col u o H Hu Ho). assert (Hn : deg col u o = 15 \/ deg col u o = 16) by lia.
  destruct (place col o (nb col u o) (deg col u o) H Ho (nb_vlist col u o) (nbrs_free col u o _ H Hu (nb_nbrs col u o)) eq_refl Hn) as (t & P & PP & [LP CP]).
  assert (Q : forall v, In v (nb col u o) -> pos_in v P < deg col u o /\ at_ P (pos_in v P) = v).
  { intros v I. apply (Permutation_in _ PP) in I. rewrite <- LP. now apply pos_in_spec. }
  exists t, (fun v => pos_in v P). split.
  - intros v I. apply Q in I. lia.
  - intros v w Iv Iw N. destruct (Q v Iv) as [V1 V2], (Q w Iw) as [W1 W2]. assert (N' : pos_in v P <> pos_in w P) by (intros E; apply N; now rewrite <- V2, E, W2).
    split; [exact N'|]. pose proof (CP _ _ V1 W1 N') as X. unfold wcol in X. now rewrite V2, W2 in X.
Qed.
(* the six tables: template and ordered anchor, free of template colour 2, colour 0 along the pentagon *)
Definition anchors : list (bool * list N) :=
  [(false,[0;1;11;3;12]);(true,[0;1;11;3;15]);(true,[0;1;13;2;10]);(true,[0;10;2;13;1]);(true,[0;12;3;2;8]);(true,[0;12;13;7;15])].
Definition moves (t : bool) : list (list N) := filter (aut_ok t 16) (auts t 16).
Definition leqb (a b : list N) : bool := if list_eq_dec N.eq_dec a b then true else false.
Definition anch_one (t : bool) (G : list (list N)) (s : list N) : bool := existsb (fun '(t',a) => eqb t' t && existsb (fun h => leqb (map (nthN h) s) a) G) anchors.
Definition anch_ok : bool := forallb (fun t => let G := moves t in forallb (anch_one t G) (supports t (range 16) 5 0 1)) [false;true].
Lemma anch_all : anch_ok = true. Proof. vm_compute. reflexivity. Qed.
Lemma anch_one_ok t s : In s (supports t (range 16) 5 0 1) -> anch_one t (moves t) s = true.
Proof.
  intros I. pose proof anch_all as Q. unfold anch_ok in Q. rewrite forallb_forall in Q. specialize (Q t ltac:(destruct t; cbn; auto)).
  rewrite forallb_forall in Q. exact (Q s I).
Qed.
Theorem anchored col u o t rho (A : list nat) : chart col u o t rho -> len A = 5 -> (forall v, In v A -> In v (nb col u o)) -> NoDup A ->
  (forall i j, i < j -> j < 5 -> col (at_ A i) (at_ A j) = pal o (refcol 0 1 5 i j)) ->
  exists k rho', In k anchors /\ chart col u o (fst k) rho' /\ forall i, i < 5 -> rho' (at_ A i) = nthN (snd k) i.
Proof.
  intros [C1 C2] LA IA NA RA. set (s := map rho A).
  assert (Ls : len s = 5) by (unfold s; rewrite map_length; exact LA).
  assert (Es : forall i, i < 5 -> nthN s i = rho (at_ A i)).
  { intros i Hi. unfold nthN, s, at_. rewrite (nth_indep _ 0 (rho 0%nat)) by (rewrite map_length; lia). now rewrite map_nth. }
  assert (Is : In s (supports t (range 16) 5 0 1)).
  { unfold supports. replace (N.to_nat 5) with (length s) by lia. apply (tuples_complete t (range 16) 5 0 1 s []).
    - cbn [app]. intros i j Hij Hj. rewrite Ls in Hj. rewrite !Es by lia.
      assert (N : at_ A i <> at_ A j) by (intros E; apply at_inj in E; auto; lia).
      destruct (C2 (at_ A i) (at_ A j)) as [D E]; auto; try (apply IA, at_in; lia). split; [exact D|].
      rewrite RA in E by lia. unfold pal in E. destruct (N.ltb_spec (refcol 0 1 5 i j) o), (N.ltb_spec (tcol t (rho (at_ A i)) (rho (at_ A j))) o); lia.
    - intros x Ix. unfold s in Ix. apply in_map_iff in Ix as (v & <- & Iv). apply in_range. auto. }
  pose proof (anch_one_ok t s Is) as Q. unfold anch_one in Q. apply existsb_exists in Q as ([t' a] & Ik & Q). apply andb_true_iff in Q as [Et Q]. apply eqb_prop in Et. subst t'.
  apply existsb_exists in Q as (h & Ih & Q). unfold leqb in Q. destruct (list_eq_dec N.eq_dec (map (nthN h) s) a) as [Ea|]; [|discriminate].
  unfold moves in Ih. apply filter_In in Ih as [_ Gh].
  exists (t,a), (fun v => nthN h (rho v)). split; [exact Ik|]. split.
  - split; [intros v I; apply (g_lt t 16 h Gh); auto|]. intros v w Iv Iw N. destruct (C2 v w Iv Iw N) as [D E].
    destruct (g_pair t 16 h Gh (rho v) (rho w) (C1 v Iv) (C1 w Iw) D) as [G1 G2]. split; [exact G1|]. cbn [fst]. now rewrite G2.
  - intros i Hi. cbn [snd]. rewrite <- Ea. unfold nthN at 2. rewrite (nth_indep _ 0 (nthN h 0)) by (rewrite map_length; lia). rewrite map_nth. fold (nthN s i). now rewrite Es.
Qed.
(* finite choice *)
Lemma choice {A} (d : A) (R : N -> A -> Prop) n : (forall u, u < n -> exists y, R u y) -> exists f, forall u, u < n -> R u (f u).
Proof.
  rewrite <- (N2Nat.id n). induction (N.to_nat n) as [|m IH]; intros E.
  - exists (fun _ => d). intros u Hu. lia.
  - destruct IH as [f F]; [intros u Hu; apply E; lia|]. destruct (E (N.of_nat m) ltac:(lia)) as [y Y].
    exists (fun u => if u =? N.of_nat m then y else f u). intros u Hu. destruct (N.eqb_spec u (N.of_nat m)) as [->|D]; [exact Y|]. apply F. lia.
Qed.
