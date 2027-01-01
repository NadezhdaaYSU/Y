(* Good colourings of a host graph on 60 vertices, and how an unsatisfiable formula excludes a pattern in them. *)
Require Import List Bool PArith NArith Arith Lia Permutation.
Require Import Rup Cnf.
Import ListNotations.
Local Open Scope N_scope.

Definition coloring := nat -> nat -> N.
Record host (col : coloring) : Prop := {
  h_sym : forall u v, col u v = col v u;
  h_rng : forall u v, col u v < 4;
  h_good : forall u v w, (u < 60)%nat -> (v < 60)%nat -> (w < 60)%nat -> u <> v -> u <> w -> v <> w ->
           ~ (col u v = col u w /\ col u w = col v w) }.

(* permuting the colours *)
Definition cperm (p : N -> N) (col : coloring) : coloring := fun u v => p (col u v).
Definition perm4 (p : N -> N) : bool :=
  forallb (fun a => (p a <? 4) && forallb (fun b => (a =? b) || negb (p a =? p b)) colours) colours.
Lemma perm4_spec p : perm4 p = true ->
  (forall a, a < 4 -> p a < 4) /\ (forall a b, a < 4 -> b < 4 -> p a = p b -> a = b).
Proof.
  intros H. unfold perm4 in H. rewrite forallb_forall in H. split.
  - intros a Ha. apply in_colours in Ha. apply H in Ha. apply andb_true_iff in Ha as [Ha _]. now apply N.ltb_lt.
  - intros a b Ha Hb E. apply in_colours in Ha, Hb. apply H in Ha. apply andb_true_iff in Ha as [_ Ha].
    rewrite forallb_forall in Ha. apply Ha in Hb. apply orb_true_iff in Hb as [Hb|Hb].
    + now apply N.eqb_eq. + rewrite E, N.eqb_refl in Hb. discriminate.
Qed.
Lemma host_perm p col : perm4 p = true -> host col -> host (cperm p col).
Proof.
  intros Hp [S R G]. apply perm4_spec in Hp as [P1 P2]. unfold cperm. constructor.
  - intros. now rewrite S. - intros. apply P1, R.
  - intros u v w Hu Hv Hw A B C [E1 E2]. apply (G u v w); auto 6.
Qed.

Definition at_ (vs : list nat) (i : N) : nat := nth (N.to_nat i) vs 0%nat.
Definition wcol (col : coloring) (vs : list nat) (u v : N) : N := col (at_ vs u) (at_ vs v).
Definition vlist (vs : list nat) : Prop := NoDup vs /\ Forall (fun v => (v < 60)%nat) vs.

Lemma at_in vs i : i < N.of_nat (length vs) -> In (at_ vs i) vs.
Proof. intros. unfold at_. apply nth_In. lia. Qed.
Lemma at_lt vs i : vlist vs -> i < N.of_nat (length vs) -> (at_ vs i < 60)%nat.
Proof. intros [_ H] Hi. rewrite Forall_forall in H. apply H. now apply at_in. Qed.
Lemma at_inj vs i j : NoDup vs -> i < N.of_nat (length vs) -> j < N.of_nat (length vs) -> at_ vs i = at_ vs j -> i = j.
Proof.
  intros H Hi Hj E. unfold at_ in E. rewrite NoDup_nth in H.
  apply H in E; lia.
Qed.
Lemma vlist_length vs : vlist vs -> (length vs <= 60)%nat.
Proof.
  intros [H1 H2]. rewrite <- (seq_length 60 0). apply NoDup_incl_length; [exact H1|].
  intros x Hx. rewrite Forall_forall in H2. apply H2 in Hx. apply in_seq. lia.
Qed.

Section Pattern.
Variable col : coloring.
Hypothesis H : host col.
Variable vs : list nat.
Hypothesis V : vlist vs.
Let m := N.of_nat (length vs).

Definition fact_in (f : fact) : Prop :=
  fu f < m /\ fv f < m /\ fu f <> fv f /\ fc f < 4 /\ (wcol col vs (fu f) (fv f) =? fc f) = fb f.

Theorem pattern_refuted facts extra :
  unsat (formula m facts extra) ->
  Forall fact_in facts ->
  (forall c, In c extra -> csat (sigma (wcol col vs)) c) -> False.
Proof.
  destruct H as [S R G]. destruct V as [V1 V2].
  assert (L : (length vs <= 60)%nat) by (apply vlist_length; exact V).
  apply (refute (wcol col vs) m).
  - unfold m. lia.
  - intros. unfold wcol. apply S.
  - intros. unfold wcol. apply R.
  - intros u v x A B C. unfold wcol. apply G; try (apply at_lt; [exact V|unfold m in C; lia]);
      intros E; apply at_inj in E; try exact V1; unfold m in C; lia.
Qed.
(* value of the literals in extra clauses *)
Lemma neg_lit_val u v c : u < m -> v < m -> u <> v -> c < 4 ->
  lsat (sigma (wcol col vs)) (neg_lit u v c) = negb (wcol col vs u v =? c).
Proof.
  intros A B D C. assert (L : (length vs <= 60)%nat) by (apply vlist_length; exact V).
  unfold neg_lit. cbn. destruct (N.ltb_spec u v); rewrite (sigma_var _ m); try (unfold m in *; lia); auto.
  unfold wcol at 1. rewrite (h_sym _ H). reflexivity.
Qed.
End Pattern.
