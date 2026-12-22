(** * Threads that do not race give one answer, in every order

    [PtxSubset.v] is about one thread alone.  A launch runs many over one
    memory, and nothing says in what order they take their steps.  This file
    proves that, for threads that do not race, the order cannot matter:

    - Each thread, run alone from the launch's memory, exits ([alone]); and no
      thread stores to a byte that another one stores to or loads
      ([no_race], stated over the traces those runs leave).
    - Then in EVERY order of the threads' steps: no thread faults, the order
      ends, all orders have the same number of steps, and the memory at the
      end is the same: at a byte some thread stored to, what that thread alone
      leaves there; at any other byte, what was there before.
    - And some order does run to the end, so none of this is about nothing.

    One step of the machine is one whole instruction of one thread, and every
    thread sees each store at once.  A real GPU promises less.  For launches
    with no race that difference should not show, but THAT is not proved in
    this file; it only defines and orders whole steps.

    Nothing here names a kernel.

    Used by: [ExactPvPtxLaunch.v].
    Gates:  tests/proofs_are_checked.rs *)

From Stdlib Require Import ZArith List String Bool Lia.
Require Import PtxSubset PtxSteps.
Import ListNotations.
Local Open Scope Z_scope.

(* ------------------------------------------------------------------ *)
(** ** What one step does to memory and to the trace                   *)
(* ------------------------------------------------------------------ *)

(** The thread's own state over another memory. *)
Definition on (s : state) (m : Z -> option Z) : state :=
  mk_state (pc s) (r32 s) (r64 s) (prd s) m (events s).

(** Every step that goes on is one of three kinds.  It leaves memory and
    the trace alone and does the same over any memory; or it loads, records
    the load, and does the same over any memory that agrees on the bytes it
    loaded; or it stores, records the store, and does the same over any
    memory that agrees on the bytes it stored to (it reads them only to see
    that they are there). *)
Definition quiet (k : kernel) (e : env) (s s' : state) : Prop :=
  events s' = events s /\ mem s' = mem s
  /\ forall m, step k e (on s m) = Next (on s' m).

Definition loading (k : kernel) (e : env) (s s' : state) (a : Z) (n : nat) : Prop :=
  events s' = Load a (Z.of_nat n) :: events s /\ mem s' = mem s
  /\ forall m, (forall x, a <= x < a + Z.of_nat n -> m x = mem s x) ->
       step k e (on s m) = Next (on s' m).

Definition storing (k : kernel) (e : env) (s s' : state) (a : Z) (n : nat) (v : Z) : Prop :=
  events s' = Store a (Z.of_nat n) v :: events s
  /\ mem s' = store_bytes (mem s) a n v
  /\ forall m, (forall x, a <= x < a + Z.of_nat n -> m x = mem s x) ->
       step k e (on s m) = Next (on s' (store_bytes m a n v)).

Lemma load_at_agree : forall s m a n,
  (forall x, a <= x < a + Z.of_nat n -> m x = mem s x) ->
  load_at (on s m) a n = load_at s a n.
Proof.
  intros s m a n H. unfold load_at. cbn [on mem].
  destruct (negb (a mod Z.of_nat n =? 0)); [reflexivity |].
  apply load_bytes_agree. exact H.
Qed.

Lemma guard_val_on : forall s m g, guard_val (on s m) g = guard_val s g.
Proof. intros s m [| q | q]; reflexivity. Qed.

Lemma val32_on : forall e s m a, val32 e (on s m) a = val32 e s a.
Proof. intros e s m [| |]; reflexivity. Qed.

Lemma every_step_is_quiet_or_loads_or_stores : forall k e s s',
  step k e s = Next s' ->
  quiet k e s s'
  \/ (exists a n, loading k e s s' a n)
  \/ (exists a n v, storing k e s s' a n v).
Proof.
  intros k e s s' H. unfold step in H.
  destruct (nth_error (k_body k) (pc s)) as [[g o | l | c] |] eqn:Hl; try discriminate.
  2,3: injection H as <-; left; repeat split; intro m; unfold step; cbn [on pc];
       rewrite Hl; reflexivity.
  destruct (guard_val s g) as [[|] |] eqn:Hg; try discriminate.
  2: { injection H as <-. left. repeat split. intro m. unfold step.
       cbn [on pc]. rewrite Hl, guard_val_on, Hg. reflexivity. }
  (* An instruction that runs. *)
  assert (Hstep : forall m, step k e (on s m) = exec k e (on s m) o).
  { intro m. unfold step. cbn [on pc]. rewrite Hl, guard_val_on, Hg. reflexivity. }
  destruct o; cbn [exec] in H;
    repeat match type of H with
    | context [match ?x with _ => _ end] => destruct x eqn:?; try discriminate
    end; injection H as <-.
  (* Everything but the loads and the store never looks at memory. *)
  all: try (left; repeat split; intro m; rewrite Hstep; cbn [exec];
            rewrite ?val32_on; cbn [on r32 r64 prd];
            repeat match goal with H : _ = Some _ |- _ => rewrite H; clear H end;
            repeat match goal with H : in_range _ _ = true |- _ => rewrite H; clear H end;
            repeat match goal with H : (_ <? _) = _ |- _ => rewrite H; clear H end;
            repeat match goal with H : label_at _ _ _ = Some _ |- _ => rewrite H; clear H end;
            reflexivity).
  all: right.
  - left. match goal with Hld : load_at _ ?ad ?n = Some _ |- _ => exists ad, n end.
    split; [reflexivity |]. split; [reflexivity |].
    intros m Hm. rewrite Hstep. cbn [exec]. change (r64 (on s m) a) with (r64 s a).
    repeat match goal with H : r64 s _ = Some _ |- _ => rewrite H; clear H end.
    rewrite load_at_agree by exact Hm.
    match goal with Hld : load_at _ _ _ = Some _ |- _ => rewrite Hld end. reflexivity.
  - left. match goal with Hld : load_at _ ?ad ?n = Some _ |- _ => exists ad, n end.
    split; [reflexivity |]. split; [reflexivity |].
    intros m Hm. rewrite Hstep. cbn [exec]. change (r64 (on s m) a) with (r64 s a).
    repeat match goal with H : r64 s _ = Some _ |- _ => rewrite H; clear H end.
    rewrite load_at_agree by exact Hm.
    match goal with Hld : load_at _ _ _ = Some _ |- _ => rewrite Hld end. reflexivity.
  - right. match goal with Hld : load_at _ ?ad ?n = Some _, Hv : r64 s v = Some ?x |- _ =>
             exists ad, n, x end.
    split; [reflexivity |]. split; [reflexivity |].
    intros m Hm. rewrite Hstep. cbn [exec].
    change (r64 (on s m) a) with (r64 s a). change (r64 (on s m) v) with (r64 s v).
    repeat match goal with H : r64 s _ = Some _ |- _ => rewrite H; clear H end.
    rewrite load_at_agree by exact Hm.
    match goal with Hld : load_at _ _ _ = Some _ |- _ => rewrite Hld end. reflexivity.
Qed.

(* ------------------------------------------------------------------ *)
(** ** A thread running alone                                          *)
(* ------------------------------------------------------------------ *)

Lemma one_step_grows_the_trace : forall k e s s',
  step k e s = Next s' -> exists new, events s' = new ++ events s.
Proof.
  intros k e s s' H.
  destruct (every_step_is_quiet_or_loads_or_stores k e s s' H)
    as [[E _] | [[a [n [E _]]] | [a [n [v [E _]]]]]]; rewrite E.
  - exists []. reflexivity.
  - eexists [_]. reflexivity.
  - eexists [_]. reflexivity.
Qed.

Lemma the_trace_only_grows : forall n k e s s',
  steps n k e s = Some s' -> exists new, events s' = new ++ events s.
Proof.
  induction n; intros k e s s' H; simpl in H.
  - injection H as <-. exists []. reflexivity.
  - destruct (step k e s) as [s1 | |] eqn:H1; try discriminate.
    destruct (IHn _ _ _ _ H) as [n2 E2].
    destruct (one_step_grows_the_trace _ _ _ _ H1) as [n1 E1].
    exists (n2 ++ n1). rewrite E2, E1, app_assoc. reflexivity.
Qed.

(** The bytes a trace loads and stores. *)
Definition loads_byte (tr : list event) (x : Z) : Prop :=
  exists a n, In (Load a n) tr /\ a <= x < a + n.
Definition stores_byte (tr : list event) (x : Z) : Prop :=
  exists a n v, In (Store a n v) tr /\ a <= x < a + n.

(** An exit looks only at the program counter, so at no memory. *)
Lemma an_exit_does_not_look_at_memory : forall k e s s' m,
  step k e s = Exit s' -> s' = s /\ step k e (on s m) = Exit (on s m).
Proof.
  intros k e s s' m H. unfold step in *. cbn [on pc] in *.
  destruct (nth_error (k_body k) (pc s)) as [[g o | l | c] |]; try discriminate.
  - destruct (guard_val s g) as [[|] |]; try discriminate.
    destruct o; cbn [exec] in H;
      repeat match type of H with
      | context [match ?x with _ => _ end] => destruct x; try discriminate
      end.
  - injection H as <-. split; reflexivity.
Qed.

(* ------------------------------------------------------------------ *)
(** ** Many threads over one memory                                    *)
(* ------------------------------------------------------------------ *)

(** A machine is one state per thread and the memory they share.  The [mem]
    field inside a thread's state is not used: a step runs over the shared
    memory. *)
Record machine := mk_machine { threads : nat -> state; shared : Z -> option Z }.

Section Launch.
Variable k : kernel.
Variable E : nat -> env.              (** what the launch gives thread [i] *)
Variable N : nat.                     (** the number of threads *)
Variable m0 : Z -> option Z.          (** memory at the launch *)

(** One step of any one thread. *)
Inductive machine_step : machine -> machine -> Prop :=
| any_thread : forall M i s',
    (i < N)%nat ->
    step k (E i) (on (threads M i) (shared M)) = Next s' ->
    machine_step M (mk_machine (fun j => if Nat.eqb j i then s' else threads M j) (mem s')).

Definition start : machine := mk_machine (fun _ => init m0) m0.

(** [reach n M]: some order of [n] thread steps leads from the launch to [M]. *)
Inductive reach : nat -> machine -> Prop :=
| at_start : reach 0 start
| one_more : forall n M M', reach n M -> machine_step M M' -> reach (S n) M'.

Definition exited (M : machine) (i : nat) : Prop :=
  exists s, step k (E i) (on (threads M i) (shared M)) = Exit s.
Definition all_exited (M : machine) : Prop := forall i, (i < N)%nat -> exited M i.

(** Each thread alone, from the launch's memory: [len i] steps, then exit. *)
Variable len : nat -> nat.
Variable last : nat -> state.
Hypothesis alone : forall i, (i < N)%nat ->
  steps (len i) k (E i) (init m0) = Some (last i)
  /\ step k (E i) (last i) = Exit (last i).

(** No thread stores to a byte another one stores to or loads. *)
Hypothesis no_race : forall i j x, (i < N)%nat -> (j < N)%nat -> i <> j ->
  stores_byte (events (last i)) x ->
  ~ stores_byte (events (last j)) x /\ ~ loads_byte (events (last j)) x.

(** Thread [i] of [M] is where it is after [c] steps alone. *)
Definition follows (M : machine) (i c : nat) : Prop :=
  (c <= len i)%nat /\
  exists a, steps c k (E i) (init m0) = Some a
    /\ (forall m, on (threads M i) m = on a m)
    /\ (forall x, (forall j, (j < N)%nat -> j <> i -> ~ stores_byte (events (last j)) x) ->
          shared M x = mem a x).

Definition untouched (M : machine) : Prop :=
  forall x, (forall i, (i < N)%nat -> ~ stores_byte (events (last i)) x) -> shared M x = m0 x.

Lemma rest_of_the_run : forall i c a,
  (i < N)%nat -> (c <= len i)%nat -> steps c k (E i) (init m0) = Some a ->
  steps (len i - c) k (E i) a = Some (last i).
Proof.
  intros i c a Hi Hc Ha. destruct (alone i Hi) as [Hall _].
  replace (len i) with (c + (len i - c))%nat in Hall by lia.
  destruct (steps_split _ _ _ _ _ _ Hall) as [a' [H1 H2]].
  rewrite Ha in H1. injection H1 as <-. exact H2.
Qed.

(** What the thread does next in [M] is what it does next alone. *)
Lemma next_step_is_the_same : forall M i c,
  (i < N)%nat -> follows M i c ->
  (c = len i /\ exited M i)
  \/ ((c < len i)%nat /\ exists a a' s',
       steps c k (E i) (init m0) = Some a /\ step k (E i) a = Next a'
       /\ step k (E i) (on (threads M i) (shared M)) = Next s'
       /\ (forall m, on s' m = on a' m)
       /\ (forall x, (forall j, (j < N)%nat -> j <> i -> ~ stores_byte (events (last j)) x) ->
             mem s' x = mem a' x)
       /\ (forall x, ~ stores_byte (events (last i)) x -> mem s' x = shared M x)).
Proof.
  intros M i c Hi [Hc [a [Ha [Hon Hmem]]]].
  pose proof (rest_of_the_run i c a Hi Hc Ha) as Hrest.
  rewrite Hon.
  destruct (Nat.eq_dec c (len i)) as [-> | Hne].
  - left. split; [reflexivity |]. rewrite Nat.sub_diag in Hrest. simpl in Hrest.
    injection Hrest as ->. destruct (alone i Hi) as [_ Hex].
    unfold exited. rewrite Hon.
    destruct (an_exit_does_not_look_at_memory _ _ _ _ (shared M) Hex) as [_ Hex'].
    eexists. exact Hex'.
  - right. split; [lia |].
    destruct (len i - c)%nat as [| r] eqn:Hr; [lia |]. simpl in Hrest.
    destruct (step k (E i) a) as [a' | |] eqn:Hstep; try discriminate.
    destruct (the_trace_only_grows _ _ _ _ _ Hrest) as [new Hnew].
    destruct (every_step_is_quiet_or_loads_or_stores _ _ _ _ Hstep)
      as [[Hev [Hm Hsame]] | [[ad [n [Hev [Hm Hsame]]]] | [ad [n [v [Hev [Hm Hsame]]]]]]].
    + exists a, a', (on a' (shared M)).
      repeat split; auto.
      * intros x Hx. cbn [on mem]. rewrite Hm. auto.
    + assert (Hin : In (Load ad (Z.of_nat n)) (events (last i))).
      { rewrite Hnew, Hev. apply in_or_app. right. left. reflexivity. }
      exists a, a', (on a' (shared M)).
      repeat split; auto.
      * apply Hsame. intros x Hx. apply Hmem. intros j Hj Hji Hst.
        destruct (no_race j i x Hj Hi Hji Hst) as [_ Hnl]. apply Hnl.
        exists ad, (Z.of_nat n). split; assumption.
      * intros x Hx. cbn [on mem]. rewrite Hm. auto.
    + assert (Hin : In (Store ad (Z.of_nat n) v) (events (last i))).
      { rewrite Hnew, Hev. apply in_or_app. right. left. reflexivity. }
      assert (Hmine : forall x, ad <= x < ad + Z.of_nat n -> stores_byte (events (last i)) x).
      { intros x Hx. exists ad, (Z.of_nat n), v. split; assumption. }
      exists a, a', (on a' (store_bytes (shared M) ad n v)).
      repeat split; auto.
      * apply Hsame. intros x Hx. apply Hmem. intros j Hj Hji Hst.
        destruct (no_race j i x Hj Hi Hji Hst) as [Hns _]. apply Hns. auto.
      * intros x Hx. cbn [on mem]. rewrite Hm. apply store_bytes_local. auto.
      * intros x Hx. cbn [on mem]. apply store_bytes_outside. intro H. apply Hx. auto.
Qed.

(** The total of a per-thread count. *)
Fixpoint total (f : nat -> nat) (n : nat) : nat :=
  match n with O => O | S r => (total f r + f r)%nat end.

Lemma total_same : forall f g n,
  (forall i, (i < n)%nat -> f i = g i) -> total f n = total g n.
Proof. induction n; intro H; simpl; [reflexivity |]. rewrite IHn, H; auto. Qed.

Lemma total_zero : forall n, total (fun _ => O) n = O.
Proof. induction n; simpl; lia. Qed.

Lemma total_one_more : forall f i n, (i < n)%nat ->
  total (fun j => if Nat.eqb j i then S (f j) else f j) n = S (total f n).
Proof.
  induction n; intro H; [lia |]. simpl.
  destruct (Nat.eqb_spec n i) as [-> | Hne].
  - rewrite (total_same _ f i); [lia |].
    intros j Hj. destruct (Nat.eqb_spec j i); [lia | reflexivity].
  - rewrite IHn by lia. reflexivity.
Qed.

Lemma total_le : forall f g n,
  (forall i, (i < n)%nat -> (f i <= g i)%nat) -> (total f n <= total g n)%nat.
Proof.
  induction n; intro H; simpl; [lia |].
  specialize (IHn ltac:(auto)). specialize (H n ltac:(lia)). lia.
Qed.

(** Whatever the order so far, every thread is where it would be alone. *)
Lemma every_order_keeps_step_with_running_alone : forall n M, reach n M ->
  untouched M /\ exists c, total c N = n /\ forall i, (i < N)%nat -> follows M i (c i).
Proof.
  intros n M H. induction H as [| n M M' Hreach [Hun [c [Hn Hf]]] Hstep].
  - split; [intros x _; reflexivity |].
    exists (fun _ => O). split; [apply total_zero |].
    intros i Hi. split; [lia |]. exists (init m0). repeat split.
  - inversion Hstep as [M1 i s' Hi Hs EM EM']; subst M1 M'.
    destruct (next_step_is_the_same M i (c i) Hi (Hf i Hi))
      as [[_ [s Hex]] | [Hlt [a [a' [s'' [Ha [Hstepa [Hs'' [Hon [Hmem Hrest]]]]]]]]]].
    { rewrite Hs in Hex. discriminate. }
    rewrite Hs in Hs''. injection Hs'' as <-.
    split.
    + intros x Hx. cbn [shared]. rewrite Hrest by auto. apply Hun. exact Hx.
    + exists (fun j => if Nat.eqb j i then S (c j) else c j). split.
      * rewrite total_one_more by assumption. lia.
      * intros j Hj. destruct (Nat.eqb_spec j i) as [-> | Hne].
        -- split; [lia |]. exists a'. cbn [threads shared]. rewrite Nat.eqb_refl.
           split; [| split; assumption].
           replace (S (c i)) with (c i + 1)%nat by lia.
           eapply steps_app; [exact Ha |]. simpl. rewrite Hstepa. reflexivity.
        -- destruct (Hf j Hj) as [Hcj [b [Hb [Honb Hmemb]]]].
           split; [exact Hcj |]. exists b. cbn [threads shared].
           destruct (Nat.eqb_spec j i) as [| _]; [contradiction |].
           split; [exact Hb |]. split; [exact Honb |].
           intros x Hx. rewrite Hrest; [auto |]. apply Hx; auto.
Qed.

(** *** Threads that do not race give one answer, in every order. *)
Theorem threads_that_do_not_race_give_one_answer : forall n M,
  reach n M -> all_exited M ->
  n = total len N
  /\ (forall i x, (i < N)%nat -> stores_byte (events (last i)) x -> shared M x = mem (last i) x)
  /\ (forall x, (forall i, (i < N)%nat -> ~ stores_byte (events (last i)) x) -> shared M x = m0 x).
Proof.
  intros n M H Hall.
  destruct (every_order_keeps_step_with_running_alone n M H) as [Hun [c [Hn Hf]]].
  assert (Hc : forall i, (i < N)%nat -> c i = len i).
  { intros i Hi. destruct (next_step_is_the_same M i (c i) Hi (Hf i Hi))
      as [[Hc _] | [_ [a [a' [s' [_ [_ [Hs _]]]]]]]]; [exact Hc |].
    destruct (Hall i Hi) as [s Hex]. rewrite Hs in Hex. discriminate. }
  split; [rewrite <- Hn; apply total_same; exact Hc |]. split; [| exact Hun].
  intros i x Hi Hst. destruct (Hf i Hi) as [_ [a [Ha [_ Hmem]]]].
  rewrite (Hc i Hi) in Ha. destruct (alone i Hi) as [Hl _].
  rewrite Hl in Ha. injection Ha as <-. apply Hmem.
  intros j Hj Hji Hstj. destruct (no_race i j x Hi Hj ltac:(auto) Hst) as [Hns _].
  exact (Hns Hstj).
Qed.

(** No order makes a thread fault. *)
Theorem no_order_makes_a_thread_fault : forall n M i why,
  reach n M -> (i < N)%nat ->
  step k (E i) (on (threads M i) (shared M)) <> Fault why.
Proof.
  intros n M i why H Hi Hbad.
  destruct (every_order_keeps_step_with_running_alone n M H) as [_ [c [_ Hf]]].
  destruct (next_step_is_the_same M i (c i) Hi (Hf i Hi))
    as [[_ [s Hex]] | [_ [a [a' [s' [_ [_ [Hs _]]]]]]]]; congruence.
Qed.

(** No order runs longer than the threads' own steps added up. *)
Theorem every_order_ends : forall n M, reach n M -> (n <= total len N)%nat.
Proof.
  intros n M H.
  destruct (every_order_keeps_step_with_running_alone n M H) as [_ [c [Hn Hf]]].
  rewrite <- Hn. apply total_le. intros i Hi. exact (proj1 (Hf i Hi)).
Qed.

Lemma someone_can_step_or_all_exited : forall n M, reach n M ->
  all_exited M \/ exists M', machine_step M M'.
Proof.
  intros n M H.
  assert (Hr : forall r, (r <= N)%nat ->
            (forall i, (i < r)%nat -> exited M i) \/ exists M', machine_step M M').
  { induction r; intro Hr; [left; intros i Hi; lia |].
    destruct (IHr ltac:(lia)) as [Hall | Hgo]; [| right; exact Hgo].
    destruct (step k (E r) (on (threads M r) (shared M))) as [s | s | why] eqn:Hs.
    - right. eexists. eapply any_thread; [| exact Hs]. lia.
    - left. intros i Hi. destruct (Nat.eq_dec i r) as [-> | Hne].
      + exists s. exact Hs.
      + apply Hall. lia.
    - exfalso. exact (no_order_makes_a_thread_fault n M r why H ltac:(lia) Hs). }
  destruct (Hr N ltac:(lia)); auto.
Qed.

(** So a launch can always be run to its end, from wherever it is. *)
Theorem every_launch_finishes : exists M, reach (total len N) M /\ all_exited M.
Proof.
  assert (H : forall r n M, reach n M -> (total len N <= n + r)%nat ->
            exists n' M', reach n' M' /\ all_exited M').
  { induction r; intros n M Hn Hle;
      destruct (someone_can_step_or_all_exited n M Hn) as [Hall | [M' Hstep]];
      try (exists n, M; split; assumption).
    - pose proof (every_order_ends (S n) M' (one_more _ _ _ Hn Hstep)). lia.
    - apply (IHr (S n) M' (one_more _ _ _ Hn Hstep)). lia. }
  destruct (H (total len N) O start at_start ltac:(lia)) as [n' [M' [Hr Hall]]].
  exists M'. split; [| exact Hall].
  destruct (threads_that_do_not_race_give_one_answer n' M' Hr Hall) as [<- _]. exact Hr.
Qed.

End Launch.

Print Assumptions threads_that_do_not_race_give_one_answer.
Print Assumptions no_order_makes_a_thread_fault.
Print Assumptions every_order_ends.
Print Assumptions every_launch_finishes.
