(** * Every launch of [exact_pv]'s PTX gives the source's sums

    The capstone, [exact_pv_computes_the_source_sums].  Take the PTX the
    compiler emits for [tests/exact_pv.ysu], as [ExactPvPtx.v] holds it (a term
    Coq prints back to the emitted file byte for byte).  Take any launch that
    meets [contract]: the shape checks and the buffer checks the checked
    launchers make.  Then, whatever order the threads take their steps in:

    - no thread faults, no order runs forever, and one does run to the end;
    - at the end, output element [b, q, d], read as an int64, is
      [source_sum L b q d]: the sum over [t] of
      [P[(b*Q+q)*T+t] * V[(b*T+t)*D+d]] in whole numbers, with no wrap and no
      rounding, over the uint32 and int8 values memory held at the launch;
    - no byte outside the output has changed.

    The chain below it: [ExactPvPtxThread.one_thread] (one thread, every
    input), [PtxThreads.v] (threads that do not race), and
    [ExactPvLaunchContract.v] with [ExactPvExact.v] (inside the licences the
    wrapped, masked arithmetic is the source's).

    The kernel in the theorem is any kernel with this BODY and these declared
    PARAMETERS, so it covers the same source emitted for another target or with
    other comments in its header.  The parameters matter because a driver fills
    them by position ([by_position]): the same body with [P_0] and [V_1]
    declared the other way round would read the caller's weights as values
    ([parameters_in_another_order_give_another_answer]).  The certificate the
    compiler writes beside the PTX instantiates the theorem.

    ** Why the hypotheses are the right size

    [small_meets_the_contract] is a launch of 8 threads that meets the
    contract; run in two orders, it gives the source's eight sums.
    [output_over_the_weights_gives_two_answers]: the same kind of launch with
    the output laid over [P] and nothing else wrong ends with two different
    answers in two orders, one of them wrong.  [misaligned_weights_fault]: with
    [P] two bytes off its alignment a thread faults.  What a wrapped index or
    a wrapped accumulator does is in [ExactPvExact.v] and [ExactPvPtxRuns.v].

    What this does NOT claim:

    - That a GPU does with each instruction what [PtxSubset.exec] says.  That
      is checked against a GPU, on each instruction form and on this kernel,
      not proved.
    - That a GPU's memory behaves like one whole instruction at a time, seen
      by every thread at once.  Real GPU memory promises less.  The proof
      shows that no two threads touch the same byte with one of them storing,
      which is the case where the difference should not show.
    - That a caller's launch meets [contract], or that the driver gives every
      thread the coordinates [coords] says and the parameters [passed] says.
      The checked launchers refuse what breaks the contract; a raw launch
      does not.
    - That [source_sum] is what [tests/exact_pv.ysu] says.  A person wrote it
      from the source, and there is no formal meaning of Y to hold it to.
      The compiler's front end is not in the chain either: the theorem is
      about the PTX that came out.

    Build:  coqc -Q proofs "" proofs/ExactPvPtxLaunch.v
    Gates:  tests/proofs_are_checked.rs, tests/exact_pv_certificate.rs *)

From Stdlib Require Import ZArith List String Bool Lia.
Require Import PtxSubset PtxSteps PtxThreads ExactPvPtx ExactPvPtxThread.
Require ExactPvExact ExactPvLaunchContract.
Import ListNotations.
Local Open Scope Z_scope.

(* ------------------------------------------------------------------ *)
(** ** What memory holds                                               *)
(* ------------------------------------------------------------------ *)

(** The [uint32] at [a], the [int8] at [a], the [int64] at [a]. *)
Definition uint32_at (m : Z -> option Z) (a : Z) : Z :=
  match load_bytes m a 4 with Some v => v | None => 0 end.
Definition int8_at (m : Z -> option Z) (a : Z) : Z :=
  match m a with Some x => if x <? 128 then x else x - 256 | None => 0 end.
Definition int64_at (m : Z -> option Z) (a : Z) : option Z :=
  match load_bytes m a 8 with
  | Some v => Some (if v <? 9223372036854775808 then v else v - two64)
  | None => None
  end.

(** Memory holds bytes; [n] bytes from [a] on are there; two spans do not
    meet. *)
Definition holds_bytes (m : Z -> option Z) : Prop :=
  forall x v, m x = Some v -> 0 <= v < 256.
Definition there (m : Z -> option Z) (a n : Z) : Prop :=
  forall x, a <= x < a + n -> m x <> None.
Definition apart (a n a' n' : Z) : Prop := a + n <= a' \/ a' + n' <= a.

Lemma load_bytes_range : forall n m a v, holds_bytes m ->
  load_bytes m a n = Some v -> 0 <= v < 256 ^ Z.of_nat n.
Proof.
  induction n; intros m a v Hb H.
  - injection H as <-. cbn. lia.
  - cbn [load_bytes] in H. destruct (m a) as [x |] eqn:Hx; [| discriminate].
    destruct (load_bytes m (a + 1) n) as [r |] eqn:Hr; [| discriminate].
    assert (v = x + 256 * r) as -> by congruence. pose proof (Hb _ _ Hx). pose proof (IHn _ _ _ Hb Hr).
    rewrite Nat2Z.inj_succ, Z.pow_succ_r by lia. lia.
Qed.

(* ------------------------------------------------------------------ *)
(** ** The launch                                                      *)
(* ------------------------------------------------------------------ *)

(** A launch: the shape, the three addresses, and memory before it. *)
Record launch := mk_launch {
  B : Z; Q : Z; T : Z; D : Z;
  P_ptr : Z; V_ptr : Z; Out_ptr : Z;
  before : Z -> option Z
}.

(** What the launch must meet: the shape checks of [checked_shape], and the
    buffer checks. *)
Record contract (L : launch) : Prop := {
  shape_ok : ExactPvLaunchContract.checked_shape (B L) (Q L) (T L) (D L);
  P_aligned : P_ptr L mod 4 = 0;
  Out_aligned : Out_ptr L mod 8 = 0;
  P_fits : 0 <= P_ptr L /\ P_ptr L + 4 * (B L * Q L * T L) <= two64;
  V_fits : 0 <= V_ptr L /\ V_ptr L + B L * T L * D L <= two64;
  Out_fits : 0 <= Out_ptr L /\ Out_ptr L + 8 * (B L * Q L * D L) <= two64;
  P_there : there (before L) (P_ptr L) (4 * (B L * Q L * T L));
  V_there : there (before L) (V_ptr L) (B L * T L * D L);
  Out_there : there (before L) (Out_ptr L) (8 * (B L * Q L * D L));
  Out_apart_P : apart (Out_ptr L) (8 * (B L * Q L * D L)) (P_ptr L) (4 * (B L * Q L * T L));
  Out_apart_V : apart (Out_ptr L) (8 * (B L * Q L * D L)) (V_ptr L) (B L * T L * D L);
  bytes : holds_bytes (before L)
}.

(** The nine parameters. *)
Definition args_of (L : launch) : args :=
  mk_args (P_ptr L) (V_ptr L) (Out_ptr L) (T L) (D L) (Q L)
    (B L * Q L * T L) (B L * T L * D L) (B L * Q L * D L).

(** The grid is [(Q, B)] and a block has [D] threads.  Thread [i] of the
    launch has [%tid.x = i mod D], [%ctaid.x = (i / D) mod Q] and
    [%ctaid.y = i / D / Q]: every coordinate of the grid, once. *)
Definition thread_count (L : launch) : nat := Z.to_nat (B L * Q L * D L).
Definition coords (L : launch) (i : nat) : thread :=
  mk_thread ((Z.of_nat i / D L) mod Q L) (Z.of_nat i / D L / Q L) (Z.of_nat i mod D L).

(** A launch passes nine values, in this order.  The driver matches them to a
    kernel's parameters by POSITION: the [i]-th value is what the [i]-th
    declared parameter holds, whatever that parameter is called. *)
Definition passed (L : launch) : list Z :=
  [P_ptr L; V_ptr L; Out_ptr L; T L; D L; Q L;
   B L * Q L * T L; B L * T L * D L; B L * Q L * D L].
Fixpoint by_position (declared : list (pty * string)) (values : list Z) : string -> option Z :=
  match declared, values with
  | (_, name) :: ds, v :: vs => fun p => if String.eqb p name then Some v else by_position ds vs p
  | _, _ => fun _ => None
  end.
Definition env_of (k : kernel) (L : launch) (i : nat) : env :=
  mk_env (by_position (k_params k) (passed L)) (coords L i).

(** For [exact_pv] that is what [ExactPvPtxThread.v] calls [params_of]; and a
    kernel that declares the same parameters gets the same environment. *)
Lemma exact_pv_gets_its_arguments : forall L i,
  env_of exact_pv L i = mk_env (params_of (args_of L)) (coords L i).
Proof. reflexivity. Qed.
Lemma same_parameters_same_environment : forall k L,
  k_params k = k_params exact_pv -> env_of k L = env_of exact_pv L.
Proof. intros k L H. unfold env_of. rewrite H. reflexivity. Qed.

(** [ran k L n M]: some order of [n] thread steps of kernel [k] leads from
    the launch to [M]; and every thread of [M] has exited. *)
Definition ran (k : kernel) (L : launch) (n : nat) (M : machine) : Prop :=
  reach k (env_of k L) (thread_count L) (before L) n M.
Definition ended (k : kernel) (L : launch) (M : machine) : Prop :=
  all_exited k (env_of k L) (thread_count L) M.

(** What the source says element [b, q, d] is. *)
Definition source_sum (L : launch) (b q d : Z) : Z :=
  EP.sum_upto (fun t =>
      uint32_at (before L) (P_ptr L + 4 * ((b * Q L + q) * T L + Z.of_nat t))
      * int8_at (before L) (V_ptr L + ((b * T L + Z.of_nat t) * D L + d)))
    (Z.to_nat (T L)).

Lemma every_coordinate_has_one_thread : forall L, contract L ->
  forall b q d, 0 <= b < B L -> 0 <= q < Q L -> 0 <= d < D L ->
  exists i, (i < thread_count L)%nat /\ coords L i = mk_thread q b d
    /\ Z.of_nat i = (b * Q L + q) * D L + d
    /\ forall j, (j < thread_count L)%nat -> coords L j = mk_thread q b d -> j = i.
Proof.
  intros L H b q d Hb Hq Hd. exists (Z.to_nat ((b * Q L + q) * D L + d)).
  assert (0 <= b * Q L + q < B L * Q L) by nia.
  assert (Hi : 0 <= (b * Q L + q) * D L + d < B L * Q L * D L) by nia.
  assert (Hc : coords L (Z.to_nat ((b * Q L + q) * D L + d)) = mk_thread q b d).
  { unfold coords. rewrite Z2Nat.id by lia.
    rewrite (Z.add_comm _ d), Z.div_add, Z.mod_add, (Z.div_small d), (Z.mod_small d) by lia.
    rewrite Z.add_0_l, (Z.add_comm _ q), Z.div_add, Z.mod_add, (Z.div_small q), (Z.mod_small q) by lia.
    reflexivity. }
  split; [unfold thread_count; lia |]. split; [exact Hc |]. split; [lia |].
  intros j Hj Hcj. unfold coords in Hcj. injection Hcj as H1 H2 H3.
  apply Nat2Z.inj. rewrite Z2Nat.id by lia.
  rewrite (Z.div_mod (Z.of_nat j) (D L)) by lia.
  rewrite (Z.div_mod (Z.of_nat j / D L) (Q L)) by lia.
  rewrite H1, H2, H3. lia.
Qed.

(* ------------------------------------------------------------------ *)
(** ** From the contract to the one-thread theorem                     *)
(* ------------------------------------------------------------------ *)

Section OneLaunch.
Variable k : kernel.
Hypothesis same_params : k_params k = k_params exact_pv.
Hypothesis same_body : k_body k = k_body exact_pv.
Variable L : launch.
Hypothesis H : contract L.

Local Notation m0 := (before L).
Local Notation g := (args_of L).
Local Notation Pf := (fun i => uint32_at m0 (P_ptr L + 4 * i)).
Local Notation Vf := (fun i => int8_at m0 (V_ptr L + i)).

Lemma sizes : 1 <= B L /\ 1 <= Q L /\ 1 <= T L /\ 1 <= D L
  /\ 1 <= B L * Q L * T L <= 2147483647
  /\ 1 <= B L * T L * D L <= 2147483647
  /\ 1 <= B L * Q L * D L <= 2147483647
  /\ B L <= 2147483647 /\ Q L <= 2147483647 /\ T L <= 2147483647 /\ D L <= 2147483647.
Proof.
  destruct (shape_ok L H) as [HB [HQ [HT [HD [H1 [H2 [H3 _]]]]]]].
  change ExactPvLaunchContract.MC.I32MAX with 2147483647 in *.
  assert (1 <= B L * Q L) by nia. assert (1 <= B L * T L) by nia.
  assert (1 <= B L * Q L * T L) by nia. assert (1 <= B L * T L * D L) by nia.
  assert (1 <= B L * Q L * D L) by nia.
  repeat split; try assumption; nia.
Qed.

Lemma the_arguments_fit : args_ok g.
Proof.
  pose proof sizes. destruct (P_fits L H). destruct (V_fits L H). destruct (Out_fits L H).
  unfold args_ok, pattern32, pattern64, two32; cbn [args_of aP aV aOut aT aD aQ aNP aNV aNO].
  repeat split; lia.
Qed.

Lemma bytes_make_a_word : forall n m a, holds_bytes m -> there m a (Z.of_nat n) ->
  exists v, load_bytes m a n = Some v /\ 0 <= v < 256 ^ Z.of_nat n.
Proof.
  intros n m a Hb Ht. destruct (bytes_there_load n m a Ht) as [v Hv].
  exists v. split; [exact Hv |]. eapply load_bytes_range; eassumption.
Qed.

Lemma P_is_held : holds_u32 m0 (aP g) (aNP g) Pf.
Proof.
  destruct (P_fits L H) as [H0 H1]. cbn [args_of aP aNP].
  split; [exact H0 |]. split; [exact (P_aligned L H) |]. split; [exact H1 |].
  intros i Hi. destruct (bytes_make_a_word 4 m0 (P_ptr L + 4 * i) (bytes L H)) as [v [Hv Hr]].
  { intros x Hx. apply (P_there L H). lia. }
  unfold uint32_at. rewrite Hv. split; [reflexivity |]. exact Hr.
Qed.

Lemma V_is_held : holds_s8 m0 (aV g) (aNV g) Vf.
Proof.
  destruct (V_fits L H) as [H0 H1]. cbn [args_of aV aNV].
  split; [exact H0 |]. split; [exact H1 |].
  intros i Hi. destruct (m0 (V_ptr L + i)) as [x |] eqn:Hx.
  - exists x. split; [reflexivity |]. split; [exact (bytes L H _ _ Hx) |].
    unfold int8_at. rewrite Hx. reflexivity.
  - exfalso. apply (V_there L H (V_ptr L + i)); [lia | exact Hx].
Qed.

Lemma Out_has_room : room_s64 m0 (aOut g) (aNO g).
Proof.
  destruct (Out_fits L H) as [H0 H1]. cbn [args_of aOut aNO].
  split; [exact H0 |]. split; [exact (Out_aligned L H) |]. split; [exact H1 |].
  exact (Out_there L H).
Qed.

Lemma P_values : forall z, EP.p_domain (Pf z).
Proof.
  intro z. unfold EP.p_domain, EP.PMAX, uint32_at.
  destruct (load_bytes m0 (P_ptr L + 4 * z) 4) as [v |] eqn:Hv; [| lia].
  pose proof (load_bytes_range 4 _ _ _ (bytes L H) Hv) as Hr.
  change (256 ^ Z.of_nat 4) with 4294967296 in Hr. lia.
Qed.
Lemma V_values : forall z, EP.v_domain (Vf z).
Proof.
  intro z. unfold EP.v_domain, EP.VABS, int8_at.
  destruct (m0 (V_ptr L + z)) as [x |] eqn:Hx; [| lia].
  pose proof (bytes L H _ _ Hx). destruct (Z.ltb_spec x 128); lia.
Qed.

(** *** Thread [i]: its coordinates, its steps, where it ends. *)

Lemma coordinates_in_the_grid : forall i, (i < thread_count L)%nat ->
  let c := coords L i in
  0 <= ctaid_y c < B L /\ 0 <= ctaid_x c < Q L /\ 0 <= tid_x c < D L
  /\ (ctaid_y c * Q L + ctaid_x c) * D L + tid_x c = Z.of_nat i.
Proof.
  intros i Hi c. pose proof sizes as Hs. unfold thread_count in Hi.
  assert (Hz : 0 <= Z.of_nat i < B L * Q L * D L) by lia.
  subst c. cbn [coords ctaid_x ctaid_y tid_x].
  assert (Hrow : 0 <= Z.of_nat i / D L < B L * Q L).
  { split; [apply Z.div_pos; lia |]. apply Z.div_lt_upper_bound; lia. }
  split; [split; [apply Z.div_pos; lia | apply Z.div_lt_upper_bound; lia] |].
  split; [apply Z.mod_pos_bound; lia |]. split; [apply Z.mod_pos_bound; lia |].
  rewrite (Z.div_mod (Z.of_nat i) (D L)) at 4 by lia.
  rewrite (Z.div_mod (Z.of_nat i / D L) (Q L)) at 3 by lia. lia.
Qed.

Definition T_passes : nat := Z.to_nat (T L).
Definition thread_steps : nat := (41 + 40 * T_passes)%nat.

Definition at_exit (i : nat) : state :=
  match steps thread_steps exact_pv (env_of exact_pv L i) (init m0) with
  | Some s => s
  | None => init m0
  end.

Lemma the_passes_are_T : passes g = T_passes.
Proof.
  pose proof sizes. unfold passes, T_passes. cbn [args_of aT].
  f_equal. unfold sgn32. destruct (Z.ltb_spec (T L) 2147483648); lia.
Qed.

Lemma thread_alone : forall i,
  steps thread_steps exact_pv (env_of exact_pv L i) (init m0) = Some (at_exit i)
  /\ step exact_pv (env_of exact_pv L i) (at_exit i) = Exit (at_exit i)
  /\ mem (at_exit i) = mem_after g (coords L i) m0 Pf Vf T_passes
  /\ events (at_exit i) = stored g (coords L i) Pf Vf T_passes ++ accesses g (coords L i) T_passes.
Proof.
  intro i.
  destruct (one_thread g (coords L i) m0 Pf Vf the_arguments_fit P_is_held V_is_held Out_has_room)
    as [s [Hs [Hx [Hm He]]]].
  rewrite the_passes_are_T in *.
  assert (E : at_exit i = s) by (unfold at_exit, thread_steps; rewrite exact_pv_gets_its_arguments; rewrite Hs; reflexivity).
  rewrite E. auto.
Qed.

Lemma same_store : forall a1 z1 v1 a2 z2 v2,
  Store a1 z1 v1 = Store a2 z2 v2 -> a1 = a2 /\ z1 = z2 /\ v1 = v2.
Proof. intros * E. inversion E. repeat split; reflexivity. Qed.

(** The value thread [i] stores. *)
Definition sum_of (i : nat) : Z :=
  EP.wacc (term g (coords L i) Pf Vf) T_passes.

Lemma coordinates_are_patterns : forall i, (i < thread_count L)%nat ->
  u32 (ctaid_x (coords L i)) = ctaid_x (coords L i)
  /\ u32 (ctaid_y (coords L i)) = ctaid_y (coords L i)
  /\ u32 (tid_x (coords L i)) = tid_x (coords L i).
Proof.
  intros i Hi. pose proof sizes. destruct (coordinates_in_the_grid i Hi) as [? [? [? _]]].
  repeat split; apply u32_id; unfold two32; lia.
Qed.

Lemma output_index_is_i : forall i, (i < thread_count L)%nat -> oi g (coords L i) = Z.of_nat i.
Proof.
  intros i Hi. pose proof sizes as Hs. unfold oi. cbn [args_of aQ aD].
  destruct (coordinates_are_patterns i Hi) as [-> [-> ->]].
  destruct (coordinates_in_the_grid i Hi) as [_ [_ [_ ->]]].
  apply u32_id. unfold two32, thread_count in *. lia.
Qed.

Lemma what_a_thread_leaves : forall i, (i < thread_count L)%nat ->
  mem (at_exit i) = store_bytes m0 (Out_ptr L + 8 * Z.of_nat i) 8 (u64 (sum_of i))
  /\ (forall x, stores_byte (events (at_exit i)) x <->
        Out_ptr L + 8 * Z.of_nat i <= x < Out_ptr L + 8 * Z.of_nat i + 8)
  /\ (forall x, loads_byte (events (at_exit i)) x ->
        P_ptr L <= x < P_ptr L + 4 * (B L * Q L * T L)
        \/ V_ptr L <= x < V_ptr L + B L * T L * D L).
Proof.
  intros i Hi. destruct (thread_alone i) as [_ [_ [Hm He]]].
  pose proof (output_index_is_i i Hi) as Ho.
  assert (Hlt : (oi g (coords L i) <? aNO g) = true).
  { rewrite Ho. apply Z.ltb_lt. cbn [args_of aNO]. unfold thread_count in Hi. lia. }
  split; [| split].
  - rewrite Hm. unfold mem_after. rewrite Hlt, Ho. reflexivity.
  - intro x. rewrite He. unfold stored. rewrite Hlt, Ho. cbn [args_of aOut].
    split.
    + intros [a [n [v [Hin Hx]]]]. apply in_app_or in Hin. destruct Hin as [[Hin | []] | Hin].
      * apply same_store in Hin. destruct Hin as [<- [<- _]]. exact Hx.
      * exfalso. eapply accesses_never_store. exists a, n, v. split; eassumption.
    + intro Hx. exists (Out_ptr L + 8 * Z.of_nat i), 8. eexists.
      split; [apply in_or_app; left; left; reflexivity | exact Hx].
  - intros x [a [n [Hin Hx]]]. rewrite He in Hin. apply in_app_or in Hin.
    destruct Hin as [Hin | Hin].
    + unfold stored in Hin. destruct (_ <? _); [| destruct Hin]. destruct Hin as [Hin | []]. discriminate.
    + destruct (accesses_are_loads_in_range g (coords L i) T_passes x) as [Hr | Hr];
        [exists a, n; split; assumption | left | right]; exact Hr.
Qed.

(** *** The four hypotheses and conclusions of the race theorem. *)

Lemma every_thread_alone : forall i, (i < thread_count L)%nat ->
  steps thread_steps k (env_of k L i) (init m0) = Some (at_exit i)
  /\ step k (env_of k L i) (at_exit i) = Exit (at_exit i).
Proof.
  intros i _. destruct (thread_alone i) as [H1 [H2 _]].
  rewrite (same_parameters_same_environment k L same_params).
  rewrite (steps_read_only_the_body k exact_pv _ _ _ same_body).
  rewrite (step_reads_only_the_body k exact_pv _ _ same_body).
  split; assumption.
Qed.

Lemma the_threads_do_not_race : forall i j x,
  (i < thread_count L)%nat -> (j < thread_count L)%nat -> i <> j ->
  stores_byte (events (at_exit i)) x ->
  ~ stores_byte (events (at_exit j)) x /\ ~ loads_byte (events (at_exit j)) x.
Proof.
  intros i j x Hi Hj Hij Hst.
  destruct (what_a_thread_leaves i Hi) as [_ [Hsi _]].
  destruct (what_a_thread_leaves j Hj) as [_ [Hsj Hlj]].
  apply Hsi in Hst. split.
  - intro Hj'. apply Hsj in Hj'. lia.
  - intro Hl. apply Hlj in Hl. unfold thread_count in Hi.
    destruct (Out_apart_P L H); destruct (Out_apart_V L H); lia.
Qed.

Lemma a_thread_stores_the_source_sum : forall i, (i < thread_count L)%nat ->
  sum_of i = source_sum L (ctaid_y (coords L i)) (ctaid_x (coords L i)) (tid_x (coords L i)).
Proof.
  intros i Hi. pose proof sizes.
  destruct (coordinates_in_the_grid i Hi) as [Hb [Hq [Hd _]]].
  unfold sum_of, term. cbn [args_of aT aD aQ aNP aNV].
  destruct (coordinates_are_patterns i Hi) as [-> [-> ->]].
  exact (ExactPvLaunchContract.checked_shape_instantiates_the_source_dot_product
    Pf Vf (B L) (Q L) (T L) (D L) _ _ _ T_passes (shape_ok L H) Hb Hq Hd
    ltac:(unfold T_passes; lia) P_values V_values).
Qed.

Lemma a_sum_is_an_int64 : forall i, -9223372036854775808 <= sum_of i < 9223372036854775808.
Proof.
  intro i. unfold sum_of. destruct T_passes as [| n]; [cbn; lia |].
  cbn [EP.wacc]. generalize (EP.wacc (term g (coords L i) Pf Vf) n + term g (coords L i) Pf Vf n).
  intro z. unfold EP.wrap64, EP.I64MIN.
  pose proof (Z.mod_pos_bound (z - -9223372036854775808) 18446744073709551616 ltac:(lia)). lia.
Qed.

Lemma stored_and_read_back : forall m a z,
  -9223372036854775808 <= z < 9223372036854775808 ->
  int64_at (store_bytes m a 8 (u64 z)) a = Some z.
Proof.
  intros m a z Hz. unfold int64_at. rewrite load_what_was_stored.
  change (256 ^ Z.of_nat 8) with two64. fold (u64 (u64 z)). rewrite u64_u64.
  f_equal. unfold u64, two64. destruct (Z.ltb_spec z 0).
  - assert (E : z mod 18446744073709551616 = z + 18446744073709551616)
      by (symmetry; apply (Z.mod_unique _ _ (-1)); lia).
    rewrite E. destruct (Z.ltb_spec (z + 18446744073709551616) 9223372036854775808); lia.
  - rewrite Z.mod_small by lia. destruct (Z.ltb_spec z 9223372036854775808); lia.
Qed.
End OneLaunch.

(* ------------------------------------------------------------------ *)
(** ** The capstone                                                    *)
(* ------------------------------------------------------------------ *)

Lemma total_const : forall c n, total (fun _ => c) n = (n * c)%nat.
Proof. induction n; cbn [total]; [reflexivity |]. rewrite IHn. cbn [Nat.mul]. lia. Qed.

(** For every kernel with the emitted parameters and body, every launch that
    meets the contract, and every order the threads' steps may take:

    - no thread ever faults, however far the launch has got;
    - no order runs forever, all of them having the same number of steps, and
      one runs to the end;
    - at the end of any of them each output element, read as an int64, is the
      source's sum, and no byte outside the output has changed. *)
Theorem exact_pv_computes_the_source_sums : forall k,
  k_params k = k_params exact_pv -> k_body k = k_body exact_pv ->
  (* Launch: the shape and the buffers meet [contract] *)
  forall L, contract L ->
  (forall n M i why, ran k L n M -> (i < thread_count L)%nat ->
     step k (env_of k L i) (on (threads M i) (shared M)) <> Fault why)
  /\ (forall n M, ran k L n M -> (n <= thread_count L * thread_steps L)%nat)
  /\ (exists M, ran k L (thread_count L * thread_steps L) M /\ ended k L M)
  /\ (forall n M, ran k L n M -> ended k L M ->
       (forall b q d, 0 <= b < B L -> 0 <= q < Q L -> 0 <= d < D L ->
          int64_at (shared M) (Out_ptr L + 8 * ((b * Q L + q) * D L + d))
            = Some (source_sum L b q d))
       /\ (forall x, ~ (Out_ptr L <= x < Out_ptr L + 8 * (B L * Q L * D L)) ->
             shared M x = before L x)).
Proof.
  intros k Hp Hk L H.
  pose proof (every_thread_alone k Hp Hk L H) as Halone.
  pose proof (the_threads_do_not_race L H) as Hrace.
  pose proof (total_const (thread_steps L) (thread_count L)) as Htotal.
  unfold ran, ended. rewrite <- Htotal. split; [| split; [| split]].
  - exact (no_order_makes_a_thread_fault k (env_of k L) (thread_count L) (before L)
             (fun _ => thread_steps L) (at_exit L) Halone Hrace).
  - exact (every_order_ends k (env_of k L) (thread_count L) (before L)
             (fun _ => thread_steps L) (at_exit L) Halone Hrace).
  - exact (every_launch_finishes k (env_of k L) (thread_count L) (before L)
             (fun _ => thread_steps L) (at_exit L) Halone Hrace).
  - intros n M Hr Hall.
    destruct (threads_that_do_not_race_give_one_answer k (env_of k L) (thread_count L) (before L)
             (fun _ => thread_steps L) (at_exit L) Halone Hrace n M Hr Hall)
      as [_ [Hin Hout]].
    split.
    + intros b q d Hb Hq Hd.
      destruct (every_coordinate_has_one_thread L H b q d Hb Hq Hd) as [i [Hi [Hc [Hz _]]]].
      rewrite <- Hz. destruct (what_a_thread_leaves L H i Hi) as [Hm [Hs _]].
      unfold int64_at.
      rewrite (load_bytes_agree 8 (shared M) (mem (at_exit L i)))
        by (intros x Hx; apply Hin; [exact Hi | apply Hs; exact Hx]).
      rewrite Hm. fold (int64_at (store_bytes (before L) (Out_ptr L + 8 * Z.of_nat i) 8
                                    (u64 (sum_of L i))) (Out_ptr L + 8 * Z.of_nat i)).
      rewrite stored_and_read_back by apply a_sum_is_an_int64.
      rewrite a_thread_stores_the_source_sum by assumption. rewrite Hc. reflexivity.
    + intros x Hx. apply Hout. intros i Hi Hst.
      destruct (what_a_thread_leaves L H i Hi) as [_ [Hs _]]. apply Hs in Hst.
      apply Hx. unfold thread_count in Hi. lia.
Qed.

(* ------------------------------------------------------------------ *)
(** ** Runs in a chosen order                                          *)
(* ------------------------------------------------------------------ *)

(** Step the threads of a launch in the order a list gives them.  [None] if
    one of them cannot go on. *)
Fixpoint in_order (k : kernel) (L : launch) (order : list nat) (M : machine) : option machine :=
  match order with
  | [] => Some M
  | i :: rest =>
      if Nat.ltb i (thread_count L) then
        match step k (env_of k L i) (on (threads M i) (shared M)) with
        | Next s => in_order k L rest
                      (mk_machine (fun j => if Nat.eqb j i then s else threads M j) (mem s))
        | _ => None
        end
      else None
  end.

Definition launched (L : launch) : machine := start (before L).

Fixpoint nobody_goes_on (k : kernel) (L : launch) (M : machine) (n : nat) : bool :=
  match n with
  | O => true
  | S r => match step k (env_of k L r) (on (threads M r) (shared M)) with
           | Exit _ => nobody_goes_on k L M r
           | _ => false
           end
  end.

Lemma an_order_is_a_run : forall k L order n M M',
  ran k L n M -> in_order k L order M = Some M' -> ran k L (List.length order + n) M'.
Proof.
  induction order as [| i rest IH]; intros n M M' Hr Ho.
  - injection Ho as <-. exact Hr.
  - cbn [in_order] in Ho. destruct (Nat.ltb_spec i (thread_count L)) as [Hi | _]; [| discriminate].
    destruct (step k (env_of k L i) (on (threads M i) (shared M))) as [s | |] eqn:Hs; try discriminate.
    replace (List.length (i :: rest) + n)%nat with (List.length rest + S n)%nat by (cbn [List.length]; lia).
    eapply IH; [| exact Ho]. eapply one_more; [exact Hr |]. apply any_thread; assumption.
Qed.

Lemma nobody_goes_on_means_ended : forall k L M,
  nobody_goes_on k L M (thread_count L) = true -> ended k L M.
Proof.
  intros k L M. unfold ended, all_exited. generalize (thread_count L) as n.
  induction n as [| n IH]; intros H i Hi; [lia |]. cbn [nobody_goes_on] in H.
  destruct (step k (env_of k L n) (on (threads M n) (shared M))) as [| s |] eqn:Hs; try discriminate.
  destruct (Nat.eq_dec i n) as [-> | Hne]; [exists s; exact Hs | apply IH; [exact H | lia]].
Qed.

(** One thread after the other, each to its end; and one step each in turn. *)
Fixpoint repeat_nat (i n : nat) : list nat := match n with O => [] | S r => i :: repeat_nat i r end.
Definition one_by_one (L : launch) : list nat :=
  flat_map (fun i => repeat_nat i (thread_steps L)) (seq 0 (thread_count L)).
Definition last_one_first (L : launch) : list nat :=
  flat_map (fun i => repeat_nat i (thread_steps L)) (rev (seq 0 (thread_count L))).
Definition in_turn (L : launch) : list nat :=
  flat_map (fun _ => seq 0 (thread_count L)) (seq 0 (thread_steps L)).

(** What a run leaves at element [i] of the output, if every thread ended. *)
Definition answer (k : kernel) (L : launch) (order : list nat) (i : Z) : option Z :=
  match in_order k L order (launched L) with
  | Some M => if nobody_goes_on k L M (thread_count L)
              then int64_at (shared M) (Out_ptr L + 8 * i) else None
  | None => None
  end.

Lemma an_answer_is_a_run : forall k L order i v, answer k L order i = Some v ->
  exists M, ran k L (List.length order) M /\ ended k L M
    /\ int64_at (shared M) (Out_ptr L + 8 * i) = Some v.
Proof.
  intros k L order i v. unfold answer.
  destruct (in_order k L order (launched L)) as [M |] eqn:Ho; [| discriminate].
  destruct (nobody_goes_on k L M (thread_count L)) eqn:Hn; [| discriminate].
  intro Hv. exists M. split; [| split; [exact (nobody_goes_on_means_ended _ _ _ Hn) | exact Hv]].
  replace (List.length order) with (List.length order + 0)%nat by lia.
  eapply an_order_is_a_run; [apply at_start | exact Ho].
Qed.

(** The fault, if any, thread [i] meets next after an order. *)
Definition faults (L : launch) (order : list nat) (i : nat) : option string :=
  match in_order exact_pv L order (launched L) with
  | Some M => match step exact_pv (env_of exact_pv L i) (on (threads M i) (shared M)) with
              | Fault why => Some why
              | _ => None
              end
  | None => None
  end.

Lemma a_fault_is_reached : forall L order i why, faults L order i = Some why ->
  exists n M, ran exact_pv L n M
    /\ step exact_pv (env_of exact_pv L i) (on (threads M i) (shared M)) = Fault why.
Proof.
  intros L order i why. unfold faults.
  destruct (in_order exact_pv L order (launched L)) as [M |] eqn:Ho; [| discriminate].
  destruct (step exact_pv (env_of exact_pv L i) (on (threads M i) (shared M))) as [s | s | w] eqn:Hs;
    try discriminate.
  intro E. injection E as <-. exists (List.length order + 0)%nat, M. split; [| exact Hs].
  eapply an_order_is_a_run; [apply at_start | exact Ho].
Qed.

(* ------------------------------------------------------------------ *)
(** ** A launch that meets the contract, and two that do not           *)
(* ------------------------------------------------------------------ *)

(** Bytes at the spans given, [77 x + 5 mod 256] at address [x]. *)
Definition bytes_at (spans : list (Z * Z)) : Z -> option Z := fun x =>
  if existsb (fun s => (fst s <=? x) && (x <? fst s + snd s)) spans
  then Some ((77 * x + 5) mod 256) else None.

Lemma bytes_at_there : forall spans a0 n0 a n, In (a0, n0) spans ->
  a0 <= a -> a + n <= a0 + n0 -> there (bytes_at spans) a n.
Proof.
  intros spans a0 n0 a n Hin Ha Hn x Hx. unfold bytes_at.
  replace (existsb _ spans) with true; [discriminate |]. symmetry.
  apply existsb_exists. exists (a0, n0). split; [exact Hin |]. cbn [fst snd].
  apply andb_true_intro. split; [apply Z.leb_le | apply Z.ltb_lt]; lia.
Qed.
Lemma bytes_at_bytes : forall spans, holds_bytes (bytes_at spans).
Proof.
  intros spans x v. unfold bytes_at. destruct (existsb _ spans); [| discriminate].
  intro E. injection E as <-. apply Z.mod_pos_bound. lia.
Qed.

(** Two batches, two queries, three steps, two head dimensions: 8 threads. *)
Definition small : launch := mk_launch 2 2 3 2 4096 8193 12288
  (bytes_at [(4096, 48); (8193, 12); (12288, 64)]).

Theorem small_meets_the_contract : contract small.
Proof.
  constructor; try reflexivity; try apply bytes_at_bytes.
  - unfold ExactPvLaunchContract.checked_shape. cbn. repeat split; vm_compute; discriminate.
  - cbn. unfold two64. lia.
  - cbn. unfold two64. lia.
  - cbn. unfold two64. lia.
  - apply (bytes_at_there _ 4096 48); cbn; [tauto | lia | lia].
  - apply (bytes_at_there _ 8193 12); cbn; [tauto | lia | lia].
  - apply (bytes_at_there _ 12288 64); cbn; [tauto | lia | lia].
  - right. cbn. lia.
  - right. cbn. lia.
Qed.

(** The source's sums, and a run's answers, element by element. *)
Definition sums (L : launch) : list Z :=
  flat_map (fun b => flat_map (fun q => map (fun d =>
      source_sum L (Z.of_nat b) (Z.of_nat q) (Z.of_nat d))
    (seq 0 (Z.to_nat (D L)))) (seq 0 (Z.to_nat (Q L)))) (seq 0 (Z.to_nat (B L))).
Definition answers (L : launch) (order : list nat) : list (option Z) :=
  map (fun i => answer exact_pv L order (Z.of_nat i)) (seq 0 (thread_count L)).

Theorem small_gives_the_source_sums_in_two_orders :
  sums small = [142519497012; -417125693021; -368349235548; -223181850921;
                114029941470; -145821465131; -126421767962; 315548055201]
  /\ answers small (one_by_one small) = map Some (sums small)
  /\ answers small (in_turn small) = map Some (sums small).
Proof. vm_compute. repeat split. Qed.

(** Two threads, one step each; [p] and [out] say where the weights and the
    output are.  Memory is the same whatever they are. *)
Definition two_threads (p out : Z) : launch := mk_launch 1 1 1 2 p 8193 out
  (bytes_at [(4096, 16); (8193, 2); (12288, 16)]).

Theorem two_threads_apart_meet_the_contract : contract (two_threads 4096 12288).
Proof.
  constructor; try reflexivity; try apply bytes_at_bytes.
  - unfold ExactPvLaunchContract.checked_shape. cbn. repeat split; vm_compute; discriminate.
  - cbn. unfold two64. lia.
  - cbn. unfold two64. lia.
  - cbn. unfold two64. lia.
  - apply (bytes_at_there _ 4096 16); cbn; [tauto | lia | lia].
  - apply (bytes_at_there _ 8193 2); cbn; [tauto | lia | lia].
  - apply (bytes_at_there _ 12288 16); cbn; [tauto | lia | lia].
  - right. cbn. lia.
  - right. cbn. lia.
Qed.

(** The output moved onto the weights, and nothing else: thread 0 stores
    where thread 1 loads, and the answer is whichever came first. *)
Theorem output_over_the_weights_gives_two_answers :
  let L := two_threads 4096 4096 in
  sums L = [325528864154; -385076827109]
  /\ (exists n M, ran exact_pv L n M /\ ended exact_pv L M
        /\ int64_at (shared M) (Out_ptr L + 8 * 1) = Some (-385076827109))
  /\ (exists n M, ran exact_pv L n M /\ ended exact_pv L M
        /\ int64_at (shared M) (Out_ptr L + 8 * 1) = Some (-330412744538)).
Proof.
  intro L. split; [vm_compute; reflexivity |]. split.
  - destruct (an_answer_is_a_run exact_pv L (last_one_first L) 1 (-385076827109)) as [M HM];
      [vm_compute; reflexivity | eexists; exists M; exact HM].
  - destruct (an_answer_is_a_run exact_pv L (one_by_one L) 1 (-330412744538)) as [M HM];
      [vm_compute; reflexivity | eexists; exists M; exact HM].
Qed.

(** The weights moved two bytes, still inside memory that is there: thread 0
    faults at its first load. *)
Theorem misaligned_weights_fault :
  let L := two_threads 4098 12288 in
  exists n M, ran exact_pv L n M
    /\ step exact_pv (env_of exact_pv L 0) (on (threads M 0%nat) (shared M))
       = Fault "load from memory that is absent or misaligned".
Proof.
  intro L. apply (a_fault_is_reached L (repeat_nat 0 36)). vm_compute. reflexivity.
Qed.

(** The same body with [P_0] and [V_1] declared the other way round, and a
    launch that meets the contract: the driver's first value, the weights'
    address, now lands in [V_1], and the answer is not the source's.  This is
    why the theorem asks for the parameters too. *)
Definition swapped : kernel := {|
  k_version := k_version exact_pv; k_target := k_target exact_pv;
  k_address_size := k_address_size exact_pv; k_name := k_name exact_pv;
  k_params := (PU64, "V_1"%string) :: (PU64, "P_0"%string) :: skipn 2 (k_params exact_pv);
  k_notes := k_notes exact_pv; k_maxnreg := k_maxnreg exact_pv;
  k_decls := k_decls exact_pv; k_body := k_body exact_pv |}.
Definition one_thread_launch : launch := mk_launch 1 1 1 1 4096 8196 12288
  (bytes_at [(4096, 16); (8196, 16); (12288, 16)]).

Theorem parameters_in_another_order_give_another_answer :
  let L := one_thread_launch in
  contract L /\ wf_kernel swapped = true /\ k_body swapped = k_body exact_pv
  /\ source_sum L 0 0 0 = 226282259229
  /\ (exists n M, ran swapped L n M /\ ended swapped L M
        /\ int64_at (shared M) (Out_ptr L + 8 * 0) = Some 2753666845).
Proof.
  intro L. split; [| split; [vm_compute; reflexivity | split; [reflexivity |
    split; [vm_compute; reflexivity |]]]].
  - constructor; try reflexivity; try apply bytes_at_bytes.
    + unfold ExactPvLaunchContract.checked_shape. cbn. repeat split; vm_compute; discriminate.
    + cbn. unfold two64. lia.
    + cbn. unfold two64. lia.
    + cbn. unfold two64. lia.
    + apply (bytes_at_there _ 4096 16); cbn; [tauto | lia | lia].
    + apply (bytes_at_there _ 8196 16); cbn; [tauto | lia | lia].
    + apply (bytes_at_there _ 12288 16); cbn; [tauto | lia | lia].
    + right. cbn. lia.
    + right. cbn. lia.
  - destruct (an_answer_is_a_run swapped L (one_by_one L) 0 2753666845) as [M HM];
      [vm_compute; reflexivity | eexists; exists M; exact HM].
Qed.

Print Assumptions exact_pv_computes_the_source_sums.
Print Assumptions every_coordinate_has_one_thread.
Print Assumptions small_meets_the_contract.
Print Assumptions small_gives_the_source_sums_in_two_orders.
Print Assumptions two_threads_apart_meet_the_contract.
Print Assumptions output_over_the_weights_gives_two_answers.
Print Assumptions misaligned_weights_fault.
Print Assumptions parameters_in_another_order_give_another_answer.
