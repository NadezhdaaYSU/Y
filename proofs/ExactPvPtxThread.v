(** * One thread of [exact_pv]'s PTX, for every input

    [ExactPvPtx.v] holds the emitted PTX as a term; [ExactPvPtxRuns.v] runs it
    on five launches.  This file proves what one thread does for ALL of them:
    any nine parameters of the declared widths, any coordinates, any memory
    that holds the three buffers ([one_thread]).

    - It takes [41 + 40 n] steps and exits, where [n] is [T] read as signed,
      or 0 if that is negative.  It never faults.
    - It loads exactly the elements the hand model's masked indices name, in
      order, and nothing else.
    - It stores at most one word, at its own output index, if that is below
      [NO]: the bits of [ExactPvExact.wacc] over [ExactPvExact.emitted_term].

    So the hand model in [ExactPvExact.v], which a person read off the PTX, is
    now a theorem about the PTX: [p_index], [v_index], [o_index], [mload] and
    [wacc] are what the instructions compute, wraps and masks included.

    No licence on the indices or the accumulator is used here.  That is on
    purpose: the masks keep every access inside the three extents whatever
    the shape is, and where an index wraps, this theorem says what is loaded
    instead.  The licences enter in [ExactPvPtxLaunch.v], where the answer has
    to be the source's.

    Gates:  tests/proofs_are_checked.rs, tests/exact_pv_certificate.rs *)

From Stdlib Require Import ZArith List String Bool Lia.
Require Import PtxSubset PtxSteps PtxThreads ExactPvPtx.
Require ExactPvExact.
Import ListNotations.
Module EP := ExactPvExact.
Local Open Scope Z_scope.

(* ------------------------------------------------------------------ *)
(** ** Arithmetic on bit patterns                                      *)
(* ------------------------------------------------------------------ *)

Lemma u32_id : forall z, 0 <= z < two32 -> u32 z = z.
Proof. intros. apply Z.mod_small. assumption. Qed.
Lemma u64_id : forall z, 0 <= z < two64 -> u64 z = z.
Proof. intros. apply Z.mod_small. assumption. Qed.
Lemma u32_u32 : forall z, u32 (u32 z) = u32 z.
Proof. intro. apply Z.mod_mod. discriminate. Qed.
Lemma u64_u64 : forall z, u64 (u64 z) = u64 z.
Proof. intro. apply Z.mod_mod. discriminate. Qed.

Lemma u32_add_l : forall a b, u32 (u32 a + b) = u32 (a + b).
Proof. intros. unfold u32. apply Zplus_mod_idemp_l. Qed.
Lemma u32_add_r : forall a b, u32 (a + u32 b) = u32 (a + b).
Proof. intros. unfold u32. apply Zplus_mod_idemp_r. Qed.
Lemma u32_mul_l : forall a b, u32 (u32 a * b) = u32 (a * b).
Proof. intros. unfold u32. apply Zmult_mod_idemp_l. Qed.
Lemma u32_mul_r : forall a b, u32 (a * u32 b) = u32 (a * b).
Proof. intros. unfold u32. apply Zmult_mod_idemp_r. Qed.
Lemma u64_add_l : forall a b, u64 (u64 a + b) = u64 (a + b).
Proof. intros. unfold u64. apply Zplus_mod_idemp_l. Qed.
Lemma u64_add_r : forall a b, u64 (a + u64 b) = u64 (a + b).
Proof. intros. unfold u64. apply Zplus_mod_idemp_r. Qed.
Lemma u64_mul_r : forall a b, u64 (a * u64 b) = u64 (a * b).
Proof. intros. unfold u64. apply Zmult_mod_idemp_r. Qed.

(** The hand model's signed wraps and the PTX's patterns are the same number
    modulo 2^32 and 2^64. *)
Lemma u32_wrap32 : forall z, u32 (EP.MC.wrap32 z) = u32 z.
Proof.
  intro z. unfold u32, EP.MC.wrap32, EP.MC.I32MIN, two32.
  rewrite Zplus_mod_idemp_l. f_equal. lia.
Qed.
Lemma u64_wrap64 : forall z, u64 (EP.wrap64 z) = u64 z.
Proof.
  intro z. unfold u64, EP.wrap64, EP.I64MIN, two64.
  rewrite Zplus_mod_idemp_l. f_equal. lia.
Qed.
Lemma wrap32_range : forall z, -2147483648 <= EP.MC.wrap32 z < 2147483648.
Proof.
  intro z. unfold EP.MC.wrap32, EP.MC.I32MIN.
  pose proof (Z.mod_pos_bound (z - -2147483648) 4294967296 ltac:(lia)). lia.
Qed.
Lemma u32_of_is_the_pattern : forall z, EP.u32_of (EP.W z) = u32 z.
Proof.
  intro z. rewrite <- (u32_wrap32 z). unfold EP.W.
  pose proof (wrap32_range z) as H. generalize dependent (EP.MC.wrap32 z). intros w H.
  unfold EP.u32_of, u32, two32. destruct (Z.ltb_spec w 0).
  - replace w with ((w + 4294967296) + (-1) * 4294967296) at 2 by lia.
    rewrite Z.mod_add by lia. rewrite Z.mod_small; lia.
  - rewrite Z.mod_small; lia.
Qed.

Lemma u32_add_wrap32 : forall x y, u32 (EP.MC.wrap32 x + y) = u32 (x + y).
Proof. intros. rewrite <- u32_add_l, u32_wrap32, u32_add_l. reflexivity. Qed.
Lemma u32_mul_wrap32 : forall x y, u32 (EP.MC.wrap32 x * y) = u32 (x * y).
Proof. intros. rewrite <- u32_mul_l, u32_wrap32, u32_mul_l. reflexivity. Qed.

(** The bits of the three indices: the hand model wraps after every
    operation, and wrapping once at the end gives the same bits. *)
Lemma p_index_bits : forall b q Q T t,
  EP.u32_of (EP.p_index b q Q T t) = u32 ((b * Q + q) * T + t).
Proof.
  intros. unfold EP.p_index. rewrite u32_of_is_the_pattern. unfold EP.W.
  rewrite u32_add_wrap32, <- u32_add_l, u32_mul_wrap32, <- u32_mul_l, u32_add_wrap32.
  rewrite u32_mul_l, u32_add_l. reflexivity.
Qed.
Lemma v_index_bits : forall b T D d t,
  EP.u32_of (EP.v_index b T D d t) = u32 ((b * T + t) * D + d).
Proof. intros. exact (p_index_bits b t T D d). Qed.
Lemma o_index_bits : forall b q Q D d,
  EP.u32_of (EP.o_index b q Q D d) = u32 ((b * Q + q) * D + d).
Proof. intros. exact (p_index_bits b q Q D d). Qed.

(** The signed reading of a byte. *)
Definition sgn8 (b : Z) : Z := if b <? 128 then b else b - 256.

(* ------------------------------------------------------------------ *)
(** ** What the thread is given                                        *)
(* ------------------------------------------------------------------ *)

(** [N] unsigned 32-bit words from address [P] on: [Pf i] is word [i]. *)
Definition holds_u32 (m : Z -> option Z) (P N : Z) (Pf : Z -> Z) : Prop :=
  0 <= P /\ P mod 4 = 0 /\ P + 4 * N <= two64
  /\ forall i, 0 <= i < N -> load_bytes m (P + 4 * i) 4 = Some (Pf i) /\ 0 <= Pf i < two32.

(** [N] signed bytes from address [V] on: [Vf i] is byte [i]. *)
Definition holds_s8 (m : Z -> option Z) (V N : Z) (Vf : Z -> Z) : Prop :=
  0 <= V /\ V + N <= two64
  /\ forall i, 0 <= i < N -> exists b, m (V + i) = Some b /\ 0 <= b < 256 /\ Vf i = sgn8 b.

(** Room for [N] 64-bit words from address [O] on. *)
Definition room_s64 (m : Z -> option Z) (O N : Z) : Prop :=
  0 <= O /\ O mod 8 = 0 /\ O + 8 * N <= two64
  /\ forall x, O <= x < O + 8 * N -> m x <> None.

(** The nine parameters, as the launch passes them. *)
Record args := mk_args { aP : Z; aV : Z; aOut : Z; aT : Z; aD : Z; aQ : Z; aNP : Z; aNV : Z; aNO : Z }.

Definition params_of (g : args) : string -> option Z := fun p =>
  if String.eqb p "P_0" then Some (aP g)
  else if String.eqb p "V_1" then Some (aV g)
  else if String.eqb p "Out_2" then Some (aOut g)
  else if String.eqb p "T_3" then Some (aT g)
  else if String.eqb p "D_4" then Some (aD g)
  else if String.eqb p "Q_5" then Some (aQ g)
  else if String.eqb p "NP_6" then Some (aNP g)
  else if String.eqb p "NV_7" then Some (aNV g)
  else if String.eqb p "NO_8" then Some (aNO g)
  else None.

Definition pattern32 (z : Z) : Prop := 0 <= z < two32.
Definition pattern64 (z : Z) : Prop := 0 <= z < two64.

Definition args_ok (g : args) : Prop :=
  pattern64 (aP g) /\ pattern64 (aV g) /\ pattern64 (aOut g)
  /\ pattern32 (aT g) /\ pattern32 (aD g) /\ pattern32 (aQ g)
  /\ pattern32 (aNP g) /\ pattern32 (aNV g) /\ pattern32 (aNO g).

(* ------------------------------------------------------------------ *)
(** ** One thread, line by line                                        *)
(* ------------------------------------------------------------------ *)

Local Opaque u32 u64 sgn32 sext8.

Section OneThread.
Variable g : args.
Variable th : thread.
Variable m : Z -> option Z.
Variables Pf Vf : Z -> Z.

Hypothesis Hg : args_ok g.
Hypothesis HP : holds_u32 m (aP g) (aNP g) Pf.
Hypothesis HV : holds_s8 m (aV g) (aNV g) Vf.
Hypothesis HO : room_s64 m (aOut g) (aNO g).

Local Notation e := (mk_env (params_of g) th).
Local Notation q := (u32 (ctaid_x th)).
Local Notation b := (u32 (ctaid_y th)).
Local Notation d := (u32 (tid_x th)).
Local Notation T := (aT g).
Local Notation D := (aD g).
Local Notation Q := (aQ g).

(** The bits of the three element indices. *)
Definition pi (t : Z) : Z := u32 ((b * Q + q) * T + t).
Definition vi (t : Z) : Z := u32 ((b * T + t) * D + d).
Definition oi : Z := u32 ((b * Q + q) * D + d).

(** The term of iteration [t], as the hand model writes it. *)
Definition term : nat -> Z :=
  EP.emitted_term Pf Vf b q Q T D d (aNP g) (aNV g).

(** The two operands of iteration [t], masked as the kernel masks them. *)
Definition p_seen (t : Z) : Z := if pi t <? aNP g then Pf (pi t) else 0.
Definition v_seen (t : Z) : Z := if vi t <? aNV g then Vf (vi t) else 0.

Lemma term_bits : forall t,
  u64 (term t) = u64 (p_seen (Z.of_nat t) * v_seen (Z.of_nat t)).
Proof.
  intro t. unfold term, EP.emitted_term, EP.mload.
  rewrite u64_wrap64, p_index_bits, v_index_bits. reflexivity.
Qed.

(** The accesses of iterations [0 .. n-1], newest first. *)
Definition p_load (t : Z) : list event :=
  if pi t <? aNP g then [Load (aP g + 4 * pi t) 4] else [].
Definition v_load (t : Z) : list event :=
  if vi t <? aNV g then [Load (aV g + vi t) 1] else [].
Fixpoint accesses (n : nat) : list event :=
  match n with
  | O => []
  | S r => v_load (Z.of_nat r) ++ p_load (Z.of_nat r) ++ accesses r
  end.

(** *** The memory facts, at the addresses the kernel forms. *)

Lemma p_address : forall i, 0 <= i < aNP g ->
  u64 (aP g + u64 (u32 (u32 (0 * aNP g) + i) * 2 ^ 2)) = aP g + 4 * i.
Proof.
  intros i Hi. destruct HP as [H0 [_ [H1 _]]].
  destruct Hg as [_ [_ [_ [_ [_ [_ [[_ HN] _]]]]]]].
  replace (u32 (0 * aNP g)) with 0 by reflexivity.
  rewrite Z.add_0_l, (u32_id i) by (unfold two32 in *; lia).
  change (2 ^ 2) with 4. unfold two64, two32 in *.
  rewrite (u64_id (i * 4)), u64_id by (unfold two64; lia). lia.
Qed.

Lemma v_address : forall i, 0 <= i < aNV g ->
  u64 (aV g + u64 (u32 (u32 (0 * aNV g) + i) * 2 ^ 0)) = aV g + i.
Proof.
  intros i Hi. destruct HV as [H0 [H1 _]].
  destruct Hg as [_ [_ [_ [_ [_ [_ [_ [[_ HN] _]]]]]]]].
  replace (u32 (0 * aNV g)) with 0 by reflexivity.
  rewrite Z.add_0_l, (u32_id i) by (unfold two32 in *; lia).
  change (2 ^ 0) with 1. unfold two64, two32 in *.
  rewrite (u64_id (i * 1)), u64_id by (unfold two64; lia). lia.
Qed.

Lemma o_address : forall i, 0 <= i < aNO g ->
  u64 (aOut g + u64 (u32 (u32 (0 * aNO g) + i) * 2 ^ 3)) = aOut g + 8 * i.
Proof.
  intros i Hi. destruct HO as [H0 [_ [H1 _]]].
  destruct Hg as [_ [_ [_ [_ [_ [_ [_ [_ [_ HN]]]]]]]]].
  replace (u32 (0 * aNO g)) with 0 by reflexivity.
  rewrite Z.add_0_l, (u32_id i) by (unfold two32 in *; lia).
  change (2 ^ 3) with 8. unfold two64, two32 in *.
  rewrite (u64_id (i * 8)), u64_id by (unfold two64; lia). lia.
Qed.

Lemma p_loads : forall i, 0 <= i < aNP g ->
  load_at (init m) (aP g + 4 * i) 4 = Some (Pf i).
Proof.
  intros i Hi. destruct HP as [_ [Hal [_ H]]]. unfold load_at. cbn [mem init].
  change (Z.of_nat 4) with 4.
  replace ((aP g + 4 * i) mod 4) with 0
    by (rewrite Z.mul_comm, Z.mod_add by lia; symmetry; exact Hal).
  exact (proj1 (H i Hi)).
Qed.

Lemma v_loads : forall i, 0 <= i < aNV g ->
  exists x, load_at (init m) (aV g + i) 1 = Some x /\ sgn32 (sext8 x) = Vf i.
Proof.
  intros i Hi. destruct HV as [_ [_ H]]. destruct (H i Hi) as [x [Hx [Hr Hv]]].
  exists x. split.
  - unfold load_at. cbn [mem init]. change (Z.of_nat 1) with 1. rewrite Z.mod_1_r.
    cbn [negb Z.eqb load_bytes]. rewrite Hx. f_equal. lia.
  - rewrite Hv. apply sext8_is_the_signed_byte. exact Hr.
Qed.

(** The same loads, at the addresses as the kernel writes them. *)
Lemma p_loads_there : forall i, 0 <= i < aNP g ->
  load_at (init m) (u64 (aP g + u64 (u32 (u32 (0 * aNP g) + i) * 2 ^ 2))) 4 = Some (Pf i).
Proof. intros. rewrite p_address by assumption. apply p_loads. assumption. Qed.
Lemma v_loads_there : forall i x, 0 <= i < aNV g -> load_at (init m) (aV g + i) 1 = Some x ->
  load_at (init m) (u64 (aV g + u64 (u32 (u32 (0 * aNV g) + i) * 2 ^ 0))) 1 = Some x.
Proof. intros. rewrite v_address by assumption. assumption. Qed.

Lemma bytes_there_load : forall n mm a,
  (forall x, a <= x < a + Z.of_nat n -> mm x <> None) -> exists w, load_bytes mm a n = Some w.
Proof.
  induction n; intros mm a H; [eexists; reflexivity |].
  cbn [load_bytes]. destruct (mm a) as [x |] eqn:Hx; [| exfalso; apply (H a); [lia | exact Hx]].
  destruct (IHn mm (a + 1)) as [w Hw]; [intros y Hy; apply H; lia |].
  rewrite Hw. eexists. reflexivity.
Qed.

Lemma o_has_room : forall i, 0 <= i < aNO g ->
  exists w, load_at (init m) (u64 (aOut g + u64 (u32 (u32 (0 * aNO g) + i) * 2 ^ 3))) 8 = Some w.
Proof.
  intros i Hi. rewrite o_address by assumption.
  destruct HO as [_ [Hal [_ H]]]. unfold load_at. cbn [mem init].
  change (Z.of_nat 8) with 8.
  replace ((aOut g + 8 * i) mod 8) with 0
    by (rewrite Z.mul_comm, Z.mod_add by lia; symmetry; exact Hal).
  apply bytes_there_load. intros x Hx. apply H. lia.
Qed.

(** The thread is at the loop's head, about to run iteration [n]. *)
Record at_head (n : nat) (s : state) : Prop := {
  h_pc : pc s = 21%nat;
  h_T : r32 s 0%nat = Some T;
  h_D : r32 s 1%nat = Some D;
  h_Q : r32 s 2%nat = Some Q;
  h_NP : r32 s 3%nat = Some (aNP g);
  h_NV : r32 s 4%nat = Some (aNV g);
  h_NO : r32 s 5%nat = Some (aNO g);
  h_q : r32 s 6%nat = Some q;
  h_b : r32 s 7%nat = Some b;
  h_d : r32 s 8%nat = Some d;
  h_row : r32 s 11%nat = Some (u32 ((b * Q + q) * T));
  h_vrow : r32 s 12%nat = Some (u32 (b * T));
  h_t : r32 s 14%nat = Some (Z.of_nat n);
  h_end : r32 s 15%nat = Some T;
  h_P : r64 s 0%nat = Some (aP g);
  h_V : r64 s 1%nat = Some (aV g);
  h_Out : r64 s 2%nat = Some (aOut g);
  h_acc : r64 s 3%nat = Some (u64 (EP.wacc term n));
  h_mem : mem s = m;
  h_ev : events s = accesses n
}.

(** Lines 0 to 20: the parameters, the coordinates and the two rows. *)
Lemma the_prologue : exists s, steps 21 exact_pv e (init m) = Some s /\ at_head 0 s.
Proof.
  destruct Hg as [H1 [H2 [H3 [H4 [H5 [H6 [H7 [H8 H9]]]]]]]].
  eexists. split.
  { do 21 (run_line; [try reflexivity; assumption .. |]). reflexivity. }
  constructor; try reflexivity; try look_up; try find_pc.
  eapply eq_trans; [look_up |]. cbn [e_thread sreg_val].
  rewrite u32_mul_l, <- (u32_mul_l (u32 _ + _)), u32_add_l, u32_mul_l. reflexivity.
Qed.

Lemma loop_test : forall n, Z.of_nat n < 2147483648 ->
  setp_val CGe S32 (Z.of_nat n) T = (sgn32 T <=? Z.of_nat n).
Proof.
  intros n Hn. cbn [setp_val cmp_holds]. f_equal.
  Local Transparent sgn32. unfold sgn32. Local Opaque sgn32.
  rewrite (proj2 (Z.ltb_lt _ _)) by lia. reflexivity.
Qed.

Lemma sgn32_small : pattern32 T -> sgn32 T < 2147483648.
Proof.
  intros [H0 H1]. Local Transparent sgn32. unfold sgn32. Local Opaque sgn32.
  unfold two32 in *. destruct (Z.ltb_spec T 2147483648); lia.
Qed.

(** Lines 21 to 60: one iteration. *)
Lemma one_pass : forall n s, at_head n s -> Z.of_nat n < sgn32 T ->
  exists s', steps 40 exact_pv e s = Some s' /\ at_head (S n) s'.
Proof.
  intros n s H Hn.
  assert (Hsm : sgn32 T < 2147483648) by (apply sgn32_small; apply Hg).
  assert (Hgo : setp_val CGe S32 (Z.of_nat n) T = false).
  { rewrite loop_test by lia. apply Z.leb_gt. exact Hn. }
  destruct H.
  set (P_at := u32 (u32 ((b * Q + q) * T) + Z.of_nat n)) in *.
  assert (EP_at : P_at = pi (Z.of_nat n)) by apply u32_add_l.
  set (V_at := u32 (u32 (u32 (u32 (b * T) + Z.of_nat n) * D) + d)) in *.
  assert (EV_at : V_at = vi (Z.of_nat n)).
  { unfold V_at, vi.
    rewrite (u32_add_l (b * T)), (u32_mul_l (b * T + _)), u32_add_l. reflexivity. }
  assert (HP_at : 0 <= P_at) by apply u32_range.
  assert (HV_at : 0 <= V_at) by apply u32_range.
  (* the two values loaded, and the two events *)
  assert (Hnext : u32 (Z.of_nat n + 1) = Z.of_nat (S n))
    by (rewrite u32_id by (unfold two32; lia); lia).
  assert (Hacc : forall p v, p = p_seen (Z.of_nat n) -> sgn32 v = v_seen (Z.of_nat n) ->
    u64 (u64 (EP.wacc term n) + u64 (p * u64 (sgn32 v))) = u64 (EP.wacc term (S n))).
  { intros p v -> ->. rewrite u64_mul_r. cbn [EP.wacc].
    rewrite u64_wrap64, u64_add_l.
    rewrite <- (u64_add_r (EP.wacc term n) (term n)), term_bits, u64_add_r. reflexivity. }
  assert (Hev : accesses (S n) = v_load (Z.of_nat n) ++ p_load (Z.of_nat n) ++ accesses n)
    by reflexivity.
  unfold p_seen, v_seen in Hacc. unfold p_load, v_load in Hev.
  rewrite <- EP_at, <- EV_at in Hacc, Hev.
  assert (GP : (setp_val CLt U32 0 1 && setp_val CLt U32 P_at (aNP g))%bool = (P_at <? aNP g)) by reflexivity.
  assert (GV : (setp_val CLt U32 0 1 && setp_val CLt U32 V_at (aNV g))%bool = (V_at <? aNV g)) by reflexivity.
  assert (GP' := f_equal negb GP). assert (GV' := f_equal negb GV).
  assert (Haddr : P_at < aNP g -> aP g + 4 * P_at = u64 (aP g + u64 (u32 (u32 (0 * aNP g) + P_at) * 2 ^ 2)))
    by (intro; symmetry; apply p_address; lia).
  assert (Vaddr : V_at < aNV g -> aV g + V_at = u64 (aV g + u64 (u32 (u32 (0 * aNV g) + V_at) * 2 ^ 0)))
    by (intro; symmetry; apply v_address; lia).
  destruct (P_at <? aNP g) eqn:EPn; destruct (V_at <? aNV g) eqn:EVn;
    cbn [negb] in GP', GV'; cbn [app] in Hev;
    try (apply Z.ltb_lt in EPn; rewrite Haddr in Hev by exact EPn;
         pose proof (p_loads_there P_at (conj HP_at EPn)) as LP);
    try (apply Z.ltb_lt in EVn; rewrite Vaddr in Hev by exact EVn;
         destruct (v_loads V_at (conj HV_at EVn)) as [x [Hx Hxv]];
         pose proof (v_loads_there V_at x (conj HV_at EVn) Hx) as LV);
    clear Haddr Vaddr EP_at EV_at; subst P_at V_at;
    eexists; (split;
    [ do 2 run_line; skip_guarded Hgo; do 12 run_line;
      first [ run_guarded GP; [eapply load_over; [look_up | exact LP] |]; skip_guarded GP'
            | skip_guarded GP; run_guarded GP' ];
      do 15 run_line;
      first [ run_guarded GV; [eapply load_over; [look_up | exact LV] |]; skip_guarded GV'
            | skip_guarded GV; run_guarded GV' ];
      do 6 run_line; reflexivity
    | constructor; try look_up; try find_pc;
      [ rewrite <- Hnext; look_up
      | eapply eq_trans; [look_up |]; f_equal; apply Hacc; [reflexivity | first [exact Hxv | reflexivity]]
      | rewrite Hev; look_up ] ]).
Qed.

(** Every iteration the loop makes, [n] of them. *)
Lemma the_passes : forall n s0, at_head 0 s0 -> Z.of_nat n <= Z.max 0 (sgn32 T) ->
  exists s, steps (40 * n) exact_pv e s0 = Some s /\ at_head n s.
Proof.
  induction n; intros s0 H0 Hn.
  - exists s0. split; [reflexivity | exact H0].
  - destruct (IHn s0 H0 ltac:(lia)) as [s1 [H1 Hh1]].
    destruct (one_pass n s1 Hh1 ltac:(lia)) as [s2 [H2 Hh2]].
    exists s2. split; [| exact Hh2].
    replace (40 * S n)%nat with (40 * n + 40)%nat by lia.
    eapply steps_app; eassumption.
Qed.

(** What the thread stores: one word if its output index is in range. *)
Definition stored (n : nat) : list event :=
  if oi <? aNO g then [Store (aOut g + 8 * oi) 8 (u64 (EP.wacc term n))] else [].
Definition mem_after (n : nat) : Z -> option Z :=
  if oi <? aNO g then store_bytes m (aOut g + 8 * oi) 8 (u64 (EP.wacc term n)) else m.

(** Lines 21 to 23, then 61 to 77: the loop ends and the sum is stored. *)
Lemma the_ending : forall n s, at_head n s -> sgn32 T <= Z.of_nat n -> Z.of_nat n < 2147483648 ->
  exists s', steps 20 exact_pv e s = Some s' /\ pc s' = 78%nat
    /\ mem s' = mem_after n /\ events s' = stored n ++ accesses n.
Proof.
  intros n s H Hn Hn31.
  assert (Hout : setp_val CGe S32 (Z.of_nat n) T = true).
  { rewrite loop_test by lia. apply Z.leb_le. exact Hn. }
  destruct H.
  set (O_at := u32 (u32 (u32 (u32 (b * Q) + q) * D) + d)) in *.
  assert (EO_at : O_at = oi).
  { unfold O_at, oi.
    rewrite (u32_add_l (b * Q)), (u32_mul_l (b * Q + _)), u32_add_l. reflexivity. }
  assert (HO_at : 0 <= O_at) by apply u32_range.
  assert (GO : (setp_val CLt U32 0 1 && setp_val CLt U32 O_at (aNO g))%bool = (O_at <? aNO g)) by reflexivity.
  assert (Oaddr : O_at < aNO g -> aOut g + 8 * O_at = u64 (aOut g + u64 (u32 (u32 (0 * aNO g) + O_at) * 2 ^ 3)))
    by (intro; symmetry; apply o_address; lia).
  unfold stored, mem_after. rewrite <- EO_at.
  destruct (O_at <? aNO g) eqn:EOn; cbn [app].
  - apply Z.ltb_lt in EOn. rewrite Oaddr by exact EOn.
    destruct (o_has_room O_at (conj HO_at EOn)) as [w Hw].
    clear Oaddr EO_at. subst O_at.
    eexists. split.
    { do 2 run_line. run_guarded Hout. do 16 run_line.
      run_guarded GO; [eapply load_over; [look_up | exact Hw] |]. reflexivity. }
    split; [find_pc | split; look_up].
  - clear Oaddr EO_at. subst O_at.
    eexists. split.
    { do 2 run_line. run_guarded Hout. do 16 run_line. skip_guarded GO. reflexivity. }
    split; [find_pc | split; look_up].
Qed.

(** ** The whole thread

    It takes [41 + 40 n] steps and exits, where [n] is the number of
    iterations: [T] read as signed, and none if that is negative.  This holds
    for any nine parameters of the declared widths, at any coordinates, with
    no licence on the indices: the masks keep every access inside the three
    extents. *)
Definition passes : nat := Z.to_nat (sgn32 T).

Theorem one_thread : exists s,
  steps (41 + 40 * passes) exact_pv e (init m) = Some s
  /\ step exact_pv e s = Exit s
  /\ mem s = mem_after passes
  /\ events s = stored passes ++ accesses passes.
Proof.
  assert (Hsm : sgn32 T < 2147483648) by (apply sgn32_small; apply Hg).
  assert (Hn1 : Z.of_nat passes <= Z.max 0 (sgn32 T)) by (unfold passes; lia).
  assert (Hn2 : sgn32 T <= Z.of_nat passes) by (unfold passes; lia).
  assert (Hn3 : Z.of_nat passes < 2147483648) by (unfold passes; lia).
  destruct the_prologue as [s0 [H0 Hh0]].
  destruct (the_passes passes s0 Hh0 Hn1) as [s1 [H1 Hh1]].
  destruct (the_ending passes s1 Hh1 Hn2 Hn3) as [s2 [H2 [Hpc [Hmem Hev]]]].
  exists s2. split; [| split; [| split; assumption]].
  - replace (41 + 40 * passes)%nat with (21 + (40 * passes + 20))%nat by lia.
    eapply steps_app; [exact H0 |]. eapply steps_app; eassumption.
  - eapply past_the_last_line; [exact Hpc | reflexivity].
Qed.

(** The same, said with [PtxSubset.run_thread], the function the GPU check
    compares with the device, and for any kernel with this body. *)
Theorem one_thread_run : forall k fuel,
  wf_kernel k = true -> k_body k = k_body exact_pv -> (41 + 40 * passes < fuel)%nat ->
  exists s, run_thread k e m fuel = Finished s
    /\ mem s = mem_after passes /\ events s = stored passes ++ accesses passes.
Proof.
  intros k fuel Hwf Hb Hf. destruct one_thread as [s [Hs [Hx [Hm He]]]].
  exists s. split; [| split; assumption]. unfold run_thread. rewrite Hwf.
  replace fuel with (41 + 40 * passes + S (fuel - (42 + 40 * passes)))%nat by lia.
  rewrite (steps_then_run _ _ _ _ _ s)
    by (rewrite (steps_read_only_the_body k exact_pv _ _ _ Hb); exact Hs).
  cbn [run]. rewrite (step_reads_only_the_body k exact_pv _ _ Hb), Hx. reflexivity.
Qed.

(** Every load is inside [P]'s extent or [V]'s, and no load is a store. *)
Lemma same_load : forall a1 z1 a2 z2, Load a1 z1 = Load a2 z2 -> a1 = a2 /\ z1 = z2.
Proof. intros * H. inversion H. split; reflexivity. Qed.

Lemma accesses_are_loads_in_range : forall n x,
  loads_byte (accesses n) x ->
  aP g <= x < aP g + 4 * aNP g \/ aV g <= x < aV g + aNV g.
Proof.
  intros n x [a [z [Hin Hx]]]. induction n as [| n IH]; [destruct Hin |].
  cbn [accesses] in Hin. apply in_app_or in Hin. destruct Hin as [Hin | Hin].
  - unfold v_load in Hin. destruct (vi (Z.of_nat n) <? aNV g) eqn:E; [| destruct Hin].
    destruct Hin as [Hin | []]. apply same_load in Hin. destruct Hin as [<- <-]. apply Z.ltb_lt in E.
    pose proof (u32_range ((b * T + Z.of_nat n) * D + d)). unfold vi in *. lia.
  - apply in_app_or in Hin. destruct Hin as [Hin | Hin]; [| auto].
    unfold p_load in Hin. destruct (pi (Z.of_nat n) <? aNP g) eqn:E; [| destruct Hin].
    destruct Hin as [Hin | []]. apply same_load in Hin. destruct Hin as [<- <-]. apply Z.ltb_lt in E.
    pose proof (u32_range ((b * Q + q) * T + Z.of_nat n)). unfold pi in *. lia.
Qed.

Lemma accesses_never_store : forall n x, ~ stores_byte (accesses n) x.
Proof.
  intros n x [a [z [v [Hin _]]]]. induction n as [| n IH]; [destruct Hin |].
  cbn [accesses] in Hin. apply in_app_or in Hin. destruct Hin as [Hin | Hin].
  - unfold v_load in Hin. destruct (_ <? _); [| destruct Hin]. destruct Hin as [Hin | []]. discriminate.
  - apply in_app_or in Hin. destruct Hin as [Hin | Hin]; [| auto].
    unfold p_load in Hin. destruct (_ <? _); [| destruct Hin]. destruct Hin as [Hin | []]. discriminate.
Qed.

End OneThread.

Print Assumptions one_thread.
Print Assumptions one_thread_run.
