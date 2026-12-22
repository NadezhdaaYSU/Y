(** * Running a [PtxSubset] kernel line by line, inside a proof

    [PtxSubset.v] says what one instruction does.  This file is what a proof
    about a whole kernel body needs on top of it:

    - [steps]: [n] steps that all go on, with no exit and no fault among
      them; how such runs join, split, and end up in [PtxSubset.run].
    - [steps_read_only_the_body]: once a thread has its parameter values, the
      header of a kernel (version, target, comments, declarations) changes
      nothing it does.  So a theorem about one body holds for every kernel
      with that body whose parameters get the same values; which value a
      parameter gets is up to the launch, and depends on the header.
    - What a store leaves in memory, and that loading it back gives the value.
    - One lemma per instruction form, one per kind of line, and the tactics
      [run_line], [run_guarded] and [skip_guarded] that apply them.  A proof
      about a kernel uses one lemma per line, so what Coq has to recheck at
      each line stays small however long the kernel is.  (A first
      version unfolded the semantics instead, and Coq did not finish checking
      it.)

    Nothing here names a kernel, and nothing here is assumed.

    Used by: [PtxThreads.v], [ExactPvPtxThread.v].
    Gates:  tests/proofs_are_checked.rs *)

From Stdlib Require Import ZArith List String Bool Lia.
Require Import PtxSubset.
Import ListNotations.
Local Open Scope Z_scope.

(* ------------------------------------------------------------------ *)
(** ** Counting steps                                                  *)
(* ------------------------------------------------------------------ *)

(** [n] steps that all go on: no exit and no fault among them. *)
Fixpoint steps (n : nat) (k : kernel) (e : env) (s : state) : option state :=
  match n with
  | O => Some s
  | S f => match step k e s with Next s' => steps f k e s' | _ => None end
  end.

Lemma steps_app : forall a b k e s s1 s2,
  steps a k e s = Some s1 -> steps b k e s1 = Some s2 ->
  steps (a + b) k e s = Some s2.
Proof.
  induction a; intros b k e s s1 s2 H1 H2; simpl in *.
  - injection H1 as <-. exact H2.
  - destruct (step k e s); try discriminate. eapply IHa; eassumption.
Qed.

Lemma steps_split : forall a b k e s s2,
  steps (a + b) k e s = Some s2 ->
  exists s1, steps a k e s = Some s1 /\ steps b k e s1 = Some s2.
Proof.
  induction a; intros b k e s s2 H; simpl in *.
  - exists s. split; [reflexivity | exact H].
  - destruct (step k e s); try discriminate. apply IHa. exact H.
Qed.

Lemma steps_then_run : forall n f k e s s',
  steps n k e s = Some s' -> run (n + f) k e s = run f k e s'.
Proof.
  induction n; intros f k e s s' H; simpl in *.
  - injection H as <-. reflexivity.
  - destruct (step k e s); try discriminate. apply IHn. exact H.
Qed.

(** What an instruction means depends on the kernel only through its body:
    the header (version, target, notes, declarations) changes nothing. *)
Lemma step_reads_only_the_body : forall k1 k2 e s,
  k_body k1 = k_body k2 -> step k1 e s = step k2 e s.
Proof.
  intros k1 k2 e s H. unfold step. rewrite H.
  destruct (nth_error (k_body k2) (pc s)) as [[g o | l | c] |]; try reflexivity.
  destruct (guard_val s g) as [[|] |]; try reflexivity.
  destruct o; simpl; try reflexivity. rewrite H. reflexivity.
Qed.

Lemma steps_read_only_the_body : forall k1 k2 e n s,
  k_body k1 = k_body k2 -> steps n k1 e s = steps n k2 e s.
Proof.
  intros k1 k2 e n s H. revert s. induction n; intro s; simpl; [reflexivity |].
  rewrite (step_reads_only_the_body k1 k2 e s H).
  destruct (step k2 e s); auto.
Qed.

(* ------------------------------------------------------------------ *)
(** ** Memory                                                          *)
(* ------------------------------------------------------------------ *)

Lemma load_bytes_agree : forall n m1 m2 a,
  (forall x, a <= x < a + Z.of_nat n -> m1 x = m2 x) ->
  load_bytes m1 a n = load_bytes m2 a n.
Proof.
  induction n; intros m1 m2 a H; [reflexivity |].
  cbn [load_bytes]. rewrite (H a) by lia.
  rewrite (IHn m1 m2 (a + 1)); [reflexivity |].
  intros x Hx. apply H. lia.
Qed.

(** A store changes nothing outside its own bytes. *)
Lemma store_bytes_outside : forall n m a v x,
  ~ (a <= x < a + Z.of_nat n) -> store_bytes m a n v x = m x.
Proof.
  induction n; intros m a v x H; [reflexivity |].
  cbn [store_bytes]. rewrite IHn by lia.
  destruct (Z.eqb_spec x a) as [-> | _]; [lia | reflexivity].
Qed.

(** ... and what it leaves at an address depends on the memory before it
    only at that address. *)
Lemma store_bytes_local : forall n m1 m2 a v x,
  m1 x = m2 x -> store_bytes m1 a n v x = store_bytes m2 a n v x.
Proof.
  induction n; intros m1 m2 a v x H; [exact H |].
  cbn [store_bytes]. apply IHn. destruct (x =? a); [reflexivity | exact H].
Qed.

(** Loading back what was stored gives the value, cut to its bytes. *)
Lemma load_what_was_stored : forall n m a v,
  load_bytes (store_bytes m a n v) a n = Some (v mod 256 ^ Z.of_nat n).
Proof.
  induction n; intros m a v; [cbn; rewrite Z.mod_1_r; reflexivity |].
  cbn [load_bytes store_bytes].
  rewrite store_bytes_outside by lia. rewrite Z.eqb_refl. rewrite IHn.
  f_equal. rewrite Nat2Z.inj_succ, Z.pow_succ_r by lia.
  rewrite Z.rem_mul_r by lia. reflexivity.
Qed.

(* ------------------------------------------------------------------ *)
(** ** One lemma per instruction                                       *)
(* ------------------------------------------------------------------ *)

(** The state after [st.global.u64]. *)
Definition after_store (s : state) (ad x : Z) : state :=
  mk_state (S (pc s)) (r32 s) (r64 s) (prd s)
    (store_bytes (mem s) ad 8 x) (Store ad 8 x :: events s).

(** Each says what an instruction does to a state whose operands are known.
    A proof about a kernel applies one per line, so what Coq rechecks at each
    line is small however long the kernel is. *)
Section Instructions.
Variable k : kernel.
Variable e : env.

Lemma ex_ld_param_u64 : forall s d p v, e_param e p = Some v -> 0 <= v < two64 ->
  exec k e s (LdParamU64 d p) = Next (w64 s d v).
Proof.
  intros s d p v H [H0 H1]. cbn [exec]. rewrite H. unfold in_range.
  apply Z.leb_le in H0. apply Z.ltb_lt in H1. rewrite H0, H1. reflexivity.
Qed.
Lemma ex_ld_param_u32 : forall s d p v, e_param e p = Some v -> 0 <= v < two32 ->
  exec k e s (LdParamU32 d p) = Next (w32 s d v).
Proof.
  intros s d p v H [H0 H1]. cbn [exec]. rewrite H. unfold in_range.
  apply Z.leb_le in H0. apply Z.ltb_lt in H1. rewrite H0, H1. reflexivity.
Qed.
Lemma ex_mov_u32 : forall s d a x, val32 e s a = Some x ->
  exec k e s (MovU32 d a) = Next (w32 s d x).
Proof. intros. cbn [exec]. rewrite H. reflexivity. Qed.
Lemma ex_mov_u64 : forall s d r x, r64 s r = Some x ->
  exec k e s (MovU64 d r) = Next (w64 s d x).
Proof. intros. cbn [exec]. rewrite H. reflexivity. Qed.
Lemma ex_add32 : forall s t d a b x y, val32 e s a = Some x -> val32 e s b = Some y ->
  exec k e s (Add32 t d a b) = Next (w32 s d (u32 (x + y))).
Proof. intros. cbn [exec]. rewrite H, H0. reflexivity. Qed.
Lemma ex_mul32 : forall s t d a b x y, val32 e s a = Some x -> val32 e s b = Some y ->
  exec k e s (MulLo32 t d a b) = Next (w32 s d (u32 (x * y))).
Proof. intros. cbn [exec]. rewrite H, H0. reflexivity. Qed.
Lemma ex_add64 : forall s t d a b x y, r64 s a = Some x -> r64 s b = Some y ->
  exec k e s (Add64 t d a b) = Next (w64 s d (u64 (x + y))).
Proof. intros. cbn [exec]. rewrite H, H0. reflexivity. Qed.
Lemma ex_mul64 : forall s t d a b x y, r64 s a = Some x -> r64 s b = Some y ->
  exec k e s (MulLo64 t d a b) = Next (w64 s d (u64 (x * y))).
Proof. intros. cbn [exec]. rewrite H, H0. reflexivity. Qed.
Lemma ex_shl64 : forall s d a c x, r64 s a = Some x -> (c <? 64) = true ->
  exec k e s (ShlB64 d a (Imm32 c)) = Next (w64 s d (u64 (x * 2 ^ c))).
Proof. intros. cbn [exec val32]. rewrite H, H0. reflexivity. Qed.
Lemma ex_cvt_s64 : forall s d r x, r32 s r = Some x ->
  exec k e s (CvtS64S32 d r) = Next (w64 s d (u64 (sgn32 x))).
Proof. intros. cbn [exec]. rewrite H. reflexivity. Qed.
Lemma ex_cvt_u64 : forall s d r x, r32 s r = Some x ->
  exec k e s (CvtU64U32 d r) = Next (w64 s d x).
Proof. intros. cbn [exec]. rewrite H. reflexivity. Qed.
Lemma ex_setp : forall s c t p a b x y, val32 e s a = Some x -> val32 e s b = Some y ->
  exec k e s (Setp32 c t p a b) = Next (wp s p (setp_val c t x y)).
Proof. intros. cbn [exec]. rewrite H, H0. reflexivity. Qed.
Lemma ex_and : forall s d a b x y, prd s a = Some x -> prd s b = Some y ->
  exec k e s (AndPred d a b) = Next (wp s d (x && y)).
Proof. intros. cbn [exec]. rewrite H, H0. reflexivity. Qed.
Lemma ex_ld_u32 : forall s d a ad v, r64 s a = Some ad -> load_at s ad 4 = Some v ->
  exec k e s (LdGlobalU32 d a) = Next (w32 (with_event s (Load ad 4)) d v).
Proof. intros. cbn [exec]. rewrite H, H0. reflexivity. Qed.
Lemma ex_ld_s8 : forall s d a ad v, r64 s a = Some ad -> load_at s ad 1 = Some v ->
  exec k e s (LdGlobalS8 d a) = Next (w32 (with_event s (Load ad 1)) d (sext8 v)).
Proof. intros. cbn [exec]. rewrite H, H0. reflexivity. Qed.
Lemma ex_st_u64 : forall s a v ad x w, r64 s a = Some ad -> r64 s v = Some x ->
  load_at s ad 8 = Some w ->
  exec k e s (StGlobalU64 a v) = Next (after_store s ad x).
Proof. intros. cbn [exec]. rewrite H, H0, H1. reflexivity. Qed.
Lemma ex_bra : forall s l i, label_at l (k_body k) 0 = Some i ->
  exec k e s (Bra l) = Next (jump s i).
Proof. intros. cbn [exec]. rewrite H. reflexivity. Qed.

(** A line that runs, a line switched off by its guard, and a label or a
    comment. *)
Lemma line_runs : forall n s i g o s' r,
  pc s = i -> nth_error (k_body k) i = Some (Ins g o) ->
  guard_val s g = Some true -> exec k e s o = Next s' ->
  steps n k e s' = r -> steps (S n) k e s = r.
Proof.
  intros n s i g o s' r Hp Hl Hg Hx H. cbn [steps]. unfold step.
  rewrite Hp, Hl, Hg, Hx. exact H.
Qed.
Lemma line_is_off : forall n s i g o r,
  pc s = i -> nth_error (k_body k) i = Some (Ins g o) ->
  guard_val s g = Some false ->
  steps n k e (bump s) = r -> steps (S n) k e s = r.
Proof.
  intros n s i g o r Hp Hl Hg H. cbn [steps]. unfold step.
  rewrite Hp, Hl, Hg. exact H.
Qed.
Lemma line_is_a_label : forall n s i l r,
  pc s = i -> nth_error (k_body k) i = Some (Label l) ->
  steps n k e (bump s) = r -> steps (S n) k e s = r.
Proof. intros n s i l r Hp Hl H. cbn [steps]. unfold step. rewrite Hp, Hl. exact H. Qed.
Lemma line_is_a_note : forall n s i c r,
  pc s = i -> nth_error (k_body k) i = Some (Note c) ->
  steps n k e (bump s) = r -> steps (S n) k e s = r.
Proof. intros n s i l r Hp Hl H. cbn [steps]. unfold step. rewrite Hp, Hl. exact H. Qed.
Lemma past_the_last_line : forall s i,
  pc s = i -> nth_error (k_body k) i = None -> step k e s = Exit s.
Proof. intros s i Hp Hl. unfold step. rewrite Hp, Hl. reflexivity. Qed.
End Instructions.

(** Guards. *)
Lemma g_always : forall s, guard_val s Always = Some true.
Proof. reflexivity. Qed.
Lemma g_if : forall s p x c, prd s p = Some x -> x = c -> guard_val s (GIf p) = Some c.
Proof. intros. subst. exact H. Qed.
Lemma g_ifnot : forall s p x c, prd s p = Some x -> negb x = c -> guard_val s (GIfNot p) = Some c.
Proof. intros. cbn [guard_val]. rewrite H. cbn. congruence. Qed.

(** Reading a register back: the write itself, or one step past a write to
    another register. *)
Lemma hit32 : forall s d v, r32 (w32 s d v) d = Some v.
Proof. intros. cbn. unfold upd. rewrite Nat.eqb_refl. reflexivity. Qed.
Lemma hit64 : forall s d v, r64 (w64 s d v) d = Some v.
Proof. intros. cbn. unfold upd. rewrite Nat.eqb_refl. reflexivity. Qed.
Lemma hitp : forall s d v, prd (wp s d v) d = Some v.
Proof. intros. cbn. unfold upd. rewrite Nat.eqb_refl. reflexivity. Qed.
Lemma past32 : forall s d v n x, Nat.eqb n d = false -> r32 s n = x -> r32 (w32 s d v) n = x.
Proof. intros. cbn. unfold upd. rewrite H. exact H0. Qed.
Lemma past64 : forall s d v n x, Nat.eqb n d = false -> r64 s n = x -> r64 (w64 s d v) n = x.
Proof. intros. cbn. unfold upd. rewrite H. exact H0. Qed.
Lemma pastp : forall s d v n x, Nat.eqb n d = false -> prd s n = x -> prd (wp s d v) n = x.
Proof. intros. cbn. unfold upd. rewrite H. exact H0. Qed.
Lemma reg32 : forall e s n x, r32 s n = Some x -> val32 e s (Reg32 n) = Some x.
Proof. intros. exact H. Qed.
Lemma imm32 : forall e s c, val32 e s (Imm32 c) = Some c.
Proof. reflexivity. Qed.
Lemma sreg32 : forall e s x, val32 e s (Sreg x) = Some (sreg_val (e_thread e) x).
Proof. reflexivity. Qed.

(** Past a write to another kind of register, a jump, a comment, an event.
    These are lemmas, not conversions: asking Coq whether two long states are
    the same makes it compare them write by write, over and over. *)
Lemma r64_past_w32 : forall s d v n x, r64 s n = x -> r64 (w32 s d v) n = x.
Proof. intros. exact H. Qed.
Lemma prd_past_w32 : forall s d v n x, prd s n = x -> prd (w32 s d v) n = x.
Proof. intros. exact H. Qed.
Lemma r32_past_w64 : forall s d v n x, r32 s n = x -> r32 (w64 s d v) n = x.
Proof. intros. exact H. Qed.
Lemma prd_past_w64 : forall s d v n x, prd s n = x -> prd (w64 s d v) n = x.
Proof. intros. exact H. Qed.
Lemma r32_past_wp : forall s d v n x, r32 s n = x -> r32 (wp s d v) n = x.
Proof. intros. exact H. Qed.
Lemma r64_past_wp : forall s d v n x, r64 s n = x -> r64 (wp s d v) n = x.
Proof. intros. exact H. Qed.
Lemma r32_past_bump : forall s n x, r32 s n = x -> r32 (bump s) n = x.
Proof. intros. exact H. Qed.
Lemma r64_past_bump : forall s n x, r64 s n = x -> r64 (bump s) n = x.
Proof. intros. exact H. Qed.
Lemma prd_past_bump : forall s n x, prd s n = x -> prd (bump s) n = x.
Proof. intros. exact H. Qed.
Lemma r32_past_jump : forall s i n x, r32 s n = x -> r32 (jump s i) n = x.
Proof. intros. exact H. Qed.
Lemma r64_past_jump : forall s i n x, r64 s n = x -> r64 (jump s i) n = x.
Proof. intros. exact H. Qed.
Lemma prd_past_jump : forall s i n x, prd s n = x -> prd (jump s i) n = x.
Proof. intros. exact H. Qed.
Lemma r32_past_ev : forall s ev n x, r32 s n = x -> r32 (with_event s ev) n = x.
Proof. intros. exact H. Qed.
Lemma r64_past_ev : forall s ev n x, r64 s n = x -> r64 (with_event s ev) n = x.
Proof. intros. exact H. Qed.
Lemma prd_past_ev : forall s ev n x, prd s n = x -> prd (with_event s ev) n = x.
Proof. intros. exact H. Qed.
Lemma mem_past_w32 : forall s d v x, mem s = x -> mem (w32 s d v) = x.
Proof. intros. exact H. Qed.
Lemma mem_past_w64 : forall s d v x, mem s = x -> mem (w64 s d v) = x.
Proof. intros. exact H. Qed.
Lemma mem_past_wp : forall s d v x, mem s = x -> mem (wp s d v) = x.
Proof. intros. exact H. Qed.
Lemma mem_past_bump : forall s x, mem s = x -> mem (bump s) = x.
Proof. intros. exact H. Qed.
Lemma mem_past_jump : forall s i x, mem s = x -> mem (jump s i) = x.
Proof. intros. exact H. Qed.
Lemma mem_past_ev : forall s ev x, mem s = x -> mem (with_event s ev) = x.
Proof. intros. exact H. Qed.
Lemma events_past_w32 : forall s d v x, events s = x -> events (w32 s d v) = x.
Proof. intros. exact H. Qed.
Lemma events_past_w64 : forall s d v x, events s = x -> events (w64 s d v) = x.
Proof. intros. exact H. Qed.
Lemma events_past_wp : forall s d v x, events s = x -> events (wp s d v) = x.
Proof. intros. exact H. Qed.
Lemma events_past_bump : forall s x, events s = x -> events (bump s) = x.
Proof. intros. exact H. Qed.
Lemma events_past_jump : forall s i x, events s = x -> events (jump s i) = x.
Proof. intros. exact H. Qed.
Lemma events_past_ev : forall s ev x, events s = x -> events (with_event s ev) = ev :: x.
Proof. intros. subst. reflexivity. Qed.

(** A store of 8 bytes. *)
Lemma r32_past_store : forall s ad v n x, r32 s n = x -> r32 (after_store s ad v) n = x.
Proof. intros. exact H. Qed.
Lemma r64_past_store : forall s ad v n x, r64 s n = x -> r64 (after_store s ad v) n = x.
Proof. intros. exact H. Qed.
Lemma prd_past_store : forall s ad v n x, prd s n = x -> prd (after_store s ad v) n = x.
Proof. intros. exact H. Qed.
Lemma mem_past_store : forall s ad v mm, mem s = mm ->
  mem (after_store s ad v) = store_bytes mm ad 8 v.
Proof. intros. subst. reflexivity. Qed.
Lemma events_past_store : forall s ad v x, events s = x ->
  events (after_store s ad v) = Store ad 8 v :: x.
Proof. intros. subst. reflexivity. Qed.
Lemma pc_past_store : forall s ad v i, pc s = i -> pc (after_store s ad v) = S i.
Proof. intros. subst. reflexivity. Qed.

(** A load looks at the state only through its memory. *)
Lemma load_over : forall s mm a n r,
  mem s = mm -> load_at (init mm) a n = r -> load_at s a n = r.
Proof. intros. subst. reflexivity. Qed.

(** *** Tactics: look a register up, find the program counter, run a line.  *)

Ltac look_up :=
  lazymatch goal with
  | |- r32 (w32 _ ?d _) ?d = _ => apply hit32
  | |- r32 (w32 _ _ _) _ = _ => apply past32; [reflexivity | look_up]
  | |- r64 (w64 _ ?d _) ?d = _ => apply hit64
  | |- r64 (w64 _ _ _) _ = _ => apply past64; [reflexivity | look_up]
  | |- prd (wp _ ?d _) ?d = _ => apply hitp
  | |- prd (wp _ _ _) _ = _ => apply pastp; [reflexivity | look_up]
  | |- r64 (w32 _ _ _) _ = _ => apply r64_past_w32; look_up
  | |- prd (w32 _ _ _) _ = _ => apply prd_past_w32; look_up
  | |- r32 (w64 _ _ _) _ = _ => apply r32_past_w64; look_up
  | |- prd (w64 _ _ _) _ = _ => apply prd_past_w64; look_up
  | |- r32 (wp _ _ _) _ = _ => apply r32_past_wp; look_up
  | |- r64 (wp _ _ _) _ = _ => apply r64_past_wp; look_up
  | |- r32 (bump _) _ = _ => apply r32_past_bump; look_up
  | |- r64 (bump _) _ = _ => apply r64_past_bump; look_up
  | |- prd (bump _) _ = _ => apply prd_past_bump; look_up
  | |- r32 (jump _ _) _ = _ => apply r32_past_jump; look_up
  | |- r64 (jump _ _) _ = _ => apply r64_past_jump; look_up
  | |- prd (jump _ _) _ = _ => apply prd_past_jump; look_up
  | |- r32 (with_event _ _) _ = _ => apply r32_past_ev; look_up
  | |- r64 (with_event _ _) _ = _ => apply r64_past_ev; look_up
  | |- prd (with_event _ _) _ = _ => apply prd_past_ev; look_up
  | |- mem (w32 _ _ _) = _ => apply mem_past_w32; look_up
  | |- mem (w64 _ _ _) = _ => apply mem_past_w64; look_up
  | |- mem (wp _ _ _) = _ => apply mem_past_wp; look_up
  | |- mem (bump _) = _ => apply mem_past_bump; look_up
  | |- mem (jump _ _) = _ => apply mem_past_jump; look_up
  | |- mem (with_event _ _) = _ => apply mem_past_ev; look_up
  | |- events (w32 _ _ _) = _ => apply events_past_w32; look_up
  | |- events (w64 _ _ _) = _ => apply events_past_w64; look_up
  | |- events (wp _ _ _) = _ => apply events_past_wp; look_up
  | |- events (bump _) = _ => apply events_past_bump; look_up
  | |- events (jump _ _) = _ => apply events_past_jump; look_up
  | |- events (with_event _ _) = _ => apply events_past_ev; look_up
  | |- r32 (after_store _ _ _) _ = _ => apply r32_past_store; look_up
  | |- r64 (after_store _ _ _) _ = _ => apply r64_past_store; look_up
  | |- prd (after_store _ _ _) _ = _ => apply prd_past_store; look_up
  | |- mem (after_store _ _ _) = _ => apply mem_past_store; look_up
  | |- events (after_store _ _ _) = _ => apply events_past_store; look_up
  | |- val32 _ _ (Reg32 _) = _ => apply reg32; look_up
  | |- val32 _ _ (Imm32 _) = _ => apply imm32
  | |- val32 _ _ (Sreg _) = _ => apply sreg32
  | H : r32 ?s ?n = _ |- r32 ?s ?n = _ => exact H
  | H : r64 ?s ?n = _ |- r64 ?s ?n = _ => exact H
  | H : prd ?s ?n = _ |- prd ?s ?n = _ => exact H
  | H : mem ?s = _ |- mem ?s = _ => exact H
  | H : events ?s = _ |- events ?s = _ => exact H
  | |- mem (init _) = _ => reflexivity
  | |- events (init _) = _ => reflexivity
  end.

Lemma pc_w32 : forall s d v i, pc s = i -> pc (w32 s d v) = S i.
Proof. intros. subst. reflexivity. Qed.
Lemma pc_w64 : forall s d v i, pc s = i -> pc (w64 s d v) = S i.
Proof. intros. subst. reflexivity. Qed.
Lemma pc_wp : forall s d v i, pc s = i -> pc (wp s d v) = S i.
Proof. intros. subst. reflexivity. Qed.
Lemma pc_bump : forall s i, pc s = i -> pc (bump s) = S i.
Proof. intros. subst. reflexivity. Qed.
Lemma pc_jump : forall s i, pc (jump s i) = i.
Proof. reflexivity. Qed.
Lemma pc_with_event : forall s ev i, pc s = i -> pc (with_event s ev) = i.
Proof. intros. subst. reflexivity. Qed.

Ltac find_pc :=
  lazymatch goal with
  | |- pc (w32 _ _ _) = _ => apply pc_w32; find_pc
  | |- pc (w64 _ _ _) = _ => apply pc_w64; find_pc
  | |- pc (wp _ _ _) = _ => apply pc_wp; find_pc
  | |- pc (bump _) = _ => apply pc_bump; find_pc
  | |- pc (jump _ _) = _ => apply pc_jump
  | |- pc (with_event _ _) = _ => apply pc_with_event; find_pc
  | |- pc (after_store _ _ _) = _ => apply pc_past_store; find_pc
  | |- pc (init _) = _ => reflexivity
  | H : pc ?s = _ |- pc ?s = _ => exact H
  end.

(** Run the instruction in front, by its lemma.  A load or a store leaves
    its memory fact as a goal; [ld.param] leaves the parameter's. *)
Ltac run_op :=
  lazymatch goal with
  | |- exec _ _ _ (LdParamU64 _ _) = _ => eapply ex_ld_param_u64
  | |- exec _ _ _ (LdParamU32 _ _) = _ => eapply ex_ld_param_u32
  | |- exec _ _ _ (MovU32 _ _) = _ => eapply ex_mov_u32; look_up
  | |- exec _ _ _ (MovU64 _ _) = _ => eapply ex_mov_u64; look_up
  | |- exec _ _ _ (Add32 _ _ _ _) = _ => eapply ex_add32; look_up
  | |- exec _ _ _ (MulLo32 _ _ _ _) = _ => eapply ex_mul32; look_up
  | |- exec _ _ _ (Add64 _ _ _ _) = _ => eapply ex_add64; look_up
  | |- exec _ _ _ (MulLo64 _ _ _ _) = _ => eapply ex_mul64; look_up
  | |- exec _ _ _ (ShlB64 _ _ (Imm32 _)) = _ => eapply ex_shl64; [look_up | reflexivity]
  | |- exec _ _ _ (CvtS64S32 _ _) = _ => eapply ex_cvt_s64; look_up
  | |- exec _ _ _ (CvtU64U32 _ _) = _ => eapply ex_cvt_u64; look_up
  | |- exec _ _ _ (Setp32 _ _ _ _ _) = _ => eapply ex_setp; look_up
  | |- exec _ _ _ (AndPred _ _ _) = _ => eapply ex_and; look_up
  | |- exec _ _ _ (LdGlobalU32 _ _) = _ => eapply ex_ld_u32; [look_up |]
  | |- exec _ _ _ (LdGlobalS8 _ _) = _ => eapply ex_ld_s8; [look_up |]
  | |- exec _ _ _ (StGlobalU64 _ _) = _ => eapply ex_st_u64; [look_up | look_up |]
  | |- exec _ _ _ (Bra _) = _ => eapply ex_bra; reflexivity
  end.

(** Open the next line: find the program counter and pick the line's lemma.
    [run_line] runs a line with no guard, a label or a comment.  A guarded
    line is run by [run_guarded H] or passed over by [skip_guarded H], where
    [H] says what its predicate is; nothing is searched for, because a
    failed search makes Coq unfold the arithmetic. *)
Ltac open_line tac :=
  lazymatch goal with
  | |- steps (S _) ?k _ ?s = _ =>
      let i := fresh "i" in let Hi := fresh "Hi" in
      evar (i : nat); assert (Hi : pc s = i) by (subst i; find_pc);
      let i' := eval cbv delta [i] in i in
      let l := eval cbv [nth_error k_body] in (nth_error (k_body k) i') in
      let l := eval hnf in l in
      subst i; tac Hi l; try clear Hi
  end.
Ltac run_line :=
  open_line ltac:(fun Hi l =>
    lazymatch l with
    | Some (Label _) => eapply line_is_a_label; [exact Hi | reflexivity |]
    | Some (Note _) => eapply line_is_a_note; [exact Hi | reflexivity |]
    | Some (Ins Always _) =>
        eapply line_runs; [exact Hi | reflexivity | apply g_always | run_op |]
    end).
Ltac run_guarded H :=
  open_line ltac:(fun Hi l =>
    lazymatch l with
    | Some (Ins (GIf _) _) =>
        eapply line_runs; [exact Hi | reflexivity | eapply g_if; [look_up | exact H] | run_op |]
    | Some (Ins (GIfNot _) _) =>
        eapply line_runs; [exact Hi | reflexivity | eapply g_ifnot; [look_up | exact H] | run_op |]
    end).
Ltac skip_guarded H :=
  open_line ltac:(fun Hi l =>
    lazymatch l with
    | Some (Ins (GIf _) _) =>
        eapply line_is_off; [exact Hi | reflexivity | eapply g_if; [look_up | exact H] |]
    | Some (Ins (GIfNot _) _) =>
        eapply line_is_off; [exact Hi | reflexivity | eapply g_ifnot; [look_up | exact H] |]
    end).

Print Assumptions steps_then_run.
Print Assumptions steps_read_only_the_body.
Print Assumptions load_what_was_stored.
