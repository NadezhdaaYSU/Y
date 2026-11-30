(** * Exact training: every valid execution of a step program, the same result.

    A training step of `python/y_lang/exact/` (`lora.SFT.run_chunks`: the
    forward pass, the loss, the backward pass, Adam) is a long chain of
    tensor operations. Few of them can depend on the device: the places where
    the code combines many values, which kernels and devices do in their own
    order. This file states the step as a PROGRAM in a small instruction
    language whose only order-dependent instructions are those places, and
    proves that every valid execution of a well-formed program gives the same
    values in every slot.

    ** The instructions.

    A slot holds a tensor, flattened: element [i] is a float ([VR]) or an
    integer ([VZ]). Instruction [pc] writes slot [base + pc], once.

    - [Elem f args]: element [i] is [elem f] of the elements [args i] names
      (a slot and an index each). Every elementwise operation of the code is
      one: casts, the quantizers' rounding, the products' epilogue, RoPE,
      SiLU, the norms' finish, the residual adds, the softmax's p / l, Adam's
      arithmetic; and every layout operation (slice, cat, transpose, reshape,
      broadcast) with an [f] that returns its argument.
    - [Clamp s lo hi], [Digit s j], [UDigit s d j]: the quantizers' clamp,
      digit [j] of the 12-bit split (`train_lm.digits`, [TA.digit]), digit [j]
      of a nonnegative weight in base 2^d (the p.V split). Integer functions
      whose results are bounded: |clamp| <= max(|lo|, |hi|), |digit| <= 64,
      0 <= udigit < 2^d.
    - [Dot a b K pairs]: element [o] is sum a[i] * b[j] over [pairs o], at most
      [K] pairs (every product of the code, a digit block of it).
    - [IMax s grp]: the maximum of integers over [grp o] (`exponent`'s maximum
      of |x|'s bits, one per quantizer slice).
    - [ISum s grp]: an int64 sum over [grp o] (`exact_sum`, the norms' sums,
      the softmax's l).
    - [Shift s row grp]: t_i = [fshift] m x_i with m the float maximum over
      the group [grp (row i)] (`softmax_ints`: round(m - logit), clamped).
    - [Sqrt s]: `isqrt`: a float estimate of sqrt n corrected twice (Adam's
      and the norm backward's `det_sqrt`).

    ** Machines.

    A [machine] says how each order-dependent element is computed, separately
    at every instruction and element: [m_dot] a product's sum, [m_imax] and
    [m_fmax] a maximum, [m_isum] an int64 sum, [m_sqrt] the square root's
    float estimate. A device, a kernel (Y's int8 GEMM, cuBLASLt, `qmm`,
    float64 BLAS on a CPU, float32 or int8 `bmm`), a tiling, a split or a
    thread count each give a machine.

    A machine is VALID ([valid_sites], [dots_ok]) when: a product's sum is
    exact on every input within that instruction's bound (computed from the
    program: K times its operands' bounds); a maximum returns a maximal
    element (by value, or for floats by [ival], the IEEE order with -0 = +0);
    an int64 sum is the wrapped sum ([any_int64_schedule_is_the_wrapped_sum]:
    true of every association and order); the square root's estimate is
    within 2 of floor(sqrt n) ([ExactSqrtEstimate.v]: within 1 for a sqrt
    within 8 ulps).

    ** The theorem.

    [every_valid_execution_runs_the_same_program]: for a WELL-FORMED program
    (every product's operands come from a bounded instruction or a bounded
    input, every pair list within its K), any two valid machines give the
    same value in every slot, from the same inputs. The bounds need no
    knowledge of the data: a quantizer clamps, so a product's bound follows
    from the shapes alone.

    ** The trust boundary.

    [elem] and [fshift] are Section variables: the theorem holds whatever
    functions they are, PROVIDED each is the same function on every device,
    the assumption the decode-step theorem states (`ExactDecodeStep.v`),
    about IEEE 754 hardware and the compilers. One hypothesis constrains them:
    [fshift_ival], the shift after a float maximum reads the maximum only
    through its IEEE value (so a max that returned -0 where another returned
    +0 changes nothing; round(m - z) then clamped to an integer does this).

    ** Satisfiable, and refuted where it should be.

    [the_reference_machine_is_valid]: a machine meeting every condition, for
    every well-formed program. [past_its_bound_a_product_can_disagree],
    [a_shift_reading_the_sign_of_zero_can_disagree] and
    [an_estimate_three_off_can_disagree]: without the bound, without
    [fshift_ival], or with a cruder estimate, two machines disagree.

    ** What is NOT here.

    That the program of a LoRA step IS the code's step: this file proves the
    agreement for every well-formed program; the step's program, its
    well-formedness at Qwen2.5 shapes, and its check against the code bit for
    bit are separate.

    Checked with Rocq 9.1:  coqc -Q . "" ExactTrainStep.v  *)

From Stdlib Require Import ZArith Arith Lia List Bool Permutation.
Require ExactReduce ExactTrainArith ExactDetSqrt.
Import ListNotations.
Open Scope Z_scope.

Module ER := ExactReduce.
Module TA := ExactTrainArith.
Module DS := ExactDetSqrt.

(* ------------------------------------------------------------------ *)
(** ** int64 sums: any schedule gives the wrapped sum                  *)
(* ------------------------------------------------------------------ *)

(** A value held in int64: two's complement, modulo 2^64. *)
Definition wrap64 (z : Z) : Z := (z + 2 ^ 63) mod 2 ^ 64 - 2 ^ 63.

Lemma wrap64_add : forall a b, wrap64 (wrap64 a + wrap64 b) = wrap64 (a + b).
Proof.
  intros a b. unfold wrap64.
  f_equal.
  replace ((a + 2 ^ 63) mod 2 ^ 64 - 2 ^ 63 + ((b + 2 ^ 63) mod 2 ^ 64 - 2 ^ 63) + 2 ^ 63)
    with ((a + 2 ^ 63) mod 2 ^ 64 + ((b + 2 ^ 63) mod 2 ^ 64 - 2 ^ 63)) by ring.
  rewrite Zplus_mod_idemp_l.
  replace (a + 2 ^ 63 + ((b + 2 ^ 63) mod 2 ^ 64 - 2 ^ 63))
    with ((b + 2 ^ 63) mod 2 ^ 64 + a) by ring.
  rewrite Zplus_mod_idemp_l. f_equal. ring.
Qed.

Lemma wrap64_wrap64 : forall a, wrap64 (wrap64 a) = wrap64 a.
Proof.
  intro a. pose proof (wrap64_add a 0) as H.
  replace (wrap64 0) with 0 in H by reflexivity. rewrite !Z.add_0_r in H. exact H.
Qed.

Lemma wrap64_small : forall z, - 2 ^ 63 <= z < 2 ^ 63 -> wrap64 z = z.
Proof.
  intros z Hz. unfold wrap64. rewrite Z.mod_small by lia. ring.
Qed.

(** The device's addition in int64. *)
Definition wadd (a b : Z) : Z := wrap64 (a + b).

Lemma teval_wrapped : forall terms t,
  ER.teval wadd (map wrap64 terms) t = wrap64 (ER.zsum (ER.picked terms t)).
Proof.
  intros terms t. induction t as [i| |l IHl r IHr].
  - cbn [ER.teval]. unfold ER.picked. cbn [ER.leaves map ER.zsum].
    rewrite Z.add_0_r.
    destruct (Nat.lt_ge_cases i (length terms)) as [Hi|Hi].
    + rewrite (nth_indep _ 0 (wrap64 0)) by (rewrite length_map; exact Hi).
      rewrite map_nth. reflexivity.
    + rewrite !nth_overflow by (try rewrite length_map; exact Hi). reflexivity.
  - reflexivity.
  - cbn [ER.teval]. rewrite IHl, IHr, ER.picked_node, ER.zsum_app.
    unfold wadd. apply wrap64_add.
Qed.

(** [ExactReduce]'s schedules: any association and any order of the terms. On
    an int64 device every one gives the wrapped sum, whatever the terms: the
    validity condition [v_isum] below holds for every int64 reduction. *)
Theorem any_int64_schedule_is_the_wrapped_sum : forall terms t,
  ER.covers t (length terms) ->
  ER.teval wadd (map wrap64 terms) t = wrap64 (ER.zsum terms).
Proof.
  intros terms t Hc. rewrite teval_wrapped. f_equal.
  apply ER.zsum_perm. apply ER.picked_covers. exact Hc.
Qed.

(** Within int64 the wrapped sum is the sum. *)
Theorem the_wrapped_sum_is_the_sum_within_int64 : forall terms,
  - 2 ^ 63 <= ER.zsum terms < 2 ^ 63 -> wrap64 (ER.zsum terms) = ER.zsum terms.
Proof. intros. apply wrap64_small. assumption. Qed.

(* ------------------------------------------------------------------ *)
(** ** The digits                                                      *)
(* ------------------------------------------------------------------ *)

(** Digit [j] of the 12-bit split: [TA.digit] after [j] carries. *)
Fixpoint tdigit (j : nat) (r : Z) : Z :=
  match j with
  | O => TA.digit r
  | S j' => tdigit j' (TA.carry r)
  end.

Lemma tdigit_range : forall j r, -64 <= tdigit j r <= 63.
Proof. induction j as [|j IH]; intro r; cbn [tdigit]; [apply TA.digit_range | apply IH]. Qed.

Lemma tdigit_is_the_split's : forall n j r, (j < n)%nat -> tdigit j r = nth j (TA.digits n r) 0.
Proof.
  induction n as [|n IH]; intros j r Hj; [lia|].
  destruct j as [|j]; cbn [tdigit TA.digits nth]; [reflexivity|].
  apply IH. lia.
Qed.

(** Digit [j] of a weight in base 2^d: `(w >> (d j)) & (2^d - 1)`. *)
Definition udigit (d : Z) (j : nat) (w : Z) : Z := Z.shiftr w (d * Z.of_nat j) mod 2 ^ d.

Lemma udigit_range : forall d j w, 0 < d -> 0 <= udigit d j w <= 2 ^ d - 1.
Proof.
  intros d j w Hd. unfold udigit.
  pose proof (Z.mod_pos_bound (Z.shiftr w (d * Z.of_nat j)) (2 ^ d)) as H.
  assert (0 < 2 ^ d) by (apply Z.pow_pos_nonneg; lia). lia.
Qed.

Definition clampz (lo hi x : Z) : Z := Z.max lo (Z.min hi x).

Lemma clampz_range : forall lo hi x, lo <= hi ->
  Z.abs (clampz lo hi x) <= Z.max (Z.abs lo) (Z.abs hi).
Proof. intros. unfold clampz. lia. Qed.

(* ------------------------------------------------------------------ *)
(** ** Programs, machines, executions                                  *)
(* ------------------------------------------------------------------ *)

Definition pdot (l : list (Z * Z)) : Z := ER.zsum (map (fun xy => fst xy * snd xy) l).

Definition exact_dot (B : Z) (f : list (Z * Z) -> Z) : Prop :=
  forall l, ER.abs_sum (map (fun xy => fst xy * snd xy) l) <= B -> f l = pdot l.

Definition imax_ok (f : list Z -> Z) : Prop :=
  forall l, (l = [] -> f l = 0) /\ (l <> [] -> ER.is_max_of Z (fun z => z) l (f l)).

Section Step.

Variable R : Type.               (* a floating-point value *)
Variable rdef : R.
Variable ival : R -> Z.          (* its IEEE order, -0 = +0 *)

Inductive val : Type := VR (x : R) | VZ (z : Z).

Definition asZ (v : val) : Z := match v with VZ z => z | VR _ => 0 end.
Definition asR (v : val) : R := match v with VR x => x | VZ _ => rdef end.

Definition tensor : Type := nat -> val.
Definition env : Type := nat -> tensor.

(** The trusted elementwise functions, by symbol, and the shift after a
    float maximum. *)
Variable elem : nat -> list val -> val.
Variable fshift : R -> R -> Z.
Hypothesis fshift_ival : forall m m' z, ival m = ival m' -> fshift m z = fshift m' z.

Variable base : nat.             (* the first slot the program writes *)

Inductive instr : Type :=
| Elem (f : nat) (args : nat -> list (nat * nat))
| Clamp (s : nat) (lo hi : Z)
| Digit (s : nat) (j : nat)
| UDigit (s : nat) (d : Z) (j : nat)
| Dot (a b : nat) (K : nat) (pairs : nat -> list (nat * nat))
| IMax (s : nat) (grp : nat -> list nat)
| ISum (s : nat) (grp : nat -> list nat)
| Shift (s : nat) (row : nat -> nat) (grp : nat -> list nat)
| Sqrt (s : nat).

Definition fmax_ok (f : list R -> R) : Prop :=
  forall l, (l = [] -> f l = rdef) /\ (l <> [] -> ER.is_max_of R ival l (f l)).

Record machine : Type := {
  m_dot : nat -> nat -> list (Z * Z) -> Z;
  m_imax : nat -> nat -> list Z -> Z;
  m_isum : nat -> nat -> list Z -> Z;
  m_fmax : nat -> nat -> list R -> R;
  m_sqrt : nat -> nat -> Z -> Z
}.

(** The conditions on every site but the products, whose bounds come from
    the program ([dots_ok]). *)
Record valid_sites (M : machine) : Prop := {
  v_imax : forall pc o, imax_ok (m_imax M pc o);
  v_isum : forall pc o l, m_isum M pc o l = wrap64 (ER.zsum l);
  v_fmax : forall pc g, fmax_ok (m_fmax M pc g);
  v_sqrt : forall pc i n, 0 <= n < 2 ^ 62 ->
             0 <= m_sqrt M pc i n /\ Z.abs (m_sqrt M pc i n - Z.sqrt n) <= 2
}.

Definition read (e : env) (sj : nat * nat) : val := e (fst sj) (snd sj).

Definition dot_terms (e : env) (a b : nat) (l : list (nat * nat)) : list (Z * Z) :=
  map (fun ij => (asZ (e a (fst ij)), asZ (e b (snd ij)))) l.

Definition isqrt_or_0 (n x0 : Z) : Z :=
  if (0 <=? n) && (n <? 2 ^ 62) then DS.isqrt n x0 else 0.

Definition exec (M : machine) (pc : nat) (e : env) (ins : instr) : tensor :=
  match ins with
  | Elem f args => fun i => elem f (map (read e) (args i))
  | Clamp s lo hi => fun i => VZ (clampz lo hi (asZ (e s i)))
  | Digit s j => fun i => VZ (tdigit j (asZ (e s i)))
  | UDigit s d j => fun i => VZ (udigit d j (asZ (e s i)))
  | Dot a b _ pairs => fun o => VZ (m_dot M pc o (dot_terms e a b (pairs o)))
  | IMax s grp => fun o => VZ (m_imax M pc o (map (fun j => asZ (e s j)) (grp o)))
  | ISum s grp => fun o => VZ (m_isum M pc o (map (fun j => asZ (e s j)) (grp o)))
  | Shift s row grp => fun i =>
      VZ (fshift (m_fmax M pc (row i) (map (fun j => asR (e s j)) (grp (row i)))) (asR (e s i)))
  | Sqrt s => fun i => VZ (isqrt_or_0 (asZ (e s i)) (m_sqrt M pc i (asZ (e s i))))
  end.

Definition upd {A : Type} (f : nat -> A) (s : nat) (x : A) : nat -> A :=
  fun s' => if Nat.eqb s' s then x else f s'.

Fixpoint run_from (M : machine) (pc : nat) (P : list instr) (e : env) : env :=
  match P with
  | [] => e
  | ins :: rest => run_from M (S pc) rest (upd e (base + pc) (exec M pc e ins))
  end.

(** *** Bounds: which slots hold bounded integers *)

Definition irange (rg : nat -> option Z) (ins : instr) : option Z :=
  match ins with
  | Clamp _ lo hi => if lo <=? hi then Some (Z.max (Z.abs lo) (Z.abs hi)) else None
  | Digit _ _ => Some 64
  | UDigit _ d _ => if 0 <? d then Some (2 ^ d - 1) else None
  | IMax s _ => rg s
  | _ => None
  end.

Definition step_rg (rg : nat -> option Z) (pc : nat) (ins : instr) : nat -> option Z :=
  upd rg (base + pc) (irange rg ins).

Definition init_rg (inr : nat -> option Z) : nat -> option Z :=
  fun s => if Nat.ltb s base then inr s else None.

Definition ins_wf (rg : nat -> option Z) (ins : instr) : Prop :=
  match ins with
  | Dot a b K pairs =>
      (exists ra rb, rg a = Some ra /\ rg b = Some rb) /\ forall o, (length (pairs o) <= K)%nat
  | _ => True
  end.

Fixpoint wf_from (rg : nat -> option Z) (pc : nat) (P : list instr) : Prop :=
  match P with
  | [] => True
  | ins :: rest => ins_wf rg ins /\ wf_from (step_rg rg pc ins) (S pc) rest
  end.

(** The bound a product's sum must be exact within. *)
Definition dot_bound (rg : nat -> option Z) (ins : instr) : Z :=
  match ins with
  | Dot a b K _ =>
      match rg a, rg b with
      | Some ra, Some rb => Z.of_nat K * ra * rb
      | _, _ => 0
      end
  | _ => 0
  end.

Definition is_dot (ins : instr) : bool := match ins with Dot _ _ _ _ => true | _ => false end.

Fixpoint dots_ok (M : machine) (rg : nat -> option Z) (pc : nat) (P : list instr) : Prop :=
  match P with
  | [] => True
  | ins :: rest =>
      (is_dot ins = true -> forall o, exact_dot (dot_bound rg ins) (m_dot M pc o)) /\
      dots_ok M (step_rg rg pc ins) (S pc) rest
  end.

(* ------------------------------------------------------------------ *)
(** ** The proof                                                       *)
(* ------------------------------------------------------------------ *)

Definition same (e1 e2 : env) : Prop := forall s i, e1 s i = e2 s i.

Definition ranged (rg : nat -> option Z) (e : env) : Prop :=
  forall s r, rg s = Some r -> forall i, Z.abs (asZ (e s i)) <= r.

Lemma ranged_nonneg : forall rg e s r, ranged rg e -> rg s = Some r -> 0 <= r.
Proof. intros rg e s r H Hs. specialize (H s r Hs 0%nat). lia. Qed.

Lemma imax_in_range : forall f l r, imax_ok f -> 0 <= r ->
  Forall (fun z => Z.abs z <= r) l -> Z.abs (f l) <= r.
Proof.
  intros f l r Hf Hr Hl. destruct l as [|x l].
  - rewrite (proj1 (Hf []) eq_refl). lia.
  - destruct (proj2 (Hf (x :: l)) ltac:(discriminate)) as [Hin _].
    rewrite Forall_forall in Hl. apply Hl. exact Hin.
Qed.

Lemma exec_ranged : forall M rg pc e ins r,
  valid_sites M -> ranged rg e -> irange rg ins = Some r ->
  forall i, Z.abs (asZ (exec M pc e ins i)) <= r.
Proof.
  intros M rg pc e ins r HM He Hr i.
  destruct ins as [f args|s lo hi|s j|s d j|a b K pairs|s grp|s grp|s row grp|s];
    cbn [irange] in Hr; try discriminate.
  - destruct (lo <=? hi) eqn:L; [|discriminate]. injection Hr as <-.
    apply Z.leb_le in L. cbn [exec asZ]. apply clampz_range. exact L.
  - injection Hr as <-. cbn [exec asZ]. pose proof (tdigit_range j (asZ (e s i))). lia.
  - destruct (0 <? d) eqn:L; [|discriminate]. injection Hr as <-.
    apply Z.ltb_lt in L. cbn [exec asZ]. pose proof (udigit_range d j (asZ (e s i)) L). lia.
  - cbn [exec asZ]. apply imax_in_range; [apply (v_imax M HM) | eapply ranged_nonneg; eauto |].
    rewrite Forall_forall. intros z Hz. apply in_map_iff in Hz as [j [<- _]].
    apply (He s r Hr j).
Qed.

Lemma ranged_step : forall M rg pc e ins,
  valid_sites M -> ranged rg e ->
  ranged (step_rg rg pc ins) (upd e (base + pc) (exec M pc e ins)).
Proof.
  intros M rg pc e ins HM He s r Hs i. unfold step_rg, upd in *.
  destruct (Nat.eqb s (base + pc)).
  - eapply exec_ranged; eauto.
  - eapply He; eauto.
Qed.

Lemma dot_terms_same : forall e1 e2 a b l, same e1 e2 -> dot_terms e1 a b l = dot_terms e2 a b l.
Proof.
  intros e1 e2 a b l H. unfold dot_terms. apply map_ext. intros [i j]. cbn. rewrite !H. reflexivity.
Qed.

Lemma dot_terms_bound : forall rg e a b K l ra rb,
  ranged rg e -> rg a = Some ra -> rg b = Some rb -> (length l <= K)%nat ->
  ER.abs_sum (map (fun xy => fst xy * snd xy) (dot_terms e a b l)) <= Z.of_nat K * ra * rb.
Proof.
  intros rg e a b K l ra rb He Ha Hb Hl.
  pose proof (ranged_nonneg rg e a ra He Ha). pose proof (ranged_nonneg rg e b rb He Hb).
  assert (Hle : ER.abs_sum (map (fun xy => fst xy * snd xy) (dot_terms e a b l))
                <= Z.of_nat (length l) * (ra * rb)).
  { clear Hl. induction l as [|[i j] l IH]; [cbn; lia|].
    unfold dot_terms in *. cbn [map fst snd length] in *.
    unfold ER.abs_sum in *. cbn [map ER.zsum] in *.
    pose proof (He a ra Ha i). pose proof (He b rb Hb j).
    rewrite Nat2Z.inj_succ, Z.abs_mul. nia. }
  assert (0 <= ra * rb) by (apply Z.mul_nonneg_nonneg; assumption).
  assert (Z.of_nat (length l) * (ra * rb) <= Z.of_nat K * (ra * rb))
    by (apply Z.mul_le_mono_nonneg_r; lia).
  rewrite <- Z.mul_assoc. lia.
Qed.

Lemma exec_same : forall M1 M2 rg pc e1 e2 ins,
  valid_sites M1 -> valid_sites M2 ->
  same e1 e2 -> ranged rg e1 -> ins_wf rg ins ->
  (is_dot ins = true -> forall o, exact_dot (dot_bound rg ins) (m_dot M1 pc o)) ->
  (is_dot ins = true -> forall o, exact_dot (dot_bound rg ins) (m_dot M2 pc o)) ->
  forall i, exec M1 pc e1 ins i = exec M2 pc e2 ins i.
Proof.
  intros M1 M2 rg pc e1 e2 ins H1 H2 Hs He Hw D1 D2 i.
  destruct ins as [f args|s lo hi|s j|s d j|a b K pairs|s grp|s grp|s row grp|s];
    cbn [exec]; try (rewrite Hs; reflexivity).
  - f_equal. apply map_ext. intros [s j]. unfold read. cbn. apply Hs.
  - (* a product: both machines are exact within the bound *)
    destruct Hw as [[ra [rb [Ha Hb]]] Hk].
    specialize (D1 eq_refl i). specialize (D2 eq_refl i).
    cbn [dot_bound] in D1, D2. rewrite Ha, Hb in D1, D2.
    rewrite <- (dot_terms_same e1 e2 a b (pairs i) Hs).
    pose proof (dot_terms_bound rg e1 a b K (pairs i) ra rb He Ha Hb (Hk i)) as Hb'.
    rewrite (D1 _ Hb'), (D2 _ Hb'). reflexivity.
  - (* a maximum of integers: unique *)
    f_equal.
    assert (E : map (fun j => asZ (e1 s j)) (grp i) = map (fun j => asZ (e2 s j)) (grp i))
      by (apply map_ext; intro; rewrite Hs; reflexivity).
    rewrite <- E. set (l := map (fun j => asZ (e1 s j)) (grp i)).
    destruct l as [|x l'] eqn:El.
    + rewrite (proj1 (v_imax M1 H1 pc i []) eq_refl), (proj1 (v_imax M2 H2 pc i []) eq_refl).
      reflexivity.
    + apply (ER.integer_max_is_unique (x :: l'));
        [apply (proj2 (v_imax M1 H1 pc i (x :: l'))) | apply (proj2 (v_imax M2 H2 pc i (x :: l')))];
        discriminate.
  - (* an int64 sum: the wrapped sum on both *)
    f_equal. rewrite (v_isum M1 H1), (v_isum M2 H2). f_equal. f_equal.
    apply map_ext. intro. rewrite Hs. reflexivity.
  - (* a float maximum: the same IEEE value, which is all the shift reads *)
    f_equal. rewrite Hs.
    assert (E : map (fun j => asR (e1 s j)) (grp (row i)) = map (fun j => asR (e2 s j)) (grp (row i)))
      by (apply map_ext; intro; rewrite Hs; reflexivity).
    rewrite <- E. set (l := map (fun j => asR (e1 s j)) (grp (row i))).
    apply fshift_ival.
    destruct l as [|x l'] eqn:El.
    + rewrite (proj1 (v_fmax M1 H1 pc (row i) []) eq_refl), (proj1 (v_fmax M2 H2 pc (row i) []) eq_refl).
      reflexivity.
    + apply (ER.max_key_unique R ival (x :: l'));
        [apply (proj2 (v_fmax M1 H1 pc (row i) (x :: l'))) | apply (proj2 (v_fmax M2 H2 pc (row i) (x :: l')))];
        discriminate.
  - (* a square root: both estimates within 2, so both corrections give the floor *)
    f_equal. rewrite Hs. set (n := asZ (e2 s i)). unfold isqrt_or_0.
    destruct ((0 <=? n) && (n <? 2 ^ 62)) eqn:R0; [|reflexivity].
    apply andb_prop in R0 as [A B]. apply Z.leb_le in A. apply Z.ltb_lt in B.
    destruct (v_sqrt M1 H1 pc i n (conj A B)) as [P1 Q1].
    destruct (v_sqrt M2 H2 pc i n (conj A B)) as [P2 Q2].
    rewrite (proj1 (DS.isqrt_is_the_floor_square_root n _ (conj A B) P1 Q1)).
    rewrite (proj1 (DS.isqrt_is_the_floor_square_root n _ (conj A B) P2 Q2)).
    reflexivity.
Qed.

Lemma same_upd : forall e1 e2 s t1 t2, same e1 e2 -> (forall i, t1 i = t2 i) ->
  same (upd e1 s t1) (upd e2 s t2).
Proof. intros e1 e2 s t1 t2 H T s' i. unfold upd. destruct (Nat.eqb s' s); auto. Qed.

Theorem every_valid_execution_runs_the_same_program :
  forall P M1 M2 rg pc e1 e2,
  valid_sites M1 -> valid_sites M2 ->
  wf_from rg pc P -> dots_ok M1 rg pc P -> dots_ok M2 rg pc P ->
  same e1 e2 -> ranged rg e1 ->
  same (run_from M1 pc P e1) (run_from M2 pc P e2).
Proof.
  induction P as [|ins P IH]; intros M1 M2 rg pc e1 e2 H1 H2 Hw D1 D2 Hs He; [exact Hs|].
  destruct Hw as [Hw Hws]. destruct D1 as [D1 D1s]. destruct D2 as [D2 D2s].
  cbn [run_from]. apply (IH M1 M2 (step_rg rg pc ins)); try assumption.
  - apply same_upd; [exact Hs|]. apply (exec_same M1 M2 rg); assumption.
  - apply ranged_step. exact H1. exact He.
Qed.

(** From the program's inputs: the input slots' bounds, and nothing above. *)
Corollary from_the_inputs : forall P M1 M2 inr e,
  valid_sites M1 -> valid_sites M2 ->
  wf_from (init_rg inr) 0 P -> dots_ok M1 (init_rg inr) 0 P -> dots_ok M2 (init_rg inr) 0 P ->
  ranged (init_rg inr) e ->
  same (run_from M1 0 P e) (run_from M2 0 P e).
Proof.
  intros. apply (every_valid_execution_runs_the_same_program P M1 M2 (init_rg inr)); auto.
  intros s i. reflexivity.
Qed.

(* ------------------------------------------------------------------ *)
(** ** A valid machine exists                                          *)
(* ------------------------------------------------------------------ *)

Fixpoint zmax_list (l : list Z) : Z :=
  match l with
  | [] => 0
  | [x] => x
  | x :: t => Z.max x (zmax_list t)
  end.

Lemma zmax_list_is_max : forall l, l <> [] -> ER.is_max_of Z (fun z => z) l (zmax_list l).
Proof.
  induction l as [|x t IH]; intro H; [contradiction|].
  destruct t as [|y t].
  - split; [left; reflexivity|]. intros z [<-|[]]. cbn. lia.
  - specialize (IH ltac:(discriminate)). destruct IH as [Hin Hle].
    change (zmax_list (x :: y :: t)) with (Z.max x (zmax_list (y :: t))).
    cbv beta in Hle |- *.
    split.
    + destruct (Z.max_spec x (zmax_list (y :: t))) as [[_ E]|[_ E]]; rewrite E;
        [right; exact Hin | left; reflexivity].
    + intros z [<-|Hz]; [lia|]. specialize (Hle z Hz). lia.
Qed.

Fixpoint rmax_list (l : list R) : R :=
  match l with
  | [] => rdef
  | [x] => x
  | x :: t => let m := rmax_list t in if ival m <=? ival x then x else m
  end.

Lemma rmax_list_is_max : forall l, l <> [] -> ER.is_max_of R ival l (rmax_list l).
Proof.
  induction l as [|x t IH]; intro H; [contradiction|].
  destruct t as [|y t].
  - split; [left; reflexivity|]. intros z [<-|[]]. cbn. lia.
  - specialize (IH ltac:(discriminate)). destruct IH as [Hin Hle].
    change (rmax_list (x :: y :: t))
      with (let m := rmax_list (y :: t) in if ival m <=? ival x then x else m).
    cbv zeta. destruct (ival (rmax_list (y :: t)) <=? ival x) eqn:C.
    + apply Z.leb_le in C. split; [left; reflexivity|].
      intros z [<-|Hz]; [lia|]. specialize (Hle z Hz). lia.
    + apply Z.leb_gt in C. split; [right; exact Hin|].
      intros z [<-|Hz]; [lia|]. apply Hle. exact Hz.
Qed.

(** The reference machine: the exact sum, the first maximum, the wrapped
    int64 sum, the exact square root. *)
Definition Mref : machine := {|
  m_dot := fun _ _ l => pdot l;
  m_imax := fun _ _ l => zmax_list l;
  m_isum := fun _ _ l => wrap64 (ER.zsum l);
  m_fmax := fun _ _ l => rmax_list l;
  m_sqrt := fun _ _ n => Z.sqrt n
|}.

Theorem the_reference_machine_is_valid : forall P rg pc,
  valid_sites Mref /\ dots_ok Mref rg pc P.
Proof.
  split.
  - constructor.
    + intros pc' o l. split; [intros ->; reflexivity | apply zmax_list_is_max].
    + reflexivity.
    + intros pc' g l. split; [intros ->; reflexivity | apply rmax_list_is_max].
    + intros pc' i n Hn. cbn. split; [apply Z.sqrt_nonneg | rewrite Z.sub_diag; cbn; lia].
  - revert rg pc. induction P as [|ins P IH]; intros rg pc; [exact I|].
    split; [intros _ o l _; reflexivity | apply IH].
Qed.

End Step.

(* ------------------------------------------------------------------ *)
(** ** A product of the backward pass is well-formed                   *)
(* ------------------------------------------------------------------ *)

(** `exact_product` of a 12-bit gradient against an int8 weight over K
    columns, as instructions: slot 0 the float gradient [M][K], slot 1 the
    int8 weight [N][K] (bounded by 127); the program rounds the gradient
    ([Elem] 0: q8's scaled round), clamps it to 12 bits, splits it into two
    digits, takes one product per digit against the weight, and joins them
    ([Elem] 1: 128 hi + lo, then the epilogue). *)
Definition rowk (K N : nat) (o : nat) : list (nat * nat) :=
  map (fun k => (Nat.div o N * K + k, Nat.modulo o N * K + k)%nat) (seq 0 K).

Definition grad_product (K N : nat) : list instr :=
  [ Elem 0 (fun i => [(0%nat, i)]);                  (* slot 2: round(x 2^-s) *)
    Clamp 2 (-2047) 2047;                            (* slot 3: q, 12 bits *)
    Digit 3 0;                                       (* slot 4: the low digit *)
    Digit 3 1;                                       (* slot 5: the high digit *)
    Dot 4 1 K (rowk K N);                            (* slot 6 *)
    Dot 5 1 K (rowk K N);                            (* slot 7 *)
    Elem 1 (fun o => [(6%nat, o); (7%nat, o)]) ].    (* slot 8: 128 hi + lo, scaled *)

Definition grad_inputs (s : nat) : option Z := match s with 1%nat => Some 127 | _ => None end.

Theorem a_backward_product_is_well_formed : forall K N,
  wf_from 2 (init_rg 2 grad_inputs) 0 (grad_product K N).
Proof.
  intros K N. cbn.
  repeat split; try exact I;
    try (intro o; unfold rowk; rewrite length_map, length_seq; lia);
    eexists; eexists; split; reflexivity.
Qed.

(** And its products' bounds: K * 64 * 127 each, which the code's int32
    accumulators hold for K up to 264,000 (the code refuses past 131,040). *)
Theorem its_bounds_are_k_64_127 : forall K N,
  dot_bound (step_rg 2 (step_rg 2 (step_rg 2 (step_rg 2 (init_rg 2 grad_inputs) 0
              (Elem 0 (fun i => [(0%nat, i)]))) 1 (Clamp 2 (-2047) 2047)) 2 (Digit 3 0)) 3 (Digit 3 1))
            (Dot 4 1 K (rowk K N)) = Z.of_nat K * 64 * 127.
Proof. intros. reflexivity. Qed.

(* ------------------------------------------------------------------ *)
(** ** Refutations                                                     *)
(* ------------------------------------------------------------------ *)

(** A one-instruction program: the product of two input slots over K = 3. *)
Definition dot3 : list instr := [Dot 0 1 3 (fun _ => [(0%nat, 0%nat); (1%nat, 1%nat); (2%nat, 2%nat)])].

Definition spike_in : env Z := fun s i =>
  VZ Z (match s, i with
        | 0%nat, 0%nat => 2 ^ 24 | 0%nat, _ => 1
        | 1%nat, _ => 1
        | _, _ => 0 end).

(** A machine whose product adds in float32, left to right: exact only below
    2^24, the cap of [ExactReduce.float32_addition_rounds_past_its_cap]. *)
Definition f32_left : machine Z := {|
  m_dot := fun _ _ l => ER.teval (ER.cadd ER.F32) (map (fun xy => fst xy * snd xy) l)
                                 (ER.Node (ER.Node (ER.Leaf 0) (ER.Leaf 1)) (ER.Leaf 2));
  m_imax := fun _ _ l => zmax_list l;
  m_isum := fun _ _ l => wrap64 (ER.zsum l);
  m_fmax := fun _ _ l => rmax_list Z 0 (fun z => z) l;
  m_sqrt := fun _ _ n => Z.sqrt n
|}.

(** Past the bound the theorem asks for (here: a sum reaching 2^24 + 2 in a
    carrier exact to 2^24), a valid-looking machine disagrees with the exact
    one: the bound is what makes the agreement. *)
Theorem past_its_bound_a_product_can_disagree :
  run_from Z 0 (fun _ _ => VZ Z 0) (fun _ _ => 0) 2 f32_left 0 dot3 spike_in 2%nat 0%nat <>
  run_from Z 0 (fun _ _ => VZ Z 0) (fun _ _ => 0) 2 (Mref Z 0 (fun z => z)) 0 dot3 spike_in 2%nat 0%nat.
Proof. vm_compute. discriminate. Qed.

(** A float with a sign of zero: (value, negative?). The IEEE order reads the
    value only. *)
Definition sz : Type := (Z * bool)%type.
Definition sz_ival (x : sz) : Z := fst x.
(** A shift that reads the sign of the maximum: what [fshift_ival] forbids. *)
Definition sign_shift (m z : sz) : Z := if snd m then 1 else 0.

Definition zeros_in : env sz := fun s i => VR sz (match i with 0%nat => (0, true) | _ => (0, false) end).

Definition shift2 : list instr := [Shift 0 (fun _ => 0%nat) (fun _ => [0%nat; 1%nat])].

Definition first_max : machine sz := {|
  m_dot := fun _ _ l => pdot l; m_imax := fun _ _ l => zmax_list l;
  m_isum := fun _ _ l => wrap64 (ER.zsum l);
  m_fmax := fun _ _ l => match l with x :: _ => x | [] => (0, false) end;
  m_sqrt := fun _ _ n => Z.sqrt n |}.
Definition last_max : machine sz := {|
  m_dot := fun _ _ l => pdot l; m_imax := fun _ _ l => zmax_list l;
  m_isum := fun _ _ l => wrap64 (ER.zsum l);
  m_fmax := fun _ _ l => last l (0, false);
  m_sqrt := fun _ _ n => Z.sqrt n |}.

(** Both maxima are maximal by the IEEE order (-0 and +0 are equal), and a
    shift that reads the sign of zero tells them apart. *)
Theorem a_shift_reading_the_sign_of_zero_can_disagree :
  ER.is_max_of sz sz_ival [(0, true); (0, false)] (0, true) /\
  ER.is_max_of sz sz_ival [(0, true); (0, false)] (0, false) /\
  run_from sz (0, false) (fun _ _ => VZ sz 0) sign_shift 1 first_max 0 shift2 zeros_in 1%nat 0%nat <>
  run_from sz (0, false) (fun _ _ => VZ sz 0) sign_shift 1 last_max 0 shift2 zeros_in 1%nat 0%nat.
Proof.
  split; [|split].
  - split; [left; reflexivity|]. intros y [<-|[<-|[]]]; cbn; lia.
  - split; [right; left; reflexivity|]. intros y [<-|[<-|[]]]; cbn; lia.
  - vm_compute. discriminate.
Qed.

(** An estimate 3 above floor(sqrt 100) = 10: two corrections leave 11. *)
Theorem an_estimate_three_off_can_disagree :
  DS.isqrt 100 13 <> DS.isqrt 100 10.
Proof. vm_compute. discriminate. Qed.

Print Assumptions any_int64_schedule_is_the_wrapped_sum.
Print Assumptions the_wrapped_sum_is_the_sum_within_int64.
Print Assumptions every_valid_execution_runs_the_same_program.
Print Assumptions from_the_inputs.
Print Assumptions the_reference_machine_is_valid.
Print Assumptions a_backward_product_is_well_formed.
Print Assumptions its_bounds_are_k_64_127.
Print Assumptions past_its_bound_a_product_can_disagree.
Print Assumptions a_shift_reading_the_sign_of_zero_can_disagree.
Print Assumptions an_estimate_three_off_can_disagree.
