(** * The attention fold's float64 shortcuts (`python/y_lang/exact/attn_weights_kernel.py`).

    The kernel's FOLD branch forms `kv.fold_scale_into_weights` with as
    few float64 operations as it can: a GeForce GPU runs them at 1/64 of
    float32, and Triton compiles a float64 max or min to a float64 compare
    on that same unit. Two of its steps are not the Python's operations.
    This file proves they give the Python's results.

    The row maximum of w = p * sv is the maximum of w's bits read as an
    int64. Every w is >= 0 (p >= 0, sv are scales), and for non-negative
    finite floats the bits are ordered as the values
    (`ExactFloatOrder.the_max_of_the_bits_is_the_bits_of_the_max` at p = 52).

    The rounding. Values are integers times 2^-1074 (float64's smallest
    step), so a float64 >= 0 with fields (E, M) is
    `ExactFloatOrder.value 52 E M`, and 2^52 is the float with fields
    (1075, 0), the value 2^1126 ([two_52]). [rn] is the float64 rounding of
    an exact sum, assumed only to round to the nearest integer with ties to
    even in the binade [2^52, 2^53), where the step is 1 ([rn_grid]: IEEE's
    rule there), to be monotone ([rn_mono]), and to return a float64 just
    below 2^52 ([rn_float]).
    [the_add_reads_half_even]: for 0 <= x < 2^51 the bits of RN(x + 2^52)
    less those of 2^52 are round-half-even(x) (`ExactTrainArith.shift_round`
    at 1074 bits).
    [a_negative_x_reads_at_most_zero]: for -2^51 < x < 0 that difference is
    at most 0.
    [the_kernel_weight_is_the_pythons]: so the kernel's integer clamp of
    the difference to 0 .. 2^28 is the Python's clamp(round(x), 0, 2^28) for
    every float64 x with |x| < 2^51, of either sign.

    ** Refutation.

    [without_the_clamp_at_zero_a_negative_x_reads_negative]: x = -1 gives
    the sum 2^52 - 1, a float64 of the binade below (fields (1074,
    2^52 - 2)), whose bits are those of 2^52 less 2: the difference is -2,
    where the Python's weight is 0.

    ** Not proved here.

    IEEE's rounding itself (that float64 `+` rounds to nearest with ties to
    even, monotonically); that Triton's bitcast reads the IEEE storage; that
    the kernel's x = w * scale is the Python's (the same float64 product of
    the same operands); |x| < 2^51 (here x is at most about 2^28, since
    w <= wmax and scale = 2^28 / wmax).

    Checked with Rocq 9.1:  coqc -Q . "" ExactFoldKernel.v  *)

From Stdlib Require Import ZArith Lia.
Require ExactFloatOrder ExactTrainArith ExactSoftmaxKernel.
Open Scope Z_scope.

Module FO := ExactFloatOrder.
Module TA := ExactTrainArith.
Module SK := ExactSoftmaxKernel.

(** 2^52 as a float64: fields (1075, 0). *)
Lemma two_52 : FO.value 52 1075 0 = 2 ^ 1126.
Proof.
  unfold FO.value. replace (1075 =? 0) with false by reflexivity.
  rewrite Z.add_0_r, <- Z.pow_add_r by lia. f_equal.
Qed.

Lemma value_nonneg : forall E M, FO.finite 52 E M -> 0 <= FO.value 52 E M.
Proof.
  intros E M [HE HM]. unfold FO.value. destruct (E =? 0) eqn:E0; [lia|].
  apply Z.eqb_neq in E0. apply Z.mul_nonneg_nonneg; [lia | apply Z.pow_nonneg; lia].
Qed.

(** The kernel's clamp to 0 .. 2^28, and the Python's after its rounding. *)
Definition clamp28 (n : Z) : Z := Z.min (Z.max n 0) (2 ^ 28).

Section Fold.
  Variable rn : Z -> Z.
  Hypothesis rn_grid : forall S, 2 ^ 1126 <= S < 2 ^ 1127 -> rn S = TA.shift_round S 1074 * 2 ^ 1074.
  Hypothesis rn_mono : forall S1 S2, S1 <= S2 -> rn S1 <= rn S2.
  Hypothesis rn_float : forall S, 2 ^ 1125 <= S <= 2 ^ 1126 ->
    exists E M, FO.finite 52 E M /\ rn S = FO.value 52 E M.

  Lemma rn_keeps_2_52 : rn (2 ^ 1126) = 2 ^ 1126.
  Proof.
    rewrite rn_grid by (split; [lia | assert (2 ^ 1127 = 2 * 2 ^ 1126) by reflexivity; lia]).
    replace (2 ^ 1126) with (2 ^ 52 * 2 ^ 1074) at 1 by (rewrite <- Z.pow_add_r by lia; reflexivity).
    rewrite SK.shift_round_exact by lia. rewrite <- Z.pow_add_r by lia. reflexivity.
  Qed.

  Theorem the_add_reads_half_even : forall E M, FO.finite 52 E M -> FO.value 52 E M < 2 ^ 1125 ->
    0 <= TA.shift_round (FO.value 52 E M) 1074 < 2 ^ 52 /\
    rn (FO.value 52 E M + 2 ^ 1126) = FO.value 52 1075 (TA.shift_round (FO.value 52 E M) 1074) /\
    FO.bits 52 1075 (TA.shift_round (FO.value 52 E M) 1074) - FO.bits 52 1075 0
      = TA.shift_round (FO.value 52 E M) 1074.
  Proof.
    intros E M HF HV. pose proof (value_nonneg E M HF) as H0.
    set (V := FO.value 52 E M) in *.
    assert (P27 : 2 ^ 1127 = 2 * 2 ^ 1126) by reflexivity.
    assert (P26 : 2 ^ 1126 = 2 * 2 ^ 1125) by reflexivity.
    assert (P25 : 2 ^ 1125 = 2 ^ 51 * 2 ^ 1074) by (rewrite <- Z.pow_add_r by lia; reflexivity).
    assert (P74 : 2 ^ 1074 = 2 * 2 ^ 1073) by reflexivity.
    assert (P52 : 2 ^ 52 = 2 * 2 ^ 51) by reflexivity.
    assert (0 < 2 ^ 1073) by (apply Z.pow_pos_nonneg; lia).
    destruct (TA.shift_round_is_nearest V 1074 H0 ltac:(lia)) as [A _].
    replace (1074 - 1) with 1073 in A by lia.
    set (k := TA.shift_round V 1074) in *.
    assert (Hk : 0 <= k <= 2 ^ 51) by nia.
    split; [lia|]. split.
    - rewrite rn_grid by lia.
      replace (V + 2 ^ 1126) with (V + 2 ^ 52 * 2 ^ 1074) by (rewrite <- Z.pow_add_r by lia; reflexivity).
      rewrite SK.shift_round_add_even by (try lia; reflexivity). fold k.
      unfold FO.value. replace (1075 =? 0) with false by reflexivity.
      replace (1075 - 1) with 1074 by lia. ring.
    - unfold FO.bits. ring.
  Qed.

  Theorem a_negative_x_reads_at_most_zero : forall E M, FO.finite 52 E M ->
    0 < FO.value 52 E M < 2 ^ 1125 ->
    exists E' M', FO.finite 52 E' M' /\ rn (2 ^ 1126 - FO.value 52 E M) = FO.value 52 E' M' /\
      FO.bits 52 E' M' - FO.bits 52 1075 0 <= 0.
  Proof.
    intros E M HF HV. set (V := FO.value 52 E M) in *.
    assert (P26 : 2 ^ 1126 = 2 * 2 ^ 1125) by reflexivity.
    destruct (rn_float (2 ^ 1126 - V) ltac:(lia)) as [E' [M' [HF' R]]].
    exists E', M'. split; [exact HF'|]. split; [exact R|].
    assert (L : rn (2 ^ 1126 - V) <= rn (2 ^ 1126)) by (apply rn_mono; lia).
    rewrite rn_keeps_2_52, R, <- two_52 in L.
    assert (F2 : FO.finite 52 1075 0) by (unfold FO.finite; split; [lia | split; [lia | apply Z.pow_pos_nonneg; lia]]).
    apply (FO.the_bits_are_ordered_as_the_values 52 E' M' 1075 0 ltac:(lia) HF' F2) in L. lia.
  Qed.

  (** x = V (neg false) or -V (neg true): the kernel reads the bits of
      RN(x + 2^52) less those of 2^52 and clamps; the Python rounds x half
      to even (symmetrically for a negative x) and clamps. *)
  Theorem the_kernel_weight_is_the_pythons : forall (neg : bool) E M, FO.finite 52 E M ->
    FO.value 52 E M < 2 ^ 1125 ->
    exists E' M', FO.finite 52 E' M' /\
      rn (if neg then 2 ^ 1126 - FO.value 52 E M else FO.value 52 E M + 2 ^ 1126) = FO.value 52 E' M' /\
      clamp28 (FO.bits 52 E' M' - FO.bits 52 1075 0)
        = clamp28 (if neg then - TA.shift_round (FO.value 52 E M) 1074 else TA.shift_round (FO.value 52 E M) 1074).
  Proof.
    intros neg E M HF HV. pose proof (value_nonneg E M HF) as H0.
    assert (F2 : FO.finite 52 1075 0) by (unfold FO.finite; split; [lia | split; [lia | apply Z.pow_pos_nonneg; lia]]).
    destruct neg.
    - assert (Pk : 0 <= TA.shift_round (FO.value 52 E M) 1074)
        by (destruct (the_add_reads_half_even E M HF HV) as [B _]; lia).
      destruct (Z.eq_dec (FO.value 52 E M) 0) as [Z0|NZ].
      + exists 1075, 0. split; [exact F2|]. split.
        * rewrite Z0, Z.sub_0_r, rn_keeps_2_52, two_52. reflexivity.
        * unfold clamp28. lia.
      + destruct (a_negative_x_reads_at_most_zero E M HF ltac:(lia)) as [E' [M' [HF' [R B]]]].
        exists E', M'. split; [exact HF'|]. split; [exact R|]. unfold clamp28. lia.
    - destruct (the_add_reads_half_even E M HF HV) as [B [R D]].
      exists 1075, (TA.shift_round (FO.value 52 E M) 1074). split.
      + unfold FO.finite. lia.
      + split; [exact R|]. rewrite D. reflexivity.
  Qed.
End Fold.

(** x = -1: the float 1 is fields (1023, 0); 2^52 - 1 is fields (1074,
    2^52 - 2) (the binade [2^51, 2^52), step 1/2), a float64, so IEEE's sum
    is exactly it; its bits are 2 below those of 2^52. *)
Theorem without_the_clamp_at_zero_a_negative_x_reads_negative :
  FO.value 52 1023 0 = 2 ^ 1074 /\
  FO.value 52 1074 (2 ^ 52 - 2) = 2 ^ 1126 - 2 ^ 1074 /\
  FO.bits 52 1074 (2 ^ 52 - 2) - FO.bits 52 1075 0 = -2 /\
  clamp28 (- TA.shift_round (2 ^ 1074) 1074) = 0.
Proof. repeat split; vm_compute; reflexivity. Qed.

Print Assumptions two_52.
Print Assumptions the_add_reads_half_even.
Print Assumptions a_negative_x_reads_at_most_zero.
Print Assumptions the_kernel_weight_is_the_pythons.
Print Assumptions without_the_clamp_at_zero_a_negative_x_reads_negative.
