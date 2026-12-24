(** * Which int8 GEMMs the compiler emits, and what is proved about them

    [PtxBlockLaunch.a_checked_kernel_gives_the_product] holds for every kernel
    and shape that [PtxBlockSym.check] accepts.  This file states, in Coq, the
    shapes the compiler emits the unscaled int8 GEMM for, and proves what can
    be proved about ALL of them without a model of the code generator:

    - [supported], [tile_rule], [shape_of]: the compiler's own refusals and
      tile rule (src/ptx_emitter.rs [emit_int8_gemm_kernel],
      src/ptx_emitter/int8_staged_gemm.rs [int8_staged_tile] and
      [emit_int8_staged_gemm_kernel]), for sm_80 and later with no
      Y_INT8_TILE.  These are read from the Rust, not derived from it;
      tools/ptx_coq/shape_sweep.py checks the same rule against what Y emits.

    - [supported_shapes_pass_the_shape_test]: for EVERY supported shape whose
      last row tile ends below 2^32, the shape half of the check
      ([shape_ok]) says yes.  So for those shapes the proof's facts about the
      shape are not a narrower set than the compiler's.

    - [the_top_rows_are_outside_it]: the rest is not empty.  M = 2^32 - 16 is
      supported and refused by [shape_ok]: the proof asks that the last tile
      row ends below 2^32, the compiler does not.  Such an A has more than
      2^36 bytes.

    - [no_wrap_without_a_split]: on a supported shape, a launch that does not
      split K writes the exact sum: 32-bit wrapping cannot be seen, because
      K <= 131,040 and 131,040 * 128 * 128 < 2^31.

    - [a_supported_kernel_the_check_accepts_is_right]: the launch theorem
      written with the user's M, N and K and the source's sum, for a supported
      shape and a kernel the check accepts, composed with
      [PtxBlockOrders.one_good_order_decides] (every order).

    ** What this file does NOT prove

    That the kernel the compiler emits for a supported shape is accepted by the
    check.  That is a fact about the Rust code generator, which has no model in
    Coq.  [Int8GemmShapesFamily.v] proves it, inside Coq, for a finite list of
    emitted kernels; tools/ptx_coq/shape_sweep.py runs the extracted check on
    thousands more.  Neither is a theorem for every shape.

    Used by: [Int8GemmShapesFamily.v].
    Gates:  tests/proofs_are_checked.rs *)

From Stdlib Require Import ZArith List String Bool Lia.
Require Import PtxBlock PtxBlockOrders PtxBlockSym PtxBlockSymValues PtxBlockSymRuns PtxBlockLaunch.
Import ListNotations.
Local Open Scope Z_scope.

(* ------------------------------------------------------------------ *)
(** ** The compiler's tiles and its rule                               *)
(* ------------------------------------------------------------------ *)

(** [Int8Tile] in int8_staged_gemm.rs, without [ctas_per_sm] (a register
    cap; it changes a directive, not what the kernel computes). *)
Record tile := mk_tile { cta_m : Z; cta_n : Z; warps_m : Z; warps_n : Z; cta_k : Z; stages : nat; group_m : Z }.

(** INT8_TILE_LARGE, INT8_TILE_MID, INT8_TILE_SMALL. *)
Definition large : tile := mk_tile 128 128 2 2 64 3 32.
Definition mid : tile := mk_tile 64 128 2 2 64 3 16.
Definition small : tile := mk_tile 64 64 2 2 64 4 16.

Definition cdiv (a b : Z) : Z := (a + b - 1) / b.
Definition threads (t : tile) : Z := warps_m t * warps_n t * 32.

(** INT8_MIN_TILES is 64: a tile is taken when it is no taller than M, no
    wider than N, and leaves at least 64 output tiles. *)
Definition fits (t : tile) (m n : Z) : bool :=
  (cta_m t <=? m) && (cta_n t <=? n) && (64 <=? cdiv m (cta_m t) * cdiv n (cta_n t)).
Definition tile_rule (m n : Z) : tile := if fits large m n then large else if fits mid m n then mid else small.

Definition u32max : Z := 4294967295.
Definition i32max : Z := 2147483647.
(** INT8_MAX_EXACT_K. *)
Definition max_k : Z := 131040.

(** The shapes [@tile(m, n, k)] for which Y emits the unscaled int8 GEMM
    (A, B: GlobalMemory<I8>, C: GlobalMemory<I32>) on sm_80 and later:
    - positive 32-bit literals (tile_gemm_int8_operands);
    - K at most 131,040, M % 16, N % 8, K % 32 (emit_int8_gemm_kernel);
    - tile ids and C's row stride in bytes fit 32 bits, and the widest
      immediate offset of a copy or store fits a signed 32-bit word
      (emit_int8_staged_gemm_kernel).  The copy offset there is
      [max(chunks_a, chunks_b) * rows_per_pass * k]; for the three tiles
      rows_per_pass (32) divides both [cta_m] and [cta_n], so it is
      [max(cta_m, cta_n) * k]. *)
Definition supported (m n k : Z) : bool :=
  (0 <? m) && (m <=? u32max) && (0 <? n) && (n <=? u32max) && (0 <? k) && (k <=? max_k)
  && (m mod 16 =? 0) && (n mod 8 =? 0) && (k mod 32 =? 0)
  && (let t := tile_rule m n in
      (cdiv m (cta_m t) * cdiv n (cta_n t) <=? u32max) && (4 * n <=? u32max)
      && (Z.max (cta_m t) (cta_n t) * k <=? i32max)
      && ((cta_m t / warps_m t * n + cta_n t / warps_n t) * 4 <=? i32max)).

(** The shape the check is asked about for a supported [m, n, k]. *)
Definition shape_of (m n k : Z) : shape :=
  let t := tile_rule m n in
  mk_shape m n k (cta_m t) (cta_n t) (cta_k t) (cdiv m (cta_m t)) (cdiv n (cta_n t)) (cdiv k (cta_k t))
    (group_m t) (Z.to_nat (threads t)) (Z.of_nat (stages t) * (cta_m t + cta_n t) * cta_k t) (stages t).

(* ------------------------------------------------------------------ *)
(** ** Every supported shape passes the shape test, but the top rows   *)
(* ------------------------------------------------------------------ *)

Lemma cdiv_bounds : forall a b, 0 < a -> 0 < b -> 0 < cdiv a b /\ a <= cdiv a b * b < a + b.
Proof.
  intros a b Ha Hb. unfold cdiv. pose proof (Z.div_mod (a + b - 1) b ltac:(lia)) as D.
  pose proof (Z.mod_pos_bound (a + b - 1) b Hb) as R. split; [| lia].
  apply Z.div_str_pos. lia.
Qed.

Lemma tile_cases : forall m n, tile_rule m n = large \/ tile_rule m n = mid \/ tile_rule m n = small.
Proof. intros m n. unfold tile_rule. destruct (fits large m n); [auto | destruct (fits mid m n); auto]. Qed.

Lemma bool_facts : forall m n k, supported m n k = true ->
  0 < m <= u32max /\ 0 < n <= u32max /\ 0 < k <= max_k /\ m mod 16 = 0 /\ n mod 8 = 0 /\ k mod 32 = 0
  /\ cdiv m (cta_m (tile_rule m n)) * cdiv n (cta_n (tile_rule m n)) <= u32max /\ 4 * n <= u32max.
Proof.
  intros m n k H. unfold supported in H. rewrite !andb_true_iff in H.
  repeat match goal with H : _ /\ _ |- _ => destruct H end.
  repeat match goal with
  | H : (_ <? _) = true |- _ => apply Z.ltb_lt in H
  | H : (_ <=? _) = true |- _ => apply Z.leb_le in H
  | H : (_ =? _) = true |- _ => apply Z.eqb_eq in H
  end. repeat split; lia.
Qed.

(** For every supported shape whose last row of tiles ends below 2^32, and
    every kernel with three parameters, [shape_ok] says yes. *)
Theorem supported_shapes_pass_the_shape_test : forall m n k kn,
  supported m n k = true ->
  cdiv m (cta_m (tile_rule m n)) * cta_m (tile_rule m n) < two32 ->
  List.length (k_params kn) = 3%nat ->
  shape_ok kn (shape_of m n k) = true.
Proof.
  intros m n k kn H Hm Hp. destruct (bool_facts _ _ _ H) as [Bm [Bn [Bk [Dm [Dn [Dk [Bt B4]]]]]]].
  unfold shape_ok, shape_of. cbn [sM sN sK sCM sCN sCK sTM sTN sKT sG sTh sSm sSt].
  rewrite Hp. unfold u32max, max_k, two32 in *.
  pose proof (cdiv_bounds k 64 ltac:(lia) ltac:(lia)) as Ck.
  destruct (tile_cases m n) as [E | [E | E]]; rewrite E in *; cbn [cta_m cta_n cta_k group_m stages warps_m warps_n threads] in *;
  unfold threads; cbn [warps_m warps_n];
  [pose proof (cdiv_bounds n 128 ltac:(lia) ltac:(lia)) as Cn; pose proof (cdiv_bounds m 128 ltac:(lia) ltac:(lia)) as Cm
  |pose proof (cdiv_bounds n 128 ltac:(lia) ltac:(lia)) as Cn; pose proof (cdiv_bounds m 64 ltac:(lia) ltac:(lia)) as Cm
  |pose proof (cdiv_bounds n 64 ltac:(lia) ltac:(lia)) as Cn; pose proof (cdiv_bounds m 64 ltac:(lia) ltac:(lia)) as Cm];
  cbv [large mid small cta_m cta_n cta_k group_m stages warps_m warps_n] in *;
  repeat (apply andb_true_intro; split);
  first [ apply Z.ltb_lt | apply Z.leb_le | apply Z.eqb_eq | apply Nat.eqb_eq | apply Nat.ltb_lt | idtac ];
  try reflexivity; try lia.
Qed.

(** The top rows: M = 2^32 - 16, N = 8, K = 32 is supported (the small tile)
    and the shape test refuses it, since its 2^26 tile rows of 64 end at
    2^32.  An A of that shape has 2^37 - 512 bytes. *)
Theorem the_top_rows_are_outside_it : forall kn,
  supported 4294967280 8 32 = true /\ shape_ok kn (shape_of 4294967280 8 32) = false.
Proof.
  intros kn. split; [reflexivity |]. unfold shape_ok. vm_compute. reflexivity.
Qed.

(** Below the top 128 rows the condition always holds, whatever the tile. *)
Lemma low_rows_are_inside : forall m n, 0 < m -> m <= two32 - 128 ->
  cdiv m (cta_m (tile_rule m n)) * cta_m (tile_rule m n) < two32.
Proof.
  intros m n Hm H. destruct (tile_cases m n) as [E | [E | E]]; rewrite E; cbv [large mid small cta_m];
  [pose proof (cdiv_bounds m 128 Hm ltac:(lia)) | pose proof (cdiv_bounds m 64 Hm ltac:(lia)) | pose proof (cdiv_bounds m 64 Hm ltac:(lia))]; lia.
Qed.

(* ------------------------------------------------------------------ *)
(** ** No wrap without a split                                         *)
(* ------------------------------------------------------------------ *)

Definition signed32 (v : Z) : Z := if v <? 2147483648 then v else v - two32.

Lemma sumz_bound : forall f n b, 0 <= b -> (forall i, 0 <= i < Z.of_nat n -> Z.abs (f i) <= b) -> Z.abs (sumz f n) <= Z.of_nat n * b.
Proof.
  intros f n b Hb H. induction n as [| n IH]; cbn [sumz]; [lia |].
  assert (A : Z.abs (sumz f n) <= Z.of_nat n * b) by (apply IH; intros i Hi; apply H; lia).
  assert (B : Z.abs (f (Z.of_nat n)) <= b) by (apply H; lia). lia.
Qed.

Lemma entry_range : forall L at_ i, (forall a v, l_mem L a = Some v -> 0 <= v < 256) -> -128 <= entry L at_ i < 128.
Proof.
  intros L at_ i H. unfold entry, sbyte, mbyte. destruct (l_mem L (at_ + i)) as [v |] eqn:Q.
  - pose proof (H _ _ Q). destruct (Z.ltb_spec v 128); lia.
  - cbn. lia.
Qed.

(** With a supported K the sum of products of signed bytes stays inside a
    signed 32-bit word, so its 32-bit wrap, read as signed, is itself. *)
Theorem no_wrap_without_a_split : forall m n k L pb r c,
  supported m n k = true -> (forall a v, l_mem L a = Some v -> 0 <= v < 256) ->
  signed32 (u32 (product (shape_of m n k) L pb r c)) = product (shape_of m n k) L pb r c.
Proof.
  intros m n k L pb r c H Hb. destruct (bool_facts _ _ _ H) as [_ [_ [Bk _]]]. unfold max_k in Bk.
  assert (S : Z.abs (product (shape_of m n k) L pb r c) <= Z.of_nat (Z.to_nat k) * 16384).
  { unfold product. cbn [sK shape_of]. apply sumz_bound; [lia |]. intros i _.
    pose proof (entry_range L (pb BA) (r * k + i) Hb). pose proof (entry_range L (pb BB) (c * k + i) Hb).
    rewrite Z.abs_mul. assert (Z.abs (entry L (pb BA) (r * k + i)) <= 128) by lia. assert (Z.abs (entry L (pb BB) (c * k + i)) <= 128) by lia. nia. }
  rewrite Z2Nat.id in S by lia. revert S. generalize (product (shape_of m n k) L pb r c). intros s S.
  unfold signed32, u32, two32. destruct (Z.lt_ge_cases s 0) as [N | N].
  - replace (s mod 4294967296) with (s + 4294967296); [destruct (Z.ltb_spec (s + 4294967296) 2147483648); lia |].
    apply (Z.mod_unique_pos _ _ (-1)); lia.
  - rewrite Z.mod_small by lia. destruct (Z.ltb_spec s 2147483648); lia.
Qed.

(* ------------------------------------------------------------------ *)
(** ** The launch theorem with the user's numbers                      *)
(* ------------------------------------------------------------------ *)

(** The tops of the tile loop and of the K loop, by the kernel's own name
    (the compiler names them [$I8S_TILE_<kernel>_0] and [$I8S_K_<kernel>_3]). *)
Definition line_named (kn : kernel) (l : string) : nat := match label_at l (k_body kn) 0 with Some i => i | None => 0 end.
Definition tile_top (kn : kernel) : nat := line_named kn ("$I8S_TILE_" ++ k_name kn ++ "_0").
Definition k_top (kn : kernel) : nat := line_named kn ("$I8S_K_" ++ k_name kn ++ "_3").
Definition accepted (kn : kernel) (m n k : Z) : bool := check kn (shape_of m n k) 200 3000 (tile_top kn) (k_top kn).

(** A of [m * k] signed bytes, B of [n * k], row-major and K-contiguous;
    C of [m * n] 32-bit words, row-major, little-endian.  For a supported
    shape and a kernel the check accepts, on every launch that meets the
    contract, in every order of its steps: no step faults, the launch cannot
    get stuck or run for ever, and at the end C[r][c] is
    [sum_{x < k} A[r][x] * B[c][x]] wrapped to 32 bits, plus C's old word when
    K is split over blocks ([gz] above 1) - without a split, exactly that sum
    as a signed word - and no byte outside C has changed. *)
Theorem a_supported_kernel_the_check_accepts_is_right : forall m n k kn,
  supported m n k = true -> accepted kn m n k = true ->
  forall L gx gy gz pb, contract (shape_of m n k) L gx gy gz pb ->
  exists steps, forall j mc, run_of kn L j (start kn L) mc ->
    (j <= steps)%nat
    /\ (forall a w, act kn L a mc <> Faults w)
    /\ (exists mE, msteps kn L mc mE /\ ended mE = true)
    /\ (ended mc = false -> exists a m', act kn L a mc = Moved m')
    /\ (ended mc = true ->
         (forall r c, 0 <= r < m -> 0 <= c < n ->
            word_at (final_byte L (gmem mc)) (pb BC + 4 * (r * n + c))
            = Some (u32 ((if gz =? 1 then 0 else held L (pb BC + 4 * (r * n + c)))
                         + sumz (fun x => entry L (pb BA) (r * k + x) * entry L (pb BB) (c * k + x)) (Z.to_nat k)))
            /\ (gz = 1 -> signed32 (u32 (sumz (fun x => entry L (pb BA) (r * k + x) * entry L (pb BB) (c * k + x)) (Z.to_nat k)))
                         = sumz (fun x => entry L (pb BA) (r * k + x) * entry L (pb BB) (c * k + x)) (Z.to_nat k)))
         /\ (forall a, a < pb BC \/ pb BC + 4 * (m * n) <= a -> final_byte L (gmem mc) a = l_mem L a)).
Proof.
  intros m n k kn Hs Ha L gx gy gz pb HC.
  destruct (a_checked_kernel_gives_the_product kn (shape_of m n k) 200 3000 (tile_top kn) (k_top kn) Ha L gx gy gz pb HC) as [steps P].
  exists steps. intros j mc R. destruct (P j mc R) as [P1 [P2 [P3 [P4 P5]]]].
  split; [exact P1 |]. split; [exact P2 |]. split; [exact P3 |]. split; [exact P4 |].
  intros E. destruct (P5 E) as [Q1 Q2]. unfold product in Q1. cbn [shape_of sM sN sK] in Q1, Q2. split; [| exact Q2].
  intros r c Hr Hc. split; [exact (Q1 r c Hr Hc) |]. intros _.
  pose proof (no_wrap_without_a_split m n k L pb r c Hs (c_bytes _ _ _ _ _ _ HC)) as W. unfold product in W. cbn [shape_of sK] in W. exact W.
Qed.

Print Assumptions supported_shapes_pass_the_shape_test.
Print Assumptions the_top_rows_are_outside_it.
Print Assumptions no_wrap_without_a_split.
Print Assumptions a_supported_kernel_the_check_accepts_is_right.
