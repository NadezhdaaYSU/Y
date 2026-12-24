(** * Nine kernels the compiler emits, right on every launch

    [Int8GemmShapes.a_supported_kernel_the_check_accepts_is_right] needs the
    check to accept the kernel.  For these nine kernels Coq runs the check
    itself ([the_check_accepts_the_family], by [vm_compute]), so the theorem
    holds for them with no extraction trusted.  Each [Int8GemmAt_M_N_K.v] is
    the PTX Y emits for [@tile(M, N, K)] with the pinned sm_89 profile and its
    own tile rule, read into Coq, with a theorem that Coq prints it back to the
    emitted text byte for byte (tests/int8_gemm_shapes.rs regenerates them and
    fails on any difference).

    | M x N x K           | tile             | what it covers                          |
    | 16 x 8 x 32         | 64x64x64, 4 st.  | one cut tile, one K tile, fewer than the stages |
    | 80 x 72 x 96        | 64x64x64, 4 st.  | M and N cut, K a tile and a half        |
    | 1088 x 72 x 96      | 64x64x64, 4 st.  | 17 tile rows: a group of 16 and one more |
    | 528 x 1032 x 96     | 64x128x64, 3 st. | the mid tile, M and N cut               |
    | 1040 x 1032 x 4128  | 128x128x64, 3 st.| the large tile, M, N and K cut          |
    | 4112 x 136 x 160    | 128x128x64, 3 st.| 33 tile rows: a group of 32 and one more |
    | 64 x 128 x 131040   | 64x64x64, 4 st.  | the largest K: 2,048 K tiles, a half one last |
    | 32 x 4096 x 11008   | 64x64x64, 4 st.  | an LLM decode shape                     |
    | 2048 x 4096 x 4096  | 128x128x64, 3 st.| an LLM prefill shape                    |

    This is a theorem for a FAMILY: nine kernels, each on every launch, grid
    and input.  It is not a theorem for every shape the compiler accepts.

    Used by: nothing.
    Gates:  tests/proofs_are_checked.rs *)

From Stdlib Require Import ZArith List String Bool Lia.
Require Import PtxBlock PtxBlockOrders PtxBlockSym PtxBlockLaunch Int8GemmShapes.
Require Int8GemmAt_16_8_32 Int8GemmAt_80_72_96 Int8GemmAt_1088_72_96.
Require Int8GemmAt_528_1032_96 Int8GemmAt_1040_1032_4128 Int8GemmAt_4112_136_160.
Require Int8GemmAt_64_128_131040 Int8GemmAt_32_4096_11008 Int8GemmAt_2048_4096_4096.
Import ListNotations.
Local Open Scope Z_scope.

Definition family : list (Z * Z * Z * kernel) := [
  (16, 8, 32, Int8GemmAt_16_8_32.at_16_8_32);
  (80, 72, 96, Int8GemmAt_80_72_96.at_80_72_96);
  (1088, 72, 96, Int8GemmAt_1088_72_96.at_1088_72_96);
  (528, 1032, 96, Int8GemmAt_528_1032_96.at_528_1032_96);
  (1040, 1032, 4128, Int8GemmAt_1040_1032_4128.at_1040_1032_4128);
  (4112, 136, 160, Int8GemmAt_4112_136_160.at_4112_136_160);
  (64, 128, 131040, Int8GemmAt_64_128_131040.at_64_128_131040);
  (32, 4096, 11008, Int8GemmAt_32_4096_11008.at_32_4096_11008);
  (2048, 4096, 4096, Int8GemmAt_2048_4096_4096.at_2048_4096_4096)].

Definition passes_all (e : Z * Z * Z * kernel) : bool :=
  let '(m, n, k, kn) := e in supported m n k && accepted kn m n k.

(** Each shape is supported and the check accepts each kernel (run by Coq). *)
Theorem the_check_accepts_the_family : forallb passes_all family = true.
Proof. vm_cast_no_check (eq_refl true). Qed.

(** The three tiles of the rule all appear. *)
Lemma the_family_has_every_tile :
  existsb (fun e => let '(m, n, _, _) := e in if fits large m n then true else false) family = true
  /\ existsb (fun e => let '(m, n, _, _) := e in if fits large m n then false else fits mid m n) family = true
  /\ existsb (fun e => let '(m, n, _, _) := e in negb (fits large m n || fits mid m n)) family = true.
Proof. vm_compute. auto. Qed.

(** Every kernel of the family, every launch that meets the contract, every
    order: no fault, no getting stuck, an end, and C[r][c] the source's sum
    wrapped to 32 bits (plus C's old word when K is split; exactly the sum,
    read as signed, when it is not), nothing else written. *)
Theorem every_kernel_of_the_family_is_right : forall m n k kn, In (m, n, k, kn) family ->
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
  intros m n k kn Hin. pose proof the_check_accepts_the_family as H. rewrite forallb_forall in H.
  specialize (H _ Hin). cbn [passes_all] in H. apply andb_true_iff in H. destruct H as [Hs Ha].
  exact (a_supported_kernel_the_check_accepts_is_right m n k kn Hs Ha).
Qed.

Print Assumptions the_check_accepts_the_family.
Print Assumptions every_kernel_of_the_family_is_right.
