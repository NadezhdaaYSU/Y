(** * The emitted int8 GEMM gives the product on every launch

    [int8_gemm] ([Int8GemmPtx.v]) is the PTX the compiler emits for
    tests/int8_gemm.ysu, byte for byte: C (64 x 32) is A (64 x 128) times
    B (32 x 128) transposed, signed bytes in, 32-bit words out.

    [every_launch_gives_the_product]: take any launch that meets [meets] and
    any order its threads, warps and blocks can take their steps in.  No step
    faults, the launch never gets stuck and it ends within a fixed number of
    steps.  When it has ended, C[r][c] is the sum over k of A[r][k] * B[c][k] in
    32-bit arithmetic - added to what C held if the launch splits K
    ([gz] above 1) - and no other byte of global memory has changed.  The sum is
    [Int8GemmExact.sum_k (Int8GemmExact.prod A B r c) 128], that file's
    statement of the source.

    [Int8GemmPtxRuns.v] has the same for three launches with one pair of
    inputs.  Here the grid, the addresses and every byte are any.

    [without_a_split_c_is_the_sum_itself]: with [gz] = 1, what C gets is that
    sum itself, read as a signed word: it cannot leave 32 bits.

    ** The contract

    [meets] is [PtxBlockLaunch.contract] with this kernel's numbers.  Nothing
    here checks it at a launch; that is for whoever launches.

    - [some_launches_meet_it]: it is not empty.  For every grid within the
      limits, the launch of [Int8GemmPtxRuns.go] on that grid meets it.
    - [each_condition_is_there_for_a_reason]: launches that break one
      condition each, and the machine refuses every one.  Four things are not
      among them: [gx * gy] and [gz] near 2^32 (such a launch is too big to
      run), a buffer past 2^64, a negative address, and memory that holds
      something other than bytes.  The proof uses these four; that a launch
      without them goes wrong is not shown.

    ** The check is not a yes to everything

    [the_check_refuses_wrong_kernels]: the three wrong kernels of
    [Int8GemmPtxRuns.v], each one line away from the emitted one, and
    [the_check_refuses_wrong_shapes]: this kernel said to have another size.

    ** What stays trusted

    See [PtxBlockLaunch.v]: that a GPU does what [PtxBlock.v] says, that a
    launch without its races behaves as if each step were one whole step, and
    the launch itself.  ptxas is not looked at here.

    Used by: nothing yet.
    Gates:  tests/proofs_are_checked.rs *)

From Stdlib Require Import ZArith List String Bool Lia.
Require Import PtxBlock PtxBlockOrders PtxBlockSym PtxBlockSymValues PtxBlockSymRuns PtxBlockLaunch.
Require Import Int8GemmPtx Int8GemmPtxRuns.
Require Int8GemmExact.
Import ListNotations.
Local Open Scope Z_scope.

(** ** The check says yes                                              *)

(** C is 64 x 32 and K is 128; the tile is the whole of M and N and half of K;
    128 threads, 32,768 bytes of shared memory, 4 stages. *)
Definition int8_gemm_shape : shape := mk_shape 64 32 128 64 64 64 1 1 2 1 128 32768 4.

(** The line of a label. *)
Definition line_of (k : kernel) (l : string) : nat :=
  match label_at l (k_body k) 0 with Some i => i | None => 0%nat end.
Definition passes (k : kernel) (S : shape) : bool :=
  check k S 200 3000 (line_of k "$I8S_TILE_int8_gemm_0"%string) (line_of k "$I8S_K_int8_gemm_3"%string).

Lemma passes_is_check : forall k S, passes k S = true ->
  check k S 200 3000 (line_of k "$I8S_TILE_int8_gemm_0"%string) (line_of k "$I8S_K_int8_gemm_3"%string) = true.
Proof. intros k S H. exact H. Qed.

Theorem int8_gemm_passes : passes int8_gemm int8_gemm_shape = true.
Proof. vm_cast_no_check (eq_refl true). Qed.

(** ** The theorem                                                     *)

(** What a launch must be: a grid of [gx * gy] blocks times [gz] shares of K,
    with A, B and C at the addresses [a], [b] and [c]. *)
Record meets (L : launch) (gx gy gz a b c : Z) : Prop := {
  m_grid : l_grid L = (gx, gy, gz);
  m_positive : 0 < gx /\ 0 < gy /\ 0 < gz;
  m_blocks : gx * gy <= 4294967295 /\ gz <= 4294967293;
  m_block : l_block L = (128, 1, 1);
  m_args : l_args L = [a; b; c];
  m_shared : 0 <= l_shared_at L /\ l_shared_at L mod 16 = 0 /\ 32768 <= l_shared_bytes L
             /\ l_shared_at L + l_shared_bytes L <= 4294967296;
  m_from_0 : 0 <= a /\ 0 <= b /\ 0 <= c;
  m_to_the_end : a + 8192 <= 18446744073709551616 /\ b + 4096 <= 18446744073709551616
                 /\ c + 8192 <= 18446744073709551616;
  m_aligned : a mod 16 = 0 /\ b mod 16 = 0 /\ c mod 8 = 0;
  m_bytes : forall x v, l_mem L x = Some v -> 0 <= v < 256;
  m_a_is_there : forall i, 0 <= i < 8192 -> exists v, l_mem L (a + i) = Some v;
  m_b_is_there : forall i, 0 <= i < 4096 -> exists v, l_mem L (b + i) = Some v;
  m_c_is_there : forall i, 0 <= i < 8192 -> exists v, l_mem L (c + i) = Some v;
  m_c_apart_from_a : a + 8192 <= c \/ c + 8192 <= a;
  m_c_apart_from_b : b + 4096 <= c \/ c + 8192 <= b
}.

(** A row of 128 signed bytes after another, from address [at_]. *)
Definition matrix (L : launch) (at_ : Z) (r k : nat) : Z :=
  sbyte (match l_mem L (at_ + (Z.of_nat r * 128 + Z.of_nat k)) with Some v => v | None => 0 end).

(** The 32-bit word at C[r][c]: in the memory a launch started with, and in the
    one it has come to. *)
Definition c_at (c : Z) (r n : nat) : Z := c + 4 * (Z.of_nat r * 32 + Z.of_nat n).
Definition c_before (L : launch) (c : Z) (r n : nat) : Z :=
  match word_at (l_mem L) (c_at c r n) with Some v => v | None => 0 end.

(** What C[r][n] must be. *)
Definition should_be (L : launch) (gz a b c : Z) (r n : nat) : Z :=
  u32 ((if gz =? 1 then 0 else c_before L c r n) + X.sum_k (X.prod (matrix L a) (matrix L b) r n) 128).

Definition buffers (a b c : Z) (x : buf) : Z := match x with BA => a | BB => b | BC => c end.

Lemma meets_is_the_contract : forall L gx gy gz a b c, meets L gx gy gz a b c ->
  contract int8_gemm_shape L gx gy gz (buffers a b c).
Proof.
  intros L gx gy gz a b c [].
  constructor; cbn [int8_gemm_shape sM sN sK sKT sTh sSm buffers]; unfold two32, two64; try tauto; try lia.
  intros [| |]; cbn; tauto.
Qed.

Lemma sumz_is_sum_k : forall f g n, (forall i, (i < n)%nat -> f (Z.of_nat i) = g i) -> sumz f n = X.sum_k g n.
Proof.
  intros f g n. induction n as [| n IH]; intros H; [reflexivity |].
  change (sumz f n + f (Z.of_nat n) = X.sum_k g n + g n).
  rewrite IH, H by (intros; try apply H; lia). reflexivity.
Qed.

Lemma product_is_the_source : forall L a b c r n,
  product int8_gemm_shape L (buffers a b c) (Z.of_nat r) (Z.of_nat n) = X.sum_k (X.prod (matrix L a) (matrix L b) r n) 128.
Proof. intros L a b c r n. unfold product. apply (sumz_is_sum_k _ _ 128). intros i _. reflexivity. Qed.

Theorem every_launch_gives_the_product : forall L gx gy gz a b c, meets L gx gy gz a b c ->
  exists n, forall j m, run_of int8_gemm L j (start int8_gemm L) m ->
    (j <= n)%nat
    /\ (forall t w, act int8_gemm L t m <> Faults w)
    /\ (exists mE, msteps int8_gemm L m mE /\ ended mE = true)
    /\ (ended m = false -> exists t m', act int8_gemm L t m = Moved m')
    /\ (ended m = true ->
         (forall r n, (r < 64)%nat -> (n < 32)%nat ->
            word_at (final_byte L (gmem m)) (c_at c r n) = Some (should_be L gz a b c r n))
         /\ (forall x, x < c \/ c + 8192 <= x -> final_byte L (gmem m) x = l_mem L x)).
Proof.
  intros L gx gy gz a b c H. pose proof (passes_is_check _ _ int8_gemm_passes) as P.
  destruct (a_checked_kernel_gives_the_product _ _ _ _ _ _ P L gx gy gz (buffers a b c) (meets_is_the_contract _ _ _ _ _ _ _ H)) as [n Hn]. clear P.
  exists n. intros j m Hj. destruct (Hn j m Hj) as [H1 [H2 [H3 [H4 H5]]]]. clear Hn Hj.
  split; [exact H1 | split; [exact H2 | split; [exact H3 | split; [exact H4 |]]]].
  intros E. destruct (H5 E) as [W R]. clear - W R. generalize dependent (final_byte L (gmem m)). intros f W R. split; [| exact R].
  intros r q Hr Hq. assert (Hr' : 0 <= Z.of_nat r < sM int8_gemm_shape) by (cbn [int8_gemm_shape sM]; lia). assert (Hq' : 0 <= Z.of_nat q < sN int8_gemm_shape) by (cbn [int8_gemm_shape sN]; lia).
  specialize (W (Z.of_nat r) (Z.of_nat q) Hr' Hq'). rewrite product_is_the_source in W. exact W.
Qed.

(** ** The word is the sum itself                                      *)

(** 128 products of two signed bytes stay far inside 32 bits, so what C gets,
    read as a signed word, is the sum of the source and not only the same
    number modulo 2^32. *)
Definition signed32 (z : Z) : Z := if z <? 2147483648 then z else z - 4294967296.

Lemma an_entry_is_a_signed_byte : forall L gx gy gz a b c at_ r k, meets L gx gy gz a b c -> -128 <= matrix L at_ r k <= 127.
Proof.
  intros L gx gy gz a b c at_ r k H. unfold matrix, sbyte. destruct (l_mem L _) as [v |] eqn:E.
  - pose proof (m_bytes _ _ _ _ _ _ _ H _ _ E). destruct (Z.ltb_spec v 128); lia.
  - cbn. lia.
Qed.

Lemma a_short_sum_is_small : forall (f g : nat -> nat -> Z) r c, (forall i k, -128 <= f i k <= 127) -> (forall i k, -128 <= g i k <= 127) ->
  forall n, - (16384 * Z.of_nat n) <= X.sum_k (X.prod f g r c) n <= 16384 * Z.of_nat n.
Proof.
  intros f g r c F G n. induction n as [| n IH]; [cbn; lia |].
  change (X.sum_k (X.prod f g r c) (Datatypes.S n)) with (X.sum_k (X.prod f g r c) n + f r n * g c n).
  pose proof (F r n). pose proof (G c n). assert (-16384 <= f r n * g c n <= 16384) by nia. lia.
Qed.

Theorem without_a_split_c_is_the_sum_itself : forall L gx gy a b c, meets L gx gy 1 a b c -> forall r n,
  signed32 (should_be L 1 a b c r n) = X.sum_k (X.prod (matrix L a) (matrix L b) r n) 128.
Proof.
  intros L gx gy a b c H r n. unfold should_be. cbn [Z.eqb Pos.eqb]. rewrite Z.add_0_l.
  pose proof (a_short_sum_is_small (matrix L a) (matrix L b) r n (fun i k => an_entry_is_a_signed_byte _ _ _ _ _ _ _ a i k H) (fun i k => an_entry_is_a_signed_byte _ _ _ _ _ _ _ b i k H) 128) as B.
  revert B. generalize (X.sum_k (X.prod (matrix L a) (matrix L b) r n) 128). intros s B. unfold signed32, u32, two32.
  destruct (Z.lt_ge_cases s 0) as [N | N].
  - replace (s mod 4294967296) with (s + 4294967296); [destruct (Z.ltb_spec (s + 4294967296) 2147483648); lia |].
    apply (Z.mod_unique_pos _ _ (-1)); lia.
  - rewrite Z.mod_small by lia. destruct (Z.ltb_spec s 2147483648); lia.
Qed.

(** ** There are such launches                                         *)

Lemma memory_is_bytes : forall c0 x v, 0 <= c0 < 256 -> memory c0 x = Some v -> 0 <= v < 256.
Proof.
  intros c0 x v H. unfold memory. repeat match goal with |- context [if ?b then _ else _] => destruct b end; intros Q; inversion Q; subst; [apply Z.mod_pos_bound; lia | apply Z.mod_pos_bound; lia | exact H].
Qed.
Lemma memory_a : forall c0 i, 0 <= i < 8192 -> exists v, memory c0 (A_AT + i) = Some v.
Proof. intros c0 i H. unfold memory, A_AT. destruct (Z.leb_spec 65536 (65536 + i)), (Z.ltb_spec (65536 + i) (65536 + 64 * 128)); try lia. eexists. reflexivity. Qed.
Lemma memory_b : forall c0 i, 0 <= i < 4096 -> exists v, memory c0 (B_AT + i) = Some v.
Proof.
  intros c0 i H. unfold memory, A_AT, B_AT. destruct (Z.leb_spec 65536 (131072 + i)), (Z.ltb_spec (131072 + i) (65536 + 64 * 128)); try lia.
  destruct (Z.leb_spec 131072 (131072 + i)), (Z.ltb_spec (131072 + i) (131072 + 32 * 128)); try lia. eexists. reflexivity.
Qed.
Lemma memory_c : forall c0 i, 0 <= i < 8192 -> memory c0 (C_AT + i) = Some c0.
Proof.
  intros c0 i H. unfold memory, A_AT, B_AT, C_AT. destruct (Z.leb_spec 65536 (196608 + i)), (Z.ltb_spec (196608 + i) (65536 + 64 * 128)); try lia.
  destruct (Z.leb_spec 131072 (196608 + i)), (Z.ltb_spec (196608 + i) (131072 + 32 * 128)); try lia.
  destruct (Z.leb_spec 196608 (196608 + i)), (Z.ltb_spec (196608 + i) (196608 + 4 * 64 * 32)); try lia. reflexivity.
Qed.

Theorem some_launches_meet_it : forall gx gy gz c0,
  0 < gx -> 0 < gy -> 0 < gz -> gx * gy <= 4294967295 -> gz <= 4294967293 -> 0 <= c0 < 256 ->
  meets (fst (go int8_gemm (gx, gy, gz) 128 c0)) gx gy gz A_AT B_AT C_AT.
Proof.
  intros gx gy gz c0 X Y Z T W H.
  constructor; cbn [go fst l_grid l_block l_args l_mem l_shared_at l_shared_bytes]; try reflexivity; try (unfold A_AT, B_AT, C_AT; repeat split; (assumption || reflexivity || lia)).
  - intros x v. apply memory_is_bytes. exact H.
  - apply memory_a.
  - apply memory_b.
  - intros i Hi. exists c0. apply memory_c. exact Hi.
Qed.

(** So the launches of [Int8GemmPtxRuns.v] are not special: on every grid within
    the limits the same A and B give their product, in every order.  Written
    out for a launch that is far too big to run: 65,535 x 65,535 blocks, each
    tile's K shared by 1,000. *)
Corollary a_launch_too_big_to_run :
  exists n, forall j m, run_of int8_gemm (fst (go int8_gemm (65535, 65535, 1000) 128 0)) j
                          (start int8_gemm (fst (go int8_gemm (65535, 65535, 1000) 128 0))) m ->
    (j <= n)%nat /\ (forall t w, act int8_gemm (fst (go int8_gemm (65535, 65535, 1000) 128 0)) t m <> Faults w).
Proof.
  destruct (every_launch_gives_the_product _ _ _ _ _ _ _ (some_launches_meet_it 65535 65535 1000 0 ltac:(lia) ltac:(lia) ltac:(lia) ltac:(lia) ltac:(lia) ltac:(lia))) as [n H].
  exists n. intros j m R. destruct (H j m R) as [H1 [H2 _]]. split; assumption.
Qed.

(** ** Launches outside the contract                                   *)

(** The launch of [go int8_gemm (1, 1, 1) 128 165], with each part to choose,
    and what the one order of [run_launch] ends in. *)
Definition says (grid block : Z * Z * Z) (at_ bytes : Z) (args : list Z) (mem : Z -> option Z) : string :=
  match run_launch 50 5000 int8_gemm (mk_launch grid block at_ bytes args mem) with Ok _ => "an answer"%string | Bad w => w end.
Definition full : Z -> option Z := memory 165.
Definition without (x : Z) : Z -> option Z := fun y => if y =? x then None else full y.

(** Each breaks one condition of [meets], in the order they have there.  The
    three about the grid, the number of arguments and where shared memory is are
    refused before the first step ([PtxBlock.launch_ok]; it wants shared memory
    at a multiple of 128, where the theorem is content with 16). *)
Theorem each_condition_is_there_for_a_reason :
  [ says (0, 1, 1) (128, 1, 1) 0 32768 [A_AT; B_AT; C_AT] full;
    says (1, 1, 1) (64, 1, 1) 0 32768 [A_AT; B_AT; C_AT] full;
    says (1, 1, 1) (128, 2, 1) 0 32768 [A_AT; B_AT; C_AT] full;
    says (1, 1, 1) (128, 1, 1) 0 32768 [A_AT; B_AT] full;
    says (1, 1, 1) (128, 1, 1) 8 32768 [A_AT; B_AT; C_AT] full;
    says (1, 1, 1) (128, 1, 1) 0 32752 [A_AT; B_AT; C_AT] full;
    says (1, 1, 1) (128, 1, 1) 4294934544 32768 [A_AT; B_AT; C_AT] full;
    says (1, 1, 1) (128, 1, 1) 0 32768 [A_AT + 8; B_AT; C_AT] full;
    says (1, 1, 1) (128, 1, 1) 0 32768 [A_AT; B_AT + 8; C_AT] full;
    says (1, 1, 1) (128, 1, 1) 0 32768 [A_AT; B_AT; C_AT - 4] full;
    says (1, 1, 1) (128, 1, 1) 0 32768 [A_AT; B_AT; C_AT] (without (A_AT + 8191));
    says (1, 1, 1) (128, 1, 1) 0 32768 [A_AT; B_AT; C_AT] (without (B_AT + 4095));
    says (1, 1, 1) (128, 1, 1) 0 32768 [A_AT; B_AT; C_AT] (without (C_AT + 8191));
    says (1, 1, 1) (128, 1, 1) 0 32768 [A_AT; B_AT; A_AT] full;
    says (1, 1, 1) (128, 1, 1) 0 32768 [A_AT; C_AT; C_AT] full ]
  = [ "the kernel or its launch is not well formed"%string;
      "trap"%string;
      "trap"%string;
      "the kernel or its launch is not well formed"%string;
      "the kernel or its launch is not well formed"%string;
      "an address outside shared memory"%string;
      "the kernel or its launch is not well formed"%string;
      "a copy that is not aligned to 16 bytes"%string;
      "a copy that is not aligned to 16 bytes"%string;
      "a store that is not aligned"%string;
      "a load from global memory that is not there"%string;
      "a load from global memory that is not there"%string;
      "a store to global memory that is not there"%string;
      "a store to a global byte that was read"%string;
      "a store to a global byte that was read"%string ].
Proof. match goal with |- _ = ?r => vm_cast_no_check (eq_refl r) end. Qed.

(** ** The check refuses                                               *)

(** The last one is [int8_gemm] with a line changed to itself. *)
Theorem the_check_refuses_wrong_kernels :
  map (fun k => passes k int8_gemm_shape)
    [ changed is_barrier [];
      changed is_wait [Ins Always (CpWaitGroup 3)];
      changed is_split_test [Ins Always (Setp CNe 25 (R 41) (I 2))];
      changed is_wait [Ins Always (CpWaitGroup 2)] ]
  = [false; false; false; true].
Proof. vm_cast_no_check (eq_refl [false; false; false; true]). Qed.

(** M, N, K, the K tile, the threads and the stages, one by one. *)
Theorem the_check_refuses_wrong_shapes :
  forallb (fun S => negb (passes int8_gemm S))
    [ mk_shape 48 32 128 64 64 64 1 1 2 1 128 32768 4;
      mk_shape 64 40 128 64 64 64 1 1 2 1 128 32768 4;
      mk_shape 64 32 64 64 64 64 1 1 1 1 128 32768 4;
      mk_shape 64 32 160 64 64 64 1 1 3 1 128 32768 4;
      mk_shape 64 32 128 64 64 32 1 1 4 1 128 32768 4;
      mk_shape 64 32 128 64 64 64 1 1 2 1 64 32768 4;
      mk_shape 64 32 128 64 64 64 1 1 2 1 128 32768 3 ] = true.
Proof. vm_cast_no_check (eq_refl true). Qed.

Print Assumptions int8_gemm_passes.
Print Assumptions every_launch_gives_the_product.
Print Assumptions without_a_split_c_is_the_sum_itself.
Print Assumptions some_launches_meet_it.
Print Assumptions a_launch_too_big_to_run.
Print Assumptions each_condition_is_there_for_a_reason.
Print Assumptions the_check_refuses_wrong_kernels.
Print Assumptions the_check_refuses_wrong_shapes.
