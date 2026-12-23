(** * The emitted int8 GEMM, run by [PtxBlock]'s semantics

    The term in [Int8GemmPtx.v] is the emitted program (Coq has shown it prints
    back to the file byte for byte).  This file runs it on whole launches with
    [PtxBlock.run_launch]: every thread of every block, their shared memory,
    their copies and their barriers, computed by [vm_compute].  Nothing about
    the kernel is written here by hand except the inputs.

    The inputs are the kernel's own size, A 64 x 128 and B 32 x 128 signed
    bytes over the whole range, and what each run is compared with is
    [Int8GemmExact]'s statement of the source: C[r][c] is the sum over k of
    A[r][k] B[c][k].

    - [one_block_computes_the_product]: the launch the header names.
    - [k_split_over_two_blocks_computes_the_product]: [nctaid.z = 2] over a
      zeroed C, by atomic adds.  [a_split_launch_adds_to_what_c_held]: over a
      C that was not zeroed it adds to it, so the caller must zero it.
    - [a_block_with_no_tile_writes_nothing]: a grid with a block too many.
    - [a_short_block_traps].
    - Controls that the faults are real, each the same text with one line
      changed: without the first barrier ([without_a_barrier_it_faults]), and
      waiting for one copy group fewer ([waiting_for_too_little_it_faults]), a
      thread reads shared memory that nothing says is there yet, and the run
      is refused.  On a GPU such a kernel would often give the right answer.

    - [in_every_order_the_product_comes_out] and the two theorems after it: on
      the first three launches the answer does not depend on the order the
      threads take their steps in.  In every order no step faults, the launch
      ends, and C is the same product.  The runs above are one order each;
      [PtxBlockOrders.every_order_gives_the_answer] carries them to the rest.

    These are single launches with one pair of inputs.  The theorem for every
    launch is [Int8GemmPtxLaunch.every_launch_gives_the_product].

    Used by: [Int8GemmPtxLaunch.v].
    Gates:  tests/proofs_are_checked.rs *)

From Stdlib Require Import ZArith List String Bool Lia.
Require Import PtxBlock PtxBlockOrders Int8GemmPtx.
Require Int8GemmExact.
Import ListNotations.

Module X := Int8GemmExact.

Local Open Scope Z_scope.

Definition A_AT : Z := 65536.
Definition B_AT : Z := 131072.
Definition C_AT : Z := 196608.

(** Entries that take every signed byte value, -128 and 127 included. *)
Definition A (r k : nat) : Z :=
  (37 * Z.of_nat r + 91 * Z.of_nat k + 5 * (Z.of_nat r * Z.of_nat k)) mod 256 - 128.
Definition B (c k : nat) : Z :=
  (113 * Z.of_nat c + 59 * Z.of_nat k + 11 * (Z.of_nat c * Z.of_nat k) + 64) mod 256 - 128.

Definition memory (c0 : Z) : Z -> option Z := fun a =>
  if (A_AT <=? a) && (a <? A_AT + 64 * 128) then
    Some (A (Z.to_nat ((a - A_AT) / 128)) (Z.to_nat ((a - A_AT) mod 128)) mod 256)
  else if (B_AT <=? a) && (a <? B_AT + 32 * 128) then
    Some (B (Z.to_nat ((a - B_AT) / 128)) (Z.to_nat ((a - B_AT) mod 128)) mod 256)
  else if (C_AT <=? a) && (a <? C_AT + 4 * 64 * 32) then Some c0
  else None.

Definition go (k : kernel) (grid : Z * Z * Z) (threads c0 : Z) : launch * res machine :=
  let L := mk_launch grid (threads, 1, 1) 0 32768 [A_AT; B_AT; C_AT] (memory c0) in
  (L, run_launch 50 5000 k L).

(** The 32-bit word at C[r][c] when the launch is over. *)
Definition word (L : launch) (gl : tree gcell) (r c : nat) : option Z :=
  let a := C_AT + 4 * (Z.of_nat r * 32 + Z.of_nat c) in
  match final_byte L gl a, final_byte L gl (a + 1), final_byte L gl (a + 2), final_byte L gl (a + 3) with
  | Some x, Some y, Some z, Some w => Some (of_bytes [x; y; z; w])
  | _, _, _, _ => None
  end.

(** The source: the sum of products over all of K, plus what C started with. *)
Definition source (start : Z) (r c : nat) : Z := u32 (start + X.sum_k (X.prod A B r c) 128).

Definition every_output (f : nat -> nat -> bool) : bool :=
  forallb (fun r => forallb (fun c => f r c) (seq 0 32)) (seq 0 64).

Definition gives (start : Z) (r : launch * res machine) : bool :=
  match r with
  | (L, Ok m) =>
      every_output (fun i j => match word L (gmem m) i j with
                               | Some v => v =? source start i j
                               | None => false
                               end)
  | _ => false
  end.

Definition refused (r : launch * res machine) : string :=
  match snd r with Ok _ => "not refused"%string | Bad w => w end.

(** The inputs are not a special case: both signs, both ends of the range,
    and outputs of both signs. *)
Definition some_entry (f : nat -> nat -> Z) (rows : nat) (v : Z) : bool :=
  existsb (fun r => existsb (fun k => f r k =? v) (seq 0 128)) (seq 0 rows).

Theorem the_inputs_span_the_range :
  some_entry A 64 (-128) && some_entry A 64 127 && some_entry B 32 (-128) && some_entry B 32 127
  && existsb (fun c => X.sum_k (X.prod A B 1 c) 128 <? 0) (seq 0 32)
  && existsb (fun c => 0 <? X.sum_k (X.prod A B 1 c) 128) (seq 0 32) = true.
Proof. vm_cast_no_check (eq_refl true). Qed.

(** ** Launches that end well                                          *)

(** C starts with 165 in every byte, so an output nothing wrote is seen. *)
Theorem one_block_computes_the_product : gives 0 (go int8_gemm (1, 1, 1) 128 165) = true.
Proof. vm_cast_no_check (eq_refl true). Qed.

Theorem k_split_over_two_blocks_computes_the_product :
  gives 0 (go int8_gemm (1, 1, 2) 128 0) = true.
Proof. vm_cast_no_check (eq_refl true). Qed.

(** Every word of C starts as 0x01010101 = 16843009, and stays in the sum. *)
Theorem a_split_launch_adds_to_what_c_held :
  gives 16843009 (go int8_gemm (1, 1, 2) 128 1) = true.
Proof. vm_cast_no_check (eq_refl true). Qed.

(** Two blocks side by side: the kernel has one tile, so the second block
    ends at once and C is what one block leaves. *)
Theorem a_block_with_no_tile_writes_nothing : gives 0 (go int8_gemm (2, 1, 1) 128 165) = true.
Proof. vm_cast_no_check (eq_refl true). Qed.

(** ** Launches that are refused                                       *)

Theorem a_short_block_traps : refused (go int8_gemm (1, 1, 1) 64 165) = "trap"%string.
Proof. vm_compute. reflexivity. Qed.

(** The kernel with its first line that satisfies [f] replaced by [new]. *)
Fixpoint change_first (f : op -> bool) (new : list line) (body : list line) : list line :=
  match body with
  | [] => []
  | Ins g o :: rest => if f o then new ++ rest else Ins g o :: change_first f new rest
  | l :: rest => l :: change_first f new rest
  end.

Definition changed (f : op -> bool) (new : list line) : kernel :=
  mk_kernel (k_version int8_gemm) (k_target int8_gemm) (k_address_size int8_gemm) (k_shared int8_gemm)
    (k_name int8_gemm) (k_params int8_gemm) (k_notes int8_gemm) (k_maxnreg int8_gemm) (k_decls int8_gemm)
    (change_first f new (k_body int8_gemm)).

Definition is_barrier (o : op) : bool := match o with BarSync => true | _ => false end.
Definition is_wait (o : op) : bool := match o with CpWaitGroup _ => true | _ => false end.
Definition is_split_test (o : op) : bool := match o with Setp CNe 25 _ _ => true | _ => false end.

(** The copies have landed, but the threads that read them have not met the
    threads that made them. *)
Theorem without_a_barrier_it_faults :
  refused (go (changed is_barrier []) (1, 1, 1) 128 165)
  = "a shared byte is read that another thread wrote since the last barrier"%string.
Proof. vm_compute. reflexivity. Qed.

(** One group more is left in flight, and it is the one the block reads. *)
Theorem waiting_for_too_little_it_faults :
  refused (go (changed is_wait [Ins Always (CpWaitGroup 3)]) (1, 1, 1) 128 165)
  = "a shared byte is read before its copy was waited for"%string.
Proof. vm_compute. reflexivity. Qed.

(** A split launch whose blocks store instead of adding. *)
Theorem storing_a_split_launch_faults :
  refused (go (changed is_split_test [Ins Always (Setp CNe 25 (R 41) (I 2))]) (1, 1, 2) 128 0)
  = "two threads store to one global byte"%string.
Proof. vm_compute. reflexivity. Qed.

(** The same three changes with nothing changed: [changed] itself is sound. *)
Theorem changing_a_line_to_itself_changes_nothing :
  changed is_wait [Ins Always (CpWaitGroup 2)] = int8_gemm.
Proof. vm_compute. reflexivity. Qed.

(** What a run here ends in, the machine's own steps can reach, and the launch
    is over there. *)
Corollary a_run_is_an_order_of_the_machine : forall k grid threads c0 m,
  snd (go k grid threads c0) = Ok m ->
  msteps k (fst (go k grid threads c0)) (start k (fst (go k grid threads c0))) m
  /\ ended m = true.
Proof.
  intros k grid threads c0 m H. unfold go in *. cbn [fst snd] in *.
  exact (the_runner_only_takes_steps _ _ _ _ _ H).
Qed.

(** ** The same launches in every order                                *)

(** [L] gives the product whatever order its steps come in: wherever a run of
    the machine's steps has got to, no step from there faults, and there is one
    that goes on unless the launch is over; it takes no more than [n] steps;
    and when it is over, C is the product (over what it started with). *)
Definition gives_in_every_order (k : kernel) (L : launch) (from : Z) : Prop :=
  exists n, forall j m, run_of k L j (start k L) m ->
    (j <= n)%nat
    /\ (forall a w, act k L a m <> Faults w)
    /\ (ended m = false -> exists a m', act k L a m = Moved m')
    /\ (ended m = true -> gives from (L, Ok m) = true).

Lemma one_order_is_enough : forall k grid threads c0 from,
  gives from (go k grid threads c0) = true ->
  gives_in_every_order k (fst (go k grid threads c0)) from.
Proof.
  intros k grid threads c0 from H. unfold go in *. cbn [fst] in *.
  match type of H with gives _ (?L, _) = true => set (l := L) in * end.
  destruct (run_launch 50 5000 k l) as [mE | w] eqn:E; [| discriminate H].
  destruct (every_order_gives_the_answer _ _ _ _ _ E) as [n Hn]. exists n. intros j m Hj.
  destruct (Hn j m Hj) as [H1 [H2 [_ [H3 H4]]]].
  split; [exact H1 | split; [exact H2 | split; [exact H4 |]]].
  intros Em. destruct (H3 Em) as [_ Same]. rewrite <- H. unfold gives.
  unfold every_output.
  assert (Ex : forall T (f g : T -> bool) l, (forall x, f x = g x) -> forallb f l = forallb g l).
  { intros T f g ls Hfg. induction ls as [| x ls IH]; cbn; [reflexivity | rewrite Hfg, IH; reflexivity]. }
  apply Ex. intros r. apply Ex. intros c. unfold word. rewrite !Same. reflexivity.
Qed.

Theorem in_every_order_the_product_comes_out :
  gives_in_every_order int8_gemm (fst (go int8_gemm (1, 1, 1) 128 165)) 0.
Proof. exact (one_order_is_enough _ _ _ _ _ one_block_computes_the_product). Qed.

Theorem in_every_order_two_blocks_share_k :
  gives_in_every_order int8_gemm (fst (go int8_gemm (1, 1, 2) 128 0)) 0.
Proof. exact (one_order_is_enough _ _ _ _ _ k_split_over_two_blocks_computes_the_product). Qed.

Theorem in_every_order_a_split_launch_adds :
  gives_in_every_order int8_gemm (fst (go int8_gemm (1, 1, 2) 128 1)) 16843009.
Proof. exact (one_order_is_enough _ _ _ _ _ a_split_launch_adds_to_what_c_held). Qed.

Print Assumptions the_inputs_span_the_range.
Print Assumptions one_block_computes_the_product.
Print Assumptions k_split_over_two_blocks_computes_the_product.
Print Assumptions a_split_launch_adds_to_what_c_held.
Print Assumptions a_block_with_no_tile_writes_nothing.
Print Assumptions a_short_block_traps.
Print Assumptions without_a_barrier_it_faults.
Print Assumptions waiting_for_too_little_it_faults.
Print Assumptions storing_a_split_launch_faults.
Print Assumptions changing_a_line_to_itself_changes_nothing.
Print Assumptions a_run_is_an_order_of_the_machine.
Print Assumptions one_order_is_enough.
Print Assumptions in_every_order_the_product_comes_out.
Print Assumptions in_every_order_two_blocks_share_k.
Print Assumptions in_every_order_a_split_launch_adds.
