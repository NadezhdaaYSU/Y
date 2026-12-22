(** * The emitted [exact_pv] PTX, run by [PtxSubset]'s semantics

    [ExactPvExact.v] reproduces two device measurements from a model written
    by hand ([v_index], [wrap32]).  This file runs the PTX itself: the term in
    [ExactPvPtx.v], which Coq has shown prints back to the emitted file byte
    for byte.  Each theorem is one thread of one launch, computed by
    [vm_compute] from [PtxSubset.run_thread]; nothing about the kernel is
    written here by hand except the inputs.

    - [the_ptx_reads_v0_twice_as_the_device_did]: the index-wrap case of
      [ExactPvExact.v] ([D = 2^30], [NV = 1], [P[t] = t + 1]).  The device
      answered 1, 1, 6, 6 at [T] = 3, 4, 5, 6; the PTX run here gives the
      same, and its trace shows [V[0]] loaded twice at [T = 5].
    - [the_ptx_computes_the_source_dot_product_here]: a small launch whose
      two outputs (one negative) equal [ExactPvExact.src_term]'s sum, the
      source meaning the capstone there is stated in.
    - [a_masked_store_writes_nothing]: a thread whose output index is not
      below [NO] stores nothing and leaves memory as it was.
    - [the_loop_bound_is_read_as_signed]: [T = -3] runs the loop zero times
      and stores 0.  Read as unsigned it would run about four billion times.

    These are single points.  Every launch that meets the contract is
    [ExactPvPtxLaunch.v]'s theorem; three of these four launches do not meet
    it, and what they show is that the semantics, on the real text, has the
    behaviour the device showed there too, including the wrong answer. *)

From Stdlib Require Import ZArith List String Bool Lia.
Require Import PtxSubset ExactPvPtx.
Require ExactPvExact.
Import ListNotations.

Module EP := ExactPvExact.

Local Open Scope Z_scope.

Definition P_BASE : Z := 4096.
Definition V_BASE : Z := 65536.
Definition OUT_BASE : Z := 131072.
Definition SENTINEL : Z := 165.

(** Byte [i] of [v], little-endian. *)
Definition le_byte (v i : Z) : Z := (v / 2 ^ (8 * i)) mod 256.

(** A memory holding [P] as 32-bit words, [V] as signed bytes and [nout]
    64-bit output words filled with [SENTINEL]; nothing else. *)
Definition layout (P V : list Z) (nout : Z) : Z -> option Z := fun a =>
  if (P_BASE <=? a) && (a <? P_BASE + 4 * Z.of_nat (List.length P)) then
    Some (le_byte (nth (Z.to_nat ((a - P_BASE) / 4)) P 0) ((a - P_BASE) mod 4))
  else if (V_BASE <=? a) && (a <? V_BASE + Z.of_nat (List.length V)) then
    Some (nth (Z.to_nat (a - V_BASE)) V 0 mod 256)
  else if (OUT_BASE <=? a) && (a <? OUT_BASE + 8 * nout) then Some SENTINEL
  else None.

Definition params (T D Q NP NV NO : Z) : string -> option Z := fun p =>
  if String.eqb p "P_0" then Some P_BASE
  else if String.eqb p "V_1" then Some V_BASE
  else if String.eqb p "Out_2" then Some OUT_BASE
  else if String.eqb p "T_3" then Some T
  else if String.eqb p "D_4" then Some D
  else if String.eqb p "Q_5" then Some Q
  else if String.eqb p "NP_6" then Some NP
  else if String.eqb p "NV_7" then Some NV
  else if String.eqb p "NO_8" then Some NO
  else None.

Definition out_word (r : result) (i : Z) : option Z :=
  match r with Finished s => load_bytes (mem s) (OUT_BASE + 8 * i) 8 | _ => None end.

Definition stores (r : result) : list event :=
  match r with
  | Finished s => filter (fun e => match e with Store _ _ _ => true | _ => false end) (events s)
  | _ => []
  end.

Definition loads_from (base : Z) (r : result) : list Z :=
  match r with
  | Finished s => flat_map (fun e => match e with Load a _ => if a =? base then [a] else [] | _ => [] end) (events s)
  | _ => []
  end.

Definition FUEL : nat := 2000.

(* ------------------------------------------------------------------ *)
(** ** The index wrap, as the device showed it                         *)
(* ------------------------------------------------------------------ *)

Definition wrap_case (T : Z) : result :=
  run_thread exact_pv
    (mk_env (params T 1073741824 1 T 1 1) (mk_thread 0 0 0))
    (layout (map (fun t => Z.of_nat t + 1) (seq 0 (Z.to_nat T))) [1] 1)
    FUEL.

Theorem the_ptx_reads_v0_twice_as_the_device_did :
  out_word (wrap_case 3) 0 = Some 1
  /\ out_word (wrap_case 4) 0 = Some 1
  /\ out_word (wrap_case 5) 0 = Some 6
  /\ out_word (wrap_case 6) 0 = Some 6
  /\ loads_from V_BASE (wrap_case 4) = [V_BASE]
  /\ loads_from V_BASE (wrap_case 5) = [V_BASE; V_BASE].
Proof. vm_compute. repeat split. Qed.

(** And it is the hand model's answer too, on the same inputs. *)
Theorem the_ptx_and_the_hand_model_agree_on_the_wrap :
  out_word (wrap_case 5) 0 = Some (EP.sum_upto EP.fixture_wrapped 5).
Proof. vm_compute. reflexivity. Qed.

(* ------------------------------------------------------------------ *)
(** ** An ordinary launch: the source's dot product                    *)
(* ------------------------------------------------------------------ *)

(** B = 1, Q = 1, T = 3, D = 2.  [V] holds -2 and -128, so both the sign
    extension and a negative total are exercised. *)
Definition SMALL_P : list Z := [3; 5; 7].
Definition SMALL_V : list Z := [1; -2; 3; 4; -128; 127].

Definition small_case (d : Z) : result :=
  run_thread exact_pv
    (mk_env (params 3 2 1 3 6 2) (mk_thread 0 0 d))
    (layout SMALL_P SMALL_V 2) FUEL.

Definition Pf (z : Z) : Z := nth (Z.to_nat z) SMALL_P 0.
Definition Vf (z : Z) : Z := nth (Z.to_nat z) SMALL_V 0.

(** The 64-bit pattern of a signed value. *)
Definition pattern64 (z : Z) : Z := z mod two64.

Theorem the_ptx_computes_the_source_dot_product_here :
  out_word (small_case 0) 0 = Some (pattern64 (EP.sum_upto (EP.src_term Pf Vf 0 0 1 3 2 0) 3))
  /\ out_word (small_case 1) 1 = Some (pattern64 (EP.sum_upto (EP.src_term Pf Vf 0 0 1 3 2 1) 3))
  /\ EP.sum_upto (EP.src_term Pf Vf 0 0 1 3 2 0) 3 = -878
  /\ EP.sum_upto (EP.src_term Pf Vf 0 0 1 3 2 1) 3 = 903.
Proof. vm_compute. repeat split. Qed.

(* ------------------------------------------------------------------ *)
(** ** The store mask and the loop bound                               *)
(* ------------------------------------------------------------------ *)

(** Thread [d = 1] with [NO = 1]: its output index 1 is not below [NO]. *)
Definition masked_case : result :=
  run_thread exact_pv
    (mk_env (params 3 2 1 3 6 1) (mk_thread 0 0 1))
    (layout SMALL_P SMALL_V 1) FUEL.

Definition finished (r : result) : bool := match r with Finished _ => true | _ => false end.

Theorem a_masked_store_writes_nothing :
  finished masked_case = true
  /\ stores masked_case = []
  /\ out_word masked_case 0 = Some (SENTINEL * 72340172838076673).
Proof. vm_compute. repeat split. Qed.

(** [T = -3], passed as its 32-bit pattern. *)
Definition negative_t_case : result :=
  run_thread exact_pv
    (mk_env (params (two32 - 3) 2 1 3 6 2) (mk_thread 0 0 0))
    (layout SMALL_P SMALL_V 2) FUEL.

Theorem the_loop_bound_is_read_as_signed :
  out_word negative_t_case 0 = Some 0
  /\ loads_from P_BASE negative_t_case = [].
Proof. vm_compute. split; reflexivity. Qed.

Print Assumptions the_ptx_reads_v0_twice_as_the_device_did.
Print Assumptions the_ptx_and_the_hand_model_agree_on_the_wrap.
Print Assumptions the_ptx_computes_the_source_dot_product_here.
Print Assumptions a_masked_store_writes_nothing.
Print Assumptions the_loop_bound_is_read_as_signed.
