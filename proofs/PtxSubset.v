(** * A small PTX subset: its syntax, a printer, and what one thread does

    [ExactPvExact.v] proves a hand-written MODEL of [exact_pv]'s PTX: [p_index],
    [v_index], [mload] and [wacc] were read off the emitted text by a person.
    What tied that model to the text was a review pinned by a hash
    ([tools/ptxas_tval/exact_pv_subject.py]).  This file is where the machine
    check that replaced the review starts; [ExactPvPtxLaunch.v] is where it
    ends, with a theorem about the text for every launch that meets its
    contract.

    - [kernel] is the syntax of the PTX forms [exact_pv] uses, and no more.
    - [print_kernel] writes a [kernel] as PTX text.  [ExactPvPtx.v] proves that
      printing its [kernel] gives the emitted file BYTE FOR BYTE.  So the
      program that read the file into Coq ([src/ptx_coq.rs]) is not trusted: a
      wrong reading prints different bytes and that proof fails.
    - [step] and [run] say what ONE thread does, instruction by instruction,
      following the PTX ISA.  [ExactPvPtxRuns.v] runs the real [exact_pv] text
      with them.

    ** What is trusted HERE, and how each part is checked

    - That [ptxas] reads [print_kernel k] as [k].  [wf_kernel] keeps names to
      plain identifiers, labels to [$name], comments to one line and
      immediates to [0 .. 2^31), so no printed line can be read two ways.
      The rest is the PTX grammar of these forms.
    - That each instruction does what [exec] says.  This is the PTX ISA's
      definition written down; it is CHECKED against the GPU, instruction by
      instruction and on the whole kernel, by [tools/ptx_coq/] (the record is
      [docs/verification/ptx_semantics_2026-12-21/README.md]), not proved.
    - One thread only.  Nothing in this file is about other threads,
      barriers, or memory another thread writes; [PtxThreads.v] is.

    ** Fail-closed choices

    A register read before it is written, a predicate read before it is set,
    a load or store at an address the memory does not hold, a misaligned
    access, a parameter that is missing or out of range, and a branch to a
    label that does not exist all end the run in [Failed].  A proof that a
    run ends in [Finished] therefore also proves none of them happens.
    Falling off the end of the body is [Exit]: [exact_pv] has no [ret]. *)

From Stdlib Require Import ZArith List String Ascii Bool Lia.
Import ListNotations.

(* ------------------------------------------------------------------ *)
(** ** Syntax                                                          *)
(* ------------------------------------------------------------------ *)

(** The special registers [exact_pv] reads. *)
Inductive sreg := CtaidX | CtaidY | TidX.

(** A 32-bit source: a [%r] register, an immediate, or a special register.
    [wf_kernel] allows a special register only as the source of [mov.u32]. *)
Inductive src32 := Reg32 (n : nat) | Imm32 (k : Z) | Sreg (s : sreg).

(** The type suffix of a 32-bit and of a 64-bit integer instruction. *)
Inductive ity := S32 | U32.
Inductive lty := S64 | U64.

(** The comparisons of [setp]; named [C..] because [Eq], [Lt] and [Gt] are
    already Coq's [comparison]. *)
Inductive cmp := CEq | CNe | CLt | CLe | CGt | CGe.

(** One instruction, by its printed form.  [%r] registers are 32-bit, [%rd]
    64-bit and [%p] predicates; [wf_kernel] checks the declarations agree. *)
Inductive op :=
| LdParamU64 (d : nat) (p : string)          (* ld.param.u64 %rd<d>, [p];  *)
| LdParamU32 (d : nat) (p : string)          (* ld.param.u32 %r<d>, [p];   *)
| MovU32 (d : nat) (a : src32)               (* mov.u32 %r<d>, a;          *)
| MovU64 (d s : nat)                         (* mov.u64 %rd<d>, %rd<s>;    *)
| Add32 (t : ity) (d : nat) (a b : src32)    (* add.{s32,u32}              *)
| MulLo32 (t : ity) (d : nat) (a b : src32)  (* mul.lo.{s32,u32}           *)
| Add64 (t : lty) (d a b : nat)              (* add.{s64,u64}, registers   *)
| MulLo64 (t : lty) (d a b : nat)            (* mul.lo.{s64,u64}           *)
| ShlB64 (d a : nat) (b : src32)             (* shl.b64 %rd, %rd, b        *)
| CvtS64S32 (d s : nat)                      (* cvt.s64.s32 %rd, %r        *)
| CvtU64U32 (d s : nat)                      (* cvt.u64.u32 %rd, %r        *)
| Setp32 (c : cmp) (t : ity) (p : nat) (a b : src32)  (* setp.c.t %p, a, b *)
| AndPred (d a b : nat)                      (* and.pred %p, %p, %p        *)
| LdGlobalU32 (d a : nat)                    (* ld.global.u32 %r, [%rd];   *)
| LdGlobalS8 (d a : nat)                     (* ld.global.s8 %r, [%rd];    *)
| StGlobalU64 (a v : nat)                    (* st.global.u64 [%rd], %rd;  *)
| Bra (l : string).                          (* bra l;                     *)

(** [@%p] and [@!%p]. *)
Inductive guard := Always | GIf (p : nat) | GIfNot (p : nat).

(** A line of the body: an instruction, a label, or a [//] comment. *)
Inductive line := Ins (g : guard) (o : op) | Label (l : string) | Note (c : string).

Inductive pty := PU64 | PB32.

(** A register declaration.  Each constructor fixes BOTH the type and the
    name prefix it prints ([.reg .b32 %r<n>;] and so on), so the syntax
    cannot declare [%r] as 64-bit. *)
Inductive decl := DeclB32 (n : nat) | DeclF32 (n : nat) | DeclB64 (n : nat) | DeclPred (n : nat).

Record kernel := mk_kernel {
  k_version : nat * nat;
  k_target : string;
  k_address_size : nat;
  k_name : string;
  k_params : list (pty * string);
  k_notes : list string;      (* [//] lines between the parameters and the body *)
  k_maxnreg : option nat;
  k_decls : list decl;
  k_body : list line
}.

(* ------------------------------------------------------------------ *)
(** ** The printer                                                     *)
(* ------------------------------------------------------------------ *)

Local Open Scope string_scope.

Definition nl : string := String (ascii_of_nat 10) EmptyString.

(** Decimal digits of a non-negative [Z].  The fuel is the number of digits
    allowed; [wf_kernel] keeps every printed number far below [10^40]. *)
Fixpoint digits (fuel : nat) (n : Z) (acc : string) : string :=
  match fuel with
  | O => acc
  | S f =>
      let acc' := String (ascii_of_nat (48 + Z.to_nat (Z.modulo n 10))) acc in
      if Z.ltb n 10 then acc' else digits f (Z.div n 10) acc'
  end.

Definition zstr (n : Z) : string :=
  if Z.ltb n 0 then "-" ++ digits 40 (Z.opp n) "" else digits 40 n "".

Definition nstr (n : nat) : string := zstr (Z.of_nat n).

Definition reg32 (n : nat) : string := "%r" ++ nstr n.
Definition reg64 (n : nat) : string := "%rd" ++ nstr n.
Definition regp (n : nat) : string := "%p" ++ nstr n.

Definition sreg_str (s : sreg) : string :=
  match s with CtaidX => "%ctaid.x" | CtaidY => "%ctaid.y" | TidX => "%tid.x" end.

Definition src32_str (a : src32) : string :=
  match a with Reg32 n => reg32 n | Imm32 k => zstr k | Sreg s => sreg_str s end.

Definition ity_str (t : ity) : string := match t with S32 => "s32" | U32 => "u32" end.
Definition lty_str (t : lty) : string := match t with S64 => "s64" | U64 => "u64" end.

Definition cmp_str (c : cmp) : string :=
  match c with
  | CEq => "eq" | CNe => "ne" | CLt => "lt" | CLe => "le" | CGt => "gt" | CGe => "ge"
  end.

Definition op_str (o : op) : string :=
  match o with
  | LdParamU64 d p => "ld.param.u64 " ++ reg64 d ++ ", [" ++ p ++ "];"
  | LdParamU32 d p => "ld.param.u32 " ++ reg32 d ++ ", [" ++ p ++ "];"
  | MovU32 d a => "mov.u32 " ++ reg32 d ++ ", " ++ src32_str a ++ ";"
  | MovU64 d s => "mov.u64 " ++ reg64 d ++ ", " ++ reg64 s ++ ";"
  | Add32 t d a b =>
      "add." ++ ity_str t ++ " " ++ reg32 d ++ ", " ++ src32_str a ++ ", " ++ src32_str b ++ ";"
  | MulLo32 t d a b =>
      "mul.lo." ++ ity_str t ++ " " ++ reg32 d ++ ", " ++ src32_str a ++ ", " ++ src32_str b ++ ";"
  | Add64 t d a b =>
      "add." ++ lty_str t ++ " " ++ reg64 d ++ ", " ++ reg64 a ++ ", " ++ reg64 b ++ ";"
  | MulLo64 t d a b =>
      "mul.lo." ++ lty_str t ++ " " ++ reg64 d ++ ", " ++ reg64 a ++ ", " ++ reg64 b ++ ";"
  | ShlB64 d a b => "shl.b64 " ++ reg64 d ++ ", " ++ reg64 a ++ ", " ++ src32_str b ++ ";"
  | CvtS64S32 d s => "cvt.s64.s32 " ++ reg64 d ++ ", " ++ reg32 s ++ ";"
  | CvtU64U32 d s => "cvt.u64.u32 " ++ reg64 d ++ ", " ++ reg32 s ++ ";"
  | Setp32 c t p a b =>
      "setp." ++ cmp_str c ++ "." ++ ity_str t ++ " " ++ regp p ++ ", "
        ++ src32_str a ++ ", " ++ src32_str b ++ ";"
  | AndPred d a b => "and.pred " ++ regp d ++ ", " ++ regp a ++ ", " ++ regp b ++ ";"
  | LdGlobalU32 d a => "ld.global.u32 " ++ reg32 d ++ ", [" ++ reg64 a ++ "];"
  | LdGlobalS8 d a => "ld.global.s8 " ++ reg32 d ++ ", [" ++ reg64 a ++ "];"
  | StGlobalU64 a v => "st.global.u64 [" ++ reg64 a ++ "], " ++ reg64 v ++ ";"
  | Bra l => "bra " ++ l ++ ";"
  end.

Definition guard_str (g : guard) : string :=
  match g with Always => "" | GIf p => "@" ++ regp p ++ " " | GIfNot p => "@!" ++ regp p ++ " " end.

Definition line_str (l : line) : string :=
  match l with
  | Ins g o => "    " ++ guard_str g ++ op_str o
  | Label x => "    " ++ x ++ ":"
  | Note c => "    // " ++ c
  end.

Definition pty_str (t : pty) : string := match t with PU64 => "u64" | PB32 => "b32" end.

Definition param_str (p : pty * string) : string :=
  "    .param ." ++ pty_str (fst p) ++ " " ++ snd p.

(** Every parameter line but the last ends in a comma. *)
Fixpoint params_lines (ps : list (pty * string)) : list string :=
  match ps with
  | [] => []
  | [p] => [param_str p]
  | p :: rest => (param_str p ++ ",") :: params_lines rest
  end.

Definition decl_str (d : decl) : string :=
  match d with
  | DeclB32 n => "    .reg .b32 %r<" ++ nstr n ++ ">;"
  | DeclF32 n => "    .reg .f32 %f<" ++ nstr n ++ ">;"
  | DeclB64 n => "    .reg .b64 %rd<" ++ nstr n ++ ">;"
  | DeclPred n => "    .reg .pred %p<" ++ nstr n ++ ">;"
  end.

Fixpoint unlines (ls : list string) : string :=
  match ls with [] => "" | l :: rest => l ++ nl ++ unlines rest end.

Definition kernel_lines (k : kernel) : list string :=
  [".version " ++ nstr (fst (k_version k)) ++ "." ++ nstr (snd (k_version k));
   ".target " ++ k_target k;
   ".address_size " ++ nstr (k_address_size k);
   "";
   ".visible .entry " ++ k_name k ++ "("]
  ++ params_lines (k_params k)
  ++ [")"]
  ++ map (fun c => "    // " ++ c) (k_notes k)
  ++ match k_maxnreg k with Some n => [".maxnreg " ++ nstr n] | None => [] end
  ++ ["{"]
  ++ map decl_str (k_decls k)
  ++ [""]
  ++ map line_str (k_body k)
  ++ ["}"].

Definition print_kernel (k : kernel) : string := unlines (kernel_lines k).

(* ------------------------------------------------------------------ *)
(** ** Well-formedness: what makes the printed text unambiguous        *)
(* ------------------------------------------------------------------ *)

Definition is_digit (c : ascii) : bool :=
  let n := nat_of_ascii c in Nat.leb 48 n && Nat.leb n 57.
Definition is_alpha (c : ascii) : bool :=
  let n := nat_of_ascii c in (Nat.leb 65 n && Nat.leb n 90) || (Nat.leb 97 n && Nat.leb n 122).
Definition is_under (c : ascii) : bool := Nat.eqb (nat_of_ascii c) 95.

Fixpoint all_chars (f : ascii -> bool) (s : string) : bool :=
  match s with EmptyString => true | String c rest => f c && all_chars f rest end.

(** A plain identifier: a letter or [_], then letters, digits and [_]. *)
Definition ident (s : string) : bool :=
  match s with
  | EmptyString => false
  | String c rest =>
      (is_alpha c || is_under c) && all_chars (fun x => is_alpha x || is_digit x || is_under x) rest
  end.

(** A label: [$] then one or more letters, digits and [_]. *)
Definition label_name (s : string) : bool :=
  match s with
  | String c rest =>
      Nat.eqb (nat_of_ascii c) 36 && negb (String.eqb rest "")
      && all_chars (fun x => is_alpha x || is_digit x || is_under x) rest
  | EmptyString => false
  end.

(** Comment text stays on its line: no control character, no DEL. *)
Definition one_line (s : string) : bool :=
  all_chars (fun c => Nat.leb 32 (nat_of_ascii c) && negb (Nat.eqb (nat_of_ascii c) 127)) s.

Definition imm_ok (k : Z) : bool := Z.leb 0 k && Z.ltb k 2147483648.

Fixpoint count_decl (f : decl -> option nat) (ds : list decl) : list nat :=
  match ds with [] => [] | d :: rest =>
    match f d with Some n => n :: count_decl f rest | None => count_decl f rest end end.

(** The declared count of a register class, if declared exactly once. *)
Definition declared (f : decl -> option nat) (k : kernel) : option nat :=
  match count_decl f (k_decls k) with [n] => Some n | _ => None end.

Definition n32 := declared (fun d => match d with DeclB32 n => Some n | _ => None end).
Definition n64 := declared (fun d => match d with DeclB64 n => Some n | _ => None end).
Definition npr := declared (fun d => match d with DeclPred n => Some n | _ => None end).
Definition nf32 := declared (fun d => match d with DeclF32 n => Some n | _ => None end).

Definition below (lim : option nat) (n : nat) : bool :=
  match lim with Some m => Nat.ltb n m | None => false end.

Definition src_ok (k : kernel) (a : src32) : bool :=
  match a with Reg32 n => below (n32 k) n | Imm32 z => imm_ok z | Sreg _ => false end.

Definition has_param (k : kernel) (t : pty) (p : string) : bool :=
  existsb (fun q => (match fst q, t with PU64, PU64 | PB32, PB32 => true | _, _ => false end)
                    && String.eqb (snd q) p) (k_params k).

Fixpoint labels (body : list line) : list string :=
  match body with [] => [] | Label l :: rest => l :: labels rest | _ :: rest => labels rest end.

Fixpoint nodup_str (ls : list string) : bool :=
  match ls with [] => true | l :: rest => negb (existsb (String.eqb l) rest) && nodup_str rest end.

Definition op_ok (k : kernel) (o : op) : bool :=
  let r := below (n32 k) in let rd := below (n64 k) in let p := below (npr k) in
  match o with
  | LdParamU64 d x => rd d && has_param k PU64 x
  | LdParamU32 d x => r d && has_param k PB32 x
  | MovU32 d a => r d && (match a with Sreg _ => true | _ => src_ok k a end)
  | MovU64 d s => rd d && rd s
  | Add32 _ d a b | MulLo32 _ d a b => r d && src_ok k a && src_ok k b
  | Add64 _ d a b | MulLo64 _ d a b => rd d && rd a && rd b
  | ShlB64 d a b => rd d && rd a && src_ok k b
  | CvtS64S32 d s | CvtU64U32 d s => rd d && r s
  | Setp32 _ _ q a b => p q && src_ok k a && src_ok k b
  | AndPred d a b => p d && p a && p b
  | LdGlobalU32 d a | LdGlobalS8 d a => r d && rd a
  | StGlobalU64 a v => rd a && rd v
  | Bra l => existsb (String.eqb l) (labels (k_body k))
  end.

Definition guard_ok_wf (k : kernel) (g : guard) : bool :=
  match g with Always => true | GIf q | GIfNot q => below (npr k) q end.

Definition line_ok (k : kernel) (l : line) : bool :=
  match l with
  | Ins g o => guard_ok_wf k g && op_ok k o
  | Label x => label_name x
  | Note c => one_line c
  end.

Definition decl_ok (k : kernel) : bool :=
  (* each class at most once; the f32 class is declared but never used *)
  let once f := match count_decl f (k_decls k) with [] | [_] => true | _ => false end in
  once (fun d => match d with DeclB32 n => Some n | _ => None end)
  && once (fun d => match d with DeclB64 n => Some n | _ => None end)
  && once (fun d => match d with DeclPred n => Some n | _ => None end)
  && once (fun d => match d with DeclF32 n => Some n | _ => None end).

Definition wf_kernel (k : kernel) : bool :=
  Nat.eqb (k_address_size k) 64
  && ident (k_name k)
  && all_chars (fun c => is_alpha c || is_digit c || is_under c) (k_target k)
  && negb (String.eqb (k_target k) "")
  && forallb (fun q => ident (snd q)) (k_params k)
  && nodup_str (map snd (k_params k))
  && forallb one_line (k_notes k)
  && decl_ok k
  && nodup_str (labels (k_body k))
  && forallb (line_ok k) (k_body k).

Local Close Scope string_scope.

(* ------------------------------------------------------------------ *)
(** ** One thread's semantics                                          *)
(* ------------------------------------------------------------------ *)

Local Open Scope Z_scope.

Definition two32 : Z := 4294967296.
Definition two64 : Z := 18446744073709551616.
Definition u32 (z : Z) : Z := z mod two32.
Definition u64 (z : Z) : Z := z mod two64.

(** The signed reading of a 32-bit pattern. *)
Definition sgn32 (z : Z) : Z := if z <? 2147483648 then z else z - two32.

(** A memory access the thread made: its address, its size in bytes, and
    for a store the value written. *)
Inductive event := Load (addr size : Z) | Store (addr size value : Z).

Record thread := mk_thread { ctaid_x : Z; ctaid_y : Z; tid_x : Z }.

(** What a launch gives a thread: its parameters and its coordinates. *)
Record env := mk_env { e_param : string -> option Z; e_thread : thread }.

(** Registers hold bit patterns: a [%r] value is in [0, 2^32), a [%rd] value
    in [0, 2^64).  [None] means not yet written.  [mem] maps an address to
    the byte it holds, [None] where the memory holds nothing.  [events] is
    newest first. *)
Record state := mk_state {
  pc : nat;
  r32 : nat -> option Z;
  r64 : nat -> option Z;
  prd : nat -> option bool;
  mem : Z -> option Z;
  events : list event
}.

Definition upd {A : Type} (f : nat -> option A) (n : nat) (v : A) : nat -> option A :=
  fun k => if Nat.eqb k n then Some v else f k.

Definition bump (s : state) : state :=
  mk_state (S (pc s)) (r32 s) (r64 s) (prd s) (mem s) (events s).
Definition w32 (s : state) (d : nat) (v : Z) : state :=
  mk_state (S (pc s)) (upd (r32 s) d v) (r64 s) (prd s) (mem s) (events s).
Definition w64 (s : state) (d : nat) (v : Z) : state :=
  mk_state (S (pc s)) (r32 s) (upd (r64 s) d v) (prd s) (mem s) (events s).
Definition wp (s : state) (d : nat) (v : bool) : state :=
  mk_state (S (pc s)) (r32 s) (r64 s) (upd (prd s) d v) (mem s) (events s).
Definition jump (s : state) (i : nat) : state :=
  mk_state i (r32 s) (r64 s) (prd s) (mem s) (events s).

Definition sreg_val (t : thread) (x : sreg) : Z :=
  u32 (match x with CtaidX => ctaid_x t | CtaidY => ctaid_y t | TidX => tid_x t end).

Definition val32 (e : env) (s : state) (a : src32) : option Z :=
  match a with
  | Reg32 n => r32 s n
  | Imm32 k => Some k
  | Sreg x => Some (sreg_val (e_thread e) x)
  end.

(** The little-endian value of [n] bytes from [a]; [None] if any is absent. *)
Fixpoint load_bytes (m : Z -> option Z) (a : Z) (n : nat) : option Z :=
  match n with
  | O => Some 0
  | S k =>
      match m a, load_bytes m (a + 1) k with
      | Some b, Some rest => Some (b + 256 * rest)
      | _, _ => None
      end
  end.

Fixpoint store_bytes (m : Z -> option Z) (a : Z) (n : nat) (v : Z) : Z -> option Z :=
  match n with
  | O => m
  | S k => store_bytes (fun x => if x =? a then Some (v mod 256) else m x) (a + 1) k (v / 256)
  end.

Definition cmp_holds (c : cmp) (x y : Z) : bool :=
  match c with
  | CEq => x =? y | CNe => negb (x =? y)
  | CLt => x <? y | CLe => x <=? y
  | CGt => y <? x | CGe => y <=? x
  end.

(** [setp.c.s32] compares the signed readings, [setp.c.u32] the patterns. *)
Definition setp_val (c : cmp) (t : ity) (x y : Z) : bool :=
  match t with S32 => cmp_holds c (sgn32 x) (sgn32 y) | U32 => cmp_holds c x y end.

(** [ld.s8] into a 32-bit register sign-extends the byte to 32 bits. *)
Definition sext8 (b : Z) : Z := if b <? 128 then b else b + (two32 - 256).

Fixpoint label_at (l : string) (body : list line) (i : nat) : option nat :=
  match body with
  | [] => None
  | Label l' :: rest => if String.eqb l l' then Some i else label_at l rest (S i)
  | _ :: rest => label_at l rest (S i)
  end.

Inductive outcome := Next (s : state) | Exit (s : state) | Fault (why : string).

Definition in_range (v lim : Z) : bool := (0 <=? v) && (v <? lim).

(** A load of [n] bytes at [a]: aligned to [n], every byte present. *)
Definition load_at (s : state) (a : Z) (n : nat) : option Z :=
  if negb (a mod Z.of_nat n =? 0) then None else load_bytes (mem s) a n.

Definition with_event (s : state) (ev : event) : state :=
  mk_state (pc s) (r32 s) (r64 s) (prd s) (mem s) (ev :: events s).

Definition exec (k : kernel) (e : env) (s : state) (o : op) : outcome :=
  match o with
  | LdParamU64 d p =>
      match e_param e p with
      | Some v => if in_range v two64 then Next (w64 s d v) else Fault "parameter out of range"%string
      | None => Fault "no such parameter"%string
      end
  | LdParamU32 d p =>
      match e_param e p with
      | Some v => if in_range v two32 then Next (w32 s d v) else Fault "parameter out of range"%string
      | None => Fault "no such parameter"%string
      end
  | MovU32 d a =>
      match val32 e s a with Some v => Next (w32 s d v) | None => Fault "unset register"%string end
  | MovU64 d r =>
      match r64 s r with Some v => Next (w64 s d v) | None => Fault "unset register"%string end
  | Add32 _ d a b =>
      match val32 e s a, val32 e s b with
      | Some x, Some y => Next (w32 s d (u32 (x + y)))
      | _, _ => Fault "unset register"%string
      end
  | MulLo32 _ d a b =>
      match val32 e s a, val32 e s b with
      | Some x, Some y => Next (w32 s d (u32 (x * y)))
      | _, _ => Fault "unset register"%string
      end
  | Add64 _ d a b =>
      match r64 s a, r64 s b with
      | Some x, Some y => Next (w64 s d (u64 (x + y)))
      | _, _ => Fault "unset register"%string
      end
  | MulLo64 _ d a b =>
      match r64 s a, r64 s b with
      | Some x, Some y => Next (w64 s d (u64 (x * y)))
      | _, _ => Fault "unset register"%string
      end
  | ShlB64 d a b =>
      (* a shift of 64 or more gives 0: the ISA clamps the amount to 64 *)
      match r64 s a, val32 e s b with
      | Some x, Some n => Next (w64 s d (if n <? 64 then u64 (x * 2 ^ n) else 0))
      | _, _ => Fault "unset register"%string
      end
  | CvtS64S32 d r =>
      match r32 s r with Some x => Next (w64 s d (u64 (sgn32 x))) | None => Fault "unset register"%string end
  | CvtU64U32 d r =>
      match r32 s r with Some x => Next (w64 s d x) | None => Fault "unset register"%string end
  | Setp32 c t q a b =>
      match val32 e s a, val32 e s b with
      | Some x, Some y => Next (wp s q (setp_val c t x y))
      | _, _ => Fault "unset register"%string
      end
  | AndPred d a b =>
      match prd s a, prd s b with
      | Some x, Some y => Next (wp s d (x && y))
      | _, _ => Fault "unset predicate"%string
      end
  | LdGlobalU32 d a =>
      match r64 s a with
      | Some ad =>
          match load_at s ad 4 with
          | Some v => Next (w32 (with_event s (Load ad 4)) d v)
          | None => Fault "load from memory that is absent or misaligned"%string
          end
      | None => Fault "unset register"%string
      end
  | LdGlobalS8 d a =>
      match r64 s a with
      | Some ad =>
          match load_at s ad 1 with
          | Some b => Next (w32 (with_event s (Load ad 1)) d (sext8 b))
          | None => Fault "load from memory that is absent"%string
          end
      | None => Fault "unset register"%string
      end
  | StGlobalU64 a v =>
      match r64 s a, r64 s v with
      | Some ad, Some x =>
          match load_at s ad 8 with
          | Some _ =>
              Next (mk_state (S (pc s)) (r32 s) (r64 s) (prd s)
                      (store_bytes (mem s) ad 8 x) (Store ad 8 x :: events s))
          | None => Fault "store to memory that is absent or misaligned"%string
          end
      | _, _ => Fault "unset register"%string
      end
  | Bra l =>
      match label_at l (k_body k) 0 with
      | Some i => Next (jump s i)
      | None => Fault "no such label"%string
      end
  end.

(** A predicated-off instruction does nothing at all: it reads no operand
    and touches no memory. *)
Definition guard_val (s : state) (g : guard) : option bool :=
  match g with
  | Always => Some true
  | GIf q => prd s q
  | GIfNot q => option_map negb (prd s q)
  end.

Definition step (k : kernel) (e : env) (s : state) : outcome :=
  match nth_error (k_body k) (pc s) with
  | None => Exit s
  | Some (Label _) | Some (Note _) => Next (bump s)
  | Some (Ins g o) =>
      match guard_val s g with
      | None => Fault "unset predicate"%string
      | Some false => Next (bump s)
      | Some true => exec k e s o
      end
  end.

Inductive result := Finished (s : state) | Failed (why : string) (s : state) | OutOfFuel (s : state).

Fixpoint run (fuel : nat) (k : kernel) (e : env) (s : state) : result :=
  match fuel with
  | O => OutOfFuel s
  | S f =>
      match step k e s with
      | Next s' => run f k e s'
      | Exit s' => Finished s'
      | Fault why => Failed why s
      end
  end.

Definition init (m : Z -> option Z) : state :=
  mk_state 0 (fun _ => None) (fun _ => None) (fun _ => None) m [].

(** One thread of a launch.  A kernel that is not well formed never runs. *)
Definition run_thread (k : kernel) (e : env) (m : Z -> option Z) (fuel : nat) : result :=
  if wf_kernel k then run fuel k e (init m)
  else Failed "the kernel is not well formed"%string (init m).

(* ------------------------------------------------------------------ *)
(** ** Small facts the semantics rests on                              *)
(* ------------------------------------------------------------------ *)

(** Every value an instruction writes to a [%r] register is a 32-bit
    pattern, given 32-bit operands; the same for [%rd] and 64 bits.  Stated
    for the arithmetic that wraps, so a missing [mod] cannot hide. *)
Lemma u32_range : forall z, 0 <= u32 z < two32.
Proof. intro z. unfold u32, two32. apply Z.mod_pos_bound. reflexivity. Qed.

Lemma u64_range : forall z, 0 <= u64 z < two64.
Proof. intro z. unfold u64, two64. apply Z.mod_pos_bound. reflexivity. Qed.

(** [ld.global.s8] into [%r]: the signed reading of the register is the
    signed reading of the byte. *)
Lemma sext8_is_the_signed_byte : forall b, 0 <= b < 256 ->
  sgn32 (sext8 b) = (if b <? 128 then b else b - 256).
Proof.
  intros b Hb. unfold sext8, sgn32, two32.
  destruct (b <? 128) eqn:E.
  - apply Z.ltb_lt in E. replace (b <? 2147483648) with true by (symmetry; apply Z.ltb_lt; lia).
    reflexivity.
  - apply Z.ltb_ge in E.
    replace (b + (4294967296 - 256) <? 2147483648) with false by (symmetry; apply Z.ltb_ge; lia).
    lia.
Qed.

(** [cvt.s64.s32]: the 64-bit pattern is the 32-bit one with its sign bit
    copied into the upper 32 bits. *)
Lemma cvt_s64_s32_copies_the_sign_bit : forall x, 0 <= x < two32 ->
  u64 (sgn32 x) = (if x <? 2147483648 then x else x + (two64 - two32)).
Proof.
  intros x Hx. unfold u64, sgn32, two64, two32 in *.
  destruct (x <? 2147483648) eqn:E.
  - apply Z.mod_small. lia.
  - apply Z.ltb_ge in E.
    replace (x - 4294967296) with ((x + (18446744073709551616 - 4294967296)) + (-1) * 18446744073709551616) by lia.
    rewrite Z.mod_add by lia. apply Z.mod_small. lia.
Qed.

(** The well-formedness check refuses the two things that would let a
    printed line be read two ways: a line break inside a comment (the rest
    would be read as code) and a label that is not [$name]. *)
Theorem a_comment_cannot_break_its_line :
  one_line ("x" ++ nl ++ "bra $L")%string = false
  /\ one_line (String (ascii_of_nat 13) EmptyString) = false
  /\ one_line "[Y 2D TENSOR BLOCK POINTER LOAD - 2D STRIDED MASKED ACCESS]"%string = true.
Proof. vm_compute. repeat split. Qed.

Theorem labels_and_names_are_plain :
  label_name "$LOOP_START_0"%string = true
  /\ label_name "LOOP"%string = false
  /\ label_name "$"%string = false
  /\ label_name "$L;"%string = false
  /\ ident "P_0"%string = true
  /\ ident "0P"%string = false
  /\ ident "P,0"%string = false.
Proof. vm_compute. repeat split. Qed.

Print Assumptions u32_range.
Print Assumptions u64_range.
Print Assumptions sext8_is_the_signed_byte.
Print Assumptions cvt_s64_s32_copies_the_sign_bit.
Print Assumptions a_comment_cannot_break_its_line.
Print Assumptions labels_and_names_are_plain.
