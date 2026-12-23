(** * PTX for blocks of threads: shared memory, barriers, copies, warps

    [PtxSubset.v] is about one thread of a kernel whose threads share nothing
    with each other.  Y's int8 matrix multiply ([src/ptx_emitter/int8_staged_gemm.rs])
    is the other kind of kernel: 128 threads work on one tile together.  They
    copy the inputs into shared memory without waiting ([cp.async]), wait for
    each other ([bar.sync]), and 32 at a time load and multiply small matrices
    ([ldmatrix], [mma]).  This file is the syntax, a printer and the meaning of
    that kernel's PTX.

    - [kernel] is the syntax of the forms Y emits for an unscaled int8 GEMM on
      sm_80 and later, of any shape, plus the two memory instructions the test
      kernels need ([ld.global.u32], [st.global.u64]).
    - [print_kernel] writes a [kernel] as PTX text.  [Int8GemmPtx.v] proves that
      printing its [kernel] gives the emitted file BYTE FOR BYTE, so the program
      that read the file into Coq ([src/ptx_coq_block.rs]) is not trusted.
    - [act] says what one step does: one thread runs one instruction, or the 32
      threads of a warp run one warp-wide instruction together, or a whole
      block passes a barrier.  [mstep] is any such step, in any order.
    - [run_launch] is one order of those steps, made to be run.
      [the_runner_only_takes_steps] proves it takes no other kind.  One order
      is enough: [PtxBlockOrders.v] proves that if it gives an answer, every
      order of the launch gives that answer and none faults.

    ** A race is a fault

    A GPU promises little about when one thread sees what another wrote.  So
    this semantics does not guess: it REFUSES a step whose result could depend
    on it.

    - Shared memory.  Each byte remembers who wrote and who read it since the
      block's last barrier.  Reading a byte another thread wrote since then is a
      fault; so is writing one another thread read or wrote since then.
    - A copy in flight.  [cp.async] may land at any time between its issue and
      the [cp.async.wait_group] or [wait_all] that covers it.  Until that wait,
      ANY access to the bytes it writes is a fault, also by the thread that
      issued it.  So nothing can see when it landed, and the semantics may put
      the bytes there at the wait.
    - Global memory.  A byte that any thread read may never be written, a byte
      a thread stored may be written again only by that thread and never read,
      and a byte an atomic add touched may only be touched by atomic adds.
      This holds for the whole launch: nothing here orders one block after
      another.

    A run that ends well therefore also shows that none of this happened.
    These rules refuse some programs a GPU would run correctly.  That is the
    safe side.

    ** What is trusted HERE, and how each part is checked

    - That [ptxas] reads [print_kernel k] as [k]; [wf_kernel] keeps the printed
      text to one reading, as in [PtxSubset.v].
    - That each instruction does what [act] says.  This is the PTX ISA's
      definition written down.  [tools/ptx_coq/run_block.sh] compares it with a
      GPU, instruction by instruction and on whole kernels (the record is
      [docs/verification/ptx_block_semantics_2026-12-22/README.md]).
    - That a launch whose every order is free of the races above behaves as if
      each step were one whole step.
    - That lane [i] of warp [w] is thread [32 w + i] of the block.  PTX leaves
      this mapping to the machine.  The kernel relies on it too.

    ** Fail-closed choices

    A register or predicate read before it is set, an address the memory does
    not hold, a misaligned access, a division by 0, a copy whose size is not 0
    or 16, a shared byte read before anything was written to it, [trap], a
    missing parameter and a missing label are all faults.  A warp-wide
    instruction runs only when all 32 threads are at that same line, and a
    barrier only when the whole block is at that same line; if they never are,
    the launch is stuck, which is not an end.  [wf_kernel] allows no guard on
    either.  [cvta.to.global] keeps the address: that is so for an address in
    global memory, the only kind the launch contract allows.

    Used by: [PtxBlockOrders.v], [PtxBlockSym.v] and the files after it,
             [Int8GemmPtx.v], [Int8GemmPtxRuns.v], [Int8GemmPtxLaunch.v].
    Gates:  tests/proofs_are_checked.rs, tests/ptx_coq_int8_gemm.rs,
            tests/ptx_block_semantics_gpu.rs *)

From Stdlib Require Import ZArith List String Ascii Bool Lia.
Require PtxSubset.
Import ListNotations.

(* ------------------------------------------------------------------ *)
(** ** Syntax                                                          *)
(* ------------------------------------------------------------------ *)

Inductive sreg := TidX | NtidX | NtidY | NtidZ
                | CtaidX | CtaidY | CtaidZ | NctaidX | NctaidY | NctaidZ.

(** A 32-bit source: a [%r] register or an immediate. *)
Inductive src := R (n : nat) | I (k : Z).

(** The 32-bit instructions with two sources and one result. *)
Inductive bin := Add | Sub | MulLo | MulHi | Div | Rem | Min | And | Xor | Shl | Shr.

Inductive cmp := CEq | CNe | CLt | CLe | CGt | CGe.

(** Four and two [%r] registers, as the warp-wide instructions take them. *)
Definition quad := (nat * nat * nat * nat)%type.
Definition pair := (nat * nat)%type.

(** One instruction, by its printed form.  [%r] registers are 32-bit, [%rd]
    64-bit and [%p] predicates.  [o] is an address offset in bytes. *)
Inductive op :=
| LdParam (d : nat) (p : string)             (* ld.param.u64 %rd<d>, [p];          *)
| CvtaGlobal (d a : nat)                     (* cvta.to.global.u64 %rd, %rd;       *)
| MovSreg (d : nat) (s : sreg)               (* mov.u32 %r, %tid.x;                *)
| MovSym (d : nat) (x : string)              (* mov.u32 %r, <shared symbol>;       *)
| Mov (d : nat) (a : src)                    (* mov.u32 %r, a;                     *)
| MovB (d : nat) (k : Z)                     (* mov.b32 %r, k;                     *)
| Bin (b : bin) (d : nat) (x y : src)        (* add.u32, sub.u32, ... %r, x, y;    *)
| MadLo (d : nat) (x y z : src)              (* mad.lo.u32 %r, x, y, z;            *)
| Selp (d : nat) (x y : src) (p : nat)       (* selp.u32 %r, x, y, %p;             *)
| MulWide (d : nat) (x y : src)              (* mul.wide.u32 %rd, x, y;            *)
| CvtU64 (d a : nat)                         (* cvt.u64.u32 %rd, %r;               *)
| AddS64 (d a b : nat)                       (* add.s64 %rd, %rd, %rd;             *)
| Setp (c : cmp) (p : nat) (x y : src)       (* setp.c.u32 %p, x, y;               *)
| Setp64 (c : cmp) (p a : nat) (k : Z)       (* setp.c.u64 %p, %rd, k;             *)
| AndPred (d a b : nat)                      (* and.pred %p, %p, %p;               *)
| Bra (l : string)                           (* bra l;                             *)
| Trap                                       (* trap;                              *)
| Ret                                        (* ret;                               *)
| CpAsync (a : nat) (o : Z) (ga : nat) (go : Z) (n : nat)
      (* cp.async.cg.shared.global [%r<a>+o], [%rd<ga>+go], 16, %r<n>;             *)
| CpCommit                                   (* cp.async.commit_group;             *)
| CpWaitGroup (n : nat)                      (* cp.async.wait_group n;             *)
| CpWaitAll                                  (* cp.async.wait_all;                 *)
| BarSync                                    (* bar.sync 0;                        *)
| LdMatrix (d : quad) (a : nat) (o : Z)
      (* ldmatrix.sync.aligned.m8n8.x4.shared.b16 {d}, [%r<a>+o];                  *)
| Mma (d a : quad) (b : pair) (c : quad)
      (* mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {d}, {a}, {b}, {c};       *)
| StV2 (a : nat) (o : Z) (v w : nat)         (* st.global.v2.s32 [%rd+o], {%r, %r}; *)
| RedAdd (a : nat) (o : Z) (v : nat)         (* red.global.add.s32 [%rd+o], %r;    *)
| LdGlobalU32 (d a : nat)                    (* ld.global.u32 %r, [%rd];  (tests)  *)
| StGlobalU64 (a v : nat).                   (* st.global.u64 [%rd], %rd; (tests)  *)

(** [@%p] and [@!%p]. *)
Inductive guard := Always | GIf (p : nat) | GIfNot (p : nat).

Inductive line := Ins (g : guard) (o : op) | Label (l : string) | Note (c : string).

Record kernel := mk_kernel {
  k_version : nat * nat;
  k_target : string;
  k_address_size : nat;
  k_shared : option (nat * string);   (* .extern .shared .align a .b8 name[]; *)
  k_name : string;
  k_params : list string;             (* every parameter is a .u64 address *)
  k_notes : list string;
  k_maxnreg : option nat;
  k_decls : list PtxSubset.decl;
  k_body : list line
}.

(* ------------------------------------------------------------------ *)
(** ** The printer                                                     *)
(* ------------------------------------------------------------------ *)

Local Open Scope string_scope.

Definition sreg_str (s : sreg) : string :=
  match s with
  | TidX => "%tid.x"
  | NtidX => "%ntid.x" | NtidY => "%ntid.y" | NtidZ => "%ntid.z"
  | CtaidX => "%ctaid.x" | CtaidY => "%ctaid.y" | CtaidZ => "%ctaid.z"
  | NctaidX => "%nctaid.x" | NctaidY => "%nctaid.y" | NctaidZ => "%nctaid.z"
  end.

Definition src_str (a : src) : string :=
  match a with R n => PtxSubset.reg32 n | I k => PtxSubset.zstr k end.

Definition bin_str (b : bin) : string :=
  match b with
  | Add => "add.u32" | Sub => "sub.u32" | MulLo => "mul.lo.u32" | MulHi => "mul.hi.u32"
  | Div => "div.u32" | Rem => "rem.u32" | Min => "min.u32"
  | And => "and.b32" | Xor => "xor.b32" | Shl => "shl.b32" | Shr => "shr.u32"
  end.

Definition cmp_str (c : cmp) : string :=
  match c with
  | CEq => "eq" | CNe => "ne" | CLt => "lt" | CLe => "le" | CGt => "gt" | CGe => "ge"
  end.

Definition quad_str (q : quad) : string :=
  let '(a, b, c, d) := q in
  "{" ++ PtxSubset.reg32 a ++ "," ++ PtxSubset.reg32 b ++ "," ++ PtxSubset.reg32 c ++ "," ++ PtxSubset.reg32 d ++ "}".
Definition pair_str (q : pair) : string :=
  "{" ++ PtxSubset.reg32 (fst q) ++ "," ++ PtxSubset.reg32 (snd q) ++ "}".

(** [[%r5+16]] and [[%rd5+16]]. *)
Definition at32 (a : nat) (o : Z) : string := "[" ++ PtxSubset.reg32 a ++ "+" ++ PtxSubset.zstr o ++ "]".
Definition at64 (a : nat) (o : Z) : string := "[" ++ PtxSubset.reg64 a ++ "+" ++ PtxSubset.zstr o ++ "]".

Definition op_str (o : op) : string :=
  match o with
  | LdParam d p => "ld.param.u64 " ++ PtxSubset.reg64 d ++ ", [" ++ p ++ "];"
  | CvtaGlobal d a => "cvta.to.global.u64 " ++ PtxSubset.reg64 d ++ ", " ++ PtxSubset.reg64 a ++ ";"
  | MovSreg d s => "mov.u32 " ++ PtxSubset.reg32 d ++ ", " ++ sreg_str s ++ ";"
  | MovSym d x => "mov.u32 " ++ PtxSubset.reg32 d ++ ", " ++ x ++ ";"
  | Mov d a => "mov.u32 " ++ PtxSubset.reg32 d ++ ", " ++ src_str a ++ ";"
  | MovB d k => "mov.b32 " ++ PtxSubset.reg32 d ++ ", " ++ PtxSubset.zstr k ++ ";"
  | Bin b d x y =>
      bin_str b ++ " " ++ PtxSubset.reg32 d ++ ", " ++ src_str x ++ ", " ++ src_str y ++ ";"
  | MadLo d x y z =>
      "mad.lo.u32 " ++ PtxSubset.reg32 d ++ ", " ++ src_str x ++ ", " ++ src_str y ++ ", "
        ++ src_str z ++ ";"
  | Selp d x y p =>
      "selp.u32 " ++ PtxSubset.reg32 d ++ ", " ++ src_str x ++ ", " ++ src_str y ++ ", "
        ++ PtxSubset.regp p ++ ";"
  | MulWide d x y =>
      "mul.wide.u32 " ++ PtxSubset.reg64 d ++ ", " ++ src_str x ++ ", " ++ src_str y ++ ";"
  | CvtU64 d a => "cvt.u64.u32 " ++ PtxSubset.reg64 d ++ ", " ++ PtxSubset.reg32 a ++ ";"
  | AddS64 d a b =>
      "add.s64 " ++ PtxSubset.reg64 d ++ ", " ++ PtxSubset.reg64 a ++ ", " ++ PtxSubset.reg64 b ++ ";"
  | Setp c p x y =>
      "setp." ++ cmp_str c ++ ".u32 " ++ PtxSubset.regp p ++ ", " ++ src_str x ++ ", " ++ src_str y ++ ";"
  | Setp64 c p a k =>
      "setp." ++ cmp_str c ++ ".u64 " ++ PtxSubset.regp p ++ ", " ++ PtxSubset.reg64 a ++ ", " ++ PtxSubset.zstr k ++ ";"
  | AndPred d a b =>
      "and.pred " ++ PtxSubset.regp d ++ ", " ++ PtxSubset.regp a ++ ", " ++ PtxSubset.regp b ++ ";"
  | Bra l => "bra " ++ l ++ ";"
  | Trap => "trap;"
  | Ret => "ret;"
  | CpAsync a o ga go n =>
      "cp.async.cg.shared.global " ++ at32 a o ++ ", " ++ at64 ga go ++ ", 16, "
        ++ PtxSubset.reg32 n ++ ";"
  | CpCommit => "cp.async.commit_group;"
  | CpWaitGroup n => "cp.async.wait_group " ++ PtxSubset.nstr n ++ ";"
  | CpWaitAll => "cp.async.wait_all;"
  | BarSync => "bar.sync 0;"
  | LdMatrix d a o =>
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 " ++ quad_str d ++ ", " ++ at32 a o ++ ";"
  | Mma d a b c =>
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 " ++ quad_str d ++ ", " ++ quad_str a
        ++ ", " ++ pair_str b ++ ", " ++ quad_str c ++ ";"
  | StV2 a o v w =>
      "st.global.v2.s32 " ++ at64 a o ++ ", {" ++ PtxSubset.reg32 v ++ ", " ++ PtxSubset.reg32 w ++ "};"
  | RedAdd a o v => "red.global.add.s32 " ++ at64 a o ++ ", " ++ PtxSubset.reg32 v ++ ";"
  | LdGlobalU32 d a => "ld.global.u32 " ++ PtxSubset.reg32 d ++ ", [" ++ PtxSubset.reg64 a ++ "];"
  | StGlobalU64 a v => "st.global.u64 [" ++ PtxSubset.reg64 a ++ "], " ++ PtxSubset.reg64 v ++ ";"
  end.

Definition guard_str (g : guard) : string :=
  match g with
  | Always => ""
  | GIf p => "@" ++ PtxSubset.regp p ++ " "
  | GIfNot p => "@!" ++ PtxSubset.regp p ++ " "
  end.

(** This emitter puts a label at the start of its line. *)
Definition line_str (l : line) : string :=
  match l with
  | Ins g o => "    " ++ guard_str g ++ op_str o
  | Label x => x ++ ":"
  | Note c => "    // " ++ c
  end.

Definition kernel_lines (k : kernel) : list string :=
  [".version " ++ PtxSubset.nstr (fst (k_version k)) ++ "." ++ PtxSubset.nstr (snd (k_version k));
   ".target " ++ k_target k;
   ".address_size " ++ PtxSubset.nstr (k_address_size k);
   ""]
  ++ match k_shared k with
     | Some (a, x) => [".extern .shared .align " ++ PtxSubset.nstr a ++ " .b8 " ++ x ++ "[];"]
     | None => []
     end
  ++ [".visible .entry " ++ k_name k ++ "("]
  ++ PtxSubset.params_lines (map (fun p => (PtxSubset.PU64, p)) (k_params k))
  ++ [")"]
  ++ map (fun c => "    // " ++ c) (k_notes k)
  ++ match k_maxnreg k with Some n => [".maxnreg " ++ PtxSubset.nstr n] | None => [] end
  ++ ["{"]
  ++ map PtxSubset.decl_str (k_decls k)
  ++ [""]
  ++ map line_str (k_body k)
  ++ ["}"].

Definition print_kernel (k : kernel) : string := PtxSubset.unlines (kernel_lines k).

(* ------------------------------------------------------------------ *)
(** ** Well-formedness                                                 *)
(* ------------------------------------------------------------------ *)

Local Open Scope Z_scope.

Definition two32 : Z := 4294967296.
Definition two64 : Z := 18446744073709551616.

(** An immediate of a 32-bit instruction is its bit pattern; an offset is
    below 2^31; the immediate of [setp.u64] is below 2^63. *)
Definition imm_ok (k : Z) : bool := (0 <=? k) && (k <? two32).
Definition off_ok (k : Z) : bool := (0 <=? k) && (k <? 2147483648).
Definition imm64_ok (k : Z) : bool := (0 <=? k) && (k <? 9223372036854775808).

Definition declared (f : PtxSubset.decl -> option nat) (k : kernel) : option nat :=
  match PtxSubset.count_decl f (k_decls k) with [n] => Some n | _ => None end.
Definition n32 := declared (fun d => match d with PtxSubset.DeclB32 n => Some n | _ => None end).
Definition n64 := declared (fun d => match d with PtxSubset.DeclB64 n => Some n | _ => None end).
Definition npr := declared (fun d => match d with PtxSubset.DeclPred n => Some n | _ => None end).

Definition count (o : option nat) : nat := match o with Some n => n | None => O end.

Definition src_ok (k : kernel) (a : src) : bool :=
  match a with R n => PtxSubset.below (n32 k) n | I z => imm_ok z end.

Fixpoint labels (body : list line) : list string :=
  match body with [] => [] | Label l :: rest => l :: labels rest | _ :: rest => labels rest end.

Definition op_ok (k : kernel) (o : op) : bool :=
  let r := PtxSubset.below (n32 k) in let rd := PtxSubset.below (n64 k) in let p := PtxSubset.below (npr k) in
  let s := src_ok k in
  let r4 := fun q : quad => let '(a, b, c, d) := q in r a && r b && r c && r d in
  match o with
  | LdParam d x => rd d && existsb (String.eqb x) (k_params k)
  | CvtaGlobal d a => rd d && rd a
  | MovSreg d _ => r d
  | MovSym d x => r d && match k_shared k with Some (_, y) => String.eqb x y | None => false end
  | Mov d a => r d && s a
  | MovB d z => r d && imm_ok z
  | Bin _ d x y => r d && s x && s y
  | MadLo d x y z => r d && s x && s y && s z
  | Selp d x y q => r d && s x && s y && p q
  | MulWide d x y => rd d && s x && s y
  | CvtU64 d a => rd d && r a
  | AddS64 d a b => rd d && rd a && rd b
  | Setp _ q x y => p q && s x && s y
  | Setp64 _ q a z => p q && rd a && imm64_ok z
  | AndPred d a b => p d && p a && p b
  | Bra l => existsb (String.eqb l) (labels (k_body k))
  | Trap | Ret | CpCommit | CpWaitGroup _ | CpWaitAll | BarSync => true
  | CpAsync a o ga go n => r a && off_ok o && rd ga && off_ok go && r n
  | LdMatrix d a o => r4 d && r a && off_ok o
  | Mma d a b c => r4 d && r4 a && r (fst b) && r (snd b) && r4 c
  | StV2 a o v w => rd a && off_ok o && r v && r w
  | RedAdd a o v => rd a && off_ok o && r v
  | LdGlobalU32 d a => r d && rd a
  | StGlobalU64 a v => rd a && rd v
  end.

(** Instructions that 32 threads, or a whole block, run together. *)
Inductive kind := OneThread | WarpWide | BlockWide.
Definition kind_of (o : op) : kind :=
  match o with LdMatrix _ _ _ | Mma _ _ _ _ => WarpWide | BarSync => BlockWide | _ => OneThread end.

Definition line_ok (k : kernel) (l : line) : bool :=
  match l with
  | Ins g o =>
      op_ok k o
      && match g with
         | Always => true
         | GIf q | GIfNot q =>
             PtxSubset.below (npr k) q && match kind_of o with OneThread => true | _ => false end
         end
  | Label x => PtxSubset.label_name x
  | Note c => PtxSubset.one_line c
  end.

Definition decl_ok (k : kernel) : bool :=
  let once f := match PtxSubset.count_decl f (k_decls k) with [] | [_] => true | _ => false end in
  once (fun d => match d with PtxSubset.DeclB32 n => Some n | _ => None end)
  && once (fun d => match d with PtxSubset.DeclB64 n => Some n | _ => None end)
  && once (fun d => match d with PtxSubset.DeclPred n => Some n | _ => None end)
  && once (fun d => match d with PtxSubset.DeclF32 n => Some n | _ => None end).

Definition wf_kernel (k : kernel) : bool :=
  Nat.eqb (k_address_size k) 64
  && PtxSubset.ident (k_name k)
  && PtxSubset.all_chars (fun c => PtxSubset.is_alpha c || PtxSubset.is_digit c || PtxSubset.is_under c) (k_target k)
  && negb (String.eqb (k_target k) "")
  && match k_shared k with
     | Some (a, x) => PtxSubset.ident x && Nat.eqb a 128 && negb (String.eqb x (k_name k))
     | None => true
     end
  && forallb PtxSubset.ident (k_params k)
  && PtxSubset.nodup_str (k_params k)
  && forallb PtxSubset.one_line (k_notes k)
  && decl_ok k
  && PtxSubset.nodup_str (labels (k_body k))
  && forallb (line_ok k) (k_body k).

(* ------------------------------------------------------------------ *)
(** ** Memories                                                        *)
(* ------------------------------------------------------------------ *)

(** A finite map from positives, so a run can be computed quickly.  A proof
    needs only [tget_tset_same] and [tget_tset_other]. *)
Inductive tree (A : Type) := Leaf | Node (l : tree A) (o : option A) (r : tree A).
Arguments Leaf {A}.
Arguments Node {A} l o r.

Fixpoint tget {A} (p : positive) (t : tree A) : option A :=
  match t with
  | Leaf => None
  | Node l o r => match p with xH => o | xO q => tget q l | xI q => tget q r end
  end.

Fixpoint tset {A} (p : positive) (v : A) (t : tree A) : tree A :=
  match p, t with
  | xH, Leaf => Node Leaf (Some v) Leaf
  | xO q, Leaf => Node (tset q v Leaf) None Leaf
  | xI q, Leaf => Node Leaf None (tset q v Leaf)
  | xH, Node l _ r => Node l (Some v) r
  | xO q, Node l o r => Node (tset q v l) o r
  | xI q, Node l o r => Node l o (tset q v r)
  end.

Fixpoint tmap {A B} (f : A -> B) (t : tree A) : tree B :=
  match t with Leaf => Leaf | Node l o r => Node (tmap f l) (option_map f o) (tmap f r) end.

(** The key of an address.  Every use first checks that the address is not
    negative. *)
Definition key (a : Z) : positive := Z.to_pos (a + 1).

(** Who has read a shared byte since the block's last barrier. *)
Inductive readers := Nobody | Only (t : nat) | Several.

(** A shared byte: being written by a copy that has not been waited for, or
    a value ([None]: nothing was ever written there) with the thread that
    wrote it and the threads that read it since the last barrier. *)
Inductive scell := InFlight | Byte (v : option Z) (writer : option nat) (rd : readers).

Definition fresh : scell := Byte None None Nobody.

Definition mine (t : nat) (w : option nat) : bool :=
  match w with None => true | Some u => Nat.eqb u t end.
Definition only_mine (t : nat) (r : readers) : bool :=
  match r with Nobody => true | Only u => Nat.eqb u t | Several => false end.
Definition read_by (t : nat) (r : readers) : readers :=
  match r with Nobody => Only t | Only u => if Nat.eqb u t then Only u else Several | Several => Several end.

(** What a barrier does to a byte: everyone may now use what is there. *)
Definition settle (c : scell) : scell :=
  match c with InFlight => InFlight | Byte v _ _ => Byte v None Nobody end.

(** A global byte some thread has touched: read, stored by one thread (block
    and thread number), or changed by atomic adds. *)
Inductive gcell := GRead | GStored (who : nat * nat) (v : Z) | GAdded (v : Z).

Definition same_thread (a b : nat * nat) : bool :=
  Nat.eqb (fst a) (fst b) && Nat.eqb (snd a) (snd b).

(* ------------------------------------------------------------------ *)
(** ** A launch, a thread, a machine                                   *)
(* ------------------------------------------------------------------ *)

(** What the launch fixes.  Arguments go to the parameters by POSITION. *)
Record launch := mk_launch {
  l_grid : Z * Z * Z;              (* %nctaid *)
  l_block : Z * Z * Z;             (* %ntid *)
  l_shared_at : Z;                 (* where the block's shared memory starts *)
  l_shared_bytes : Z;              (* how much of it the launch asked for *)
  l_args : list Z;
  l_mem : Z -> option Z            (* global memory at the launch, by byte *)
}.

(** Registers are lists as long as the kernel declares, so a kernel's register
    file always has one shape.  [flight] holds the copies this thread has
    issued and not waited for: the group each belongs to, where it writes, and
    its 16 bytes.  [commits] counts the groups closed so far. *)
Record thread := mk_thread {
  live : bool;
  pc : nat;
  rs : list (option Z);
  rds : list (option Z);
  ps : list (option bool);
  commits : nat;
  flight : list (nat * Z * list Z)
}.

Record block := mk_block { threads : list thread; smem : tree scell }.
Record machine := mk_machine { blocks : list block; gmem : tree gcell }.

Inductive res (A : Type) := Ok (a : A) | Bad (why : string).
Arguments Ok {A} a.
Arguments Bad {A} why.

Notation "'do' x <- e ; f" := (match e with Ok x => f | Bad w => Bad w end)
  (at level 200, x name, e at level 100, f at level 200, right associativity).
Notation "'need' c 'else' w ; f" := (if c then f else Bad w%string)
  (at level 200, c at level 100, w at level 100, f at level 200, right associativity).

Definition u32 (z : Z) : Z := z mod two32.
Definition u64 (z : Z) : Z := z mod two64.
Definition sgn32 (z : Z) : Z := if z <? 2147483648 then z else z - two32.
Definition in_range (v lim : Z) : bool := (0 <=? v) && (v <? lim).
Definition aligned (a n : Z) : bool := a mod n =? 0.

(** The signed reading of a byte. *)
Definition sbyte (z : Z) : Z := if z <? 128 then z else z - 256.

Fixpoint of_bytes (l : list Z) : Z :=
  match l with [] => 0 | b :: rest => b + 256 * of_bytes rest end.
Fixpoint to_bytes (n : nat) (v : Z) : list Z :=
  match n with O => [] | S m => v mod 256 :: to_bytes m (v / 256) end.

Definition get {A} (l : list (option A)) (n : nat) : res A :=
  match nth_error l n with
  | Some (Some v) => Ok v
  | Some None => Bad "a register is read before it is set"%string
  | None => Bad "an undeclared register"%string
  end.

Fixpoint put {A} (l : list A) (n : nat) (v : A) : list A :=
  match l, n with
  | [], _ => []
  | _ :: rest, O => v :: rest
  | x :: rest, S m => x :: put rest m v
  end.

(** The thread after an instruction: on to the next line, with one register
    written. *)
Definition next (t : thread) : thread :=
  mk_thread (live t) (S (pc t)) (rs t) (rds t) (ps t) (commits t) (flight t).
Definition to32 (t : thread) (d : nat) (v : Z) : thread :=
  mk_thread (live t) (S (pc t)) (put (rs t) d (Some v)) (rds t) (ps t) (commits t) (flight t).
Definition to64 (t : thread) (d : nat) (v : Z) : thread :=
  mk_thread (live t) (S (pc t)) (rs t) (put (rds t) d (Some v)) (ps t) (commits t) (flight t).
Definition topr (t : thread) (d : nat) (v : bool) : thread :=
  mk_thread (live t) (S (pc t)) (rs t) (rds t) (put (ps t) d (Some v)) (commits t) (flight t).
Definition go (t : thread) (i : nat) : thread :=
  mk_thread (live t) i (rs t) (rds t) (ps t) (commits t) (flight t).
Definition stop (t : thread) : thread :=
  mk_thread false (pc t) (rs t) (rds t) (ps t) (commits t) (flight t).

Definition val (t : thread) (a : src) : res Z :=
  match a with R n => get (rs t) n | I k => Ok k end.

Definition x_of (v : Z * Z * Z) : Z := fst (fst v).
Definition y_of (v : Z * Z * Z) : Z := snd (fst v).
Definition z_of (v : Z * Z * Z) : Z := snd v.
Definition volume (v : Z * Z * Z) : Z := x_of v * y_of v * z_of v.

(** Block [c] of the grid and thread [t] of the block, counted x first. *)
Definition sreg_val (L : launch) (c t : nat) (s : sreg) : Z :=
  let g := l_grid L in let b := l_block L in
  let cz := Z.of_nat c in let tz := Z.of_nat t in
  match s with
  | TidX => tz mod x_of b
  | NtidX => x_of b | NtidY => y_of b | NtidZ => z_of b
  | CtaidX => cz mod x_of g
  | CtaidY => (cz / x_of g) mod y_of g
  | CtaidZ => cz / (x_of g * y_of g)
  | NctaidX => x_of g | NctaidY => y_of g | NctaidZ => z_of g
  end.

Definition bin_val (b : bin) (x y : Z) : res Z :=
  match b with
  | Add => Ok (u32 (x + y))
  | Sub => Ok (u32 (x - y))
  | MulLo => Ok (u32 (x * y))
  | MulHi => Ok (x * y / two32)
  | Div => if y =? 0 then Bad "a division by 0"%string else Ok (x / y)
  | Rem => if y =? 0 then Bad "a division by 0"%string else Ok (x mod y)
  | Min => Ok (Z.min x y)
  | And => Ok (Z.land x y)
  | Xor => Ok (Z.lxor x y)
  (* the ISA clamps a shift to 32, which leaves nothing *)
  | Shl => Ok (if y <? 32 then u32 (x * 2 ^ y) else 0)
  | Shr => Ok (if y <? 32 then x / 2 ^ y else 0)
  end.

Definition cmp_val (c : cmp) (x y : Z) : bool :=
  match c with
  | CEq => x =? y | CNe => negb (x =? y)
  | CLt => x <? y | CLe => x <=? y
  | CGt => y <? x | CGe => y <=? x
  end.

Fixpoint label_at (l : string) (body : list line) (i : nat) : option nat :=
  match body with
  | [] => None
  | Label m :: rest => if String.eqb l m then Some i else label_at l rest (S i)
  | _ :: rest => label_at l rest (S i)
  end.

Fixpoint arg_of (p : string) (names : list string) (args : list Z) : option Z :=
  match names, args with
  | n :: ns, a :: rest => if String.eqb p n then Some a else arg_of p ns rest
  | _, _ => None
  end.

(* ------------------------------------------------------------------ *)
(** ** Reading and writing memory                                      *)
(* ------------------------------------------------------------------ *)

(** One shared byte, by thread [t].  An address outside the memory the launch
    asked for is absent. *)
Definition shared_cell (L : launch) (sh : tree scell) (a : Z) : res scell :=
  if (l_shared_at L <=? a) && (a <? l_shared_at L + l_shared_bytes L) && (0 <=? a) then
    Ok (match tget (key a) sh with Some c => c | None => fresh end)
  else Bad "an address outside shared memory"%string.

Definition read_shared (L : launch) (t : nat) (sh : tree scell) (a : Z) : res (Z * tree scell) :=
  do c <- shared_cell L sh a;
  match c with
  | InFlight => Bad "a shared byte is read before its copy was waited for"%string
  | Byte None _ _ => Bad "a shared byte is read before it is written"%string
  | Byte (Some v) w r =>
      need mine t w else "a shared byte is read that another thread wrote since the last barrier";
      Ok (v, tset (key a) (Byte (Some v) w (read_by t r)) sh)
  end.

(** A copy starts to write the byte. *)
Definition start_copy (L : launch) (t : nat) (sh : tree scell) (a : Z) : res (tree scell) :=
  do c <- shared_cell L sh a;
  match c with
  | InFlight => Bad "two copies in flight write one shared byte"%string
  | Byte _ w r =>
      need mine t w else "a copy writes a shared byte another thread wrote since the last barrier";
      need only_mine t r else "a copy writes a shared byte another thread read since the last barrier";
      Ok (tset (key a) InFlight sh)
  end.

(** The wait puts the byte there, written by [t] now. *)
Fixpoint land_bytes (t : nat) (sh : tree scell) (a : Z) (bs : list Z) : tree scell :=
  match bs with
  | [] => sh
  | b :: rest => land_bytes t (tset (key a) (Byte (Some b) (Some t) Nobody) sh) (a + 1) rest
  end.

Fixpoint read_shared_bytes (L : launch) (t : nat) (sh : tree scell) (a : Z) (n : nat)
  : res (list Z * tree scell) :=
  match n with
  | O => Ok ([], sh)
  | S m =>
      do r <- read_shared L t sh a;
      do s <- read_shared_bytes L t (snd r) (a + 1) m;
      Ok (fst r :: fst s, snd s)
  end.

Fixpoint start_copy_bytes (L : launch) (t : nat) (sh : tree scell) (a : Z) (n : nat)
  : res (tree scell) :=
  match n with
  | O => Ok sh
  | S m => do s <- start_copy L t sh a; start_copy_bytes L t s (a + 1) m
  end.

(** One global byte. *)
Definition read_global (L : launch) (gl : tree gcell) (a : Z) : res (Z * tree gcell) :=
  need in_range a two64 else "a global address past 2^64";
  match l_mem L a, tget (key a) gl with
  | None, _ => Bad "a load from global memory that is not there"%string
  | Some v, None => Ok (v, tset (key a) GRead gl)
  | Some v, Some GRead => Ok (v, gl)
  | Some _, Some _ => Bad "a global byte is read after a thread wrote it"%string
  end.

Definition store_global (L : launch) (who : nat * nat) (gl : tree gcell) (a v : Z) : res (tree gcell) :=
  need in_range a two64 else "a global address past 2^64";
  match l_mem L a, tget (key a) gl with
  | None, _ => Bad "a store to global memory that is not there"%string
  | Some _, None => Ok (tset (key a) (GStored who v) gl)
  | Some _, Some (GStored w _) =>
      need same_thread w who else "two threads store to one global byte";
      Ok (tset (key a) (GStored who v) gl)
  | Some _, Some GRead => Bad "a store to a global byte that was read"%string
  | Some _, Some (GAdded _) => Bad "a store to a global byte an atomic add changed"%string
  end.

(** What an atomic add finds in a byte. *)
Definition added_byte (L : launch) (gl : tree gcell) (a : Z) : res Z :=
  need in_range a two64 else "a global address past 2^64";
  match l_mem L a, tget (key a) gl with
  | None, _ => Bad "an atomic add to global memory that is not there"%string
  | Some v, None => Ok v
  | Some _, Some (GAdded v) => Ok v
  | Some _, Some GRead => Bad "an atomic add to a global byte that was read"%string
  | Some _, Some (GStored _ _) => Bad "an atomic add to a global byte that was stored"%string
  end.

Fixpoint read_global_bytes (L : launch) (gl : tree gcell) (a : Z) (n : nat)
  : res (list Z * tree gcell) :=
  match n with
  | O => Ok ([], gl)
  | S m =>
      do r <- read_global L gl a;
      do s <- read_global_bytes L (snd r) (a + 1) m;
      Ok (fst r :: fst s, snd s)
  end.

Fixpoint store_global_bytes (L : launch) (who : nat * nat) (gl : tree gcell) (a : Z) (bs : list Z)
  : res (tree gcell) :=
  match bs with
  | [] => Ok gl
  | b :: rest => do g <- store_global L who gl a b; store_global_bytes L who g (a + 1) rest
  end.

Fixpoint added_bytes (L : launch) (gl : tree gcell) (a : Z) (n : nat) : res (list Z) :=
  match n with
  | O => Ok []
  | S m => do b <- added_byte L gl a; do s <- added_bytes L gl (a + 1) m; Ok (b :: s)
  end.

Fixpoint put_added (gl : tree gcell) (a : Z) (bs : list Z) : tree gcell :=
  match bs with [] => gl | b :: rest => put_added (tset (key a) (GAdded b) gl) (a + 1) rest end.

(** What global memory holds after the launch. *)
Definition final_byte (L : launch) (gl : tree gcell) (a : Z) : option Z :=
  if a <? 0 then l_mem L a
  else match tget (key a) gl with
       | Some (GStored _ v) | Some (GAdded v) => Some v
       | _ => l_mem L a
       end.

(* ------------------------------------------------------------------ *)
(** ** One thread's instruction                                        *)
(* ------------------------------------------------------------------ *)

(** The copies a wait covers, and the ones it leaves in flight. *)
Fixpoint land_flight (t : nat) (done : nat -> bool) (sh : tree scell) (fl : list (nat * Z * list Z))
  : tree scell * list (nat * Z * list Z) :=
  match fl with
  | [] => (sh, [])
  | (g, a, bs) :: rest =>
      if done g then land_flight t done (land_bytes t sh a bs) rest
      else let '(sh', fl') := land_flight t done sh rest in (sh', (g, a, bs) :: fl')
  end.

Definition waited (t : nat) (done : nat -> bool) (th : thread) (sh : tree scell) : thread * tree scell :=
  let '(sh', fl') := land_flight t done sh (flight th) in
  (mk_thread (live th) (S (pc th)) (rs th) (rds th) (ps th) (commits th) fl', sh').

(** Thread [t] of block [c] runs [o], an instruction of its own. *)
Definition exec (k : kernel) (L : launch) (c t : nat) (th : thread) (sh : tree scell) (gl : tree gcell)
    (o : op) : res (thread * tree scell * tree gcell) :=
  let ret th' := Ok (th', sh, gl) in
  match o with
  | LdParam d p =>
      match arg_of p (k_params k) (l_args L) with
      | Some v => need in_range v two64 else "a parameter out of range"; ret (to64 th d v)
      | None => Bad "a parameter the launch did not give"%string
      end
  | CvtaGlobal d a => do v <- get (rds th) a; ret (to64 th d v)
  | MovSreg d s => ret (to32 th d (u32 (sreg_val L c t s)))
  | MovSym d _ =>
      need in_range (l_shared_at L) two32 else "shared memory past 2^32";
      ret (to32 th d (l_shared_at L))
  | Mov d a => do v <- val th a; ret (to32 th d v)
  | MovB d z => ret (to32 th d z)
  | Bin b d x y => do v <- val th x; do w <- val th y; do z <- bin_val b v w; ret (to32 th d z)
  | MadLo d x y z =>
      do u <- val th x; do v <- val th y; do w <- val th z; ret (to32 th d (u32 (u * v + w)))
  | Selp d x y q =>
      do u <- val th x; do v <- val th y; do b <- get (ps th) q; ret (to32 th d (if b then u else v))
  | MulWide d x y => do u <- val th x; do v <- val th y; ret (to64 th d (u * v))
  | CvtU64 d a => do v <- get (rs th) a; ret (to64 th d v)
  | AddS64 d a b => do u <- get (rds th) a; do v <- get (rds th) b; ret (to64 th d (u64 (u + v)))
  | Setp c' q x y => do u <- val th x; do v <- val th y; ret (topr th q (cmp_val c' u v))
  | Setp64 c' q a z => do u <- get (rds th) a; ret (topr th q (cmp_val c' u z))
  | AndPred d a b => do u <- get (ps th) a; do v <- get (ps th) b; ret (topr th d (u && v))
  | Bra l =>
      match label_at l (k_body k) 0 with
      | Some i => ret (go th i)
      | None => Bad "a branch to a label that is not there"%string
      end
  | Trap => Bad "trap"%string
  | Ret => ret (stop th)
  | CpAsync a o ga go n =>
      do s <- get (rs th) a; do g <- get (rds th) ga; do m <- get (rs th) n;
      let sa := s + o in let ga' := g + go in
      need aligned sa 16 && aligned ga' 16 else "a copy that is not aligned to 16 bytes";
      do sh' <- start_copy_bytes L t sh sa 16;
      do r <- (if m =? 16 then read_global_bytes L gl ga' 16
               else if m =? 0 then Ok (repeat 0 16, gl)
               else Bad "a copy of a size other than 0 or 16"%string);
      Ok (mk_thread (live th) (S (pc th)) (rs th) (rds th) (ps th) (commits th)
            (flight th ++ [(commits th, sa, fst r)]), sh', snd r)
  | CpCommit =>
      ret (mk_thread (live th) (S (pc th)) (rs th) (rds th) (ps th) (S (commits th)) (flight th))
  | CpWaitGroup n =>
      let r := waited t (fun g => Nat.ltb (g + n) (commits th)) th sh in Ok (fst r, snd r, gl)
  | CpWaitAll => let r := waited t (fun _ => true) th sh in Ok (fst r, snd r, gl)
  | StV2 a o v w =>
      do g <- get (rds th) a; do x <- get (rs th) v; do y <- get (rs th) w;
      need aligned (g + o) 8 else "a store that is not aligned";
      do gl' <- store_global_bytes L (c, t) gl (g + o) (to_bytes 4 x ++ to_bytes 4 y);
      Ok (next th, sh, gl')
  | RedAdd a o v =>
      do g <- get (rds th) a; do x <- get (rs th) v;
      need aligned (g + o) 4 else "an atomic add that is not aligned";
      do bs <- added_bytes L gl (g + o) 4;
      Ok (next th, sh, put_added gl (g + o) (to_bytes 4 (u32 (of_bytes bs + x))))
  | LdGlobalU32 d a =>
      do g <- get (rds th) a;
      need aligned g 4 else "a load that is not aligned";
      do r <- read_global_bytes L gl g 4;
      Ok (to32 th d (of_bytes (fst r)), sh, snd r)
  | StGlobalU64 a v =>
      do g <- get (rds th) a; do x <- get (rds th) v;
      need aligned g 8 else "a store that is not aligned";
      do gl' <- store_global_bytes L (c, t) gl g (to_bytes 8 x);
      Ok (next th, sh, gl')
  | LdMatrix _ _ _ | Mma _ _ _ _ | BarSync => Bad "not an instruction of one thread"%string
  end.

(* ------------------------------------------------------------------ *)
(** ** A warp's instruction                                            *)
(* ------------------------------------------------------------------ *)

(** Each element of a list, or the first failure. *)
Fixpoint all {A B} (f : A -> res B) (l : list A) : res (list B) :=
  match l with
  | [] => Ok []
  | x :: rest => do y <- f x; do ys <- all f rest; Ok (y :: ys)
  end.

Definition get4 (t : thread) (q : quad) : res (list Z) :=
  let '(a, b, c, d) := q in all (get (rs t)) [a; b; c; d].
Definition get2 (t : thread) (q : pair) : res (list Z) := all (get (rs t)) [fst q; snd q].

Definition nthz (l : list Z) (n : nat) : Z := nth n l 0.
Definition nthl (l : list (list Z)) (n : nat) : list Z := nth n l [].

(** The four registers a lane gets, written in order. *)
Definition put4 (t : thread) (q : quad) (f : nat -> Z) : thread :=
  let '(a, b, c, d) := q in
  let r := put (put (put (put (rs t) a (Some (f 0%nat))) b (Some (f 1%nat))) c (Some (f 2%nat))) d (Some (f 3%nat)) in
  mk_thread (live t) (S (pc t)) r (rds t) (ps t) (commits t) (flight t).

(** [ldmatrix.x4]: lane [i] gives the address of one 16-byte row.  The rows
    of lanes [8 m .. 8 m + 7] are the 8 x 8 matrix [m] of 16-bit elements, and
    register [m] of lane [l] gets two of them: row [l / 4], elements
    [2 (l mod 4)] and [2 (l mod 4) + 1]. *)
Fixpoint read_rows (L : launch) (first : nat) (sh : tree scell) (addrs : list Z)
  : res (list (list Z) * tree scell) :=
  match addrs with
  | [] => Ok ([], sh)
  | a :: rest =>
      need aligned a 16 else "an ldmatrix row that is not aligned to 16 bytes";
      do r <- read_shared_bytes L first sh a 16;
      do s <- read_rows L (S first) (snd r) rest;
      Ok (fst r :: fst s, snd s)
  end.

Definition ldmatrix_reg (rows : list (list Z)) (l m : nat) : Z :=
  let row := nthl rows (8 * m + l / 4) in
  of_bytes (map (fun b => nthz row (4 * (l mod 4) + b)) [0; 1; 2; 3]%nat).

(** The signed bytes of a lane's registers, in order: byte [b] of register [r]
    is entry [4 r + b]. *)
Definition lane_bytes (regs : list Z) : list Z := flat_map (fun x => map sbyte (to_bytes 4 x)) regs.

(** [mma.m16n8k32] with signed bytes.  Entry [(i, k)] of A (16 x 32) is byte
    [k mod 4] of register [2 (k / 16) + i / 8] of lane
    [4 (i mod 8) + (k mod 16) / 4]; entry [(k, j)] of B (32 x 8) is byte
    [k mod 4] of register [k / 16] of lane [4 j + (k mod 16) / 4]; register [d]
    of lane [l] holds the output at row [l / 4 + 8 (d / 2)], column
    [2 (l mod 4) + d mod 2]. *)
Definition a_entry (ra : list (list Z)) (i k : nat) : Z :=
  nthz (nthl ra (4 * (i mod 8) + (k mod 16) / 4)) (4 * (2 * (k / 16) + i / 8) + k mod 4).
Definition b_entry (rb : list (list Z)) (j k : nat) : Z :=
  nthz (nthl rb (4 * j + (k mod 16) / 4)) (4 * (k / 16) + k mod 4).

(** A's 16 rows and B's 8 columns, from the bytes of the 32 lanes. *)
Definition a_rows (ra : list (list Z)) : list (list Z) :=
  let bs := map lane_bytes ra in map (fun i => map (a_entry bs i) (seq 0 32)) (seq 0 16).
Definition b_cols (rb : list (list Z)) : list (list Z) :=
  let bs := map lane_bytes rb in map (fun j => map (b_entry bs j) (seq 0 32)) (seq 0 8).

Fixpoint dot (x y : list Z) : Z :=
  match x, y with a :: x', b :: y' => a * b + dot x' y' | _, _ => 0 end.

(** The accumulator [rc] plus the row times the column, modulo 2^32. *)
Definition mma_reg (rows cols : list (list Z)) (rc : list Z) (l d : nat) : Z :=
  u32 (nthz rc d + dot (nthl rows (l / 4 + 8 * (d / 2))) (nthl cols (2 * (l mod 4) + d mod 2))).

(** Lane [i] of the list is changed by [f i]. *)
Fixpoint each_lane (f : nat -> thread -> thread) (i : nat) (l : list thread) : list thread :=
  match l with [] => [] | t :: rest => f i t :: each_lane f (S i) rest end.

(** Threads [first .. first + 31], all at [o], run it together. *)
Definition exec_warp (L : launch) (first : nat) (ts : list thread) (sh : tree scell) (o : op)
  : res (list thread * tree scell) :=
  match o with
  | LdMatrix d a off =>
      do ads <- all (fun t => do v <- get (rs t) a; Ok (v + off)) ts;
      do r <- read_rows L first sh ads;
      Ok (each_lane (fun l t => put4 t d (ldmatrix_reg (fst r) l)) 0 ts, snd r)
  | Mma d a b c =>
      do ra <- all (fun t => get4 t a) ts;
      do rb <- all (fun t => get2 t b) ts;
      do rc <- all (fun t => get4 t c) ts;
      let rows := a_rows ra in let cols := b_cols rb in
      Ok (each_lane (fun l t => put4 t d (mma_reg rows cols (nthl rc l) l)) 0 ts, sh)
  | _ => Bad "not a warp-wide instruction"%string
  end.

(* ------------------------------------------------------------------ *)
(** ** One step of the machine                                         *)
(* ------------------------------------------------------------------ *)

(** Who moves: one thread, one warp, or one whole block at a barrier. *)
Inductive action := AThread (c t : nat) | AWarp (c w : nat) | ABlock (c : nat).

(** [Waits]: the action has nothing to do now; its threads have ended, or some
    of them are not at a common warp-wide instruction or barrier yet. *)
Inductive outcome := Moved (m : machine) | Waits | Faults (why : string).

(** The instruction at the thread's line, once its guard says it runs. *)
Inductive at_line := Skips | Runs (o : op) | Ended | Wrong (why : string).

Definition look (k : kernel) (th : thread) : at_line :=
  if negb (live th) then Ended else
  match nth_error (k_body k) (pc th) with
  | None => Runs Ret
  | Some (Label _) | Some (Note _) => Skips
  | Some (Ins g o) =>
      match g with
      | Always => Runs o
      | GIf q => match get (ps th) q with Ok true => Runs o | Ok false => Skips | Bad w => Wrong w end
      | GIfNot q => match get (ps th) q with Ok true => Skips | Ok false => Runs o | Bad w => Wrong w end
      end
  end.

Definition with_block (m : machine) (c : nat) (b : block) (gl : tree gcell) : machine :=
  mk_machine (put (blocks m) c b) gl.

(** The warp-wide instruction all these threads are at, if they are. *)
Definition common_op (k : kernel) (which : kind) (ts : list thread) : option op :=
  match ts with
  | [] => None
  | t0 :: _ =>
      match look k t0 with
      | Runs o =>
          if match kind_of o, which with WarpWide, WarpWide | BlockWide, BlockWide => true | _, _ => false end
             && forallb (fun t => live t && Nat.eqb (pc t) (pc t0)) ts
          then Some o else None
      | _ => None
      end
  end.

Definition warp_of (w : nat) (ts : list thread) : list thread := firstn 32 (skipn (32 * w) ts).
Definition put_warp (w : nat) (ts new : list thread) : list thread :=
  firstn (32 * w) ts ++ new ++ skipn (32 * w + 32) ts.

Definition act (k : kernel) (L : launch) (a : action) (m : machine) : outcome :=
  match a with
  | AThread c t =>
      match nth_error (blocks m) c with
      | None => Waits
      | Some b =>
          match nth_error (threads b) t with
          | None => Waits
          | Some th =>
              match look k th with
              | Ended => Waits
              | Wrong w => Faults w
              | Skips => Moved (with_block m c (mk_block (put (threads b) t (next th)) (smem b)) (gmem m))
              | Runs o =>
                  match kind_of o with
                  | OneThread =>
                      match exec k L c t th (smem b) (gmem m) o with
                      | Ok (th', sh', gl') =>
                          Moved (with_block m c (mk_block (put (threads b) t th') sh') gl')
                      | Bad w => Faults w
                      end
                  | _ => Waits
                  end
              end
          end
      end
  | AWarp c w =>
      match nth_error (blocks m) c with
      | None => Waits
      | Some b =>
          let ts := warp_of w (threads b) in
          match common_op k WarpWide ts with
          | Some o =>
              if negb (Nat.eqb (List.length ts) 32) then Faults "a warp with fewer than 32 threads"%string
              else match exec_warp L (32 * w) ts (smem b) o with
                   | Ok (ts', sh') =>
                       Moved (with_block m c (mk_block (put_warp w (threads b) ts') sh') (gmem m))
                   | Bad why => Faults why
                   end
          | None => Waits
          end
      end
  | ABlock c =>
      match nth_error (blocks m) c with
      | None => Waits
      | Some b =>
          match common_op k BlockWide (threads b) with
          | Some _ =>
              Moved (with_block m c (mk_block (map next (threads b)) (tmap settle (smem b))) (gmem m))
          | None => Waits
          end
      end
  end.

(** Any one step of a launch. *)
Definition mstep (k : kernel) (L : launch) (m m' : machine) : Prop := exists a, act k L a m = Moved m'.

Inductive msteps (k : kernel) (L : launch) : machine -> machine -> Prop :=
| no_step : forall m, msteps k L m m
| then_step : forall m1 m2 m3, msteps k L m1 m2 -> mstep k L m2 m3 -> msteps k L m1 m3.

Definition ended (m : machine) : bool :=
  forallb (fun b => forallb (fun t => negb (live t)) (threads b)) (blocks m).

Definition new_thread (k : kernel) : thread :=
  mk_thread true 0 (repeat None (count (n32 k))) (repeat None (count (n64 k)))
    (repeat None (count (npr k))) 0 [].

Definition start (k : kernel) (L : launch) : machine :=
  mk_machine
    (repeat (mk_block (repeat (new_thread k) (Z.to_nat (volume (l_block L)))) Leaf)
            (Z.to_nat (volume (l_grid L))))
    Leaf.

(* ------------------------------------------------------------------ *)
(** ** One order, to run                                               *)
(* ------------------------------------------------------------------ *)

(** Take the action again and again until it has nothing to do. *)
Fixpoint keep_on (fuel : nat) (k : kernel) (L : launch) (a : action) (m : machine) : res machine :=
  match fuel with
  | O => Bad "out of fuel"%string
  | S f => match act k L a m with
           | Moved m' => keep_on f k L a m'
           | Waits => Ok m
           | Faults w => Bad w
           end
  end.

Fixpoint in_turn (fuel : nat) (k : kernel) (L : launch) (l : list action) (m : machine) : res machine :=
  match l with
  | [] => Ok m
  | a :: rest => do m' <- keep_on fuel k L a m; in_turn fuel k L rest m'
  end.

Definition block_ended (m : machine) (c : nat) : bool :=
  match nth_error (blocks m) c with
  | Some b => forallb (fun t => negb (live t)) (threads b)
  | None => true
  end.

(** Rounds of a block: every thread as far as it can go alone, then every
    warp, then the barrier.  A round that changes nothing is a stuck block. *)
Fixpoint rounds (n fuel : nat) (k : kernel) (L : launch) (c : nat) (acts : list action) (m : machine)
  : res machine :=
  match n with
  | O => Bad "the block did not end (out of rounds, or stuck)"%string
  | S r => do m' <- in_turn fuel k L acts m;
           if block_ended m' c then Ok m' else rounds r fuel k L c acts m'
  end.

Definition block_actions (L : launch) (c : nat) : list action :=
  let n := Z.to_nat (volume (l_block L)) in
  map (AThread c) (seq 0 n) ++ map (AWarp c) (seq 0 ((n + 31) / 32)) ++ [ABlock c].

Fixpoint run_blocks (n fuel : nat) (k : kernel) (L : launch) (cs : list nat) (m : machine) : res machine :=
  match cs with
  | [] => Ok m
  | c :: rest => do m' <- rounds n fuel k L c (block_actions L c) m; run_blocks n fuel k L rest m'
  end.

(** A kernel that is not well formed never runs; nor does a launch whose
    argument count is not the kernel's or whose sizes are not positive. *)
Definition launch_ok (k : kernel) (L : launch) : bool :=
  let pos v := (0 <? x_of v) && (0 <? y_of v) && (0 <? z_of v) in
  wf_kernel k && Nat.eqb (List.length (l_args L)) (List.length (k_params k))
  && pos (l_grid L) && pos (l_block L)
  && aligned (l_shared_at L) 128 && (0 <=? l_shared_at L) && (0 <=? l_shared_bytes L)
  && (l_shared_at L + l_shared_bytes L <=? two32).

Definition run_launch (n fuel : nat) (k : kernel) (L : launch) : res machine :=
  need launch_ok k L else "the kernel or its launch is not well formed";
  do m <- run_blocks n fuel k L (seq 0 (Z.to_nat (volume (l_grid L)))) (start k L);
  need ended m else "a thread did not end";
  Ok m.

(* ------------------------------------------------------------------ *)
(** ** Small facts the semantics rests on                              *)
(* ------------------------------------------------------------------ *)

Lemma tget_leaf : forall A (p : positive), tget p (@Leaf A) = None.
Proof. intros A []; reflexivity. Qed.

Lemma tget_tset_same : forall A (p : positive) (v : A) t, tget p (tset p v t) = Some v.
Proof. induction p; intros v [| l o r]; simpl; auto. Qed.

Lemma tget_tset_other : forall A (p q : positive) (v : A) t, p <> q -> tget p (tset q v t) = tget p t.
Proof.
  induction p; intros [q | q |] v [| l o r] H; simpl;
    rewrite ?tget_leaf; try reflexivity; try congruence;
    rewrite IHp by congruence; rewrite ?tget_leaf; reflexivity.
Qed.

Lemma tget_tmap : forall A B (f : A -> B) p t, tget p (tmap f t) = option_map f (tget p t).
Proof. induction p; intros [| l o r]; simpl; auto. Qed.

(** Two addresses share a key only if they are the same. *)
Lemma key_is_the_address : forall a b, 0 <= a -> 0 <= b -> key a = key b -> a = b.
Proof. unfold key. intros a b Ha Hb H. lia. Qed.

(** The runner takes nothing but steps of the machine, so whatever it ends
    in, [msteps] can reach. *)
Lemma msteps_trans : forall k L m1 m2 m3, msteps k L m1 m2 -> msteps k L m2 m3 -> msteps k L m1 m3.
Proof. 
  intros k L m1 m2 m3 H1 H2. induction H2 as [| a b c Hab IH Hbc]; [assumption |].
  eapply then_step; [exact (IH H1) | exact Hbc].
Qed.

Lemma keep_on_steps : forall fuel k L a m m', keep_on fuel k L a m = Ok m' -> msteps k L m m'.
Proof.
  induction fuel; intros k L a m m' H; simpl in H; [discriminate |].
  destruct (act k L a m) as [m1 | | w] eqn:E; try discriminate.
  - eapply msteps_trans; [| eapply IHfuel; exact H].
    eapply then_step; [apply no_step | exists a; exact E].
  - injection H as <-. apply no_step.
Qed.

Lemma in_turn_steps : forall l fuel k L m m', in_turn fuel k L l m = Ok m' -> msteps k L m m'.
Proof.
  induction l; intros fuel k L m m' H; simpl in H.
  - injection H as <-. apply no_step.
  - destruct (keep_on fuel k L a m) as [m1 | w] eqn:E; [| discriminate].
    eapply msteps_trans; [eapply keep_on_steps; exact E | eapply IHl; exact H].
Qed.

Lemma rounds_steps : forall n fuel k L c acts m m', rounds n fuel k L c acts m = Ok m' -> msteps k L m m'.
Proof.
  induction n; intros fuel k L c acts m m' H; simpl in H; [discriminate |].
  destruct (in_turn fuel k L acts m) as [m1 | w] eqn:E; [| discriminate].
  apply in_turn_steps in E. destruct (block_ended m1 c).
  - injection H as <-. exact E.
  - eapply msteps_trans; [exact E | eapply IHn; exact H].
Qed.

Lemma run_blocks_steps : forall cs n fuel k L m m', run_blocks n fuel k L cs m = Ok m' -> msteps k L m m'.
Proof.
  induction cs; intros n fuel k L m m' H; simpl in H.
  - injection H as <-. apply no_step.
  - destruct (rounds n fuel k L a (block_actions L a) m) as [m1 | w] eqn:E; [| discriminate].
    eapply msteps_trans; [eapply rounds_steps; exact E | eapply IHcs; exact H].
Qed.

Theorem the_runner_only_takes_steps : forall n fuel k L m,
  run_launch n fuel k L = Ok m -> msteps k L (start k L) m /\ ended m = true.
Proof.
  intros n fuel k L m H. unfold run_launch in H.
  destruct (launch_ok k L); [| discriminate].
  destruct (run_blocks n fuel k L _ (start k L)) as [m1 | w] eqn:E; [| discriminate].
  destruct (ended m1) eqn:F; [| discriminate]. injection H as <-.
  split; [eapply run_blocks_steps; exact E | exact F].
Qed.

(** A launch that has ended has no step left. *)
Lemma look_ended : forall k t, live t = false -> look k t = Ended.
Proof. intros k t H. unfold look. rewrite H. reflexivity. Qed.

Theorem an_ended_launch_has_no_step : forall k L m m', ended m = true -> ~ mstep k L m m'.
Proof.
  intros k L m m' H [a Ha].
  assert (Hdead : forall c b t th, nth_error (blocks m) c = Some b -> nth_error (threads b) t = Some th ->
                    live th = false).
  { intros c b t th Hc Ht. unfold ended in H. rewrite forallb_forall in H.
    specialize (H b (nth_error_In _ _ Hc)). rewrite forallb_forall in H.
    specialize (H th (nth_error_In _ _ Ht)). destruct (live th); [discriminate | reflexivity]. }
  assert (Hno : forall which c b ts, nth_error (blocks m) c = Some b ->
                  (forall th, In th ts -> In th (threads b)) -> common_op k which ts = None).
  { intros which c b [| t0 ts] Hc Hin; [reflexivity |].
    destruct (In_nth_error _ _ (Hin t0 (or_introl eq_refl))) as [i Hi].
    cbn [common_op]. rewrite (look_ended k t0 (Hdead c b i t0 Hc Hi)). reflexivity. }
  destruct a as [c t | c w | c]; cbn [act] in Ha;
    destruct (nth_error (blocks m) c) as [b |] eqn:Hc; try discriminate.
  - destruct (nth_error (threads b) t) as [th |] eqn:Ht; [| discriminate].
    rewrite (look_ended k th (Hdead c b t th Hc Ht)) in Ha. discriminate.
  - rewrite (Hno WarpWide c b (warp_of w (threads b)) Hc) in Ha; [discriminate |].
    unfold warp_of. intros th Hin.
    rewrite <- (firstn_skipn (32 * w) (threads b)). apply in_or_app. right.
    rewrite <- (firstn_skipn 32 (skipn (32 * w) (threads b))). apply in_or_app. left. exact Hin.
  - rewrite (Hno BlockWide c b (threads b) Hc) in Ha; [discriminate | auto].
Qed.

Print Assumptions tget_tset_same.
Print Assumptions tget_tset_other.
Print Assumptions tget_tmap.
Print Assumptions key_is_the_address.
Print Assumptions the_runner_only_takes_steps.
Print Assumptions an_ended_launch_has_no_step.
