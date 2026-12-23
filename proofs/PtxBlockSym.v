(** * One check for every launch of an int8 GEMM

    [PtxBlock.run_launch] runs one launch with numbers.  This file runs a
    kernel with UNKNOWNS: the addresses, the grid, the block's place in it, the
    tile and the K tile are variables, a byte of A or B is "row r, K tile j,
    byte c", and an accumulator is "the sum so far for row r, column n".
    [check] answers yes or no for a kernel, a shape and two label lines (the
    tops of the tile loop and of the K loop).

      [PtxBlockLaunch.a_checked_kernel_gives_the_product]: if it says yes, then
      on every launch that meets a stated contract, in every order of the
      launch's steps, C is the product and nothing else is written.

    Nothing in this file is trusted.  A mistake here can only make [check] say
    no, or make that proof fail.

    ** What the check does

    - From the block's start to the top of the tile loop, once.
    - At the top with no tile left: every thread ends and nothing is written.
    - At the top with a tile: into the K loop, to a state [loop_state] guesses
      as the loop's invariant.  The guess is not trusted: [sle] checks it.
    - The body of the K loop, once for each stage of the pipeline (the stages
      take turns, so the state comes back after that many K tiles).  Going from
      one K tile to the next only moves the variables ([kshift]).
    - Out of the K loop at every stage, for each of the eight answers to: has
      the block no K tile, is K not split, does the next tile's number wrap.
      The writes must hit each word of the tile once ([once_each]) and come
      after the last K tile, and the state must be the tile loop's again
      ([tshift]).

    An instruction, an address or a comparison it has no rule for is a no.  So
    a no does not say that a kernel is wrong.

    ** What it knows about

    The int8 GEMMs Y emits without scaling for sm_80 and later, of any shape and
    tile: their three ways to number tiles, division by a constant written as
    [mul.hi] and a shift ([magic]), guards that skip a copy or a write past the
    matrix's edge, one store or, when K is split, one atomic add per word.

    Used by: [PtxBlockSymValues.v], [PtxBlockSymRuns.v], [PtxBlockLaunch.v],
             [Int8GemmPtxLaunch.v].
    Gates:  tests/proofs_are_checked.rs *)

From Stdlib Require Import ZArith List String Bool Lia Arith.
Require Import PtxBlock.
Import ListNotations.
Local Open Scope Z_scope.

(* ------------------------------------------------------------------ *)
(** ** The shape a kernel is checked against                           *)
(* ------------------------------------------------------------------ *)

Record shape := mk_shape {
  sM : Z; sN : Z; sK : Z;             (* C is M x N, the sum is over K *)
  sCM : Z; sCN : Z; sCK : Z;          (* one tile *)
  sTM : Z; sTN : Z; sKT : Z;          (* tiles along each *)
  sG : Z;                             (* tile rows visited together *)
  sTh : nat;                          (* threads in a block *)
  sSm : Z;                            (* bytes of shared memory *)
  sSt : nat                           (* stages *)
}.

(* ------------------------------------------------------------------ *)
(** ** Values that are not known                                       *)
(* ------------------------------------------------------------------ *)

Inductive var := VGX | VGY | VCX | VCY | VCZ | VNZ | VNCT | VPID | VSH
  | VNKD | VNK | VKB | VKS | VT | VTNX | VGS | VTM | VTN | VIT.
Definition var_num (v : var) : positive :=
  match v with VGX => 1 | VGY => 2 | VCX => 3 | VCY => 4 | VCZ => 5 | VNZ => 6 | VNCT => 7 | VPID => 8
  | VSH => 9 | VNKD => 10 | VNK => 11 | VKB => 12 | VKS => 13 | VT => 14 | VTNX => 15 | VGS => 16
  | VTM => 17 | VTN => 18 | VIT => 19 end%positive.
Definition var_eqb (a b : var) : bool := Pos.eqb (var_num a) (var_num b).

Inductive expr := EV (v : var) | EC (z : Z) | EB (b : bin) (x y : expr).

Definition bin_num (b : bin) : positive :=
  match b with Add => 1 | Sub => 2 | MulLo => 3 | MulHi => 4 | Div => 5 | Rem => 6 | Min => 7
  | And => 8 | Xor => 9 | Shl => 10 | Shr => 11 end%positive.
Fixpoint expr_eqb (a b : expr) : bool :=
  match a, b with
  | EV v, EV w => var_eqb v w
  | EC x, EC y => x =? y
  | EB o x y, EB o' x' y' => Pos.eqb (bin_num o) (bin_num o') && expr_eqb x x' && expr_eqb y y'
  | _, _ => false
  end.

(** A byte of A ([false]) or B ([true]): tile row [r], K tile [j] counted
    from the loop's index, byte [c] of it. *)
Inductive sb := By (b : bool) (r j c : Z).
Definition sb_eqb (x y : sb) : bool :=
  let '(By b r j c) := x in let '(By b' r' j' c') := y in
  Bool.eqb b b' && (c =? c') && (r =? r') && (j =? j').

Inductive atom :=
  | KLt (j : Z)                       (* K tile [it + j] is there *)
  | KIn (j c : Z)                     (* byte [c] of it is below K *)
  | RLt (v : var) (c lim : Z)         (* [v + c < lim] *)
  | Never.
Definition atom_eqb (a b : atom) : bool :=
  match a, b with
  | KLt j, KLt j' => j =? j'
  | KIn j c, KIn j' c' => (j =? j') && (c =? c')
  | RLt v c l, RLt v' c' l' => var_eqb v v' && (c =? c') && (l =? l')
  | Never, Never => true
  | _, _ => false
  end.

Inductive v32 :=
  | C (z : Z)
  | L (v : var) (c : Z)               (* [v + c] *)
  | X (e : expr)
  | KO (j c : Z)                      (* where K tile [it + j] starts, plus [c] *)
  | Sz (l : list atom)                (* 16 if all hold, else 0 *)
  | FB (l : list sb)                  (* four bytes *)
  | Acc (r n h : Z).                  (* the sum so far, [h] steps into this K tile *)

Inductive buf := BA | BB | BC.
Definition buf_eqb (a b : buf) : bool :=
  match a, b with BA, BA | BB, BB | BC, BC => true | _, _ => false end.

Inductive v64 :=
  | A64 (b : option buf) (tm tn : Z) (j : option Z) (c : Z)
  | Gxy.

Inductive vp := CB (b : bool) | All (l : list atom).

(** What is known of the launch while a piece of the kernel runs. *)
Record mode := mk_mode {
  m_it0 : bool;                       (* the loop index is 0 *)
  m_first : bool;                     (* this is the block's first tile *)
  m_k : option bool;                  (* K tile [it] is there *)
  m_nk0 : option bool;                (* the block has no K tile *)
  m_nz1 : option bool;                (* K is not split *)
  m_tile : option bool;               (* there is a tile [T] *)
  m_wrap : option bool                (* the next tile id wraps *)
}.

Section Checker.
Variable k : kernel.
Variable S : shape.

(* ------------------------------------------------------------------ *)
(** ** Expressions the kernel computes and what they are               *)
(* ------------------------------------------------------------------ *)

Definition table : list (expr * var) :=
  [(EB MulLo (EV VGX) (EV VGY), VNCT);
   (EB Add (EB MulLo (EV VCY) (EV VGX)) (EV VCX), VPID);
   (EB Div (EB Sub (EB Add (EB Sub (EC (sKT S)) (EV VCZ)) (EV VNZ)) (EC 1)) (EV VNZ), VNKD);
   (EB MulLo (EV VCZ) (EC (sCK S)), VKB);
   (EB MulLo (EV VNZ) (EC (sCK S)), VKS);
   (EB Add (EV VT) (EV VNCT), VTNX)]
  ++ (if sTM S =? 1 then [(EB MulLo (EV VT) (EC (sCN S)), VTN)]
      else if sTN S =? 1 then [(EB MulLo (EV VT) (EC (sCM S)), VTM)]
      else
        let pg := EC (sG S * sTN S) in
        let first := EB MulLo (EB Div (EV VT) pg) (EC (sG S)) in
        let r := EB Rem (EV VT) pg in
        [(EB Min (EB Sub (EC (sTM S)) first) (EC (sG S)), VGS);
         (EB MulLo (EB Add first (EB Rem r (EV VGS))) (EC (sCM S)), VTM);
         (EB MulLo (EB Div r (EV VGS)) (EC (sCN S)), VTN)]).

Fixpoint look_up (e : expr) (l : list (expr * var)) : v32 :=
  match l with
  | [] => X e
  | (e', v) :: rest => if expr_eqb e e' then L v 0 else look_up e rest
  end.

Definition toe (x : v32) : option expr :=
  match x with
  | C z => Some (EC z)
  | L v c => Some (if c =? 0 then EV v else EB Add (EV v) (EC c))
  | X e => Some e
  | _ => None
  end.

(** The number a [mul.hi] by [mg] and a shift divide by, if they do so for
    every 32-bit value. *)
Definition magic (mg d : Z) : option Z :=
  let q := (two32 * d + mg - 1) / mg in
  if (0 <? mg) && (0 <? q) && (0 <=? mg * q - two32 * d) && (mg * q - two32 * d <=? d) then Some q else None.

(** Shifts and masks by constants, and the two ways a compiler writes a
    division by a constant without one, as divisions. *)
Definition plain (b : bin) (x y : expr) : bin * expr * expr :=
  match b, y with
  | Shr, EC n =>
      if (0 <=? n) && (n <? 32) then
        match x with
        | EB MulHi (EV v) (EC mg) =>
            match magic mg (2 ^ n) with Some q => (Div, EV v, EC q) | None => (Div, x, EC (2 ^ n)) end
        | _ => (Div, x, EC (2 ^ n))
        end
      else (b, x, y)
  | Sub, EB MulLo (EB Div (EV v') (EC q)) (EC q') =>
      match x with
      | EV v => if var_eqb v v' && (q =? q') && (0 <? q) then (Rem, x, EC q) else (b, x, y)
      | _ => (b, x, y)
      end
  | Shl, EC n => if (0 <=? n) && (n <? 32) then (MulLo, x, EC (2 ^ n)) else (b, x, y)
  | And, EC z => if (0 <? z) && (2 ^ Z.log2 (z + 1) =? z + 1) then (Rem, x, EC (z + 1)) else (b, x, y)
  | _, _ => (b, x, y)
  end.

Definition tiled (m : mode) : bool := match m_tile m with Some true => true | _ => false end.

Definition not_zero (m : mode) (e : expr) : bool :=
  match e with
  | EC z => negb (z =? 0)
  | EV VNZ => true
  | EV VGS => tiled m
  | _ => false
  end.

Definition sbin (m : mode) (b : bin) (x y : v32) : option v32 :=
  match x, y with
  | C a, C c => match bin_val b a c with Ok z => Some (C z) | Bad _ => None end
  | L v c, C z => match b with Add => Some (L v (c + z)) | _ =>
      match toe x with
      | Some e => let '(b', e1, e2) := plain b e (EC z) in
          if match b' with Div | Rem => not_zero m e2 | _ => true end then Some (look_up (EB b' e1 e2) table) else None
      | None => None end end
  | KO j c, C z => match b with Add => Some (KO j (c + z)) | _ => None end
  | C z, L v c => match b with Add => Some (L v (c + z)) | _ =>
      match toe y with
      | Some e => if match b with Div | Rem => not_zero m e | _ => true end then Some (look_up (EB b (EC z) e) table) else None
      | None => None end end
  | _, _ =>
      match toe x, toe y with
      | Some e1, Some e2 =>
          let '(b', e1, e2) := plain b e1 e2 in
          if match b' with Div | Rem => not_zero m e2 | _ => true end then Some (look_up (EB b' e1 e2) table) else None
      | _, _ => None
      end
  end.

Definition smad (m : mode) (x y z : v32) : option v32 :=
  match x, y, z with
  | L VIT d, L VKS 0, L VKB 0 => if (0 <=? d) && (d <=? Z.of_nat (sSt S)) then Some (KO d 0) else None
  | L VKS 0, C d, L VKB 0 => if m_it0 m && (0 <=? d) && (d <=? Z.of_nat (sSt S)) then Some (KO d 0) else None
  | _, _, _ => match sbin m MulLo x y with Some p => sbin m Add p z | None => None end
  end.

Definition sselp (x y : v32) (p : vp) : option v32 :=
  match p with
  | CB b => Some (if b then x else y)
  | All l =>
      match x, y with
      | C 16, C 0 => Some (Sz l)
      | L VNKD 0, C 0 =>
          match l with [a] => if atom_eqb a (RLt VCZ 0 (sKT S)) then Some (L VNK 0) else None | _ => None end
      | _, _ => None
      end
  end.

Definition known (o : option bool) (f : bool -> bool) : option vp := option_map (fun b => CB (f b)) o.

Definition ssetp (m : mode) (c : cmp) (x y : v32) : option vp :=
  match x, y with
  | C a, C b => Some (CB (cmp_val c a b))
  | L VIT d, L VNK 0 =>
      match c with
      | CLt => if (0 <=? d) && (d <=? Z.of_nat (sSt S)) then Some (All [KLt d]) else None
      | CGe => if d =? 0 then known (m_k m) negb else None
      | _ => None
      end
  | L VNK 0, C s =>
      match c with
      | CGt => if m_it0 m && (0 <=? s) then Some (All [KLt s]) else None
      | CEq => if s =? 0 then known (m_nk0 m) (fun b => b) else None
      | _ => None
      end
  | L VTNX 0, L VT 0 => match c with CLt => known (m_wrap m) (fun b => b) | _ => None end
  | L v d, C b =>
      match c, v with
      | CNe, VNZ => if (d =? 0) && (b =? 1) then known (m_nz1 m) negb else None
      | CGe, VT => if (d =? 0) && (b =? sTM S * sTN S) then known (m_tile m) negb else None
      | CLt, _ => Some (All [RLt v d b])
      | _, _ => None
      end
  | KO j d, C b => match c with CLt => if b =? sK S then Some (All [KIn j d]) else None | _ => None end
  | _, _ => None
  end.

Definition sand (p q : vp) : vp :=
  match p, q with
  | CB true, q => q
  | p, CB true => p
  | CB false, CB false => CB false
  | CB false, All l | All l, CB false => All (Never :: l)
  | All l, All l' => All (l ++ l')
  end.

Definition smulwide (m : mode) (x y : v32) : option v64 :=
  match x, y with
  | C a, C b => if (0 <=? a) && (a <? two32) && (0 <=? b) && (b <? two32) then Some (A64 None 0 0 None (a * b)) else None
  | L VGX 0, L VGY 0 => Some Gxy
  | L VTM c, C b => if tiled m && (0 <=? c) && (c <? sCM S) && (0 <=? b) && (b <? two32) then Some (A64 None b 0 None (c * b)) else None
  | L VTN c, C b => if tiled m && (0 <=? c) && (c <? sCN S) && (0 <=? b) && (b <? two32) then Some (A64 None 0 b None (c * b)) else None
  | _, _ => None
  end.

Definition scvt (x : v32) : option v64 :=
  match x with
  | C a => if (0 <=? a) && (a <? two64) then Some (A64 None 0 0 None a) else None
  | KO j 0 => Some (A64 None 0 0 (Some j) 0)
  | _ => None
  end.

Definition one_of {A} (x y : option A) : option (option A) :=
  match x, y with
  | None, y => Some y
  | x, None => Some x
  | _, _ => None
  end.
Definition sadd64 (x y : v64) : option v64 :=
  match x, y with
  | A64 b tm tn j c, A64 b' tm' tn' j' c' =>
      match one_of b b', one_of j j' with
      | Some b2, Some j2 => Some (A64 b2 (tm + tm') (tn + tn') j2 (c + c'))
      | _, _ => None
      end
  | _, _ => None
  end.

(* ------------------------------------------------------------------ *)
(** ** Threads and shared memory with values that are not known        *)
(* ------------------------------------------------------------------ *)

Record sthread := mk_sthread {
  slive : bool; spc : nat;
  srs : list (option v32); srds : list (option v64); sps : list (option vp);
  scm : nat; sfl : list (nat * Z * list sb)
}.

(** A shared byte: in flight, or with its marks and, if known, its value.
    An absent one has no marks and is not known. *)
Inductive sscell := SFly | SByte (v : option sb) (w : option nat) (r : readers).
Definition old : sscell := SByte None None Nobody.
Definition sat (sh : tree sscell) (o : Z) : sscell := match tget (key o) sh with Some c => c | None => old end.
Definition in_smem (o : Z) : bool := (0 <=? o) && (o <? sSm S).

Definition sread (t : nat) (sh : tree sscell) (o : Z) : option (sb * tree sscell) :=
  if in_smem o then
    match sat sh o with
    | SByte (Some v) w r => if mine t w then Some (v, tset (key o) (SByte (Some v) w (read_by t r)) sh) else None
    | _ => None
    end
  else None.
Definition scopy (t : nat) (sh : tree sscell) (o : Z) : option (tree sscell) :=
  if in_smem o then
    match sat sh o with
    | SByte _ w r => if mine t w && only_mine t r then Some (tset (key o) SFly sh) else None
    | SFly => None
    end
  else None.
Fixpoint sread_n (t : nat) (sh : tree sscell) (o : Z) (n : nat) : option (list sb * tree sscell) :=
  match n with
  | O => Some ([], sh)
  | Datatypes.S n' =>
      match sread t sh o with
      | Some (v, sh1) => match sread_n t sh1 (o + 1) n' with Some (vs, sh2) => Some (v :: vs, sh2) | None => None end
      | None => None
      end
  end.
Fixpoint scopy_n (t : nat) (sh : tree sscell) (o : Z) (n : nat) : option (tree sscell) :=
  match n with
  | O => Some sh
  | Datatypes.S n' => match scopy t sh o with Some sh1 => scopy_n t sh1 (o + 1) n' | None => None end
  end.
Fixpoint sland_bytes (t : nat) (sh : tree sscell) (o : Z) (bs : list sb) : tree sscell :=
  match bs with
  | [] => sh
  | b :: rest => sland_bytes t (tset (key o) (SByte (Some b) (Some t) Nobody) sh) (o + 1) rest
  end.
Fixpoint sland (t : nat) (done : nat -> bool) (sh : tree sscell) (fl : list (nat * Z * list sb))
  : tree sscell * list (nat * Z * list sb) :=
  match fl with
  | [] => (sh, [])
  | (g, o, bs) :: rest =>
      if done g then sland t done (sland_bytes t sh o bs) rest
      else let '(sh', fl') := sland t done sh rest in (sh', (g, o, bs) :: fl')
  end.
Definition ssettle (c : sscell) : sscell := match c with SFly => SFly | SByte v _ _ => SByte v None Nobody end.

(** The words of C a thread wrote, by row and column of the tile. *)
Definition effs := list (Z * Z).

Definition sget {A} (l : list (option A)) (n : nat) : option A := match nth_error l n with Some o => o | None => None end.
Definition sval (th : sthread) (a : src) : option v32 := match a with R n => sget (srs th) n | I z => Some (C z) end.

Definition snext (t : sthread) : sthread := mk_sthread (slive t) (Datatypes.S (spc t)) (srs t) (srds t) (sps t) (scm t) (sfl t).
Definition sto32 (t : sthread) (d : nat) (v : v32) := mk_sthread (slive t) (Datatypes.S (spc t)) (put (srs t) d (Some v)) (srds t) (sps t) (scm t) (sfl t).
Definition sto64 (t : sthread) (d : nat) (v : v64) := mk_sthread (slive t) (Datatypes.S (spc t)) (srs t) (put (srds t) d (Some v)) (sps t) (scm t) (sfl t).
Definition stopr (t : sthread) (d : nat) (v : vp) := mk_sthread (slive t) (Datatypes.S (spc t)) (srs t) (srds t) (put (sps t) d (Some v)) (scm t) (sfl t).

(* ------------------------------------------------------------------ *)
(** ** A copy, a store, an atomic add                                  *)
(* ------------------------------------------------------------------ *)

(** Is the bound [lim] met by row [r] of every tile, or by this one? *)
Definition whole_rows (tiles lim tile r : Z) : bool := (lim mod tile =? 0) || ((tiles =? 1) && (r <? lim)).

Definition kin_col (l : list atom) : option Z :=
  fold_right (fun a o => match a with KIn _ c => Some c | _ => o end) None l.

(** The size is 16 exactly when the 16 bytes are inside the matrix. *)
Definition covers_copy (v : var) (tiles lim tile r j col : Z) (l : list atom) : bool :=
  forallb (fun a => atom_eqb a (KLt j) || atom_eqb a (KIn j col) || atom_eqb a (RLt v r lim)) l
  && existsb (atom_eqb (KLt j)) l
  && (existsb (atom_eqb (KIn j col)) l || (sK S mod sCK S =? 0))
  && (existsb (atom_eqb (RLt v r lim)) l || whole_rows tiles lim tile r).

Definition sixteen (b : bool) (r j col : Z) : list sb :=
  map (fun i => By b r j (col + i)) [0; 1; 2; 3; 4; 5; 6; 7; 8; 9; 10; 11; 12; 13; 14; 15].

(** The buffer, its tiles, its bound, its tile and its tile's variable. *)
Definition side (b : bool) : var * Z * Z * Z :=
  if b then (VTN, sTN S, sN S, sCN S) else (VTM, sTM S, sM S, sCM S).

Definition copy_from (ga : v64) (go : Z) (size : v32) : option (list sb) :=
  match ga with
  | A64 (Some bf) tm tn (Some j) cst =>
      match match bf with BA => Some false | BB => Some true | BC => None end with
      | None => None
      | Some b =>
          let '(v, tiles, lim, tile) := side b in
          let '(mine, other) := if b then (tn, tm) else (tm, tn) in
          let tot := cst + go in
          let col := match size with Sz l => match kin_col l with Some c => c | None => tot mod sK S end | _ => tot mod sK S end in
          let r := (tot - col) / sK S in
          if (other =? 0) && ((mine =? sK S) || ((mine =? 0) && (tiles =? 1)))
             && (tot =? r * sK S + col) && (0 <=? r) && (r <? tile) && (0 <=? col) && (col + 16 <=? sCK S)
             && (col mod 16 =? 0) && (0 <=? j) && (j <=? Z.of_nat (sSt S)) && (0 <=? cst) && (0 <=? go)
          then match size with
               | Sz l =>
                   if if existsb (atom_eqb Never) l then (tiles =? 1) && (lim <=? r) else covers_copy v tiles lim tile r j col l
                   then Some (sixteen b r j col) else None
               | _ => None
               end
          else None
      end
  | _ => None
  end.

Definition covers_out (r n : Z) (l : list atom) : bool :=
  forallb (fun a => match a with
                    | RLt VTM r' lim => (r' / 16 =? r / 16) && (lim =? sM S) && (0 <=? r') && (r' <? sCM S)
                    | RLt VTN n' lim => (n' / 8 =? n / 8) && (lim =? sN S) && (0 <=? n') && (n' <? sCN S)
                    | _ => false
                    end) l
  && (existsb (fun a => match a with RLt VTM _ _ => true | _ => false end) l || whole_rows (sTM S) (sM S) (sCM S) r)
  && (existsb (fun a => match a with RLt VTN _ _ => true | _ => false end) l || whole_rows (sTN S) (sN S) (sCN S) n).

Definition out_word (a : v64) (o : Z) (v : v32) (l : list atom) : option (Z * Z) :=
  match a, v with
  | A64 (Some BC) tm tn None cst, Acc r n 0 =>
      if ((tm =? 4 * sN S) || ((tm =? 0) && (sTM S =? 1))) && ((tn =? 4) || ((tn =? 0) && (sTN S =? 1)))
         && (cst + o =? 4 * (sN S * r + n)) && (0 <=? r) && (r <? sCM S) && (0 <=? n) && (n <? sCN S)
         && (0 <=? cst) && (0 <=? o) && covers_out r n l
      then Some (r, n) else None
  | _, _ => None
  end.

Definition over (m : mode) : bool := match m_k m with Some false => tiled m | _ => false end.

Definition sout (m : mode) (th : sthread) (o : op) (l : list atom) : option effs :=
  match o with
  | StV2 a o v w =>
      match sget (srds th) a, sget (srs th) v, sget (srs th) w, m_nz1 m with
      | Some ga, Some x, Some y, Some true =>
          match out_word ga o x l, out_word ga (o + 4) y l with
          | Some e1, Some e2 => if over m && (snd e1 mod 2 =? 0) then Some [e1; e2] else None
          | _, _ => None
          end
      | _, _, _, _ => None
      end
  | RedAdd a o v =>
      match sget (srds th) a, sget (srs th) v, m_nz1 m with
      | Some ga, Some x, Some false =>
          match out_word ga o x l with Some e => if over m then Some [e] else None | None => None end
      | _, _, _ => None
      end
  | _ => None
  end.

(* ------------------------------------------------------------------ *)
(** ** One thread's instruction                                        *)
(* ------------------------------------------------------------------ *)

Definition ret (th : sthread) (sh : tree sscell) : option (sthread * tree sscell * effs) := Some (th, sh, []).
Definition ob {A B} (x : option A) (f : A -> option B) : option B := match x with Some a => f a | None => None end.
Notation "'try' x <- e ; f" := (ob e (fun x => f)) (at level 200, x name, e at level 100, f at level 200, right associativity).

Definition ssreg (t : nat) (s : sreg) : v32 :=
  match s with
  | TidX => C (Z.of_nat t)
  | NtidX => C (Z.of_nat (sTh S)) | NtidY => C 1 | NtidZ => C 1
  | CtaidX => L VCX 0 | CtaidY => L VCY 0 | CtaidZ => L VCZ 0
  | NctaidX => L VGX 0 | NctaidY => L VGY 0 | NctaidZ => L VNZ 0
  end.

Definition param (z : Z) : buf := if z =? 0 then BA else if z =? 1 then BB else BC.

Definition swaited (t : nat) (done : nat -> bool) (th : sthread) (sh : tree sscell) : sthread * tree sscell :=
  let '(sh', fl') := sland t done sh (sfl th) in
  (mk_sthread (slive th) (Datatypes.S (spc th)) (srs th) (srds th) (sps th) (scm th) fl', sh').

Definition sexec (m : mode) (t : nat) (th : sthread) (sh : tree sscell) (o : op) : option (sthread * tree sscell * effs) :=
  match o with
  | LdParam d p => try z <- arg_of p (k_params k) [0; 1; 2]; ret (sto64 th d (A64 (Some (param z)) 0 0 None 0)) sh
  | CvtaGlobal d a => try v <- sget (srds th) a; ret (sto64 th d v) sh
  | MovSreg d s => ret (sto32 th d (ssreg t s)) sh
  | MovSym d _ => ret (sto32 th d (L VSH 0)) sh
  | Mov d a => try v <- sval th a; ret (sto32 th d v) sh
  | MovB d z => ret (sto32 th d (C z)) sh
  | Bin b d x y => try u <- sval th x; try v <- sval th y; try z <- sbin m b u v; ret (sto32 th d z) sh
  | MadLo d x y z => try u <- sval th x; try v <- sval th y; try w <- sval th z; try r <- smad m u v w; ret (sto32 th d r) sh
  | Selp d x y q => try u <- sval th x; try v <- sval th y; try p <- sget (sps th) q; try r <- sselp u v p; ret (sto32 th d r) sh
  | MulWide d x y => try u <- sval th x; try v <- sval th y; try r <- smulwide m u v; ret (sto64 th d r) sh
  | CvtU64 d a => try v <- sget (srs th) a; try r <- scvt v; ret (sto64 th d r) sh
  | AddS64 d a b => try u <- sget (srds th) a; try v <- sget (srds th) b; try r <- sadd64 u v; ret (sto64 th d r) sh
  | Setp c q x y => try u <- sval th x; try v <- sval th y; try r <- ssetp m c u v; ret (stopr th q r) sh
  | Setp64 CGt q a z => try u <- sget (srds th) a; (match u with Gxy => if z =? 4294967295 then ret (stopr th q (CB false)) sh else None | _ => None end)
  | AndPred d a b => try u <- sget (sps th) a; try v <- sget (sps th) b; ret (stopr th d (sand u v)) sh
  | Bra l => try i <- label_at l (k_body k) 0; ret (mk_sthread (slive th) i (srs th) (srds th) (sps th) (scm th) (sfl th)) sh
  | Ret => ret (mk_sthread false (spc th) (srs th) (srds th) (sps th) (scm th) (sfl th)) sh
  | CpAsync a o ga go n =>
      try s <- sget (srs th) a; try g <- sget (srds th) ga; try z <- sget (srs th) n;
      match s with
      | L VSH c =>
          let off := c + o in
          if tiled m && in_smem c && (off mod 16 =? 0) then
            try bs <- copy_from g go z; try sh' <- scopy_n t sh off 16;
            Some (mk_sthread (slive th) (Datatypes.S (spc th)) (srs th) (srds th) (sps th) (scm th) (sfl th ++ [(scm th, off, bs)]), sh', [])
          else None
      | _ => None
      end
  | CpCommit => ret (mk_sthread (slive th) (Datatypes.S (spc th)) (srs th) (srds th) (sps th) (Datatypes.S (scm th)) (sfl th)) sh
  | CpWaitGroup n => let r := swaited t (fun g => Nat.ltb (g + n) (scm th)) th sh in Some (fst r, snd r, [])
  | CpWaitAll => let r := swaited t (fun _ => true) th sh in Some (fst r, snd r, [])
  | StV2 _ _ _ _ | RedAdd _ _ _ => try e <- sout m th o []; Some (snext th, sh, e)
  | _ => None
  end.

(** What a thread does next: a step of its own, wait, or nothing. *)
Inductive next_step := Own (r : option (sthread * tree sscell * effs)) | Together (o : op) | Over.

Definition sstep (m : mode) (t : nat) (th : sthread) (sh : tree sscell) : next_step :=
  if negb (slive th) then Over else
  let run o := match kind_of o with OneThread => Own (sexec m t th sh o) | _ => Together o end in
  match nth_error (k_body k) (spc th) with
  | None => Own (sexec m t th sh Ret)
  | Some (Label _) | Some (Note _) => Own (ret (snext th) sh)
  | Some (Ins Always o) => run o
  | Some (Ins (GIf q) o) =>
      match sget (sps th) q with
      | Some (CB true) => run o
      | Some (CB false) => Own (ret (snext th) sh)
      | Some (All l) =>
          if existsb (atom_eqb Never) l then Own (ret (snext th) sh)
          else Own (try e <- sout m th o l; Some (snext th, sh, e))
      | None => Own None
      end
  | Some (Ins (GIfNot q) o) =>
      match sget (sps th) q with
      | Some (CB false) => run o
      | Some (CB true) => Own (ret (snext th) sh)
      | _ => Own None
      end
  end.

(** One thread, until it waits for others, ends, or is at [stop]. *)
Fixpoint srun (fuel : nat) (m : mode) (stop : nat) (t : nat) (th : sthread) (sh : tree sscell) (e : effs)
  : option (sthread * tree sscell * effs) :=
  match fuel with
  | O => None
  | Datatypes.S f =>
      if slive th && Nat.eqb (spc th) stop then Some (th, sh, e)
      else match sstep m t th sh with
           | Own (Some (th', sh', e')) => srun f m stop t th' sh' (e ++ e')
           | Own None => None
           | Together _ | Over => Some (th, sh, e)
           end
  end.

Fixpoint srun_all (fuel : nat) (m : mode) (stop : nat) (t : nat) (ts : list sthread) (sh : tree sscell)
  : option (list sthread * tree sscell * list (nat * effs)) :=
  match ts with
  | [] => Some ([], sh, [])
  | th :: rest =>
      try r <- srun fuel m stop t th sh [];
      let '(th', sh1, e) := r in
      try r2 <- srun_all fuel m stop (Datatypes.S t) rest sh1;
      let '(rest', sh2, es) := r2 in
      Some (th' :: rest', sh2, match e with [] => es | _ => (t, e) :: es end)
  end.

(* ------------------------------------------------------------------ *)
(** ** A warp's instruction                                            *)
(* ------------------------------------------------------------------ *)

Fixpoint oall {A B} (f : A -> option B) (l : list A) : option (list B) :=
  match l with
  | [] => Some []
  | x :: rest => try y <- f x; try ys <- oall f rest; Some (y :: ys)
  end.

Definition nth2 {A} (l : list (list A)) (p q : nat) : option A := try row <- nth_error l p; nth_error row q.

Fixpoint sread_rows (first : nat) (sh : tree sscell) (os : list Z) : option (list (list sb) * tree sscell) :=
  match os with
  | [] => Some ([], sh)
  | o :: rest =>
      if o mod 16 =? 0 then
        try r <- sread_n first sh o 16;
        try s <- sread_rows (Datatypes.S first) (snd r) rest;
        Some (fst r :: fst s, snd s)
      else None
  end.

Definition four_bytes (rows : list (list sb)) (l m : nat) : option v32 :=
  let p := (8 * m + l / 4)%nat in let q := (4 * (l mod 4))%nat in
  try a <- nth2 rows p (q + 0); try b <- nth2 rows p (q + 1); try c <- nth2 rows p (q + 2); try d <- nth2 rows p (q + 3);
  Some (FB [a; b; c; d]).

Definition sput4 (t : sthread) (q : quad) (f : nat -> option v32) : option sthread :=
  let '(a, b, c, d) := q in
  try x <- f 0%nat; try y <- f 1%nat; try z <- f 2%nat; try w <- f 3%nat;
  Some (mk_sthread (slive t) (Datatypes.S (spc t)) (put (put (put (put (srs t) a (Some x)) b (Some y)) c (Some z)) d (Some w))
          (srds t) (sps t) (scm t) (sfl t)).

Fixpoint seach (f : nat -> sthread -> option sthread) (i : nat) (l : list sthread) : option (list sthread) :=
  match l with
  | [] => Some []
  | t :: rest => try t' <- f i t; try rest' <- seach f (Datatypes.S i) rest; Some (t' :: rest')
  end.

Definition bytes_of (v : option v32) : option (list sb) :=
  match v with Some (FB [a; b; c; d]) => Some [a; b; c; d] | _ => None end.
Definition sbytes (th : sthread) (rs : list nat) : option (list sb) :=
  try l <- oall (fun r => bytes_of (sget (srs th) r)) rs; Some (List.concat l).

Definition is_by (b : bool) (r c : Z) (x : option sb) : bool :=
  match x with Some y => sb_eqb y (By b r 0 c) | None => false end.
(** A row of the fragment is bytes [32 h .. 32 h + 31] of one row of the tile. *)
Definition frag (b : bool) (f : nat -> option sb) : option (Z * Z) :=
  match f 0%nat with
  | Some (By _ r _ c) =>
      let h := c / 32 in
      if (0 <=? h) && forallb (fun i => is_by b r (32 * h + Z.of_nat i) (f i)) (seq 0 32) then Some (r, h) else None
  | None => None
  end.
Definition a_frag (lanes : list (list sb)) (i : nat) : option (Z * Z) :=
  frag false (fun x => nth2 lanes (4 * (i mod 8) + (x mod 16) / 4) (4 * (2 * (x / 16) + i / 8) + x mod 4)).
Definition b_frag (lanes : list (list sb)) (j : nat) : option (Z * Z) :=
  frag true (fun x => nth2 lanes (4 * j + (x mod 16) / 4) (4 * (x / 16) + x mod 4)).

Definition sums (m : mode) (old : option v32) (a b : option (Z * Z)) : option v32 :=
  match old, a, b with
  | Some (Acc r n h), Some (r', h'), Some (n', h2) =>
      if (r =? r') && (n =? n') && (h =? h') && (h =? h2) then Some (Acc r n (h + 1)) else None
  | Some (C 0), Some (r, 0), Some (n, 0) => if m_it0 m then Some (Acc r n 1) else None
  | _, _, _ => None
  end.

Definition qnth (q : quad) (d : nat) : nat :=
  let '(a, b, c, e) := q in match d with 0 => a | 1 => b | 2 => c | _ => e end%nat.

Definition swarp (m : mode) (first : nat) (ts : list sthread) (sh : tree sscell) (o : op)
  : option (list sthread * tree sscell) :=
  match o with
  | LdMatrix d a off =>
      try os <- oall (fun t => match sget (srs t) a with Some (L VSH c) => if in_smem c then Some (c + off) else None | _ => None end) ts;
      try r <- sread_rows first sh os;
      try ts' <- seach (fun l t => sput4 t d (four_bytes (fst r) l)) 0 ts;
      Some (ts', snd r)
  | Mma d (a1, a2, a3, a4) (b1, b2) c =>
      try la <- oall (fun t => sbytes t [a1; a2; a3; a4]) ts;
      try lb <- oall (fun t => sbytes t [b1; b2]) ts;
      let rows := map (a_frag la) (seq 0 16) in
      let cols := map (b_frag lb) (seq 0 8) in
      try ts' <- seach (fun l t => sput4 t d (fun e =>
        sums m (sget (srs t) (qnth c e)) (nth (l / 4 + 8 * (e / 2)) rows None) (nth (2 * (l mod 4) + e mod 2) cols None))) 0 ts;
      Some (ts', sh)
  | _ => None
  end.

(* ------------------------------------------------------------------ *)
(** ** A block                                                         *)
(* ------------------------------------------------------------------ *)

Record sblock := mk_sblock { sts : list sthread; ssh : tree sscell }.

(** The warp-wide instruction or barrier a thread is at.  It may have no
    guard: a guard could hold in one thread and fail in the next. *)
Definition sop (th : sthread) : option op :=
  match nth_error (k_body k) (spc th) with
  | Some (Ins Always o) => match kind_of o with OneThread => None | _ => Some o end
  | _ => None
  end.

Definition same_line (th0 : sthread) (ts : list sthread) : bool :=
  forallb (fun t => slive t && Nat.eqb (spc t) (spc th0)) ts.

Fixpoint swarps (n : nat) (m : mode) (first : nat) (ts : list sthread) (sh : tree sscell) (o : op)
  : option (list sthread * tree sscell) :=
  match n with
  | O => match ts with [] => Some ([], sh) | _ => None end
  | Datatypes.S n' =>
      let mine := firstn 32 ts in
      if Nat.eqb (List.length mine) 32 then
        try r <- swarp m first mine sh o;
        try s <- swarps n' m (first + 32) (skipn 32 ts) (snd r) o;
        Some (fst r ++ fst s, snd s)
      else None
  end.

(** Where a block stops: every thread at the line [stop], or every thread over. *)
Definition stopped (stop : nat) (ts : list sthread) : bool :=
  forallb (fun t => slive t && Nat.eqb (spc t) stop) ts || forallb (fun t => negb (slive t)) ts.

Fixpoint brun (rounds fuel : nat) (m : mode) (stop : nat) (b : sblock) : option (sblock * list (nat * effs)) :=
  match rounds with
  | O => None
  | Datatypes.S n =>
      try r <- srun_all fuel m stop 0 (sts b) (ssh b);
      let '(ts, sh, e) := r in
      if stopped stop ts then Some (mk_sblock ts sh, e)
      else match ts with
           | [] => None
           | th0 :: _ =>
               try o <- sop th0;
               if same_line th0 ts then
                 try b' <- match kind_of o with
                           | BlockWide => Some (mk_sblock (map snext ts) (tmap ssettle sh))
                           | _ => try r <- swarps (sTh S / 32) m 0 ts sh o; Some (mk_sblock (fst r) (snd r))
                           end;
                 try r2 <- brun n fuel m stop b';
                 Some (fst r2, e ++ snd r2)
               else None
           end
  end.

(** The first step from a line [stop] itself, so that a loop's own top is not
    where its body stops at once. *)
Definition sfirst (m : mode) (b : sblock) : option sblock :=
  try ts <- oall (fun th => match sstep m 0 th (ssh b) with
                            | Own (Some (th', _, _)) =>
                                match nth_error (k_body k) (spc th) with Some (Label _) => Some th' | _ => None end
                            | _ => None
                            end) (sts b);
  Some (mk_sblock ts (ssh b)).

Definition piece (rounds fuel : nat) (m : mode) (stop : nat) (b : sblock) : option (sblock * list (nat * effs)) :=
  try b' <- sfirst m b; brun rounds fuel m stop b'.

(* ------------------------------------------------------------------ *)
(** ** One state says less than another                                *)
(* ------------------------------------------------------------------ *)

Fixpoint list_eqb {A} (f : A -> A -> bool) (a b : list A) : bool :=
  match a, b with
  | [], [] => true
  | x :: a', y :: b' => f x y && list_eqb f a' b'
  | _, _ => false
  end.
Definition oeqb {A} (f : A -> A -> bool) (a b : option A) : bool :=
  match a, b with Some x, Some y => f x y | None, None => true | _, _ => false end.

Definition v32_le (m : mode) (x y : v32) : bool :=
  match x, y with
  | C 0, L VIT 0 => m_it0 m
  | C 0, Acc _ _ 0 => m_it0 m
  | L VPID 0, L VT 0 => m_first m
  | C a, C b => a =? b
  | L v c, L v' c' => var_eqb v v' && (c =? c')
  | X e, X e' => expr_eqb e e'
  | KO j c, KO j' c' => (j =? j') && (c =? c')
  | Sz l, Sz l' => list_eqb atom_eqb l l'
  | FB l, FB l' => list_eqb sb_eqb l l'
  | Acc r n h, Acc r' n' h' => (r =? r') && (n =? n') && (h =? h')
  | _, _ => false
  end.
Definition v64_le (x y : v64) : bool :=
  match x, y with
  | A64 b tm tn j c, A64 b' tm' tn' j' c' => oeqb buf_eqb b b' && (tm =? tm') && (tn =? tn') && oeqb Z.eqb j j' && (c =? c')
  | Gxy, Gxy => true
  | _, _ => false
  end.
Definition vp_le (x y : vp) : bool :=
  match x, y with
  | CB a, CB b => Bool.eqb a b
  | All l, All l' => list_eqb atom_eqb l l'
  | _, _ => false
  end.
(** A register that is not known in the second state may be anything. *)
Definition ole {A} (f : A -> A -> bool) (a b : option A) : bool :=
  match b with None => true | Some y => match a with Some x => f x y | None => false end end.

Definition fl_eqb (a b : nat * Z * list sb) : bool :=
  let '(g, o, l) := a in let '(g', o', l') := b in Nat.eqb g g' && (o =? o') && list_eqb sb_eqb l l'.

Definition sth_le (m : mode) (a b : sthread) : bool :=
  Bool.eqb (slive a) (slive b) && Nat.eqb (spc a) (spc b)
  && list_eqb (ole (v32_le m)) (srs a) (srs b) && list_eqb (ole v64_le) (srds a) (srds b)
  && list_eqb (ole vp_le) (sps a) (sps b) && Nat.eqb (scm a) (scm b) && list_eqb fl_eqb (sfl a) (sfl b).

Definition readers_eqb (a b : readers) : bool :=
  match a, b with Nobody, Nobody | Several, Several => true | Only t, Only u => Nat.eqb t u | _, _ => false end.
Definition cell_le (a b : sscell) : bool :=
  match a, b with
  | SFly, SFly => true
  | SByte v w r, SByte v' w' r' => ole sb_eqb v v' && oeqb Nat.eqb w w' && readers_eqb r r'
  | _, _ => false
  end.
Definition ocell (c : option sscell) : sscell := match c with Some c => c | None => old end.
(** Every cell of the first tree is at most the same cell of an empty one. *)
Fixpoint tle_leaf (a : tree sscell) : bool :=
  match a with Leaf => true | Node l o r => cell_le (ocell o) old && tle_leaf l && tle_leaf r end.
Fixpoint leaf_tle (b : tree sscell) : bool :=
  match b with Leaf => true | Node l o r => cell_le old (ocell o) && leaf_tle l && leaf_tle r end.
Fixpoint tle (a b : tree sscell) : bool :=
  match a, b with
  | Leaf, b => leaf_tle b
  | a, Leaf => tle_leaf a
  | Node l o r, Node l' o' r' => cell_le (ocell o) (ocell o') && tle l l' && tle r r'
  end.
Definition sle (m : mode) (a b : sblock) : bool :=
  list_eqb (sth_le m) (sts a) (sts b) && tle (ssh a) (ssh b).

(* ------------------------------------------------------------------ *)
(** ** The same machine, one K tile on; one output tile on             *)
(* ------------------------------------------------------------------ *)

Definition back1 (x : sb) : sb := let '(By b r j c) := x in By b r (j - 1) c.
Definition k32 (x : v32) : option v32 :=
  match x with
  | C z => Some (C z)
  | L VIT c => Some (L VIT (c - 1))
  | L v c => Some (L v c)
  | X _ | Sz _ => None
  | KO j c => Some (KO (j - 1) c)
  | FB l => Some (FB (map back1 l))
  | Acc r n h => if h * 32 =? sCK S then Some (Acc r n 0) else None
  end.
Definition k64 (x : v64) : option v64 :=
  match x with
  | A64 b tm tn j c => Some (A64 b tm tn (option_map (fun j => j - 1) j) c)
  | Gxy => Some Gxy
  end.
Definition kpr (x : vp) : option vp :=
  match x with
  | CB b => Some (CB b)
  | All l => if forallb (fun a => match a with RLt VIT _ _ => false | RLt _ _ _ => true | _ => false end) l then Some (All l) else None
  end.
Definition kcell (c : sscell) : sscell :=
  match c with SFly => SFly | SByte v w r => SByte (option_map back1 v) w r end.

(** [d] copy groups were closed in between. *)
Definition kth (d : nat) (t : sthread) : option sthread :=
  if Nat.leb d (scm t) && forallb (fun f => Nat.leb d (fst (fst f))) (sfl t) then
    Some (mk_sthread (slive t) (spc t) (map (fun o => ob o k32) (srs t)) (map (fun o => ob o k64) (srds t))
            (map (fun o => ob o kpr) (sps t)) (scm t - d)
            (map (fun f => let '(g, o, l) := f in ((g - d)%nat, o, map back1 l)) (sfl t)))
  else None.
Definition kshift (d : nat) (b : sblock) : option sblock :=
  try ts <- oall (kth d) (sts b); Some (mk_sblock ts (tmap kcell (ssh b))).

Definition tile_free (v : var) : bool :=
  match v with VT | VTNX | VGS | VTM | VTN | VIT => false | _ => true end.
Definition t32 (x : v32) : option v32 :=
  match x with
  | C z => Some (C z)
  | L VTNX 0 => Some (L VT 0)
  | L v c => if tile_free v then Some (L v c) else None
  | _ => None
  end.
Definition t64 (x : v64) : option v64 :=
  match x with
  | A64 b 0 0 None c => Some (A64 b 0 0 None c)
  | Gxy => Some Gxy
  | _ => None
  end.
Definition tpr (x : vp) : option vp :=
  match x with
  | CB b => Some (CB b)
  | All l => if forallb (fun a => match a with RLt v _ _ => tile_free v | _ => false end) l then Some (All l) else None
  end.
Definition tcell (c : sscell) : sscell := match c with SFly => SFly | SByte _ w r => SByte None w r end.
Definition tth (d : nat) (t : sthread) : option sthread :=
  match sfl t with
  | [] => if Nat.leb d (scm t) then
            Some (mk_sthread (slive t) (spc t) (map (fun o => ob o t32) (srs t)) (map (fun o => ob o t64) (srds t))
                    (map (fun o => ob o tpr) (sps t)) (scm t - d) [])
          else None
  | _ => None
  end.
Definition tshift (d : nat) (b : sblock) : option sblock :=
  try ts <- oall (tth d) (sts b); Some (mk_sblock ts (tmap tcell (ssh b))).

(* ------------------------------------------------------------------ *)
(** ** Every word of the tile once                                     *)
(* ------------------------------------------------------------------ *)

Fixpoint distinct (seen : tree unit) (l : list (Z * Z)) : bool :=
  match l with
  | [] => true
  | (r, n) :: rest =>
      let p := key (r * sCN S + n) in
      match tget p seen with Some _ => false | None => distinct (tset p tt seen) rest end
  end.
Definition in_tile (w : Z * Z) : bool :=
  let '(r, n) := w in (0 <=? r) && (r <? sCM S) && (0 <=? n) && (n <? sCN S).
(** A word that some tile of the kernel has. *)
Definition possible (w : Z * Z) : bool :=
  let '(r, n) := w in (negb (sTM S =? 1) || (r <? sM S)) && (negb (sTN S =? 1) || (n <? sN S)).
Definition words : Z := (if sTM S =? 1 then Z.min (sM S) (sCM S) else sCM S) * (if sTN S =? 1 then Z.min (sN S) (sCN S) else sCN S).
Definition once_each (e : list (nat * effs)) : bool :=
  let l := flat_map snd e in
  forallb in_tile l && distinct Leaf l && (Z.of_nat (List.length (filter possible l)) =? words).

(* ------------------------------------------------------------------ *)
(** ** The whole check                                                 *)
(* ------------------------------------------------------------------ *)

Definition shape_ok : bool :=
  (0 <? sM S) && (0 <? sN S) && (0 <? sK S) && (0 <? sCM S) && (0 <? sCN S) && (0 <? sCK S)
  && (sM S mod 16 =? 0) && (sN S mod 8 =? 0) && (sK S mod 32 =? 0)
  && (sCM S mod 16 =? 0) && (sCN S mod 8 =? 0) && (sCK S mod 32 =? 0)
  && (sTM S =? (sM S + sCM S - 1) / sCM S) && (sTN S =? (sN S + sCN S - 1) / sCN S) && (sKT S =? (sK S + sCK S - 1) / sCK S)
  && (0 <? sG S) && (sG S * sTN S <? two32) && (sTM S * sTN S <? two32)
  && (sTM S * sCM S <? two32) && (sTN S * sCN S <? two32) && (sKT S * sCK S + sCK S <? two32)
  && (sKT S + Z.of_nat (sSt S) + 1 <? two32) && (4 * sN S <? two32)
  && (0 <? Z.of_nat (sTh S)) && (Nat.eqb (sTh S mod 32) 0) && (Z.of_nat (sTh S) <? two32)
  && (0 <? sSm S) && (sSm S <? two32) && Nat.ltb 0 (sSt S)
  && Nat.eqb (List.length (k_params k)) 3.

Definition m_start := mk_mode false false None None None None None.
Definition m_no_tile := mk_mode false false None None None (Some false) None.
Definition m_first_tile := mk_mode true true None None None (Some true) None.
Definition m_enter := mk_mode true false None None None (Some true) None.
Definition m_body (z : bool) := mk_mode z false (Some true) None None (Some true) None.
Definition m_exit (nk0 : bool) (nz1 wrap : bool) := mk_mode false false (Some false) (Some nk0) (Some nz1) (Some true) (Some wrap).

Definition new_sthread : sthread :=
  mk_sthread true 0 (repeat None (count (n32 k))) (repeat None (count (n64 k))) (repeat None (count (npr k))) 0 [].
Definition s_start : sblock := mk_sblock (repeat new_sthread (sTh S)) Leaf.

Definition none_written (r : sblock * list (nat * effs)) : option sblock := match snd r with [] => Some (fst r) | _ => None end.

(** The register the loop top at [h] compares. *)
Definition loop_reg (h : nat) : option nat :=
  match nth_error (k_body k) (Datatypes.S h) with Some (Ins Always (Setp CGe _ (R n) _)) => Some n | _ => None end.

Definition set_reg (n : nat) (v : v32) (b : sblock) : sblock :=
  mk_sblock (map (fun t => mk_sthread (slive t) (spc t) (put (srs t) n (Some v)) (srds t) (sps t) (scm t) (sfl t)) (sts b)) (ssh b).

(** A guess at the loop's invariant: the zeros that the first pass turns into
    sums were sums already, and what depends on the K tile is not needed.
    Nothing trusts it: [sle] checks it. *)
Definition guess32 (x y : option v32) : option v32 :=
  match x, y with
  | Some (C 0), Some (Acc r n _) => Some (Acc r n 0)
  | Some (KO _ _), _ | Some (Sz _), _ | Some (X _), _ => None
  | _, _ => x
  end.
Definition guess64 (x : option v64) : option v64 := match x with Some (A64 _ _ _ (Some _) _) => None | _ => x end.
Definition guessp (x : option vp) : option vp := match x with Some (All _) => ob x kpr | _ => x end.
Fixpoint zip {A B C} (f : A -> B -> C) (a : list A) (b : list B) : list C :=
  match a, b with x :: a', y :: b' => f x y :: zip f a' b' | _, _ => [] end.
Definition guess (b after : sblock) : sblock :=
  mk_sblock (zip (fun t u => mk_sthread (slive t) (spc t) (zip guess32 (srs t) (srs u)) (map guess64 (srds t)) (map guessp (sps t)) (scm t) (sfl t)) (sts b) (sts after)) (ssh b).

Definition commits_of (b : sblock) : nat := match sts b with t :: _ => scm t | [] => 0%nat end.

Variables (rounds fuel : nat) (tl h : nat).

(** From the loop's top in phase [b]: every way out, back to the tile loop. *)
Definition exit_ok (st b : sblock) (nk0 nz1 wrap : bool) : bool :=
  match piece rounds fuel (m_exit nk0 nz1 wrap) tl b with
  | Some (b', e) =>
      (if nk0 then match e with [] => true | _ => false end else once_each e)
      && (if wrap then forallb (fun t => negb (slive t)) (sts b')
          else match tshift (commits_of b' - commits_of st) b' with Some b2 => sle m_start b2 st | None => false end)
  | None => false
  end.
Definition exits_ok (st b : sblock) : bool :=
  exit_ok st b true true false && exit_ok st b true true true && exit_ok st b true false false && exit_ok st b true false true
  && exit_ok st b false true false && exit_ok st b false true true && exit_ok st b false false false && exit_ok st b false false true.

(** The loop's body, once for each stage, back to where it began. *)
Fixpoint loop_ok (n : nat) (st inv0 b : sblock) : bool :=
  match n with
  | O => sle m_start b inv0
  | Datatypes.S n' =>
      exits_ok st b &&
      match ob (piece rounds fuel (m_body false) h b) none_written with
      | Some b' => match kshift (commits_of b' - commits_of b) b' with Some b2 => loop_ok n' st inv0 b2 | None => false end
      | None => false
      end
  end.

Definition tile_state : option sblock :=
  try s1 <- ob (brun rounds fuel m_start tl s_start) none_written;
  try n <- loop_reg tl; Some (set_reg n (L VT 0) s1).
Definition loop_state (st : sblock) : option sblock :=
  try s2 <- ob (piece rounds fuel m_enter h st) none_written;
  try n <- loop_reg h;
  let s2' := set_reg n (L VIT 0) s2 in
  try after <- piece rounds fuel (m_body true) h s2';
  Some (guess s2' (fst after)).

Definition check : bool :=
  shape_ok && wf_kernel k &&
  match ob (brun rounds fuel m_start tl s_start) none_written, tile_state with
  | Some s1, Some st =>
      sle (mk_mode false true None None None None None) s1 st
      && match ob (piece rounds fuel m_no_tile tl st) none_written with
         | Some b => forallb (fun t => negb (slive t)) (sts b)
         | None => false
         end
      && match ob (piece rounds fuel m_enter h st) none_written, loop_state st with
         | Some s2, Some inv0 => sle m_enter s2 inv0 && loop_ok (sSt S) st inv0 inv0
         | _, _ => false
         end
  | _, _ => false
  end.
End Checker.

Print Assumptions check.
