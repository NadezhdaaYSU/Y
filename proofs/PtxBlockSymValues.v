(** * What the check's unknowns stand for

    [PtxBlockSym.check] computes with unknowns.  This file says what each one
    is in a real launch ([env], [ev32], [ev64], [evp]) and proves its rules
    about values, one by one:

    - arithmetic, comparisons and selections ([sbin_ok], [smad_ok],
      [ssetp_ok], [sselp_ok], ...), wraps at 2^32 and 2^64 included, and
      division written as a multiply-high and a shift ([magic_divides]);
    - a copy reads the 16 bytes of A or B it is said to read, or is of size 0
      exactly when they are outside the matrix, and then they count as zeros
      ([copy_ok]);
    - a store and an atomic add change the word of C they are said to change
      and no other ([store_word], [add_word_ok]), and the guard of a write holds
      exactly when its word is in the matrix ([out_word_ok]).

    What is taken as true of the launch is in [envok], [tile_facts] and
    [launch_facts].  [PtxBlockLaunch.v] proves all three from the contract.

    Used by: [PtxBlockSymRuns.v], [PtxBlockLaunch.v].
    Gates:  tests/proofs_are_checked.rs *)

From Stdlib Require Import ZArith List String Bool Lia Arith.
Require Import PtxBlock PtxBlockOrders PtxBlockSym.
Import ListNotations.
Local Open Scope Z_scope.

(* ------------------------------------------------------------------ *)
(** ** What the unknown values stand for                               *)
(* ------------------------------------------------------------------ *)

(** The launch as one block at one tile and one K tile sees it: the values of
    the variables, the three buffers, global memory, and how many copy groups
    were closed before the piece of the run at hand. *)
Record env := mk_env { ev : var -> Z; pbuf : buf -> Z; gm : Z -> option Z; cb : nat }.

Definition binz (b : bin) (x y : Z) : Z := match bin_val b x y with Ok z => z | Bad _ => 0 end.
Fixpoint evx (E : env) (e : expr) : Z :=
  match e with EV v => ev E v | EC z => z | EB b x y => binz b (evx E x) (evx E y) end.

Section Meaning.
Variable S : shape.
Variable E : env.

(** Where the block's K tile [J] starts in a row; is byte [c] of it in the
    matrix; the byte. *)
Definition koff (J : Z) : Z := u32 (J * ev E VKS + ev E VKB).
Definition t_of (b : bool) : Z := if b then ev E VTN else ev E VTM.
Definition lim_of (b : bool) : Z := if b then sN S else sM S.
Definition tile_of (b : bool) : Z := if b then sCN S else sCM S.
Definition buf_of (b : bool) : buf := if b then BB else BA.
Definition active (b : bool) (r J c : Z) : bool :=
  (J <? ev E VNK) && (t_of b + r <? lim_of b) && (koff J + c <? sK S).
Definition gbyte (a : Z) : Z := match gm E a with Some v => v | None => 0 end.
Definition fb (b : bool) (r J c : Z) : Z :=
  if active b r J c then gbyte (pbuf E (buf_of b) + (t_of b + r) * sK S + koff J + c) else 0.

(** The sum: 32 products, the steps of one K tile, the K tiles before. *)
Definition dotk (r n J h : Z) : Z :=
  dot (map (fun i => sbyte (fb false r J (32 * h + Z.of_nat i))) (seq 0 32))
      (map (fun i => sbyte (fb true n J (32 * h + Z.of_nat i))) (seq 0 32)).
Fixpoint part (r n J : Z) (h : nat) : Z := match h with O => 0 | Datatypes.S h' => part r n J h' + dotk r n J (Z.of_nat h') end.
Fixpoint total (r n : Z) (i : nat) : Z :=
  match i with O => 0 | Datatypes.S i' => total r n i' + part r n (Z.of_nat i') (Z.to_nat (sCK S / 32)) end.
Definition acc (r n h : Z) : Z := u32 (total r n (Z.to_nat (ev E VIT)) + part r n (ev E VIT) (Z.to_nat h)).

Definition evb (x : sb) : Z := let '(By b r j c) := x in fb b r (ev E VIT + j) c.
Definition eva (a : atom) : bool :=
  match a with
  | KLt j => ev E VIT + j <? ev E VNK
  | KIn j c => u32 (koff (ev E VIT + j) + c) <? sK S
  | RLt v c lim => u32 (ev E v + c) <? lim
  | Never => false
  end.
Definition evp (p : vp) : bool := match p with CB b => b | All l => forallb eva l end.
Definition ev32 (x : v32) : Z :=
  match x with
  | C z => z
  | L v c => u32 (ev E v + c)
  | X e => evx E e
  | KO j c => u32 (koff (ev E VIT + j) + c)
  | Sz l => if forallb eva l then 16 else 0
  | FB l => of_bytes (map evb l)
  | Acc r n h => acc r n h
  end.
Definition oz (o : option Z) : Z := match o with Some z => z | None => 0 end.
Definition ev64 (x : v64) : Z :=
  match x with
  | A64 b tm tn j c =>
      u64 (oz (option_map (pbuf E) b) + tm * ev E VTM + tn * ev E VTN + oz (option_map (fun j => koff (ev E VIT + j)) j) + c)
  | Gxy => ev E VGX * ev E VGY
  end.
End Meaning.

(* ------------------------------------------------------------------ *)
(** ** What is taken for true of them                                  *)
(* ------------------------------------------------------------------ *)

Definition is_true_for {A} (o : option A) (f : A -> Prop) : Prop := match o with Some a => f a | None => True end.

(** A tile there is lies in the matrices. *)
Record tile_facts (S : shape) (E : env) : Prop := {
  tm_low : 0 <= ev E VTM; tn_low : 0 <= ev E VTN;
  tm_high : ev E VTM + sCM S <= sTM S * sCM S; tn_high : ev E VTN + sCN S <= sTN S * sCN S;
  tm_whole : ev E VTM mod sCM S = 0; tn_whole : ev E VTN mod sCN S = 0;
  gs_pos : 0 < ev E VGS
}.

Record envok (S : shape) (E : env) (m : mode) : Prop := {
  ev_range : forall v, 0 <= ev E v < two32;
  ev_table : forall e v, In (e, v) (table S) -> evx E e = ev E v;
  ev_nz : 0 < ev E VNZ;
  ev_nk : ev E VNK = if ev E VCZ <? sKT S then ev E VNKD else 0;
  ev_nk_high : ev E VNK <= sKT S;
  ev_it : ev E VIT <= ev E VNK;
  ev_grid : ev E VGX * ev E VGY <= 4294967295;
  ev_tile : ev E VT < sTM S * sTN S -> tile_facts S E;
  ev_koff : forall J, 0 <= J < ev E VNK -> koff E J + sCK S <= sKT S * sCK S;
  ev_koff32 : forall J, koff E J mod 32 = 0;
  k_it0 : m_it0 m = true -> ev E VIT = 0;
  k_first : m_first m = true -> ev E VT = ev E VPID;
  k_k : is_true_for (m_k m) (fun b => (ev E VIT <? ev E VNK) = b);
  k_nk0 : is_true_for (m_nk0 m) (fun b => (ev E VNK =? 0) = b);
  k_nz1 : is_true_for (m_nz1 m) (fun b => (ev E VNZ =? 1) = b);
  k_tile : is_true_for (m_tile m) (fun b => (ev E VT <? sTM S * sTN S) = b);
  k_wrap : is_true_for (m_wrap m) (fun b => (ev E VTNX <? ev E VT) = b)
}.

Record shape_facts (S : shape) : Prop := {
  p_M : 0 < sM S; p_N : 0 < sN S; p_K : 0 < sK S; p_CM : 0 < sCM S; p_CN : 0 < sCN S; p_CK : 0 < sCK S;
  d_M : sM S mod 16 = 0; d_N : sN S mod 8 = 0; d_K : sK S mod 32 = 0;
  d_CM : sCM S mod 16 = 0; d_CN : sCN S mod 8 = 0; d_CK : sCK S mod 32 = 0;
  e_TM : sTM S = (sM S + sCM S - 1) / sCM S; e_TN : sTN S = (sN S + sCN S - 1) / sCN S;
  e_KT : sKT S = (sK S + sCK S - 1) / sCK S;
  p_G : 0 < sG S; b_G : sG S * sTN S < two32; b_tiles : sTM S * sTN S < two32;
  b_CM : sTM S * sCM S < two32; b_CN : sTN S * sCN S < two32; b_CK : sKT S * sCK S + sCK S < two32;
  b_KT : sKT S + Z.of_nat (sSt S) + 1 < two32; b_N : 4 * sN S < two32;
  p_Th : 0 < Z.of_nat (sTh S); d_Th : (sTh S mod 32 = 0)%nat; b_Th : Z.of_nat (sTh S) < two32;
  p_Sm : 0 < sSm S; b_Sm : sSm S < two32; p_St : (0 < sSt S)%nat
}.

Lemma shape_ok_facts : forall k S, shape_ok k S = true -> shape_facts S /\ List.length (k_params k) = 3%nat.
Proof.
  intros k S H. unfold shape_ok in H. rewrite !andb_true_iff in H.
  repeat match goal with H : _ /\ _ |- _ => destruct H end.
  repeat match goal with
  | H : (_ <? _) = true |- _ => apply Z.ltb_lt in H
  | H : (_ <=? _) = true |- _ => apply Z.leb_le in H
  | H : (_ =? _) = true |- _ => apply Z.eqb_eq in H
  | H : Nat.eqb _ _ = true |- _ => apply Nat.eqb_eq in H
  | H : Nat.ltb _ _ = true |- _ => apply Nat.ltb_lt in H
  end.
  split; [constructor; assumption | assumption].
Qed.

(* ------------------------------------------------------------------ *)
(** ** Small arithmetic                                                *)
(* ------------------------------------------------------------------ *)

Lemma two32_pos : 0 < two32. Proof. reflexivity. Qed.
Lemma u32_small : forall z, 0 <= z < two32 -> u32 z = z. Proof. intros. apply Z.mod_small. assumption. Qed.
Lemma u64_small : forall z, 0 <= z < two64 -> u64 z = z. Proof. intros. apply Z.mod_small. assumption. Qed.
Lemma u32_add_l : forall a b, u32 (u32 a + b) = u32 (a + b). Proof. intros. apply Zplus_mod_idemp_l. Qed.
Lemma u32_add_r : forall a b, u32 (a + u32 b) = u32 (a + b). Proof. intros. apply Zplus_mod_idemp_r. Qed.
Lemma u64_add_l : forall a b, u64 (u64 a + b) = u64 (a + b). Proof. intros. apply Zplus_mod_idemp_l. Qed.
Lemma u64_add_r : forall a b, u64 (a + u64 b) = u64 (a + b). Proof. intros. apply Zplus_mod_idemp_r. Qed.
Lemma u32_bound : forall z, 0 <= u32 z < two32. Proof. intros. apply Z.mod_pos_bound. reflexivity. Qed.
Lemma u32_minus_l : forall a b, u32 (u32 a - b) = u32 (a - b). Proof. intros. apply Zminus_mod_idemp_l. Qed.
Lemma u32_minus_r : forall a b, u32 (a - u32 b) = u32 (a - b). Proof. intros. apply Zminus_mod_idemp_r. Qed.
Lemma u32_mul_l : forall a b, u32 (u32 a * b) = u32 (a * b). Proof. intros. apply Zmult_mod_idemp_l. Qed.

(** A multiply-high by [mg] and a shift by [d = 2^n] divide by [q]. *)
Lemma magic_divides : forall mg d q x, 0 < d -> magic mg d = Some q -> 0 <= x < two32 ->
  0 < q /\ x * mg / two32 / d = x / q.
Proof.
  intros mg d q x Hd H Hx. unfold magic in H.
  set (q0 := (two32 * d + mg - 1) / mg) in *.
  destruct ((0 <? mg) && (0 <? q0) && (0 <=? mg * q0 - two32 * d) && (mg * q0 - two32 * d <=? d)) eqn:B; [| discriminate].
  injection H as <-. rewrite !andb_true_iff in B. destruct B as [[[B1 B2] B3] B4].
  apply Z.ltb_lt in B1, B2. apply Z.leb_le in B3, B4. split; [exact B2 |].
  pose proof two32_pos as P32. rewrite Z.div_div by lia.
  set (P := two32 * d) in *. set (e := mg * q0 - P) in *.
  pose proof (Z.div_mod x q0 ltac:(lia)) as Ex. pose proof (Z.mod_pos_bound x q0 B2) as Bx.
  set (a := x / q0) in *. set (b := x mod q0) in *.
  symmetry. apply (Z.div_unique_pos _ _ a (a * e + b * mg)); [| subst e; nia].
  assert (0 <= a) by (apply Z.div_pos; lia).
  assert (A1 : (a + 1) * q0 <= two32 \/ b < q0 - 1) by (assert (a * q0 + b < two32) by nia; nia).
  assert (He : 0 <= e <= d) by lia. assert (Hq : mg * q0 = P + e) by (unfold e; ring).
  assert (Hae : a * e * q0 <= P) by (assert (a * q0 <= two32) by nia; subst P; nia).
  split; [nia |].
  destruct A1 as [A1 | A1].
  - assert (T : (a + 1) * e * q0 <= P) by (subst P; nia).
    assert ((a + 1) * e < mg \/ (a + 1) * e >= mg) as [K | K] by lia.
    + assert (b * mg <= (q0 - 1) * mg) by nia. nia.
    + assert (mg * q0 <= (a + 1) * e * q0) by nia.
      assert (e = 0) by lia. subst e. nia.
  - assert (b * mg <= (q0 - 2) * mg) by nia.
    assert (a * e <= mg) by nia. nia.
Qed.

(* ------------------------------------------------------------------ *)
(** ** Equality tests                                                  *)
(* ------------------------------------------------------------------ *)

Lemma var_eqb_eq : forall a b, var_eqb a b = true -> a = b.
Proof. intros a b H. apply Pos.eqb_eq in H. destruct a, b; (reflexivity || discriminate). Qed.
Lemma bin_num_eq : forall a b, Pos.eqb (bin_num a) (bin_num b) = true -> a = b.
Proof. intros a b H. apply Pos.eqb_eq in H. destruct a, b; (reflexivity || discriminate). Qed.
Lemma expr_eqb_eq : forall a b, expr_eqb a b = true -> a = b.
Proof.
  induction a as [v | z | o x IHx y IHy]; intros [w | z' | o' x' y'] H; try discriminate; cbn in H.
  - f_equal. apply var_eqb_eq, H.
  - f_equal. apply Z.eqb_eq, H.
  - rewrite !andb_true_iff in H. destruct H as [[H1 H2] H3].
    rewrite (bin_num_eq _ _ H1), (IHx _ H2), (IHy _ H3). reflexivity.
Qed.
Lemma sb_eqb_eq : forall a b, sb_eqb a b = true -> a = b.
Proof.
  intros [b r j c] [b' r' j' c'] H. cbn in H. rewrite !andb_true_iff in H. destruct H as [[[H1 H2] H3] H4].
  apply eqb_prop in H1. apply Z.eqb_eq in H2, H3, H4. subst. reflexivity.
Qed.
Lemma atom_eqb_eq : forall a b, atom_eqb a b = true -> a = b.
Proof.
  intros [j | j c | v c l |] [j' | j' c' | v' c' l' |] H; try discriminate; cbn in H.
  - f_equal. apply Z.eqb_eq, H.
  - rewrite andb_true_iff in H. destruct H as [H1 H2]. apply Z.eqb_eq in H1, H2. subst. reflexivity.
  - rewrite !andb_true_iff in H. destruct H as [[H1 H2] H3]. apply var_eqb_eq in H1. apply Z.eqb_eq in H2, H3. subst. reflexivity.
  - reflexivity.
Qed.
Lemma list_eqb_eq : forall A (f : A -> A -> bool), (forall x y, f x y = true -> x = y) ->
  forall a b, list_eqb f a b = true -> a = b.
Proof.
  intros A f Hf. induction a as [| x a IH]; intros [| y b] H; try discriminate; [reflexivity |].
  cbn in H. rewrite andb_true_iff in H. destruct H as [H1 H2]. rewrite (Hf _ _ H1), (IH _ H2). reflexivity.
Qed.

(* ------------------------------------------------------------------ *)
(** ** Each rule for values is right                                   *)
(* ------------------------------------------------------------------ *)

Section Rules.
Variables (S : shape) (E : env) (m : mode).
Hypothesis HS : shape_facts S.
Hypothesis HE : envok S E m.

Let e32 := ev32 S E.

Lemma ev_l0 : forall v, u32 (ev E v + 0) = ev E v.
Proof. intros v. rewrite Z.add_0_r. apply u32_small, (ev_range _ _ _ HE). Qed.

Lemma look_up_ok : forall e l, (forall e' v, In (e', v) l -> evx E e' = ev E v) -> e32 (look_up e l) = evx E e.
Proof.
  intros e l. induction l as [| [e' v] l IH]; intros H; [reflexivity |]. cbn [look_up].
  destruct (expr_eqb e e') eqn:Q.
  - apply expr_eqb_eq in Q. subst e'. cbn. rewrite ev_l0. symmetry. apply H. left. reflexivity.
  - apply IH. intros e'' v'' Hi. apply H. right. exact Hi.
Qed.

Lemma toe_ok : forall x e, toe x = Some e -> evx E e = e32 x.
Proof.
  intros x e H. destruct x; cbn in H; try discriminate; injection H as <-; [reflexivity | | reflexivity].
  destruct (c =? 0) eqn:Q; [apply Z.eqb_eq in Q; subst c; cbn; symmetry; apply ev_l0 | reflexivity].
Qed.

Lemma binz_ok : forall b x y, (match b with Div | Rem => y <> 0 | _ => True end) -> bin_val b x y = Ok (binz b x y).
Proof.
  intros b x y H. unfold binz. destruct b; cbn [bin_val]; try reflexivity;
    destruct (y =? 0) eqn:Q; try reflexivity; apply Z.eqb_eq in Q; contradiction.
Qed.

Lemma plain_ok : forall b x y b' x' y', plain b x y = (b', x', y') ->
  binz b' (evx E x') (evx E y') = binz b (evx E x) (evx E y)
  /\ (match b with Div | Rem => b' = b /\ y' = y | _ => True end).
Proof.
  intros b x y b' x' y' H.
  assert (Same : (b, x, y) = (b', x', y') ->
    binz b' (evx E x') (evx E y') = binz b (evx E x) (evx E y) /\ (match b with Div | Rem => b' = b /\ y' = y | _ => True end)).
  { intros Q. injection Q as <- <- <-. split; [reflexivity | destruct b; auto]. }
  destruct b; cbn [plain] in H; try (apply Same; exact H).
  - (* Sub *)
    destruct y as [| | [] [| | [] [v' | |] [| q |]] [| q' |]]; try (apply Same; exact H).
    destruct x as [v | |]; try (apply Same; exact H).
    destruct (var_eqb v v' && (q =? q') && (0 <? q)) eqn:Q; [| apply Same; exact H].
    injection H as <- <- <-. rewrite !andb_true_iff in Q. destruct Q as [[Q1 Q2] Q3].
    apply var_eqb_eq in Q1. apply Z.eqb_eq in Q2. apply Z.ltb_lt in Q3. subst v' q'. split; [| exact Logic.I].
    cbn [evx]. unfold binz. cbn [bin_val]. assert (Nz : (q =? 0) = false) by (apply Z.eqb_neq; lia). rewrite Nz.
    rewrite u32_minus_r. pose proof (ev_range _ _ _ HE v) as R.
    pose proof (Z.div_mod (ev E v) q ltac:(lia)) as D. pose proof (Z.mod_pos_bound (ev E v) q Q3) as B.
    assert (0 <= ev E v / q) by (apply Z.div_pos; lia).
    replace (ev E v - ev E v / q * q) with (ev E v mod q) by lia. symmetry. apply u32_small. nia.
  - (* And *)
    destruct y as [| z |]; try (apply Same; exact H).
    destruct ((0 <? z) && (2 ^ Z.log2 (z + 1) =? z + 1)) eqn:Q; [| apply Same; exact H].
    injection H as <- <- <-. rewrite andb_true_iff in Q. destruct Q as [Q1 Q2]. apply Z.ltb_lt in Q1. apply Z.eqb_eq in Q2.
    split; [| exact Logic.I]. cbn [evx]. unfold binz. cbn [bin_val].
    assert (Nz : (z + 1 =? 0) = false) by (apply Z.eqb_neq; lia). rewrite Nz.
    assert (Ez : z = Z.ones (Z.log2 (z + 1))) by (rewrite Z.ones_equiv; lia).
    rewrite Ez at 2. rewrite Z.land_ones by apply Z.log2_nonneg. rewrite Q2. reflexivity.
  - (* Shl *)
    destruct y as [| n |]; try (apply Same; exact H).
    destruct ((0 <=? n) && (n <? 32)) eqn:Q; [| apply Same; exact H].
    injection H as <- <- <-. rewrite andb_true_iff in Q. destruct Q as [Q1 Q2]. split; [| exact Logic.I].
    cbn [evx]. unfold binz. cbn [bin_val]. rewrite Q2. reflexivity.
  - (* Shr *)
    destruct y as [| n |]; try (apply Same; exact H).
    destruct ((0 <=? n) && (n <? 32)) eqn:Q; [| apply Same; exact H].
    rewrite andb_true_iff in Q. destruct Q as [Q1 Q2]. apply Z.leb_le in Q1.
    assert (P2 : 0 < 2 ^ n) by (apply Z.pow_pos_nonneg; lia).
    assert (Nz : (2 ^ n =? 0) = false) by (apply Z.eqb_neq; lia).
    assert (Plain : (Div, x, EC (2 ^ n)) = (b', x', y') ->
      binz b' (evx E x') (evx E y') = binz Shr (evx E x) (evx E (EC n)) /\ True).
    { intros W. injection W as <- <- <-. split; [| exact Logic.I]. cbn [evx]. unfold binz. cbn [bin_val]. rewrite Q2, Nz. reflexivity. }
    destruct x as [| | [] [v | |] [| mg |]]; try (apply Plain; exact H).
    destruct (magic mg (2 ^ n)) as [q |] eqn:Mg; [| apply Plain; exact H].
    injection H as <- <- <-. split; [| exact Logic.I].
    destruct (magic_divides mg (2 ^ n) q (ev E v) P2 Mg (ev_range _ _ _ HE v)) as [Qp Dv].
    cbn [evx]. unfold binz. cbn [bin_val]. rewrite Q2.
    assert (Nq : (q =? 0) = false) by (apply Z.eqb_neq; lia). rewrite Nq. symmetry. exact Dv.
Qed.

Lemma tiled_ok : tiled m = true -> tile_facts S E.
Proof.
  intros H. unfold tiled in H. pose proof (k_tile _ _ _ HE) as T.
  destruct (m_tile m) as [[|] |]; try discriminate. cbn in T. apply Z.ltb_lt in T. exact (ev_tile _ _ _ HE T).
Qed.

Lemma not_zero_ok : forall e, not_zero m e = true -> evx E e <> 0.
Proof.
  intros [v | z |] H; try discriminate; cbn in H |- *.
  - destruct v; try discriminate; [pose proof (ev_nz _ _ _ HE); lia |].
    pose proof (gs_pos _ _ (tiled_ok H)). lia.
  - apply negb_true_iff, Z.eqb_neq in H. exact H.
Qed.

Lemma general_ok : forall b e1 e2 b' e1' e2' x y z, plain b e1 e2 = (b', e1', e2') ->
  evx E e1 = e32 x -> evx E e2 = e32 y ->
  (if match b' with Div | Rem => not_zero m e2' | _ => true end then Some (look_up (EB b' e1' e2') (table S)) else None) = Some z ->
  bin_val b (e32 x) (e32 y) = Ok (e32 z).
Proof.
  intros b e1 e2 b' e1' e2' x y z P X1 X2 H. destruct (plain_ok _ _ _ _ _ _ P) as [V W].
  destruct (match b' with Div | Rem => not_zero m e2' | _ => true end) eqn:N; [| discriminate].
  assert (Hz : z = look_up (EB b' e1' e2') (table S)) by congruence. rewrite Hz. clear H Hz.
  rewrite (look_up_ok _ _ (ev_table _ _ _ HE)). cbn [evx].
  rewrite V, X1, X2. apply binz_ok.
  destruct b; try exact Logic.I; destruct W as [-> ->]; rewrite <- X2; apply not_zero_ok, N.
Qed.

Lemma sbin_ok : forall b x y z, sbin S m b x y = Some z -> bin_val b (e32 x) (e32 y) = Ok (e32 z).
Proof.
  intros b x y z H.
  assert (Gen : (match toe x, toe y with
      | Some e1, Some e2 => let '(b', e1, e2) := plain b e1 e2 in
          if match b' with Div | Rem => not_zero m e2 | _ => true end then Some (look_up (EB b' e1 e2) (table S)) else None
      | _, _ => None end) = Some z -> bin_val b (e32 x) (e32 y) = Ok (e32 z)).
  { intros G. destruct (toe x) as [e1 |] eqn:T1; [| discriminate]. destruct (toe y) as [e2 |] eqn:T2; [| discriminate].
    destruct (plain b e1 e2) as [[b' e1'] e2'] eqn:P.
    exact (general_ok _ _ _ _ _ _ _ _ _ P (toe_ok _ _ T1) (toe_ok _ _ T2) G). }
  destruct x as [a | v c | e | j c | l | l | r n h], y as [a' | v' c' | e' | j' c' | l' | l' | r' n' h'];
    try (apply Gen; exact H); cbn [sbin] in H; try discriminate H.
  - destruct (bin_val b a a') as [w | w] eqn:B; [| discriminate]. injection H as <-. exact B.
  - assert (Other : forall b0, (forall v e, plain b0 (EC a) (EV v) = (b0, EC a, EV v)
        /\ plain b0 (EC a) (EB Add (EV v) (EC e)) = (b0, EC a, EB Add (EV v) (EC e))) ->
      match toe (L v' c') with
      | Some e => if match b0 with Div | Rem => not_zero m e | _ => true end then Some (look_up (EB b0 (EC a) e) (table S)) else None
      | None => None end = Some z -> bin_val b0 (e32 (C a)) (e32 (L v' c')) = Ok (e32 z)).
    { intros b0 P G. cbn [toe] in G. destruct (P v' c') as [P1 P2]. destruct (c' =? 0) eqn:Z0.
      - apply (general_ok b0 (EC a) (EV v') b0 (EC a) (EV v') (C a) (L v' c') z); [exact P1 | reflexivity | | exact G].
        apply toe_ok. cbn. rewrite Z0. reflexivity.
      - exact (general_ok b0 (EC a) (EB Add (EV v') (EC c')) b0 _ _ (C a) (L v' c') z P2 eq_refl eq_refl G). }
    destruct b.
    + injection H as <-. cbn. f_equal. rewrite u32_add_r. f_equal. lia.
    + apply Other; [intros; split; reflexivity | exact H].
    + apply Other; [intros; split; reflexivity | exact H].
    + apply Other; [intros; split; reflexivity | exact H].
    + apply Other; [intros; split; reflexivity | exact H].
    + apply Other; [intros; split; reflexivity | exact H].
    + apply Other; [intros; split; reflexivity | exact H].
    + apply Other; [intros; split; reflexivity | exact H].
    + apply Other; [intros; split; reflexivity | exact H].
    + apply Other; [intros; split; reflexivity | exact H].
    + apply Other; [intros; split; reflexivity | exact H].
  - destruct b; try (apply Gen; exact H). injection H as <-. cbn. f_equal. rewrite u32_add_l. f_equal. lia.
  - destruct b; try discriminate. injection H as <-. cbn. f_equal. rewrite u32_add_l. f_equal. lia.
Qed.
End Rules.

Section Rules2.
Variables (S : shape) (E : env) (m : mode).
Hypothesis HS : shape_facts S.
Hypothesis HE : envok S E m.
Let e32 := ev32 S E.

Lemma it_range : 0 <= ev E VIT /\ ev E VIT <= sKT S.
Proof.
  pose proof (ev_range _ _ _ HE VIT). pose proof (ev_it _ _ _ HE). pose proof (ev_nk_high _ _ _ HE). lia.
Qed.
Lemma it_plus : forall d, 0 <= d <= Z.of_nat (sSt S) -> u32 (ev E VIT + d) = ev E VIT + d.
Proof. intros d Hd. pose proof it_range. pose proof (b_KT _ HS). apply u32_small. lia. Qed.
Lemma koff_bound : forall J, 0 <= koff E J < two32. Proof. intros. apply u32_bound. Qed.
Lemma ko_0 : forall j, u32 (koff E (ev E VIT + j) + 0) = koff E (ev E VIT + j).
Proof. intros. rewrite Z.add_0_r. apply u32_small, koff_bound. Qed.

Lemma smad_ok : forall x y z r, smad S m x y z = Some r -> e32 r = u32 (e32 x * e32 y + e32 z).
Proof.
  intros x y z r H.
  assert (Gen : match sbin S m MulLo x y with Some p => sbin S m Add p z | None => None end = Some r ->
    e32 r = u32 (e32 x * e32 y + e32 z)).
  { intros G. destruct (sbin S m MulLo x y) as [p |] eqn:P; [| discriminate].
    apply (sbin_ok S E m HE) in P. apply (sbin_ok S E m HE) in G. cbn [bin_val] in P, G.
    unfold e32. assert (P' : ev32 S E p = u32 (ev32 S E x * ev32 S E y)) by congruence.
    assert (G' : ev32 S E r = u32 (ev32 S E p + ev32 S E z)) by congruence.
    rewrite G', P'. apply u32_add_l. }
  destruct x as [a | v c | e | j c | l | l | rr n h]; try (apply Gen; exact H).
  destruct v; try (apply Gen; exact H).
  - (* VKS *)
    destruct c; try (apply Gen; exact H). destruct y as [d | v' c' | | | | |]; try (apply Gen; exact H).
    destruct z as [| v2 c2 | | | | |]; try (apply Gen; exact H). destruct v2; try (apply Gen; exact H).
    destruct c2; try (apply Gen; exact H). cbn [smad] in H.
    destruct (m_it0 m && (0 <=? d) && (d <=? Z.of_nat (sSt S))) eqn:Q; [| discriminate]. injection H as <-.
    rewrite !andb_true_iff in Q. destruct Q as [[Q1 Q2] Q3]. pose proof (k_it0 _ _ _ HE Q1) as I0.
    unfold e32. cbn [ev32]. rewrite ko_0. rewrite !(ev_l0 _ _ _ HE), I0. unfold koff. f_equal. ring.
  - (* VIT *)
    destruct y as [| v' c' | | | | |]; try (apply Gen; exact H). destruct v'; try (apply Gen; exact H).
    destruct c'; try (apply Gen; exact H).
    destruct z as [| v2 c2 | | | | |]; try (apply Gen; exact H). destruct v2; try (apply Gen; exact H).
    destruct c2; try (apply Gen; exact H). cbn [smad] in H.
    destruct ((0 <=? c) && (c <=? Z.of_nat (sSt S))) eqn:Q; [| discriminate]. injection H as <-.
    rewrite andb_true_iff, !Z.leb_le in Q.
    unfold e32. cbn [ev32]. rewrite ko_0. rewrite !(ev_l0 _ _ _ HE), it_plus by exact Q. reflexivity.
Qed.

Lemma sselp_ok : forall x y p r, sselp S x y p = Some r -> e32 r = if evp S E p then e32 x else e32 y.
Proof.
  intros x y [b | l] r H.
  - cbn in H |- *. destruct b; congruence.
  - cbn [sselp] in H. unfold e32.
    destruct x as [z | v c | | | | |]; try discriminate.
    + destruct z as [| z |]; try discriminate. do 5 (destruct z as [z | z |]; try discriminate).
      destruct y as [[| |] | | | | | |]; try discriminate. injection H as <-. reflexivity.
    + destruct v; try discriminate. destruct c; try discriminate. destruct y as [[| |] | | | | | |]; try discriminate.
      destruct l as [| a [|]]; try discriminate.
      destruct (atom_eqb a (RLt VCZ 0 (sKT S))) eqn:Q; [| discriminate]. injection H as <-.
      apply atom_eqb_eq in Q. subst a. cbn [ev32 evp forallb eva]. rewrite !(ev_l0 _ _ _ HE), andb_true_r. exact (ev_nk _ _ _ HE).
Qed.

Lemma sand_ok : forall p q, evp S E (sand p q) = evp S E p && evp S E q.
Proof.
  intros [[|] | l] [[|] | l']; cbn; try reflexivity; try (rewrite andb_true_r; reflexivity); try (rewrite andb_false_r; reflexivity).
  apply forallb_app.
Qed.

Lemma ssetp_ok : forall c x y r, ssetp S m c x y = Some r -> evp S E r = cmp_val c (e32 x) (e32 y).
Proof.
  intros c x y r H. unfold e32.
  assert (Rl : forall v d b, CLt = c -> Some (All [RLt v d b]) = Some r -> evp S E r = cmp_val c (ev32 S E (L v d)) (ev32 S E (C b))).
  { intros v d b <- W. injection W as <-. cbn. apply andb_true_r. }
  destruct x as [a | v d | e | j d | l | l | rr n h]; try discriminate H.
  - destruct y as [b | v d | | | | |]; try discriminate H. injection H as <-. reflexivity.
  - destruct y as [b | v' d' | | | | |].
    + (* a constant on the right *)
      destruct v; cbn [ssetp] in H; try (destruct d; (destruct c; try discriminate H; exact (Rl _ _ _ eq_refl H))).
      * (* VNZ *) destruct c; try discriminate H; try (exact (Rl _ _ _ eq_refl H)).
        destruct ((d =? 0) && (b =? 1)) eqn:Q; [| discriminate]. rewrite andb_true_iff, !Z.eqb_eq in Q. destruct Q as [-> ->].
        pose proof (k_nz1 _ _ _ HE) as W. destruct (m_nz1 m) as [w |]; [| discriminate]. cbn in H, W. injection H as <-.
        cbn. rewrite (ev_l0 _ _ _ HE), W. reflexivity.
      * (* VNK *)
        destruct d as [| d | d]; [| destruct c; try discriminate H; exact (Rl _ _ _ eq_refl H) | destruct c; try discriminate H; exact (Rl _ _ _ eq_refl H)].
        destruct c; try discriminate H.
        -- destruct (b =? 0) eqn:Q; [| discriminate]. apply Z.eqb_eq in Q. subst b.
           pose proof (k_nk0 _ _ _ HE) as W. destruct (m_nk0 m) as [w |]; [| discriminate]. cbn in H, W. injection H as <-.
           cbn. rewrite (ev_l0 _ _ _ HE), W. reflexivity.
        -- destruct (m_it0 m && (0 <=? b)) eqn:Q; [| discriminate]. injection H as <-. rewrite andb_true_iff in Q. destruct Q as [Q1 Q2].
           cbn. rewrite (ev_l0 _ _ _ HE), (k_it0 _ _ _ HE Q1), andb_true_r. reflexivity.
      * (* VT *) destruct c; try discriminate H; try (exact (Rl _ _ _ eq_refl H)).
        destruct ((d =? 0) && (b =? sTM S * sTN S)) eqn:Q; [| discriminate]. rewrite andb_true_iff, !Z.eqb_eq in Q. destruct Q as [-> ->].
        pose proof (k_tile _ _ _ HE) as W. destruct (m_tile m) as [w |]; [| discriminate]. cbn [known option_map is_true_for] in H, W. injection H as <-.
        cbn [ev32 cmp_val evp]. rewrite (ev_l0 _ _ _ HE), <- W, Z.leb_antisym. reflexivity.
    + (* two variables *)
      assert (Two : (v = VIT /\ v' = VNK /\ d' = 0) \/ (v = VTNX /\ v' = VT /\ d = 0 /\ d' = 0)).
      { destruct v; try discriminate H; destruct v'; try (destruct d; discriminate H); destruct d'; try (destruct d; discriminate H); auto;
          destruct d; try discriminate H; auto 6. }
      destruct Two as [[-> [-> ->]] | [-> [-> [-> ->]]]]; cbn [ssetp] in H.
      * destruct c; try discriminate H.
        -- destruct ((0 <=? d) && (d <=? Z.of_nat (sSt S))) eqn:Q; [| discriminate]. injection H as <-. rewrite andb_true_iff, !Z.leb_le in Q.
           cbn. rewrite it_plus by exact Q. rewrite (ev_l0 _ _ _ HE), andb_true_r. reflexivity.
        -- destruct (d =? 0) eqn:Q; [| discriminate]. apply Z.eqb_eq in Q. subst d.
           pose proof (k_k _ _ _ HE) as W. destruct (m_k m) as [w |]; [| discriminate]. cbn in H, W. injection H as <-.
           cbn. rewrite !(ev_l0 _ _ _ HE), <- W, Z.leb_antisym. reflexivity.
      * destruct c; try discriminate H.
        pose proof (k_wrap _ _ _ HE) as W. destruct (m_wrap m) as [w |]; [| discriminate]. cbn in H, W. injection H as <-.
        cbn. rewrite !(ev_l0 _ _ _ HE). symmetry. exact W.
    + destruct v; destruct d; discriminate H.
    + destruct v; destruct d; discriminate H.
    + destruct v; destruct d; discriminate H.
    + destruct v; destruct d; discriminate H.
    + destruct v; destruct d; discriminate H.
  - destruct y as [b | | | | | |]; try discriminate H. cbn [ssetp] in H. destruct c; try discriminate H.
    destruct (b =? sK S) eqn:Q; [| discriminate]. injection H as <-. apply Z.eqb_eq in Q. subst b. cbn. apply andb_true_r.
Qed.

Lemma smulwide_ok : forall x y r, smulwide S m x y = Some r -> ev64 E r = e32 x * e32 y.
Proof.
  intros x y r H. unfold e32. pose proof two32_pos as P.
  assert (Sq : two32 * two32 = two64) by reflexivity.
  destruct x as [a | v c | | | | |]; try discriminate H.
  - destruct y as [b | | | | | |]; try discriminate H. cbn [smulwide] in H.
    destruct ((0 <=? a) && (a <? two32) && (0 <=? b) && (b <? two32)) eqn:Q; [| discriminate]. injection H as <-.
    rewrite !andb_true_iff, !Z.leb_le, !Z.ltb_lt in Q. cbn. transitivity (u64 (a * b)); [f_equal; ring | apply u64_small; nia].
  - destruct v; try (destruct c; discriminate H); try discriminate H.
    + destruct c; try discriminate H. destruct y as [b | v' c' | | | | |]; try discriminate H. destruct v'; try discriminate H.
      destruct c'; try discriminate H. injection H as <-. cbn. rewrite !(ev_l0 _ _ _ HE). reflexivity.
    + destruct y as [b | | | | | |]; try discriminate H. cbn [smulwide] in H.
      destruct (tiled m && (0 <=? c) && (c <? sCM S) && (0 <=? b) && (b <? two32)) eqn:Q; [| discriminate]. injection H as <-.
      rewrite !andb_true_iff, !Z.leb_le, !Z.ltb_lt in Q. destruct Q as [[[[Q0 Q1] Q2] Q3] Q4].
      pose proof (tiled_ok _ _ _ HE Q0) as T. pose proof (tm_low _ _ T). pose proof (tm_high _ _ T). pose proof (b_CM _ HS).
      cbn. rewrite (u32_small (ev E VTM + c)) by lia.
      transitivity (u64 ((ev E VTM + c) * b)); [f_equal; ring | apply u64_small; nia].
    + destruct y as [b | | | | | |]; try discriminate H. cbn [smulwide] in H.
      destruct (tiled m && (0 <=? c) && (c <? sCN S) && (0 <=? b) && (b <? two32)) eqn:Q; [| discriminate]. injection H as <-.
      rewrite !andb_true_iff, !Z.leb_le, !Z.ltb_lt in Q. destruct Q as [[[[Q0 Q1] Q2] Q3] Q4].
      pose proof (tiled_ok _ _ _ HE Q0) as T. pose proof (tn_low _ _ T). pose proof (tn_high _ _ T). pose proof (b_CN _ HS).
      cbn. rewrite (u32_small (ev E VTN + c)) by lia.
      transitivity (u64 ((ev E VTN + c) * b)); [f_equal; ring | apply u64_small; nia].
Qed.

Lemma scvt_ok : forall x r, scvt x = Some r -> ev64 E r = e32 x.
Proof.
  intros x r H. unfold e32. destruct x as [a | | | j c | | |]; try discriminate H.
  - cbn [scvt] in H. destruct ((0 <=? a) && (a <? two64)) eqn:Q; [| discriminate]. injection H as <-.
    rewrite andb_true_iff, Z.leb_le, Z.ltb_lt in Q. cbn. apply u64_small. exact Q.
  - destruct c; try discriminate H. injection H as <-. cbn. rewrite ko_0, Z.add_0_r. apply u64_small.
    pose proof (koff_bound (ev E VIT + j)). assert (two32 < two64) by reflexivity. lia.
Qed.

Lemma sadd64_ok : forall x y r, sadd64 x y = Some r -> ev64 E r = u64 (ev64 E x + ev64 E y).
Proof.
  intros [b tm tn j c |] [b' tm' tn' j' c' |] r H; try discriminate H. cbn [sadd64] in H.
  destruct (one_of b b') as [b2 |] eqn:B; [| discriminate]. destruct (one_of j j') as [j2 |] eqn:J; [| discriminate].
  injection H as <-. cbn [ev64]. rewrite u64_add_l, u64_add_r. f_equal.
  assert (Eb : oz (option_map (pbuf E) b2) = oz (option_map (pbuf E) b) + oz (option_map (pbuf E) b')).
  { destruct b, b'; cbn in B; try discriminate B; injection B as <-; cbn; lia. }
  assert (Ej : oz (option_map (fun j => koff E (ev E VIT + j)) j2)
    = oz (option_map (fun j => koff E (ev E VIT + j)) j) + oz (option_map (fun j => koff E (ev E VIT + j)) j')).
  { destruct j, j'; cbn in J; try discriminate J; injection J as <-; cbn; lia. }
  rewrite Eb, Ej. ring.
Qed.
End Rules2.

(* ------------------------------------------------------------------ *)
(** ** The launch the block is in                                      *)
(* ------------------------------------------------------------------ *)

Definition in_buf (S : shape) (E : env) (b : bool) (a : Z) : Prop :=
  pbuf E (buf_of b) <= a < pbuf E (buf_of b) + lim_of S b * sK S.
Definition in_c (S : shape) (E : env) (a : Z) : Prop := pbuf E BC <= a < pbuf E BC + 4 * (sM S * sN S).

Record launch_facts (S : shape) (L : launch) (c : nat) (E : env) : Prop := {
  l_gm : l_mem L = gm E;
  l_bytes : forall a v, gm E a = Some v -> 0 <= v < 256;
  l_params : l_args L = [pbuf E BA; pbuf E BB; pbuf E BC];
  l_low : forall b, 0 <= pbuf E b < two64;
  l_sreg : forall t s, (t < sTh S)%nat -> u32 (sreg_val L c t s) = ev32 S E (ssreg S t s);
  l_at : l_shared_at L = ev E VSH;
  l_at16 : ev E VSH mod 16 = 0;
  l_much : sSm S <= l_shared_bytes L;
  l_fits : ev E VSH + sSm S <= two32;
  l_here : forall b a, in_buf S E b a -> exists v, gm E a = Some v /\ 0 <= v < 256;
  l_end : forall b, pbuf E (buf_of b) + lim_of S b * sK S <= two64;
  l_16 : forall b, pbuf E (buf_of b) mod 16 = 0;
  l_chere : forall a, in_c S E a -> exists v, gm E a = Some v /\ 0 <= v < 256;
  l_cend : pbuf E BC + 4 * (sM S * sN S) <= two64;
  l_c8 : pbuf E BC mod 8 = 0;
  l_apart : forall b a, in_buf S E b a -> ~ in_c S E a
}.

(* ------------------------------------------------------------------ *)
(** ** Global memory during the launch                                 *)
(* ------------------------------------------------------------------ *)

(** Outside C nothing is written. *)
Definition clean (S : shape) (E : env) (gl : tree gcell) : Prop :=
  forall a, 0 <= a -> ~ in_c S E a -> tget (key a) gl = None \/ tget (key a) gl = Some GRead.

(** A word of C: as it was, stored, or added to. *)
Inductive cword := Fresh | Stored (w : nat * nat) (v : Z) | Added (v : Z).
Definition cbyte (s : cword) (j : nat) : option gcell :=
  match s with
  | Fresh => None
  | Stored w v => Some (GStored w (nth j (to_bytes 4 v) 0))
  | Added v => Some (GAdded (nth j (to_bytes 4 v) 0))
  end.
Definition cs_ok (S : shape) (E : env) (gl : tree gcell) (cs : Z -> cword) : Prop :=
  forall i j, 0 <= i < sM S * sN S -> (j < 4)%nat ->
    tget (key (pbuf E BC + 4 * i + Z.of_nat j)) gl = cbyte (cs i) j.

Lemma key_inj : forall a b, 0 <= a -> 0 <= b -> key a = key b -> a = b.
Proof. intros a b Ha Hb H. unfold key in H. apply (f_equal Z.pos) in H. rewrite !Z2Pos.id in H by lia. lia. Qed.
Lemma tget_other : forall A a b (v : A) t, 0 <= a -> 0 <= b -> a <> b -> tget (key a) (tset (key b) v t) = tget (key a) t.
Proof. intros. apply tget_tset_other. intros H2. apply H1, key_inj; auto. Qed.

Section Global.
Variables (S : shape) (L : launch) (c : nat) (E : env) (m : mode).
Hypothesis HS : shape_facts S.
Hypothesis HE : envok S E m.
Hypothesis HL : launch_facts S L c E.

Lemma in_c_word : forall i j, 0 <= i < sM S * sN S -> (j < 4)%nat -> in_c S E (pbuf E BC + 4 * i + Z.of_nat j).
Proof. intros. unfold in_c. lia. Qed.

(** Bytes of A or B are there, and reading them changes nothing in C. *)
Lemma read_ok : forall n gl a, clean S E gl ->
  (forall i, 0 <= i < Z.of_nat n -> exists b, in_buf S E b (a + i)) ->
  exists gl', read_global_bytes L gl a n = Ok (map (fun i => gbyte E (a + Z.of_nat i)) (seq 0 n), gl')
    /\ clean S E gl' /\ (forall cs, cs_ok S E gl cs -> cs_ok S E gl' cs).
Proof.
  induction n as [| n IH]; intros gl a Hc Hin.
  - exists gl. cbn. auto.
  - destruct (Hin 0 ltac:(lia)) as [b Hb]. rewrite Z.add_0_r in Hb.
    pose proof (l_apart _ _ _ _ HL _ _ Hb) as Na. destruct (l_here _ _ _ _ HL _ _ Hb) as [v [Hv Rv]].
    pose proof (l_low _ _ _ _ HL (buf_of b)). pose proof (l_end _ _ _ _ HL b).
    assert (Ra : 0 <= a < two64) by (unfold in_buf in Hb; lia).
    assert (One : exists gl1, read_global L gl a = Ok (v, gl1) /\ clean S E gl1 /\ (forall cs, cs_ok S E gl cs -> cs_ok S E gl1 cs)).
    { unfold read_global, in_range. rewrite (l_gm _ _ _ _ HL), Hv.
      assert (T : (0 <=? a) && (a <? two64) = true) by (rewrite andb_true_iff, Z.leb_le, Z.ltb_lt; exact Ra). rewrite T.
      destruct (Hc a (proj1 Ra) Na) as [Q | Q]; rewrite Q.
      - exists (tset (key a) GRead gl). split; [reflexivity | split].
        + intros x Hx Hnx. destruct (Z.eq_dec x a) as [-> | Hd].
          * right. apply tget_tset_same.
          * rewrite tget_other by lia. apply Hc; assumption.
        + intros cs Hcs i j Hi Hj. rewrite tget_other; [apply Hcs; assumption | | lia |].
          * pose proof (l_low _ _ _ _ HL BC). lia.
          * intros Q2. apply Na. rewrite <- Q2. apply in_c_word; assumption.
      - exists gl. auto. }
    destruct One as [gl1 [R1 [C1 P1]]].
    destruct (IH gl1 (a + 1) C1) as [gl2 [R2 [C2 P2]]].
    { intros i Hi. destruct (Hin (i + 1) ltac:(lia)) as [b' Hb']. exists b'. replace (a + 1 + i) with (a + (i + 1)) by ring. exact Hb'. }
    exists gl2. cbn [read_global_bytes]. rewrite R1. cbn [fst snd]. rewrite R2. cbn [fst snd]. split; [| split; [exact C2 | auto]].
    f_equal. f_equal. cbn [seq map]. rewrite Z.add_0_r. unfold gbyte at 2. rewrite Hv. f_equal.
    rewrite <- seq_shift, map_map. apply map_ext. intros i. f_equal. lia.
Qed.

(* ------------------------------------------------------------------ *)
(** ** Where the K tiles and the rows are                              *)
(* ------------------------------------------------------------------ *)

Lemma ceil_whole : forall a b, 0 < b -> a mod b = 0 -> (a + b - 1) / b * b = a.
Proof.
  intros a b Hb Hm. pose proof (Z.div_mod a b ltac:(lia)) as D. rewrite Hm, Z.add_0_r in D.
  assert (Q : (a + b - 1) / b = a / b).
  { symmetry. apply (Z.div_unique_pos _ _ _ (b - 1)); lia. }
  rewrite Q. lia.
Qed.

Hypothesis HT : tile_facts S E.

Lemma t_range : forall b, 0 <= t_of E b /\ t_of E b + tile_of S b < two32 /\ t_of E b mod tile_of S b = 0
  /\ 0 < tile_of S b /\ 0 < lim_of S b.
Proof.
  intros b. pose proof (tm_low _ _ HT). pose proof (tn_low _ _ HT). pose proof (tm_high _ _ HT). pose proof (tn_high _ _ HT).
  pose proof (tm_whole _ _ HT). pose proof (tn_whole _ _ HT). pose proof (b_CM _ HS). pose proof (b_CN _ HS).
  pose proof (p_CM _ HS). pose proof (p_CN _ HS). pose proof (p_M _ HS). pose proof (p_N _ HS).
  destruct b; cbn; repeat split; (assumption || lia).
Qed.
Definition tiles_of (b : bool) : Z := if b then sTN S else sTM S.
Lemma t_high : forall b, t_of E b + tile_of S b <= tiles_of b * tile_of S b.
Proof. intros [|]; cbn; [exact (tn_high _ _ HT) | exact (tm_high _ _ HT)]. Qed.
Lemma tiles_is : forall b, tiles_of b = (lim_of S b + tile_of S b - 1) / tile_of S b.
Proof. intros [|]; cbn; [exact (e_TN _ HS) | exact (e_TM _ HS)]. Qed.

(** A bound that every row of the tile meets, or that this row of the only
    tile meets. *)
Lemma whole_rows_ok : forall b r, 0 <= r < tile_of S b ->
  whole_rows (tiles_of b) (lim_of S b) (tile_of S b) r = true -> t_of E b + r < lim_of S b.
Proof.
  intros b r Hr H. destruct (t_range b) as [T0 [T1 [T2 [T3 T4]]]]. pose proof (t_high b) as T5.
  unfold whole_rows in H. apply orb_true_iff in H. destruct H as [H | H].
  - apply Z.eqb_eq in H. rewrite tiles_is, ceil_whole in T5 by assumption. lia.
  - rewrite andb_true_iff, Z.eqb_eq, Z.ltb_lt in H. destruct H as [H1 H2]. rewrite H1 in T5. lia.
Qed.
Lemma only_tile : forall b, tiles_of b = 1 -> t_of E b = 0.
Proof. intros b H. pose proof (t_high b) as T5. destruct (t_range b) as [T0 _]. rewrite H in T5. lia. Qed.

Lemma koff_16 : forall J, koff E J mod 16 = 0.
Proof.
  intros J. pose proof (ev_koff32 _ _ _ HE J) as H. apply Z.mod_divide in H; [| lia]. apply Z.mod_divide; [lia |].
  apply Z.divide_trans with 32; [exists 2; reflexivity | exact H].
Qed.
Lemma k_16 : sK S mod 16 = 0.
Proof.
  pose proof (d_K _ HS) as H. apply Z.mod_divide in H; [| lia]. apply Z.mod_divide; [lia |].
  apply Z.divide_trans with 32; [exists 2; reflexivity | exact H].
Qed.

Lemma active_16 : forall b r J col i, 0 <= J -> col mod 16 = 0 -> 0 <= i < 16 -> active S E b r J (col + i) = active S E b r J col.
Proof.
  intros b r J col i HJ Hc Hi. unfold active. f_equal.
  pose proof (koff_16 J) as K1. pose proof k_16 as K2.
  destruct (Z.ltb_spec (koff E J + (col + i)) (sK S)), (Z.ltb_spec (koff E J + col) (sK S)); try reflexivity; exfalso; [lia |].
  pose proof (Z.div_mod (koff E J) 16 ltac:(lia)). pose proof (Z.div_mod (sK S) 16 ltac:(lia)). pose proof (Z.div_mod col 16 ltac:(lia)). lia.
Qed.

(** The size of a copy says whether its bytes are in the matrix. *)
Lemma covers_copy_ok : forall b r j col l, 0 <= r < tile_of S b -> 0 <= j -> 0 <= col -> col + 16 <= sCK S ->
  covers_copy S (fst (fst (fst (side S b)))) (tiles_of b) (lim_of S b) (tile_of S b) r j col l = true ->
  forallb (eva S E) l = active S E b r (ev E VIT + j) col.
Proof.
  intros b r j col l Hr Hj Hc1 Hc2 H. unfold covers_copy in H. rewrite !andb_true_iff in H. destruct H as [[[Sub HasK] HasC] HasR].
  destruct (t_range b) as [T0 [T1 _]].
  set (v := fst (fst (fst (side S b)))) in *.
  assert (Ev : ev E v = t_of E b) by (destruct b; reflexivity).
  assert (Er : eva S E (RLt v r (lim_of S b)) = (t_of E b + r <? lim_of S b)).
  { cbn. rewrite Ev, u32_small by lia. reflexivity. }
  pose proof (ev_range _ _ _ HE VIT) as I0.
  assert (Ec : ev E VIT + j < ev E VNK -> eva S E (KIn j col) = (koff E (ev E VIT + j) + col <? sK S)).
  { intros HJ. cbn. rewrite u32_small; [reflexivity |]. pose proof (koff_bound E (ev E VIT + j)).
    pose proof (ev_koff _ _ _ HE (ev E VIT + j) ltac:(lia)). pose proof (b_CK _ HS). pose proof (p_CK _ HS). lia. }
  assert (Mem : forall a, In a l -> a = KLt j \/ a = KIn j col \/ a = RLt v r (lim_of S b)).
  { intros a Ha. rewrite forallb_forall in Sub. specialize (Sub a Ha). rewrite !orb_true_iff in Sub.
    destruct Sub as [[Q | Q] | Q]; apply atom_eqb_eq in Q; auto. }
  assert (Has : forall a, existsb (atom_eqb a) l = true -> In a l).
  { intros a Ha. apply existsb_exists in Ha. destruct Ha as [a' [Ia Qa]]. apply atom_eqb_eq in Qa. subst a'. exact Ia. }
  apply Has in HasK. unfold active.
  destruct (Z.ltb_spec (ev E VIT + j) (ev E VNK)) as [HJ | HJ]; cbn [andb].
  2: { apply Bool.not_true_is_false. intros A. rewrite forallb_forall in A. specialize (A _ HasK). cbn in A. apply Z.ltb_lt in A. lia. }
  specialize (Ec HJ).
  assert (W : forallb (eva S E) l = true <-> (t_of E b + r <? lim_of S b) = true /\ (koff E (ev E VIT + j) + col <? sK S) = true).
  { rewrite forallb_forall. split.
    - intros A. split.
      + apply orb_true_iff in HasR. destruct HasR as [Q | Q]; [rewrite <- Er; apply A, Has, Q |].
        apply Z.ltb_lt, whole_rows_ok; assumption.
      + apply orb_true_iff in HasC. destruct HasC as [Q | Q]; [rewrite <- Ec; apply A, Has, Q |].
        apply Z.eqb_eq in Q. apply Z.ltb_lt. pose proof (ev_koff _ _ _ HE (ev E VIT + j) ltac:(lia)) as K1.
        rewrite (e_KT _ HS), ceil_whole in K1 by (exact Q || apply (p_CK _ HS)). lia.
    - intros [A1 A2] a Ha. destruct (Mem a Ha) as [-> | [-> | ->]].
      + cbn. apply Z.ltb_lt. exact HJ.
      + rewrite Ec. exact A2.
      + rewrite Er. exact A1. }
  destruct (forallb (eva S E) l), (t_of E b + r <? lim_of S b), (koff E (ev E VIT + j) + col <? sK S); cbn; try reflexivity;
    destruct W as [W1 W2]; try (destruct (W1 eq_refl); discriminate); (symmetry; apply W2; auto) || (apply W2; auto).
Qed.

Lemma sixteen_is : forall b r j col, map (evb S E) (sixteen b r j col)
  = map (fun i => fb S E b r (ev E VIT + j) (col + Z.of_nat i)) (seq 0 16).
Proof. intros. reflexivity. Qed.

(** A copy: 16 bytes of A or B, or no read at all where they are not in the
    matrix, and then the bytes are zeros. *)
Lemma copy_ok : forall ga go size bs gl, copy_from S ga go size = Some bs -> clean S E gl ->
  aligned (ev64 E ga + go) 16 = true
  /\ ((ev32 S E size = 16 /\ exists gl', read_global_bytes L gl (ev64 E ga + go) 16 = Ok (map (evb S E) bs, gl')
         /\ clean S E gl' /\ (forall cs, cs_ok S E gl cs -> cs_ok S E gl' cs))
      \/ (ev32 S E size = 0 /\ map (evb S E) bs = repeat 0 16)).
Proof.
  intros ga go size bs gl H Hc. destruct ga as [[bf |] tm tn [j |] cst |]; try discriminate H.
  unfold copy_from in H.
  assert (Hb : exists b, bf = buf_of b /\ match bf with BA => Some false | BB => Some true | BC => None end = Some b).
  { destruct bf; [exists false | exists true | discriminate H]; auto. }
  destruct Hb as [b [Eb Sb]]. rewrite Sb in H.
  assert (Sd : side S b = (fst (fst (fst (side S b))), tiles_of b, lim_of S b, tile_of S b)) by (destruct b; reflexivity).
  rewrite Sd in H. set (v := fst (fst (fst (side S b)))) in *.
  destruct (if b then (tn, tm) else (tm, tn)) as [mn ot] eqn:Mo.
  set (tot := cst + go) in *.
  set (col := match size with Sz l => match kin_col l with Some c0 => c0 | None => tot mod sK S end | _ => tot mod sK S end) in *.
  set (r := (tot - col) / sK S) in *. cbv zeta in H.
  match type of H with (if ?q then _ else _) = _ => destruct q eqn:Q; [| discriminate H] end.
  rewrite !andb_true_iff in Q. destruct Q as [[[[[[[[[[[Q1 Q2] Q3] Q4] Q5] Q6] Q7] Q8] Q9] Q10] Q11] Q12].
  apply Z.eqb_eq in Q1, Q3, Q8. apply Z.leb_le in Q4, Q6, Q7, Q9, Q10, Q11, Q12. apply Z.ltb_lt in Q5.
  destruct size as [| | | | l | |]; try discriminate H.
  match type of H with (if ?q then _ else _) = _ => destruct q eqn:Cv; [| discriminate H] end.
  assert (Hbs : bs = sixteen b r j col) by congruence. subst bs. clear H.
  destruct (t_range b) as [T0 [T1 [T2 [T3 T4]]]].
  set (J := ev E VIT + j).
  (* the address *)
  assert (Lin : tm * ev E VTM + tn * ev E VTN = t_of E b * sK S).
  { apply orb_true_iff in Q2. rewrite andb_true_iff, !Z.eqb_eq in Q2.
    assert (mn * t_of E b = t_of E b * sK S).
    { destruct Q2 as [Q2 | [Q2 Q2']]; [rewrite Q2; ring | rewrite (only_tile b Q2'); ring]. }
    destruct b; injection Mo as -> ->; subst ot; cbn in *; lia. }
  set (B := pbuf E (buf_of b)).
  assert (Ad : ev64 E (A64 (Some bf) tm tn (Some j) cst) = u64 (B + t_of E b * sK S + koff E J + cst)).
  { cbn [ev64 option_map oz]. rewrite Eb. f_equal. fold B. fold J. lia. }
  assert (Al : aligned (ev64 E (A64 (Some bf) tm tn (Some j) cst) + go) 16 = true).
  { unfold aligned. apply Z.eqb_eq. rewrite Ad. unfold u64.
    assert (D : forall x y, (x mod two64 + y) mod 16 = (x + y) mod 16).
    { intros x y. rewrite <- (Zplus_mod_idemp_l (x mod two64) y 16), <- (Zplus_mod_idemp_l x y 16). f_equal. f_equal.
      apply Z.mod_mod_divide. exists 1152921504606846976. reflexivity. }
    rewrite D. replace (B + t_of E b * sK S + koff E J + cst + go) with (B + (t_of E b + r) * sK S + koff E J + col) by (unfold tot in Q3; nia).
    pose proof (l_16 _ _ _ _ HL b) as A1. fold B in A1. pose proof (koff_16 J) as A2. pose proof k_16 as A3.
    apply Z.mod_divide in A1, A2, A3, Q8; try lia. apply Z.mod_divide; [lia |].
    repeat apply Z.divide_add_r; try assumption. apply Z.divide_mul_r. exact A3. }
  split; [exact Al |].
  assert (Szv : forallb (eva S E) l = active S E b r J col).
  { destruct (existsb (atom_eqb Never) l) eqn:Nv.
    - rewrite andb_true_iff, Z.eqb_eq, Z.leb_le in Cv. destruct Cv as [C1 C2].
      apply existsb_exists in Nv. destruct Nv as [a [Ia Qa]]. apply atom_eqb_eq in Qa. subst a.
      transitivity false.
      + apply Bool.not_true_is_false. intros A. rewrite forallb_forall in A. specialize (A _ Ia). discriminate A.
      + symmetry. unfold active. rewrite (only_tile b C1). cbn [Z.add]. replace (r <? lim_of S b) with false by (symmetry; apply Z.ltb_ge; lia).
        rewrite andb_false_r. reflexivity.
    - apply covers_copy_ok; try assumption; lia. }
  pose proof (ev_range _ _ _ HE VIT) as I0.
  cbn [ev32]. rewrite Szv. destruct (active S E b r J col) eqn:Ac.
  - left. split; [reflexivity |].
    assert (Ac' := Ac). unfold active in Ac'. rewrite !andb_true_iff, !Z.ltb_lt in Ac'. destruct Ac' as [[A1 A2] A3].
    pose proof (koff_bound E J) as Kb. pose proof (p_K _ HS) as Kp.
    assert (Tot : B + t_of E b * sK S + koff E J + cst + go = B + (t_of E b + r) * sK S + koff E J + col) by (unfold tot in Q3; nia).
    assert (End : forall i, 0 <= i < 16 -> in_buf S E b (B + (t_of E b + r) * sK S + koff E J + col + i)).
    { intros i Hi. unfold in_buf. fold B.
      assert (A4 : active S E b r J (col + i) = true) by (rewrite active_16; [exact Ac | lia | exact Q8 | exact Hi]).
      unfold active in A4. rewrite !andb_true_iff, !Z.ltb_lt in A4. destruct A4 as [_ A4]. nia. }
    pose proof (l_low _ _ _ _ HL (buf_of b)) as B0. fold B in B0. pose proof (l_end _ _ _ _ HL b) as B1. fold B in B1.
    assert (Eq : ev64 E (A64 (Some bf) tm tn (Some j) cst) + go = B + (t_of E b + r) * sK S + koff E J + col).
    { rewrite Ad, u64_small; [exact Tot |]. pose proof (End 0 ltac:(lia)) as En. unfold in_buf in En. fold B in En. nia. }
    rewrite Eq.
    destruct (read_ok 16 gl (B + (t_of E b + r) * sK S + koff E J + col) Hc) as [gl' [R [C' P]]].
    { intros i Hi. exists b. apply End. exact Hi. }
    exists gl'. split; [| split; assumption]. rewrite R. f_equal. f_equal. rewrite sixteen_is. apply map_ext_in. intros i Hi. apply in_seq in Hi.
    unfold fb. fold J. rewrite active_16 by lia. rewrite Ac. f_equal. fold B. lia.
  - right. split; [reflexivity |]. rewrite sixteen_is.
    assert (Z0 : forall i, In i (seq 0 16) -> fb S E b r (ev E VIT + j) (col + Z.of_nat i) = 0).
    { intros i Hi. apply in_seq in Hi. unfold fb. fold J. rewrite active_16 by lia. rewrite Ac. reflexivity. }
    rewrite (map_ext_in _ (fun _ => 0) _ Z0). reflexivity.
Qed.
End Global.

Section Output.
Variables (S : shape) (E : env).

(** Is word [(r, n)] of the tile in the matrix, and which word of C is it. *)
Definition act_out (r n : Z) : bool := (ev E VTM + r <? sM S) && (ev E VTN + n <? sN S).
Definition word_no (r n : Z) : Z := (ev E VTM + r) * sN S + (ev E VTN + n).
Definition c0 (i : Z) : Z := of_bytes (map (fun j => gbyte E (pbuf E BC + 4 * i + Z.of_nat j)) (seq 0 4)).
Definition updc (cs : Z -> cword) (i : Z) (w : cword) : Z -> cword := fun x => if x =? i then w else cs x.

(** One write of the epilogue, as it changes the words of C. *)
Definition app1 (who : nat * nat) (e : Z * Z) (cs : Z -> cword) : option (Z -> cword) :=
  let '(r, n) := e in
  if act_out r n then
    let i := word_no r n in let v := acc S E r n 0 in
    match ev E VNZ =? 1, cs i with
    | true, Fresh => Some (updc cs i (Stored who v))
    | false, Fresh => Some (updc cs i (Added (u32 (c0 i + v))))
    | false, Added w => Some (updc cs i (Added (u32 (w + v))))
    | _, _ => None
    end
  else Some cs.
Fixpoint apps (who : nat * nat) (es : effs) (cs : Z -> cword) : option (Z -> cword) :=
  match es with [] => Some cs | e :: rest => match app1 who e cs with Some cs1 => apps who rest cs1 | None => None end end.

Lemma apps_app : forall who a b cs, apps who (a ++ b) cs = match apps who a cs with Some cs1 => apps who b cs1 | None => None end.
Proof. intros who a. induction a as [| e a IH]; intros b cs; [reflexivity |]. cbn. destruct (app1 who e cs); [apply IH | reflexivity]. Qed.

(** Every added word is a 32-bit value. *)
Definition words_ok (cs : Z -> cword) : Prop := forall i w, cs i = Added w -> 0 <= w < two32.
Lemma app1_words_ok : forall who e cs cs', words_ok cs -> app1 who e cs = Some cs' -> words_ok cs'.
Proof.
  intros who [r n] cs cs' H A. unfold app1 in A. destruct (act_out r n); [| injection A as <-; exact H].
  destruct (ev E VNZ =? 1), (cs (word_no r n)) eqn:Q; try discriminate A; injection A as <-; intros i w Hw; unfold updc in Hw;
    destruct (i =? word_no r n); try (injection Hw as <-; apply u32_bound); try discriminate Hw; exact (H _ _ Hw).
Qed.

Variables (L : launch) (c : nat) (m : mode).
Hypothesis HS : shape_facts S.
Hypothesis HE : envok S E m.
Hypothesis HL : launch_facts S L c E.

Lemma store_n : forall who bs gl a, 0 <= a ->
  (forall i, (i < List.length bs)%nat -> tget (key (a + Z.of_nat i)) gl = None /\ in_c S E (a + Z.of_nat i)) ->
  exists gl', store_global_bytes L who gl a bs = Ok gl'
    /\ (forall i, (i < List.length bs)%nat -> tget (key (a + Z.of_nat i)) gl' = Some (GStored who (nth i bs 0)))
    /\ (forall x, 0 <= x -> (forall i, (i < List.length bs)%nat -> x <> a + Z.of_nat i) -> tget (key x) gl' = tget (key x) gl).
Proof.
  intros who bs. induction bs as [| b bs IH]; intros gl a Ha H.
  - exists gl. split; [reflexivity | split; [cbn; lia | auto]].
  - destruct (H 0%nat ltac:(cbn; lia)) as [N I]. rewrite Z.add_0_r in N, I.
    destruct (l_chere _ _ _ _ HL _ I) as [v [Hv _]]. pose proof (l_cend _ _ _ _ HL) as Ce.
    assert (R : in_range a two64 = true) by (unfold in_range; unfold in_c in I; rewrite andb_true_iff, Z.leb_le, Z.ltb_lt; lia).
    destruct (IH (tset (key a) (GStored who b) gl) (a + 1) ltac:(lia)) as [gl' [S1 [S2 S3]]].
    { intros i Hi. destruct (H (Datatypes.S i) ltac:(cbn; lia)) as [N' I'].
      replace (a + 1 + Z.of_nat i) with (a + Z.of_nat (Datatypes.S i)) by lia. split; [| exact I'].
      rewrite tget_other by lia. exact N'. }
    exists gl'. split; [| split].
    + cbn [store_global_bytes]. unfold store_global. rewrite R, (l_gm _ _ _ _ HL), Hv, N. exact S1.
    + intros [| i] Hi.
      * rewrite Z.add_0_r. cbn [nth]. rewrite S3; [apply tget_tset_same | exact Ha | intros; lia].
      * replace (a + Z.of_nat (Datatypes.S i)) with (a + 1 + Z.of_nat i) by lia. cbn [nth]. apply S2. cbn in Hi. lia.
    + intros x Hx Hn. rewrite S3.
      * apply tget_other; [exact Hx | exact Ha | specialize (Hn 0%nat ltac:(cbn; lia)); lia].
      * exact Hx.
      * intros i Hi. specialize (Hn (Datatypes.S i) ltac:(cbn; lia)). lia.
Qed.

Lemma store_app : forall who x y gl a, store_global_bytes L who gl a (x ++ y)
  = match store_global_bytes L who gl a x with Ok g => store_global_bytes L who g (a + Z.of_nat (List.length x)) y | Bad w => Bad w end.
Proof.
  intros who x. induction x as [| b x IH]; intros y gl a; [cbn; rewrite Z.add_0_r; reflexivity |].
  cbn [store_global_bytes app]. destruct (store_global L who gl a b); [| reflexivity].
  rewrite IH. destruct (store_global_bytes L who a0 (a + 1) x); [| reflexivity]. f_equal. cbn [List.length]. lia.
Qed.

Lemma pc_low : 0 <= pbuf E BC. Proof. exact (proj1 (l_low _ _ _ _ HL BC)). Qed.

Lemma cells_after : forall gl gl' cs i w, 0 <= i < sM S * sN S -> clean S E gl -> cs_ok S E gl cs ->
  (forall j, (j < 4)%nat -> tget (key (pbuf E BC + 4 * i + Z.of_nat j)) gl' = cbyte w j) ->
  (forall x, 0 <= x -> (forall j, (j < 4)%nat -> x <> pbuf E BC + 4 * i + Z.of_nat j) -> tget (key x) gl' = tget (key x) gl) ->
  clean S E gl' /\ cs_ok S E gl' (updc cs i w).
Proof.
  intros gl gl' cs i w Hi Hc Hs H1 H2. pose proof pc_low. split.
  - intros x Hx Hn. rewrite H2; [apply Hc; assumption | exact Hx |].
    intros j Hj Q. apply Hn. rewrite Q. apply in_c_word; assumption.
  - intros i' j Hi' Hj. unfold updc. destruct (Z.eqb_spec i' i) as [-> | Hd]; [apply H1; exact Hj |].
    rewrite H2; [apply Hs; assumption | lia | intros j' Hj'; lia].
Qed.

Lemma store_word : forall who v gl cs i, 0 <= i < sM S * sN S -> clean S E gl -> cs_ok S E gl cs -> cs i = Fresh ->
  exists gl', store_global_bytes L who gl (pbuf E BC + 4 * i) (to_bytes 4 v) = Ok gl'
    /\ clean S E gl' /\ cs_ok S E gl' (updc cs i (Stored who v)).
Proof.
  intros who v gl cs i Hi Hc Hs F. pose proof pc_low.
  destruct (store_n who (to_bytes 4 v) gl (pbuf E BC + 4 * i) ltac:(lia)) as [gl' [S1 [S2 S3]]].
  { intros j Hj. rewrite to_bytes_length in Hj. split; [rewrite Hs by assumption; rewrite F; reflexivity | apply in_c_word; assumption]. }
  exists gl'. split; [exact S1 |]. rewrite to_bytes_length in S2, S3. apply (cells_after gl); try assumption.
Qed.

Lemma added_n : forall n gl a, 0 <= a ->
  (forall i, (i < n)%nat -> in_c S E (a + Z.of_nat i)) ->
  forall f, (forall i, (i < n)%nat -> match tget (key (a + Z.of_nat i)) gl with None => gbyte E (a + Z.of_nat i) = f i | Some (GAdded v) => v = f i | _ => False end) ->
  added_bytes L gl a n = Ok (map f (seq 0 n)).
Proof.
  induction n as [| n IH]; intros gl a Ha I f H; [reflexivity |].
  pose proof (I 0%nat ltac:(lia)) as I0. pose proof (H 0%nat ltac:(lia)) as H0. rewrite Z.add_0_r in I0, H0.
  destruct (l_chere _ _ _ _ HL _ I0) as [v [Hv _]]. pose proof (l_cend _ _ _ _ HL) as Ce.
  assert (R : in_range a two64 = true) by (unfold in_range; unfold in_c in I0; rewrite andb_true_iff, Z.leb_le, Z.ltb_lt; lia).
  cbn [added_bytes seq map]. unfold added_byte. rewrite R, (l_gm _ _ _ _ HL), Hv.
  assert (V : match tget (key a) gl with None => v = f 0%nat | Some (GAdded v) => v = f 0%nat | _ => False end).
  { destruct (tget (key a) gl); [exact H0 |]. unfold gbyte in H0. rewrite Hv in H0. exact H0. }
  rewrite (IH gl (a + 1) ltac:(lia)) with (f := fun i => f (Datatypes.S i)).
  - rewrite <- seq_shift, map_map. destruct (tget (key a) gl) as [[| w u | u] |]; try contradiction; rewrite V; reflexivity.
  - intros i Hi. replace (a + 1 + Z.of_nat i) with (a + Z.of_nat (Datatypes.S i)) by lia. apply I. lia.
  - intros i Hi. replace (a + 1 + Z.of_nat i) with (a + Z.of_nat (Datatypes.S i)) by lia. apply (H (Datatypes.S i)). lia.
Qed.

Lemma add_word_ok : forall v gl cs i, 0 <= i < sM S * sN S -> clean S E gl -> cs_ok S E gl cs -> words_ok cs ->
  forall was, (cs i = Fresh /\ was = c0 i) \/ cs i = Added was ->
  exists bs, added_bytes L gl (pbuf E BC + 4 * i) 4 = Ok bs /\ of_bytes bs = was
    /\ clean S E (put_added gl (pbuf E BC + 4 * i) (to_bytes 4 (u32 (was + v))))
    /\ cs_ok S E (put_added gl (pbuf E BC + 4 * i) (to_bytes 4 (u32 (was + v)))) (updc cs i (Added (u32 (was + v)))).
Proof.
  intros v gl cs i Hi Hc Hs Hw was W. pose proof pc_low.
  assert (Rd : exists bs, added_bytes L gl (pbuf E BC + 4 * i) 4 = Ok bs /\ of_bytes bs = was).
  { destruct W as [[F ->] | F].
    - exists (map (fun j => gbyte E (pbuf E BC + 4 * i + Z.of_nat j)) (seq 0 4)). split; [| reflexivity].
      apply added_n; [lia | intros j Hj; apply in_c_word; assumption |].
      intros j Hj. rewrite (Hs i j Hi Hj), F. reflexivity.
    - exists (map (fun j => nth j (to_bytes 4 was) 0) (seq 0 4)). split.
      + apply added_n; [lia | intros j Hj; apply in_c_word; assumption |].
        intros j Hj. rewrite (Hs i j Hi Hj), F. reflexivity.
      + change (map (fun j => nth j (to_bytes 4 was) 0) (seq 0 4)) with (to_bytes 4 was). apply of_to_bytes, (Hw i), F. }
  destruct Rd as [bs [R1 R2]]. exists bs. split; [exact R1 | split; [exact R2 |]].
  apply (cells_after gl); try assumption.
  - intros j Hj. destruct (put_added_in gl (pbuf E BC + 4 * i) (to_bytes 4 (u32 (was + v))) j ltac:(lia)) as [b [N ->]]; [rewrite to_bytes_length; exact Hj |].
    unfold cbyte. rewrite (nth_error_nth _ _ 0 N). reflexivity.
  - intros x Hx Hn. apply put_added_out; [lia |]. intros j Hj Q. rewrite to_bytes_length in Hj. apply (Hn j Hj). apply key_inj in Q; lia.
Qed.

(* ------------------------------------------------------------------ *)
(** ** The address and the guard of a write                            *)
(* ------------------------------------------------------------------ *)

Hypothesis HT : tile_facts S E.

Lemma same_block : forall d t lim a b, 0 < d -> t mod d = 0 -> lim mod d = 0 -> 0 <= a -> 0 <= b -> a / d = b / d ->
  (t + a <? lim) = (t + b <? lim).
Proof.
  intros d t lim a b Hd H1 H2 Ha Hb Q.
  assert (P : forall x, 0 <= x -> (t + x <? lim) = (t / d + x / d <? lim / d)).
  { intros x Hx. pose proof (Z.div_mod t d ltac:(lia)) as T1. pose proof (Z.div_mod lim d ltac:(lia)) as T2.
    pose proof (Z.div_mod x d ltac:(lia)) as T3. pose proof (Z.mod_pos_bound x d Hd) as T4. rewrite H1 in T1. rewrite H2 in T2.
    set (qt := t / d) in *. set (ql := lim / d) in *. set (qx := x / d) in *. set (rx := x mod d) in *. clearbody qt ql qx rx.
    destruct (Z.ltb_spec (t + x) lim), (Z.ltb_spec (qt + qx) ql); try reflexivity; exfalso.
    - assert (d * ql <= d * (qt + qx)) by (apply Z.mul_le_mono_nonneg_l; lia). lia.
    - assert (d * (qt + qx + 1) <= d * ql) by (apply Z.mul_le_mono_nonneg_l; lia). lia. }
  rewrite (P a Ha), (P b Hb), Q. reflexivity.
Qed.
Lemma mod_of_mod : forall t c0 d, 0 < d -> 0 < c0 -> t mod c0 = 0 -> c0 mod d = 0 -> t mod d = 0.
Proof.
  intros t c1 d Hd Hc H1 H2. apply Z.mod_divide in H1, H2; try lia. apply Z.mod_divide; [lia |]. exact (Z.divide_trans _ _ _ H2 H1).
Qed.
Lemma tm16 : ev E VTM mod 16 = 0.
Proof. apply (mod_of_mod _ (sCM S)); [lia | exact (p_CM _ HS) | exact (tm_whole _ _ HT) | exact (d_CM _ HS)]. Qed.
Lemma tn8 : ev E VTN mod 8 = 0.
Proof. apply (mod_of_mod _ (sCN S)); [lia | exact (p_CN _ HS) | exact (tn_whole _ _ HT) | exact (d_CN _ HS)]. Qed.

Lemma covers_out_ok : forall r n l, 0 <= r < sCM S -> 0 <= n < sCN S -> covers_out S r n l = true ->
  forallb (eva S E) l = act_out r n.
Proof.
  intros r n l Hr Hn H. unfold covers_out in H. rewrite !andb_true_iff in H. destruct H as [[Sub Hm] Hn2].
  pose proof (tm_low _ _ HT). pose proof (tn_low _ _ HT). pose proof (tm_high _ _ HT). pose proof (tn_high _ _ HT).
  pose proof (b_CM _ HS). pose proof (b_CN _ HS).
  assert (Vm : forall r' lim, (r' / 16 =? r / 16) && (lim =? sM S) && (0 <=? r') && (r' <? sCM S) = true ->
    eva S E (RLt VTM r' lim) = (ev E VTM + r <? sM S)).
  { intros r' lim Q. rewrite !andb_true_iff, !Z.eqb_eq, Z.leb_le, Z.ltb_lt in Q. destruct Q as [[[Q1 ->] Q3] Q4].
    cbn. rewrite u32_small by lia. apply (same_block 16); try lia; [exact tm16 | exact (d_M _ HS)]. }
  assert (Vn : forall n' lim, (n' / 8 =? n / 8) && (lim =? sN S) && (0 <=? n') && (n' <? sCN S) = true ->
    eva S E (RLt VTN n' lim) = (ev E VTN + n <? sN S)).
  { intros n' lim Q. rewrite !andb_true_iff, !Z.eqb_eq, Z.leb_le, Z.ltb_lt in Q. destruct Q as [[[Q1 ->] Q3] Q4].
    cbn. rewrite u32_small by lia. apply (same_block 8); try lia; [exact tn8 | exact (d_N _ HS)]. }
  rewrite forallb_forall in Sub.
  assert (W : forallb (eva S E) l = true <-> act_out r n = true).
  { unfold act_out. rewrite forallb_forall, andb_true_iff. split.
    - intros A. split.
      + apply orb_true_iff in Hm. destruct Hm as [Q | Q].
        * apply existsb_exists in Q. destruct Q as [a [Ia Qa]]. specialize (Sub a Ia). specialize (A a Ia).
          destruct a as [| | v r' lim |]; try discriminate Qa. destruct v; try discriminate Qa. rewrite (Vm _ _ Sub) in A. exact A.
        * apply Z.ltb_lt. apply (whole_rows_ok S E HS HT false); assumption.
      + apply orb_true_iff in Hn2. destruct Hn2 as [Q | Q].
        * apply existsb_exists in Q. destruct Q as [a [Ia Qa]]. specialize (Sub a Ia). specialize (A a Ia).
          destruct a as [| | v r' lim |]; try discriminate Qa. destruct v; try discriminate Qa. rewrite (Vn _ _ Sub) in A. exact A.
        * apply Z.ltb_lt. apply (whole_rows_ok S E HS HT true); assumption.
    - intros [A1 A2] a Ia. specialize (Sub a Ia). destruct a as [| | v r' lim |]; try discriminate Sub.
      destruct v; try discriminate Sub; [rewrite (Vm _ _ Sub); exact A1 | rewrite (Vn _ _ Sub); exact A2]. }
  destruct (forallb (eva S E) l), (act_out r n); try reflexivity; destruct W as [W1 W2]; [symmetry; apply W1; reflexivity | apply W2; reflexivity].
Qed.

Lemma out_word_ok : forall ga o v l r n, out_word S ga o v l = Some (r, n) ->
  forallb (eva S E) l = act_out r n /\ ev32 S E v = acc S E r n 0
  /\ (act_out r n = true -> 0 <= word_no r n < sM S * sN S /\ ev64 E ga + o = pbuf E BC + 4 * word_no r n).
Proof.
  intros ga o v l r n H. destruct ga as [[[| |] |] tm tn [j |] cst |]; try discriminate H.
  destruct v as [| | | | | | r' n' h]; try discriminate H. destruct h; try discriminate H. unfold out_word in H.
  match type of H with (if ?q then _ else _) = _ => destruct q eqn:Q; [| discriminate H] end.
  assert (r' = r /\ n' = n) as [-> ->] by (split; congruence). clear H.
  rewrite !andb_true_iff in Q. destruct Q as [[[[[[[[[Q1 Q2] Q3] Q4] Q5] Q6] Q7] Q8] Q9] Q10].
  apply Z.eqb_eq in Q3. apply Z.leb_le in Q4, Q6, Q8, Q9. apply Z.ltb_lt in Q5, Q7.
  split; [apply covers_out_ok; [lia | lia | exact Q10] | split; [reflexivity |]].
  intros A. unfold act_out in A. rewrite andb_true_iff, !Z.ltb_lt in A. destruct A as [A1 A2].
  pose proof (tm_low _ _ HT) as T1. pose proof (tn_low _ _ HT) as T2. pose proof (tm_high _ _ HT) as T3. pose proof (tn_high _ _ HT) as T4.
  pose proof (p_N _ HS) as Np. pose proof (p_M _ HS) as Mp.
  assert (R : 0 <= word_no r n < sM S * sN S) by (unfold word_no; nia). split; [exact R |].
  assert (Lm : tm * ev E VTM = 4 * sN S * ev E VTM).
  { apply orb_true_iff in Q1. rewrite andb_true_iff, !Z.eqb_eq in Q1. destruct Q1 as [-> | [-> Q1]]; [reflexivity |].
    rewrite Q1 in T3. replace (ev E VTM) with 0 by lia. ring. }
  assert (Ln : tn * ev E VTN = 4 * ev E VTN).
  { apply orb_true_iff in Q2. rewrite andb_true_iff, !Z.eqb_eq in Q2. destruct Q2 as [-> | [-> Q2]]; [reflexivity |].
    rewrite Q2 in T4. replace (ev E VTN) with 0 by lia. ring. }
  cbn [ev64 option_map oz]. rewrite Lm, Ln. pose proof pc_low. pose proof (l_cend _ _ _ _ HL).
  assert (Sm : pbuf E BC + 4 * sN S * ev E VTM + 4 * ev E VTN + 0 + cst + o = pbuf E BC + 4 * word_no r n) by (unfold word_no; nia).
  rewrite u64_small; [exact Sm |]. nia.
Qed.
End Output.

Print Assumptions sbin_ok.
Print Assumptions smad_ok.
Print Assumptions ssetp_ok.
Print Assumptions magic_divides.
Print Assumptions copy_ok.
Print Assumptions store_word.
Print Assumptions add_word_ok.
Print Assumptions out_word_ok.
