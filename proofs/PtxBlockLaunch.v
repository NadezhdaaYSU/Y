(** * A kernel the check accepts is right on every launch

    [a_checked_kernel_gives_the_product]: let [PtxBlockSym.check] accept a
    kernel for a shape.  Take any launch that meets [contract], and any order
    its threads, warps and blocks can take their steps in.  Then

    - no step faults (no race, no unset register, no absent or misaligned
      memory, ...), the launch never gets stuck and ends within a fixed number
      of steps;
    - when it has ended, each word C[r][c] is the sum over k of
      A[r][k] * B[c][k] in 32-bit arithmetic, added to what C held at the
      launch if K was split over blocks ([gz] above 1);
    - no other byte of global memory has changed.

    ** The contract

    What the caller must see to; nothing here checks it at a launch:

    - the grid is [gx, gy, gz], all positive, [gx * gy] below 2^32 and
      [gz] plus the number of K tiles below 2^32.  Any such grid is right: a
      block takes every [gx * gy]-th tile, and [gz] blocks share K;
    - the block is the kernel's thread count in x, 1 in y and z;
    - the launch gives at least the shared memory the shape names, from an
      address that is a multiple of 16, below 2^32;
    - A (M x K signed bytes), B (N x K) and C (M x N words) are there and end
      by 2^64, A and B start at a multiple of 16, C at a multiple of 8;
    - C shares no byte with A or B.  A and B may be the same;
    - memory holds bytes.

    With [gz] above 1 the caller must zero C first to get the product alone.

    ** How

    The variables of the check get their values for each block, tile and K tile
    ([bv], [is_for]), and the contract gives what the rules need ([envok_for],
    [launch_facts_for]).  Then induction: over the K tiles ([kloop]), over the
    block's tiles ([tiles_loop]), over the blocks ([blocks_upto]).  Every tile
    has one number and every number one tile, for each of the three ways the
    compiler numbers them ([tile_of_id], [id_of_tile]).  The shares of the
    blocks that split K add up to the source's sum
    ([shares_are_the_product]).  That gives one order that ends well, and
    [PtxBlockOrders.one_good_order_decides] gives the rest.

    ** What stays trusted

    That a GPU does what [PtxBlock.v] says, and that a launch without its races
    behaves as if each step were one whole step (see there); the launch itself;
    and that the sum above is what the source means.

    Used by: [Int8GemmPtxLaunch.v].
    Gates:  tests/proofs_are_checked.rs *)

From Stdlib Require Import ZArith List String Bool Lia Arith.
Require Import PtxBlock PtxBlockOrders PtxBlockSym PtxBlockSymValues PtxBlockSymRuns.
Import ListNotations.
Local Open Scope Z_scope.

(* ------------------------------------------------------------------ *)
(** ** Tiles and their numbers                                         *)
(* ------------------------------------------------------------------ *)

Section Tiles.
Variable S : shape.
Hypothesis HS : shape_facts S.

Definition t_pg : Z := sG S * sTN S.
Definition t_first (T : Z) : Z := binz MulLo (binz Div T t_pg) (sG S).
Definition t_gs (T : Z) : Z := if (sTM S =? 1) || (sTN S =? 1) then 1 else binz Min (binz Sub (sTM S) (t_first T)) (sG S).
Definition t_tm (T : Z) : Z :=
  if sTM S =? 1 then 0 else if sTN S =? 1 then binz MulLo T (sCM S)
  else binz MulLo (binz Add (t_first T) (binz Rem (binz Rem T t_pg) (t_gs T))) (sCM S).
Definition t_tn (T : Z) : Z :=
  if sTM S =? 1 then binz MulLo T (sCN S) else if sTN S =? 1 then 0
  else binz MulLo (binz Div (binz Rem T t_pg) (t_gs T)) (sCN S).

Lemma binz_range : forall b x y, match b with Add | Sub | MulLo | Div | Rem | Min => True | _ => False end ->
  0 <= x < two32 -> 0 <= y < two32 -> 0 <= binz b x y < two32.
Proof.
  intros b x y Hb Hx Hy. unfold binz. destruct b; try contradiction; cbn [bin_val]; try apply u32_bound; try lia.
  - destruct (Z.eqb_spec y 0); [lia |]. pose proof (Z.div_pos x y ltac:(lia) ltac:(lia)). pose proof (Z.div_le_upper_bound x y x ltac:(lia) ltac:(nia)). lia.
  - destruct (Z.eqb_spec y 0); [lia |]. pose proof (Z.mod_pos_bound x y ltac:(lia)). lia.
Qed.

Lemma tiles_pos : 0 < sTM S /\ 0 < sTN S /\ 0 < sKT S.
Proof.
  rewrite (e_TM _ HS), (e_TN _ HS), (e_KT _ HS). pose proof (p_M _ HS). pose proof (p_N _ HS). pose proof (p_K _ HS).
  pose proof (p_CM _ HS). pose proof (p_CN _ HS). pose proof (p_CK _ HS). repeat split; apply Z.div_str_pos; lia.
Qed.
Lemma small_consts : 0 <= sTM S < two32 /\ 0 <= sTN S < two32 /\ 0 <= sG S < two32 /\ 0 <= t_pg < two32 /\ 0 <= sCM S < two32 /\ 0 <= sCN S < two32 /\ 0 <= sKT S < two32 /\ 0 <= sCK S < two32.
Proof.
  destruct tiles_pos as [P1 [P2 P3]]. pose proof (p_G _ HS). pose proof (b_G _ HS). pose proof (b_tiles _ HS). pose proof (b_CM _ HS). pose proof (b_CN _ HS). pose proof (b_CK _ HS).
  pose proof (p_CM _ HS). pose proof (p_CN _ HS). pose proof (p_CK _ HS). pose proof (b_KT _ HS). unfold t_pg. repeat split; nia.
Qed.
Lemma t_range_all : forall T, 0 <= T < two32 -> 0 <= t_gs T < two32 /\ 0 <= t_tm T < two32 /\ 0 <= t_tn T < two32.
Proof.
  intros T HT. destruct small_consts as [C1 [C2 [C3 [C4 [C5 [C6 _]]]]]]. pose proof two32_pos.
  assert (F : 0 <= t_first T < two32) by (unfold t_first; auto using binz_range).
  assert (G : 0 <= t_gs T < two32) by (unfold t_gs; destruct ((sTM S =? 1) || (sTN S =? 1)); [split; [lia | reflexivity] | auto using binz_range]).
  split; [exact G |]. unfold t_tm, t_tn. destruct (sTM S =? 1), (sTN S =? 1); split; auto 6 using binz_range; split; (lia || reflexivity).
Qed.

(** The number of the tile in tile row [tr] and tile column [tc]. *)
Definition tid (tr tc : Z) : Z :=
  if sTM S =? 1 then tc else if sTN S =? 1 then tr
  else let q := tr / sG S in q * t_pg + (tc * Z.min (sTM S - q * sG S) (sG S) + (tr - q * sG S)).

Lemma tile_of_id : forall T, 0 <= T < sTM S * sTN S -> exists tr tc, 0 <= tr < sTM S /\ 0 <= tc < sTN S
  /\ t_tm T = tr * sCM S /\ t_tn T = tc * sCN S /\ T = tid tr tc /\ 0 < t_gs T.
Proof.
  intros T HT. destruct tiles_pos as [P1 [P2 _]]. destruct small_consts as [C1 [C2 [C3 [C4 [C5 [C6 _]]]]]]. pose proof (b_tiles _ HS) as Bt.
  pose proof (p_G _ HS) as Gp. pose proof (b_CM _ HS) as Bm. pose proof (b_CN _ HS) as Bn. pose proof (p_CM _ HS) as Mp. pose proof (p_CN _ HS) as Np.
  unfold t_tm, t_tn, t_gs, tid. destruct (Z.eqb_spec (sTM S) 1) as [E1 | E1]; cbn [orb].
  - exists 0, T. rewrite E1 in HT. unfold binz. cbn [bin_val]. rewrite u32_small by nia. repeat split; lia.
  - destruct (Z.eqb_spec (sTN S) 1) as [E2 | E2]; cbn [orb].
    + exists T, 0. rewrite E2 in HT. unfold binz. cbn [bin_val]. rewrite u32_small by nia. repeat split; lia.
    + assert (Pg : 0 < t_pg) by (unfold t_pg; nia).
      pose proof (Z.div_mod T t_pg ltac:(lia)) as D. pose proof (Z.mod_pos_bound T t_pg Pg) as R.
      assert (Q0 : 0 <= T / t_pg) by (apply Z.div_pos; lia).
      assert (Bd : binz Div T t_pg = T / t_pg) by (unfold binz; cbn [bin_val]; destruct (Z.eqb_spec t_pg 0); [lia | reflexivity]).
      assert (Br : binz Rem T t_pg = T mod t_pg) by (unfold binz; cbn [bin_val]; destruct (Z.eqb_spec t_pg 0); [lia | reflexivity]).
      set (q := T / t_pg) in *. set (r := T mod t_pg) in *. clearbody q r. unfold t_pg in *.
      assert (Qg : q * sG S < sTM S) by nia.
      assert (F : t_first T = q * sG S) by (unfold t_first, t_pg; rewrite Bd; unfold binz; cbn [bin_val]; apply u32_small; nia).
      assert (Gs : binz Min (binz Sub (sTM S) (t_first T)) (sG S) = Z.min (sTM S - q * sG S) (sG S)).
      { rewrite F. unfold binz. cbn [bin_val]. rewrite u32_small by nia. reflexivity. }
      rewrite Gs, F, Br. set (gs := Z.min (sTM S - q * sG S) (sG S)) in *. assert (Gs0 : 0 < gs <= sG S) by (unfold gs; lia).
      assert (Gs1 : gs <= sTM S - q * sG S) by (unfold gs; lia).
      assert (Rg : r < gs * sTN S) by (unfold gs; destruct (Z.min_spec (sTM S - q * sG S) (sG S)) as [[_ ->] | [_ ->]]; nia).
      pose proof (Z.div_mod r gs ltac:(lia)) as D2. pose proof (Z.mod_pos_bound r gs ltac:(lia)) as R2.
      assert (Rm : binz Rem r gs = r mod gs) by (unfold binz; cbn [bin_val]; destruct (Z.eqb_spec gs 0); [lia | reflexivity]).
      assert (Rd : binz Div r gs = r / gs) by (unfold binz; cbn [bin_val]; destruct (Z.eqb_spec gs 0); [lia | reflexivity]).
      rewrite Rm, Rd. assert (Q1 : 0 <= r / gs) by (apply Z.div_pos; lia). assert (Q2 : r / gs < sTN S) by (apply Z.div_lt_upper_bound; lia).
      exists (q * sG S + r mod gs), (r / gs). set (qr := r / gs) in *. set (rr := r mod gs) in *. clearbody qr rr.
      assert (Eq : (q * sG S + rr) / sG S = q) by (symmetry; apply (Z.div_unique_pos _ _ _ rr); lia).
      assert (Tr : 0 <= q * sG S + rr < sTM S) by nia. split; [exact Tr |]. split; [lia |]. split; [| split; [| split; [| lia]]].
      * unfold binz. cbn [bin_val]. pose proof (Z.mul_le_mono_nonneg_r (q * sG S + rr) (sTM S) (sCM S) ltac:(lia) ltac:(lia)) as X1.
        pose proof (Z.mul_nonneg_nonneg (q * sG S + rr) (sCM S) ltac:(lia) ltac:(lia)) as X2. pose proof (Z.mul_le_mono_nonneg_l 1 (sCM S) (sTM S) ltac:(lia) ltac:(lia)) as X3.
        rewrite (u32_small (q * sG S + rr)) by lia. apply u32_small. lia.
      * unfold binz. cbn [bin_val]. pose proof (Z.mul_le_mono_nonneg_r qr (sTN S) (sCN S) ltac:(lia) ltac:(lia)) as X1.
        pose proof (Z.mul_nonneg_nonneg qr (sCN S) ltac:(lia) ltac:(lia)) as X2. apply u32_small. lia.
      * cbn zeta. rewrite Eq. fold gs. lia.
Qed.

Lemma id_of_tile : forall tr tc, 0 <= tr < sTM S -> 0 <= tc < sTN S -> 0 <= tid tr tc < sTM S * sTN S
  /\ t_tm (tid tr tc) = tr * sCM S /\ t_tn (tid tr tc) = tc * sCN S.
Proof.
  intros tr tc Hr Hc. destruct tiles_pos as [P1 [P2 _]]. pose proof (b_tiles _ HS) as Bt.
  pose proof (p_G _ HS) as Gp. pose proof (b_CM _ HS) as Bm. pose proof (b_CN _ HS) as Bn. pose proof (p_CM _ HS) as Mp. pose proof (p_CN _ HS) as Np.
  assert (Rng : 0 <= tid tr tc < sTM S * sTN S).
  { unfold tid. destruct (Z.eqb_spec (sTM S) 1) as [E1 | E1]; [nia |]. destruct (Z.eqb_spec (sTN S) 1) as [E2 | E2]; [nia |]. cbn zeta. unfold t_pg.
    pose proof (Z.div_mod tr (sG S) ltac:(lia)) as D. pose proof (Z.mod_pos_bound tr (sG S) Gp) as R. assert (Q0 : 0 <= tr / sG S) by (apply Z.div_pos; lia).
    set (q := tr / sG S) in *. set (rr := tr mod sG S) in *. clearbody q rr. set (gs := Z.min (sTM S - q * sG S) (sG S)).
    assert (0 < gs /\ gs <= sG S /\ gs <= sTM S - q * sG S /\ tr - q * sG S < gs) by (unfold gs; lia). nia. }
  split; [exact Rng |]. destruct (tile_of_id (tid tr tc) Rng) as [tr' [tc' [H1 [H2 [H3 [H4 [H5 _]]]]]]]. rewrite H3, H4.
  assert (Inj : tr = tr' /\ tc = tc'); [| destruct Inj as [-> ->]; auto].
  unfold tid in H5. destruct (Z.eqb_spec (sTM S) 1) as [E1 | E1]; [lia |]. destruct (Z.eqb_spec (sTN S) 1) as [E2 | E2]; [lia |]. cbn zeta in H5. unfold t_pg in H5.
  assert (Gen : forall a b, 0 <= a < sTM S -> 0 <= b < sTN S -> exists q rr, a = q * sG S + rr /\ 0 <= q /\ a / sG S = q
      /\ 0 <= rr < Z.min (sTM S - q * sG S) (sG S) /\ 0 < Z.min (sTM S - q * sG S) (sG S) <= sG S
      /\ 0 <= b * Z.min (sTM S - q * sG S) (sG S) + (a - q * sG S) < sG S * sTN S).
  { intros a b Ha Hb. exists (a / sG S), (a mod sG S). pose proof (Z.div_mod a (sG S) ltac:(lia)) as D. pose proof (Z.mod_pos_bound a (sG S) Gp) as R.
    assert (Q0 : 0 <= a / sG S) by (apply Z.div_pos; lia). set (q := a / sG S) in *. set (rr := a mod sG S) in *. clearbody q rr.
    set (gs := Z.min (sTM S - q * sG S) (sG S)). assert (Gs : 0 < gs /\ gs <= sG S /\ gs <= sTM S - q * sG S /\ rr < gs) by (unfold gs; lia). clearbody gs.
    assert (M1 : b * gs <= (sTN S - 1) * gs) by (apply Z.mul_le_mono_nonneg_r; lia).
    assert (M2 : (sTN S - 1) * gs <= (sTN S - 1) * sG S) by (apply Z.mul_le_mono_nonneg_l; lia).
    assert (M3 : 0 <= b * gs) by (apply Z.mul_nonneg_nonneg; lia).
    assert (M4 : (sTN S - 1) * sG S = sG S * sTN S - sG S) by ring.
    repeat split; lia. }
  destruct (Gen tr tc Hr Hc) as [q [rr [A1 [A2 [A3 [A4 [A5 A6]]]]]]]. destruct (Gen tr' tc' H1 H2) as [q' [rr' [B1 [B2 [B3 [B4 [B5 B6]]]]]]].
  rewrite A3, B3 in H5.
  assert (q = q').
  { rewrite (Z.div_unique_pos (q * (sG S * sTN S) + (tc * Z.min (sTM S - q * sG S) (sG S) + (tr - q * sG S))) (sG S * sTN S) q _ A6) by ring.
    rewrite H5. symmetry. apply (Z.div_unique_pos _ _ _ _ B6). ring. }
  clear B3. subst q'. set (gs := Z.min (sTM S - q * sG S) (sG S)) in *. clearbody gs.
  assert (tc * gs + rr = tc' * gs + rr') by lia. assert (tc = tc').
  { rewrite (Z.div_unique_pos (tc * gs + rr) gs tc rr A4) by ring. rewrite H. symmetry. apply (Z.div_unique_pos _ _ _ rr' B4). ring. }
  subst tc'. split; [lia | reflexivity].
Qed.

(** The tile a word of C is in, and where in it. *)
Definition w_row (i : Z) : Z := i / sN S.
Definition w_col (i : Z) : Z := i mod sN S.
Definition w_tile (i : Z) : Z := tid (w_row i / sCM S) (w_col i / sCN S).

Lemma tiles_cover : forall lim tile t x, 0 < tile -> t = (lim + tile - 1) / tile -> 0 <= x < lim -> 0 <= x / tile < t.
Proof.
  intros lim tile t x Ht -> Hx. pose proof (Z.div_mod x tile ltac:(lia)) as D1. pose proof (Z.mod_pos_bound x tile Ht) as R1.
  pose proof (Z.div_mod (lim + tile - 1) tile ltac:(lia)) as D2. pose proof (Z.mod_pos_bound (lim + tile - 1) tile Ht) as R2.
  split; [apply Z.div_pos; lia |]. nia.
Qed.
Lemma w_tile_ok : forall i, 0 <= i < sM S * sN S -> 0 <= w_row i < sM S /\ 0 <= w_col i < sN S
  /\ 0 <= w_tile i < sTM S * sTN S /\ t_tm (w_tile i) = w_row i / sCM S * sCM S /\ t_tn (w_tile i) = w_col i / sCN S * sCN S.
Proof.
  intros i Hi. pose proof (p_N _ HS) as Np. assert (R : 0 <= w_row i < sM S) by (unfold w_row; split; [apply Z.div_pos; lia | apply Z.div_lt_upper_bound; lia]).
  assert (C0 : 0 <= w_col i < sN S) by (apply Z.mod_pos_bound; exact Np). split; [exact R | split; [exact C0 |]].
  apply id_of_tile; [exact (tiles_cover _ _ _ _ (p_CM _ HS) (e_TM _ HS) R) | exact (tiles_cover _ _ _ _ (p_CN _ HS) (e_TN _ HS) C0)].
Qed.
(** A word is in one tile. *)
Lemma w_tile_only : forall T r n, 0 <= T < sTM S * sTN S -> 0 <= r < sCM S -> 0 <= n < sCN S -> t_tn T + n < sN S ->
  w_tile ((t_tm T + r) * sN S + (t_tn T + n)) = T /\ w_row ((t_tm T + r) * sN S + (t_tn T + n)) = t_tm T + r /\ w_col ((t_tm T + r) * sN S + (t_tn T + n)) = t_tn T + n.
Proof.
  intros T r n HT Hr Hn Lt. destruct (tile_of_id T HT) as [tr [tc [H1 [H2 [H3 [H4 [H5 _]]]]]]]. pose proof (p_N _ HS) as Np.
  set (i := (t_tm T + r) * sN S + (t_tn T + n)).
  assert (W1 : w_row i = t_tm T + r) by (unfold w_row; symmetry; apply (Z.div_unique_pos _ _ _ (t_tn T + n)); unfold i; nia).
  assert (W2 : w_col i = t_tn T + n) by (unfold w_col; symmetry; apply (Z.mod_unique_pos _ _ (t_tm T + r)); unfold i; nia).
  split; [| auto]. unfold w_tile. rewrite W1, W2, H3, H4. rewrite H5 at 1. f_equal; symmetry; [apply (Z.div_unique_pos _ _ _ r) | apply (Z.div_unique_pos _ _ _ n)]; lia.
Qed.
End Tiles.

(* ------------------------------------------------------------------ *)
(** ** The launch, and what each block of it computes with             *)
(* ------------------------------------------------------------------ *)

(** What a caller must give: a grid of [gx * gy] blocks for the tiles times
    [gz] shares of K, a block of the kernel's threads, the shared memory it
    declares, A (M x K bytes), B (N x K bytes), C (M x N words) apart from
    both, and memory that holds bytes. *)
Record contract (S : shape) (L : launch) (gx gy gz : Z) (pb : buf -> Z) : Prop := {
  c_grid : l_grid L = (gx, gy, gz);
  c_gx : 0 < gx; c_gy : 0 < gy; c_gz : 0 < gz;
  c_tiles : gx * gy <= 4294967295;
  c_split : gz + sKT S < two32;
  c_block : l_block L = (Z.of_nat (sTh S), 1, 1);
  c_args : l_args L = [pb BA; pb BB; pb BC];
  c_at : 0 <= l_shared_at L; c_at16 : l_shared_at L mod 16 = 0;
  c_much : sSm S <= l_shared_bytes L; c_fits : l_shared_at L + l_shared_bytes L <= two32;
  c_low : forall b, 0 <= pb b;
  c_bytes : forall a v, l_mem L a = Some v -> 0 <= v < 256;
  c_A : forall i, 0 <= i < sM S * sK S -> exists v, l_mem L (pb BA + i) = Some v;
  c_B : forall i, 0 <= i < sN S * sK S -> exists v, l_mem L (pb BB + i) = Some v;
  c_C : forall i, 0 <= i < 4 * (sM S * sN S) -> exists v, l_mem L (pb BC + i) = Some v;
  c_endA : pb BA + sM S * sK S <= two64; c_endB : pb BB + sN S * sK S <= two64; c_endC : pb BC + 4 * (sM S * sN S) <= two64;
  c_A16 : pb BA mod 16 = 0; c_B16 : pb BB mod 16 = 0; c_C8 : pb BC mod 8 = 0;
  c_apartA : pb BA + sM S * sK S <= pb BC \/ pb BC + 4 * (sM S * sN S) <= pb BA;
  c_apartB : pb BB + sN S * sK S <= pb BC \/ pb BC + 4 * (sM S * sN S) <= pb BB
}.

Section Block.
Variables (S : shape) (L : launch) (gx gy gz : Z) (pb : buf -> Z).
Hypothesis HS : shape_facts S.
Hypothesis HC : contract S L gx gy gz pb.
Variable c : nat.
Hypothesis Hc : Z.of_nat c < gx * gy * gz.

Definition cx : Z := Z.of_nat c mod gx.
Definition cy : Z := (Z.of_nat c / gx) mod gy.
Definition cz : Z := Z.of_nat c / (gx * gy).
Definition nkd : Z := binz Div (binz Sub (binz Add (binz Sub (sKT S) cz) gz) 1) gz.
Definition nk : Z := if cz <? sKT S then nkd else 0.
Definition nct : Z := binz MulLo gx gy.
Definition bpid : Z := binz Add (binz MulLo cy gx) cx.

(** The variables, for this block at tile [T] and K tile [it]. *)
Definition bv (T it : Z) (v : var) : Z :=
  match v with
  | VGX => gx | VGY => gy | VCX => cx | VCY => cy | VCZ => cz | VNZ => gz | VNCT => nct | VPID => bpid | VSH => l_shared_at L
  | VNKD => nkd | VNK => nk | VKB => binz MulLo cz (sCK S) | VKS => binz MulLo gz (sCK S)
  | VT => T | VTNX => binz Add T nct | VGS => t_gs S T | VTM => t_tm S T | VTN => t_tn S T | VIT => it
  end.
Definition is_for (T it : Z) (E : env) : Prop := (forall v, ev E v = bv T it v) /\ pbuf E = pb /\ gm E = l_mem L.

Lemma gx_small : gx < two32 /\ gy < two32 /\ gz < two32.
Proof.
  pose proof (c_gx _ _ _ _ _ _ HC). pose proof (c_gy _ _ _ _ _ _ HC). pose proof (c_tiles _ _ _ _ _ _ HC). pose proof (c_split _ _ _ _ _ _ HC).
  destruct (tiles_pos S HS) as [_ [_ P]]. unfold two32 in *. repeat split; [| | lia].
  - apply Z.le_lt_trans with (gx * gy); [| lia]. rewrite <- (Z.mul_1_r gx) at 1. apply Z.mul_le_mono_nonneg_l; lia.
  - apply Z.le_lt_trans with (gx * gy); [| lia]. rewrite <- (Z.mul_1_l gy) at 1. apply Z.mul_le_mono_nonneg_r; lia.
Qed.
Lemma c_ranges : 0 <= cx < gx /\ 0 <= cy < gy /\ 0 <= cz < gz.
Proof.
  pose proof (c_gx _ _ _ _ _ _ HC) as X. pose proof (c_gy _ _ _ _ _ _ HC) as Y. pose proof (c_gz _ _ _ _ _ _ HC) as W.
  split; [apply Z.mod_pos_bound; exact X | split; [apply Z.mod_pos_bound; exact Y |]]. split; [apply Z.div_pos; [lia |]; apply Z.mul_pos_pos; assumption |].
  apply Z.div_lt_upper_bound; [apply Z.mul_pos_pos; assumption | exact Hc].
Qed.
Lemma nct_is : nct = gx * gy.
Proof.
  unfold nct, binz. cbn [bin_val]. apply u32_small. pose proof (c_gx _ _ _ _ _ _ HC). pose proof (c_gy _ _ _ _ _ _ HC). pose proof (c_tiles _ _ _ _ _ _ HC). unfold two32. split; [apply Z.mul_nonneg_nonneg; lia | lia].
Qed.
Lemma bpid_is : bpid = Z.of_nat c mod (gx * gy) /\ 0 <= bpid < nct.
Proof.
  destruct c_ranges as [R1 [R2 _]]. destruct gx_small as [G1 [G2 _]]. pose proof (c_tiles _ _ _ _ _ _ HC) as Ct. pose proof (c_gx _ _ _ _ _ _ HC) as X. pose proof (c_gy _ _ _ _ _ _ HC) as Y.
  assert (B : cy * gx <= (gy - 1) * gx) by (apply Z.mul_le_mono_nonneg_r; lia). assert (B0 : 0 <= cy * gx) by (apply Z.mul_nonneg_nonneg; lia).
  assert (Bb : (gy - 1) * gx = gx * gy - gx) by ring.
  assert (V : bpid = cy * gx + cx). { unfold bpid, binz. cbn [bin_val]. rewrite (u32_small (cy * gx)) by (unfold two32; lia). apply u32_small. unfold two32. lia. }
  rewrite nct_is, V. split; [| lia]. rewrite Z.rem_mul_r by lia. unfold cy, cx. ring.
Qed.

(** How many K tiles the block has, and that none starts past the last. *)
Lemma nk_is : 0 <= nk <= sKT S /\ forall J, 0 <= J -> (J < nk <-> J * gz + cz < sKT S).
Proof.
  destruct c_ranges as [_ [_ R]]. destruct gx_small as [_ [_ G]]. pose proof (c_split _ _ _ _ _ _ HC) as Cs. destruct (tiles_pos S HS) as [_ [_ P]]. pose proof (c_gz _ _ _ _ _ _ HC) as W.
  unfold nk. destruct (Z.ltb_spec cz (sKT S)) as [Hz | Hz].
  - assert (V : nkd = (sKT S - cz + gz - 1) / gz).
    { unfold nkd, binz. cbn [bin_val]. rewrite (u32_small (sKT S - cz)) by lia. rewrite (u32_small (sKT S - cz + gz)) by lia. rewrite (u32_small (sKT S - cz + gz - 1)) by lia.
      destruct (Z.eqb_spec gz 0); [lia | reflexivity]. }
    rewrite V. pose proof (Z.div_mod (sKT S - cz + gz - 1) gz ltac:(lia)) as D. pose proof (Z.mod_pos_bound (sKT S - cz + gz - 1) gz W) as M.
    assert (N0 : 0 <= (sKT S - cz + gz - 1) / gz) by (apply Z.div_pos; lia). set (n := (sKT S - cz + gz - 1) / gz) in *. set (rr := (sKT S - cz + gz - 1) mod gz) in *. clearbody n rr.
    split; [nia |]. intros J HJ. split; intros H; nia.
  - split; [lia |]. intros J HJ. split; intros H; [lia |]. assert (0 <= J * gz) by (apply Z.mul_nonneg_nonneg; lia). lia.
Qed.

Lemma koff_for : forall T it E J, is_for T it E -> koff E J = u32 ((J * gz + cz) * sCK S).
Proof.
  intros T it E J [H _]. unfold koff. rewrite !H. cbn [bv]. unfold binz. cbn [bin_val]. rewrite u32_add_r, <- u32_add_l, (Z.mul_comm J), u32_mul_l, u32_add_l. f_equal. ring.
Qed.
Lemma koff_at : forall T it E J, is_for T it E -> 0 <= J < nk -> koff E J = (J * gz + cz) * sCK S /\ (J * gz + cz) * sCK S + sCK S <= sKT S * sCK S.
Proof.
  intros T it E J H HJ. rewrite (koff_for _ _ _ _ H). destruct nk_is as [_ N]. pose proof (proj1 (N J (proj1 HJ)) (proj2 HJ)) as HJ'.
  destruct c_ranges as [_ [_ R]]. pose proof (c_gz _ _ _ _ _ _ HC) as W. pose proof (p_CK _ HS) as Cp. pose proof (b_CK _ HS) as Bk.
  assert (0 <= J * gz) by (apply Z.mul_nonneg_nonneg; lia).
  assert (A : (J * gz + cz) * sCK S <= (sKT S - 1) * sCK S) by (apply Z.mul_le_mono_nonneg_r; lia).
  assert (B : (sKT S - 1) * sCK S = sKT S * sCK S - sCK S) by ring. assert (0 <= (J * gz + cz) * sCK S) by (apply Z.mul_nonneg_nonneg; lia).
  split; [apply u32_small |]; lia.
Qed.

Lemma bv_range : forall T it v, 0 <= T < two32 -> 0 <= it < two32 -> 0 <= bv T it v < two32.
Proof.
  intros T it v HT Hi. destruct c_ranges as [R1 [R2 R3]]. destruct gx_small as [G1 [G2 G3]]. destruct (small_consts S HS) as [_ [_ [_ [_ [_ [_ [K1 K2]]]]]]].
  destruct (t_range_all S HS T HT) as [T1 [T2 T3]]. pose proof (c_at _ _ _ _ _ _ HC). pose proof (c_much _ _ _ _ _ _ HC). pose proof (c_fits _ _ _ _ _ _ HC). pose proof (p_Sm _ HS).
  destruct nk_is as [N _]. pose proof (b_KT _ HS). assert (N0 : 0 <= nct < two32) by (unfold nct; apply binz_range; [exact Logic.I | lia | lia]).
  pose proof (c_gx _ _ _ _ _ _ HC). pose proof (c_gy _ _ _ _ _ _ HC). pose proof (c_gz _ _ _ _ _ _ HC).
  assert (N1 : 0 <= nkd < two32).
  { unfold nkd. apply binz_range; [exact Logic.I | | lia]. apply binz_range; [exact Logic.I | | split; [lia | reflexivity]]. apply binz_range; [exact Logic.I | | lia]. apply binz_range; [exact Logic.I | lia | lia]. }
  destruct bpid_is as [_ Bp].
  destruct v; cbn [bv]; try lia; try assumption; (apply binz_range; [exact Logic.I | lia | lia]).
Qed.

Lemma evx_for : forall T it E e v, is_for T it E -> In (e, v) (table S) -> evx E e = ev E v.
Proof.
  intros T it E e v [H _] I. unfold table in I. apply in_app_or in I. destruct I as [I | I].
  - cbn [In] in I. repeat (destruct I as [I | I]; [injection I as <- <-; cbn [evx]; rewrite !H; reflexivity |]). destruct I.
  - destruct (sTM S =? 1) eqn:E1; [| destruct (sTN S =? 1) eqn:E2]; cbn [In] in I;
      repeat (destruct I as [I | I]; [injection I as <- <-; cbn [evx]; rewrite !H; cbn [bv]; unfold t_tm, t_tn, t_gs; rewrite ?E1, ?E2; reflexivity |]); destruct I.
Qed.

Lemma envok_for : forall T it E m, is_for T it E -> 0 <= T < two32 -> 0 <= it <= nk ->
  (m_it0 m = true -> it = 0) -> (m_first m = true -> T = bpid) ->
  is_true_for (m_k m) (fun b => (it <? nk) = b) -> is_true_for (m_nk0 m) (fun b => (nk =? 0) = b) -> is_true_for (m_nz1 m) (fun b => (gz =? 1) = b) ->
  is_true_for (m_tile m) (fun b => (T <? sTM S * sTN S) = b) -> is_true_for (m_wrap m) (fun b => (binz Add T nct <? T) = b) ->
  envok S E m.
Proof.
  intros T it E m H HT Hi M1 M2 M3 M4 M5 M6 M7. pose proof H as [Hv [Hp Hg]]. destruct nk_is as [N0 N1]. pose proof (b_KT _ HS) as Bk.
  constructor; try (rewrite ?Hv; assumption).
  - intros v. rewrite Hv. apply bv_range; [exact HT | lia].
  - intros e v. exact (evx_for T it E e v H).
  - rewrite Hv. exact (c_gz _ _ _ _ _ _ HC).
  - rewrite !Hv. reflexivity.
  - rewrite Hv. exact (proj2 N0).
  - rewrite !Hv. exact (proj2 Hi).
  - rewrite !Hv. exact (c_tiles _ _ _ _ _ _ HC).
  - rewrite Hv. cbn [bv]. intros Lt. destruct (tile_of_id S HS T (conj (proj1 HT) Lt)) as [tr [tc [R1 [R2 [R3 [R4 [_ R5]]]]]]].
    pose proof (p_CM _ HS) as Mp. pose proof (p_CN _ HS) as Np. constructor; rewrite Hv; cbn [bv]; rewrite ?R3, ?R4.
    + apply Z.mul_nonneg_nonneg; lia.
    + apply Z.mul_nonneg_nonneg; lia.
    + replace (tr * sCM S + sCM S) with ((tr + 1) * sCM S) by ring. apply Z.mul_le_mono_nonneg_r; lia.
    + replace (tc * sCN S + sCN S) with ((tc + 1) * sCN S) by ring. apply Z.mul_le_mono_nonneg_r; lia.
    + apply Z.mod_mul. lia.
    + apply Z.mod_mul. lia.
    + exact R5.
  - intros J. rewrite Hv. cbn [bv]. intros HJ. destruct (koff_at T it E J H HJ) as [K1 K2]. lia.
  - intros J. rewrite (koff_for _ _ _ _ H). unfold u32. pose proof (d_CK _ HS) as D. apply Z.mod_divide in D; [| lia]. destruct D as [q D]. rewrite D.
    change two32 with (32 * 134217728). rewrite Z.rem_mul_r by lia. rewrite (Z.mul_comm 32), Z.mod_add by lia. rewrite Z.mod_mod by lia. rewrite Z.mul_assoc. apply Z.mod_mul. lia.
Qed.

Lemma launch_facts_for : forall T it E, is_for T it E -> launch_facts S L c E.
Proof.
  intros T it E [Hv [Hp Hg]]. pose proof (p_M _ HS) as Mp. pose proof (p_N _ HS) as Np. pose proof (p_K _ HS) as Kp.
  assert (MK : 0 < sM S * sK S) by (apply Z.mul_pos_pos; assumption). assert (NK : 0 < sN S * sK S) by (apply Z.mul_pos_pos; assumption).
  assert (MN : 0 < sM S * sN S) by (apply Z.mul_pos_pos; assumption).
  constructor; rewrite ?Hp, ?Hg, ?Hv; cbn [bv].
  - reflexivity.
  - exact (c_bytes _ _ _ _ _ _ HC).
  - exact (c_args _ _ _ _ _ _ HC).
  - intros b. pose proof (c_low _ _ _ _ _ _ HC b). pose proof (c_endA _ _ _ _ _ _ HC). pose proof (c_endB _ _ _ _ _ _ HC). pose proof (c_endC _ _ _ _ _ _ HC). destruct b; lia.
  - intros t s Ht. destruct c_ranges as [R1 [R2 R3]]. destruct gx_small as [G1 [G2 G3]]. pose proof (b_Th _ HS) as Bt.
    pose proof (c_gx _ _ _ _ _ _ HC). pose proof (c_gy _ _ _ _ _ _ HC). pose proof (c_gz _ _ _ _ _ _ HC).
    unfold sreg_val. rewrite (c_grid _ _ _ _ _ _ HC), (c_block _ _ _ _ _ _ HC). unfold x_of, y_of, z_of. cbn [fst snd].
    destruct s; cbn [ssreg ev32]; rewrite ?Hv; cbn [bv]; rewrite ?Z.add_0_r; try reflexivity; try (apply u32_small; lia).
    rewrite Z.mod_small by lia. apply u32_small. lia.
  - reflexivity.
  - exact (c_at16 _ _ _ _ _ _ HC).
  - exact (c_much _ _ _ _ _ _ HC).
  - pose proof (c_much _ _ _ _ _ _ HC). pose proof (c_fits _ _ _ _ _ _ HC). lia.
  - intros b a Hin. unfold in_buf in Hin. rewrite Hp in Hin. destruct b; cbn [buf_of lim_of] in Hin.
    + destruct (c_B _ _ _ _ _ _ HC (a - pb BB) ltac:(lia)) as [v Hv0]. replace (pb BB + (a - pb BB)) with a in Hv0 by ring. exists v. split; [exact Hv0 | exact (c_bytes _ _ _ _ _ _ HC _ _ Hv0)].
    + destruct (c_A _ _ _ _ _ _ HC (a - pb BA) ltac:(lia)) as [v Hv0]. replace (pb BA + (a - pb BA)) with a in Hv0 by ring. exists v. split; [exact Hv0 | exact (c_bytes _ _ _ _ _ _ HC _ _ Hv0)].
  - intros [|]; [exact (c_endB _ _ _ _ _ _ HC) | exact (c_endA _ _ _ _ _ _ HC)].
  - intros [|]; [exact (c_B16 _ _ _ _ _ _ HC) | exact (c_A16 _ _ _ _ _ _ HC)].
  - intros a Hin. unfold in_c in Hin. rewrite Hp in Hin. destruct (c_C _ _ _ _ _ _ HC (a - pb BC) ltac:(lia)) as [v Hv0]. replace (pb BC + (a - pb BC)) with a in Hv0 by ring.
    exists v. split; [exact Hv0 | exact (c_bytes _ _ _ _ _ _ HC _ _ Hv0)].
  - exact (c_endC _ _ _ _ _ _ HC).
  - exact (c_C8 _ _ _ _ _ _ HC).
  - intros b a Hin Hc0. unfold in_buf in Hin. unfold in_c in Hc0. rewrite Hp in *. pose proof (c_apartA _ _ _ _ _ _ HC). pose proof (c_apartB _ _ _ _ _ _ HC). destruct b; cbn [buf_of lim_of] in Hin; lia.
Qed.
End Block.

Lemma nct_range : forall gx gy, 0 < gx < two32 -> 0 < gy < two32 -> 0 <= nct gx gy < two32.
Proof. intros gx gy X Y. unfold nct. apply binz_range; [exact Logic.I | lia | lia]. Qed.

(* ------------------------------------------------------------------ *)
(** ** What the check found                                            *)
(* ------------------------------------------------------------------ *)

Definition dead (b : sblock) : bool := forallb (fun t => negb (slive t)) (sts b).

Record found (k : kernel) (S : shape) (rounds fuel tl h : nat) (st inv0 : sblock) : Prop := {
  f_wf : wf_kernel k = true;
  f_start : exists s1, brun k S rounds fuel m_start tl (s_start k S) = Some (s1, []) /\ sle (mk_mode false true None None None None None) s1 st = true;
  f_none : exists b, piece k S rounds fuel m_no_tile tl st = Some (b, []) /\ dead b = true;
  f_enter : exists s2, piece k S rounds fuel m_enter h st = Some (s2, []) /\ sle m_enter s2 inv0 = true;
  f_loop : loop_ok k S rounds fuel tl h (sSt S) st inv0 inv0 = true
}.

Lemma none_written_ok : forall x b, ob x none_written = Some b -> x = Some (b, []).
Proof. intros [[b' [| e l]] |] b H; cbn in H; try discriminate H. injection H as <-. reflexivity. Qed.

Lemma check_found : forall k S rounds fuel tl h, check k S rounds fuel tl h = true -> shape_ok k S = true /\ exists st inv0, found k S rounds fuel tl h st inv0.
Proof.
  intros k S rounds fuel tl h H. unfold check in H. rewrite !andb_true_iff in H. destruct H as [[H1 H2] H3]. split; [exact H1 |].
  destruct (ob (brun k S rounds fuel m_start tl (s_start k S)) none_written) as [s1 |] eqn:R1; [| discriminate H3]. apply none_written_ok in R1.
  destruct (tile_state k S rounds fuel tl) as [st |]; [| discriminate H3].
  rewrite !andb_true_iff in H3. destruct H3 as [[H3 H4] H5].
  destruct (ob (piece k S rounds fuel m_no_tile tl st) none_written) as [b |] eqn:R2; [| discriminate H4]. apply none_written_ok in R2.
  destruct (ob (piece k S rounds fuel m_enter h st) none_written) as [s2 |] eqn:R3; [| discriminate H5]. apply none_written_ok in R3.
  destruct (loop_state k S rounds fuel h st) as [inv0 |]; [| discriminate H5]. rewrite andb_true_iff in H5. destruct H5 as [H5 H6].
  exists st, inv0. constructor; eauto.
Qed.

(* ------------------------------------------------------------------ *)
(** ** Sums                                                            *)
(* ------------------------------------------------------------------ *)

Fixpoint sumz (f : Z -> Z) (n : nat) : Z := match n with O => 0 | Datatypes.S n' => sumz f n' + f (Z.of_nat n') end.
Lemma sumz_ext : forall f g n, (forall i, 0 <= i < Z.of_nat n -> f i = g i) -> sumz f n = sumz g n.
Proof. intros f g n. induction n as [| n IH]; intros H; [reflexivity |]. cbn [sumz]. rewrite IH, H by (intros; try apply H; lia). reflexivity. Qed.
Lemma sumz_app : forall f a b, sumz f (a + b) = sumz f a + sumz (fun i => f (Z.of_nat a + i)) b.
Proof.
  intros f a b. induction b as [| b IH]; [rewrite Nat.add_0_r; cbn; ring |]. rewrite Nat.add_succ_r. cbn [sumz]. rewrite IH, Nat2Z.inj_add. ring.
Qed.
Lemma sumz_mul : forall f a b, sumz f (a * b) = sumz (fun i => sumz (fun j => f (i * Z.of_nat b + j)) b) a.
Proof.
  intros f a b. induction a as [| a IH]; [reflexivity |]. rewrite Nat.mul_succ_l, sumz_app, IH. cbn [sumz]. f_equal. apply sumz_ext. intros i _. rewrite Nat2Z.inj_mul. reflexivity.
Qed.
Lemma dot_sum : forall (f g : nat -> Z) n, dot (map f (seq 0 n)) (map g (seq 0 n)) = sumz (fun i => f (Z.to_nat i) * g (Z.to_nat i)) n.
Proof.
  intros f g n. assert (G : forall n a, dot (map f (seq a n)) (map g (seq a n)) = sumz (fun i => f (a + Z.to_nat i)%nat * g (a + Z.to_nat i)%nat) n).
  { clear n. induction n as [| n IH]; intros a; [reflexivity |]. replace (Datatypes.S n) with (1 + n)%nat at 3 by lia. rewrite sumz_app. cbn [seq map dot]. rewrite IH.
    cbn [sumz]. rewrite Nat.add_0_r. replace (0 + f a * g a) with (f a * g a) by ring. f_equal. apply sumz_ext. intros i Hi.
    replace (a + Z.to_nat (Z.of_nat 1 + i))%nat with (Datatypes.S a + Z.to_nat i)%nat by lia. reflexivity. }
  rewrite G. reflexivity.
Qed.

Section Block.
Variables (k : kernel) (S : shape) (rounds fuel tl h : nat) (st inv0 : sblock).
Hypothesis HF : found k S rounds fuel tl h st inv0.
Variables (L : launch) (gx gy gz : Z) (pb : buf -> Z).
Hypothesis HS : shape_facts S.
Hypothesis HC : contract S L gx gy gz pb.
Variable c : nat.
Hypothesis Hc : Z.of_nat c < gx * gy * gz.

Notation is_for := (is_for S L gx gy gz pb c).
Notation nk := (nk S gx gy gz c).
Notation nct := (nct gx gy).
Notation bpid := (bpid gx gy c).
Notation cz := (cz gx gy c).

(* ------------------------------------------------------------------ *)
(** ** The value a block adds to, or stores in, a word                 *)
(* ------------------------------------------------------------------ *)

Definition mbyte (a : Z) : Z := match l_mem L a with Some v => v | None => 0 end.
(** A[r][x] * B[n][x], 0 past the last column. *)
Definition term (r n x : Z) : Z :=
  if x <? sK S then sbyte (mbyte (pb BA + r * sK S + x)) * sbyte (mbyte (pb BB + n * sK S + x)) else 0.
(** The K tiles of this block. *)
Definition bsum (r n : Z) : Z := sumz (fun J => sumz (fun x => term r n ((J * gz + cz) * sCK S + x)) (Z.to_nat (sCK S))) (Z.to_nat nk).

Lemma acc_is : forall T E r n, is_for T nk E -> 0 <= T < two32 -> act_out S E r n = true -> acc S E r n 0 = u32 (bsum (t_tm S T + r) (t_tn S T + n)).
Proof.
  intros T E r n H HT A. pose proof H as [Hv [Hp Hg]]. unfold act_out in A. rewrite andb_true_iff in A. destruct A as [A1 A2]. rewrite Hv in A1, A2. cbn [bv] in A1, A2.
  destruct (nk_is S L gx gy gz pb HS HC c Hc) as [N0 _]. pose proof (p_CK _ HS) as Cp. pose proof (d_CK _ HS) as Cd.
  unfold acc. change (Z.to_nat 0) with 0%nat. cbn [part]. rewrite Z.add_0_r. f_equal. rewrite Hv. cbn [bv].
  assert (P : forall J, 0 <= J < nk -> part S E r n J (Z.to_nat (sCK S / 32)) = sumz (fun x => term (t_tm S T + r) (t_tn S T + n) ((J * gz + cz) * sCK S + x)) (Z.to_nat (sCK S))).
  { intros J HJ. destruct (koff_at S L gx gy gz pb HS HC c Hc T nk E J H HJ) as [K1 _].
    apply Z.mod_divide in Cd; [| lia]. destruct Cd as [q Cq]. assert (Q : sCK S / 32 = q) by (rewrite Cq; apply Z.div_mul; lia). rewrite Q.
    assert (Q0 : 0 < q) by lia. replace (Z.to_nat (sCK S)) with (Z.to_nat q * 32)%nat by lia. rewrite sumz_mul.
    assert (Pt : forall m, part S E r n J m = sumz (dotk S E r n J) m) by (intros m; induction m as [| m IH]; [reflexivity | cbn [part sumz]; rewrite IH; reflexivity]).
    rewrite Pt. apply sumz_ext. intros i Hi. unfold dotk. rewrite dot_sum. apply sumz_ext. intros x Hx. rewrite Z2Nat.id by lia.
    unfold fb, active. rewrite Hp. unfold gbyte, t_of, lim_of, buf_of. rewrite Hg, !Hv. cbn [bv]. rewrite A1, A2, K1.
    destruct (Z.ltb_spec J nk); [| lia]. cbn [andb]. unfold term, mbyte. change (Z.of_nat 32) with 32.
    replace ((J * gz + cz) * sCK S + (32 * i + x)) with ((J * gz + cz) * sCK S + (i * 32 + x)) by ring.
    destruct ((J * gz + cz) * sCK S + (i * 32 + x) <? sK S); [| reflexivity].
    f_equal; f_equal; (match goal with |- match l_mem L ?a with _ => _ end = match l_mem L ?b with _ => _ end => replace a with b by ring; reflexivity end). }
  assert (T0 : forall i, (i <= Z.to_nat nk)%nat -> total S E r n i = sumz (fun J => sumz (fun x => term (t_tm S T + r) (t_tn S T + n) ((J * gz + cz) * sCK S + x)) (Z.to_nat (sCK S))) i).
  { induction i as [| i IH]; intros Hi; [reflexivity |]. cbn [total sumz]. rewrite IH by lia. rewrite P by lia. reflexivity. }
  apply T0. lia.
Qed.

(* ------------------------------------------------------------------ *)
(** ** The loop over the block's K tiles                               *)
(* ------------------------------------------------------------------ *)

Lemma exists_len : List.length (sts st) = sTh S /\ List.length (sts inv0) = sTh S.
Proof.
  destruct HF as [_ [s1 [R1 L1]] _ [s2 [R2 L2]] _].
  assert (A : List.length (sts st) = sTh S).
  { rewrite <- (sle_len _ _ _ L1). pose proof HC as HC0.
    assert (I0 : is_for bpid 0 (mk_env (bv S L gx gy gz c bpid 0) pb (l_mem L) 0)) by (split; [reflexivity | auto]).
    destruct (bpid_is S L gx gy gz pb HS HC c Hc) as [_ Bp]. pose proof (nct_is S L gx gy gz pb HC c) as Nc. pose proof (c_tiles _ _ _ _ _ _ HC) as Ct.
    destruct (nk_is S L gx gy gz pb HS HC c Hc) as [N0 _].
    refine (proj1 (brun_ok k S _ m_start L c HS (envok_for S L gx gy gz pb HS HC c Hc bpid 0 _ m_start I0 _ _ _ _ _ _ _ _ _) (launch_facts_for S L gx gy gz pb HS HC c Hc bpid 0 _ I0) fuel tl rounds _ _ _ R1 _));
      try exact Logic.I; try discriminate; try lia; [unfold two32; lia | cbn [s_start sts]; apply repeat_length]. }
  split; [exact A |]. rewrite <- (sle_len _ _ _ L2).
  assert (I0 : is_for 0 0 (mk_env (bv S L gx gy gz c 0 0) pb (l_mem L) 0)) by (split; [reflexivity | auto]).
  destruct (nk_is S L gx gy gz pb HS HC c Hc) as [N0 _]. destruct (tiles_pos S HS) as [P1 [P2 _]].
  refine (proj1 (piece_ok k S _ m_enter L c HS (envok_for S L gx gy gz pb HS HC c Hc 0 0 _ m_enter I0 _ _ _ _ _ _ _ _ _) (launch_facts_for S L gx gy gz pb HS HC c Hc 0 0 _ I0) rounds fuel h _ _ _ R2 A));
    try exact Logic.I; try discriminate; try lia; [split; [lia | reflexivity] |]. cbn. apply Z.ltb_lt. apply Z.mul_pos_pos; assumption.
Qed.

Lemma loop_ok_2 : forall n b E cs u, loop_ok k S rounds fuel tl h n st inv0 b = true -> envok S E m_start -> List.length (sts b) = sTh S -> bl_ok S E b cs u ->
  exists n' b', loop_ok k S rounds fuel tl h (Datatypes.S n') st inv0 b' = true /\ List.length (sts b') = sTh S /\ bl_ok S E b' cs u.
Proof.
  intros [| n] b E cs u H HE Ln O.
  - cbn [loop_ok] in H. pose proof (p_St _ HS) as Sp. destruct (sSt S) as [| s] eqn:Q; [lia |]. exists s, inv0.
    split; [rewrite <- Q; exact (f_loop _ _ _ _ _ _ _ _ HF) | split; [exact (proj2 exists_len) | exact (sle_ok S E m_start HE _ _ _ _ H O)]].
  - exists n, b. auto.
Qed.

Lemma envok_start : forall T it E, is_for T it E -> 0 <= T < two32 -> 0 <= it <= nk -> envok S E m_start.
Proof. intros T it E H HT Hi. apply (envok_for S L gx gy gz pb HS HC c Hc T it E m_start H HT Hi); try exact Logic.I; discriminate. Qed.

Lemma kloop : forall T, 0 <= T < sTM S * sTN S -> forall j i, 0 <= i -> i + Z.of_nat j = nk -> forall n b E cs u,
  is_for T i E -> loop_ok k S rounds fuel tl h n st inv0 b = true -> List.length (sts b) = sTh S -> bl_ok S E b cs u ->
  exists b' E' u', is_for T nk E' /\ exits_ok k S rounds fuel tl st b' = true /\ List.length (sts b') = sTh S /\ goes k L c u u' /\ bl_ok S E' b' cs u'.
Proof.
  intros T HT. assert (HT' : 0 <= T < two32) by (pose proof (b_tiles _ HS); lia).
  induction j as [| j IH]; intros i Hi Hj n b E cs u HI H Ln O.
  - assert (Q : i = nk) by lia. subst i. destruct (loop_ok_2 n b E cs u H (envok_start T nk E HI HT' ltac:(lia)) Ln O) as [n' [b' [H' [Ln' O']]]].
    cbn [loop_ok] in H'. rewrite andb_true_iff in H'. exists b', E, u. split; [exact HI | split; [exact (proj1 H') | split; [exact Ln' | split; [apply goes_refl | exact O']]]].
  - destruct (loop_ok_2 n b E cs u H (envok_start T i E HI HT' ltac:(lia)) Ln O) as [n' [b' [H' [Ln' O']]]].
    cbn [loop_ok] in H'. rewrite andb_true_iff in H'. destruct H' as [_ H'].
    destruct (ob (piece k S rounds fuel (m_body false) h b') none_written) as [b1 |] eqn:R; [| discriminate H']. apply none_written_ok in R.
    destruct (kshift S (commits_of b1 - commits_of b') b1) as [b2 |] eqn:Sh; [| discriminate H'].
    assert (HE : envok S E (m_body false)).
    { apply (envok_for S L gx gy gz pb HS HC c Hc T i E (m_body false) HI HT' ltac:(lia)); cbn; try exact Logic.I; try discriminate; apply Z.ltb_lt; lia. }
    destruct (piece_ok k S E (m_body false) L c HS HE (launch_facts_for S L gx gy gz pb HS HC c Hc T i E HI) rounds fuel h b' b1 [] R Ln') as [Ln1 [_ G]].
    destruct (G u cs cs O' eq_refl) as [u1 [G1 O1]]. pose proof HI as [Hv [Hp Hg]].
    assert (It : 0 <= ev E VIT) by (rewrite Hv; exact Hi). pose proof (kshift_ok S E _ It b1 b2 cs u1 Sh O1) as O2.
    assert (I2 : is_for T (i + 1) (k_next E (commits_of b1 - commits_of b'))).
    { split; [| split; [exact Hp | exact Hg]]. intros v. destruct v; cbn [k_next ev]; rewrite Hv; reflexivity. }
    assert (Ln2 : List.length (sts b2) = sTh S) by (rewrite (kshift_len _ _ _ _ Sh); exact Ln1).
    destruct (IH (i + 1) ltac:(lia) ltac:(lia) n' b2 _ cs u1 I2 H' Ln2 O2) as [b3 [E3 [u3 [I3 [X3 [L3 [G3 O3]]]]]]].
    exists b3, E3, u3. split; [exact I3 | split; [exact X3 | split; [exact L3 | split; [eapply goes_trans; [exact G1 | exact G3] | exact O3]]]].
Qed.

(* ------------------------------------------------------------------ *)
(** ** The loop over the block's tiles                                 *)
(* ------------------------------------------------------------------ *)

(** What word [i] of C holds at the launch, and what a block leaves in it. *)
Definition was_at (i : Z) : Z := of_bytes (map (fun j => mbyte (pb BC + 4 * i + Z.of_nat j)) (seq 0 4)).
Definition b_wrote (i v : Z) (w w' : cword) : Prop :=
  if gz =? 1 then exists who, w' = Stored who v else w' = Added (u32 (match w with Added z => z | _ => was_at i end + v)).
Definition b_may (w : cword) : Prop := if gz =? 1 then w = Fresh else match w with Stored _ _ => False | _ => True end.
Definition b_val (i : Z) : Z := u32 (bsum (w_row S i) (w_col S i)).
Definition g_ok (cs : Z -> cword) (gl : tree gcell) : Prop := gl_ok S (mk_env (fun _ => 0) pb (l_mem L) 0) cs gl.
Lemma g_of : forall T it E cs gl, is_for T it E -> (gl_ok S E cs gl <-> g_ok cs gl).
Proof.
  intros T it E cs gl [_ [Hp _]]. unfold g_ok. split; intros [G1 G2 G3]; constructor; auto; unfold clean, cs_ok, in_c in *; cbn [pbuf] in *; rewrite ?Hp in *; assumption.
Qed.

Definition all_dead (u : bst) : Prop := Forall (fun t => live t = false) (b_ts u).
Lemma dead_ok : forall E b cs u, dead b = true -> bl_ok S E b cs u -> all_dead u.
Proof.
  intros E b cs u D [O _ _]. unfold dead in D. unfold all_dead. revert D. induction O as [| a t l l' Ha _ IH]; intros D; [constructor |].
  cbn [forallb] in D. rewrite andb_true_iff, negb_true_iff in D. destruct D as [D1 D2]. constructor; [rewrite (h_live _ _ _ _ Ha); exact D1 | exact (IH D2)].
Qed.

Lemma exits_pick : forall b, exits_ok k S rounds fuel tl st b = true -> forall nk0 nz1 wrap, exit_ok k S rounds fuel tl st b nk0 nz1 wrap = true.
Proof. intros b H nk0 nz1 wrap. unfold exits_ok in H. rewrite !andb_true_iff in H. destruct nk0, nz1, wrap; tauto. Qed.

(** One tile: from the top of the tile loop back to it, or to the end. *)
Lemma one_tile : forall T E cs u, 0 <= T < sTM S * sTN S -> is_for T 0 E -> bl_ok S E st cs u ->
  (forall i, 0 <= i < sM S * sN S -> w_tile S i = T -> b_may (cs i)) ->
  exists cs' u', goes k L c u u'
    /\ (forall i, 0 <= i < sM S * sN S -> if (w_tile S i =? T) && negb (nk =? 0) then b_wrote i (b_val i) (cs i) (cs' i) else cs' i = cs i)
    /\ if binz Add T nct <? T then all_dead u' /\ g_ok cs' (b_gl u') else exists E', is_for (binz Add T nct) 0 E' /\ bl_ok S E' st cs' u'.
Proof.
  intros T E cs u HT HI O M. assert (HT' : 0 <= T < two32) by (pose proof (b_tiles _ HS); lia).
  destruct (nk_is S L gx gy gz pb HS HC c Hc) as [N0 _]. destruct exists_len as [Ls Li].
  destruct (f_enter _ _ _ _ _ _ _ _ HF) as [s2 [R2 L2]].
  assert (HE : envok S E m_enter).
  { apply (envok_for S L gx gy gz pb HS HC c Hc T 0 E m_enter HI HT' ltac:(lia)); cbn; try exact Logic.I; try discriminate; try reflexivity. apply Z.ltb_lt. lia. }
  destruct (piece_ok k S E m_enter L c HS HE (launch_facts_for S L gx gy gz pb HS HC c Hc T 0 E HI) rounds fuel h st s2 [] R2 Ls) as [Ln2 [_ G]].
  destruct (G u cs cs O eq_refl) as [u1 [G1 O1]]. pose proof (sle_ok S E m_enter HE _ _ _ _ L2 O1) as O2.
  destruct (kloop T HT (Z.to_nat nk) 0 ltac:(lia) ltac:(lia) _ _ E cs u1 HI (f_loop _ _ _ _ _ _ _ _ HF) Li O2) as [b [E2 [u2 [I2 [X [Lb [G2 O3]]]]]]].
  pose proof (exits_pick b X (nk =? 0) (gz =? 1) (binz Add T nct <? T)) as Xp. unfold exit_ok in Xp.
  destruct (piece k S rounds fuel (m_exit (nk =? 0) (gz =? 1) (binz Add T nct <? T)) tl b) as [[b2 e] |] eqn:R; [| discriminate Xp].
  rewrite andb_true_iff in Xp. destruct Xp as [Xe Xw].
  assert (HE2 : envok S E2 (m_exit (nk =? 0) (gz =? 1) (binz Add T nct <? T))).
  { apply (envok_for S L gx gy gz pb HS HC c Hc T nk E2 _ I2 HT' ltac:(lia)); cbn; try discriminate; try reflexivity; [apply Z.ltb_irrefl | apply Z.ltb_lt; lia]. }
  destruct (piece_ok k S E2 _ L c HS HE2 (launch_facts_for S L gx gy gz pb HS HC c Hc T nk E2 I2) rounds fuel tl b b2 e R Lb) as [Lb2 [_ G3]].
  pose proof I2 as [Hv [Hp Hg]].
  assert (W : exists cs', appl S E2 c e cs = Some cs'
      /\ forall i, 0 <= i < sM S * sN S -> if (w_tile S i =? T) && negb (nk =? 0) then b_wrote i (b_val i) (cs i) (cs' i) else cs' i = cs i).
  { destruct (nk =? 0) eqn:Z0.
    - destruct e; [| discriminate Xe]. exists cs. split; [reflexivity |]. intros i _. rewrite andb_false_r. reflexivity.
    - pose proof (ev_tile _ _ _ HE2) as TF. rewrite Hv in TF. cbn [bv] in TF. specialize (TF (proj2 HT)).
      assert (Vm : ev E2 VTM = t_tm S T) by (rewrite Hv; reflexivity). assert (Vn : ev E2 VTN = t_tn S T) by (rewrite Hv; reflexivity). assert (Vz : ev E2 VNZ = gz) by (rewrite Hv; reflexivity).
      assert (Wn : forall r n, in_t S r n -> act_out S E2 r n = true -> let i := word_no S E2 r n in
          0 <= i < sM S * sN S /\ w_tile S i = T /\ w_row S i = t_tm S T + r /\ w_col S i = t_tn S T + n).
      { intros r n [Hr Hn] A. unfold act_out in A. rewrite andb_true_iff, !Z.ltb_lt, Vm, Vn in A. destruct A as [A1 A2].
        pose proof (tm_low _ _ TF) as B1. pose proof (tn_low _ _ TF) as B2. rewrite Vm in B1. rewrite Vn in B2. pose proof (p_N _ HS) as Np.
        unfold word_no. rewrite Vm, Vn. split; [| exact (w_tile_only S HS T r n HT Hr Hn A2)].
        assert ((t_tm S T + r) * sN S <= (sM S - 1) * sN S) by (apply Z.mul_le_mono_nonneg_r; lia). assert (0 <= (t_tm S T + r) * sN S) by (apply Z.mul_nonneg_nonneg; lia). lia. }
      destruct (a_tile_once S E2 c HS TF e cs Xe) as [cs' [A [W1 W2]]].
      { intros r n Ht A. destruct (Wn r n Ht A) as [I0 [I1 _]]. specialize (M _ I0 I1). unfold may. rewrite Vz. exact M. }
      exists cs'. split; [exact A |]. intros i Hi. rewrite andb_true_r. destruct (Z.eqb_spec (w_tile S i) T) as [Q | Q].
      + destruct (w_tile_ok S HS i Hi) as [Rr [Rc [_ [T1 T2]]]]. rewrite Q in T1, T2. pose proof (p_CM _ HS) as Mp. pose proof (p_CN _ HS) as Np0. pose proof (p_N _ HS) as Np.
        pose proof (Z.div_mod (w_row S i) (sCM S) ltac:(lia)) as D1. pose proof (Z.mod_pos_bound (w_row S i) (sCM S) Mp) as B1.
        pose proof (Z.div_mod (w_col S i) (sCN S) ltac:(lia)) as D2. pose proof (Z.mod_pos_bound (w_col S i) (sCN S) Np0) as B2.
        set (r := w_row S i mod sCM S) in *. set (n := w_col S i mod sCN S) in *.
        assert (E1 : t_tm S T + r = w_row S i) by (rewrite T1; lia). assert (E3 : t_tn S T + n = w_col S i) by (rewrite T2; lia).
        assert (Aq : act_out S E2 r n = true) by (unfold act_out; rewrite Vm, Vn, E1, E3, andb_true_iff, !Z.ltb_lt; lia).
        assert (Wi : word_no S E2 r n = i).
        { unfold word_no. rewrite Vm, Vn, E1, E3. unfold w_row, w_col. pose proof (Z.div_mod i (sN S) ltac:(lia)). lia. }
        pose proof (W1 r n (conj B1 B2) Aq) as W3. rewrite Wi, (acc_is T E2 r n I2 HT' Aq), E1, E3 in W3. unfold wrote in W3. rewrite Vz in W3. unfold b_wrote, b_val.
        destruct (gz =? 1); [exact W3 |]. rewrite W3. unfold was_at, c0, gbyte, mbyte. rewrite Hp, Hg. reflexivity.
      + apply W2. intros r n Ht Aq Q2. destruct (Wn r n Ht Aq) as [_ [I1 _]]. rewrite <- Q2 in I1. exact (Q I1). }
  destruct W as [cs' [A W]]. destruct (G3 u2 cs cs' O3 A) as [u3 [G4 O4]]. exists cs', u3.
  split; [eapply goes_trans; [exact G1 | eapply goes_trans; [exact G2 | exact G4]] | split; [exact W |]].
  destruct (binz Add T nct <? T).
  - split; [exact (dead_ok _ _ _ _ Xw O4) | exact (proj1 (g_of _ _ _ _ _ I2) (o_gl _ _ _ _ _ O4))].
  - destruct (tshift (commits_of b2 - commits_of st) b2) as [b3 |] eqn:Ts; [| discriminate Xw].
    set (E' := mk_env (bv S L gx gy gz c (binz Add T nct) 0) pb (l_mem L) (cb E2 + (commits_of b2 - commits_of st))).
    assert (I' : is_for (binz Add T nct) 0 E') by (split; [reflexivity | auto]). exists E'. split; [exact I' |].
    destruct (gx_small S L gx gy gz pb HS HC c) as [Q1 [Q2 _]]. pose proof (c_gx _ _ _ _ _ _ HC). pose proof (c_gy _ _ _ _ _ _ HC).
    assert (Tr : 0 <= binz Add T nct < two32) by (apply binz_range; [exact Logic.I | exact HT' | exact (nct_range gx gy ltac:(lia) ltac:(lia))]).
    apply (sle_ok S E' m_start (envok_start _ 0 E' I' Tr ltac:(lia)) _ _ _ _ Xw).
    apply (tshift_ok S E2 E' (commits_of b2 - commits_of st)) with (b := b2); [| | symmetry; exact Hp | reflexivity | exact Ts | exact O4].
    + intros v Fv. rewrite Hv. destruct v; try discriminate Fv; reflexivity.
    + rewrite Hv. reflexivity.
Qed.

Lemma tiles_loop : forall N T E cs u, (Z.to_nat (sTM S * sTN S - T) <= N)%nat -> 0 <= T < two32 -> T mod nct = bpid -> is_for T 0 E -> bl_ok S E st cs u ->
  (forall i, 0 <= i < sM S * sN S -> T <= w_tile S i -> w_tile S i mod nct = bpid -> b_may (cs i)) ->
  exists cs' u', goes k L c u u' /\ all_dead u' /\ g_ok cs' (b_gl u')
    /\ forall i, 0 <= i < sM S * sN S -> if (T <=? w_tile S i) && (w_tile S i mod nct =? bpid) && negb (nk =? 0) then b_wrote i (b_val i) (cs i) (cs' i) else cs' i = cs i.
Proof.
  destruct (nk_is S L gx gy gz pb HS HC c Hc) as [N0 _]. destruct (bpid_is S L gx gy gz pb HS HC c Hc) as [_ Bp]. pose proof (nct_is S L gx gy gz pb HC c) as Nc.
  assert (Np : 0 < nct) by lia. pose proof (c_tiles _ _ _ _ _ _ HC) as Ct. assert (Nb : nct < two32) by (unfold two32; lia). pose proof (b_tiles _ HS) as Bt.
  induction N as [| N IH]; intros T E cs u HN HT Tp HI O M.
  all: destruct (Z.lt_ge_cases T (sTM S * sTN S)) as [Lt | Ge].
  all: try lia.
  2: { destruct (one_tile T E cs u (conj (proj1 HT) Lt) HI O) as [cs1 [u1 [G1 [W1 E1]]]].
    { intros i Hi Q. apply M; [exact Hi | lia | rewrite Q; exact Tp]. }
    assert (Nx : binz Add T nct = u32 (T + nct)) by reflexivity. rewrite Nx in E1.
    assert (Apart : forall x, T < x -> x mod nct = bpid -> T + nct <= x).
    { intros x Hx Qx. pose proof (Z.div_mod x nct ltac:(lia)) as D1. pose proof (Z.div_mod T nct ltac:(lia)) as D2. rewrite Qx in D1. rewrite Tp in D2.
      assert (nct * (T / nct) < nct * (x / nct)) by lia. assert (T / nct < x / nct) by (apply (Z.mul_lt_mono_pos_l nct); [exact Np | lia]).
      assert (nct * (T / nct + 1) <= nct * (x / nct)) by (apply Z.mul_le_mono_nonneg_l; lia). lia. }
    destruct (Z.ltb_spec (u32 (T + nct)) T) as [Wr | Wr].
    - destruct E1 as [D1 G2]. exists cs1, u1. split; [exact G1 | split; [exact D1 | split; [exact G2 |]]]. intros i Hi. specialize (W1 i Hi).
      destruct (w_tile_ok S HS i Hi) as [_ [_ [Tw _]]].
      assert (Big : two32 <= T + nct). { destruct (Z.lt_ge_cases (T + nct) two32) as [Q | Q]; [rewrite u32_small in Wr by lia; lia | exact Q]. }
      destruct (Z.eqb_spec (w_tile S i) T) as [Q | Q].
      + rewrite Q, Z.leb_refl, Tp, Z.eqb_refl. exact W1.
      + replace ((T <=? w_tile S i) && (w_tile S i mod nct =? bpid)) with false; [exact W1 |]. symmetry. apply andb_false_iff.
        destruct (Z.leb_spec T (w_tile S i)) as [Q1 | Q1]; [right | left; reflexivity]. apply Z.eqb_neq. intros Q2. specialize (Apart (w_tile S i) ltac:(lia) Q2). lia.
    - assert (Sm : u32 (T + nct) = T + nct).
      { destruct (Z.lt_ge_cases (T + nct) two32) as [Q | Q]; [apply u32_small; lia |]. exfalso. unfold u32 in Wr. rewrite <- (Z.mod_unique_pos (T + nct) two32 1 (T + nct - two32)) in Wr by lia. lia. }
      rewrite Sm in *. destruct E1 as [E' [I' O']].
      assert (Tb : T + nct < two32) by (rewrite <- Sm; apply u32_bound).
      destruct (IH (T + nct) E' cs1 u1) as [cs2 [u2 [G2 [D2 [K2 W2]]]]]; [lia | lia | rewrite <- Tp; rewrite <- (Z.mul_1_l nct) at 1; apply Z.mod_add; lia | exact I' | exact O' | |].
      { intros i Hi Q1 Q2. specialize (W1 i Hi). destruct (Z.eqb_spec (w_tile S i) T) as [Q | Q]; [lia |]. cbn [andb] in W1. rewrite W1. apply M; [exact Hi | lia | exact Q2]. }
      exists cs2, u2. split; [eapply goes_trans; [exact G1 | exact G2] | split; [exact D2 | split; [exact K2 |]]]. intros i Hi. specialize (W1 i Hi). specialize (W2 i Hi).
      destruct (Z.eqb_spec (w_tile S i) T) as [Q | Q].
      + rewrite Q in W2 |- *. destruct (Z.leb_spec (T + nct) T); [lia |]. cbn [andb] in W2, W1. rewrite W2. rewrite Z.leb_refl, Tp, Z.eqb_refl. exact W1.
      + cbn [andb] in W1. rewrite W1 in W2. replace ((T <=? w_tile S i) && (w_tile S i mod nct =? bpid)) with ((T + nct <=? w_tile S i) && (w_tile S i mod nct =? bpid)); [exact W2 |].
        destruct (Z.eqb_spec (w_tile S i mod nct) bpid) as [Q2 | Q2]; [| rewrite !andb_false_r; reflexivity]. rewrite !andb_true_r.
        destruct (Z.leb_spec T (w_tile S i)), (Z.leb_spec (T + nct) (w_tile S i)); try reflexivity; [specialize (Apart (w_tile S i) ltac:(lia) Q2); lia | lia]. }
  all: destruct (f_none _ _ _ _ _ _ _ _ HF) as [b [R D]]; destruct exists_len as [Ls _].
  all: assert (HE : envok S E m_no_tile) by
    (apply (envok_for S L gx gy gz pb HS HC c Hc T 0 E m_no_tile HI HT ltac:(lia)); cbn; try exact Logic.I; try discriminate; apply Z.ltb_ge; lia).
  all: destruct (piece_ok k S E m_no_tile L c HS HE (launch_facts_for S L gx gy gz pb HS HC c Hc T 0 E HI) rounds fuel tl st b [] R Ls) as [_ [_ G]].
  all: destruct (G u cs cs O eq_refl) as [u' [G' O']]; exists cs, u'.
  all: split; [exact G' | split; [exact (dead_ok _ _ _ _ D O') | split; [exact (proj1 (g_of _ _ _ _ _ HI) (o_gl _ _ _ _ _ O')) |]]].
  all: intros i Hi; destruct (w_tile_ok S HS i Hi) as [_ [_ [Tw _]]]; destruct (Z.leb_spec T (w_tile S i)); [lia | reflexivity].
Qed.

(** Block [c] of the launch, from its start to its end. *)
Theorem a_block_does_its_part : forall gl cs, g_ok cs gl ->
  (forall i, 0 <= i < sM S * sN S -> w_tile S i mod nct = bpid -> b_may (cs i)) ->
  exists cs' u', goes k L c (mk_bst (repeat (new_thread k) (sTh S)) Leaf gl) u' /\ all_dead u' /\ g_ok cs' (b_gl u')
    /\ forall i, 0 <= i < sM S * sN S -> if (w_tile S i mod nct =? bpid) && negb (nk =? 0) then b_wrote i (b_val i) (cs i) (cs' i) else cs' i = cs i.
Proof.
  intros gl cs Hg M. destruct (nk_is S L gx gy gz pb HS HC c Hc) as [N0 _]. destruct (bpid_is S L gx gy gz pb HS HC c Hc) as [_ Bp]. pose proof (nct_is S L gx gy gz pb HC c) as Nc.
  pose proof (c_tiles _ _ _ _ _ _ HC) as Ct. assert (Pb : 0 <= bpid < two32) by (unfold two32; lia).
  set (E := mk_env (bv S L gx gy gz c bpid 0) pb (l_mem L) 0). assert (HI : is_for bpid 0 E) by (split; [reflexivity | auto]).
  assert (O0 : bl_ok S E (s_start k S) cs (mk_bst (repeat (new_thread k) (sTh S)) Leaf gl)).
  { assert (Rp : forall A B (f : A -> B) n, Forall2 (orel f) (repeat None n) (repeat None n)) by (intros A B f n; induction n; cbn; constructor; [exact Logic.I | assumption]).
    constructor; cbn [s_start sts ssh b_ts b_sh b_gl].
    - induction (sTh S); cbn [repeat]; constructor; [| assumption]. constructor; cbn; auto.
    - intros o _. unfold sat, at_sh. rewrite !tget_leaf. cbn. auto.
    - exact (proj2 (g_of _ _ _ _ _ HI) Hg). }
  destruct (f_start _ _ _ _ _ _ _ _ HF) as [s1 [R1 L1]]. pose proof (envok_start bpid 0 E HI Pb ltac:(lia)) as HE.
  destruct (brun_ok k S E m_start L c HS HE (launch_facts_for S L gx gy gz pb HS HC c Hc bpid 0 E HI) fuel tl rounds (s_start k S) s1 [] R1) as [_ [_ G]]; [cbn; apply repeat_length |].
  destruct (G _ cs cs O0 eq_refl) as [u1 [G1 O1]].
  assert (HE1 : envok S E (mk_mode false true None None None None None)).
  { apply (envok_for S L gx gy gz pb HS HC c Hc bpid 0 E _ HI Pb ltac:(lia)); cbn; try exact Logic.I; try discriminate; reflexivity. }
  pose proof (sle_ok S E _ HE1 _ _ _ _ L1 O1) as O2.
  destruct (tiles_loop _ bpid E cs u1 (Nat.le_refl _) Pb (Z.mod_small _ _ Bp) HI O2) as [cs' [u2 [G2 [D2 [K2 W2]]]]]; [intros i Hi _ Q; exact (M i Hi Q) |].
  exists cs', u2. split; [eapply goes_trans; [exact G1 | exact G2] | split; [exact D2 | split; [exact K2 |]]]. intros i Hi. specialize (W2 i Hi).
  destruct (Z.eqb_spec (w_tile S i mod nct) bpid) as [Q | Q]; [| rewrite andb_false_r in W2; exact W2].
  destruct (w_tile_ok S HS i Hi) as [_ [_ [Tw _]]]. assert (Le : bpid <= w_tile S i) by (rewrite <- Q; apply Z.mod_le; lia).
  apply Z.leb_le in Le. rewrite Le in W2. exact W2.
Qed.
End Block.

(* ------------------------------------------------------------------ *)
(** ** Sums in another order                                           *)
(* ------------------------------------------------------------------ *)

Lemma sumz_0 : forall n, sumz (fun _ => 0) n = 0.
Proof. induction n as [| n IH]; [reflexivity | cbn [sumz]; rewrite IH; reflexivity]. Qed.
Lemma sumz_plus : forall f g n, sumz (fun i => f i + g i) n = sumz f n + sumz g n.
Proof. intros f g n. induction n as [| n IH]; [reflexivity | cbn [sumz]; rewrite IH; ring]. Qed.
Lemma sumz_swap : forall f a b, sumz (fun i => sumz (fun j => f i j) b) a = sumz (fun j => sumz (fun i => f i j) a) b.
Proof.
  intros f a b. induction a as [| a IH]; cbn [sumz]; [symmetry; apply sumz_0 |]. rewrite IH, <- sumz_plus. reflexivity.
Qed.
Lemma sumz_tail : forall f a b, (forall i, Z.of_nat a <= i < Z.of_nat (a + b) -> f i = 0) -> sumz f (a + b) = sumz f a.
Proof.
  intros f a b H. rewrite sumz_app, (sumz_ext (fun i => f (Z.of_nat a + i)) (fun _ => 0) b), sumz_0; [ring |]. intros i Hi. apply H. lia.
Qed.
Lemma sumz_one : forall f p n, 0 <= p < Z.of_nat n -> sumz (fun q => if q =? p then f q else 0) n = f p.
Proof.
  intros f p n. induction n as [| n IH]; intros H; [lia |]. cbn [sumz]. destruct (Z.eqb_spec (Z.of_nat n) p) as [Q | Q].
  - rewrite (sumz_ext _ (fun _ => 0)), sumz_0; [rewrite Q; ring |]. intros i Hi. destruct (Z.eqb_spec i p); [lia | reflexivity].
  - rewrite IH by lia. ring.
Qed.

(* ------------------------------------------------------------------ *)
(** ** What the launch is to give                                      *)
(* ------------------------------------------------------------------ *)

(** Entry [i] of a buffer of signed bytes. *)
Definition entry (L : launch) (at_ i : Z) : Z := sbyte (mbyte L (at_ + i)).
(** The source's sum: over [k], A[r][k] times B[n][k]. *)
Definition product (S : shape) (L : launch) (pb : buf -> Z) (r n : Z) : Z :=
  sumz (fun x => entry L (pb BA) (r * sK S + x) * entry L (pb BB) (n * sK S + x)) (Z.to_nat (sK S)).
(** The 32-bit word at an address, if its four bytes are there. *)
Definition word_at (f : Z -> option Z) (a : Z) : option Z :=
  match f a, f (a + 1), f (a + 2), f (a + 3) with Some x, Some y, Some z, Some w => Some (of_bytes [x; y; z; w]) | _, _, _, _ => None end.
Definition held (L : launch) (a : Z) : Z := match word_at (l_mem L) a with Some v => v | None => 0 end.

Section Launch.
Variables (k : kernel) (S : shape) (rounds fuel tl h : nat) (st inv0 : sblock).
Hypothesis HF : found k S rounds fuel tl h st inv0.
Variables (L : launch) (gx gy gz : Z) (pb : buf -> Z).
Hypothesis HS : shape_facts S.
Hypothesis HC : contract S L gx gy gz pb.

Definition many : nat := Z.to_nat (gx * gy * gz).
Lemma grid_pos : 0 < gx * gy /\ 0 < gx * gy * gz.
Proof. pose proof (c_gx _ _ _ _ _ _ HC). pose proof (c_gy _ _ _ _ _ _ HC). pose proof (c_gz _ _ _ _ _ _ HC). assert (0 < gx * gy) by (apply Z.mul_pos_pos; assumption). split; [assumption | apply Z.mul_pos_pos; assumption]. Qed.
Lemma nct_v : nct gx gy = gx * gy. Proof. exact (nct_is S L gx gy gz pb HC 0%nat). Qed.
Lemma bpid_v : forall c, Z.of_nat c < gx * gy * gz -> bpid gx gy c = Z.of_nat c mod (gx * gy).
Proof. intros c Hc. exact (proj1 (bpid_is S L gx gy gz pb HS HC c Hc)). Qed.

(** The blocks' shares of one word. *)
Definition share (i : Z) (c : Z) : Z := bsum S L gx gy gz pb (Z.to_nat c) (w_row S i) (w_col S i).
Definition who_has (i : Z) : Z := w_tile S i mod (gx * gy).

Lemma who_range : forall i, 0 <= who_has i < gx * gy.
Proof. intros i. apply Z.mod_pos_bound. exact (proj1 grid_pos). Qed.

Lemma shares_by_z : forall i, sumz (fun c => if c mod (gx * gy) =? who_has i then share i c else 0) many = sumz (fun z => share i (z * (gx * gy) + who_has i)) (Z.to_nat gz).
Proof.
  intros i. destruct grid_pos as [P1 P2]. pose proof (c_gz _ _ _ _ _ _ HC) as P3. unfold many. replace (gx * gy * gz) with (gz * (gx * gy)) by ring. rewrite Z2Nat.inj_mul by lia. rewrite sumz_mul.
  apply sumz_ext. intros z Hz. rewrite Z2Nat.id by lia. rewrite (sumz_ext _ (fun q => if q =? who_has i then share i (z * (gx * gy) + q) else 0)).
  - apply (sumz_one (fun q => share i (z * (gx * gy) + q))). pose proof (who_range i). lia.
  - intros q Hq. rewrite Z.add_comm, Z.mod_add, Z.mod_small by lia. rewrite Z.add_comm. reflexivity.
Qed.

Lemma shares_are_the_product : forall i, sumz (fun z => share i (z * (gx * gy) + who_has i)) (Z.to_nat gz) = product S L pb (w_row S i) (w_col S i).
Proof.
  intros i. destruct grid_pos as [P1 P2]. pose proof (c_gz _ _ _ _ _ _ HC) as P3. destruct (tiles_pos S HS) as [_ [_ P4]]. pose proof (p_CK _ HS) as P5. pose proof (p_K _ HS) as P6.
  pose proof (who_range i) as W. set (r := w_row S i). set (n := w_col S i).
  set (F := fun t => sumz (fun x => term S L pb r n (t * sCK S + x)) (Z.to_nat (sCK S))).
  set (G := fun t => if t <? sKT S then F t else 0).
  assert (Sh : forall z, 0 <= z < gz -> share i (z * (gx * gy) + who_has i) = sumz (fun J => G (J * gz + z)) (Z.to_nat (sKT S))).
  { intros z Hz. set (c := Z.to_nat (z * (gx * gy) + who_has i)).
    assert (0 <= z * (gx * gy)) by (apply Z.mul_nonneg_nonneg; lia). assert (z * (gx * gy) <= (gz - 1) * (gx * gy)) by (apply Z.mul_le_mono_nonneg_r; lia).
    assert (Cz : Z.of_nat c = z * (gx * gy) + who_has i) by (unfold c; lia). assert (Hc : Z.of_nat c < gx * gy * gz) by lia.
    assert (Qz : cz gx gy c = z) by (unfold cz; rewrite Cz; symmetry; apply (Z.div_unique_pos _ _ _ (who_has i)); lia).
    destruct (nk_is S L gx gy gz pb HS HC c Hc) as [N0 N1]. rewrite Qz in N1.
    unfold share. fold c. fold r n. unfold bsum. rewrite Qz. set (nkc := nk S gx gy gz c) in *.
    replace (Z.to_nat (sKT S)) with (Z.to_nat nkc + (Z.to_nat (sKT S) - Z.to_nat nkc))%nat by lia. rewrite sumz_tail.
    - apply sumz_ext. intros J HJ. unfold G. replace (J * gz + z <? sKT S) with true; [reflexivity |]. symmetry. apply Z.ltb_lt. apply (N1 J); lia.
    - intros J HJ. unfold G. destruct (Z.ltb_spec (J * gz + z) (sKT S)) as [Q | Q]; [| reflexivity]. apply (N1 J) in Q; lia. }
  rewrite (sumz_ext _ (fun z => sumz (fun J => G (J * gz + z)) (Z.to_nat (sKT S)))) by (intros z Hz; apply Sh; lia).
  rewrite (sumz_swap (fun z J => G (J * gz + z))).
  rewrite (sumz_ext _ (fun J => sumz (fun z => G (J * Z.of_nat (Z.to_nat gz) + z)) (Z.to_nat gz))) by (intros J _; rewrite Z2Nat.id by lia; reflexivity).
  rewrite <- sumz_mul. assert (Le : sKT S <= sKT S * gz) by (rewrite <- (Z.mul_1_r (sKT S)) at 1; apply Z.mul_le_mono_nonneg_l; lia).
  rewrite <- (Z2Nat.inj_mul (sKT S) gz) by lia. replace (Z.to_nat (sKT S * gz)) with (Z.to_nat (sKT S) + (Z.to_nat (sKT S * gz) - Z.to_nat (sKT S)))%nat by lia.
  rewrite sumz_tail by (intros t Ht; unfold G; destruct (Z.ltb_spec t (sKT S)); [lia | reflexivity]).
  rewrite (sumz_ext _ F) by (intros t Ht; unfold G; destruct (Z.ltb_spec t (sKT S)); [reflexivity | lia]).
  unfold F. rewrite (sumz_ext _ (fun t => sumz (fun x => term S L pb r n (t * Z.of_nat (Z.to_nat (sCK S)) + x)) (Z.to_nat (sCK S)))) by (intros t _; rewrite Z2Nat.id by lia; reflexivity).
  rewrite <- (sumz_mul (term S L pb r n)).
  assert (Lk : sK S <= sKT S * sCK S).
  { rewrite (e_KT _ HS). pose proof (Z.div_mod (sK S + sCK S - 1) (sCK S) ltac:(lia)) as D. pose proof (Z.mod_pos_bound (sK S + sCK S - 1) (sCK S) P5). lia. }
  rewrite <- (Z2Nat.inj_mul (sKT S) (sCK S)) by lia. replace (Z.to_nat (sKT S * sCK S)) with (Z.to_nat (sK S) + (Z.to_nat (sKT S * sCK S) - Z.to_nat (sK S)))%nat by lia.
  rewrite sumz_tail by (intros x Hx; unfold term; destruct (Z.ltb_spec x (sK S)); [lia | reflexivity]).
  unfold product. apply sumz_ext. intros x Hx. unfold term, entry. destruct (Z.ltb_spec x (sK S)); [| lia]. rewrite !Z.add_assoc. reflexivity.
Qed.

(* ------------------------------------------------------------------ *)
(** ** The blocks one after another                                    *)
(* ------------------------------------------------------------------ *)

Definition holds (i : Z) (w : cword) : Z := match w with Stored _ v | Added v => v | Fresh => was_at L pb i end.
(** Word [i] of C once blocks [0 .. n - 1] are over. *)
Definition after (n : nat) (i : Z) (w : cword) : Prop :=
  if gz =? 1 then if who_has i <? Z.of_nat n then exists who, w = Stored who (u32 (share i (who_has i))) else w = Fresh
  else match w with Stored _ _ => False | _ => True end
       /\ holds i w = u32 (was_at L pb i + sumz (fun c => if c mod (gx * gy) =? who_has i then share i c else 0) n).

Lemma was_range : forall i, 0 <= was_at L pb i < two32.
Proof.
  intros i. assert (B : forall a, 0 <= mbyte L a < 256).
  { intros a. unfold mbyte. destruct (l_mem L a) as [v |] eqn:Q; [exact (c_bytes _ _ _ _ _ _ HC _ _ Q) | lia]. }
  unfold was_at. cbn [map seq of_bytes]. repeat match goal with |- context [mbyte L ?a] => let v := fresh "v" in pose proof (B a); set (v := mbyte L a) in *; clearbody v end. unfold two32. lia.
Qed.

Lemma after_0 : forall i, after 0 i Fresh.
Proof.
  intros i. unfold after. pose proof (who_range i). destruct (gz =? 1).
  - destruct (Z.ltb_spec (who_has i) (Z.of_nat 0)); [cbn in *; lia | reflexivity].
  - split; [exact Logic.I |]. cbn [holds sumz]. rewrite Z.add_0_r. symmetry. apply u32_small, was_range.
Qed.

Lemma no_k_no_share : forall c i, nk S gx gy gz c = 0 -> bsum S L gx gy gz pb c (w_row S i) (w_col S i) = 0.
Proof. intros c i H. unfold bsum. rewrite H. reflexivity. Qed.

Lemma after_step : forall n i w w', Z.of_nat n < gx * gy * gz -> after n i w ->
  (if (w_tile S i mod nct gx gy =? bpid gx gy n) && negb (nk S gx gy gz n =? 0) then b_wrote L gz pb i (b_val S L gx gy gz pb n i) w w' else w' = w) ->
  after (Datatypes.S n) i w'.
Proof.
  intros n i w w' Hn H D. rewrite nct_v, (bpid_v n Hn) in D. fold (who_has i) in D. pose proof (who_range i) as W. unfold after in *. destruct (Z.eqb_spec gz 1) as [Z1 | Z1].
  - rewrite Z1, Z.mul_1_r in Hn. rewrite (Z.mod_small (Z.of_nat n)) in D by lia.
    assert (Nk : (nk S gx gy gz n =? 0) = false).
    { apply Z.eqb_neq. assert (Hn' : Z.of_nat n < gx * gy * gz) by (rewrite Z1; lia). destruct (nk_is S L gx gy gz pb HS HC n Hn') as [N0 N1]. destruct (tiles_pos S HS) as [_ [_ P]].
      assert (Q : cz gx gy n = 0) by (unfold cz; apply Z.div_small; lia). rewrite Q in N1. assert (0 < nk S gx gy gz n) by (apply (N1 0); lia). lia. }
    rewrite Nk in D. cbn [negb] in D. rewrite andb_true_r in D. destruct (Z.eqb_spec (who_has i) (Z.of_nat n)) as [Q | Q].
    + destruct (Z.ltb_spec (who_has i) (Z.of_nat (Datatypes.S n))); [| lia]. unfold b_wrote in D. rewrite Z1 in D. cbn [Z.eqb Pos.eqb] in D. destruct D as [who D]. exists who. rewrite D.
      unfold b_val, share. rewrite Q, Nat2Z.id, Z1. reflexivity.
    + rewrite D. destruct (Z.ltb_spec (who_has i) (Z.of_nat n)), (Z.ltb_spec (who_has i) (Z.of_nat (Datatypes.S n))); try lia; exact H.
  - destruct H as [H1 H2]. cbn [sumz]. rewrite Z.eqb_sym in D. destruct (Z.of_nat n mod (gx * gy) =? who_has i) eqn:Q; cbn [andb] in D.
    + unfold share at 2. rewrite Nat2Z.id. destruct (Z.eqb_spec (nk S gx gy gz n) 0) as [N0 | N0]; cbn [negb] in D.
      * rewrite D, (no_k_no_share _ _ N0), !Z.add_0_r. auto.
      * unfold b_wrote in D. destruct (Z.eqb_spec gz 1); [contradiction |]. rewrite D. split; [exact Logic.I |]. cbn [holds].
        assert (B : match w with Added z => z | _ => was_at L pb i end = holds i w) by (destruct w; [reflexivity | destruct H1 | reflexivity]).
        rewrite B, H2. unfold b_val. rewrite u32_add_l, u32_add_r. f_equal. ring.
    + rewrite D, Z.add_0_r. auto.
Qed.

Definition fresh_block : block := mk_block (repeat (new_thread k) (sTh S)) Leaf.
Lemma start_is : start k L = mk_machine (repeat fresh_block many) Leaf.
Proof.
  unfold start. rewrite (c_grid _ _ _ _ _ _ HC), (c_block _ _ _ _ _ _ HC). unfold volume, x_of, y_of, z_of. cbn [fst snd]. rewrite !Z.mul_1_r, Nat2Z.id. reflexivity.
Qed.

Lemma blocks_upto : forall n, (n <= many)%nat -> exists M cs, msteps k L (start k L) M /\ List.length (blocks M) = many
  /\ (forall c, (c < n)%nat -> exists b, nth_error (blocks M) c = Some b /\ Forall (fun t => live t = false) (threads b))
  /\ (forall c, (n <= c < many)%nat -> nth_error (blocks M) c = Some fresh_block)
  /\ g_ok S L pb cs (gmem M) /\ forall i, 0 <= i < sM S * sN S -> after n i (cs i).
Proof.
  induction n as [| n IH]; intros Hn.
  - exists (start k L), (fun _ => Fresh). rewrite start_is. cbn [blocks gmem]. split; [apply no_step |]. split; [apply repeat_length |]. split; [intros; lia |].
    split; [intros c Hc; apply nth_error_repeat; lia |]. split; [| intros i _; apply after_0].
    constructor; [intros a _ _; left; apply tget_leaf | intros i j _ _; rewrite tget_leaf; reflexivity | intros i w Q; discriminate Q].
  - destruct (IH ltac:(lia)) as [M [cs [St [Ln [Dn [Fr [G A]]]]]]]. destruct grid_pos as [P1 P2]. assert (Hc : Z.of_nat n < gx * gy * gz) by (unfold many in Hn; lia).
    destruct (a_block_does_its_part k S rounds fuel tl h st inv0 HF L gx gy gz pb HS HC n Hc (gmem M) cs G) as [cs' [u' [Go [De [G' W]]]]].
    { intros i Hi Q. specialize (A i Hi). rewrite nct_v, (bpid_v n Hc) in Q. fold (who_has i) in Q. unfold after in A. unfold b_may. destruct (Z.eqb_spec gz 1) as [Z1 | Z1]; [| exact (proj1 A)].
      rewrite Z1, Z.mul_1_r in Hc. rewrite Z.mod_small in Q by lia. destruct (Z.ltb_spec (who_has i) (Z.of_nat n)); [lia | exact A]. }
    pose proof (Fr n ltac:(lia)) as Fn. pose proof (Go M Fn eq_refl) as Go'. exists (with_block M n (mk_block (b_ts u') (b_sh u')) (b_gl u')), cs'. cbn [with_block blocks gmem].
    split; [eapply msteps_trans; [exact St | exact Go'] |]. split; [rewrite length_put; exact Ln |]. split; [| split; [| split; [exact G' |]]].
    + intros c Hc'. destruct (Nat.eq_dec c n) as [-> | Hd].
      * exists (mk_block (b_ts u') (b_sh u')). split; [exact (nth_error_put_same _ _ _ _ _ Fn) | exact De].
      * rewrite nth_error_put_other by exact Hd. apply Dn. lia.
    + intros c Hc'. rewrite nth_error_put_other by lia. apply Fr. lia.
    + intros i Hi. exact (after_step n i _ _ Hc (A i Hi) (W i Hi)).
Qed.

(** One order's end. *)
Lemma one_order : exists mE cs, msteps k L (start k L) mE /\ ended mE = true /\ g_ok S L pb cs (gmem mE) /\ forall i, 0 <= i < sM S * sN S -> after many i (cs i).
Proof.
  destruct (blocks_upto many (Nat.le_refl _)) as [M [cs [St [Ln [Dn [_ [G A]]]]]]]. exists M, cs. split; [exact St | split; [| auto]].
  unfold ended. apply forallb_forall. intros b Hb. destruct (In_nth_error _ _ Hb) as [c Hc]. assert (Lt : (c < many)%nat) by (rewrite <- Ln; apply nth_error_Some; congruence).
  destruct (Dn c Lt) as [b' [Q D]]. assert (b' = b) by congruence. subst b'. apply forallb_forall. intros t Ht. rewrite Forall_forall in D. rewrite (D t Ht). reflexivity.
Qed.

(** Memory at that end. *)
Lemma memory_after : forall gl cs, g_ok S L pb cs gl -> (forall i, 0 <= i < sM S * sN S -> after many i (cs i)) ->
  (forall r n, 0 <= r < sM S -> 0 <= n < sN S ->
     word_at (final_byte L gl) (pb BC + 4 * (r * sN S + n)) = Some (u32 ((if gz =? 1 then 0 else held L (pb BC + 4 * (r * sN S + n))) + product S L pb r n)))
  /\ (forall a, a < pb BC \/ pb BC + 4 * (sM S * sN S) <= a -> final_byte L gl a = l_mem L a).
Proof.
  intros gl cs [G1 G2 G3] A. cbn [pbuf] in *. pose proof (c_low _ _ _ _ _ _ HC BC) as Lo. pose proof (p_N _ HS) as Np. split.
  - intros r n Hr Hn. set (i := r * sN S + n).
    assert (Hi : 0 <= i < sM S * sN S). { assert (r * sN S <= (sM S - 1) * sN S) by (apply Z.mul_le_mono_nonneg_r; lia). assert (0 <= r * sN S) by (apply Z.mul_nonneg_nonneg; lia). unfold i. lia. }
    assert (Wr : w_row S i = r) by (unfold w_row; symmetry; apply (Z.div_unique_pos _ _ _ n); unfold i; lia).
    assert (Wc : w_col S i = n) by (unfold w_col; symmetry; apply (Z.mod_unique_pos _ _ r); unfold i; lia).
    assert (M4 : forall j, (j < 4)%nat -> exists v, l_mem L (pb BC + 4 * i + Z.of_nat j) = Some v).
    { intros j Hj. rewrite <- Z.add_assoc. apply (c_C _ _ _ _ _ _ HC). lia. }
    destruct (M4 0%nat ltac:(lia)) as [v0 V0]. destruct (M4 1%nat ltac:(lia)) as [v1 V1]. destruct (M4 2%nat ltac:(lia)) as [v2 V2]. destruct (M4 3%nat ltac:(lia)) as [v3 V3].
    cbn [Z.of_nat Pos.of_succ_nat Pos.succ] in V0, V1, V2, V3. rewrite Z.add_0_r in V0.
    assert (H0 : held L (pb BC + 4 * i) = was_at L pb i).
    { unfold held, word_at, was_at. cbn [map seq Z.of_nat Pos.of_succ_nat Pos.succ]. unfold mbyte. rewrite Z.add_0_r, V0, V1, V2, V3. reflexivity. }
    assert (F : word_at (final_byte L gl) (pb BC + 4 * i) = Some (holds i (cs i))).
    { assert (By : forall j, (j < 4)%nat -> final_byte L gl (pb BC + 4 * i + Z.of_nat j) = match cs i with Fresh => l_mem L (pb BC + 4 * i + Z.of_nat j) | Stored _ v | Added v => Some (nth j (to_bytes 4 v) 0) end).
      { intros j Hj. unfold final_byte. destruct (Z.ltb_spec (pb BC + 4 * i + Z.of_nat j) 0); [lia |]. pose proof (G2 i j Hi Hj) as Q. cbn [pbuf] in Q. rewrite Q. destruct (cs i); reflexivity. }
      pose proof (By 0%nat ltac:(lia)) as B0. pose proof (By 1%nat ltac:(lia)) as B1. pose proof (By 2%nat ltac:(lia)) as B2. pose proof (By 3%nat ltac:(lia)) as B3.
      cbn [Z.of_nat Pos.of_succ_nat Pos.succ] in B0, B1, B2, B3. rewrite Z.add_0_r in B0. unfold word_at. rewrite B0, B1, B2, B3.
      assert (Rg : match cs i with Fresh => True | Stored _ v | Added v => 0 <= v < two32 end).
      { specialize (A i Hi). destruct (cs i) as [| who v | v] eqn:Q; [exact Logic.I | | exact (G3 i v Q)]. unfold after in A. destruct (gz =? 1); [| destruct A as [[] _]].
        destruct (who_has i <? Z.of_nat many); [| discriminate A]. destruct A as [w' A]. injection A as _ ->. apply u32_bound. }
      destruct (cs i) as [| who v | v]; cbn [holds].
      - rewrite V0, V1, V2, V3. unfold was_at. cbn [map seq Z.of_nat Pos.of_succ_nat Pos.succ]. unfold mbyte. rewrite Z.add_0_r, V0, V1, V2, V3. reflexivity.
      - f_equal. exact (of_to_bytes v Rg).
      - f_equal. exact (of_to_bytes v Rg). }
    rewrite F, H0. f_equal. specialize (A i Hi). unfold after in A. pose proof (who_range i) as W. destruct grid_pos as [P1 P2].
    pose proof (shares_are_the_product i) as Sp. rewrite Wr, Wc in Sp. destruct (Z.eqb_spec gz 1) as [Z1 | Z1].
    + assert (Lt : who_has i < Z.of_nat many) by (unfold many; rewrite Z1; lia). apply Z.ltb_lt in Lt. rewrite Lt in A. destruct A as [who ->]. cbn [holds].
      rewrite Z1 in Sp. change (Z.to_nat 1) with 1%nat in Sp. cbn [sumz] in Sp. change (Z.of_nat 0 * (gx * gy) + who_has i) with (who_has i) in Sp. rewrite <- Sp. reflexivity.
    + destruct A as [_ ->]. rewrite shares_by_z, Sp. reflexivity.
  - intros a Ha. unfold final_byte. destruct (Z.ltb_spec a 0); [reflexivity |]. destruct (G1 a ltac:(lia)) as [-> | ->]; [unfold in_c; cbn [pbuf]; lia | reflexivity | reflexivity].
Qed.
End Launch.

(** For every kernel the check accepts and every launch that meets the
    contract, in every order the threads, warps and blocks can take their
    steps: no step faults, the launch cannot go on for ever or get stuck, and
    when it has ended each word of C is the sum over k of A[r][k] times
    B[n][k] in 32-bit arithmetic, added to what C held if K was split over
    blocks, and no other byte of memory has changed. *)
Theorem a_checked_kernel_gives_the_product : forall k S rounds fuel tl h, check k S rounds fuel tl h = true ->
  forall L gx gy gz pb, contract S L gx gy gz pb ->
  exists n, forall j m, run_of k L j (start k L) m ->
    (j <= n)%nat
    /\ (forall a w, act k L a m <> Faults w)
    /\ (exists mE, msteps k L m mE /\ ended mE = true)
    /\ (ended m = false -> exists a m', act k L a m = Moved m')
    /\ (ended m = true ->
         (forall r c, 0 <= r < sM S -> 0 <= c < sN S ->
            word_at (final_byte L (gmem m)) (pb BC + 4 * (r * sN S + c))
            = Some (u32 ((if gz =? 1 then 0 else held L (pb BC + 4 * (r * sN S + c))) + product S L pb r c)))
         /\ (forall a, a < pb BC \/ pb BC + 4 * (sM S * sN S) <= a -> final_byte L (gmem m) a = l_mem L a)).
Proof.
  intros k S rounds fuel tl h H L gx gy gz pb HC. destruct (check_found _ _ _ _ _ _ H) as [Sk [st [inv0 HF]]]. destruct (shape_ok_facts _ _ Sk) as [HS _].
  destruct (one_order k S rounds fuel tl h st inv0 HF L gx gy gz pb HS HC) as [mE [cs [St [En [G A]]]]].
  destruct (memory_after S L gx gy gz pb HS HC (gmem mE) cs G A) as [Me1 Me2].
  destruct (msteps_run _ _ _ _ St) as [n R]. exists n. intros j m Hj.
  destruct (one_good_order_decides k L n _ mE (f_wf _ _ _ _ _ _ _ _ HF) (good_at_the_start k L) R En j m Hj) as [NoF [i [mE' [Hij [Ri Ei]]]]].
  split; [lia |]. split; [intros a w Hw; apply (NoF a); exists w; exact Hw |].
  split; [exists mE'; split; [eapply run_msteps; exact Ri | eapply ended_meq; [apply meq_sym; exact Ei | exact En]] |].
  split.
  - intros Em. inversion Ri as [x | i' a x m1 y Ha Rest]; subst; [| eauto]. rewrite (ended_meq _ _ (meq_sym _ _ Ei) En) in Em. discriminate.
  - intros Em. assert (Eq : forall a, final_byte L (gmem m) a = final_byte L (gmem mE) a).
    { inversion Ri as [x | i' a x m1 y Ha Rest]; subst; [intros a; apply final_byte_meq; exact Ei |]. rewrite (ended_waits k L a m Em) in Ha. discriminate. }
    split; [intros r c Hr Hc; rewrite <- (Me1 r c Hr Hc); unfold word_at; rewrite !Eq; reflexivity | intros a Ha; rewrite Eq; exact (Me2 a Ha)].
Qed.

Print Assumptions envok_for.
Print Assumptions launch_facts_for.
Print Assumptions a_block_does_its_part.
Print Assumptions shares_are_the_product.
Print Assumptions a_checked_kernel_gives_the_product.
