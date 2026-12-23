(** * The run with unknowns follows the real one

    A state with unknowns says something about a real block: [th_ok] for a
    thread, [sh_ok] for shared memory, [gl_ok] for the words of C, [bl_ok] for
    all of it.  A register the state does not know may hold anything.  This
    file proves that what the check runs, the machine of [PtxBlock.v] can do,
    without a fault, and that the end is what the state says:

    - one instruction of one thread ([sexec_ok], [sstep_own]), a thread until
      it waits ([srun_ok]), every thread in turn ([srun_all_ok]);
    - [ldmatrix] and [mma] by a whole warp ([swarp_ok]);
    - a block up to a line, through its barriers ([brun_ok], [piece_ok]);
    - one state says less than another ([sle_ok]), and the same state seen from
      the next K tile and the next tile ([kshift_ok], [tshift_ok]);
    - the writes of one tile hit each of its words that is in the matrix once,
      and no other word ([a_tile_once]).

    [goes] is steps of the machine that touch one block and global memory.

    Used by: [PtxBlockLaunch.v].
    Gates:  tests/proofs_are_checked.rs *)

From Stdlib Require Import ZArith List String Bool Lia Arith.
Require Import PtxBlock PtxBlockOrders PtxBlockSym PtxBlockSymValues.
Import ListNotations.
Local Open Scope Z_scope.

(* ------------------------------------------------------------------ *)
(** ** What a symbolic state says of a real one                        *)
(* ------------------------------------------------------------------ *)

Definition orel {A B} (f : A -> B) (a : option A) (b : option B) : Prop := match a with None => True | Some x => b = Some (f x) end.

Lemma sget_ok : forall A B (f : A -> B) l l' n x, Forall2 (orel f) l l' -> sget l n = Some x -> get l' n = Ok (f x).
Proof.
  intros A B f l l' n x H. revert n. induction H as [| a b l l' Hab Hl IH]; intros [| n] G; try discriminate G.
  - unfold sget in G. cbn in G. subst a. cbn in Hab. subst b. reflexivity.
  - exact (IH n G).
Qed.
Lemma put_ok : forall A B (f : A -> B) l l' n v, Forall2 (orel f) l l' -> Forall2 (orel f) (put l n (Some v)) (put l' n (Some (f v))).
Proof.
  intros A B f l l' n v H. revert n. induction H as [| a b l l' Hab Hl IH]; intros [| n]; cbn; constructor; auto; reflexivity.
Qed.

Section Relations.
Variables (S : shape) (E : env).

Definition fl_ev (f : nat * Z * list sb) : nat * Z * list Z := let '(g, o, bs) := f in ((cb E + g)%nat, ev E VSH + o, map (evb S E) bs).

Record th_ok (a : sthread) (t : thread) : Prop := {
  h_live : live t = slive a;
  h_pc : pc t = spc a;
  h_rs : Forall2 (orel (ev32 S E)) (srs a) (rs t);
  h_rds : Forall2 (orel (ev64 E)) (srds a) (rds t);
  h_ps : Forall2 (orel (evp S E)) (sps a) (ps t);
  h_cm : commits t = (cb E + scm a)%nat;
  h_fl : flight t = map fl_ev (sfl a);
  h_flo : Forall (fun f => 0 <= snd (fst f)) (sfl a)
}.

Definition cell_ok (a : sscell) (c : scell) : Prop :=
  match a, c with
  | SFly, InFlight => True
  | SByte v w r, Byte v' w' r' => orel (evb S E) v v' /\ w' = w /\ r' = r
  | _, _ => False
  end.
Definition at_sh (sh : tree scell) (o : Z) : scell := match tget (key (ev E VSH + o)) sh with Some c => c | None => fresh end.
Definition sh_ok (a : tree sscell) (sh : tree scell) : Prop := forall o, 0 <= o < sSm S -> cell_ok (sat a o) (at_sh sh o).

Record gl_ok (cs : Z -> cword) (gl : tree gcell) : Prop := {
  g_clean : clean S E gl; g_cs : cs_ok S E gl cs; g_words : words_ok cs
}.
End Relations.

Section Exec.
Variables (k : kernel) (S : shape) (E : env) (m : mode) (L : launch) (c : nat).
Hypothesis HS : shape_facts S.
Hypothesis HE : envok S E m.
Hypothesis HL : launch_facts S L c E.

Lemma vsh_low : 0 <= ev E VSH. Proof. exact (proj1 (ev_range _ _ _ HE VSH)). Qed.

Lemma sat_set : forall sh o o' v, 0 <= o -> 0 <= o' -> sat (tset (key o) v sh) o' = if o' =? o then v else sat sh o'.
Proof.
  intros sh o o' v H H'. unfold sat. destruct (Z.eqb_spec o' o) as [-> | D]; [rewrite tget_tset_same; reflexivity |].
  rewrite tget_other by assumption. reflexivity.
Qed.
Lemma at_set : forall sh o o' v, 0 <= o -> 0 <= o' -> at_sh E (tset (key (ev E VSH + o)) v sh) o' = if o' =? o then v else at_sh E sh o'.
Proof.
  intros sh o o' v H H'. pose proof vsh_low. unfold at_sh. destruct (Z.eqb_spec o' o) as [-> | D]; [rewrite tget_tset_same; reflexivity |].
  rewrite tget_other by lia. reflexivity.
Qed.
Lemma set_ok : forall ash sh o a v, 0 <= o -> sh_ok S E ash sh -> cell_ok S E a v ->
  sh_ok S E (tset (key o) a ash) (tset (key (ev E VSH + o)) v sh).
Proof.
  intros ash sh o a v H Hs Hc o' Ho'. rewrite sat_set, at_set by lia. destruct (o' =? o); [exact Hc | exact (Hs o' Ho')].
Qed.

Lemma in_smem_ok : forall o, in_smem S o = true -> 0 <= o < sSm S.
Proof. intros o H. unfold in_smem in H. rewrite andb_true_iff, Z.leb_le, Z.ltb_lt in H. exact H. Qed.
Lemma cell_here : forall sh o, 0 <= o < sSm S -> shared_cell L sh (ev E VSH + o) = Ok (at_sh E sh o).
Proof.
  intros sh o H. unfold shared_cell. rewrite (l_at _ _ _ _ HL). pose proof (l_much _ _ _ _ HL). pose proof vsh_low.
  assert (Q : (ev E VSH <=? ev E VSH + o) && (ev E VSH + o <? ev E VSH + l_shared_bytes L) && (0 <=? ev E VSH + o) = true)
    by (rewrite !andb_true_iff, !Z.leb_le, Z.ltb_lt; lia).
  rewrite Q. reflexivity.
Qed.

Lemma sread_ok : forall t ash sh o v ash', sread S t ash o = Some (v, ash') -> sh_ok S E ash sh ->
  exists sh', read_shared L t sh (ev E VSH + o) = Ok (evb S E v, sh') /\ sh_ok S E ash' sh'.
Proof.
  intros t ash sh o v ash' H Hs. unfold sread in H. destruct (in_smem S o) eqn:I; [| discriminate]. apply in_smem_ok in I.
  unfold read_shared. rewrite cell_here by exact I. pose proof (Hs o I) as Hc.
  destruct (sat ash o) as [| [v0 |] w r]; try discriminate H. destruct (mine t w) eqn:Mi; [| discriminate]. injection H as <- <-.
  destruct (at_sh E sh o) as [| v' w' r']; [destruct Hc |]. destruct Hc as [Hv [-> ->]]. cbn in Hv. subst v'. rewrite Mi.
  eexists. split; [reflexivity |]. apply set_ok; [lia | exact Hs | cbn; auto].
Qed.
Lemma sread_n_ok : forall n t ash sh o vs ash', sread_n S t ash o n = Some (vs, ash') -> sh_ok S E ash sh ->
  List.length vs = n /\ exists sh', read_shared_bytes L t sh (ev E VSH + o) n = Ok (map (evb S E) vs, sh') /\ sh_ok S E ash' sh'.
Proof.
  induction n as [| n IH]; intros t ash sh o vs ash' H Hs; cbn in H.
  - injection H as <- <-. split; [reflexivity | exists sh; split; [reflexivity | exact Hs]].
  - destruct (sread S t ash o) as [[v ash1] |] eqn:R; [| discriminate].
    destruct (sread_n S t ash1 (o + 1) n) as [[vs' ash2] |] eqn:R2; [| discriminate]. injection H as <- <-.
    destruct (sread_ok _ _ _ _ _ _ R Hs) as [sh1 [R3 Hs1]]. destruct (IH _ _ _ _ _ _ R2 Hs1) as [Ln [sh2 [R4 Hs2]]].
    split; [cbn; rewrite Ln; reflexivity |]. exists sh2. split; [| exact Hs2]. cbn [read_shared_bytes]. rewrite R3. cbn [fst snd].
    replace (ev E VSH + o + 1) with (ev E VSH + (o + 1)) by lia. rewrite R4. reflexivity.
Qed.

Lemma scopy_n_ok : forall n t ash sh o ash', scopy_n S t ash o n = Some ash' -> sh_ok S E ash sh ->
  exists sh', start_copy_bytes L t sh (ev E VSH + o) n = Ok sh' /\ sh_ok S E ash' sh'.
Proof.
  induction n as [| n IH]; intros t ash sh o ash' H Hs; cbn in H.
  - injection H as <-. exists sh. split; [reflexivity | exact Hs].
  - destruct (scopy S t ash o) as [ash1 |] eqn:R; [| discriminate].
    unfold scopy in R. destruct (in_smem S o) eqn:I; [| discriminate]. apply in_smem_ok in I.
    pose proof (Hs o I) as Hc. cbn [start_copy_bytes]. unfold start_copy. rewrite cell_here by exact I.
    destruct (sat ash o) as [| v w r]; [discriminate |]. destruct (mine t w && only_mine t r) eqn:Mi; [| discriminate]. injection R as <-.
    destruct (at_sh E sh o) as [| v' w' r']; [destruct Hc |]. destruct Hc as [_ [-> ->]]. rewrite andb_true_iff in Mi. destruct Mi as [M1 M2]. rewrite M1, M2.
    replace (ev E VSH + o + 1) with (ev E VSH + (o + 1)) by lia. apply (IH _ _ _ _ _ H). apply set_ok; [lia | exact Hs | exact Logic.I].
Qed.

Lemma sland_bytes_ok : forall bs t ash sh o, 0 <= o -> sh_ok S E ash sh ->
  sh_ok S E (sland_bytes t ash o bs) (land_bytes t sh (ev E VSH + o) (map (evb S E) bs)).
Proof.
  induction bs as [| b bs IH]; intros t ash sh o Ho Hs; [exact Hs |]. cbn [sland_bytes land_bytes map].
  replace (ev E VSH + o + 1) with (ev E VSH + (o + 1)) by lia. apply IH; [lia |]. apply set_ok; [exact Ho | exact Hs | cbn; auto].
Qed.
Lemma sland_ok : forall fl t d d' ash sh, (forall g, d' (cb E + g)%nat = d g) -> Forall (fun f => 0 <= snd (fst f)) fl -> sh_ok S E ash sh ->
  exists sh', land_flight t d' sh (map (fl_ev S E) fl) = (sh', map (fl_ev S E) (snd (sland t d ash fl)))
    /\ sh_ok S E (fst (sland t d ash fl)) sh' /\ Forall (fun f => 0 <= snd (fst f)) (snd (sland t d ash fl)).
Proof.
  induction fl as [| [[g o] bs] fl IH]; intros t d d' ash sh Hd Hf Hs.
  - exists sh. split; [reflexivity | split; [exact Hs | constructor]].
  - inversion Hf as [| x l Ho Hf']; subst. cbn in Ho. cbn [map fl_ev sland land_flight]. rewrite Hd. destruct (d g).
    + apply IH; [exact Hd | exact Hf' | apply sland_bytes_ok; assumption].
    + destruct (IH t d d' ash sh Hd Hf' Hs) as [sh' [R1 [R2 R3]]]. exists sh'. rewrite R1.
      destruct (sland t d ash fl) as [ash1 fl1]. cbn [fst snd] in *. split; [reflexivity | split; [exact R2 | constructor; [exact Ho | exact R3]]].
Qed.

(* ------------------------------------------------------------------ *)
(** ** The writes                                                      *)
(* ------------------------------------------------------------------ *)

Lemma over_tiled : over m = true -> tile_facts S E.
Proof. intros H. unfold over in H. destruct (m_k m) as [[|] |]; try discriminate. exact (tiled_ok _ _ _ HE H). Qed.

Lemma val_ok : forall a t x v, th_ok S E a t -> sval a x = Some v -> val t x = Ok (ev32 S E v).
Proof. intros a t [n | z] v H G; cbn in G |- *; [exact (sget_ok _ _ _ _ _ _ _ (h_rs _ _ _ _ H) G) | injection G as <-; reflexivity]. Qed.

Lemma next_ok : forall a t, th_ok S E a t -> th_ok S E (snext a) (next t).
Proof. intros a t []. constructor; cbn; auto. Qed.
Lemma to32_ok : forall a t d v z, th_ok S E a t -> z = ev32 S E v -> th_ok S E (sto32 a d v) (to32 t d z).
Proof. intros a t d v z [] ->. constructor; cbn; auto using put_ok. Qed.
Lemma to64_ok : forall a t d v z, th_ok S E a t -> z = ev64 E v -> th_ok S E (sto64 a d v) (to64 t d z).
Proof. intros a t d v z [] ->. constructor; cbn; auto using put_ok. Qed.
Lemma topr_ok : forall a t d v z, th_ok S E a t -> z = evp S E v -> th_ok S E (stopr a d v) (topr t d z).
Proof. intros a t d v z [] ->. constructor; cbn; auto using put_ok. Qed.

(** What the writes under a guard do: nothing if the guard fails, and if it
    holds the store or the add runs and leaves what [apps] says. *)
Lemma sout_ok : forall a t o l e cs cs' gl sh tn, sout S m a o l = Some e -> th_ok S E a t -> gl_ok S E cs gl ->
  apps S E (c, tn) e cs = Some cs' ->
  kind_of o = OneThread
  /\ (forallb (eva S E) l = false -> gl_ok S E cs' gl)
  /\ (forallb (eva S E) l = true -> exists gl', exec k L c tn t sh gl o = Ok (next t, sh, gl') /\ gl_ok S E cs' gl').
Proof.
  intros a t o l e cs cs' gl sh tn H Ht Hg A. destruct o; try discriminate H.
  - (* st.v2 *)
    cbn [sout] in H.
    destruct (sget (srds a) a0) as [ga |] eqn:G; [| discriminate]. destruct (sget (srs a) v) as [x |] eqn:X; [| discriminate].
    destruct (sget (srs a) w) as [y |] eqn:Y; [| discriminate]. destruct (m_nz1 m) as [[|] |] eqn:Nz; try discriminate.
    destruct (out_word S ga o x l) as [[r1 n1] |] eqn:O1; [| discriminate].
    destruct (out_word S ga (o + 4) y l) as [[r2 n2] |] eqn:O2; [| discriminate].
    destruct (over m && (snd (r1, n1) mod 2 =? 0)) eqn:Ov; [| discriminate]. injection H as <-.
    rewrite andb_true_iff in Ov. destruct Ov as [Ov Ev]. cbn [snd] in Ev. apply Z.eqb_eq in Ev. pose proof (over_tiled Ov) as HT.
    destruct (out_word_ok S E L c HS HL HT _ _ _ _ _ _ O1) as [P1 [V1 W1]]. destruct (out_word_ok S E L c HS HL HT _ _ _ _ _ _ O2) as [P2 [V2 W2]].
    pose proof (k_nz1 _ _ _ HE) as N1. rewrite Nz in N1. cbn in N1.
    split; [reflexivity | split]; intros F.
    + cbn [apps] in A. unfold app1 in A. rewrite <- P1, F in A. rewrite <- P2, F in A. injection A as <-. exact Hg.
    + rewrite F in P1, P2. symmetry in P1, P2. destruct (W1 P1) as [R1 Ad1]. destruct (W2 P2) as [R2 Ad2].
      cbn [exec]. rewrite (sget_ok _ _ _ _ _ _ _ (h_rds _ _ _ _ Ht) G), (sget_ok _ _ _ _ _ _ _ (h_rs _ _ _ _ Ht) X), (sget_ok _ _ _ _ _ _ _ (h_rs _ _ _ _ Ht) Y).
      assert (Al : aligned (ev64 E ga + o) 8 = true).
      { unfold aligned. apply Z.eqb_eq. rewrite Ad1. unfold word_no.
        pose proof (l_c8 _ _ _ _ HL) as C8. pose proof (d_N _ HS) as N8. pose proof (tn8 _ _ HS HT) as T8.
        apply Z.mod_divide in C8, N8, T8, Ev; try lia. apply Z.mod_divide; [lia |].
        destruct C8 as [q1 ->], N8 as [q2 ->], T8 as [q3 ->], Ev as [q4 ->]. exists (q1 + 4 * (ev E VTM + r1) * q2 + 4 * q3 + q4). ring. }
      rewrite Al. cbn [apps] in A. unfold app1 in A. rewrite P1, P2, N1 in A.
      destruct (cs (word_no S E r1 n1)) eqn:C1; try discriminate A.
      destruct (updc cs (word_no S E r1 n1) (Stored (c, tn) (acc S E r1 n1 0)) (word_no S E r2 n2)) eqn:C2; try discriminate A. injection A as <-.
      rewrite store_app, V1, V2, Ad1. destruct Hg as [G1 G2 G3].
      destruct (store_word S E L c HL (c, tn) (acc S E r1 n1 0) gl cs _ R1 G1 G2 C1) as [gl1 [S1 [S2 S3]]].
      rewrite S1. rewrite to_bytes_length. change (Z.of_nat 4) with 4.
      replace (pbuf E BC + 4 * word_no S E r1 n1 + 4) with (pbuf E BC + 4 * word_no S E r2 n2) by lia.
      destruct (store_word S E L c HL (c, tn) (acc S E r2 n2 0) gl1 _ _ R2 S2 S3 C2) as [gl2 [S4 [S5 S6]]].
      rewrite S4. exists gl2. split; [reflexivity | constructor; [exact S5 | exact S6 |]].
      intros i w' Hw. unfold updc in Hw. destruct (i =? word_no S E r2 n2); [discriminate |]. destruct (i =? word_no S E r1 n1); [discriminate |]. exact (G3 _ _ Hw).
  - (* red.add *)
    cbn [sout] in H.
    destruct (sget (srds a) a0) as [ga |] eqn:G; [| discriminate]. destruct (sget (srs a) v) as [x |] eqn:X; [| discriminate].
    destruct (m_nz1 m) as [[|] |] eqn:Nz; try discriminate.
    destruct (out_word S ga o x l) as [[r1 n1] |] eqn:O1; [| discriminate].
    destruct (over m) eqn:Ov; [| discriminate]. injection H as <-. pose proof (over_tiled Ov) as HT.
    destruct (out_word_ok S E L c HS HL HT _ _ _ _ _ _ O1) as [P1 [V1 W1]].
    pose proof (k_nz1 _ _ _ HE) as N1. rewrite Nz in N1. cbn in N1.
    split; [reflexivity | split]; intros F.
    + cbn [apps] in A. unfold app1 in A. rewrite <- P1, F in A. injection A as <-. exact Hg.
    + rewrite F in P1. symmetry in P1. destruct (W1 P1) as [R1 Ad1].
      cbn [exec]. rewrite (sget_ok _ _ _ _ _ _ _ (h_rds _ _ _ _ Ht) G), (sget_ok _ _ _ _ _ _ _ (h_rs _ _ _ _ Ht) X).
      assert (Al : aligned (ev64 E ga + o) 4 = true).
      { unfold aligned. apply Z.eqb_eq. rewrite Ad1. pose proof (l_c8 _ _ _ _ HL) as C8.
        apply Z.mod_divide in C8; try lia. apply Z.mod_divide; [lia |]. destruct C8 as [q1 ->]. exists (2 * q1 + word_no S E r1 n1). ring. }
      rewrite Al. cbn [apps] in A. unfold app1 in A. rewrite P1, N1 in A. destruct Hg as [G1 G2 G3].
      assert (W : exists was, ((cs (word_no S E r1 n1) = Fresh /\ was = c0 E (word_no S E r1 n1)) \/ cs (word_no S E r1 n1) = Added was)
          /\ cs' = updc cs (word_no S E r1 n1) (Added (u32 (was + acc S E r1 n1 0)))).
      { destruct (cs (word_no S E r1 n1)) as [| | was] eqn:C1; try discriminate A; injection A as <-; eexists; split; [left; split; reflexivity | reflexivity | right; reflexivity | reflexivity]. }
      destruct W as [was [W ->]].
      destruct (add_word_ok S E L c HL (acc S E r1 n1 0) gl cs _ R1 G1 G2 G3 was W) as [bs [B1 [B2 [B3 B4]]]].
      rewrite Ad1, B1, B2, V1. eexists. split; [reflexivity | constructor; [exact B3 | exact B4 |]].
      intros i w' Hw. unfold updc in Hw. destruct (i =? word_no S E r1 n1); [injection Hw as <-; apply u32_bound | exact (G3 _ _ Hw)].
Qed.
End Exec.

Notation LV := PtxBlockSym.L.
Section Threads.
Variables (k : kernel) (S : shape) (E : env) (m : mode) (L : launch) (c : nat).
Hypothesis HS : shape_facts S.
Hypothesis HE : envok S E m.
Hypothesis HL : launch_facts S L c E.

Lemma arg_param : forall p names z, arg_of p names [0; 1; 2] = Some z ->
  arg_of p names [pbuf E BA; pbuf E BB; pbuf E BC] = Some (pbuf E (param z)).
Proof.
  intros p names z H. destruct names as [| a [| b [| d names]]]; cbn [arg_of] in H |- *; try discriminate H;
    repeat match goal with H : (if ?q then _ else _) = _ |- _ => destruct q end; try discriminate H; try (injection H as <-; reflexivity); destruct names; discriminate H.
Qed.

Lemma ev_pbuf : forall b, ev64 E (A64 (Some b) 0 0 None 0) = pbuf E b.
Proof. intros b. cbn [ev64 option_map oz]. replace (pbuf E b + 0 * ev E VTM + 0 * ev E VTN + 0 + 0) with (pbuf E b) by ring. apply u64_small, (l_low _ _ _ _ HL). Qed.
Lemma ev_vsh : ev32 S E (LV VSH 0) = ev E VSH.
Proof. exact (ev_l0 S E m HE VSH). Qed.

Ltac opened H := cbn [sexec] in H;
  repeat match type of H with ob ?e _ = Some _ => let Q := fresh "Q" in destruct e eqn:Q; cbn [ob] in H; [| discriminate H] end.
Ltac fetched Ht := repeat match goal with
  | Q : sval _ _ = Some _ |- _ => rewrite (val_ok S E _ _ _ _ Ht Q); clear Q
  | Q : sget (srs _) _ = Some _ |- _ => rewrite (sget_ok _ _ _ _ _ _ _ (h_rs _ _ _ _ Ht) Q); clear Q
  | Q : sget (srds _) _ = Some _ |- _ => rewrite (sget_ok _ _ _ _ _ _ _ (h_rds _ _ _ _ Ht) Q); clear Q
  | Q : sget (sps _) _ = Some _ |- _ => rewrite (sget_ok _ _ _ _ _ _ _ (h_ps _ _ _ _ Ht) Q); clear Q
  end.

Lemma waited_ok : forall a t tn ash sh d d', th_ok S E a t -> sh_ok S E ash sh -> (forall g, d' (cb E + g)%nat = d g) ->
  th_ok S E (fst (swaited tn d a ash)) (fst (waited tn d' t sh)) /\ sh_ok S E (snd (swaited tn d a ash)) (snd (waited tn d' t sh)).
Proof.
  intros a t tn ash sh d d' Ht Hs Hd. unfold swaited, waited. rewrite (h_fl _ _ _ _ Ht).
  destruct (sland_ok S E m HE (sfl a) tn d d' ash sh Hd (h_flo _ _ _ _ Ht) Hs) as [sh' [R1 [R2 R3]]]. rewrite R1.
  destruct (sland tn d ash (sfl a)) as [ash1 fl1]. cbn [fst snd] in *. split; [| exact R2]. destruct Ht. constructor; cbn; auto.
Qed.

Lemma sexec_ok : forall tn a t ash sh cs gl o a' ash' e cs', sexec k S m tn a ash o = Some (a', ash', e) -> (tn < sTh S)%nat ->
  th_ok S E a t -> sh_ok S E ash sh -> gl_ok S E cs gl -> apps S E (c, tn) e cs = Some cs' ->
  kind_of o = OneThread /\ exists t' sh' gl', exec k L c tn t sh gl o = Ok (t', sh', gl') /\ th_ok S E a' t' /\ sh_ok S E ash' sh' /\ gl_ok S E cs' gl'.
Proof.
  intros tn a t ash sh cs gl o a' ash' e cs' H Htn Ht Hs Hg A.
  assert (Simple : forall t', e = [] -> ash' = ash -> th_ok S E a' t' -> exec k L c tn t sh gl o = Ok (t', sh, gl) ->
    exists t' sh' gl', exec k L c tn t sh gl o = Ok (t', sh', gl') /\ th_ok S E a' t' /\ sh_ok S E ash' sh' /\ gl_ok S E cs' gl').
  { intros t' -> -> T X. cbn in A. injection A as <-. exists t', sh, gl. auto. }
  destruct o; try discriminate H; (split; [reflexivity |]).
  - (* ld.param *)
    opened H. injection H as <- <- <-. eapply Simple; [reflexivity | reflexivity | apply to64_ok; [exact Ht | symmetry; apply ev_pbuf] |].
    cbn [exec]. rewrite (l_params _ _ _ _ HL), (arg_param _ _ _ Q). pose proof (l_low _ _ _ _ HL (param z)) as Lw.
    replace (in_range (pbuf E (param z)) two64) with true; [reflexivity |]. symmetry. unfold in_range. rewrite andb_true_iff, Z.leb_le, Z.ltb_lt. exact Lw.
  - (* cvta *)
    opened H. injection H as <- <- <-. eapply Simple; [reflexivity | reflexivity | apply to64_ok; [exact Ht | reflexivity] |]. cbn [exec]. fetched Ht. reflexivity.
  - (* mov sreg *)
    opened H. injection H as <- <- <-. eapply Simple; [reflexivity | reflexivity | apply to32_ok; [exact Ht | exact (l_sreg _ _ _ _ HL tn s Htn)] |]. reflexivity.
  - (* mov symbol *)
    opened H. injection H as <- <- <-. eapply Simple; [reflexivity | reflexivity | apply to32_ok; [exact Ht | symmetry; exact ev_vsh] |].
    cbn [exec]. rewrite (l_at _ _ _ _ HL). pose proof (ev_range _ _ _ HE VSH) as Lw.
    replace (in_range (ev E VSH) two32) with true; [reflexivity |]. symmetry. unfold in_range. rewrite andb_true_iff, Z.leb_le, Z.ltb_lt. exact Lw.
  - (* mov *)
    opened H. injection H as <- <- <-. eapply Simple; [reflexivity | reflexivity | apply to32_ok; [exact Ht | reflexivity] |]. cbn [exec]. fetched Ht. reflexivity.
  - (* mov.b32 *)
    opened H. injection H as <- <- <-. eapply Simple; [reflexivity | reflexivity | apply to32_ok; [exact Ht | reflexivity] |]. reflexivity.
  - (* two operands *)
    opened H. injection H as <- <- <-. eapply Simple; [reflexivity | reflexivity | apply to32_ok; [exact Ht | reflexivity] |]. cbn [exec]. fetched Ht.
    rewrite (sbin_ok S E m HE _ _ _ _ Q1). reflexivity.
  - (* mad.lo *)
    opened H. injection H as <- <- <-. eapply Simple; [reflexivity | reflexivity | apply to32_ok; [exact Ht | reflexivity] |]. cbn [exec]. fetched Ht.
    rewrite (smad_ok S E m HS HE _ _ _ _ Q2). reflexivity.
  - (* selp *)
    opened H. injection H as <- <- <-. eapply Simple; [reflexivity | reflexivity | apply to32_ok; [exact Ht | reflexivity] |]. cbn [exec]. fetched Ht.
    rewrite (sselp_ok S E m HE _ _ _ _ Q2). reflexivity.
  - (* mul.wide *)
    opened H. injection H as <- <- <-. eapply Simple; [reflexivity | reflexivity | apply to64_ok; [exact Ht | reflexivity] |]. cbn [exec]. fetched Ht.
    rewrite (smulwide_ok S E m HS HE _ _ _ Q1). reflexivity.
  - (* cvt *)
    opened H. injection H as <- <- <-. eapply Simple; [reflexivity | reflexivity | apply to64_ok; [exact Ht | reflexivity] |]. cbn [exec]. fetched Ht.
    rewrite (scvt_ok S E _ _ Q0). reflexivity.
  - (* add.s64 *)
    opened H. injection H as <- <- <-. eapply Simple; [reflexivity | reflexivity | apply to64_ok; [exact Ht | reflexivity] |]. cbn [exec]. fetched Ht.
    rewrite (sadd64_ok E _ _ _ Q1). reflexivity.
  - (* setp *)
    opened H. injection H as <- <- <-. eapply Simple; [reflexivity | reflexivity | apply topr_ok; [exact Ht | reflexivity] |]. cbn [exec]. fetched Ht.
    rewrite (ssetp_ok S E m HS HE _ _ _ _ Q1). reflexivity.
  - (* setp.u64 *)
    destruct c0; try discriminate H. opened H. destruct v; try discriminate H.
    match type of H with (if ?z =? _ then _ else _) = _ => destruct (z =? 4294967295) eqn:Z0; [| discriminate H]; apply Z.eqb_eq in Z0; subst z end. injection H as <- <- <-.
    eapply Simple; [reflexivity | reflexivity | apply (topr_ok S E a t _ (CB false) false); [exact Ht | reflexivity] |]. cbn [exec]. fetched Ht.
    cbn [ev64 cmp_val]. pose proof (ev_grid _ _ _ HE). replace (4294967295 <? ev E VGX * ev E VGY) with false; [reflexivity | symmetry; apply Z.ltb_ge; lia].
  - (* and.pred *)
    opened H. injection H as <- <- <-. eapply Simple; [reflexivity | reflexivity | apply topr_ok; [exact Ht | reflexivity] |]. cbn [exec]. fetched Ht.
    rewrite sand_ok. reflexivity.
  - (* bra *)
    opened H. injection H as <- <- <-. eapply Simple; [reflexivity | reflexivity | | cbn [exec]; rewrite Q; reflexivity]. destruct Ht. constructor; cbn; auto.
  - (* ret *)
    opened H. injection H as <- <- <-. eapply Simple; [reflexivity | reflexivity | | reflexivity]. destruct Ht. constructor; cbn; auto.
  - (* cp.async *)
    opened H. destruct v as [| v off | | | | |]; try discriminate H. destruct v; try discriminate H.
    destruct (tiled m && in_smem S off && ((off + o) mod 16 =? 0)) eqn:B; [| discriminate H]. rewrite !andb_true_iff in B. destruct B as [[Ti Io] A16].
    apply Z.eqb_eq in A16. apply in_smem_ok in Io.
    destruct (copy_from S v0 go v1) as [bs |] eqn:Cf; cbn [ob] in H; [| discriminate H].
    destruct (scopy_n S tn ash (off + o) 16) as [ash1 |] eqn:Sc; cbn [ob] in H; [| discriminate H]. injection H as <- <- <-.
    cbn in A. injection A as <-. cbn [exec]. fetched Ht. destruct Hg as [G1 G2 G3].
    assert (Sa : ev32 S E (LV VSH off) + o = ev E VSH + (off + o)).
    { cbn [ev32]. pose proof (l_fits _ _ _ _ HL). pose proof (vsh_low S E m HE). rewrite u32_small by lia. lia. }
    rewrite Sa. destruct (copy_ok S L c E m HS HE HL (tiled_ok _ _ _ HE Ti) v0 go v1 bs gl Cf G1) as [Al Rd]. rewrite Al.
    assert (As : aligned (ev E VSH + (off + o)) 16 = true).
    { unfold aligned. apply Z.eqb_eq. rewrite Z.add_mod by lia. rewrite (l_at16 _ _ _ _ HL), A16. reflexivity. }
    rewrite As. cbn [andb]. destruct (scopy_n_ok S E m L c HE HL 16 tn ash sh (off + o) ash1 Sc Hs) as [sh1 [St Hs1]]. rewrite St.
    assert (Go : 0 <= off + o).
    { cbn [scopy_n] in Sc. destruct (scopy S tn ash (off + o)) eqn:Q; [| discriminate Sc]. unfold scopy in Q. destruct (in_smem S (off + o)) eqn:I; [| discriminate Q]. apply in_smem_ok in I. lia. }
    assert (T' : th_ok S E (mk_sthread (slive a) (Datatypes.S (spc a)) (srs a) (srds a) (sps a) (scm a) (sfl a ++ [(scm a, off + o, bs)]))
        (mk_thread (live t) (Datatypes.S (pc t)) (rs t) (rds t) (ps t) (commits t) (flight t ++ [(commits t, ev E VSH + (off + o), map (evb S E) bs)]))).
    { destruct Ht as [H1 H2 H3 H4 H5 H6 H7 H8]. constructor; cbn; auto.
      - rewrite map_app, H7, H6. reflexivity.
      - apply Forall_app. split; [exact H8 | constructor; [exact Go | constructor]]. }
    destruct Rd as [[Sz [gl' [R1 [R2 R3]]]] | [Sz Zr]]; rewrite Sz; cbn [Z.eqb Pos.eqb].
    + rewrite R1. cbn [fst snd]. eexists _, sh1, gl'. split; [reflexivity | split; [exact T' | split; [exact Hs1 |]]]. constructor; auto.
    + rewrite <- Zr. cbn [fst snd]. eexists _, sh1, gl. split; [reflexivity | split; [exact T' | split; [exact Hs1 |]]]. constructor; auto.
  - (* commit *)
    opened H. injection H as <- <- <-. eapply Simple; [reflexivity | reflexivity | | reflexivity]. destruct Ht as [H1 H2 H3 H4 H5 H6 H7 H8]. constructor; cbn; auto. rewrite H6. lia.
  - (* wait_group *)
    opened H. injection H as <- <- <-. cbn in A. injection A as <-. cbn [exec].
    destruct (waited_ok a t tn ash sh (fun g => Nat.ltb (g + n) (scm a)) (fun g => Nat.ltb (g + n) (commits t)) Ht Hs) as [T1 T2].
    { intros g. rewrite (h_cm _ _ _ _ Ht). destruct (Nat.ltb_spec (cb E + g + n) (cb E + scm a)), (Nat.ltb_spec (g + n) (scm a)); try reflexivity; lia. }
    eexists _, _, gl. split; [reflexivity | auto].
  - (* wait_all *)
    opened H. injection H as <- <- <-. cbn in A. injection A as <-. cbn [exec].
    destruct (waited_ok a t tn ash sh (fun _ => true) (fun _ => true) Ht Hs) as [T1 T2]; [reflexivity |].
    eexists _, _, gl. split; [reflexivity | auto].
  - (* st.v2 *)
    opened H. injection H as <- <- <-. destruct (sout_ok k S E m L c HS HE HL _ _ _ _ _ _ _ _ sh _ Q Ht Hg A) as [_ [_ G]].
    destruct (G eq_refl) as [gl' [X G']]. exists (next t), sh, gl'. split; [exact X | split; [apply next_ok; exact Ht | auto]].
  - (* red.add *)
    opened H. injection H as <- <- <-. destruct (sout_ok k S E m L c HS HE HL _ _ _ _ _ _ _ _ sh _ Q Ht Hg A) as [_ [_ G]].
    destruct (G eq_refl) as [gl' [X G']]. exists (next t), sh, gl'. split; [exact X | split; [apply next_ok; exact Ht | auto]].
Qed.

(* ------------------------------------------------------------------ *)
(** ** One step                                                        *)
(* ------------------------------------------------------------------ *)

(** What the machine does with thread [tn] at this state. *)
Definition does (tn : nat) (t : thread) (sh : tree scell) (gl : tree gcell) (t' : thread) (sh' : tree scell) (gl' : tree gcell) : Prop :=
  (look k t = Skips /\ t' = next t /\ sh' = sh /\ gl' = gl)
  \/ exists o, look k t = Runs o /\ kind_of o = OneThread /\ exec k L c tn t sh gl o = Ok (t', sh', gl').

Lemma sstep_own : forall tn a t ash sh cs gl a' ash' e cs', sstep k S m tn a ash = Own (Some (a', ash', e)) -> (tn < sTh S)%nat ->
  th_ok S E a t -> sh_ok S E ash sh -> gl_ok S E cs gl -> apps S E (c, tn) e cs = Some cs' ->
  exists t' sh' gl', does tn t sh gl t' sh' gl' /\ th_ok S E a' t' /\ sh_ok S E ash' sh' /\ gl_ok S E cs' gl'.
Proof.
  intros tn a t ash sh cs gl a' ash' e cs' H Htn Ht Hs Hg A. unfold sstep in H.
  destruct (slive a) eqn:Lv; cbn [negb] in H; [| discriminate H].
  assert (Skip : Own (ret (snext a) ash) = Own (Some (a', ash', e)) -> look k t = Skips ->
    exists t' sh' gl', does tn t sh gl t' sh' gl' /\ th_ok S E a' t' /\ sh_ok S E ash' sh' /\ gl_ok S E cs' gl').
  { intros R Lk. unfold ret in R. injection R as <- <- <-. cbn in A. injection A as <-.
    exists (next t), sh, gl. split; [left; auto | split; [apply next_ok; exact Ht | auto]]. }
  assert (Run : forall o, sexec k S m tn a ash o = Some (a', ash', e) -> look k t = Runs o ->
    exists t' sh' gl', does tn t sh gl t' sh' gl' /\ th_ok S E a' t' /\ sh_ok S E ash' sh' /\ gl_ok S E cs' gl').
  { intros o R Lk. destruct (sexec_ok _ _ _ _ _ _ _ _ _ _ _ _ R Htn Ht Hs Hg A) as [K [t' [sh' [gl' [X [T1 [T2 T3]]]]]]].
    exists t', sh', gl'. split; [right; exists o; auto | auto]. }
  assert (Run' : forall o, match kind_of o with OneThread => Own (sexec k S m tn a ash o) | _ => Together o end = Own (Some (a', ash', e)) -> look k t = Runs o ->
    exists t' sh' gl', does tn t sh gl t' sh' gl' /\ th_ok S E a' t' /\ sh_ok S E ash' sh' /\ gl_ok S E cs' gl').
  { intros o R. destruct (kind_of o); try discriminate R. injection R as R. exact (Run o R). }
  unfold look in *. rewrite (h_live _ _ _ _ Ht), Lv in *. rewrite (h_pc _ _ _ _ Ht) in *. cbn [negb] in *.
  destruct (nth_error (k_body k) (spc a)) as [[g o | l | n] |] eqn:Nl.
  - destruct g as [| q | q].
    + exact (Run' o H eq_refl).
    + destruct (sget (sps a) q) as [[[|] | l] |] eqn:G; try discriminate H; pose proof (sget_ok _ _ _ _ _ _ _ (h_ps _ _ _ _ Ht) G) as Gt.
      * rewrite Gt in *. exact (Run' o H eq_refl).
      * rewrite Gt in *. exact (Skip H eq_refl).
      * rewrite Gt in *. cbn [evp] in *. destruct (existsb (atom_eqb Never) l) eqn:Nv.
        -- replace (forallb (eva S E) l) with false in *; [exact (Skip H eq_refl) |].
           symmetry. apply existsb_exists in Nv. destruct Nv as [x [Ix Qx]]. apply atom_eqb_eq in Qx. subst x.
           destruct (forallb (eva S E) l) eqn:F; [| reflexivity]. rewrite forallb_forall in F. symmetry. exact (F _ Ix).
        -- destruct (sout S m a o l) as [e0 |] eqn:So; [| discriminate H]. injection H as <- <- <-.
           destruct (sout_ok k S E m L c HS HE HL _ _ _ _ _ _ _ _ sh _ So Ht Hg A) as [K [G0 G1]].
           destruct (forallb (eva S E) l) eqn:F.
           ++ destruct (G1 eq_refl) as [gl' [X G']]. exists (next t), sh, gl'. split; [| split; [apply next_ok; exact Ht | auto]].
              right. exists o. unfold look. rewrite (h_live _ _ _ _ Ht), Lv, (h_pc _ _ _ _ Ht), Nl, Gt. auto.
           ++ exists (next t), sh, gl. split; [| split; [apply next_ok; exact Ht | auto]].
              left. unfold look. rewrite (h_live _ _ _ _ Ht), Lv, (h_pc _ _ _ _ Ht), Nl, Gt. auto.
    + destruct (sget (sps a) q) as [[[|] | l] |] eqn:G; try discriminate H; pose proof (sget_ok _ _ _ _ _ _ _ (h_ps _ _ _ _ Ht) G) as Gt; rewrite Gt in *.
      * exact (Skip H eq_refl).
      * exact (Run' o H eq_refl).
  - exact (Skip H eq_refl).
  - exact (Skip H eq_refl).
  - exact (Run' PtxBlock.Ret H eq_refl).
Qed.
End Threads.

(* ------------------------------------------------------------------ *)
(** ** A block's part of the machine                                   *)
(* ------------------------------------------------------------------ *)

Record bst := mk_bst { b_ts : list thread; b_sh : tree scell; b_gl : tree gcell }.

Lemma put_put : forall A (l : list A) n x y, put (put l n x) n y = put l n y.
Proof. induction l; intros [| n] x y; cbn; [reflexivity | reflexivity | reflexivity |]. f_equal. apply IHl. Qed.
Lemma put_same : forall A (l : list A) n x, nth_error l n = Some x -> put l n x = l.
Proof. induction l; intros [| n] x H; cbn in *; try discriminate; [injection H as <-; reflexivity |]. f_equal. apply IHl, H. Qed.

(** Block [c] in state [u], in any machine, can get to state [v] and nothing
    else changes. *)
Definition goes (k : kernel) (L : launch) (c : nat) (u v : bst) : Prop :=
  forall M, nth_error (blocks M) c = Some (mk_block (b_ts u) (b_sh u)) -> gmem M = b_gl u ->
    msteps k L M (with_block M c (mk_block (b_ts v) (b_sh v)) (b_gl v)).

Lemma goes_refl : forall k L c u, goes k L c u u.
Proof.
  intros k L c u M H G. replace (with_block M c (mk_block (b_ts u) (b_sh u)) (b_gl u)) with M; [apply no_step |].
  unfold with_block. rewrite (put_same _ _ _ _ H), <- G. destruct M; reflexivity.
Qed.
Lemma goes_trans : forall k L c u v w, goes k L c u v -> goes k L c v w -> goes k L c u w.
Proof.
  intros k L c u v w H1 H2 M H G. eapply msteps_trans; [exact (H1 M H G) |].
  pose proof (H2 (with_block M c (mk_block (b_ts v) (b_sh v)) (b_gl v))) as H3. cbn [with_block blocks gmem] in H3.
  specialize (H3 (nth_error_put_same _ _ _ _ _ H) eq_refl). unfold with_block in H3 |- *. cbn [blocks gmem] in H3. rewrite put_put in H3. exact H3.
Qed.
Lemma goes_act : forall k L c a u v, (forall M, nth_error (blocks M) c = Some (mk_block (b_ts u) (b_sh u)) -> gmem M = b_gl u ->
    act k L a M = Moved (with_block M c (mk_block (b_ts v) (b_sh v)) (b_gl v))) -> goes k L c u v.
Proof. intros k L c a u v H M H1 H2. eapply then_step; [apply no_step | exists a; exact (H M H1 H2)]. Qed.

Section Runs.
Variables (k : kernel) (S : shape) (E : env) (m : mode) (L : launch) (c : nat).
Hypothesis HS : shape_facts S.
Hypothesis HE : envok S E m.
Hypothesis HL : launch_facts S L c E.

Lemma does_goes : forall tn t sh gl t' sh' gl' ts, does k L c tn t sh gl t' sh' gl' -> nth_error ts tn = Some t ->
  goes k L c (mk_bst ts sh gl) (mk_bst (put ts tn t') sh' gl').
Proof.
  intros tn t sh gl t' sh' gl' ts D N. apply (goes_act _ _ _ (AThread c tn)). intros M H G. cbn [b_ts b_sh b_gl] in *.
  cbn [act]. rewrite H. cbn [threads smem]. rewrite N. destruct D as [[Lk [-> [-> ->]]] | [o [Lk [K X]]]]; rewrite Lk.
  - rewrite G. reflexivity.
  - rewrite K, G, X. reflexivity.
Qed.

(** What is known of a block: its threads, its shared memory, the words of C. *)
Record bl_ok (b : sblock) (cs : Z -> cword) (u : bst) : Prop := {
  o_ts : Forall2 (th_ok S E) (sts b) (b_ts u); o_sh : sh_ok S E (ssh b) (b_sh u); o_gl : gl_ok S E cs (b_gl u)
}.

Fixpoint appl (es : list (nat * effs)) (cs : Z -> cword) : option (Z -> cword) :=
  match es with [] => Some cs | (t, e) :: rest => match apps S E (c, t) e cs with Some cs1 => appl rest cs1 | None => None end end.
Lemma appl_app : forall a b cs, appl (a ++ b) cs = match appl a cs with Some cs1 => appl b cs1 | None => None end.
Proof. induction a as [| [t e] a IH]; intros b cs; [reflexivity |]. cbn. destruct (apps S E (c, t) e cs); [apply IH | reflexivity]. Qed.

Lemma srun_ok : forall fuel stop tn a ash e0 a' ash' e, srun k S fuel m stop tn a ash e0 = Some (a', ash', e) -> (tn < sTh S)%nat ->
  exists e1, e = e0 ++ e1 /\ forall t sh cs cs' gl ts, th_ok S E a t -> sh_ok S E ash sh -> gl_ok S E cs gl -> apps S E (c, tn) e1 cs = Some cs' ->
    nth_error ts tn = Some t ->
    exists t' sh' gl', goes k L c (mk_bst ts sh gl) (mk_bst (put ts tn t') sh' gl') /\ th_ok S E a' t' /\ sh_ok S E ash' sh' /\ gl_ok S E cs' gl'.
Proof.
  induction fuel as [| fuel IH]; intros stop tn a ash e0 a' ash' e H Htn; [discriminate H |]. cbn [srun] in H.
  assert (Here : Some (a, ash, e0) = Some (a', ash', e) -> exists e1, e = e0 ++ e1 /\ forall t sh cs cs' gl ts, th_ok S E a t -> sh_ok S E ash sh ->
    gl_ok S E cs gl -> apps S E (c, tn) e1 cs = Some cs' -> nth_error ts tn = Some t ->
    exists t' sh' gl', goes k L c (mk_bst ts sh gl) (mk_bst (put ts tn t') sh' gl') /\ th_ok S E a' t' /\ sh_ok S E ash' sh' /\ gl_ok S E cs' gl').
  { intros Q. injection Q as <- <- <-. exists []. split; [symmetry; apply app_nil_r |]. intros t sh cs cs' gl ts Ht Hs Hg A N. cbn in A. injection A as <-.
    exists t, sh, gl. rewrite (put_same _ _ _ _ N). split; [apply goes_refl | auto]. }
  destruct (slive a && Nat.eqb (spc a) stop); [exact (Here H) |].
  destruct (sstep k S m tn a ash) as [[[[a1 ash1] e1] |] | o |] eqn:St; [| discriminate H | exact (Here H) | exact (Here H)].
  destruct (IH _ _ _ _ _ _ _ _ H Htn) as [e2 [-> R]]. exists (e1 ++ e2). split; [symmetry; apply app_assoc |].
  intros t sh cs cs' gl ts Ht Hs Hg A N. rewrite apps_app in A. destruct (apps S E (c, tn) e1 cs) as [cs1 |] eqn:A1; [| discriminate A].
  destruct (sstep_own k S E m L c HS HE HL _ _ _ _ _ _ _ _ _ _ _ St Htn Ht Hs Hg A1) as [t1 [sh1 [gl1 [D [T1 [T2 T3]]]]]].
  destruct (R t1 sh1 cs1 cs' gl1 (put ts tn t1) T1 T2 T3 A (nth_error_put_same _ _ _ _ _ N)) as [t2 [sh2 [gl2 [G2 [U1 [U2 U3]]]]]].
  exists t2, sh2, gl2. split; [| auto]. rewrite put_put in G2. eapply goes_trans; [exact (does_goes _ _ _ _ _ _ _ _ D N) | exact G2].
Qed.

Lemma nth_error_after : forall A (pre : list A) x l, nth_error (pre ++ x :: l) (List.length pre) = Some x.
Proof. intros. rewrite nth_error_app2 by lia. rewrite Nat.sub_diag. reflexivity. Qed.
Lemma put_after : forall A (pre : list A) x y l, put (pre ++ x :: l) (List.length pre) y = pre ++ y :: l.
Proof. induction pre; intros; cbn; [reflexivity |]. f_equal. apply IHpre. Qed.

Lemma srun_all_ok : forall fuel stop as1 tn ash as2 ash' es, srun_all k S fuel m stop tn as1 ash = Some (as2, ash', es) ->
  (tn + List.length as1 <= sTh S)%nat ->
  forall pre ts sh cs cs' gl, List.length pre = tn -> Forall2 (th_ok S E) as1 ts -> sh_ok S E ash sh -> gl_ok S E cs gl -> appl es cs = Some cs' ->
    exists ts' sh' gl', goes k L c (mk_bst (pre ++ ts) sh gl) (mk_bst (pre ++ ts') sh' gl')
      /\ Forall2 (th_ok S E) as2 ts' /\ sh_ok S E ash' sh' /\ gl_ok S E cs' gl'.
Proof.
  intros fuel stop as1. induction as1 as [| a as1 IH]; intros tn ash as2 ash' es H Htn pre ts sh cs cs' gl Lp Ht Hs Hg A; cbn [srun_all] in H.
  - injection H as <- <- <-. cbn in A. injection A as <-. inversion Ht; subst. exists [], sh, gl. split; [apply goes_refl | auto].
  - destruct (srun k S fuel m stop tn a ash []) as [[[a1 ash1] e] |] eqn:R; cbn [ob] in H; [| discriminate H].
    destruct (srun_all k S fuel m stop (Datatypes.S tn) as1 ash1) as [[[as3 ash2] es2] |] eqn:R2; cbn [ob] in H; [| discriminate H].
    injection H as <- <- <-. cbn [List.length] in Htn. inversion Ht as [| x t l1 ts1 Hx Hl]; subst x l1 ts. clear Ht.
    assert (A' : match apps S E (c, tn) e cs with Some cs1 => appl es2 cs1 | None => None end = Some cs') by (destruct e; exact A).
    destruct (apps S E (c, tn) e cs) as [cs1 |] eqn:A1; [| discriminate A'].
    destruct (srun_ok _ _ _ _ _ _ _ _ _ R ltac:(lia)) as [e1 [Ee G]]. cbn in Ee. subst e1.
    destruct (G t sh cs cs1 gl (pre ++ t :: ts1) Hx Hs Hg A1) as [t1 [sh1 [gl1 [G1 [T1 [T2 T3]]]]]]; [subst tn; apply nth_error_after |].
    destruct (IH _ _ _ _ _ R2 ltac:(lia) (pre ++ [t1]) ts1 sh1 cs1 cs' gl1) as [ts2 [sh2 [gl2 [G2 [U1 [U2 U3]]]]]]; auto.
    { rewrite length_app. cbn. lia. }
    exists (t1 :: ts2), sh2, gl2. split; [| split; [constructor; auto | auto]].
    eapply goes_trans; [exact G1 |]. subst tn. rewrite put_after. rewrite <- !app_assoc in G2. exact G2.
Qed.
End Runs.

Lemma oall_ok : forall A B (f : A -> option B) l r, oall f l = Some r -> Forall2 (fun x y => f x = Some y) l r.
Proof.
  intros A B f. induction l as [| x l IH]; intros r H; cbn in H; [injection H as <-; constructor |].
  destruct (f x) eqn:F; cbn [ob] in H; [| discriminate]. destruct (oall f l); cbn [ob] in H; [| discriminate]. injection H as <-. constructor; auto.
Qed.
Lemma all_from : forall A B (f : A -> res B) l r, Forall2 (fun x y => f x = Ok y) l r -> all f l = Ok r.
Proof. intros A B f l r H. induction H as [| x y l r Hx _ IH]; cbn; [reflexivity |]. rewrite Hx, IH. reflexivity. Qed.
Lemma Forall2_compose : forall A B C (P : A -> B -> Prop) (Q : A -> C -> Prop) (R : B -> C -> Prop) l l1 l2,
  Forall2 P l l1 -> Forall2 Q l l2 -> (forall x y z, P x y -> Q x z -> R y z) -> Forall2 R l1 l2.
Proof.
  intros A B C P Q R l l1 l2 H. revert l2. induction H as [| x y l l1 Hx _ IH]; intros l2 H2 G; inversion H2; subst; constructor; eauto.
Qed.
Lemma Forall2_map_r : forall A B C (P : A -> C -> Prop) (f : B -> C) l r, Forall2 (fun x y => P x (f y)) l r -> Forall2 P l (map f r).
Proof. intros A B C P f l r H. induction H; cbn; constructor; auto. Qed.
Lemma Forall2_weak : forall A B (P Q : A -> B -> Prop) l r, (forall x y, P x y -> Q x y) -> Forall2 P l r -> Forall2 Q l r.
Proof. intros A B P Q l r H G. induction G; constructor; auto. Qed.
Lemma Forall2_len : forall A B (P : A -> B -> Prop) l r, Forall2 P l r -> List.length l = List.length r.
Proof. intros A B P l r H. induction H; cbn; auto. Qed.

Section Warps.
Variables (k : kernel) (S : shape) (E : env) (m : mode) (L : launch) (c : nat).
Hypothesis HS : shape_facts S.
Hypothesis HE : envok S E m.
Hypothesis HL : launch_facts S L c E.

Lemma fb_byte : forall b r J c0, 0 <= fb S E b r J c0 < 256.
Proof.
  intros b r J c0. unfold fb, gbyte. destruct (active S E b r J c0); [| lia].
  destruct (gm E (pbuf E (buf_of b) + (t_of E b + r) * sK S + koff E J + c0)) as [v |] eqn:G; [| lia]. exact (l_bytes _ _ _ _ HL _ _ G).
Qed.
Lemma evb_byte : forall x, 0 <= evb S E x < 256.
Proof. intros [b r j c0]. apply fb_byte. Qed.

(** The bytes of four come back from their word. *)
Lemma four_back : forall a b d e, 0 <= a < 256 -> 0 <= b < 256 -> 0 <= d < 256 -> 0 <= e < 256 -> to_bytes 4 (of_bytes [a; b; d; e]) = [a; b; d; e].
Proof.
  intros a b d e Ha Hb Hd He. cbn [of_bytes to_bytes].
  assert (P : forall x r, 0 <= x < 256 -> (x + 256 * r) mod 256 = x /\ (x + 256 * r) / 256 = r).
  { intros x r Hx. split; [rewrite (Z.mul_comm 256), Z.mod_add by lia; apply Z.mod_small; exact Hx |].
    rewrite (Z.mul_comm 256), Z.div_add by lia. rewrite Z.div_small by exact Hx. lia. }
  destruct (P a (b + 256 * (d + 256 * (e + 256 * 0))) Ha) as [-> ->]. destruct (P b (d + 256 * (e + 256 * 0)) Hb) as [-> ->].
  destruct (P d (e + 256 * 0) Hd) as [-> ->]. destruct (P e 0 He) as [-> _]. reflexivity.
Qed.

Lemma put4_ok : forall a t q f g a', th_ok S E a t -> sput4 a q f = Some a' ->
  (forall e v, (e < 4)%nat -> f e = Some v -> g e = ev32 S E v) -> th_ok S E a' (put4 t q g).
Proof.
  intros a t [[[q0 q1] q2] q3] f g a' Ht H G. unfold sput4 in H.
  destruct (f 0%nat) as [x |] eqn:F0; cbn [ob] in H; [| discriminate]. destruct (f 1%nat) as [y |] eqn:F1; cbn [ob] in H; [| discriminate].
  destruct (f 2%nat) as [z |] eqn:F2; cbn [ob] in H; [| discriminate]. destruct (f 3%nat) as [w |] eqn:F3; cbn [ob] in H; [| discriminate]. injection H as <-.
  unfold put4. rewrite (G 0%nat x ltac:(lia) F0), (G 1%nat y ltac:(lia) F1), (G 2%nat z ltac:(lia) F2), (G 3%nat w ltac:(lia) F3).
  destruct Ht as [H1 H2 H3 H4 H5 H6 H7 H8]. constructor; cbn; auto using put_ok.
Qed.

Lemma each_ok : forall as1 ts f g i as2, Forall2 (th_ok S E) as1 ts -> seach f i as1 = Some as2 ->
  (forall j a t a', nth_error as1 j = Some a -> nth_error ts j = Some t -> f (i + j)%nat a = Some a' -> th_ok S E a' (g (i + j)%nat t)) ->
  Forall2 (th_ok S E) as2 (each_lane g i ts).
Proof.
  intros as1 ts f g i as2 H. revert i as2. induction H as [| a t as1 ts Ha Hl IH]; intros i as2 R G; cbn [seach] in R; [injection R as <-; constructor |].
  destruct (f i a) as [a1 |] eqn:F; cbn [ob] in R; [| discriminate]. destruct (seach f (Datatypes.S i) as1) as [r1 |] eqn:F1; cbn [ob] in R; [| discriminate].
  injection R as <-. cbn [each_lane]. constructor.
  - pose proof (G 0%nat a t a1 eq_refl eq_refl) as G0. rewrite Nat.add_0_r in G0. exact (G0 F).
  - apply (IH _ _ F1). intros j a' t' a'' N1 N2 F2. replace (Datatypes.S i + j)%nat with (i + Datatypes.S j)%nat in * by lia. exact (G (Datatypes.S j) a' t' a'' N1 N2 F2).
Qed.

(* ------------------------------------------------------------------ *)
(** ** ldmatrix                                                        *)
(* ------------------------------------------------------------------ *)

Lemma sread_rows_ok : forall os first ash sh rows ash', sread_rows S first ash os = Some (rows, ash') -> sh_ok S E ash sh ->
  exists sh', read_rows L first sh (map (fun o => ev E VSH + o) os) = Ok (map (map (evb S E)) rows, sh') /\ sh_ok S E ash' sh'.
Proof.
  induction os as [| o os IH]; intros first ash sh rows ash' H Hs; cbn [sread_rows] in H.
  - injection H as <- <-. exists sh. split; [reflexivity | exact Hs].
  - destruct (o mod 16 =? 0) eqn:A; [| discriminate]. apply Z.eqb_eq in A.
    destruct (sread_n S first ash o 16) as [[vs ash1] |] eqn:R; cbn [ob fst snd] in H; [| discriminate].
    destruct (sread_rows S (Datatypes.S first) ash1 os) as [[rest ash2] |] eqn:R2; cbn [ob fst snd] in H; [| discriminate]. injection H as <- <-.
    destruct (sread_n_ok S E m L c HE HL _ _ _ _ _ _ _ R Hs) as [_ [sh1 [R3 Hs1]]]. destruct (IH _ _ _ _ _ R2 Hs1) as [sh2 [R4 Hs2]].
    exists sh2. split; [| exact Hs2]. cbn [map read_rows].
    assert (Al : aligned (ev E VSH + o) 16 = true).
    { unfold aligned. apply Z.eqb_eq. rewrite Z.add_mod by lia. rewrite (l_at16 _ _ _ _ HL), A. reflexivity. }
    rewrite Al, R3. cbn [fst snd]. rewrite R4. reflexivity.
Qed.

Lemma nth2_ok : forall rows p q x, nth2 rows p q = Some x -> nthz (nthl (map (map (evb S E)) rows) p) q = evb S E x.
Proof.
  intros rows p q x H. unfold nth2 in H. destruct (nth_error rows p) as [row |] eqn:R; cbn [ob] in H; [| discriminate].
  unfold nthl, nthz. rewrite (nth_error_nth (map (map (evb S E)) rows) p [] (map_nth_error _ _ _ R)). apply nth_error_nth, map_nth_error, H.
Qed.

Lemma ldmatrix_ok : forall first ats ts ash sh d a off ats' ash', swarp S m first ats ash (LdMatrix d a off) = Some (ats', ash') ->
  Forall2 (th_ok S E) ats ts -> sh_ok S E ash sh ->
  exists ts' sh', exec_warp L first ts sh (LdMatrix d a off) = Ok (ts', sh') /\ Forall2 (th_ok S E) ats' ts' /\ sh_ok S E ash' sh'.
Proof.
  intros first ats ts ash sh d a off ats' ash' H Ht Hs. cbn [swarp] in H.
  destruct (oall _ ats) as [os |] eqn:O; cbn [ob] in H; [| discriminate]. apply oall_ok in O.
  destruct (sread_rows S first ash os) as [[rows ash1] |] eqn:R; cbn [ob fst snd] in H; [| discriminate].
  destruct (seach _ 0 ats) as [ats1 |] eqn:F; cbn [ob] in H; [| discriminate]. injection H as <- <-.
  destruct (sread_rows_ok _ _ _ _ _ _ R Hs) as [sh1 [R1 Hs1]].
  exists (each_lane (fun l t => put4 t d (ldmatrix_reg (map (map (evb S E)) rows) l)) 0 ts), sh1.
  split; [| split; [| exact Hs1]].
  - cbn [exec_warp]. rewrite (all_from _ _ _ ts (map (fun o => ev E VSH + o) os)); [rewrite R1; reflexivity |].
    apply Forall2_map_r. refine (Forall2_compose _ _ _ _ _ _ _ _ _ Ht O _).
    intros x y o Hx Q. destruct (sget (srs x) a) as [v |] eqn:G; [| discriminate]. destruct v as [| v c0 | | | | |]; try discriminate.
    destruct v; try discriminate. destruct (in_smem S c0) eqn:I; [| discriminate]. injection Q as <-.
    rewrite (sget_ok _ _ _ _ _ _ _ (h_rs _ _ _ _ Hx) G). f_equal. cbn [ev32].
    unfold in_smem in I. rewrite andb_true_iff, Z.leb_le, Z.ltb_lt in I. pose proof (l_fits _ _ _ _ HL). pose proof (vsh_low S E m HE).
    rewrite u32_small by lia. lia.
  - apply (each_ok _ _ _ _ _ _ Ht F). intros j x t x' N1 N2 Q. cbn [Nat.add] in *.
    apply (put4_ok x t d (four_bytes rows j) _ x'); [| exact Q |].
    + clear - Ht N1 N2. revert j N1 N2. induction Ht as [| a t0 l l' Ha _ IH]; intros [| j] N1 N2; cbn in *; try discriminate; [injection N1 as <-; injection N2 as <-; exact Ha | exact (IH j N1 N2)].
    + intros e v _ Fb. unfold four_bytes in Fb.
      destruct (nth2 rows _ (_ + 0)) as [b0 |] eqn:N0'; cbn [ob] in Fb; [| discriminate]. destruct (nth2 rows _ (_ + 1)) as [b1 |] eqn:N1'; cbn [ob] in Fb; [| discriminate].
      destruct (nth2 rows _ (_ + 2)) as [b2 |] eqn:N2'; cbn [ob] in Fb; [| discriminate]. destruct (nth2 rows _ (_ + 3)) as [b3 |] eqn:N3'; cbn [ob] in Fb; [| discriminate].
      injection Fb as <-. unfold ldmatrix_reg. cbn [map ev32].
      rewrite (nth2_ok _ _ _ _ N0'), (nth2_ok _ _ _ _ N1'), (nth2_ok _ _ _ _ N2'), (nth2_ok _ _ _ _ N3'). reflexivity.
Qed.

(* ------------------------------------------------------------------ *)
(** ** mma                                                             *)
(* ------------------------------------------------------------------ *)

Definition se (x : sb) : Z := sbyte (evb S E x).

Lemma bytes_of_ok : forall a t n l, th_ok S E a t -> bytes_of (sget (srs a) n) = Some l ->
  exists z, get (rs t) n = Ok z /\ map sbyte (to_bytes 4 z) = map se l.
Proof.
  intros a t n l Ht H. destruct (sget (srs a) n) as [v |] eqn:G; [| discriminate]. cbn [bytes_of] in H.
  destruct v as [| | | | | l0 |]; try discriminate. destruct l0 as [| b0 [| b1 [| b2 [| b3 [| ]]]]]; try discriminate. injection H as <-.
  eexists. split; [exact (sget_ok _ _ _ _ _ _ _ (h_rs _ _ _ _ Ht) G) |]. cbn [ev32 map]. rewrite four_back by apply evb_byte. reflexivity.
Qed.
Lemma sbytes_ok : forall rgs a t l, th_ok S E a t -> sbytes a rgs = Some l ->
  exists zs, all (get (rs t)) rgs = Ok zs /\ lane_bytes zs = map se l.
Proof.
  induction rgs as [| r rgs IH]; intros a t l Ht H; unfold sbytes in H; cbn [oall] in H.
  - cbn in H. injection H as <-. exists []. split; reflexivity.
  - destruct (bytes_of (sget (srs a) r)) as [l1 |] eqn:B; cbn [ob] in H; [| discriminate].
    destruct (oall (fun r => bytes_of (sget (srs a) r)) rgs) as [l2 |] eqn:B2; cbn [ob] in H; [| discriminate]. injection H as <-.
    destruct (bytes_of_ok _ _ _ _ Ht B) as [z [G Z1]]. destruct (IH a t (List.concat l2) Ht) as [zs [G2 Z2]]; [unfold sbytes; rewrite B2; reflexivity |].
    exists (z :: zs). split; [cbn [all]; rewrite G, G2; reflexivity |]. unfold lane_bytes in *. cbn [flat_map List.concat]. rewrite map_app, Z1, Z2. reflexivity.
Qed.

Lemma lanes_ok : forall rgs ats ts lb, Forall2 (th_ok S E) ats ts -> oall (fun t => sbytes t rgs) ats = Some lb ->
  exists ra, all (fun t => all (get (rs t)) rgs) ts = Ok ra /\ map lane_bytes ra = map (map se) lb.
Proof.
  intros rgs ats ts lb H. revert lb. induction H as [| a t ats ts Ha _ IH]; intros lb O; cbn [oall] in O; [injection O as <-; exists []; split; reflexivity |].
  destruct (sbytes a rgs) as [l |] eqn:B; cbn [ob] in O; [| discriminate]. destruct (oall _ ats) as [lb1 |] eqn:B2; cbn [ob] in O; [| discriminate]. injection O as <-.
  destruct (sbytes_ok _ _ _ _ Ha B) as [zs [G1 G2]]. destruct (IH _ eq_refl) as [ra [G3 G4]].
  exists (zs :: ra). split; [cbn [all]; rewrite G1, G3; reflexivity | cbn [map]; rewrite G2, G4; reflexivity].
Qed.

Lemma nth2_se : forall lb p q x, nth2 lb p q = Some x -> nthz (nthl (map (map se) lb) p) q = se x.
Proof.
  intros lb p q x H. unfold nth2 in H. destruct (nth_error lb p) as [row |] eqn:R; cbn [ob] in H; [| discriminate].
  unfold nthl, nthz. rewrite (nth_error_nth (map (map se) lb) p [] (map_nth_error _ _ _ R)). apply nth_error_nth, map_nth_error, H.
Qed.

Lemma frag_ok : forall b f r h (g : nat -> Z), frag b f = Some (r, h) -> (forall x s, f x = Some s -> g x = se s) ->
  0 <= h /\ map g (seq 0 32) = map (fun i => sbyte (fb S E b r (ev E VIT) (32 * h + Z.of_nat i))) (seq 0 32).
Proof.
  intros b f r h g H G. unfold frag in H. destruct (f 0%nat) as [[b0 r0 j0 c0] |] eqn:F0; [| discriminate].
  destruct ((0 <=? c0 / 32) && forallb _ (seq 0 32)) eqn:Q; [| discriminate].
  assert (Er : r0 = r) by congruence. assert (Eh : c0 / 32 = h) by congruence. subst r0. rewrite Eh in Q. clear H Eh.
  rewrite andb_true_iff, Z.leb_le in Q. destruct Q as [Q0 Q]. split; [exact Q0 |]. apply map_ext_in. intros x Hx.
  rewrite forallb_forall in Q. specialize (Q x Hx). unfold is_by in Q. destruct (f x) as [s |] eqn:F; [| discriminate]. apply sb_eqb_eq in Q. subst s.
  rewrite (G x _ F). unfold se. cbn [evb]. rewrite Z.add_0_r. reflexivity.
Qed.

Lemma th_at : forall ats ts j a t, Forall2 (th_ok S E) ats ts -> nth_error ats j = Some a -> nth_error ts j = Some t -> th_ok S E a t.
Proof.
  intros ats ts j a t H. revert j. induction H as [| x y l l' Hx _ IH]; intros [| j] N1 N2; cbn in *; try discriminate; [injection N1 as <-; injection N2 as <-; exact Hx | exact (IH j N1 N2)].
Qed.

Lemma seach_all : forall f as1 i as2 j a, seach f i as1 = Some as2 -> nth_error as1 j = Some a -> exists a', f (i + j)%nat a = Some a'.
Proof.
  intros f. induction as1 as [| x as1 IH]; intros i as2 [| j] a H N; cbn in N; try discriminate; cbn [seach] in H;
    destruct (f i x) as [x1 |] eqn:F; cbn [ob] in H; try discriminate; destruct (seach f (Datatypes.S i) as1) as [r |] eqn:F1; cbn [ob] in H; try discriminate.
  - injection N as <-. rewrite Nat.add_0_r. eauto.
  - replace (i + Datatypes.S j)%nat with (Datatypes.S i + j)%nat by lia. exact (IH _ _ _ _ F1 N).
Qed.

Lemma sums_ok : forall (o : option v32) x y v rc row col, sums m o x y = Some v ->
  (forall r h, x = Some (r, h) -> 0 <= h /\ row = map (fun i => sbyte (fb S E false r (ev E VIT) (32 * h + Z.of_nat i))) (seq 0 32)) ->
  (forall n h, y = Some (n, h) -> 0 <= h /\ col = map (fun i => sbyte (fb S E true n (ev E VIT) (32 * h + Z.of_nat i))) (seq 0 32)) ->
  (forall w, o = Some w -> rc = ev32 S E w) -> u32 (rc + dot row col) = ev32 S E v.
Proof.
  intros o x y v rc row col H Hx Hy Ho. unfold sums in H.
  assert (Step : forall r n h, 0 <= h -> u32 (acc S E r n h + dotk S E r n (ev E VIT) h) = acc S E r n (h + 1)).
  { intros r n h Hh. unfold acc. rewrite u32_add_l. f_equal. replace (Z.to_nat (h + 1)) with (Datatypes.S (Z.to_nat h)) by lia.
    cbn [part]. rewrite Z2Nat.id by exact Hh. ring. }
  destruct o as [[z | | | | | | r n h] |]; try discriminate H.
  - destruct z; try discriminate H. destruct x as [[r h1] |]; try discriminate H. destruct h1; try discriminate H.
    destruct y as [[n h2] |]; try discriminate H. destruct h2; try discriminate H. destruct (m_it0 m) eqn:I0; [| discriminate H]. injection H as <-.
    destruct (Hx _ _ eq_refl) as [_ ->]. destruct (Hy _ _ eq_refl) as [_ ->]. rewrite (Ho _ eq_refl). cbn [ev32].
    pose proof (k_it0 _ _ _ HE I0) as It. pose proof (Step r n 0 ltac:(lia)) as St.
    assert (A0 : acc S E r n 0 = 0) by (unfold acc; rewrite It; reflexivity). rewrite A0 in St. exact St.
  - destruct x as [[r' h'] |]; try discriminate H. destruct y as [[n' h2] |]; try discriminate H.
    destruct ((r =? r') && (n =? n') && (h =? h') && (h =? h2)) eqn:Q; [| discriminate H]. injection H as <-.
    rewrite !andb_true_iff, !Z.eqb_eq in Q. destruct Q as [[[-> ->] ->] <-].
    destruct (Hx _ _ eq_refl) as [Hh ->]. destruct (Hy _ _ eq_refl) as [_ ->]. rewrite (Ho _ eq_refl). cbn [ev32]. apply Step, Hh.
Qed.

Lemma nth_map_seq : forall A (f : nat -> option A) n i x, nth i (map f (seq 0 n)) None = Some x -> (i < n)%nat /\ f i = Some x.
Proof.
  intros A f n i x H. destruct (Nat.lt_ge_cases i n) as [Hi | Hi].
  - split; [exact Hi |]. rewrite (nth_indep _ None (f 0%nat)) in H by (rewrite length_map, length_seq; exact Hi).
    rewrite map_nth, seq_nth in H by exact Hi. exact H.
  - rewrite nth_overflow in H by (rewrite length_map, length_seq; exact Hi). discriminate.
Qed.
Lemma nthl_map_seq : forall (f : nat -> list Z) n i, (i < n)%nat -> nthl (map f (seq 0 n)) i = f i.
Proof.
  intros f n i Hi. unfold nthl. rewrite (nth_indep _ [] (f 0%nat)) by (rewrite length_map, length_seq; exact Hi).
  rewrite map_nth, seq_nth by exact Hi. reflexivity.
Qed.

Lemma mma_ok : forall first ats ts ash sh d a b q ats' ash', swarp S m first ats ash (Mma d a b q) = Some (ats', ash') ->
  Forall2 (th_ok S E) ats ts -> sh_ok S E ash sh ->
  exists ts' sh', exec_warp L first ts sh (Mma d a b q) = Ok (ts', sh') /\ Forall2 (th_ok S E) ats' ts' /\ sh_ok S E ash' sh'.
Proof.
  intros first ats ts ash sh d [[[a1 a2] a3] a4] [b1 b2] q ats' ash' H Ht Hs. cbn [swarp] in H.
  destruct (oall (fun t => sbytes t [a1; a2; a3; a4]) ats) as [la |] eqn:Oa; cbn [ob] in H; [| discriminate].
  destruct (oall (fun t => sbytes t [b1; b2]) ats) as [lb |] eqn:Ob; cbn [ob] in H; [| discriminate].
  destruct (seach _ 0 ats) as [ats1 |] eqn:F; cbn [ob] in H; [| discriminate]. injection H as <- <-.
  destruct (lanes_ok _ _ _ _ Ht Oa) as [ra [Ra Ba]]. destruct (lanes_ok _ _ _ _ Ht Ob) as [rb [Rb Bb]].
  assert (Rc : exists rc, all (fun t => get4 t q) ts = Ok rc /\ forall j a, nth_error ats j = Some a -> forall e w, (e < 4)%nat -> sget (srs a) (qnth q e) = Some w -> nthz (nthl rc j) e = ev32 S E w).
  { assert (Al : forall j a, nth_error ats j = Some a -> forall e, (e < 4)%nat -> exists w, sget (srs a) (qnth q e) = Some w).
    { intros j a N e He. destruct (seach_all _ _ _ _ _ _ F N) as [a' Fa]. destruct d as [[[d0 d1] d2] d3]. unfold sput4 in Fa.
      assert (Sm : forall x y, (exists v, sums m (sget (srs a) (qnth q e)) x y = Some v) -> exists w, sget (srs a) (qnth q e) = Some w).
      { intros x y [v V]. destruct (sget (srs a) (qnth q e)); [eauto | discriminate V]. }
      repeat match type of Fa with ob ?z _ = Some _ => let Z := fresh "Z" in destruct z eqn:Z; cbn [ob] in Fa; [| discriminate Fa] end.
      destruct e as [| [| [| [| e]]]]; try lia; eapply Sm; eauto. }
    clear - Ht Al. induction Ht as [| a t ats ts Ha _ IH].
    - exists []. split; [reflexivity |]. intros [| j] a N; discriminate N.
    - destruct IH as [rc [R1 R2]]; [intros j a' N; exact (Al (Datatypes.S j) a' N) |].
      destruct (Al 0%nat a eq_refl 0%nat ltac:(lia)) as [w0 W0]. destruct (Al 0%nat a eq_refl 1%nat ltac:(lia)) as [w1 W1].
      destruct (Al 0%nat a eq_refl 2%nat ltac:(lia)) as [w2 W2]. destruct (Al 0%nat a eq_refl 3%nat ltac:(lia)) as [w3 W3].
      exists ([ev32 S E w0; ev32 S E w1; ev32 S E w2; ev32 S E w3] :: rc). split.
      + cbn [all]. rewrite R1. destruct q as [[[q0 q1] q2] q3]. cbn [get4 all qnth] in *.
        rewrite (sget_ok _ _ _ _ _ _ _ (h_rs _ _ _ _ Ha) W0), (sget_ok _ _ _ _ _ _ _ (h_rs _ _ _ _ Ha) W1), (sget_ok _ _ _ _ _ _ _ (h_rs _ _ _ _ Ha) W2), (sget_ok _ _ _ _ _ _ _ (h_rs _ _ _ _ Ha) W3). reflexivity.
      + intros [| j] a' N e w He G; [| exact (R2 j a' N e w He G)]. cbn in N. injection N as <-. unfold nthz, nthl. cbn [nth].
        destruct e as [| [| [| [| e]]]]; try lia; cbn [nth]; congruence. }
  destruct Rc as [rc [Rc Vc]].
  exists (each_lane (fun l t => put4 t d (mma_reg (a_rows ra) (b_cols rb) (nthl rc l) l)) 0 ts), sh. split; [| split; [| exact Hs]].
  - cbn [exec_warp]. change (fun t : thread => get4 t (a1, a2, a3, a4)) with (fun t : thread => all (get (rs t)) [a1; a2; a3; a4]).
    change (fun t : thread => get2 t (b1, b2)) with (fun t : thread => all (get (rs t)) [b1; b2]). rewrite Ra, Rb, Rc. reflexivity.
  - apply (each_ok _ _ _ _ _ _ Ht F). intros j x t x' N1 N2 Q. cbn [Nat.add] in *.
    apply (put4_ok x t d _ _ x' (th_at _ _ _ _ _ Ht N1 N2) Q). intros e v He Sv. unfold mma_reg.
    symmetry. symmetry. eapply sums_ok; [exact Sv | | | intros w Hw; exact (Vc j x N1 e w He Hw)].
    + intros r h Nr. destruct (nth_map_seq _ _ _ _ _ Nr) as [Hi Fr]. unfold a_rows. rewrite nthl_map_seq by exact Hi. rewrite Ba.
      apply (frag_ok _ _ _ _ _ Fr). intros y s Ns. unfold a_entry. exact (nth2_se _ _ _ _ Ns).
    + intros n h Nr. destruct (nth_map_seq _ _ _ _ _ Nr) as [Hi Fr]. unfold b_cols. rewrite nthl_map_seq by exact Hi. rewrite Bb.
      apply (frag_ok _ _ _ _ _ Fr). intros y s Ns. unfold b_entry. exact (nth2_se _ _ _ _ Ns).
Qed.

Lemma swarp_ok : forall first ats ts ash sh o ats' ash', swarp S m first ats ash o = Some (ats', ash') ->
  Forall2 (th_ok S E) ats ts -> sh_ok S E ash sh ->
  exists ts' sh', exec_warp L first ts sh o = Ok (ts', sh') /\ Forall2 (th_ok S E) ats' ts' /\ sh_ok S E ash' sh'.
Proof.
  intros first ats ts ash sh o ats' ash' H Ht Hs. destruct o; try discriminate H.
  - exact (ldmatrix_ok _ _ _ _ _ _ _ _ _ _ H Ht Hs).
  - exact (mma_ok _ _ _ _ _ _ _ _ _ _ _ H Ht Hs).
Qed.
End Warps.

Section Blocks.
Variables (k : kernel) (S : shape) (E : env) (m : mode) (L : launch) (c : nat).
Hypothesis HS : shape_facts S.
Hypothesis HE : envok S E m.
Hypothesis HL : launch_facts S L c E.

Lemma seach_len : forall f l i r, seach f i l = Some r -> List.length r = List.length l.
Proof.
  intros f. induction l as [| x l IH]; intros i r H; cbn [seach] in H; [injection H as <-; reflexivity |].
  destruct (f i x); cbn [ob] in H; [| discriminate]. destruct (seach f (Datatypes.S i) l) eqn:Q; cbn [ob] in H; [| discriminate].
  injection H as <-. cbn. f_equal. exact (IH _ _ Q).
Qed.
Lemma swarp_len : forall first ats ash o ats' ash', swarp S m first ats ash o = Some (ats', ash') -> List.length ats' = List.length ats.
Proof.
  intros first ats ash o ats' ash' H. destruct o; try discriminate H; cbn [swarp] in H.
  - destruct (oall _ ats); cbn [ob] in H; [| discriminate]. destruct (sread_rows _ _ _ _); cbn [ob] in H; [| discriminate].
    destruct (seach _ 0 ats) eqn:Q; cbn [ob] in H; [| discriminate]. injection H as <- _. exact (seach_len _ _ _ _ Q).
  - destruct a as [[[? ?] ?] ?]. destruct b as [? ?]. destruct (oall _ ats); cbn [ob] in H; [| discriminate]. destruct (oall _ ats); cbn [ob] in H; [| discriminate].
    destruct (seach _ 0 ats) eqn:Q; cbn [ob] in H; [| discriminate]. injection H as <- _. exact (seach_len _ _ _ _ Q).
Qed.

(** Every one of these threads is alive and at line [p]. *)
Definition all_at (p : nat) (ats : list sthread) : Prop := Forall (fun a => slive a = true /\ spc a = p) ats.
Lemma same_line_at : forall th0 ts, same_line th0 ts = true -> all_at (spc th0) ts.
Proof.
  intros th0 ts H. unfold same_line in H. rewrite forallb_forall in H. apply Forall_forall. intros a Ha. specialize (H a Ha).
  rewrite andb_true_iff, Nat.eqb_eq in H. exact H.
Qed.

Lemma common_ok : forall which ats ts p o, Forall2 (th_ok S E) ats ts -> all_at p ats -> ts <> [] -> nth_error (k_body k) p = Some (Ins Always o) ->
  kind_of o = which -> which <> OneThread -> common_op k which ts = Some o.
Proof.
  intros which ats ts p o Ht Ha Hn N K W. assert (A : Forall (fun t => live t = true /\ pc t = p) ts).
  { clear Hn. induction Ht as [| a t ats ts Hx _ IH]; [constructor |]. inversion Ha as [| x l [A1 A2] A3]; subst.
    constructor; [split; [rewrite (h_live _ _ _ _ Hx); exact A1 | exact (h_pc _ _ _ _ Hx)] | exact (IH A3)]. }
  destruct ts as [| t0 ts]; [congruence |]. cbn [common_op]. pose proof A as A'. inversion A' as [| x l [A1 A2] A3]; subst x l.
  assert (Lk : look k t0 = Runs o) by (unfold look; rewrite A1, A2, N; reflexivity). rewrite Lk, K.
  assert (F : forallb (fun t => live t && Nat.eqb (pc t) (pc t0)) (t0 :: ts) = true).
  { apply forallb_forall. intros t Hi. rewrite Forall_forall in A. destruct (A t Hi) as [-> ->]. rewrite A2, Nat.eqb_refl. reflexivity. }
  rewrite F. destruct which; [contradiction | reflexivity | reflexivity].
Qed.

Lemma Forall2_split : forall A B (P : A -> B -> Prop) n l r, Forall2 P l r -> Forall2 P (firstn n l) (firstn n r) /\ Forall2 P (skipn n l) (skipn n r).
Proof.
  intros A B P n l r H. revert n. induction H as [| x y l r Hx Hl IH]; intros [| n]; cbn; try (split; constructor; auto; fail).
  destruct (IH n) as [I1 I2]. split; [constructor; auto | exact I2].
Qed.
Lemma Forall_split : forall A (P : A -> Prop) n l, Forall P l -> Forall P (firstn n l) /\ Forall P (skipn n l).
Proof. intros A P n l H. rewrite <- (firstn_skipn n l) in H. apply Forall_app in H. exact H. Qed.

Lemma swarps_ok : forall p o, nth_error (k_body k) p = Some (Ins Always o) -> kind_of o = WarpWide ->
  forall n w ats ash ats' ash', swarps S n m (32 * w) ats ash o = Some (ats', ash') -> all_at p ats ->
  List.length ats' = List.length ats /\
  forall pre ts sh gl, List.length pre = (32 * w)%nat -> Forall2 (th_ok S E) ats ts -> sh_ok S E ash sh ->
    exists ts' sh', goes k L c (mk_bst (pre ++ ts) sh gl) (mk_bst (pre ++ ts') sh' gl) /\ Forall2 (th_ok S E) ats' ts' /\ sh_ok S E ash' sh'.
Proof.
  intros p o N K. induction n as [| n IH]; intros w ats ash ats' ash' H Ha; cbn [swarps] in H.
  - destruct ats; [| discriminate]. injection H as <- <-. split; [reflexivity |]. intros pre ts sh gl _ Ht Hs. inversion Ht; subst.
    exists [], sh. split; [apply goes_refl | auto].
  - destruct (Nat.eqb (List.length (firstn 32 ats)) 32) eqn:L32; [| discriminate]. apply Nat.eqb_eq in L32.
    destruct (swarp S m (32 * w) (firstn 32 ats) ash o) as [[a1 ash1] |] eqn:W; cbn [ob fst snd] in H; [| discriminate].
    destruct (swarps S n m (32 * w + 32) (skipn 32 ats) ash1 o) as [[a2 ash2] |] eqn:W2; cbn [ob fst snd] in H; [| discriminate]. injection H as <- <-.
    replace (32 * w + 32)%nat with (32 * (w + 1))%nat in W2 by lia. destruct (Forall_split _ _ 32 _ Ha) as [Ha1 Ha2].
    destruct (IH _ _ _ _ _ W2 Ha2) as [Ln2 R2]. pose proof (swarp_len _ _ _ _ _ _ W) as Ln1. split.
    { rewrite length_app, Ln2, Ln1, <- length_app, firstn_skipn. reflexivity. }
    intros pre ts sh gl Lp Ht Hs. destruct (Forall2_split _ _ _ 32 _ _ Ht) as [Ht1 Ht2].
    destruct (swarp_ok S E m L c HE HL _ _ _ _ _ _ _ _ W Ht1 Hs) as [t1 [sh1 [X [T1 S1]]]].
    pose proof (Forall2_len _ _ _ _ _ T1) as Lt1. pose proof (Forall2_len _ _ _ _ _ Ht1) as Lt.
    destruct (R2 (pre ++ t1) (skipn 32 ts) sh1 gl) as [t2 [sh2 [G2 [T2 S2]]]]; [rewrite length_app; lia | exact Ht2 | exact S1 |].
    exists (t1 ++ t2), sh2. split; [| split; [apply Forall2_app; assumption | exact S2]].
    eapply goes_trans; [| rewrite app_assoc; exact G2]. rewrite <- app_assoc. apply (goes_act _ _ _ (AWarp c w)).
    intros M H G. cbn [b_ts b_sh b_gl] in *. cbn [act]. rewrite H. cbn [threads smem].
    assert (Wo : warp_of w (pre ++ ts) = firstn 32 ts).
    { unfold warp_of. rewrite skipn_app, skipn_all2 by lia. rewrite Lp, Nat.sub_diag. reflexivity. }
    rewrite Wo. rewrite (common_ok WarpWide _ _ p o Ht1 Ha1) by (try congruence; intros Q0; rewrite Q0, L32 in Lt; discriminate Lt).
    rewrite <- Lt, L32. cbn [Nat.eqb negb]. rewrite X, G. unfold put_warp. rewrite firstn_app, firstn_all2 by lia. rewrite Lp, Nat.sub_diag. cbn [firstn].
    rewrite app_nil_r, skipn_app, skipn_all2 by lia. replace (32 * w + 32 - List.length pre)%nat with 32%nat by lia. reflexivity.
Qed.

Lemma settle_ok : forall ash sh, sh_ok S E ash sh -> sh_ok S E (tmap ssettle ash) (tmap settle sh).
Proof.
  intros ash sh H o Ho. specialize (H o Ho). unfold sat, at_sh in *. rewrite !tget_tmap.
  destruct (tget (key o) ash) as [a |]; destruct (tget (key (ev E VSH + o)) sh) as [d |]; cbn [option_map];
    [destruct a, d; cbn in *; try contradiction; intuition | destruct a; cbn in *; try contradiction; intuition | destruct d; cbn in *; try contradiction; intuition | exact H].
Qed.

Lemma srun_all_len : forall fuel stop as1 tn ash as2 ash' es, srun_all k S fuel m stop tn as1 ash = Some (as2, ash', es) -> List.length as2 = List.length as1.
Proof.
  intros fuel stop. induction as1 as [| a as1 IH]; intros tn ash as2 ash' es H; cbn [srun_all] in H; [injection H as <- _ _; reflexivity |].
  destruct (srun k S fuel m stop tn a ash []) as [[[a1 ash1] e] |]; cbn [ob] in H; [| discriminate H].
  destruct (srun_all k S fuel m stop (Datatypes.S tn) as1 ash1) as [[[as3 ash2] es2] |] eqn:R; cbn [ob] in H; [| discriminate H].
  injection H as <- _ _. cbn. f_equal. exact (IH _ _ _ _ _ R).
Qed.

Lemma nexts_ok : forall ats ts, Forall2 (th_ok S E) ats ts -> Forall2 (th_ok S E) (map snext ats) (map next ts).
Proof. intros ats ts H. induction H; cbn [map]; constructor; auto using next_ok. Qed.

Lemma brun_ok : forall fuel stop rounds b b' es, brun k S rounds fuel m stop b = Some (b', es) -> List.length (sts b) = sTh S ->
  List.length (sts b') = sTh S /\ stopped stop (sts b') = true /\
  forall u cs cs', bl_ok S E b cs u -> appl S E c es cs = Some cs' -> exists u', goes k L c u u' /\ bl_ok S E b' cs' u'.
Proof.
  intros fuel stop. induction rounds as [| n IH]; intros b b' es H Ln; [discriminate H |]. cbn [brun] in H.
  destruct (srun_all k S fuel m stop 0 (sts b) (ssh b)) as [[[ts ash] e] |] eqn:R; cbn [ob] in H; [| discriminate].
  pose proof (srun_all_len _ _ _ _ _ _ _ _ R) as Lt.
  assert (First : forall u cs cs1, bl_ok S E b cs u -> appl S E c e cs = Some cs1 -> exists u1, goes k L c u u1 /\ bl_ok S E (mk_sblock ts ash) cs1 u1).
  { intros u cs cs1 [O1 O2 O3] A. destruct u as [uts ush ugl]. cbn [b_ts b_sh b_gl] in *.
    destruct (srun_all_ok k S E m L c HS HE HL _ _ _ _ _ _ _ _ R ltac:(lia) [] uts ush cs cs1 ugl eq_refl O1 O2 O3 A) as [t1 [sh1 [gl1 [G [T1 [T2 T3]]]]]].
    exists (mk_bst t1 sh1 gl1). split; [exact G | constructor; assumption]. }
  destruct (stopped stop ts) eqn:St.
  - injection H as <- <-. split; [cbn; lia | split; [exact St | exact First]].
  - destruct ts as [| th0 ts]; [discriminate |]. destruct (sop k th0) as [o |] eqn:So; cbn [ob] in H; [| discriminate].
    destruct (same_line th0 (th0 :: ts)) eqn:Sl; [| discriminate]. apply same_line_at in Sl.
    unfold sop in So. destruct (nth_error (k_body k) (spc th0)) as [[g o1 | |] |] eqn:N; try discriminate. destruct g; try discriminate.
    assert (Ko : o1 = o /\ kind_of o <> OneThread) by (destruct (kind_of o1) eqn:Q; try discriminate; injection So as <-; split; [reflexivity | congruence | reflexivity | congruence]).
    destruct Ko as [-> Ko].
    assert (Mid : exists b1, (match kind_of o with BlockWide => Some (mk_sblock (map snext (th0 :: ts)) (tmap ssettle ash))
          | _ => ob (swarps S (sTh S / 32) m 0 (th0 :: ts) ash o) (fun r => Some (mk_sblock (fst r) (snd r))) end) = Some b1
        /\ ob (brun k S n fuel m stop b1) (fun r2 => Some (fst r2, e ++ snd r2)) = Some (b', es)).
    { match type of H with ob ?x _ = _ => destruct x as [b1 |] eqn:Q; cbn [ob] in H; [| discriminate] end. exists b1. split; [reflexivity | exact H]. }
    clear H. destruct Mid as [b1 [Q H]]. destruct (brun k S n fuel m stop b1) as [[b2 e2] |] eqn:R2; cbn [ob fst snd] in H; [| discriminate]. injection H as <- <-.
    assert (Second : List.length (sts b1) = sTh S /\ forall u cs, bl_ok S E (mk_sblock (th0 :: ts) ash) cs u -> exists u1, goes k L c u u1 /\ bl_ok S E b1 cs u1).
    { destruct (kind_of o) eqn:K; [contradiction | |].
      - destruct (swarps S (sTh S / 32) m 0 (th0 :: ts) ash o) as [[a1 ash1] |] eqn:W; cbn [ob fst snd] in Q; [| discriminate]. injection Q as <-.
        destruct (swarps_ok _ _ N K _ 0%nat _ _ _ _ W Sl) as [Lw G]. split; [cbn [sts]; lia |]. intros [uts ush ugl] cs [O1 O2 O3]. cbn [b_ts b_sh b_gl sts ssh] in *.
        destruct (G [] uts ush ugl eq_refl O1 O2) as [t1 [sh1 [G1 [T1 T2]]]]. exists (mk_bst t1 sh1 ugl). split; [exact G1 | constructor; assumption].
      - injection Q as <-. split; [cbn [sts List.length] in *; change (List.length (map snext (th0 :: ts)) = sTh S); rewrite length_map; cbn [List.length]; lia |]. intros [uts ush ugl] cs [O1 O2 O3]. cbn [b_ts b_sh b_gl sts ssh] in *.
        exists (mk_bst (map next uts) (tmap settle ush) ugl). split.
        + apply (goes_act _ _ _ (ABlock c)). intros M H G. cbn [b_ts b_sh b_gl] in *. cbn [act]. rewrite H. cbn [threads smem].
          rewrite (common_ok BlockWide _ _ _ o O1 Sl) by (first [exact K | exact N | discriminate | destruct uts; [inversion O1 | discriminate]]). rewrite G. reflexivity.
        + constructor; cbn [b_ts b_sh b_gl sts ssh]; [| apply settle_ok; exact O2 | exact O3].
          exact (nexts_ok _ _ O1). }
    destruct Second as [L1 Second]. destruct (IH _ _ _ R2 L1) as [Lb [Sb G2]]. split; [exact Lb | split; [exact Sb |]].
    intros u cs cs' O A. rewrite appl_app in A. destruct (appl S E c e cs) as [cs1 |] eqn:A1; [| discriminate].
    destruct (First _ _ _ O A1) as [u1 [G1 O1]]. destruct (Second _ _ O1) as [u2 [G3 O2]]. destruct (G2 _ _ _ O2 A) as [u3 [G4 O3]].
    exists u3. split; [| exact O3]. eapply goes_trans; [exact G1 | eapply goes_trans; [exact G3 | exact G4]].
Qed.

Lemma sfirst_ok : forall b b', sfirst k S m b = Some b' -> List.length (sts b') = List.length (sts b) /\
  forall u cs, bl_ok S E b cs u -> exists u', goes k L c u u' /\ bl_ok S E b' cs u'.
Proof.
  intros b b' H. unfold sfirst in H. destruct (oall _ (sts b)) as [ts |] eqn:O; cbn [ob] in H; [| discriminate]. injection H as <-. apply oall_ok in O. cbn [sts].
  split; [symmetry; exact (Forall2_len _ _ _ _ _ O) |]. intros [uts ush ugl] cs [O1 O2 O3]. cbn [b_ts b_sh b_gl ssh] in *.
  assert (P : forall as1 as2, Forall2 (fun th y => match sstep k S m 0 th (ssh b) with Own (Some (th', _, _)) => match nth_error (k_body k) (spc th) with Some (Label _) => Some th' | _ => None end | _ => None end = Some y) as1 as2 ->
    forall pre uts, Forall2 (th_ok S E) as1 uts -> exists uts', goes k L c (mk_bst (pre ++ uts) ush ugl) (mk_bst (pre ++ uts') ush ugl) /\ Forall2 (th_ok S E) as2 uts').
  { intros as1 as2 F. induction F as [| a a' as1 as2 Fa _ IH]; intros pre uts1 Hu; inversion Hu; subst.
    - exists []. split; [apply goes_refl | constructor].
    - rename y into t. rename l' into uts2. destruct (IH (pre ++ [next t]) uts2 H3) as [uts3 [G T]].
      assert (Lb : slive a = true /\ (exists l, nth_error (k_body k) (spc a) = Some (Label l)) /\ a' = snext a).
      { unfold sstep in Fa. destruct (slive a); cbn [negb] in Fa; [| discriminate]. destruct (nth_error (k_body k) (spc a)) as [[g o | l | n] |] eqn:N; try discriminate.
        - exfalso. match type of Fa with match ?x with _ => _ end = _ => destruct x as [[[[? ?] ?] |] | |] end; discriminate.
        - injection Fa as <-. eauto. }
      destruct Lb as [Lv [[l N] ->]]. exists (next t :: uts3). split; [| constructor; [apply next_ok; exact H1 | exact T]].
      eapply goes_trans; [| rewrite <- !app_assoc in G; exact G].
      replace (pre ++ [next t] ++ uts2) with (put (pre ++ t :: uts2) (List.length pre) (next t)) by (rewrite put_after; reflexivity).
      apply (does_goes k L c (List.length pre) t ush ugl); [| apply nth_error_after]. left. unfold look.
      rewrite (h_live _ _ _ _ H1), Lv, (h_pc _ _ _ _ H1), N. auto. }
  destruct (P _ _ O [] uts O1) as [uts' [G T]]. exists (mk_bst uts' ush ugl). split; [exact G | constructor; assumption].
Qed.

Lemma piece_ok : forall rounds fuel stop b b' es, piece k S rounds fuel m stop b = Some (b', es) -> List.length (sts b) = sTh S ->
  List.length (sts b') = sTh S /\ stopped stop (sts b') = true /\
  forall u cs cs', bl_ok S E b cs u -> appl S E c es cs = Some cs' -> exists u', goes k L c u u' /\ bl_ok S E b' cs' u'.
Proof.
  intros rounds fuel stop b b' es H Ln. unfold piece in H. destruct (sfirst k S m b) as [b1 |] eqn:F; cbn [ob] in H; [| discriminate].
  destruct (sfirst_ok _ _ F) as [L1 G1]. destruct (brun_ok _ _ _ _ _ _ H ltac:(lia)) as [L2 [St G2]]. split; [exact L2 | split; [exact St |]].
  intros u cs cs' O A. destruct (G1 _ _ O) as [u1 [X1 O1]]. destruct (G2 _ _ _ O1 A) as [u2 [X2 O2]]. exists u2. split; [| exact O2].
  eapply goes_trans; eassumption.
Qed.
End Blocks.

Lemma list_eqb_2 : forall A (f : A -> A -> bool) a b, list_eqb f a b = true -> Forall2 (fun x y => f x y = true) a b.
Proof.
  intros A f. induction a as [| x a IH]; intros [| y b] H; try discriminate; [constructor |].
  cbn in H. rewrite andb_true_iff in H. destruct H. constructor; auto.
Qed.
Lemma orel_through : forall A B (f : A -> B) (g : option A -> option A -> bool) l1 l2 r,
  (forall x y b, g x y = true -> orel f x b -> orel f y b) -> list_eqb g l1 l2 = true -> Forall2 (orel f) l1 r -> Forall2 (orel f) l2 r.
Proof.
  intros A B f g l1 l2 r G H. apply list_eqb_2 in H. revert r. induction H as [| x y l1 l2 Hx _ IH]; intros r R; inversion R; subst; constructor; eauto.
Qed.
Lemma ole_orel : forall A B (f : A -> B) (le : A -> A -> bool), (forall x y, le x y = true -> f x = f y) ->
  forall x y b, ole le x y = true -> orel f x b -> orel f y b.
Proof.
  intros A B f le G [x |] [y |] b H R; cbn in *; try exact Logic.I; try discriminate H. rewrite <- (G _ _ H). exact R.
Qed.

Section Less.
Variables (S : shape) (E : env) (m : mode).
Hypothesis HE : envok S E m.

Lemma v32_le_ok : forall x y, v32_le m x y = true -> ev32 S E x = ev32 S E y.
Proof.
  intros x y H.
  assert (Az : forall r n, m_it0 m = true -> 0 = acc S E r n 0).
  { intros r n I0. unfold acc. rewrite (k_it0 _ _ _ HE I0). reflexivity. }
  assert (Cz : forall z y, match y with C b => z =? b | _ => false end = true -> ev32 S E (C z) = ev32 S E y).
  { intros z [b | | | | | |] Q; try discriminate Q. apply Z.eqb_eq in Q. subst. reflexivity. }
  assert (Lz : forall v c0 y, match y with L v' c' => var_eqb v v' && (c0 =? c') | _ => false end = true -> ev32 S E (L v c0) = ev32 S E y).
  { intros v c0 [| v' c' | | | | |] Q; try discriminate Q. rewrite andb_true_iff in Q. destruct Q as [Q1 Q2]. apply var_eqb_eq in Q1. apply Z.eqb_eq in Q2. subst. reflexivity. }
  destruct x as [z | v c0 | e | j c0 | l | l | r n h].
  - destruct z as [| p | p]; [| exact (Cz _ y H) | exact (Cz _ y H)].
    destruct y as [b | v c0 | | | | | r n h]; try discriminate H; [exact (Cz 0 (C b) H) | |].
    + destruct v; try discriminate H. destruct c0; try discriminate H. cbn. rewrite (k_it0 _ _ _ HE H). reflexivity.
    + destruct h; try discriminate H. exact (Az r n H).
  - destruct v; try exact (Lz _ _ y H). destruct c0; try exact (Lz _ _ y H).
    destruct y as [| v' c' | | | | |]; try discriminate H. destruct v'; try (apply Lz; exact H). destruct c'; try (apply Lz; exact H).
    cbn. rewrite (k_first _ _ _ HE H). reflexivity.
  - destruct y; try discriminate H. cbn [v32_le] in H. apply expr_eqb_eq in H. subst. reflexivity.
  - destruct y; try discriminate H. cbn [v32_le] in H. rewrite andb_true_iff, !Z.eqb_eq in H. destruct H as [-> ->]. reflexivity.
  - destruct y; try discriminate H. cbn [v32_le] in H. apply (list_eqb_eq _ _ atom_eqb_eq) in H. subst. reflexivity.
  - destruct y; try discriminate H. cbn [v32_le] in H. apply (list_eqb_eq _ _ sb_eqb_eq) in H. subst. reflexivity.
  - destruct y; try discriminate H. cbn [v32_le] in H. rewrite !andb_true_iff, !Z.eqb_eq in H. destruct H as [[-> ->] ->]. reflexivity.
Qed.

Lemma oeqb_eq : forall A (f : A -> A -> bool), (forall x y, f x y = true -> x = y) -> forall a b, oeqb f a b = true -> a = b.
Proof. intros A f G [x |] [y |] H; try discriminate; [f_equal; exact (G _ _ H) | reflexivity]. Qed.
Lemma buf_eqb_eq : forall a b, buf_eqb a b = true -> a = b.
Proof. intros [] [] H; try discriminate; reflexivity. Qed.
Lemma v64_le_ok : forall x y, v64_le x y = true -> ev64 E x = ev64 E y.
Proof.
  intros [b tm tn j c0 |] [b' tm' tn' j' c' |] H; try discriminate; [| reflexivity]. cbn in H. rewrite !andb_true_iff in H.
  destruct H as [[[[H1 H2] H3] H4] H5]. apply (oeqb_eq _ _ buf_eqb_eq) in H1. apply Z.eqb_eq in H2, H3, H5.
  apply (oeqb_eq _ Z.eqb (fun x y => proj1 (Z.eqb_eq x y))) in H4. subst. reflexivity.
Qed.
Lemma vp_le_ok : forall x y, vp_le x y = true -> evp S E x = evp S E y.
Proof.
  intros [a | l] [b | l'] H; try discriminate; cbn in H; [apply eqb_prop in H; subst; reflexivity |].
  apply (list_eqb_eq _ _ atom_eqb_eq) in H. subst. reflexivity.
Qed.
Lemma fl_eqb_eq : forall a b, fl_eqb a b = true -> a = b.
Proof.
  intros [[g o] l] [[g' o'] l'] H. cbn in H. rewrite !andb_true_iff in H. destruct H as [[H1 H2] H3].
  apply Nat.eqb_eq in H1. apply Z.eqb_eq in H2. apply (list_eqb_eq _ _ sb_eqb_eq) in H3. subst. reflexivity.
Qed.

Lemma sth_le_ok : forall a b t, sth_le m a b = true -> th_ok S E a t -> th_ok S E b t.
Proof.
  intros a b t H Ht. unfold sth_le in H. rewrite !andb_true_iff in H. destruct H as [[[[[[H1 H2] H3] H4] H5] H6] H7].
  apply eqb_prop in H1. apply Nat.eqb_eq in H2, H6. apply (list_eqb_eq _ _ fl_eqb_eq) in H7. destruct Ht as [T1 T2 T3 T4 T5 T6 T7 T8].
  constructor; try congruence.
  - exact (orel_through _ _ _ _ _ _ _ (ole_orel _ _ _ _ v32_le_ok) H3 T3).
  - exact (orel_through _ _ _ _ _ _ _ (ole_orel _ _ _ _ v64_le_ok) H4 T4).
  - exact (orel_through _ _ _ _ _ _ _ (ole_orel _ _ _ _ vp_le_ok) H5 T5).
Qed.

Lemma cell_le_ok : forall a b c0, cell_le a b = true -> cell_ok S E a c0 -> cell_ok S E b c0.
Proof.
  intros [| v w r] [| v' w' r'] c0 H Hc; try discriminate H; [exact Hc |]. destruct c0 as [| x w0 r0]; [destruct Hc |]. destruct Hc as [H1 [-> ->]].
  cbn in H. rewrite !andb_true_iff in H. destruct H as [[Q1 Q2] Q3]. apply (oeqb_eq _ _ (fun x y => proj1 (Nat.eqb_eq x y))) in Q2. subst w'.
  split; [| split; [reflexivity |]].
  - apply (ole_orel _ _ _ _ (fun x y Q => f_equal (evb S E) (sb_eqb_eq x y Q)) _ _ _ Q1 H1).
  - destruct r, r'; try discriminate Q3; try reflexivity. cbn in Q3. apply Nat.eqb_eq in Q3. subst. reflexivity.
Qed.
Lemma tle_leaf_ok : forall a p, tle_leaf a = true -> cell_le (ocell (tget p a)) old = true.
Proof.
  induction a as [| l IHl o r IHr]; intros p H; [destruct p; reflexivity |]. cbn in H. rewrite !andb_true_iff in H. destruct H as [[H1 H2] H3].
  destruct p; cbn [tget]; auto.
Qed.
Lemma leaf_tle_ok : forall a p, leaf_tle a = true -> cell_le old (ocell (tget p a)) = true.
Proof.
  induction a as [| l IHl o r IHr]; intros p H; [destruct p; reflexivity |]. cbn in H. rewrite !andb_true_iff in H. destruct H as [[H1 H2] H3].
  destruct p; cbn [tget]; auto.
Qed.
Lemma tle_ok : forall a b p, tle a b = true -> cell_le (ocell (tget p a)) (ocell (tget p b)) = true.
Proof.
  induction a as [| l IHl o r IHr]; intros b p H.
  - cbn [tle] in H. rewrite tget_leaf. exact (leaf_tle_ok _ _ H).
  - destruct b as [| l' o' r']; [rewrite tget_leaf; exact (tle_leaf_ok _ _ H) |].
    cbn [tle] in H. rewrite !andb_true_iff in H. destruct H as [[H1 H2] H3]. destruct p; cbn [tget]; auto.
Qed.

Lemma sle_ok : forall a b cs u, sle m a b = true -> bl_ok S E a cs u -> bl_ok S E b cs u.
Proof.
  intros a b cs u H [O1 O2 O3]. unfold sle in H. rewrite andb_true_iff in H. destruct H as [H1 H2]. constructor; [| | exact O3].
  - apply list_eqb_2 in H1. clear - H1 O1 HE. revert O1. generalize (b_ts u). induction H1 as [| x y l1 l2 Hx _ IH]; intros ts O1; inversion O1; subst; constructor; auto.
    eapply sth_le_ok; eassumption.
  - intros o Ho. apply (cell_le_ok (sat (ssh a) o)); [exact (tle_ok _ _ _ H2) | exact (O2 o Ho)].
Qed.
Lemma sle_len : forall a b, sle m a b = true -> List.length (sts a) = List.length (sts b).
Proof. intros a b H. unfold sle in H. rewrite andb_true_iff in H. destruct H as [H1 _]. apply list_eqb_2 in H1. exact (Forall2_len _ _ _ _ _ H1). Qed.
End Less.

(* ------------------------------------------------------------------ *)
(** ** The same machine seen from the next K tile, or the next tile    *)
(* ------------------------------------------------------------------ *)

Lemma shifted : forall A B (f g : A -> B) (h : A -> option A) l r, (forall x y, h x = Some y -> g y = f x) ->
  Forall2 (orel f) l r -> Forall2 (orel g) (map (fun o => ob o h) l) r.
Proof.
  intros A B f g h l r G H. induction H as [| [x |] b l r Hx _ IH]; cbn [map ob]; [constructor | |]; (constructor; [| exact IH]).
  - destruct (h x) as [y |] eqn:Q; [| exact Logic.I]. cbn in *. rewrite (G _ _ Q). exact Hx.
  - exact Logic.I.
Qed.

Section KTile.
Variables (S : shape) (E : env) (d : nat).
Hypothesis It : 0 <= ev E VIT.

(** One K tile on, [d] copy groups later. *)
Definition k_next : env :=
  mk_env (fun v => match v with VIT => ev E VIT + 1 | _ => ev E v end) (pbuf E) (gm E) (cb E + d).

Lemma k_part : forall r n J h, part S k_next r n J h = part S E r n J h.
Proof. intros. induction h; [reflexivity |]. cbn [part]. rewrite IHh. reflexivity. Qed.
Lemma k_total : forall r n i, total S k_next r n i = total S E r n i.
Proof. intros. induction i; [reflexivity |]. cbn [total]. rewrite IHi, k_part. reflexivity. Qed.
Lemma k_koff : forall J, koff k_next J = koff E J. Proof. reflexivity. Qed.
Lemma k_evb : forall x, evb S k_next (back1 x) = evb S E x.
Proof. intros [b r j c0]. cbn [back1 evb]. replace (ev k_next VIT + (j - 1)) with (ev E VIT + j) by (change (ev k_next VIT) with (ev E VIT + 1); ring). reflexivity. Qed.

Lemma k32_ok : forall x y, k32 S x = Some y -> ev32 S k_next y = ev32 S E x.
Proof.
  intros x y H. destruct x as [z | v c0 | e | j c0 | l | l | r n h]; cbn [k32] in H; try discriminate H.
  - injection H as <-. reflexivity.
  - destruct v; injection H as <-; try reflexivity. cbn. f_equal. ring.
  - injection H as <-. cbn [ev32]. rewrite k_koff. replace (ev k_next VIT + (j - 1)) with (ev E VIT + j) by (change (ev k_next VIT) with (ev E VIT + 1); ring). reflexivity.
  - injection H as <-. cbn [ev32]. rewrite map_map. f_equal. apply map_ext. exact k_evb.
  - destruct (h * 32 =? sCK S) eqn:Q; [| discriminate H]. apply Z.eqb_eq in Q. injection H as <-. cbn [ev32]. unfold acc. rewrite k_part, k_total.
    change (ev k_next VIT) with (ev E VIT + 1). replace (Z.to_nat (ev E VIT + 1)) with (Datatypes.S (Z.to_nat (ev E VIT))) by lia.
    cbn [total part]. rewrite Z2Nat.id by exact It. rewrite <- Q, Z.div_mul by lia. rewrite Z.add_0_r. reflexivity.
Qed.
Lemma k64_ok : forall x y, k64 x = Some y -> ev64 k_next y = ev64 E x.
Proof.
  intros [b tm tn [j |] c0 |] y H; injection H as <-; cbn [ev64 option_map oz]; try reflexivity.
  rewrite k_koff. replace (ev k_next VIT + (j - 1)) with (ev E VIT + j) by (change (ev k_next VIT) with (ev E VIT + 1); ring). reflexivity.
Qed.
Lemma kpr_ok : forall x y, kpr x = Some y -> evp S k_next y = evp S E x.
Proof.
  intros [b | l] y H; cbn [kpr] in H; [injection H as <-; reflexivity |]. destruct (forallb _ l) eqn:F; [| discriminate H]. injection H as <-. cbn [evp].
  rewrite forallb_forall in F. induction l as [| a l IH]; [reflexivity |]. cbn [forallb]. rewrite IH by (intros x Hx; apply F; right; exact Hx).
  specialize (F a (or_introl eq_refl)). destruct a as [| | v c0 lim |]; try discriminate F. destruct v; try discriminate F; reflexivity.
Qed.

Lemma kshift_ok : forall b b2 cs u, kshift S d b = Some b2 -> bl_ok S E b cs u -> bl_ok S k_next b2 cs u.
Proof.
  intros b b2 cs u H [O1 O2 O3]. unfold kshift in H. destruct (oall (kth S d) (sts b)) as [ts |] eqn:O; cbn [ob] in H; [| discriminate]. injection H as <-.
  apply oall_ok in O. constructor; cbn [sts ssh].
  - refine (Forall2_compose _ _ _ _ _ _ _ _ _ O O1 _). intros a a' t Q [T1 T2 T3 T4 T5 T6 T7 T8]. unfold kth in Q.
    destruct (Nat.leb d (scm a) && forallb (fun f => Nat.leb d (fst (fst f))) (sfl a)) eqn:G; [| discriminate Q]. injection Q as <-.
    rewrite andb_true_iff, Nat.leb_le in G. destruct G as [G1 G2]. rewrite forallb_forall in G2. constructor; cbn [slive spc srs srds sps scm sfl]; auto.
    + exact (shifted _ _ _ _ _ _ _ k32_ok T3).
    + exact (shifted _ _ _ _ _ _ _ k64_ok T4).
    + exact (shifted _ _ _ _ _ _ _ kpr_ok T5).
    + cbn [k_next cb]. lia.
    + rewrite T7, map_map. apply map_ext_in. intros [[g o] l] Hi. specialize (G2 _ Hi). cbn [fst] in G2. apply Nat.leb_le in G2.
      cbn [fl_ev k_next cb ev]. rewrite map_map. f_equal; [f_equal; lia | apply map_ext; intros x; symmetry; exact (k_evb x)].
    + apply Forall_forall. intros f Hf. apply in_map_iff in Hf. destruct Hf as [[[g o] l] [<- Hi]]. cbn. rewrite Forall_forall in T8. exact (T8 _ Hi).
  - intros o Ho. specialize (O2 o Ho). unfold sat in *. rewrite tget_tmap. change (at_sh k_next (b_sh u) o) with (at_sh E (b_sh u) o).
    destruct (tget (key o) (ssh b)) as [a |]; cbn [option_map]; [| exact O2]. destruct a as [| [v |] w r]; destruct (at_sh E (b_sh u) o); cbn in *; try exact O2.
    destruct O2 as [Q1 Q2]. split; [rewrite k_evb; exact Q1 | exact Q2].
  - destruct O3. constructor; assumption.
Qed.
End KTile.

Lemma kshift_len : forall S d b b2, kshift S d b = Some b2 -> List.length (sts b2) = List.length (sts b).
Proof.
  intros S d b b2 H. unfold kshift in H. destruct (oall (kth S d) (sts b)) as [ts |] eqn:O; cbn [ob] in H; [| discriminate]. injection H as <-.
  apply oall_ok in O. symmetry. exact (Forall2_len _ _ _ _ _ O).
Qed.
Lemma tshift_len : forall d b b2, tshift d b = Some b2 -> List.length (sts b2) = List.length (sts b).
Proof.
  intros d b b2 H. unfold tshift in H. destruct (oall (tth d) (sts b)) as [ts |] eqn:O; cbn [ob] in H; [| discriminate]. injection H as <-.
  apply oall_ok in O. symmetry. exact (Forall2_len _ _ _ _ _ O).
Qed.

Section NextTile.
Variables (S : shape) (E E' : env) (d : nat).
Hypothesis Same : forall v, tile_free v = true -> ev E' v = ev E v.
Hypothesis NextT : ev E' VT = ev E VTNX.
Hypothesis Pb : pbuf E' = pbuf E.
Hypothesis Gm : gm E' = gm E.
Hypothesis Cb : cb E' = (cb E + d)%nat.

Lemma t32_ok : forall x y, t32 x = Some y -> ev32 S E' y = ev32 S E x.
Proof.
  intros x y H. destruct x as [z | v c0 | | | | |]; cbn [t32] in H; try discriminate H; [injection H as <-; reflexivity |].
  assert (G : (if tile_free v then Some (L v c0) else None) = Some y -> ev32 S E' y = ev32 S E (L v c0)).
  { intros Q. destruct (tile_free v) eqn:F; [| discriminate Q]. injection Q as <-. cbn. rewrite (Same v F). reflexivity. }
  destruct v; try exact (G H). destruct c0; try exact (G H). injection H as <-. cbn. rewrite NextT. reflexivity.
Qed.
Lemma t64_ok : forall x y, t64 x = Some y -> ev64 E' y = ev64 E x.
Proof.
  intros [b tm tn j c0 |] y H; cbn [t64] in H.
  - destruct tm; try discriminate H. destruct tn; try discriminate H. destruct j; try discriminate H. injection H as <-. cbn [ev64 option_map oz]. rewrite Pb. reflexivity.
  - injection H as <-. cbn [ev64]. rewrite !Same by reflexivity. reflexivity.
Qed.
Lemma tpr_ok : forall x y, tpr x = Some y -> evp S E' y = evp S E x.
Proof.
  intros [b | l] y H; cbn [tpr] in H; [injection H as <-; reflexivity |]. destruct (forallb _ l) eqn:F; [| discriminate H]. injection H as <-. cbn [evp].
  rewrite forallb_forall in F. induction l as [| a l IH]; [reflexivity |]. cbn [forallb]. rewrite IH by (intros x Hx; apply F; right; exact Hx).
  specialize (F a (or_introl eq_refl)). destruct a as [| | v c0 lim |]; try discriminate F. cbn [eva]. rewrite (Same v F). reflexivity.
Qed.

Lemma tshift_ok : forall b b2 cs u, tshift d b = Some b2 -> bl_ok S E b cs u -> bl_ok S E' b2 cs u.
Proof.
  intros b b2 cs u H [O1 O2 O3]. unfold tshift in H. destruct (oall (tth d) (sts b)) as [ts |] eqn:O; cbn [ob] in H; [| discriminate]. injection H as <-.
  apply oall_ok in O. constructor; cbn [sts ssh].
  - refine (Forall2_compose _ _ _ _ _ _ _ _ _ O O1 _). intros a a' t Q [T1 T2 T3 T4 T5 T6 T7 T8]. unfold tth in Q.
    destruct (sfl a) as [| f fl] eqn:Fl; [| discriminate Q]. destruct (Nat.leb d (scm a)) eqn:G; [| discriminate Q]. injection Q as <-. apply Nat.leb_le in G.
    constructor; cbn [slive spc srs srds sps scm sfl]; auto.
    + exact (shifted _ _ _ _ _ _ _ t32_ok T3).
    + exact (shifted _ _ _ _ _ _ _ t64_ok T4).
    + exact (shifted _ _ _ _ _ _ _ tpr_ok T5).
    + rewrite Cb. lia.
  - intros o Ho. specialize (O2 o Ho). unfold sat in *. rewrite tget_tmap. replace (at_sh E' (b_sh u) o) with (at_sh E (b_sh u) o) by (unfold at_sh; rewrite (Same VSH eq_refl); reflexivity).
    destruct (tget (key o) (ssh b)) as [a |]; cbn [option_map]; [| exact O2]. destruct a as [| v w r]; destruct (at_sh E (b_sh u) o); cbn in *; try exact O2.
    destruct O2 as [_ Q2]. split; [exact Logic.I | exact Q2].
  - destruct O3 as [G1 G2 G3]. constructor; [| | exact G3].
    + intros a Ha Hn. apply G1; [exact Ha |]. unfold in_c in *. rewrite Pb in Hn. exact Hn.
    + intros i j Hi Hj. rewrite Pb. exact (G2 i j Hi Hj).
Qed.
End NextTile.

Definition zseq (n : Z) : list Z := map Z.of_nat (seq 0 (Z.to_nat n)).
Lemma in_zseq : forall n x, In x (zseq n) <-> 0 <= x < n.
Proof.
  intros n x. unfold zseq. rewrite in_map_iff. split.
  - intros [i [<- H]]. apply in_seq in H. lia.
  - intros H. exists (Z.to_nat x). split; [lia |]. apply in_seq. lia.
Qed.
Lemma zseq_len : forall n, 0 <= n -> Z.of_nat (List.length (zseq n)) = n.
Proof. intros n H. unfold zseq. rewrite length_map, length_seq. lia. Qed.

Section Tile.
Variables (S : shape) (E : env) (c : nat).
Hypothesis HS : shape_facts S.
Hypothesis HT : tile_facts S E.

Definition in_t (r n : Z) : Prop := 0 <= r < sCM S /\ 0 <= n < sCN S.
Lemma in_tile_ok : forall r n, in_tile S (r, n) = true -> in_t r n.
Proof. intros r n H. unfold in_tile in H. rewrite !andb_true_iff, !Z.leb_le, !Z.ltb_lt in H. unfold in_t. lia. Qed.

Lemma distinct_ok : forall l seen, distinct S seen l = true -> forallb (in_tile S) l = true ->
  NoDup l /\ forall r n, In (r, n) l -> tget (key (r * sCN S + n)) seen = None.
Proof.
  pose proof (p_CN _ HS) as Np. induction l as [| [r n] l IH]; intros seen H F; [split; [constructor | intros r n []] |].
  cbn [distinct] in H. cbn [forallb] in F. rewrite andb_true_iff in F. destruct F as [F1 F2]. apply in_tile_ok in F1. destruct F1 as [R1 N1].
  destruct (tget (key (r * sCN S + n)) seen) eqn:G; [discriminate |]. destruct (IH _ H F2) as [D1 D2].
  assert (Fr : ~ In (r, n) l) by (intros I; specialize (D2 r n I); rewrite tget_tset_same in D2; discriminate).
  split; [constructor; assumption |]. intros r' n' [Q | I]; [injection Q as <- <-; exact G |].
  specialize (D2 r' n' I). rewrite forallb_forall in F2. pose proof (in_tile_ok _ _ (F2 _ I)) as [R2 N2].
  rewrite tget_other in D2; [exact D2 | nia | nia |]. intros Q. apply Fr.
  assert (r' = r) by nia. subst r'. assert (n' = n) by nia. subst n'. exact I.
Qed.

(** What a write leaves in a word. *)
Definition wrote (i v : Z) (w w' : cword) : Prop :=
  if ev E VNZ =? 1 then exists who, w' = Stored who v
  else w' = Added (u32 (match w with Added z => z | _ => c0 E i end + v)).
Definition may (w : cword) : Prop := if ev E VNZ =? 1 then w = Fresh else match w with Stored _ _ => False | _ => True end.

Lemma word_inj : forall r n r' n', in_t r n -> in_t r' n' -> act_out S E r n = true -> act_out S E r' n' = true ->
  word_no S E r n = word_no S E r' n' -> r = r' /\ n = n'.
Proof.
  intros r n r' n' [R N] [R' N'] A A' H. unfold act_out in *. rewrite andb_true_iff, !Z.ltb_lt in *. unfold word_no in H.
  pose proof (tm_low _ _ HT). pose proof (tn_low _ _ HT). assert (ev E VTM + r = ev E VTM + r') by nia. split; nia.
Qed.

Definition hits (l : list (Z * Z)) (i : Z) : Prop := exists r n, In (r, n) l /\ act_out S E r n = true /\ i = word_no S E r n.
Definition done_on (l : list (Z * Z)) (cs cs' : Z -> cword) : Prop :=
  (forall r n, In (r, n) l -> act_out S E r n = true -> wrote (word_no S E r n) (acc S E r n 0) (cs (word_no S E r n)) (cs' (word_no S E r n)))
  /\ (forall i, ~ hits l i -> cs' i = cs i).

Lemma apps_tile : forall who l cs, NoDup l -> forallb (in_tile S) l = true ->
  (forall r n, In (r, n) l -> act_out S E r n = true -> may (cs (word_no S E r n))) ->
  exists cs', apps S E who l cs = Some cs' /\ done_on l cs cs'.
Proof.
  intros who. induction l as [| [r n] l IH]; intros cs D F M.
  - exists cs. split; [reflexivity | split; [intros r n [] | reflexivity]].
  - inversion D as [| x l' Nin D']; subst x l'. cbn [forallb] in F. rewrite andb_true_iff in F. destruct F as [F1 F2]. pose proof (in_tile_ok _ _ F1) as It.
    destruct (act_out S E r n) eqn:A.
    + pose proof (M r n (or_introl eq_refl) A) as M0.
      assert (St : exists w', app1 S E who (r, n) cs = Some (updc cs (word_no S E r n) w') /\ wrote (word_no S E r n) (acc S E r n 0) (cs (word_no S E r n)) w').
      { unfold app1, wrote, may in *. rewrite A. destruct (ev E VNZ =? 1).
        - rewrite M0. eexists. split; [reflexivity | eauto].
        - destruct (cs (word_no S E r n)) as [| | z]; [eexists; split; reflexivity | destruct M0 | eexists; split; reflexivity]. }
      destruct St as [w' [St W]].
      assert (Off : forall r' n', In (r', n') l -> act_out S E r' n' = true -> word_no S E r' n' <> word_no S E r n).
      { intros r' n' I A' Q. rewrite forallb_forall in F2. destruct (word_inj r' n' r n (in_tile_ok _ _ (F2 _ I)) It A' A Q) as [-> ->]. exact (Nin I). }
      destruct (IH (updc cs (word_no S E r n) w') D' F2) as [cs' [R [R1 R2]]].
      { intros r' n' I A'. unfold updc. destruct (Z.eqb_spec (word_no S E r' n') (word_no S E r n)) as [Q | Q]; [destruct (Off r' n' I A' Q) |]. apply M; [right; exact I | exact A']. }
      exists cs'. split; [cbn [apps]; rewrite St; exact R |]. split.
      * intros r' n' [Q | I] A'.
        -- injection Q as <- <-. rewrite R2; [unfold updc; rewrite Z.eqb_refl; exact W |]. intros [r2 [n2 [I [A2 Q]]]]. exact (Off r2 n2 I A2 (eq_sym Q)).
        -- specialize (R1 r' n' I A'). unfold updc in R1. destruct (Z.eqb_spec (word_no S E r' n') (word_no S E r n)) as [Q | Q]; [destruct (Off r' n' I A' Q) | exact R1].
      * intros i Hi. rewrite R2; [| intros [r2 [n2 [I Q]]]; apply Hi; exists r2, n2; split; [right; exact I | exact Q]].
        unfold updc. destruct (Z.eqb_spec i (word_no S E r n)) as [Q | Q]; [| reflexivity]. destruct Hi. exists r, n. split; [left; reflexivity | auto].
    + destruct (IH cs D' F2) as [cs' [R [R1 R2]]]; [intros r' n' I A'; apply M; [right; exact I | exact A'] |].
      exists cs'. split; [cbn [apps app1]; rewrite A; exact R |]. split.
      * intros r' n' [Q | I] A'; [injection Q as <- <-; congruence | exact (R1 r' n' I A')].
      * intros i Hi. apply R2. intros [r2 [n2 [I Q]]]. apply Hi. exists r2, n2. split; [right; exact I | exact Q].
Qed.

Lemma appl_tile : forall es cs, NoDup (flat_map snd es) -> forallb (in_tile S) (flat_map snd es) = true ->
  (forall r n, In (r, n) (flat_map snd es) -> act_out S E r n = true -> may (cs (word_no S E r n))) ->
  exists cs', appl S E c es cs = Some cs' /\ done_on (flat_map snd es) cs cs'.
Proof.
  induction es as [| [t e] es IH]; intros cs D F M.
  - exists cs. split; [reflexivity | split; [intros r n [] | reflexivity]].
  - cbn [flat_map snd] in *. rewrite forallb_app, andb_true_iff in F. destruct F as [F1 F2].
    assert (Dj : NoDup e /\ NoDup (flat_map snd es) /\ forall x, In x e -> ~ In x (flat_map snd es)).
    { clear - D. induction e as [| x e IHe]; [split; [constructor | split; [exact D | intros x []]] |]. cbn in D. inversion D as [| y l N D']; subst.
      destruct (IHe D') as [I1 [I2 I3]]. split; [constructor; [intros I; apply N, in_or_app; left; exact I | exact I1] | split; [exact I2 |]].
      intros y [<- | I]; [intros I; apply N, in_or_app; right; exact I | exact (I3 y I)]. }
    destruct Dj as [D1 [D2 D3]].
    destruct (apps_tile (c, t) e cs D1 F1) as [cs1 [R1 [W1 U1]]]; [intros r n I A; apply M; [apply in_or_app; left; exact I | exact A] |].
    rewrite forallb_forall in F1. pose proof F2 as F2'. rewrite forallb_forall in F2'.
    assert (Off : forall r n, In (r, n) (flat_map snd es) -> act_out S E r n = true -> ~ hits e (word_no S E r n)).
    { intros r n I A [r2 [n2 [I2 [A2 Q]]]]. destruct (word_inj r n r2 n2 (in_tile_ok _ _ (F2' _ I)) (in_tile_ok _ _ (F1 _ I2)) A A2 Q) as [-> ->]. exact (D3 _ I2 I). }
    destruct (IH cs1 D2 F2) as [cs2 [R2 [W2 U2]]]; [intros r n I A; rewrite (U1 _ (Off r n I A)); apply M; [apply in_or_app; right; exact I | exact A] |].
    exists cs2. split; [cbn [appl]; rewrite R1; exact R2 |]. split.
    + intros r n I A. apply in_app_or in I. destruct I as [I | I].
      * rewrite U2; [exact (W1 r n I A) |]. intros [r2 [n2 [I2 [A2 Q]]]].
        destruct (word_inj r n r2 n2 (in_tile_ok _ _ (F1 _ I)) (in_tile_ok _ _ (F2' _ I2)) A A2 Q) as [-> ->]. exact (D3 _ I I2).
      * specialize (W2 r n I A). rewrite (U1 _ (Off r n I A)) in W2. exact W2.
    + intros i Hi. rewrite U2, U1; [reflexivity | |]; intros [r2 [n2 [I Q]]]; apply Hi; exists r2, n2; (split; [apply in_or_app; auto | exact Q]).
Qed.

(** The words the kernel's writes cover are all the words there can be. *)
Lemma once_each_all : forall es, once_each S es = true ->
  NoDup (flat_map snd es) /\ forallb (in_tile S) (flat_map snd es) = true
  /\ forall r n, in_t r n -> act_out S E r n = true -> In (r, n) (flat_map snd es).
Proof.
  intros es H. unfold once_each in H. rewrite !andb_true_iff, Z.eqb_eq in H. destruct H as [[F D] W].
  destruct (distinct_ok _ _ D F) as [Nd _]. split; [exact Nd | split; [exact F |]]. intros r n [R N] A.
  set (l := flat_map snd es) in *. clearbody l. pose proof (p_CM _ HS) as P1. pose proof (p_CN _ HS) as P2. pose proof (p_M _ HS) as P3. pose proof (p_N _ HS) as P4.
  set (m' := if sTM S =? 1 then Z.min (sM S) (sCM S) else sCM S). set (n' := if sTN S =? 1 then Z.min (sN S) (sCN S) else sCN S).
  assert (Pm : 0 < m') by (unfold m'; destruct (sTM S =? 1); lia). assert (Pn : 0 < n') by (unfold n'; destruct (sTN S =? 1); lia).
  set (all := list_prod (zseq m') (zseq n')).
  assert (Sub : incl (filter (possible S) l) all).
  { intros [x y] I. apply filter_In in I. destruct I as [I P]. rewrite forallb_forall in F. destruct (in_tile_ok _ _ (F _ I)) as [X Y].
    unfold possible in P. rewrite andb_true_iff, !orb_true_iff, !negb_true_iff, !Z.ltb_lt in P. destruct P as [Q1 Q2]. apply in_prod; apply in_zseq.
    - unfold m'. destruct (sTM S =? 1); [destruct Q1; [discriminate | lia] | lia].
    - unfold n'. destruct (sTN S =? 1); [destruct Q2; [discriminate | lia] | lia]. }
  assert (Len : (List.length all <= List.length (filter (possible S) l))%nat).
  { unfold all. rewrite length_prod. apply Nat2Z.inj_le. rewrite Nat2Z.inj_mul, !zseq_len by lia. rewrite W. unfold words. fold m' n'. lia. }
  pose proof (NoDup_length_incl (NoDup_filter _ Nd) Len Sub) as Back.
  assert (Ia : In (r, n) all).
  { unfold act_out in A. rewrite andb_true_iff, !Z.ltb_lt in A. destruct A as [A1 A2].
    pose proof (tm_low _ _ HT). pose proof (tn_low _ _ HT). apply in_prod; apply in_zseq.
    - unfold m'. destruct (sTM S =? 1); lia.
    - unfold n'. destruct (sTN S =? 1); lia. }
  apply Back in Ia. apply filter_In in Ia. exact (proj1 Ia).
Qed.

(** One tile's writes: each word of it that is in the matrix once, no other. *)
Theorem a_tile_once : forall es cs, once_each S es = true ->
  (forall r n, in_t r n -> act_out S E r n = true -> may (cs (word_no S E r n))) ->
  exists cs', appl S E c es cs = Some cs'
    /\ (forall r n, in_t r n -> act_out S E r n = true -> wrote (word_no S E r n) (acc S E r n 0) (cs (word_no S E r n)) (cs' (word_no S E r n)))
    /\ (forall i, (forall r n, in_t r n -> act_out S E r n = true -> i <> word_no S E r n) -> cs' i = cs i).
Proof.
  intros es cs H M. destruct (once_each_all _ H) as [Nd [F Al]]. pose proof F as F'. rewrite forallb_forall in F'.
  destruct (appl_tile es cs Nd F) as [cs' [R [W U]]]; [intros r n I A; apply M; [exact (in_tile_ok _ _ (F' _ I)) | exact A] |].
  exists cs'. split; [exact R | split; [intros r n It A; exact (W r n (Al r n It A) A) |]].
  intros i Hi. apply U. intros [r [n [I [A Q]]]]. exact (Hi r n (in_tile_ok _ _ (F' _ I)) A Q).
Qed.
End Tile.

Print Assumptions sexec_ok.
Print Assumptions swarp_ok.
Print Assumptions piece_ok.
Print Assumptions sle_ok.
Print Assumptions kshift_ok.
Print Assumptions tshift_ok.
Print Assumptions a_tile_once.
