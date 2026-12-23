(** * Every order of a launch gives the same answer

    [PtxBlock.v] says what one step of a launch does, and lets the steps come
    in any order.  [PtxBlock.run_launch] is ONE order, made to be run.  This
    file proves that one order is enough, for every kernel [PtxBlock.v] can
    express and every launch:

      [every_order_gives_the_answer]: if [run_launch] gives an answer, then in
      EVERY order no step faults, the launch is never stuck before its end, it
      ends after the same number of steps, and every byte of global memory is
      what [run_launch] says.

    A race is a fault in [PtxBlock.v].  So this also says that the one order
    finds every race: a kernel whose threads race in some order is refused by
    [run_launch] too.  Running a launch in Coq is then a proof about all of its
    orders, and [Int8GemmPtxRuns.v] says so for the emitted int8 GEMM.

    ** How

    - What an instruction does to memory is written as a program of single
      accesses ([prim], [prog]), and shown to be what [PtxBlock.act] does
      ([exec_is_its_program], [warp_is_its_program],
      [an_action_is_its_program]).
    - Two accesses of different threads change places: either order gives the
      same values and the same memory, or both orders fault ([prim_comm]).
      This is where each rule of [PtxBlock.v] about races is used.  It passes
      from accesses to programs ([prog_comm]) and to steps
      ([two_steps_change_places], [a_fault_stays]).
    - One rule is about what a thread may not see rather than about order: the
      bytes of a copy that no wait has covered are marked, and no byte is under
      two copies ([good]).  Every step keeps that ([good_at_every_step]).
    - Then, by induction on the length of the one run that ended well: any
      other first step leads to a machine with a run one step shorter to the
      same end ([one_run_decides]).

    "The same machine" ([meq]) is the same threads and the same cell at every
    address.  The trees that hold the cells may differ in shape.

    ** What this does not say

    - Nothing about a kernel [run_launch] refuses.  It may still be right on a
      GPU; the rules are on the safe side.
    - Nothing new about hardware.  That each instruction does what
      [PtxBlock.act] says, and that a launch without these races behaves as if
      each step were one whole step, stays trusted (see [PtxBlock.v]).
    - Nothing about launches nobody ran.  For a kernel at every launch, the one
      good order has to be shown for every launch.  [PtxBlockLaunch.v] does
      that for the int8 GEMMs; it is not in this file.

    Used by: [Int8GemmPtxRuns.v], [PtxBlockLaunch.v].
    Gates:  tests/proofs_are_checked.rs *)

From Stdlib Require Import ZArith List String Bool Lia Arith Permutation.
Require Import PtxBlock.
Import ListNotations.
Local Open Scope Z_scope.

(* ------------------------------------------------------------------ *)
(** ** The memory of a launch, and when two are the same              *)
(* ------------------------------------------------------------------ *)

(** Every block's shared bytes, and the global bytes. *)
Definition mem : Type := ((nat -> tree scell) * tree gcell)%type.

Definition upd (f : nat -> tree scell) (c : nat) (t : tree scell) : nat -> tree scell :=
  fun d => if Nat.eqb d c then t else f d.

(** The same cell at every address; the trees that hold them may differ. *)
Definition mem_eq (s s' : mem) : Prop :=
  (forall c p, tget p (fst s c) = tget p (fst s' c)) /\ (forall p, tget p (snd s) = tget p (snd s')).

Lemma mem_eq_refl : forall s, mem_eq s s.
Proof. split; reflexivity. Qed.
Lemma mem_eq_sym : forall s s', mem_eq s s' -> mem_eq s' s.
Proof. intros s s' [H1 H2]. split; intros; symmetry; auto. Qed.
Lemma mem_eq_trans : forall a b c, mem_eq a b -> mem_eq b c -> mem_eq a c.
Proof.
  intros a b c [H1 H2] [H3 H4]. split; intros.
  - rewrite H1. apply H3.
  - rewrite H2. apply H4.
Qed.

Lemma tget_tset : forall A (p q : positive) (v : A) t,
  tget p (tset q v t) = if Pos.eqb p q then Some v else tget p t.
Proof.
  intros. destruct (Pos.eqb_spec p q) as [-> | H].
  - apply tget_tset_same.
  - apply tget_tset_other. exact H.
Qed.

Lemma upd_same : forall f c t, upd f c t c = t.
Proof. intros. unfold upd. rewrite Nat.eqb_refl. reflexivity. Qed.
Lemma upd_other : forall f c d t, d <> c -> upd f c t d = f d.
Proof. intros. unfold upd. destruct (Nat.eqb_spec d c); congruence. Qed.

Definition is_bad {A} (r : res A) : Prop := match r with Ok _ => False | Bad _ => True end.

(** Two results are the same: the same value over the same memory, or both a
    fault (the reasons given may differ). *)
Definition rsame {A} (r r' : res (A * mem)) : Prop :=
  match r, r' with
  | Ok (x, s), Ok (y, s') => x = y /\ mem_eq s s'
  | Bad _, Bad _ => True
  | _, _ => False
  end.

Lemma rsame_refl : forall A (r : res (A * mem)), rsame r r.
Proof. intros A [[x s] | w]; simpl; auto using mem_eq_refl. Qed.
Lemma rsame_sym : forall A (r r' : res (A * mem)), rsame r r' -> rsame r' r.
Proof. intros A [[x s] | w] [[y s'] | w']; simpl; auto. intros [-> H]. auto using mem_eq_sym. Qed.
Lemma rsame_trans : forall A (a b c : res (A * mem)), rsame a b -> rsame b c -> rsame a c.
Proof.
  intros A [[x s] | w] [[y s'] | w'] [[z s''] | w'']; simpl; try tauto.
  intros [-> H] [-> H']. split; [reflexivity | eapply mem_eq_trans; eauto].
Qed.

(* ------------------------------------------------------------------ *)
(** ** What an instruction does to memory, access by access           *)
(* ------------------------------------------------------------------ *)

(** One access: thread [t] of block [c] reads a shared byte, or starts a copy
    onto it; its copies land; any thread reads a global byte; [who] stores one;
    an atomic add on a word; a block's barrier. *)
Inductive prim :=
| PRead (c t : nat) (a : Z)
| PCopy (c t : nat) (a : Z)
| PLand (c t : nat) (done : nat -> bool) (fl : list (nat * Z * list Z))
| PGet (a : Z)
| PPut (who : nat * nat) (a v : Z)
| PAdd (a x : Z)
| PSettle (c : nat).

Definition prun (L : launch) (p : prim) (s : mem) : res (Z * mem) :=
  match p with
  | PRead c t a =>
      do r <- read_shared L t (fst s c) a; Ok (fst r, (upd (fst s) c (snd r), snd s))
  | PCopy c t a =>
      do sh <- start_copy L t (fst s c) a; Ok (0, (upd (fst s) c sh, snd s))
  | PLand c t done fl =>
      Ok (0, (upd (fst s) c (fst (land_flight t done (fst s c) fl)), snd s))
  | PGet a => do r <- read_global L (snd s) a; Ok (fst r, (fst s, snd r))
  | PPut who a v => do g <- store_global L who (snd s) a v; Ok (0, (fst s, g))
  | PAdd a x =>
      need aligned a 4 else "an atomic add that is not aligned";
      do bs <- added_bytes L (snd s) a 4;
      Ok (0, (fst s, put_added (snd s) a (to_bytes 4 (u32 (of_bytes bs + x)))))
  | PSettle c => Ok (0, (upd (fst s) c (tmap settle (fst s c)), snd s))
  end.

(** A program of accesses: each may depend on what the ones before it read. *)
Inductive prog (A : Type) := Ret (x : A) | Fail (w : string) | Do (p : prim) (k : Z -> prog A).
Arguments Ret {A} x.
Arguments Fail {A} w.
Arguments Do {A} p k.

Fixpoint run {A} (L : launch) (p : prog A) (s : mem) : res (A * mem) :=
  match p with
  | Ret x => Ok (x, s)
  | Fail w => Bad w
  | Do q k => match prun L q s with Ok (z, s') => run L (k z) s' | Bad w => Bad w end
  end.

Fixpoint pbind {A B} (p : prog A) (f : A -> prog B) : prog B :=
  match p with
  | Ret x => f x
  | Fail w => Fail w
  | Do q k => Do q (fun z => pbind (k z) f)
  end.

Lemma run_pbind : forall A B L (p : prog A) (f : A -> prog B) s,
  run L (pbind p f) s = match run L p s with Ok (x, s') => run L (f x) s' | Bad w => Bad w end.
Proof.
  induction p as [x | w | q k IH]; intros f s; simpl; try reflexivity.
  destruct (prun L q s) as [[z s'] | w]; [apply IH | reflexivity].
Qed.

(* ------------------------------------------------------------------ *)
(** ** Bytes written side by side                                      *)
(* ------------------------------------------------------------------ *)

(** The byte that a run of bytes from address [a] on puts at key [p]. *)
Fixpoint byte_at (a : Z) (bs : list Z) (p : positive) : option Z :=
  match bs with
  | [] => None
  | b :: rest => if Pos.eqb p (key a) then Some b else byte_at (a + 1) rest p
  end.

Lemma byte_at_key : forall bs a x, 0 <= a -> 0 <= x ->
  byte_at a bs (key x) = if (a <=? x) && (x <? a + Z.of_nat (List.length bs))
                         then nth_error bs (Z.to_nat (x - a)) else None.
Proof.
  induction bs as [| b bs IH]; intros a x Ha Hx; cbn [byte_at List.length].
  - destruct (Z.leb_spec a x), (Z.ltb_spec x (a + Z.of_nat 0)); simpl; try reflexivity; lia.
  - destruct (Pos.eqb_spec (key x) (key a)) as [E | E].
    + apply key_is_the_address in E; [| lia | lia]. subst x.
      rewrite Z.sub_diag. replace (a <=? a) with true by (symmetry; apply Z.leb_le; lia).
      replace (a <? a + Z.of_nat (S (List.length bs))) with true by (symmetry; apply Z.ltb_lt; lia).
      reflexivity.
    + assert (x <> a) by (intros ->; auto).
      rewrite IH by lia.
      destruct (Z.leb_spec (a + 1) x), (Z.leb_spec a x); try lia; cbn [andb]; try reflexivity.
      replace (a + 1 + Z.of_nat (List.length bs)) with (a + Z.of_nat (S (List.length bs))) by lia.
      destruct (x <? a + Z.of_nat (S (List.length bs))); [| reflexivity].
      replace (Z.to_nat (x - a)) with (S (Z.to_nat (x - (a + 1)))) by lia. reflexivity.
Qed.

(** Every key is the key of an address. *)
Definition addr (p : positive) : Z := Z.pos p - 1.
Lemma key_addr : forall p, key (addr p) = p.
Proof. intros. unfold key, addr. lia. Qed.
Lemma addr_nonneg : forall p, 0 <= addr p.
Proof. intros. unfold addr. lia. Qed.

Lemma byte_at_not_before : forall bs a x, 0 <= x < a -> byte_at a bs (key x) = None.
Proof.
  intros bs a x H. rewrite byte_at_key by lia.
  destruct (Z.leb_spec a x); [lia | reflexivity].
Qed.

Lemma land_bytes_get : forall t bs sh a p, (bs <> [] -> 0 <= a) ->
  tget p (land_bytes t sh a bs)
  = match byte_at a bs p with Some b => Some (Byte (Some b) (Some t) Nobody) | None => tget p sh end.
Proof.
  induction bs as [| b bs IH]; intros sh a p Ha; cbn [land_bytes byte_at]; [reflexivity |].
  assert (0 <= a) by (apply Ha; discriminate).
  rewrite IH by (intros; lia). rewrite tget_tset.
  destruct (Pos.eqb_spec p (key a)) as [-> | E]; [| reflexivity].
  rewrite byte_at_not_before by lia. reflexivity.
Qed.

Lemma put_added_get : forall bs gl a p, 0 <= a ->
  tget p (put_added gl a bs)
  = match byte_at a bs p with Some b => Some (GAdded b) | None => tget p gl end.
Proof.
  induction bs as [| b bs IH]; intros gl a p Ha; cbn [put_added byte_at]; [reflexivity |].
  rewrite IH by lia. rewrite tget_tset.
  destruct (Pos.eqb_spec p (key a)) as [-> | E]; [| reflexivity].
  rewrite byte_at_not_before by lia. reflexivity.
Qed.

(** What a wait puts at key [p]. *)
Fixpoint landed (done : nat -> bool) (fl : list (nat * Z * list Z)) (p : positive) : option Z :=
  match fl with
  | [] => None
  | (g, a, bs) :: rest =>
      match landed done rest p with
      | Some b => Some b
      | None => if done g then byte_at a bs p else None
      end
  end.

(** The addresses of the bytes in flight. *)
Definition flying_of (e : nat * Z * list Z) : list Z :=
  map (fun i => snd (fst e) + Z.of_nat i) (seq 0 (List.length (snd e))).
Definition flying (fl : list (nat * Z * list Z)) : list Z := flat_map flying_of fl.

Lemma flying_of_in : forall g a bs x, In x (flying_of (g, a, bs)) <-> a <= x < a + Z.of_nat (List.length bs).
Proof.
  intros. unfold flying_of. cbn [fst snd]. rewrite in_map_iff. split.
  - intros [i [<- Hi]]. apply in_seq in Hi. lia.
  - intros H. exists (Z.to_nat (x - a)). split; [lia | apply in_seq; lia].
Qed.

Definition placed (fl : list (nat * Z * list Z)) : Prop := forall x, In x (flying fl) -> 0 <= x.

Lemma placed_cons : forall g a bs fl, placed ((g, a, bs) :: fl) -> (bs <> [] -> 0 <= a) /\ placed fl.
Proof.
  intros g a bs fl H. split.
  - intros Hb. apply H. unfold flying. cbn [flat_map]. apply in_or_app. left. apply flying_of_in.
    destruct bs; [congruence | cbn [List.length]; lia].
  - intros x Hx. apply H. unfold flying. cbn [flat_map]. apply in_or_app. right. exact Hx.
Qed.

Lemma land_flight_get : forall t done fl sh p, placed fl ->
  tget p (fst (land_flight t done sh fl))
  = match landed done fl p with Some b => Some (Byte (Some b) (Some t) Nobody) | None => tget p sh end.
Proof.
  induction fl as [| [[g a] bs] fl IH]; intros sh p H; cbn [land_flight landed]; [reflexivity |].
  apply placed_cons in H. destruct H as [Ha H].
  destruct (done g).
  - rewrite IH by exact H. destruct (landed done fl p); [reflexivity |].
    apply land_bytes_get. exact Ha.
  - specialize (IH sh p H). destruct (land_flight t done sh fl) as [sh' fl']. cbn [fst] in *.
    rewrite IH. destruct (landed done fl p); reflexivity.
Qed.

Lemma landed_flies : forall done fl p b, placed fl -> landed done fl p = Some b -> In (addr p) (flying fl).
Proof.
  induction fl as [| [[g a] bs] fl IH]; intros p b H Hl; cbn [landed] in Hl; [discriminate |].
  apply placed_cons in H. destruct H as [Ha H].
  unfold flying. cbn [flat_map]. apply in_or_app.
  destruct (landed done fl p) as [b' |] eqn:E.
  - right. eapply IH; [exact H | exact E].
  - left. destruct (done g); [| discriminate]. apply flying_of_in.
    destruct bs as [| b0 bs]; [discriminate |].
    assert (0 <= a) by (apply Ha; discriminate).
    rewrite <- (key_addr p) in Hl. rewrite byte_at_key in Hl by (auto using addr_nonneg).
    destruct (Z.leb_spec a (addr p)), (Z.ltb_spec (addr p) (a + Z.of_nat (List.length (b0 :: bs))));
      simpl in Hl; try discriminate. lia.
Qed.

(* ------------------------------------------------------------------ *)
(** ** An access does the same over the same memory                    *)
(* ------------------------------------------------------------------ *)

Lemma shared_cell_ext : forall L sh sh' a, (forall p, tget p sh = tget p sh') ->
  shared_cell L sh a = shared_cell L sh' a.
Proof. intros. unfold shared_cell. rewrite H. reflexivity. Qed.

Lemma land_bytes_ext : forall t bs sh sh' a, (forall p, tget p sh = tget p sh') ->
  forall p, tget p (land_bytes t sh a bs) = tget p (land_bytes t sh' a bs).
Proof.
  induction bs; intros sh sh' a0 H p; cbn [land_bytes]; [apply H |].
  apply IHbs. intros q. rewrite !tget_tset. destruct (Pos.eqb q (key a0)); auto.
Qed.

Lemma land_flight_ext : forall t done fl sh sh', (forall p, tget p sh = tget p sh') ->
  (forall p, tget p (fst (land_flight t done sh fl)) = tget p (fst (land_flight t done sh' fl)))
  /\ snd (land_flight t done sh fl) = snd (land_flight t done sh' fl).
Proof.
  induction fl as [| [[g a] bs] fl IH]; intros sh sh' H; cbn [land_flight]; [split; [apply H | reflexivity] |].
  destruct (done g).
  - apply IH. apply land_bytes_ext. exact H.
  - destruct (IH sh sh' H) as [IH1 IH2].
    destruct (land_flight t done sh fl), (land_flight t done sh' fl). cbn [fst snd] in *.
    split; [exact IH1 | congruence].
Qed.

Lemma added_bytes_ext : forall L n gl gl' a,
  (forall i, (i < n)%nat -> tget (key (a + Z.of_nat i)) gl = tget (key (a + Z.of_nat i)) gl') ->
  added_bytes L gl a n = added_bytes L gl' a n.
Proof.
  induction n; intros gl gl' a H; cbn [added_bytes]; [reflexivity |].
  assert (E : added_byte L gl a = added_byte L gl' a).
  { unfold added_byte. specialize (H 0%nat ltac:(lia)). rewrite Z.add_0_r in H. rewrite H. reflexivity. }
  rewrite E. rewrite (IHn gl gl' (a + 1)); [reflexivity |].
  intros i Hi. specialize (H (S i) ltac:(lia)).
  replace (a + 1 + Z.of_nat i) with (a + Z.of_nat (S i)) by lia. exact H.
Qed.

Lemma put_added_ext : forall bs gl gl' a, (forall p, tget p gl = tget p gl') ->
  forall p, tget p (put_added gl a bs) = tget p (put_added gl' a bs).
Proof.
  induction bs; intros gl gl' a0 H p; cbn [put_added]; [apply H |].
  apply IHbs. intros q. rewrite !tget_tset. destruct (Pos.eqb q (key a0)); auto.
Qed.

(** Does the same over the same memory. *)
Definition respects {A} (f : mem -> res (A * mem)) : Prop :=
  forall s s', mem_eq s s' -> rsame (f s) (f s').

Lemma upd_eq : forall f f' c t t', (forall d p, tget p (f d) = tget p (f' d)) ->
  (forall p, tget p t = tget p t') -> forall d p, tget p (upd f c t d) = tget p (upd f' c t' d).
Proof. intros. unfold upd. destruct (Nat.eqb d c); auto. Qed.

Ltac tcell :=
  intros; rewrite ?tget_tset;
  repeat match goal with |- context [Pos.eqb ?x ?y] => destruct (Pos.eqb_spec x y); subst end;
  auto; try congruence.

Lemma prun_respects : forall L p, respects (prun L p).
Proof.
  intros L p [f g] [f' g'] [H1 H2]. cbn [fst snd] in H1, H2.
  destruct p as [c t a | c t a | c t d fl | a | who a v | a x | c]; cbn [prun fst snd].
  - unfold read_shared. rewrite (shared_cell_ext L (f c) (f' c)) by apply H1.
    destruct (shared_cell L (f' c) a) as [[| [v |] w r] |]; simpl; auto.
    destruct (mine t w); simpl; auto. split; [reflexivity |]. split; cbn [fst snd]; auto.
    apply upd_eq; auto. tcell.
  - unfold start_copy. rewrite (shared_cell_ext L (f c) (f' c)) by apply H1.
    destruct (shared_cell L (f' c) a) as [[| v w r] |]; simpl; auto.
    destruct (mine t w); simpl; auto. destruct (only_mine t r); simpl; auto.
    split; [reflexivity |]. split; cbn [fst snd]; auto. apply upd_eq; auto. tcell.
  - simpl. split; [reflexivity |]. split; cbn [fst snd]; auto. apply upd_eq; auto.
    intros p. apply land_flight_ext. apply H1.
  - unfold read_global. destruct (in_range a two64); simpl; auto. rewrite H2.
    destruct (l_mem L a); simpl; auto.
    destruct (tget (key a) g') as [[| w v | v] |]; simpl; auto; split; auto; split; cbn [fst snd]; auto; tcell.
  - unfold store_global. destruct (in_range a two64); simpl; auto. rewrite H2.
    destruct (l_mem L a); simpl; auto.
    destruct (tget (key a) g') as [[| w v' | v'] |]; simpl; auto; try (destruct (same_thread w who); simpl; auto);
      split; auto; split; cbn [fst snd]; auto; tcell.
  - destruct (aligned a 4); [| exact Logic.I].
    rewrite (added_bytes_ext L 4 g g') by auto.
    destruct (added_bytes L g' a 4) as [bs |]; [| exact Logic.I]. cbn [rsame].
    split; auto. split; cbn [fst snd]; auto. apply put_added_ext. exact H2.
  - simpl. split; [reflexivity |]. split; cbn [fst snd]; auto. apply upd_eq; auto.
    intros p. rewrite !tget_tmap, H1. reflexivity.
Qed.

Lemma run_respects : forall A L (p : prog A), respects (run L p).
Proof.
  induction p as [x | w | q k IH]; intros s s' H; simpl; auto.
  pose proof (prun_respects L q s s' H) as Hq.
  destruct (prun L q s) as [[z s1] | w], (prun L q s') as [[z' s1'] | w']; simpl in Hq; try tauto.
  destruct Hq as [-> Hq]. apply IH. exact Hq.
Qed.

(* ------------------------------------------------------------------ *)
(** ** Two accesses that change places                                *)
(* ------------------------------------------------------------------ *)

(** From [s], [f] and [g] may be done in either order: if each can be done,
    then either each can still be done after the other, with the same values
    and the same memory in both orders, or NEITHER can be done after the
    other; and one that is a fault now is still a fault after the other. *)
Definition comm_at {A B} (s : mem) (f : mem -> res (A * mem)) (g : mem -> res (B * mem)) : Prop :=
  match f s, g s with
  | Ok (x, s1), Ok (y, s2) =>
      (exists s12 s21, g s1 = Ok (y, s12) /\ f s2 = Ok (x, s21) /\ mem_eq s12 s21)
      \/ (is_bad (g s1) /\ is_bad (f s2))
  | Ok (_, s1), Bad _ => is_bad (g s1)
  | Bad _, Ok (_, s2) => is_bad (f s2)
  | Bad _, Bad _ => True
  end.

Lemma comm_sym : forall A B s (f : mem -> res (A * mem)) (g : mem -> res (B * mem)),
  comm_at s f g -> comm_at s g f.
Proof.
  unfold comm_at. intros A B s f g H.
  destruct (f s) as [[x s1] | w], (g s) as [[y s2] | w']; auto.
  destruct H as [[s12 [s21 [H1 [H2 H3]]]] | [H1 H2]]; [left | right; auto].
  exists s21, s12. auto using mem_eq_sym.
Qed.

(** The same for one tree of cells. *)
Definition tcomm {X} (t : tree X) (F G : tree X -> res (Z * tree X)) : Prop :=
  match F t, G t with
  | Ok (x, t1), Ok (y, t2) =>
      (exists t12 t21, G t1 = Ok (y, t12) /\ F t2 = Ok (x, t21) /\ forall p, tget p t12 = tget p t21)
      \/ (is_bad (G t1) /\ is_bad (F t2))
  | Ok (_, t1), Bad _ => is_bad (G t1)
  | Bad _, Ok (_, t2) => is_bad (F t2)
  | Bad _, Bad _ => True
  end.

Lemma tcomm_sym : forall X (t : tree X) F G, tcomm t F G -> tcomm t G F.
Proof.
  unfold tcomm. intros X t F G H.
  destruct (F t) as [[x s1] | w], (G t) as [[y s2] | w']; auto.
  destruct H as [[s12 [s21 [H1 [H2 H3]]]] | [H1 H2]]; [left | right; auto].
  exists s21, s12. auto.
Qed.

Definition on_shared (L : launch) (p : prim) : option (nat * (tree scell -> res (Z * tree scell))) :=
  match p with
  | PRead c t a => Some (c, fun sh => read_shared L t sh a)
  | PCopy c t a => Some (c, fun sh => do x <- start_copy L t sh a; Ok (0, x))
  | PLand c t d fl => Some (c, fun sh => Ok (0, fst (land_flight t d sh fl)))
  | PSettle c => Some (c, fun sh => Ok (0, tmap settle sh))
  | _ => None
  end.

Definition on_global (L : launch) (p : prim) : option (tree gcell -> res (Z * tree gcell)) :=
  match p with
  | PGet a => Some (fun gl => read_global L gl a)
  | PPut who a v => Some (fun gl => do g <- store_global L who gl a v; Ok (0, g))
  | PAdd a x => Some (fun gl =>
      need aligned a 4 else "an atomic add that is not aligned";
      do bs <- added_bytes L gl a 4; Ok (0, put_added gl a (to_bytes 4 (u32 (of_bytes bs + x)))))
  | _ => None
  end.

Lemma prun_shared : forall L p c F s, on_shared L p = Some (c, F) ->
  prun L p s = match F (fst s c) with Ok (z, sh) => Ok (z, (upd (fst s) c sh, snd s)) | Bad w => Bad w end.
Proof.
  intros L p c F [f g] H. destruct p; cbn [on_shared] in H; try discriminate; injection H as <- <-;
    cbn [prun fst snd]; auto.
  - destruct (read_shared L t (f c0) a) as [[z sh] |]; reflexivity.
  - destruct (start_copy L t (f c0) a); reflexivity.
Qed.

Local Opaque added_bytes put_added to_bytes.
Lemma prun_global : forall L p F s, on_global L p = Some F ->
  prun L p s = match F (snd s) with Ok (z, g) => Ok (z, (fst s, g)) | Bad w => Bad w end.
Proof.
  intros L p F [f g] H. destruct p; unfold on_global in H; try discriminate; injection H as <-;
    unfold prun; cbv beta; change (snd (f, g)) with g; change (fst (f, g)) with f; auto.
  - destruct (read_global L g a) as [[z g'] |]; reflexivity.
  - destruct (store_global L who g a v); reflexivity.
  - cbv beta. destruct (aligned a 4); [| reflexivity].
    remember (added_bytes L g a 4) as r eqn:E. destruct r; reflexivity.
Qed.

Local Transparent added_bytes put_added to_bytes.

Lemma shared_or_global : forall L p, (exists c F, on_shared L p = Some (c, F)) \/ (exists F, on_global L p = Some F).
Proof. intros L []; cbn; eauto. Qed.

(** Accesses to different memories never meet. *)
Lemma comm_apart_memories : forall L p q c F G s,
  on_shared L p = Some (c, F) -> on_global L q = Some G -> comm_at s (prun L p) (prun L q).
Proof.
  intros L p q c F G [f g] Hp Hq. unfold comm_at.
  rewrite (prun_shared L p c F (f, g) Hp), (prun_global L q G (f, g) Hq). cbn [fst snd].
  destruct (F (f c)) as [[x sh] | w] eqn:EF, (G g) as [[y g'] | w'] eqn:EG; auto.
  - left. rewrite (prun_global L q G _ Hq), (prun_shared L p c F _ Hp). cbn [fst snd]. rewrite EF, EG.
    do 2 eexists. repeat split; auto using mem_eq_refl.
  - rewrite (prun_global L q G _ Hq). cbn [snd]. rewrite EG. exact Logic.I.
  - rewrite (prun_shared L p c F _ Hp). cbn [fst]. rewrite EF. exact Logic.I.
Qed.

Lemma comm_other_blocks : forall L p q c d F G s,
  on_shared L p = Some (c, F) -> on_shared L q = Some (d, G) -> c <> d -> comm_at s (prun L p) (prun L q).
Proof.
  intros L p q c d F G [f g] Hp Hq Hcd. unfold comm_at.
  rewrite (prun_shared L p c F (f, g) Hp), (prun_shared L q d G (f, g) Hq). cbn [fst snd].
  destruct (F (f c)) as [[x sh] | w] eqn:EF, (G (f d)) as [[y sh'] | w'] eqn:EG; auto.
  - left. rewrite (prun_shared L q d G _ Hq), (prun_shared L p c F _ Hp). cbn [fst snd].
    rewrite !upd_other by auto. rewrite EF, EG. do 2 eexists. repeat split; auto.
    cbn [fst]. intros e p0. unfold upd. destruct (Nat.eqb_spec e d), (Nat.eqb_spec e c); congruence.
  - rewrite (prun_shared L q d G _ Hq). cbn [fst]. rewrite upd_other by auto. rewrite EG. exact Logic.I.
  - rewrite (prun_shared L p c F _ Hp). cbn [fst]. rewrite upd_other by auto. rewrite EF. exact Logic.I.
Qed.

Lemma comm_one_block : forall L p q c F G s,
  on_shared L p = Some (c, F) -> on_shared L q = Some (c, G) -> tcomm (fst s c) F G ->
  comm_at s (prun L p) (prun L q).
Proof.
  intros L p q c F G [f g] Hp Hq H. unfold comm_at, tcomm in *. cbn [fst] in H.
  rewrite (prun_shared L p c F (f, g) Hp), (prun_shared L q c G (f, g) Hq). cbn [fst snd].
  destruct (F (f c)) as [[x sh] | w] eqn:EF, (G (f c)) as [[y sh'] | w'] eqn:EG; auto.
  - rewrite (prun_shared L q c G _ Hq), (prun_shared L p c F _ Hp). cbn [fst snd]. rewrite !upd_same.
    destruct H as [[t12 [t21 [H1 [H2 H3]]]] | [H1 H2]].
    + left. rewrite H1, H2. do 2 eexists. repeat split; auto.
      cbn [fst]. intros e p0. unfold upd. destruct (Nat.eqb e c); auto.
    + right. destruct (G sh) as [[] |], (F sh') as [[] |]; simpl in *; tauto.
  - rewrite (prun_shared L q c G _ Hq). cbn [fst]. rewrite upd_same. destruct (G sh) as [[] |]; simpl in *; tauto.
  - rewrite (prun_shared L p c F _ Hp). cbn [fst]. rewrite upd_same. destruct (F sh') as [[] |]; simpl in *; tauto.
Qed.

Lemma comm_global : forall L p q F G s,
  on_global L p = Some F -> on_global L q = Some G -> tcomm (snd s) F G ->
  comm_at s (prun L p) (prun L q).
Proof.
  intros L p q F G [f g] Hp Hq H. unfold comm_at, tcomm in *. cbn [snd] in H.
  rewrite (prun_global L p F (f, g) Hp), (prun_global L q G (f, g) Hq). cbn [fst snd].
  destruct (F g) as [[x sh] | w] eqn:EF, (G g) as [[y sh'] | w'] eqn:EG; auto.
  - rewrite (prun_global L q G _ Hq), (prun_global L p F _ Hp). cbn [fst snd].
    destruct H as [[t12 [t21 [H1 [H2 H3]]]] | [H1 H2]].
    + left. rewrite H1, H2. do 2 eexists. repeat split; auto.
    + right. destruct (G sh) as [[] |], (F sh') as [[] |]; simpl in *; tauto.
  - rewrite (prun_global L q G _ Hq). cbn [snd]. destruct (G sh) as [[] |]; simpl in *; tauto.
  - rewrite (prun_global L p F _ Hp). cbn [snd]. destruct (F sh') as [[] |]; simpl in *; tauto.
Qed.

(* ------------------------------------------------------------------ *)
(** ** Accesses to one cell                                            *)
(* ------------------------------------------------------------------ *)

(** An access to the cell at [a], by what it does to that cell: [op] gives
    the value it returns and the new cell, or refuses.  [ok]: the address is
    one the launch has. *)
Definition single {X} (ok : bool) (op : option X -> option (Z * X)) (a : Z) (t : tree X) : res (Z * tree X) :=
  if ok then match op (tget (key a) t) with
             | Some (v, c) => Ok (v, tset (key a) c t) | None => Bad ""%string end
  else Bad ""%string.

(** The same value and the same cells, or both a fault. *)
Definition like {X} (r r' : res (Z * tree X)) : Prop :=
  match r, r' with
  | Ok (x, t), Ok (y, t') => x = y /\ forall p, tget p t = tget p t'
  | Bad _, Bad _ => True
  | _, _ => False
  end.
Definition steady {X} (F : tree X -> res (Z * tree X)) : Prop :=
  forall t t', (forall p, tget p t = tget p t') -> like (F t) (F t').

Lemma like_sym : forall X (r r' : res (Z * tree X)), like r r' -> like r' r.
Proof. intros X [[x t] |] [[y t'] |]; simpl; auto. intros [-> H]. auto. Qed.
Lemma like_trans : forall X (a b c : res (Z * tree X)), like a b -> like b c -> like a c.
Proof.
  intros X [[x t] |] [[y t'] |] [[z t''] |]; simpl; try tauto.
  intros [-> H] [-> H']. split; [reflexivity |]. intros p. rewrite H. apply H'.
Qed.
Lemma like_bad : forall X (r r' : res (Z * tree X)), like r r' -> is_bad r -> is_bad r'.
Proof. intros X [[x t] |] [[y t'] |]; simpl; tauto. Qed.

Lemma tcomm_like : forall X (t : tree X) F F' G G',
  steady F -> steady G ->
  (forall u, like (F u) (F' u)) -> (forall u, like (G u) (G' u)) -> tcomm t F G -> tcomm t F' G'.
Proof.
  intros X t F F' G G' SF SG HF HG H. unfold tcomm in *.
  pose proof (HF t) as Ft. pose proof (HG t) as Gt.
  destruct (F t) as [[x t1] | w], (F' t) as [[x' t1'] | w']; simpl in Ft; try tauto;
  destruct (G t) as [[y t2] | v], (G' t) as [[y' t2'] | v']; simpl in Gt; try tauto.
  - destruct Ft as [<- Ft], Gt as [<- Gt].
    assert (LG : like (G t1) (G' t1')) by (eapply like_trans; [apply SG; exact Ft | apply HG]).
    assert (LF : like (F t2) (F' t2')) by (eapply like_trans; [apply SF; exact Gt | apply HF]).
    destruct H as [[t12 [t21 [H1 [H2 H3]]]] | [H1 H2]].
    + left. rewrite H1 in LG. rewrite H2 in LF.
      destruct (G' t1') as [[] |], (F' t2') as [[] |]; simpl in LG, LF; try tauto.
      destruct LG as [<- LG], LF as [<- LF].
      do 2 eexists. split; [reflexivity | split; [reflexivity |]]. intros p. rewrite <- LG, <- LF. apply H3.
    + right. split; eapply like_bad; eauto.
  - destruct Ft as [<- Ft]. eapply like_bad; [| exact H].
    eapply like_trans; [apply SG; exact Ft | apply HG].
  - destruct Gt as [<- Gt]. eapply like_bad; [| exact H].
    eapply like_trans; [apply SF; exact Gt | apply HF].
Qed.

Lemma single_steady : forall X ok (op : option X -> option (Z * X)) a, steady (single ok op a).
Proof.
  intros X ok op a t t' H. unfold single. destruct ok; [| exact Logic.I]. rewrite H.
  destruct (op (tget (key a) t')) as [[v c] |]; [| exact Logic.I].
  split; [reflexivity |]. intros p. rewrite !tget_tset, H. reflexivity.
Qed.

(** Two accesses to ONE cell, in both orders. *)
Definition ops_meet {X} (op1 op2 : option X -> option (Z * X)) : Prop :=
  forall c, match op1 c, op2 c with
  | Some (v, c1), Some (w, c2) =>
      (exists c', op2 (Some c1) = Some (w, c') /\ op1 (Some c2) = Some (v, c'))
      \/ (op2 (Some c1) = None /\ op1 (Some c2) = None)
  | Some (_, c1), None => op2 (Some c1) = None
  | None, Some (_, c2) => op1 (Some c2) = None
  | None, None => True
  end.

Lemma tcomm_single : forall X (t : tree X) ok1 ok2 op1 op2 a b,
  (ok1 = true -> ok2 = true -> key a = key b -> ops_meet op1 op2) ->
  tcomm t (single ok1 op1 a) (single ok2 op2 b).
Proof.
  intros X t ok1 ok2 op1 op2 a b H. unfold tcomm, single.
  destruct ok1, ok2; auto.
  2: destruct (op1 (tget (key a) t)) as [[] |]; exact Logic.I.
  2: destruct (op2 (tget (key b) t)) as [[] |]; exact Logic.I.
  destruct (Pos.eq_dec (key a) (key b)) as [E | E].
  - specialize (H eq_refl eq_refl E (tget (key b) t)). rewrite E.
    destruct (op1 (tget (key b) t)) as [[v c1] |], (op2 (tget (key b) t)) as [[w c2] |]; auto;
      rewrite ?tget_tset_same.
    + destruct H as [[c' [H1 H2]] | [H1 H2]]; rewrite H1, H2; [left | right; split; exact Logic.I].
      do 2 eexists. split; [reflexivity | split; [reflexivity | tcell]].
    + rewrite H. exact Logic.I.
    + rewrite H. exact Logic.I.
  - destruct (op1 (tget (key a) t)) as [[v c1] |] eqn:E1, (op2 (tget (key b) t)) as [[w c2] |] eqn:E2; auto.
    + left. rewrite !tget_tset_other by congruence. rewrite E1, E2.
      do 2 eexists. split; [reflexivity | split; [reflexivity | tcell]].
    + rewrite tget_tset_other by congruence. rewrite E2. exact Logic.I.
    + rewrite tget_tset_other by congruence. rewrite E1. exact Logic.I.
Qed.

(* ------------------------------------------------------------------ *)
(** ** Shared bytes                                                    *)
(* ------------------------------------------------------------------ *)

Definition was (c : option scell) : scell := match c with Some x => x | None => fresh end.
Definition inside (L : launch) (a : Z) : bool :=
  (l_shared_at L <=? a) && (a <? l_shared_at L + l_shared_bytes L) && (0 <=? a).

Definition op_read (t : nat) (c : option scell) : option (Z * scell) :=
  match was c with
  | Byte (Some v) w r => if mine t w then Some (v, Byte (Some v) w (read_by t r)) else None
  | _ => None
  end.
Definition op_copy (t : nat) (c : option scell) : option (Z * scell) :=
  match was c with
  | InFlight => None
  | Byte _ w r => if mine t w && only_mine t r then Some (0, InFlight) else None
  end.

Lemma read_is_single : forall L t a sh, like (single (inside L a) (op_read t) a sh) (read_shared L t sh a).
Proof.
  intros. unfold single, read_shared, shared_cell, op_read, was. fold (inside L a).
  destruct (inside L a); [| exact Logic.I].
  destruct (tget (key a) sh) as [[| [v |] w r] |]; cbn; auto. destruct (mine t w); cbn; auto.
Qed.

Lemma copy_is_single : forall L t a sh,
  like (single (inside L a) (op_copy t) a sh) (do x <- start_copy L t sh a; Ok (0, x)).
Proof.
  intros. unfold single, start_copy, shared_cell, op_copy, was. fold (inside L a).
  destruct (inside L a); [| exact Logic.I].
  destruct (tget (key a) sh) as [[| v w r] |]; cbn; auto. destruct (mine t w); cbn; auto.
  destruct (only_mine t r); cbn; auto.
Qed.

Ltac nats := repeat match goal with
  | |- context [Nat.eqb ?a ?b] => destruct (Nat.eqb_spec a b); subst
  | H : context [Nat.eqb ?a ?b] |- _ => destruct (Nat.eqb_spec a b); subst
  end.

Lemma read_meets_read : forall t u, t <> u -> ops_meet (op_read t) (op_read u).
Proof.
  intros t u H c. unfold op_read. destruct (was c) as [| [v |] w r]; auto.
  cbn [was].
  destruct (mine t w) eqn:E1, (mine u w) eqn:E2; cbn [was]; rewrite ?E1, ?E2; auto.
  left. eexists. split; [reflexivity |]. do 3 f_equal.
  destruct r as [| x |]; cbn [read_by]; nats; cbn [read_by]; nats; congruence.
Qed.

Lemma read_meets_copy : forall t u, t <> u -> ops_meet (op_read t) (op_copy u).
Proof.
  intros t u H c. unfold op_read, op_copy. destruct (was c) as [| [v |] w r]; cbn [was]; auto.
  - destruct (mine t w) eqn:E1, (mine u w) eqn:E2; cbn [was andb]; rewrite ?E1, ?E2; cbn [andb]; auto.
    + assert (F : only_mine u (read_by t r) = false).
      { destruct r as [| x |]; cbn [read_by only_mine]; nats; cbn [only_mine]; nats; congruence. }
      rewrite F. destruct (only_mine u r); auto.
    + destruct (only_mine u r); auto.
  - destruct (mine u w && only_mine u r); auto.
Qed.

Lemma copy_meets_copy : forall t u, ops_meet (op_copy t) (op_copy u).
Proof.
  intros t u c. unfold op_copy. destruct (was c) as [| v w r]; auto.
  destruct (mine t w && only_mine t r), (mine u w && only_mine u r); cbn [was]; auto.
Qed.

(** The copies a wait lands are in flight. *)
Definition safe (sh : tree scell) (fl : list (nat * Z * list Z)) : Prop :=
  forall x, In x (flying fl) -> 0 <= x /\ tget (key x) sh = Some InFlight.

Lemma safe_placed : forall sh fl, safe sh fl -> placed fl.
Proof. intros sh fl H x Hx. apply H. exact Hx. Qed.

Lemma safe_landed : forall sh done fl p b, safe sh fl -> landed done fl p = Some b -> tget p sh = Some InFlight.
Proof.
  intros sh done fl p b H Hl. apply landed_flies in Hl; [| eapply safe_placed; eauto].
  destruct (H _ Hl) as [_ E]. rewrite key_addr in E. exact E.
Qed.

(** A cell in flight, or written by [u] since the last barrier, is no other
    thread's to touch. *)
Definition kept_out (u : nat) (op : option scell -> option (Z * scell)) : Prop :=
  op (Some InFlight) = None /\ forall b, op (Some (Byte (Some b) (Some u) Nobody)) = None.

Lemma read_kept_out : forall t u, t <> u -> kept_out u (op_read t).
Proof. intros t u H. split; intros; unfold op_read; cbn; nats; congruence. Qed.
Lemma copy_kept_out : forall t u, t <> u -> kept_out u (op_copy t).
Proof. intros t u H. split; intros; unfold op_copy; cbn; nats; cbn; congruence. Qed.

Lemma tcomm_single_land : forall sh ok op a u done fl,
  kept_out u op -> safe sh fl ->
  tcomm sh (single ok op a) (fun s => Ok (0, fst (land_flight u done s fl))).
Proof.
  intros sh ok op a u done fl [K1 K2] S. pose proof (safe_placed _ _ S) as P.
  unfold tcomm, single. destruct ok; [| exact Logic.I]. rewrite land_flight_get by exact P.
  destruct (landed done fl (key a)) as [b |] eqn:El.
  - rewrite (safe_landed _ _ _ _ _ S El), K1, K2. exact Logic.I.
  - destruct (op (tget (key a) sh)) as [[v c] |] eqn:Eo; [| exact Logic.I].
    left. do 2 eexists. split; [reflexivity | split; [reflexivity |]].
    intros p. rewrite land_flight_get by exact P. rewrite !tget_tset, land_flight_get by exact P.
    destruct (Pos.eqb_spec p (key a)) as [-> |]; [rewrite El |]; reflexivity.
Qed.

Lemma tcomm_land_land : forall sh t u d d' fl fl',
  placed fl -> placed fl' ->
  (forall x, In x (flying fl) -> In x (flying fl') -> False) ->
  tcomm sh (fun s => Ok (0, fst (land_flight t d s fl))) (fun s => Ok (0, fst (land_flight u d' s fl'))).
Proof.
  intros sh t u d d' fl fl' P P' H. unfold tcomm. left. do 2 eexists.
  split; [reflexivity | split; [reflexivity |]].
  intros p. rewrite !land_flight_get by assumption.
  destruct (landed d fl p) as [b |] eqn:E1, (landed d' fl' p) as [b' |] eqn:E2; try reflexivity.
  apply landed_flies in E1; [| exact P]. apply landed_flies in E2; [| exact P']. destruct (H _ E1 E2).
Qed.

(* ------------------------------------------------------------------ *)
(** ** Global bytes                                                    *)
(* ------------------------------------------------------------------ *)

Definition there (L : launch) (a : Z) : bool :=
  in_range a two64 && match l_mem L a with Some _ => true | None => false end.
Definition held (L : launch) (a : Z) : Z := match l_mem L a with Some v => v | None => 0 end.

Definition op_get (v : Z) (c : option gcell) : option (Z * gcell) :=
  match c with None | Some GRead => Some (v, GRead) | _ => None end.
Definition op_put (who : nat * nat) (v : Z) (c : option gcell) : option (Z * gcell) :=
  match c with
  | None => Some (0, GStored who v)
  | Some (GStored w _) => if same_thread w who then Some (0, GStored who v) else None
  | _ => None
  end.

Lemma get_is_single : forall L a gl,
  like (single (there L a) (op_get (held L a)) a gl) (read_global L gl a).
Proof.
  intros. unfold single, read_global, there, held, op_get.
  destruct (in_range a two64); cbn [andb]; [| exact Logic.I]. destruct (l_mem L a); [| exact Logic.I].
  destruct (tget (key a) gl) as [[| w v | v] |] eqn:E; cbn; auto.
  split; auto. intros p. rewrite tget_tset. destruct (Pos.eqb_spec p (key a)); congruence.
Qed.

Lemma put_is_single : forall L who a v gl,
  like (single (there L a) (op_put who v) a gl) (do g <- store_global L who gl a v; Ok (0, g)).
Proof.
  intros. unfold single, store_global, there, op_put.
  destruct (in_range a two64); cbn [andb]; [| exact Logic.I]. destruct (l_mem L a); [| exact Logic.I].
  destruct (tget (key a) gl) as [[| w v' | v'] |] eqn:E; cbn; auto. destruct (same_thread w who); cbn; auto.
Qed.

Lemma get_meets_get : forall v w, ops_meet (op_get v) (op_get w).
Proof. intros v w [[| x u | u] |]; cbn; eauto. Qed.
Lemma get_meets_put : forall v who w, ops_meet (op_get v) (op_put who w).
Proof. intros v who w [[| x u | u] |]; cbn; auto. destruct (same_thread x who); auto. Qed.
Lemma same_thread_spec : forall a b, same_thread a b = true -> a = b.
Proof.
  intros [a1 a2] [b1 b2] H. unfold same_thread in H. cbn [fst snd] in H. apply andb_prop in H.
  destruct H as [H1 H2]. apply Nat.eqb_eq in H1, H2. congruence.
Qed.
Lemma put_meets_put : forall who v who' w, who <> who' -> ops_meet (op_put who v) (op_put who' w).
Proof.
  intros who v who' w H.
  assert (N1 : same_thread who who' = false).
  { destruct (same_thread who who') eqn:E; [| reflexivity]. apply same_thread_spec in E. congruence. }
  assert (N2 : same_thread who' who = false).
  { destruct (same_thread who' who) eqn:E; [| reflexivity]. apply same_thread_spec in E. congruence. }
  intros [[| x u | u] |]; cbn; rewrite ?N1, ?N2; auto.
  destruct (same_thread x who) eqn:E1, (same_thread x who') eqn:E2; rewrite ?N1, ?N2; auto.
Qed.

(** An access that is not an atomic add refuses a byte one changed, and what
    it leaves is not such a byte. *)
Definition not_an_add (op : option gcell -> option (Z * gcell)) : Prop :=
  (forall v, op (Some (GAdded v)) = None)
  /\ (forall c v c', op c = Some (v, c') -> match c' with GAdded _ => False | _ => True end).

Lemma get_not_an_add : forall v, not_an_add (op_get v).
Proof. intros v. split; [reflexivity |]. intros [[] |] w c' H; cbn in H; try discriminate; injection H as <- <-; exact Logic.I. Qed.
Lemma put_not_an_add : forall who v, not_an_add (op_put who v).
Proof.
  intros who v. split; [reflexivity |].
  intros [[| x u | u] |] w c' H; cbn in H; try discriminate;
    try (destruct (same_thread x who); [| discriminate]); injection H as <- <-; exact Logic.I.
Qed.

(** *** An atomic add's word *)

Lemma added_bytes_ok : forall L n gl a bs, added_bytes L gl a n = Ok bs ->
  List.length bs = n /\ forall i, (i < n)%nat -> exists v, added_byte L gl (a + Z.of_nat i) = Ok v.
Proof.
  induction n; intros gl a bs H; cbn [added_bytes] in H.
  - injection H as <-. split; [reflexivity | lia].
  - destruct (added_byte L gl a) as [v |] eqn:E; [| discriminate].
    destruct (added_bytes L gl (a + 1) n) as [s |] eqn:Es; [| discriminate]. injection H as <-.
    destruct (IHn _ _ _ Es) as [Hl Hi]. split; [cbn; congruence |].
    intros [| i] Hin; [rewrite Z.add_0_r; eauto |].
    replace (a + Z.of_nat (S i)) with (a + 1 + Z.of_nat i) by lia. apply Hi. lia.
Qed.

Lemma added_bytes_bad : forall L n gl a w, added_bytes L gl a n = Bad w ->
  exists i, (i < n)%nat /\ is_bad (added_byte L gl (a + Z.of_nat i)).
Proof.
  induction n; intros gl a w H; cbn [added_bytes] in H; [discriminate |].
  destruct (added_byte L gl a) as [v |] eqn:E.
  - destruct (added_bytes L gl (a + 1) n) as [s |] eqn:Es; [discriminate |].
    destruct (IHn _ _ _ Es) as [i [Hi Hb]]. exists (S i). split; [lia |].
    replace (a + Z.of_nat (S i)) with (a + 1 + Z.of_nat i) by lia. exact Hb.
  - exists 0%nat. split; [lia |]. rewrite Z.add_0_r, E. exact Logic.I.
Qed.

Lemma added_bytes_is_bad : forall L n gl a i, (i < n)%nat ->
  is_bad (added_byte L gl (a + Z.of_nat i)) -> is_bad (added_bytes L gl a n).
Proof.
  intros L n gl a i Hi Hb. destruct (added_bytes L gl a n) as [bs |] eqn:E; [| exact Logic.I].
  destruct (added_bytes_ok _ _ _ _ _ E) as [_ H]. destruct (H i Hi) as [v Hv]. rewrite Hv in Hb. exact Hb.
Qed.

Lemma added_byte_there : forall L gl a v, added_byte L gl a = Ok v ->
  there L a = true /\ 0 <= a /\ match tget (key a) gl with None | Some (GAdded _) => True | _ => False end.
Proof.
  intros L gl a v H. unfold added_byte in H. unfold there.
  destruct (in_range a two64) eqn:R; [| discriminate].
  destruct (l_mem L a); [| discriminate]. split; [reflexivity |].
  apply andb_prop in R. destruct R as [R _]. apply Z.leb_le in R. split; [exact R |].
  destruct (tget (key a) gl) as [[] |]; auto; discriminate.
Qed.

Lemma added_byte_other_cell : forall L gl a c, tget (key a) gl = Some c ->
  match c with GAdded _ => False | _ => True end -> is_bad (added_byte L gl a).
Proof.
  intros L gl a c E Hc. unfold added_byte. destruct (in_range a two64); [| exact Logic.I].
  destruct (l_mem L a); [| exact Logic.I]. rewrite E. destruct c; [exact Logic.I | exact Logic.I | destruct Hc].
Qed.

Definition add_word (L : launch) (a x : Z) (gl : tree gcell) : res (Z * tree gcell) :=
  need aligned a 4 else "an atomic add that is not aligned";
  do bs <- added_bytes L gl a 4; Ok (0, put_added gl a (to_bytes 4 (u32 (of_bytes bs + x)))).

Lemma to_bytes_length : forall n v, List.length (to_bytes n v) = n.
Proof. induction n; intros; cbn [to_bytes List.length]; auto. Qed.

(** The key [key b] is one of the word's four, or none. *)
Lemma in_word : forall a b, {i | (i < 4)%nat /\ key b = key (a + Z.of_nat i)} + {forall i, (i < 4)%nat -> key b <> key (a + Z.of_nat i)}.
Proof.
  intros a b.
  destruct (Pos.eq_dec (key b) (key (a + Z.of_nat 0))); [left; exists 0%nat; split; [lia | assumption] |].
  destruct (Pos.eq_dec (key b) (key (a + Z.of_nat 1))); [left; exists 1%nat; split; [lia | assumption] |].
  destruct (Pos.eq_dec (key b) (key (a + Z.of_nat 2))); [left; exists 2%nat; split; [lia | assumption] |].
  destruct (Pos.eq_dec (key b) (key (a + Z.of_nat 3))); [left; exists 3%nat; split; [lia | assumption] |].
  right. intros [| [| [| [| i]]]] Hi; auto; lia.
Qed.

Lemma put_added_in : forall gl a bs i, 0 <= a -> (i < List.length bs)%nat ->
  exists b, nth_error bs i = Some b /\ tget (key (a + Z.of_nat i)) (put_added gl a bs) = Some (GAdded b).
Proof.
  intros gl a bs i Ha Hi. rewrite put_added_get by exact Ha. rewrite byte_at_key by lia.
  destruct (Z.leb_spec a (a + Z.of_nat i)); [| lia].
  destruct (Z.ltb_spec (a + Z.of_nat i) (a + Z.of_nat (List.length bs))); [| lia]. cbn [andb].
  replace (Z.to_nat (a + Z.of_nat i - a)) with i by lia.
  destruct (nth_error bs i) as [b |] eqn:E; [eauto |]. apply nth_error_None in E. lia.
Qed.

Lemma put_added_out : forall gl a bs p, 0 <= a -> (forall i, (i < List.length bs)%nat -> p <> key (a + Z.of_nat i)) ->
  tget p (put_added gl a bs) = tget p gl.
Proof.
  intros gl a bs p Ha H. rewrite put_added_get by exact Ha.
  rewrite <- (key_addr p). rewrite byte_at_key by auto using addr_nonneg.
  destruct (Z.leb_spec a (addr p)); cbn [andb]; [| reflexivity].
  destruct (Z.ltb_spec (addr p) (a + Z.of_nat (List.length bs))); [| reflexivity].
  exfalso. apply (H (Z.to_nat (addr p - a))); [lia |].
  rewrite <- (key_addr p) at 1. f_equal. lia.
Qed.

(** A key outside the word keeps its cell, and the word keeps its four when
    the access is to a key outside. *)
Lemma tcomm_single_word : forall gl L ok op b a x, not_an_add op ->
  tcomm gl (single ok op b) (add_word L a x).
Proof.
  intros gl L ok op b a x [N1 N2]. unfold tcomm, single, add_word.
  destruct ok; [| destruct (aligned a 4); [| exact Logic.I]; destruct (added_bytes L gl a 4); exact Logic.I].
  destruct (aligned a 4) eqn:Al.
  2: { destruct (op (tget (key b) gl)) as [[] |]; [| exact Logic.I]. rewrite ?Al. exact Logic.I. }
  destruct (added_bytes L gl a 4) as [bs | w] eqn:Ea.
  - (* The add can be done. *)
    destruct (added_bytes_ok _ _ _ _ _ Ea) as [Hl Hok].
    assert (Ha : 0 <= a).
    { destruct (Hok 0%nat ltac:(lia)) as [v Hv]. apply added_byte_there in Hv. lia. }
    set (new := to_bytes 4 (u32 (of_bytes bs + x))).
    assert (Hn : List.length new = 4%nat) by apply to_bytes_length.
    destruct (in_word a b) as [[i [Hi E]] | Out].
    + (* The word covers the key. *)
      assert (Hafter : op (tget (key b) (put_added gl a new)) = None).
      { rewrite E. destruct (put_added_in gl a new i Ha ltac:(lia)) as [y [_ ->]]. apply N1. }
      destruct (op (tget (key b) gl)) as [[v c] |] eqn:Eo.
      * right. split; [| unfold single; rewrite Hafter; exact Logic.I].
        rewrite ?Al.
        assert (Hb : is_bad (added_bytes L (tset (key b) c gl) a 4)).
        { apply (added_bytes_is_bad L 4 _ a i Hi). apply (added_byte_other_cell L _ _ c).
          - rewrite <- E. apply tget_tset_same.
          - exact (N2 _ _ _ Eo). }
        destruct (added_bytes L (tset (key b) c gl) a 4); [destruct Hb | exact Logic.I].
      * rewrite Hafter. exact Logic.I.
    + (* It does not. *)
      assert (Hsame : tget (key b) (put_added gl a new) = tget (key b) gl).
      { apply put_added_out; [exact Ha |]. intros i Hi. apply Out. lia. }
      destruct (op (tget (key b) gl)) as [[v c] |] eqn:Eo.
      * left. rewrite ?Al, Hsame, Eo.
        rewrite (added_bytes_ext L 4 (tset (key b) c gl) gl a).
        2: { intros i Hi. apply tget_tset_other. intros F. apply (Out i Hi). symmetry. exact F. }
        rewrite Ea. do 2 eexists. split; [reflexivity | split; [reflexivity |]].
        intros p. fold new. rewrite tget_tset. rewrite !put_added_get by exact Ha. rewrite tget_tset.
        destruct (Pos.eqb_spec p (key b)) as [-> |]; [| reflexivity].
        pose proof (put_added_out gl a new (key b) Ha) as P. rewrite put_added_get in P by exact Ha.
        destruct (byte_at a new (key b)) eqn:Eb; [| reflexivity].
        exfalso. rewrite put_added_get in Hsame by exact Ha. rewrite Eb in Hsame.
        rewrite <- Hsame in Eo. rewrite N1 in Eo. discriminate.
      * rewrite Hsame, Eo. exact Logic.I.
  - (* The add is a fault. *)
    destruct (op (tget (key b) gl)) as [[v c] |] eqn:Eo; [| exact Logic.I].
    rewrite ?Al.
    destruct (added_bytes_bad _ _ _ _ _ Ea) as [i [Hi Hb]].
    assert (Hb' : is_bad (added_byte L (tset (key b) c gl) (a + Z.of_nat i))).
    { destruct (Pos.eq_dec (key (a + Z.of_nat i)) (key b)) as [E | E].
      - apply (added_byte_other_cell L _ _ c); [rewrite E; apply tget_tset_same | exact (N2 _ _ _ Eo)].
      - unfold added_byte in *. rewrite tget_tset_other by exact E. exact Hb. }
    pose proof (added_bytes_is_bad L 4 _ a i Hi Hb') as Hbad.
    destruct (added_bytes L (tset (key b) c gl) a 4); [destruct Hbad | exact Logic.I].
Qed.

Lemma of_to_bytes : forall z, 0 <= z < two32 -> of_bytes (to_bytes 4 z) = z.
Proof.
  intros z H. unfold two32 in H. cbn [to_bytes of_bytes].
  pose proof (Z.div_mod z 256 ltac:(lia)).
  pose proof (Z.div_mod (z / 256) 256 ltac:(lia)).
  pose proof (Z.div_mod (z / 256 / 256) 256 ltac:(lia)).
  assert (z / 256 / 256 / 256 < 256).
  { rewrite !Z.div_div by lia. apply Z.div_lt_upper_bound; lia. }
  assert (0 <= z / 256 / 256 / 256) by (repeat apply Z.div_pos; lia).
  rewrite (Z.mod_small (z / 256 / 256 / 256) 256) by lia. lia.
Qed.

Lemma u32_range : forall z, 0 <= u32 z < two32.
Proof. intros. unfold u32. apply Z.mod_pos_bound. reflexivity. Qed.

(** An add finds what the last one left. *)
Lemma added_bytes_after : forall L n gl a bs new, 0 <= a ->
  added_bytes L gl a n = Ok bs -> List.length new = n -> added_bytes L (put_added gl a new) a n = Ok new.
Proof.
  intros L n gl a bs new Ha H Hn.
  destruct (added_bytes_ok _ _ _ _ _ H) as [_ Hok]. clear H bs.
  assert (Hby : forall i, (i < n)%nat -> exists b, nth_error new i = Some b
                  /\ added_byte L (put_added gl a new) (a + Z.of_nat i) = Ok b).
  { intros i Hi. destruct (put_added_in gl a new i Ha ltac:(lia)) as [b [E1 E2]].
    exists b. split; [exact E1 |]. destruct (Hok i Hi) as [v Hv]. apply added_byte_there in Hv.
    destruct Hv as [T [_ _]]. unfold there in T. apply andb_prop in T. destruct T as [T1 T2].
    unfold added_byte. rewrite T1, E2. destruct (l_mem L (a + Z.of_nat i)); [reflexivity | discriminate]. }
  clear Hok. revert Hby. generalize (put_added gl a new) as g. intros g.
  clear Ha gl. revert a new Hn.
  induction n as [| n IH]; intros a new Hn H.
  - destruct new; [reflexivity | discriminate].
  - destruct new as [| b new]; [discriminate |]. cbn [added_bytes].
    destruct (H 0%nat ltac:(lia)) as [b0 [E1 E2]]. cbn in E1. injection E1 as <-.
    rewrite Z.add_0_r in E2. rewrite E2. rewrite (IH (a + 1) new).
    + reflexivity.
    + cbn in Hn. lia.
    + intros i Hi. destruct (H (S i) ltac:(lia)) as [b1 [E3 E4]]. exists b1. split; [exact E3 |].
      replace (a + 1 + Z.of_nat i) with (a + Z.of_nat (S i)) by lia. exact E4.
Qed.

Lemma aligned_words : forall a b, aligned a 4 = true -> aligned b 4 = true ->
  a = b \/ a + 4 <= b \/ b + 4 <= a.
Proof.
  intros a b Ha Hb. unfold aligned in *. apply Z.eqb_eq in Ha, Hb.
  pose proof (Z.div_mod a 4 ltac:(lia)). pose proof (Z.div_mod b 4 ltac:(lia)). lia.
Qed.

Lemma tcomm_word_word : forall gl L a x b y, tcomm gl (add_word L a x) (add_word L b y).
Proof.
  intros gl L a x b y. unfold tcomm, add_word.
  destruct (aligned a 4) eqn:Aa.
  2: { destruct (aligned b 4); [| exact Logic.I]. destruct (added_bytes L gl b 4); [| exact Logic.I].
       rewrite ?Aa. exact Logic.I. }
  destruct (aligned b 4) eqn:Ab.
  2: { destruct (added_bytes L gl a 4); [| exact Logic.I]. rewrite ?Ab. exact Logic.I. }
  destruct (Z.eq_dec a b) as [<- | Hab].
  - (* One word: the sum does not depend on the order. *)
    destruct (added_bytes L gl a 4) as [bs |] eqn:Ea; [| exact Logic.I].
    assert (Ha : 0 <= a).
    { destruct (added_bytes_ok _ _ _ _ _ Ea) as [_ Hok].
      destruct (Hok 0%nat ltac:(lia)) as [v Hv]. apply added_byte_there in Hv. lia. }
    left. rewrite ?Aa.
    rewrite !(added_bytes_after L 4 gl a bs) by (auto using to_bytes_length).
    rewrite !of_to_bytes by apply u32_range.
    do 2 eexists. split; [reflexivity | split; [reflexivity |]].
    intros p. rewrite !put_added_get by exact Ha.
    replace (u32 (u32 (of_bytes bs + x) + y)) with (u32 (u32 (of_bytes bs + y) + x)).
    2: { unfold u32. rewrite !Zplus_mod_idemp_l. f_equal. lia. }
    set (new := to_bytes 4 (u32 (u32 (of_bytes bs + y) + x))).
    destruct (byte_at a new p) eqn:E; [reflexivity |].
    assert (Hp : forall i, (i < 4)%nat -> p <> key (a + Z.of_nat i)).
    { intros i Hi ->. destruct (put_added_in gl a new i Ha) as [b [_ F]]; [unfold new; rewrite to_bytes_length; lia |].
      rewrite put_added_get, E in F by exact Ha.
      rewrite byte_at_key in E by lia.
      destruct (Z.leb_spec a (a + Z.of_nat i)); [| lia].
      destruct (Z.ltb_spec (a + Z.of_nat i) (a + Z.of_nat (List.length new))).
      - cbn [andb] in E. apply nth_error_None in E. unfold new in E, H0. rewrite to_bytes_length in *. lia.
      - unfold new in H0. rewrite to_bytes_length in H0. lia. }
    pose proof (put_added_out gl a (to_bytes 4 (u32 (of_bytes bs + x))) p Ha) as O1.
    pose proof (put_added_out gl a (to_bytes 4 (u32 (of_bytes bs + y))) p Ha) as O2.
    rewrite to_bytes_length in O1, O2. rewrite put_added_get in O1, O2 by exact Ha.
    rewrite (O1 Hp), (O2 Hp). reflexivity.
  - (* Two words: they share no byte. *)
    assert (Far : a + 4 <= b \/ b + 4 <= a) by (destruct (aligned_words a b Aa Ab) as [| [|]]; tauto).
    assert (Keep : forall a b new, 0 <= a -> List.length new = 4%nat -> a + 4 <= b \/ b + 4 <= a ->
              added_bytes L (put_added gl a new) b 4 = added_bytes L gl b 4 \/ b < 0).
    { intros a0 b0 new Ha0 Hn F. destruct (Z.ltb_spec b0 0); [right; assumption | left].
      apply added_bytes_ext. intros i Hi. apply put_added_out; [exact Ha0 |].
      intros j Hj E. apply key_is_the_address in E; lia. }
    assert (Neg : forall b g, b < 0 -> is_bad (added_bytes L g b 4)).
    { intros b0 g H. destruct (added_bytes L g b0 4) eqn:E; [| exact Logic.I].
      destruct (added_bytes_ok _ _ _ _ _ E) as [_ Hok].
      destruct (Hok 0%nat ltac:(lia)) as [v Hv]. apply added_byte_there in Hv. lia. }
    destruct (added_bytes L gl a 4) as [bs |] eqn:Ea.
    + assert (Ha : 0 <= a).
      { destruct (Z.ltb_spec a 0) as [F |]; [| assumption]. specialize (Neg a gl F). rewrite Ea in Neg. destruct Neg. }
      destruct (added_bytes L gl b 4) as [cs |] eqn:Eb.
      * assert (Hb : 0 <= b).
        { destruct (Z.ltb_spec b 0) as [F |]; [| assumption]. specialize (Neg b gl F). rewrite Eb in Neg. destruct Neg. }
        left. rewrite ?Aa, ?Ab.
        destruct (Keep a b (to_bytes 4 (u32 (of_bytes bs + x))) Ha (to_bytes_length _ _) Far) as [K1 | K1]; [| lia].
        destruct (Keep b a (to_bytes 4 (u32 (of_bytes cs + y))) Hb (to_bytes_length _ _) ltac:(tauto)) as [K2 | K2]; [| lia].
        rewrite K1, K2, Ea, Eb. do 2 eexists. split; [reflexivity | split; [reflexivity |]].
        intros p. rewrite !put_added_get by assumption.
        destruct (byte_at b _ p) eqn:F1, (byte_at a _ p) eqn:F2; try reflexivity.
        exfalso. rewrite <- (key_addr p) in F1, F2. rewrite byte_at_key in F1, F2 by auto using addr_nonneg.
        rewrite to_bytes_length in F1, F2.
        destruct (Z.leb_spec b (addr p)), (Z.ltb_spec (addr p) (b + Z.of_nat 4)); try discriminate.
        destruct (Z.leb_spec a (addr p)), (Z.ltb_spec (addr p) (a + Z.of_nat 4)); try discriminate. lia.
      * rewrite ?Ab.
        destruct (Keep a b (to_bytes 4 (u32 (of_bytes bs + x))) Ha (to_bytes_length _ _) Far) as [K1 | K1].
        -- rewrite K1, Eb. exact Logic.I.
        -- specialize (Neg b (put_added gl a (to_bytes 4 (u32 (of_bytes bs + x)))) K1).
           destruct (added_bytes L (put_added gl a (to_bytes 4 (u32 (of_bytes bs + x)))) b 4); [destruct Neg | exact Logic.I].
    + destruct (added_bytes L gl b 4) as [cs |] eqn:Eb; [| exact Logic.I].
      assert (Hb : 0 <= b).
      { destruct (Z.ltb_spec b 0) as [F |]; [| assumption]. specialize (Neg b gl F). rewrite Eb in Neg. destruct Neg. }
      rewrite ?Aa.
      destruct (Keep b a (to_bytes 4 (u32 (of_bytes cs + y))) Hb (to_bytes_length _ _) ltac:(tauto)) as [K1 | K1].
      * rewrite K1, Ea. exact Logic.I.
      * specialize (Neg a (put_added gl b (to_bytes 4 (u32 (of_bytes cs + y)))) K1).
        destruct (added_bytes L (put_added gl b (to_bytes 4 (u32 (of_bytes cs + y)))) a 4); [destruct Neg | exact Logic.I].
Qed.

(* ------------------------------------------------------------------ *)
(** ** Any two accesses of different threads                           *)
(* ------------------------------------------------------------------ *)

(** A set of threads: block and number. *)
Definition who := nat -> nat -> Prop.
Definition apart (S S' : who) : Prop := forall c t, S c t -> S' c t -> False.

(** The access is one the threads of [S] make. *)
Definition within (S : who) (p : prim) : Prop :=
  match p with
  | PRead c t _ | PCopy c t _ | PLand c t _ _ => S c t
  | PPut w _ _ => S (fst w) (snd w)
  | PSettle c => forall t, S c t
  | PGet _ | PAdd _ _ => True
  end.

Definition safe_prim (s : mem) (p : prim) : Prop :=
  match p with PLand c _ _ fl => safe (fst s c) fl | _ => True end.
Definition no_clash (p q : prim) : Prop :=
  match p, q with
  | PLand c _ _ fl, PLand d _ _ fl' => c = d -> forall x, In x (flying fl) -> In x (flying fl') -> False
  | _, _ => True
  end.

Lemma add_word_steady : forall L a x, steady (add_word L a x).
Proof.
  intros L a x t t' H. unfold add_word. destruct (aligned a 4); [| exact Logic.I].
  rewrite (added_bytes_ext L 4 t t') by auto.
  destruct (added_bytes L t' a 4); [| exact Logic.I]. split; [reflexivity |]. apply put_added_ext. exact H.
Qed.
Lemma land_steady : forall t d fl, steady (fun sh => Ok (0, fst (land_flight t d sh fl))).
Proof. intros t d fl u u' H. split; [reflexivity |]. apply land_flight_ext. exact H. Qed.
Lemma like_refl : forall X (r : res (Z * tree X)), like r r.
Proof. intros X [[x t] |]; simpl; auto. Qed.

Lemma prim_comm : forall L S S' p q s,
  apart S S' -> within S p -> within S' q -> safe_prim s p -> safe_prim s q -> no_clash p q ->
  comm_at s (prun L p) (prun L q).
Proof.
  intros L S S' p q s HS Hp Hq Sp Sq Hc.
  assert (Ht : forall c t u, S c t -> S' c u -> t <> u) by (intros c t u H1 H2 ->; eapply HS; eauto).
  destruct p as [c t a | c t a | c t d fl | a | w a v | a x | c],
           q as [e u b | e u b | e u d' fl' | b | w' b v' | b x' | e];
    try (eapply comm_apart_memories; reflexivity);
    try (apply comm_sym; eapply comm_apart_memories; reflexivity);
    cbn [within safe_prim no_clash] in *;
    try (destruct (Nat.eq_dec c e) as [<- | Hce];
         [first [exfalso; eapply HS; [apply Hp | apply Hq]; fail
                | eapply comm_one_block; [reflexivity | reflexivity |]]
         | eapply comm_other_blocks; [reflexivity | reflexivity | exact Hce]]);
    try (eapply comm_global; [reflexivity | reflexivity |]).
  - eapply tcomm_like; [apply single_steady | apply single_steady | intro; apply read_is_single | intro; apply read_is_single |].
    apply tcomm_single. intros _ _ _. apply read_meets_read. eauto.
  - eapply tcomm_like; [apply single_steady | apply single_steady | intro; apply read_is_single | intro; apply copy_is_single |].
    apply tcomm_single. intros _ _ _. apply read_meets_copy. eauto.
  - eapply tcomm_like; [apply single_steady | apply land_steady | intro; apply read_is_single | intro; apply like_refl |].
    apply tcomm_single_land; [apply read_kept_out; eauto | exact Sq].
  - apply tcomm_sym.
    eapply tcomm_like; [apply single_steady | apply single_steady | intro; apply read_is_single | intro; apply copy_is_single |].
    apply tcomm_single. intros _ _ _. apply read_meets_copy. intros E. eapply Ht; eauto.
  - eapply tcomm_like; [apply single_steady | apply single_steady | intro; apply copy_is_single | intro; apply copy_is_single |].
    apply tcomm_single. intros _ _ _. apply copy_meets_copy.
  - eapply tcomm_like; [apply single_steady | apply land_steady | intro; apply copy_is_single | intro; apply like_refl |].
    apply tcomm_single_land; [apply copy_kept_out; eauto | exact Sq].
  - apply tcomm_sym.
    eapply tcomm_like; [apply single_steady | apply land_steady | intro; apply read_is_single | intro; apply like_refl |].
    apply tcomm_single_land; [apply read_kept_out; intros E; eapply Ht; eauto | exact Sp].
  - apply tcomm_sym.
    eapply tcomm_like; [apply single_steady | apply land_steady | intro; apply copy_is_single | intro; apply like_refl |].
    apply tcomm_single_land; [apply copy_kept_out; intros E; eapply Ht; eauto | exact Sp].
  - apply tcomm_land_land; [eapply safe_placed; eauto | eapply safe_placed; eauto | exact (Hc eq_refl)].
  - eapply tcomm_like; [apply single_steady | apply single_steady | intro; apply get_is_single | intro; apply get_is_single |].
    apply tcomm_single. intros _ _ _. apply get_meets_get.
  - eapply tcomm_like; [apply single_steady | apply single_steady | intro; apply get_is_single | intro; apply put_is_single |].
    apply tcomm_single. intros _ _ _. apply get_meets_put.
  - eapply tcomm_like; [apply single_steady | apply add_word_steady | intro; apply get_is_single | intro; apply like_refl |].
    apply tcomm_single_word. apply get_not_an_add.
  - apply tcomm_sym.
    eapply tcomm_like; [apply single_steady | apply single_steady | intro; apply get_is_single | intro; apply put_is_single |].
    apply tcomm_single. intros _ _ _. apply get_meets_put.
  - eapply tcomm_like; [apply single_steady | apply single_steady | intro; apply put_is_single | intro; apply put_is_single |].
    apply tcomm_single. intros _ _ _. apply put_meets_put.
    intros <-. eapply HS; eauto.
  - eapply tcomm_like; [apply single_steady | apply add_word_steady | intro; apply put_is_single | intro; apply like_refl |].
    apply tcomm_single_word. apply put_not_an_add.
  - apply tcomm_sym.
    eapply tcomm_like; [apply single_steady | apply add_word_steady | intro; apply get_is_single | intro; apply like_refl |].
    apply tcomm_single_word. apply get_not_an_add.
  - apply tcomm_sym.
    eapply tcomm_like; [apply single_steady | apply add_word_steady | intro; apply put_is_single | intro; apply like_refl |].
    apply tcomm_single_word. apply put_not_an_add.
  - apply tcomm_word_word.
  Unshelve. all: exact 0%nat.
Qed.

(* ------------------------------------------------------------------ *)
(** ** Two programs of accesses                                        *)
(* ------------------------------------------------------------------ *)

(** Changing places passes from one access and the rest to the whole. *)
Lemma comm_step : forall A B L p (k : Z -> prog A) (g : mem -> res (B * mem)) s,
  respects g -> comm_at s (prun L p) g ->
  (forall z s1, prun L p s = Ok (z, s1) -> comm_at s1 (run L (k z)) g) ->
  comm_at s (run L (Do p k)) g.
Proof.
  intros A B L p k g s Hg H Hk. unfold comm_at in *. cbn [run].
  destruct (prun L p s) as [[z s1] | w] eqn:Ep.
  - specialize (Hk z s1 eq_refl).
    destruct (g s) as [[y s2] | w'] eqn:Eg.
    + destruct H as [[s12 [s21 [H1 [H2 H3]]]] | [H1 H2]].
      * rewrite H2. rewrite H1 in Hk.
        pose proof (run_respects A L (k z) _ _ H3) as R.
        destruct (run L (k z) s1) as [[x t1] | w1] eqn:Er.
        -- destruct Hk as [[t12 [t21 [K1 [K2 K3]]]] | [K1 K2]].
           ++ left. rewrite K2 in R. destruct (run L (k z) s21) as [[x' t21'] |]; [| destruct R].
              destruct R as [<- R]. exists t12, t21'. split; [exact K1 | split; [reflexivity |]].
              eapply mem_eq_trans; eauto.
           ++ right. split; [exact K1 |]. destruct (run L (k z) s12) as [[] |]; [destruct K2 |].
              destruct (run L (k z) s21) as [[] |]; [destruct R | exact Logic.I].
        -- destruct (run L (k z) s12) as [[] |]; [destruct Hk |].
           destruct (run L (k z) s21) as [[] |]; [destruct R | exact Logic.I].
      * destruct (prun L p s2) as [[] |]; [destruct H2 |].
        destruct (run L (k z) s1) as [[x t1] | w1]; [| exact Logic.I].
        right. split; [| exact Logic.I].
        destruct (g s1) as [[] |]; [destruct H1 |]. exact Hk.
    + destruct (run L (k z) s1) as [[x t1] | w1]; [| exact Logic.I].
      destruct (g s1) as [[] |]; [destruct H |]. exact Hk.
  - destruct (g s) as [[y s2] |]; [| exact Logic.I].
    destruct (prun L p s2) as [[] |]; [destruct H | exact Logic.I].
Qed.

Lemma comm_ret : forall A B L (x : A) (g : mem -> res (B * mem)) s, comm_at s (run L (Ret x)) g.
Proof.
  intros. unfold comm_at. cbn [run]. destruct (g s) as [[y s2] | w] eqn:E; [| exact Logic.I].
  left. exists s2, s2. auto using mem_eq_refl.
Qed.
Lemma comm_fail : forall A B L w (g : mem -> res (B * mem)) s, comm_at s (run (A := A) L (Fail w)) g.
Proof. intros. unfold comm_at. cbn [run]. destruct (g s) as [[y s2] |]; exact Logic.I. Qed.

(** A program with no landing in it. *)
Fixpoint calls {A} (S : who) (p : prog A) : Prop :=
  match p with
  | Ret _ | Fail _ => True
  | Do q k => within S q /\ match q with PLand _ _ _ _ => False | _ => True end /\ forall z, calls S (k z)
  end.

(** A program is one of two kinds: it lands nothing, or it is one landing. *)
Inductive tidy {A} (S : who) (s : mem) : prog A -> Prop :=
| tidy_calls : forall p, calls S p -> tidy S s p
| tidy_land : forall c t d fl k x, S c t -> safe (fst s c) fl -> (forall z, k z = Ret x) ->
    tidy S s (Do (PLand c t d fl) k).

Definition lands {A} (p : prog A) : option (nat * list Z) :=
  match p with Do (PLand c _ _ fl) _ => Some (c, flying fl) | _ => None end.
Definition no_meeting (a b : option (nat * list Z)) : Prop :=
  match a, b with
  | Some (c, l), Some (d, l') => c = d -> forall x, In x l -> In x l' -> False
  | _, _ => True
  end.

(** An access never ends a flight, except a landing. *)
Lemma flight_kept : forall L p s z s1, prun L p s = Ok (z, s1) ->
  match p with PLand _ _ _ _ => False | _ => True end ->
  forall c q, tget q (fst s c) = Some InFlight -> tget q (fst s1 c) = Some InFlight.
Proof.
  intros L p [f g] z s1 H Hl c q Hq. cbn [fst] in *.
  destruct p as [e t a | e t a | e t d fl | a | w a v | a x | e]; try (destruct Hl; fail);
    cbn [prun fst snd] in H.
  - pose proof (read_is_single L t a (f e)) as K. destruct (read_shared L t (f e) a) as [[v sh] |]; [| discriminate].
    injection H as _ <-. cbn [fst]. unfold upd. destruct (Nat.eqb_spec c e) as [-> |]; [| exact Hq].
    unfold single, op_read in K. destruct (inside L a); [| destruct K].
    destruct (tget (key a) (f e)) as [[| [y |] w r] |] eqn:E; cbn in K; try (destruct K; fail).
    destruct (mine t w); [| destruct K]. destruct K as [_ K]. rewrite <- K, tget_tset.
    destruct (Pos.eqb_spec q (key a)) as [-> |]; [congruence | exact Hq].
  - pose proof (copy_is_single L t a (f e)) as K. destruct (start_copy L t (f e) a) as [sh |]; [| discriminate].
    injection H as _ <-. cbn [fst]. unfold upd. destruct (Nat.eqb_spec c e) as [-> |]; [| exact Hq].
    unfold single, op_copy in K. destruct (inside L a); [| destruct K].
    destruct (was (tget (key a) (f e))) as [| v w r]; cbn in K; try (destruct K; fail).
    destruct (mine t w && only_mine t r); [| destruct K]. destruct K as [_ K]. rewrite <- K, tget_tset.
    destruct (Pos.eqb_spec q (key a)) as [-> |]; [reflexivity | exact Hq].
  - destruct (read_global L g a) as [[v g'] |]; [| discriminate]. injection H as _ <-. exact Hq.
  - destruct (store_global L w g a v) as [g' |]; [| discriminate]. injection H as _ <-. exact Hq.
  - destruct (aligned a 4); [| discriminate].
    destruct (added_bytes L g a 4) as [bs |]; [| discriminate]. injection H as _ <-. exact Hq.
  - injection H as _ <-. cbn [fst]. unfold upd. destruct (Nat.eqb_spec c e) as [-> |]; [| exact Hq].
    rewrite tget_tmap, Hq. reflexivity.
Qed.

Lemma safe_kept : forall L p s z s1 c fl, prun L p s = Ok (z, s1) ->
  match p with PLand _ _ _ _ => False | _ => True end -> safe (fst s c) fl -> safe (fst s1 c) fl.
Proof.
  intros L p s z s1 c fl H Hl Hs x Hx. destruct (Hs x Hx) as [H1 H2]. split; [exact H1 |].
  eapply flight_kept; eauto.
Qed.

Lemma prog_comm : forall A B L S S' (p : prog A) (q : prog B) s,
  apart S S' -> tidy S s p -> tidy S' s q -> no_meeting (lands p) (lands q) ->
  comm_at s (run L p) (run L q).
Proof.
  intros A B L S S' p q s HS Hp Hq Hm.
  (* One access against a program that lands nothing. *)
  assert (One : forall (q : prog B) r s, within S r -> calls S' q ->
            safe_prim s r -> comm_at s (prun L r) (run L q)).
  { clear p q s Hp Hq Hm. intros q r. induction q as [y | w | q k IH]; intros s Hr Hq Sr;
      [apply comm_sym, comm_ret | apply comm_sym, comm_fail |].
    destruct Hq as [Hq [Hl Hk]]. apply comm_sym. apply comm_step; [apply prun_respects | |].
    - apply comm_sym. apply (prim_comm L S S'); auto.
      + destruct q; auto. destruct Hl.
      + destruct r, q; auto; destruct Hl.
    - intros z s1 E. apply comm_sym. apply IH; [exact Hr | apply Hk |].
      destruct r; auto. cbn [safe_prim] in *. eapply safe_kept; eauto. }
  inversion Hp as [p' Cp | c t d fl k x Hc Hsafe Hk]; subst; clear Hp.
  - inversion Hq as [q' Cq | c t d fl k x Hc Hsafe Hk]; subst; clear Hq.
    + (* Neither lands. *)
      clear Hm. revert s. induction p as [x | w | p k IH]; intros s; [apply comm_ret | apply comm_fail |].
      destruct Cp as [Hp [Hl Hk]]. apply comm_step; [apply run_respects | |].
      * apply One; auto. destruct p; auto. destruct Hl.
      * intros z s1 E. apply IH. apply Hk.
    + (* The second is a landing. *)
      clear Hm. revert s Hsafe. induction p as [y | w | p k' IH]; intros s Hsafe; [apply comm_ret | apply comm_fail |].
      destruct Cp as [Hp [Hl Hk']]. apply comm_step; [apply run_respects | |].
      * apply comm_sym. apply comm_step; [apply prun_respects | |].
        -- apply comm_sym. apply (prim_comm L S S'); auto.
           ++ destruct p; auto. destruct Hl.
           ++ destruct p; auto. destruct Hl.
        -- intros z s1 E. rewrite Hk. apply comm_ret.
      * intros z s1 E. apply IH; [apply Hk' |]. eapply safe_kept; eauto.
  - apply comm_step; [apply run_respects | |].
    + inversion Hq as [q' Cq | c' t' d' fl' k' x' Hc' Hsafe' Hk']; subst; clear Hq.
      * apply One; auto.
      * apply comm_sym. apply comm_step; [apply prun_respects | |].
        -- apply comm_sym. apply (prim_comm L S S'); auto.
        -- intros z s1 E. rewrite Hk'. apply comm_ret.
    + intros z s1 E. rewrite Hk. apply comm_ret.
Qed.

(* ------------------------------------------------------------------ *)
(** ** The instructions as programs of accesses                        *)
(* ------------------------------------------------------------------ *)

Definition plift {A} (r : res A) : prog A := match r with Ok x => Ret x | Bad w => Fail w end.

Fixpoint copy_all (c t : nat) (a : Z) (n : nat) : prog unit :=
  match n with O => Ret tt | S m => Do (PCopy c t a) (fun _ => copy_all c t (a + 1) m) end.
Fixpoint read_all (c t : nat) (a : Z) (n : nat) : prog (list Z) :=
  match n with
  | O => Ret []
  | S m => Do (PRead c t a) (fun v => pbind (read_all c t (a + 1) m) (fun l => Ret (v :: l)))
  end.
Fixpoint get_all (a : Z) (n : nat) : prog (list Z) :=
  match n with
  | O => Ret []
  | S m => Do (PGet a) (fun v => pbind (get_all (a + 1) m) (fun l => Ret (v :: l)))
  end.
Fixpoint put_all (w : nat * nat) (a : Z) (bs : list Z) : prog unit :=
  match bs with [] => Ret tt | b :: rest => Do (PPut w a b) (fun _ => put_all w (a + 1) rest) end.
Fixpoint rows_all (c first : nat) (addrs : list Z) : prog (list (list Z)) :=
  match addrs with
  | [] => Ret []
  | a :: rest =>
      if aligned a 16 then
        pbind (read_all c first a 16) (fun r => pbind (rows_all c (S first) rest) (fun s => Ret (r :: s)))
      else Fail ""
  end.

(** An instruction that touches no memory. *)
Definition still_prog (k : kernel) (L : launch) (c t : nat) (th : thread) (o : op) : prog thread :=
  match exec k L c t th Leaf Leaf o with Ok (th', _, _) => Ret th' | Bad w => Fail w end.

Definition after_wait (t : nat) (done : nat -> bool) (th : thread) : thread := fst (waited t done th Leaf).

Definition exec_prog (k : kernel) (L : launch) (c t : nat) (th : thread) (o : op) : prog thread :=
  match o with
  | CpAsync a o' ga go n =>
      pbind (plift (get (rs th) a)) (fun s => pbind (plift (get (rds th) ga)) (fun g =>
      pbind (plift (get (rs th) n)) (fun m =>
      if aligned (s + o') 16 && aligned (g + go) 16 then
        pbind (copy_all c t (s + o') 16) (fun _ =>
        pbind (if m =? 16 then get_all (g + go) 16 else if m =? 0 then Ret (repeat 0 16) else Fail "") (fun bs =>
        Ret (mk_thread (live th) (S (pc th)) (rs th) (rds th) (ps th) (commits th)
               (flight th ++ [(commits th, s + o', bs)]))))
      else Fail "")))
  | CpWaitGroup n =>
      let done := fun g => Nat.ltb (g + n) (commits th) in
      Do (PLand c t done (flight th)) (fun _ => Ret (after_wait t done th))
  | CpWaitAll => Do (PLand c t (fun _ => true) (flight th)) (fun _ => Ret (after_wait t (fun _ => true) th))
  | StV2 a o' v w =>
      pbind (plift (get (rds th) a)) (fun g => pbind (plift (get (rs th) v)) (fun x =>
      pbind (plift (get (rs th) w)) (fun y =>
      if aligned (g + o') 8 then
        pbind (put_all (c, t) (g + o') (to_bytes 4 x ++ to_bytes 4 y)) (fun _ => Ret (next th))
      else Fail "")))
  | RedAdd a o' v =>
      pbind (plift (get (rds th) a)) (fun g => pbind (plift (get (rs th) v)) (fun x =>
      Do (PAdd (g + o') x) (fun _ => Ret (next th))))
  | LdGlobalU32 d a =>
      pbind (plift (get (rds th) a)) (fun g =>
      if aligned g 4 then pbind (get_all g 4) (fun bs => Ret (to32 th d (of_bytes bs))) else Fail "")
  | StGlobalU64 a v =>
      pbind (plift (get (rds th) a)) (fun g => pbind (plift (get (rds th) v)) (fun x =>
      if aligned g 8 then pbind (put_all (c, t) g (to_bytes 8 x)) (fun _ => Ret (next th)) else Fail ""))
  | _ => still_prog k L c t th o
  end.

(** The memory a program leaves, by what the semantics' own functions leave. *)
Definition with_shared {A} (s : mem) (c : nat) (r : res (A * tree scell)) : res (A * mem) :=
  match r with Ok (x, sh) => Ok (x, (upd (fst s) c sh, snd s)) | Bad w => Bad w end.
Definition with_global {A} (s : mem) (r : res (A * tree gcell)) : res (A * mem) :=
  match r with Ok (x, g) => Ok (x, (fst s, g)) | Bad w => Bad w end.

Lemma upd_upd : forall f c a b d, upd (upd f c a) c b d = upd f c b d.
Proof. intros. unfold upd. destruct (Nat.eqb d c); reflexivity. Qed.
Lemma upd_self : forall f c d, upd f c (f c) d = f d.
Proof. intros. unfold upd. destruct (Nat.eqb_spec d c); congruence. Qed.

Lemma copy_all_is : forall L c t n s a,
  rsame (run L (copy_all c t a n) s)
        (with_shared s c (do sh <- start_copy_bytes L t (fst s c) a n; Ok (tt, sh))).
Proof.
  induction n; intros [f g] a; cbn [copy_all run start_copy_bytes with_shared prun fst snd].
  - split; [reflexivity |]. split; [| reflexivity]. intros d p. cbn [fst]. rewrite upd_self. reflexivity.
  - destruct (start_copy L t (f c) a) as [sh |]; [| exact Logic.I].
    specialize (IHn (upd f c sh, g) (a + 1)). cbn [fst snd] in IHn. rewrite upd_same in IHn.
    eapply rsame_trans; [exact IHn |].
    destruct (start_copy_bytes L t sh (a + 1) n) as [sh' |]; [| exact Logic.I].
    split; [reflexivity |]. split; [| reflexivity]. intros d p. cbn [fst]. rewrite upd_upd. reflexivity.
Qed.

Lemma read_all_is : forall L c t n s a,
  rsame (run L (read_all c t a n) s) (with_shared s c (read_shared_bytes L t (fst s c) a n)).
Proof.
  induction n; intros [f g] a; cbn [read_all run read_shared_bytes with_shared prun fst snd].
  - split; [reflexivity |]. split; [| reflexivity]. intros d p. cbn [fst]. rewrite upd_self. reflexivity.
  - destruct (read_shared L t (f c) a) as [[v sh] |]; [| exact Logic.I]. cbn [fst snd].
    specialize (IHn (upd f c sh, g) (a + 1)). cbn [fst snd] in IHn. rewrite upd_same in IHn.
    rewrite run_pbind. destruct (run L (read_all c t (a + 1) n) (upd f c sh, g)) as [[l s1] |];
      destruct (read_shared_bytes L t sh (a + 1) n) as [[l' sh'] |]; simpl in IHn; try tauto; try exact Logic.I.
    destruct IHn as [-> IH]. cbn [run fst snd with_shared]. split; [reflexivity |].
    eapply mem_eq_trans; [exact IH |]. split; [| reflexivity]. intros d p. cbn [fst]. rewrite upd_upd. reflexivity.
Qed.

Lemma get_all_is : forall L n s a, run L (get_all a n) s = with_global s (read_global_bytes L (snd s) a n).
Proof.
  induction n; intros [f g] a; cbn [get_all run read_global_bytes with_global prun fst snd]; [reflexivity |].
  destruct (read_global L g a) as [[v g'] |]; [| reflexivity]. cbn [fst snd].
  rewrite run_pbind, IHn. cbn [fst snd].
  destruct (read_global_bytes L g' (a + 1) n) as [[l g''] |]; reflexivity.
Qed.

Lemma put_all_is : forall L w bs s a,
  run L (put_all w a bs) s = with_global s (do g <- store_global_bytes L w (snd s) a bs; Ok (tt, g)).
Proof.
  induction bs; intros [f g] a0; cbn [put_all run store_global_bytes with_global prun fst snd]; [reflexivity |].
  destruct (store_global L w g a0 a) as [g' |]; [| reflexivity]. rewrite IHbs. cbn [fst snd].
  destruct (store_global_bytes L w g' (a0 + 1) bs); reflexivity.
Qed.

Lemma rows_all_is : forall L c addrs first s,
  rsame (run L (rows_all c first addrs) s) (with_shared s c (read_rows L first (fst s c) addrs)).
Proof.
  induction addrs as [| a addrs IH]; intros first [f g]; cbn [rows_all read_rows].
  - cbn [run with_shared fst snd]. split; [reflexivity |]. split; [| reflexivity].
    intros d p. cbn [fst]. rewrite upd_self. reflexivity.
  - destruct (aligned a 16); [| exact Logic.I]. rewrite run_pbind.
    pose proof (read_all_is L c first 16 (f, g) a) as R. cbn [fst snd] in *.
    destruct (run L (read_all c first a 16) (f, g)) as [[r s1] |];
      destruct (read_shared_bytes L first (f c) a 16) as [[r' sh] |]; cbn [rsame with_shared fst snd] in R; try tauto; try exact Logic.I.
    destruct R as [-> R]. rewrite run_pbind. cbn [fst snd].
    pose proof (run_respects _ L (rows_all c (S first) addrs) _ _ R) as R2.
    specialize (IH (S first) (upd f c sh, g)). cbn [fst snd] in IH. rewrite upd_same in IH.
    pose proof (rsame_trans _ _ _ _ R2 IH) as R3.
    destruct (run L (rows_all c (S first) addrs) s1) as [[l s2] |];
      destruct (read_rows L (S first) sh addrs) as [[l' sh'] |]; cbn [rsame with_shared fst snd] in R3; try tauto; try exact Logic.I.
    destruct R3 as [-> R3]. cbn [run with_shared fst snd]. split; [reflexivity |].
    eapply mem_eq_trans; [exact R3 |]. split; [| reflexivity]. intros d p. cbn [fst]. rewrite upd_upd. reflexivity.
Qed.

Lemma snd_land : forall t done fl sh sh', snd (land_flight t done sh fl) = snd (land_flight t done sh' fl).
Proof.
  induction fl as [| [[g a] bs] fl IH]; intros sh sh'; cbn [land_flight]; [reflexivity |].
  destruct (done g); [apply IH |]. specialize (IH sh sh').
  destruct (land_flight t done sh fl), (land_flight t done sh' fl). cbn [snd] in *. congruence.
Qed.

Lemma waited_is : forall t done th sh,
  waited t done th sh = (after_wait t done th, fst (land_flight t done sh (flight th))).
Proof.
  intros. unfold after_wait, waited. pose proof (snd_land t done (flight th) sh Leaf) as E.
  destruct (land_flight t done sh (flight th)), (land_flight t done Leaf (flight th)). cbn [fst snd] in *.
  subst. reflexivity.
Qed.

Definition whole (s : mem) (c : nat) (r : res (thread * tree scell * tree gcell)) : res (thread * mem) :=
  match r with Ok (th, sh, gl) => Ok (th, (upd (fst s) c sh, gl)) | Bad w => Bad w end.

Lemma run_plift : forall A B L (r : res A) (f : A -> prog B) s,
  run L (pbind (plift r) f) s = match r with Ok x => run L (f x) s | Bad w => Bad w end.
Proof. intros A B L [x | w] f s; reflexivity. Qed.

Theorem exec_is_its_program : forall k L c t th o s, kind_of o = OneThread ->
  rsame (run L (exec_prog k L c t th o) s) (whole s c (exec k L c t th (fst s c) (snd s) o)).
Proof.
  intros k L c t th o [f g] Hk.
  assert (Same : forall x, rsame (Ok (x, (f, g))) (whole (f, g) c (Ok (x, f c, g)))).
  { intros x. split; [reflexivity |]. split; [| reflexivity]. intros d p. cbn [fst]. rewrite upd_self. reflexivity. }
  destruct o; try discriminate; cbn [exec_prog fst snd];
    try (unfold still_prog; cbn [exec];
         repeat match goal with |- context [match ?x with _ => _ end] =>
           match x with context [match _ with _ => _ end] => fail 1 | _ => destruct x end end;
         solve [exact Logic.I | apply Same]).
  - (* cp.async *)
    cbn [exec]. rewrite run_plift. destruct (get (rs th) a) as [s |]; [| exact Logic.I].
    rewrite run_plift. destruct (get (rds th) ga) as [g0 |]; [| exact Logic.I].
    rewrite run_plift. destruct (get (rs th) n) as [m |]; [| exact Logic.I]. cbv zeta.
    destruct (aligned (s + o) 16 && aligned (g0 + go) 16); [| exact Logic.I].
    rewrite run_pbind. pose proof (copy_all_is L c t 16 (f, g) (s + o)) as R. cbn [fst snd] in R.
    destruct (run L (copy_all c t (s + o) 16) (f, g)) as [[[] s1] |];
      destruct (start_copy_bytes L t (f c) (s + o) 16) as [sh |]; cbn [rsame with_shared fst snd] in R; try tauto; try exact Logic.I.
    destruct R as [_ R]. rewrite run_pbind.
    set (Q := if m =? 16 then get_all (g0 + go) 16 else if m =? 0 then Ret (repeat 0 16) else Fail "").
    assert (RQ : rsame (run L Q (upd f c sh, g))
      (with_global (upd f c sh, g) (if m =? 16 then read_global_bytes L g (g0 + go) 16
        else if m =? 0 then Ok (repeat 0 16, g) else Bad "a copy of a size other than 0 or 16"%string))).
    { unfold Q. destruct (m =? 16); [rewrite get_all_is; apply rsame_refl |].
      destruct (m =? 0); [apply rsame_refl | exact Logic.I]. }
    pose proof (rsame_trans _ _ _ _ (run_respects _ L Q _ _ R) RQ) as R3. clearbody Q.
    destruct (run L Q s1) as [[bs s2] |];
      destruct (if m =? 16 then read_global_bytes L g (g0 + go) 16
        else if m =? 0 then Ok (repeat 0 16, g) else Bad "a copy of a size other than 0 or 16"%string) as [[bs' g'] |];
      cbn [rsame with_global fst snd] in R3; try tauto; try exact Logic.I.
    destruct R3 as [-> R3]. cbn [run whole fst snd]. split; [reflexivity | exact R3].
  - (* wait_group *)
    cbn [exec]. cbv zeta. rewrite waited_is. cbn [run prun whole fst snd]. apply rsame_refl.
  - (* wait_all *)
    cbn [exec]. cbv zeta. rewrite waited_is. cbn [run prun whole fst snd]. apply rsame_refl.
  - (* st.global.v2 *)
    cbn [exec]. rewrite run_plift. destruct (get (rds th) a) as [g0 |]; [| exact Logic.I].
    rewrite run_plift. destruct (get (rs th) v) as [x |]; [| exact Logic.I].
    rewrite run_plift. destruct (get (rs th) w) as [y |]; [| exact Logic.I].
    destruct (aligned (g0 + o) 8); [| exact Logic.I].
    rewrite run_pbind, put_all_is. cbn [fst snd].
    destruct (store_global_bytes L (c, t) g (g0 + o) (to_bytes 4 x ++ to_bytes 4 y)) as [g' |]; [| exact Logic.I].
    cbn [with_global run whole fst snd]. split; [reflexivity |]. split; [| reflexivity].
    intros d p. cbn [fst]. rewrite upd_self. reflexivity.
  - (* red *)
    cbn [exec]. rewrite run_plift. destruct (get (rds th) a) as [g0 |]; [| exact Logic.I].
    rewrite run_plift. destruct (get (rs th) v) as [x |]; [| exact Logic.I].
    cbn [run prun]. destruct (aligned (g0 + o) 4); [| exact Logic.I]. cbn [fst snd].
    remember (added_bytes L g (g0 + o) 4) as r. destruct r as [bs |]; [| exact Logic.I].
    cbn [whole fst snd]. split; [reflexivity |]. split; [| reflexivity].
    intros d p. cbn [fst]. rewrite upd_self. reflexivity.
  - (* ld.global.u32 *)
    cbn [exec]. rewrite run_plift. destruct (get (rds th) a) as [g0 |]; [| exact Logic.I].
    destruct (aligned g0 4); [| exact Logic.I]. rewrite run_pbind, get_all_is. cbn [fst snd].
    destruct (read_global_bytes L g g0 4) as [[bs g'] |]; [| exact Logic.I].
    cbn [with_global run whole fst snd]. split; [reflexivity |]. split; [| reflexivity].
    intros e p. cbn [fst]. rewrite upd_self. reflexivity.
  - (* st.global.u64 *)
    cbn [exec]. rewrite run_plift. destruct (get (rds th) a) as [g0 |]; [| exact Logic.I].
    rewrite run_plift. destruct (get (rds th) v) as [x |]; [| exact Logic.I].
    destruct (aligned g0 8); [| exact Logic.I]. rewrite run_pbind, put_all_is. cbn [fst snd].
    destruct (store_global_bytes L (c, t) g g0 (to_bytes 8 x)) as [g' |]; [| exact Logic.I].
    cbn [with_global run whole fst snd]. split; [reflexivity |]. split; [| reflexivity].
    intros d p. cbn [fst]. rewrite upd_self. reflexivity.
Qed.

(** A warp-wide instruction as a program. *)
Definition warp_prog (L : launch) (c first : nat) (ts : list thread) (o : op) : prog (list thread) :=
  match o with
  | LdMatrix d a off =>
      pbind (plift (all (fun t => do v <- get (rs t) a; Ok (v + off)) ts)) (fun ads =>
      pbind (rows_all c first ads) (fun rows =>
      Ret (each_lane (fun l t => put4 t d (ldmatrix_reg rows l)) 0 ts)))
  | _ => match exec_warp L first ts Leaf o with Ok (ts', _) => Ret ts' | Bad w => Fail w end
  end.

Theorem warp_is_its_program : forall L c first ts o s,
  rsame (run L (warp_prog L c first ts o) s) (with_shared s c (exec_warp L first ts (fst s c) o)).
Proof.
  intros L c first ts o [f g].
  assert (Same : forall x : list thread, rsame (Ok (x, (f, g))) (with_shared (f, g) c (Ok (x, f c)))).
  { intros x. split; [reflexivity |]. split; [| reflexivity]. intros d p. cbn [fst]. rewrite upd_self. reflexivity. }
  destruct o; cbn [warp_prog exec_warp]; try exact Logic.I.
  - rewrite run_plift. destruct (all _ ts) as [ads |]; [| exact Logic.I].
    rewrite run_pbind. pose proof (rows_all_is L c ads first (f, g)) as R. cbn [fst snd] in *.
    destruct (run L (rows_all c first ads) (f, g)) as [[rows s1] |];
      destruct (read_rows L first (f c) ads) as [[rows' sh] |]; cbn [rsame with_shared fst snd] in R; try tauto; try exact Logic.I.
    destruct R as [-> R]. cbn [run with_shared fst snd]. split; [reflexivity | exact R].
  - destruct (all (fun t => get4 t a) ts) as [ra |]; [| exact Logic.I].
    destruct (all (fun t => get2 t b) ts) as [rb |]; [| exact Logic.I].
    destruct (all (fun t => get4 t c0) ts) as [rc |]; [| exact Logic.I]. apply Same.
Qed.

(* ------------------------------------------------------------------ *)
(** ** The machine: its threads and its memory                         *)
(* ------------------------------------------------------------------ *)

Definition th_of (m : machine) (c : nat) : option (list thread) := option_map threads (nth_error (blocks m) c).
Definition mem_of (m : machine) : mem :=
  (fun c => match nth_error (blocks m) c with Some b => smem b | None => Leaf end, gmem m).

(** The same threads, and the same cell at every address. *)
Definition meq (m m' : machine) : Prop :=
  (forall c, th_of m c = th_of m' c) /\ mem_eq (mem_of m) (mem_of m').

Lemma meq_refl : forall m, meq m m.
Proof. split; auto using mem_eq_refl. Qed.
Lemma meq_sym : forall m m', meq m m' -> meq m' m.
Proof. intros m m' [H1 H2]. split; auto using mem_eq_sym. Qed.
Lemma meq_trans : forall a b c, meq a b -> meq b c -> meq a c.
Proof. intros a b c [H1 H2] [H3 H4]. split; [intros; rewrite H1; auto | eapply mem_eq_trans; eauto]. Qed.

Lemma nth_error_put_same : forall A (l : list A) n x y, nth_error l n = Some y -> nth_error (put l n x) n = Some x.
Proof. induction l; intros [| n] x y H; simpl in *; try discriminate; eauto. Qed.
Lemma nth_error_put_other : forall A (l : list A) n i x, i <> n -> nth_error (put l n x) i = nth_error l i.
Proof.
  induction l; intros [| n] [| i] x H; simpl; try congruence; try reflexivity. apply IHl. congruence.
Qed.
Lemma length_put : forall A (l : list A) n x, List.length (put l n x) = List.length l.
Proof. induction l; intros [| n] x; simpl; auto. Qed.

Lemma with_block_is : forall m c b b' gl, nth_error (blocks m) c = Some b ->
  (forall d, th_of (with_block m c b' gl) d = if Nat.eqb d c then Some (threads b') else th_of m d)
  /\ mem_eq (mem_of (with_block m c b' gl)) (upd (fst (mem_of m)) c (smem b'), gl).
Proof.
  intros m c b b' gl H. unfold with_block, th_of, mem_of, upd. cbn [blocks gmem fst snd]. split.
  - intros d. destruct (Nat.eqb_spec d c) as [-> |].
    + rewrite (nth_error_put_same _ _ _ _ _ H). reflexivity.
    + rewrite nth_error_put_other by assumption. reflexivity.
  - split; [| reflexivity]. cbn [fst]. intros d p. destruct (Nat.eqb_spec d c) as [-> |].
    + rewrite (nth_error_put_same _ _ _ _ _ H). reflexivity.
    + rewrite nth_error_put_other by assumption. reflexivity.
Qed.

(* ------------------------------------------------------------------ *)
(** ** An action: which threads, and which program                     *)
(* ------------------------------------------------------------------ *)

Definition block_of (a : action) : nat := match a with AThread c _ | AWarp c _ | ABlock c => c end.
Definition covers (a : action) (i : nat) : Prop :=
  match a with AThread _ t => i = t | AWarp _ w => (32 * w <= i < 32 * w + 32)%nat | ABlock _ => True end.
Definition of (a : action) : who := fun c t => c = block_of a /\ covers a t.

Definition part (a : action) (ts : list thread) : list thread :=
  match a with
  | AThread _ t => match nth_error ts t with Some th => [th] | None => [] end
  | AWarp _ w => warp_of w ts
  | ABlock _ => ts
  end.
Definition put_part (a : action) (ts new : list thread) : list thread :=
  match a with
  | AThread _ t => match new with [x] => put ts t x | _ => ts end
  | AWarp _ w => put_warp w ts new
  | ABlock _ => new
  end.

(** What the action's threads do, if they can move. *)
Definition todo (k : kernel) (L : launch) (a : action) (mine : list thread) : option (prog (list thread)) :=
  match a with
  | AThread c t =>
      match mine with
      | [th] =>
          match look k th with
          | Ended => None
          | Wrong w => Some (Fail w)
          | Skips => Some (Ret [next th])
          | Runs o =>
              match kind_of o with
              | OneThread => Some (pbind (exec_prog k L c t th o) (fun th' => Ret [th']))
              | _ => None
              end
          end
      | _ => None
      end
  | AWarp c w =>
      match common_op k WarpWide mine with
      | Some o => Some (if negb (Nat.eqb (List.length mine) 32) then Fail ""%string
                        else warp_prog L c (32 * w) mine o)
      | None => None
      end
  | ABlock c =>
      match common_op k BlockWide mine with
      | Some _ => Some (Do (PSettle c) (fun _ => Ret (map next mine)))
      | None => None
      end
  end.

(** The outcome is the program's: new threads in their places, its memory. *)
Definition outcome_is (m : machine) (a : action) (ts : list thread)
    (r : res (list thread * mem)) (o : outcome) : Prop :=
  match r, o with
  | Ok (new, s), Moved m' =>
      (forall d, th_of m' d = if Nat.eqb d (block_of a) then Some (put_part a ts new) else th_of m d)
      /\ mem_eq (mem_of m') s
  | Bad _, Faults _ => True
  | _, _ => False
  end.

Lemma th_of_block : forall m c ts, th_of m c = Some ts ->
  exists b, nth_error (blocks m) c = Some b /\ threads b = ts /\ fst (mem_of m) c = smem b.
Proof.
  intros m c ts H. unfold th_of in H. destruct (nth_error (blocks m) c) as [b |] eqn:E; [| discriminate].
  injection H as <-. exists b. repeat split. cbn [mem_of fst]. rewrite E. reflexivity.
Qed.

Lemma outcome_like : forall m a ts r r' o, rsame r r' -> outcome_is m a ts r o -> outcome_is m a ts r' o.
Proof.
  intros m a ts [[x s] |] [[y s'] |] [m' | | w]; simpl; try tauto.
  intros [-> E] [H1 H2]. split; [exact H1 | eapply mem_eq_trans; eauto].
Qed.

Theorem an_action_is_its_program : forall k L a m ts, th_of m (block_of a) = Some ts ->
  match todo k L a (part a ts) with
  | None => act k L a m = Waits
  | Some p => outcome_is m a ts (run L p (mem_of m)) (act k L a m)
  end.
Proof.
  intros k L a m ts H. destruct (th_of_block _ _ _ H) as [b [Eb [<- Es]]].
  destruct a as [c t | c w | c]; cbn [block_of] in *; cbn [act part todo]; rewrite Eb.
  - destruct (nth_error (threads b) t) as [th |] eqn:Et; [| reflexivity].
    destruct (look k th) as [| o | | w] eqn:El; try reflexivity; try exact Logic.I.
    + cbn [run outcome_is block_of put_part].
      destruct (with_block_is m c b (mk_block (put (threads b) t (next th)) (smem b)) (gmem m) Eb) as [H1 H2].
      split; [exact H1 |]. eapply mem_eq_trans; [exact H2 |]. split; [| reflexivity].
      cbn [fst smem]. intros d p. unfold upd. destruct (Nat.eqb_spec d c) as [-> |]; [rewrite Es |]; reflexivity.
    + destruct (kind_of o) eqn:Ek; try reflexivity.
      eapply outcome_like.
      { rewrite run_pbind. apply rsame_sym.
        pose proof (exec_is_its_program k L c t th o (mem_of m) Ek) as R. rewrite Es in R. cbn [mem_of snd] in R.
        instantiate (1 := match exec k L c t th (smem b) (gmem m) o with
                          | Ok (th', sh, gl) => Ok ([th'], (upd (fst (mem_of m)) c sh, gl)) | Bad w => Bad w end).
        destruct (run L (exec_prog k L c t th o) (mem_of m)) as [[x s1] |];
          destruct (exec k L c t th (smem b) (gmem m) o) as [[[y sh] gl] |]; simpl in R; try tauto; try exact Logic.I.
        destruct R as [-> R]. cbn [run]. split; [reflexivity | exact R]. }
      destruct (exec k L c t th (smem b) (gmem m) o) as [[[y sh] gl] |]; [| exact Logic.I].
      cbn [outcome_is block_of put_part].
      exact (with_block_is m c b (mk_block (put (threads b) t y) sh) gl Eb).
  - destruct (common_op k WarpWide (warp_of w (threads b))) as [o |]; [| reflexivity].
    destruct (negb (Nat.eqb (List.length (warp_of w (threads b))) 32)); [exact Logic.I |].
    eapply outcome_like; [apply rsame_sym, warp_is_its_program |]. rewrite Es.
    destruct (exec_warp L (32 * w) (warp_of w (threads b)) (smem b) o) as [[ts' sh] |]; [| exact Logic.I].
    cbn [with_shared outcome_is block_of put_part].
    exact (with_block_is m c b (mk_block (put_warp w (threads b) ts') sh) (gmem m) Eb).
  - destruct (common_op k BlockWide (threads b)) as [o |]; [| reflexivity].
    cbn [run prun outcome_is block_of put_part]. rewrite Es.
    exact (with_block_is m c b (mk_block (map next (threads b)) (tmap settle (smem b))) (gmem m) Eb).
Qed.

Lemma no_block_no_move : forall k L a m, th_of m (block_of a) = None -> act k L a m = Waits.
Proof.
  intros k L a m H. unfold th_of in H.
  destruct a as [c t | c w | c]; cbn [block_of] in H; cbn [act];
    (destruct (nth_error (blocks m) c); [discriminate | reflexivity]).
Qed.

(* ------------------------------------------------------------------ *)
(** ** Two actions that can both move share no thread                  *)
(* ------------------------------------------------------------------ *)

(** All of the threads at a warp-wide or block-wide instruction run it: such
    a line has no guard. *)
Lemma common_op_all : forall k which ts o, wf_kernel k = true -> which <> OneThread ->
  common_op k which ts = Some o -> kind_of o = which /\ ts <> [] /\ forall th, In th ts -> look k th = Runs o.
Proof.
  intros k which ts o Hwf Hw H. destruct ts as [| t0 ts]; [discriminate |]. cbn [common_op] in H.
  destruct (look k t0) as [| o' | | w] eqn:E0; try discriminate.
  destruct (match kind_of o' with WarpWide => match which with WarpWide => true | _ => false end
                              | BlockWide => match which with BlockWide => true | _ => false end
                              | OneThread => false end && _) eqn:B; [| discriminate].
  injection H as <-. apply andb_prop in B. destruct B as [Bk Ball].
  assert (Ek : kind_of o' = which) by (destruct (kind_of o'), which; congruence).
  split; [exact Ek |]. split; [discriminate |]. intros th Hin.
  rewrite forallb_forall in Ball. specialize (Ball th Hin). apply andb_prop in Ball. destruct Ball as [Hl Hp].
  apply Nat.eqb_eq in Hp. unfold look in E0 |- *. rewrite Hl, Hp. cbn [negb].
  destruct (negb (live t0)); [discriminate |].
  destruct (nth_error (k_body k) (pc t0)) as [[g x | l | c] |] eqn:En; try discriminate; [| exact E0].
  assert (Hline : line_ok k (Ins g x) = true).
  { unfold wf_kernel in Hwf. repeat (apply andb_prop in Hwf; destruct Hwf as [Hwf ?]).
    match goal with F : forallb (line_ok k) _ = true |- _ => rewrite forallb_forall in F; apply F end.
    eapply nth_error_In. exact En. }
  cbn [line_ok] in Hline. apply andb_prop in Hline. destruct Hline as [_ Hg].
  destruct g as [| q | q]; [exact E0 | |]; apply andb_prop in Hg; destruct Hg as [_ Hg].
  - assert (x = o') by (destruct (get (ps t0) q) as [[] |]; congruence). subst x.
    destruct (kind_of o') eqn:K; try discriminate; congruence.
  - assert (x = o') by (destruct (get (ps t0) q) as [[] |]; congruence). subst x.
    destruct (kind_of o') eqn:K; try discriminate; congruence.
Qed.

Lemma in_warp : forall w ts i th, (32 * w <= i < 32 * w + 32)%nat -> nth_error ts i = Some th -> In th (warp_of w ts).
Proof.
  intros w ts i th Hi H. unfold warp_of. apply (nth_error_In _ (i - 32 * w)).
  rewrite nth_error_firstn. destruct (Nat.ltb_spec (i - 32 * w) 32); [| lia].
  rewrite nth_error_skipn. replace (32 * w + (i - 32 * w))%nat with i by lia. exact H.
Qed.

Lemma warp_in : forall w ts th, In th (warp_of w ts) -> In th ts.
Proof.
  intros w ts th H. unfold warp_of in H.
  rewrite <- (firstn_skipn (32 * w) ts). apply in_or_app. right.
  rewrite <- (firstn_skipn 32 (skipn (32 * w) ts)). apply in_or_app. left. exact H.
Qed.

(** What kind of instruction the threads of an action that can move are at. *)
Definition kind_at (k : kernel) (th : thread) : kind := match look k th with Runs o => kind_of o | _ => OneThread end.

Lemma todo_kinds : forall k L a ts p, wf_kernel k = true -> todo k L a (part a ts) = Some p ->
  match a with
  | AThread _ t => exists th, nth_error ts t = Some th /\ kind_at k th = OneThread
  | AWarp _ w => warp_of w ts <> [] /\ forall th, In th (warp_of w ts) -> kind_at k th = WarpWide
  | ABlock _ => ts <> [] /\ forall th, In th ts -> kind_at k th = BlockWide
  end.
Proof.
  intros k L a ts p Hwf H. unfold kind_at. destruct a as [c t | c w | c]; cbn [part todo] in H.
  - destruct (nth_error ts t) as [th |]; [| discriminate]. exists th. split; [reflexivity |].
    destruct (look k th) as [| o | | w]; auto; try discriminate. destruct (kind_of o); auto; discriminate.
  - destruct (common_op k WarpWide (warp_of w ts)) as [o |] eqn:E; [| discriminate].
    destruct (common_op_all k WarpWide _ o Hwf ltac:(discriminate) E) as [K [N A]].
    split; [exact N |]. intros th Hin. rewrite (A th Hin). exact K.
  - destruct (common_op k BlockWide ts) as [o |] eqn:E; [| discriminate].
    destruct (common_op_all k BlockWide _ o Hwf ltac:(discriminate) E) as [K [N A]].
    split; [exact N |]. intros th Hin. rewrite (A th Hin). exact K.
Qed.

Lemma movers_apart : forall k L a b ts p q, wf_kernel k = true -> a <> b -> block_of a = block_of b ->
  todo k L a (part a ts) = Some p -> todo k L b (part b ts) = Some q ->
  forall i, covers a i -> covers b i -> False.
Proof.
  assert (Half : forall k L a b ts p q, wf_kernel k = true -> a <> b -> block_of a = block_of b ->
    todo k L a (part a ts) = Some p -> todo k L b (part b ts) = Some q ->
    match a, b with
    | AThread _ _, _ => True | AWarp _ _, AWarp _ _ => True | AWarp _ _, ABlock _ => True | ABlock _, ABlock _ => True
    | _, _ => False end -> forall i, covers a i -> covers b i -> False).
  { intros k L a b ts p q Hwf Hab Hbl Ha Hb Hord i Ca Cb.
    pose proof (todo_kinds k L a ts p Hwf Ha) as Ka. pose proof (todo_kinds k L b ts q Hwf Hb) as Kb.
    destruct a as [c t | c w | c], b as [d u | d v | d]; cbn [block_of covers] in *; subst d; try (destruct Hord; fail).
    - congruence.
    - destruct Ka as [th [E K]]. subst i. destruct Kb as [_ Kb]. rewrite (Kb th) in K; [discriminate |].
      eapply in_warp; eauto.
    - destruct Ka as [th [E K]]. destruct Kb as [_ Kb]. rewrite (Kb th) in K; [discriminate |].
      eapply nth_error_In; eauto.
    - assert (w = v) by lia. congruence.
    - destruct Ka as [N Ka], Kb as [_ Kb]. destruct (warp_of w ts) as [| th l] eqn:E; [congruence |].
      specialize (Ka th (or_introl eq_refl)). rewrite Kb in Ka; [discriminate |].
      apply (warp_in w). rewrite E. left. reflexivity.
    - congruence. }
  intros k L a b ts p q Hwf Hab Hbl Ha Hb i Ca Cb.
  assert (Hba : b <> a) by congruence. assert (Hbl' : block_of b = block_of a) by congruence.
  destruct a as [c t | c w | c] eqn:Ea, b as [d u | d v | d] eqn:Eb; subst a b;
    solve [ eapply (Half k L _ _ ts p q Hwf Hab Hbl Ha Hb Logic.I i); eassumption
          | eapply (Half k L _ _ ts q p Hwf Hba Hbl' Hb Ha Logic.I i); eassumption ].
Qed.

(* ------------------------------------------------------------------ *)
(** ** Each action changes its own threads only                        *)
(* ------------------------------------------------------------------ *)

(** The new threads fit where they go. *)
Definition fits (a : action) (ts new : list thread) : Prop :=
  match a with
  | AThread _ t => (t < List.length ts)%nat /\ List.length new = 1%nat
  | AWarp _ w => (32 * w + 32 <= List.length ts)%nat /\ List.length new = 32%nat
  | ABlock _ => List.length new = List.length ts
  end.

Lemma put_part_length : forall a ts new, fits a ts new -> List.length (put_part a ts new) = List.length ts.
Proof.
  intros [c t | c w | c] ts new H; cbn [fits put_part] in *; [| | exact H].
  - destruct new as [| x [| y l]]; try reflexivity. apply length_put.
  - unfold put_warp. rewrite !length_app, length_firstn, length_skipn. lia.
Qed.

Lemma put_part_outside : forall a ts new i, fits a ts new -> ~ covers a i ->
  nth_error (put_part a ts new) i = nth_error ts i.
Proof.
  intros [c t | c w | c] ts new i H Hi; cbn [fits put_part covers] in *; [| | tauto].
  - destruct new as [| x [| y l]]; try reflexivity. apply nth_error_put_other. exact Hi.
  - unfold put_warp. destruct H as [H1 H2].
    destruct (Nat.lt_ge_cases i (32 * w)) as [L | G].
    + rewrite nth_error_app1 by (rewrite length_firstn; lia). rewrite nth_error_firstn.
      destruct (Nat.ltb_spec i (32 * w)); [reflexivity | lia].
    + rewrite nth_error_app2 by (rewrite length_firstn; lia). rewrite length_firstn, Nat.min_l by lia.
      rewrite nth_error_app2 by lia. rewrite nth_error_skipn. f_equal. lia.
Qed.

Lemma put_part_inside : forall a ts ts' new i, fits a ts new -> fits a ts' new -> covers a i ->
  nth_error (put_part a ts new) i = nth_error (put_part a ts' new) i.
Proof.
  intros [c t | c w | c] ts ts' new i H H' Hi; cbn [fits put_part covers] in *; [| | reflexivity].
  - destruct H as [H1 H2], H' as [H1' _]. destruct new as [| x [| y l]]; try discriminate. subst i.
    destruct (nth_error ts t) eqn:E1; [| apply nth_error_None in E1; lia].
    destruct (nth_error ts' t) eqn:E2; [| apply nth_error_None in E2; lia].
    rewrite (nth_error_put_same _ _ _ _ _ E1), (nth_error_put_same _ _ _ _ _ E2). reflexivity.
  - unfold put_warp. destruct H as [H1 H2], H' as [H1' _].
    rewrite !(nth_error_app2 (firstn _ _)) by (rewrite length_firstn; lia).
    rewrite !length_firstn, !Nat.min_l by lia. rewrite !nth_error_app1 by lia. reflexivity.
Qed.

Lemma part_same : forall a ts ts', (forall i, covers a i -> nth_error ts i = nth_error ts' i) -> part a ts = part a ts'.
Proof.
  intros [c t | c w | c] ts ts' H; cbn [covers part] in *.
  - rewrite (H t eq_refl). reflexivity.
  - unfold warp_of. apply nth_error_ext. intros n. rewrite !nth_error_firstn.
    destruct (Nat.ltb_spec n 32); [| reflexivity]. rewrite !nth_error_skipn. apply H. lia.
  - apply nth_error_ext. intros n. apply H. exact Logic.I.
Qed.

Lemma covers_dec : forall a i, covers a i \/ ~ covers a i.
Proof. intros [c t | c w | c] i; cbn [covers]; [lia | lia | auto]. Qed.

Lemma put_parts_swap : forall a b ts na nb,
  (forall i, covers a i -> covers b i -> False) -> fits a ts na -> fits b ts nb ->
  put_part b (put_part a ts na) nb = put_part a (put_part b ts nb) na.
Proof.
  intros a b ts na nb H Ha Hb.
  assert (Fit : forall a x n, fits a ts n -> List.length x = List.length ts -> fits a x n).
  { intros [c t | c w | c] x n F E; cbn [fits] in *; lia. }
  assert (Fa : fits a (put_part b ts nb) na) by (apply Fit; [exact Ha | apply put_part_length; exact Hb]).
  assert (Fb : fits b (put_part a ts na) nb) by (apply Fit; [exact Hb | apply put_part_length; exact Ha]).
  apply nth_error_ext. intros i.
  destruct (covers_dec a i) as [Ca | Ca].
  - assert (Cb : ~ covers b i) by (intro; eapply H; eauto).
    rewrite (put_part_outside b) by assumption. apply put_part_inside; assumption.
  - rewrite (put_part_outside a (put_part b ts nb)) by assumption.
    destruct (covers_dec b i) as [Cb | Cb].
    + apply put_part_inside; assumption.
    + rewrite !put_part_outside by assumption. reflexivity.
Qed.

Lemma each_lane_length : forall f ts i, List.length (each_lane f i ts) = List.length ts.
Proof. induction ts; intros; cbn [each_lane List.length]; auto. Qed.

(** What a program returns, whatever the memory. *)
Lemma run_pbind_ok : forall A B L (p : prog A) (f : A -> prog B) s y s2,
  run L (pbind p f) s = Ok (y, s2) -> exists x s1, run L p s = Ok (x, s1) /\ run L (f x) s1 = Ok (y, s2).
Proof.
  intros A B L p f s y s2 H. rewrite run_pbind in H.
  destruct (run L p s) as [[x s1] |]; [| discriminate]. eauto.
Qed.

Lemma todo_fits : forall k L a ts p s new s', todo k L a (part a ts) = Some p ->
  run L p s = Ok (new, s') -> fits a ts new.
Proof.
  intros k L a ts p s new s' H R. destruct a as [c t | c w | c]; cbn [part todo] in H.
  - destruct (nth_error ts t) as [th |] eqn:Et; [| discriminate]. split.
    { apply nth_error_Some. congruence. }
    destruct (look k th) as [| o | | w]; try discriminate.
    + injection H as <-. cbn [run] in R. injection R as <- <-. reflexivity.
    + destruct (kind_of o); try discriminate. injection H as <-.
      apply run_pbind_ok in R. destruct R as [x [s1 [_ R]]]. cbn [run] in R. injection R as <- <-. reflexivity.
    + injection H as <-. discriminate.
  - destruct (common_op k WarpWide (warp_of w ts)) as [o |]; [| discriminate]. injection H as <-.
    destruct (Nat.eqb_spec (List.length (warp_of w ts)) 32) as [E |]; [| discriminate]. cbn [negb] in R.
    assert (Hl : List.length new = 32%nat).
    { rewrite <- E. destruct o; cbn [warp_prog exec_warp] in R; try discriminate.
      - apply run_pbind_ok in R. destruct R as [ads [s1 [_ R]]].
        apply run_pbind_ok in R. destruct R as [rows [s2 [_ R]]]. cbn [run] in R. injection R as <- <-.
        apply each_lane_length.
      - destruct (all (fun t => get4 t a) (warp_of w ts)); [| discriminate].
        destruct (all (fun t => get2 t b) (warp_of w ts)); [| discriminate].
        destruct (all (fun t => get4 t c0) (warp_of w ts)); [| discriminate].
        cbn [run] in R. injection R as <- <-. apply each_lane_length. }
    split; [| exact Hl]. unfold warp_of in E. rewrite length_firstn, length_skipn in E. lia.
  - destruct (common_op k BlockWide ts); [| discriminate]. injection H as <-.
    cbn [run prun] in R. injection R as <- <-. cbn [fits]. apply length_map.
Qed.

(* ------------------------------------------------------------------ *)
(** ** Which accesses an action's program makes                        *)
(* ------------------------------------------------------------------ *)

Lemma calls_pbind : forall A B S (p : prog A) (f : A -> prog B),
  calls S p -> (forall x, calls S (f x)) -> calls S (pbind p f).
Proof.
  induction p as [x | w | q k IH]; intros f Hp Hf; cbn [pbind calls] in *; auto.
  destruct Hp as [H1 [H2 H3]]. repeat split; auto.
Qed.
Lemma calls_plift : forall A S (r : res A), calls S (plift r).
Proof. intros A S []; exact Logic.I. Qed.
Lemma calls_copy : forall (S : who) c t n a, S c t -> calls S (copy_all c t a n).
Proof. induction n; intros a H; cbn; auto. Qed.
Lemma calls_read : forall (S : who) c t n a, S c t -> calls S (read_all c t a n).
Proof.
  induction n; intros a H; cbn; auto. repeat split; auto. intros z. apply calls_pbind; [auto | intros; exact Logic.I].
Qed.
Lemma calls_get : forall (S : who) n a, calls S (get_all a n).
Proof.
  induction n; intros a; cbn; auto. repeat split; auto. intros z. apply calls_pbind; [auto | intros; exact Logic.I].
Qed.
Lemma calls_put : forall (S : who) w bs a, S (fst w) (snd w) -> calls S (put_all w a bs).
Proof. induction bs; intros a0 H; cbn; auto. Qed.
Lemma calls_rows : forall (W : who) c addrs first,
  (forall i, (i < List.length addrs)%nat -> W c (first + i)%nat) -> calls W (rows_all c first addrs).
Proof.
  induction addrs as [| a addrs IH]; intros first H; cbn [rows_all]; [exact Logic.I |].
  destruct (aligned a 16); [| exact Logic.I]. apply calls_pbind.
  - apply calls_read. specialize (H 0%nat ltac:(cbn; lia)). rewrite Nat.add_0_r in H. exact H.
  - intros r. apply calls_pbind; [| intros; exact Logic.I]. apply IH. intros i Hi.
    specialize (H (S i) ltac:(cbn; lia)). replace (S first + i)%nat with (first + S i)%nat by lia. exact H.
Qed.

Definition is_wait (o : op) : bool := match o with CpWaitGroup _ | CpWaitAll => true | _ => false end.

Lemma exec_prog_calls : forall k L c t th o (S : who), S c t -> is_wait o = false -> calls S (exec_prog k L c t th o).
Proof.
  intros k L c t th o S H Hw. destruct o; try discriminate; cbn [exec_prog];
    try (unfold still_prog; destruct (exec k L c t th Leaf Leaf _) as [[[] ?] |]; exact Logic.I);
    repeat (apply calls_pbind; [apply calls_plift | intros]).
  - destruct (_ && _); [| exact Logic.I]. apply calls_pbind; [apply calls_copy; exact H | intros].
    apply calls_pbind; [| intros; exact Logic.I].
    destruct (_ =? 16); [apply calls_get |]. destruct (_ =? 0); exact Logic.I.
  - destruct (aligned _ 8); [| exact Logic.I]. apply calls_pbind; [apply calls_put; exact H | intros; exact Logic.I].
  - cbn. auto.
  - destruct (aligned _ 4); [| exact Logic.I]. apply calls_pbind; [apply calls_get | intros; exact Logic.I].
  - destruct (aligned _ 8); [| exact Logic.I]. apply calls_pbind; [apply calls_put; exact H | intros; exact Logic.I].
Qed.

Lemma all_length : forall A B (f : A -> res B) l r, all f l = Ok r -> List.length r = List.length l.
Proof.
  induction l; intros r H; cbn [all] in H; [injection H as <-; reflexivity |].
  destruct (f a); [| discriminate]. destruct (all f l); [| discriminate]. injection H as <-. cbn. auto.
Qed.

Lemma warp_prog_calls : forall L c w ts o, List.length ts = 32%nat ->
  calls (of (AWarp c w)) (warp_prog L c (32 * w) ts o).
Proof.
  intros L c w ts o Hl.
  assert (Still : forall r : res (list thread * tree scell),
            calls (of (AWarp c w)) (match r with Ok (ts', _) => Ret ts' | Bad x => Fail x end)) by (intros [[] |]; exact Logic.I).
  destruct o; cbn [warp_prog]; try apply Still.
  destruct (all _ ts) as [ads |] eqn:E; cbn [plift pbind]; [| exact Logic.I].
  apply calls_pbind; [| intros; exact Logic.I]. apply calls_rows.
  apply all_length in E. intros i Hi. split; [reflexivity |]. cbn [covers]. lia.
Qed.

(* ------------------------------------------------------------------ *)
(** ** The copies in flight                                            *)
(* ------------------------------------------------------------------ *)

(** Every byte of a copy no wait has covered is marked as in flight, and no
    two copies of a block write one byte. *)
Definition in_flight (ts : list thread) : list Z := flat_map (fun th => flying (flight th)) ts.
Definition good (m : machine) : Prop :=
  forall c ts, th_of m c = Some ts ->
    NoDup (in_flight ts)
    /\ forall x, In x (in_flight ts) -> 0 <= x /\ tget (key x) (fst (mem_of m) c) = Some InFlight.

Lemma flat_map_apart : forall A (f : A -> list Z) l i j x y z, NoDup (flat_map f l) ->
  nth_error l i = Some x -> nth_error l j = Some y -> i <> j -> In z (f x) -> In z (f y) -> False.
Proof.
  assert (Lt : forall A (f : A -> list Z) l i j x y z, NoDup (flat_map f l) ->
    nth_error l i = Some x -> nth_error l j = Some y -> (i < j)%nat -> In z (f x) -> In z (f y) -> False).
  { intros A f l i j x y z N Hi Hj Hij Hx Hy.
    destruct (nth_error_split l i Hi) as [l1 [l2 [-> Hl]]]. subst i.
    rewrite nth_error_app2 in Hj by lia. destruct (j - List.length l1)%nat as [| m] eqn:E; [lia |]. cbn in Hj.
    rewrite flat_map_app in N. apply NoDup_app_remove_l in N. cbn [flat_map] in N.
    assert (In z (flat_map f l2)) by (apply in_flat_map; exists y; split; [eapply nth_error_In; eauto | exact Hy]).
    clear - N Hx H. induction (f x) as [| a r IH]; [destruct Hx |]. cbn [app] in N. inversion N; subst.
    destruct Hx as [-> | Hx]; [| auto]. apply H2. apply in_or_app. auto. }
  intros A f l i j x y z N Hi Hj Hij Hx Hy. destruct (Nat.lt_total i j) as [H | [H | H]]; [| contradiction |].
  - exact (Lt A f l i j x y z N Hi Hj H Hx Hy).
  - exact (Lt A f l j i y x z N Hj Hi H Hy Hx).
Qed.

Lemma good_safe : forall m c ts t th, good m -> th_of m c = Some ts -> nth_error ts t = Some th ->
  safe (fst (mem_of m) c) (flight th).
Proof.
  intros m c ts t th G H Ht x Hx. destruct (G c ts H) as [_ F]. apply F.
  apply in_flat_map. exists th. split; [eapply nth_error_In; eauto | exact Hx].
Qed.

(** An action's program is tidy, and lands only its own thread's copies. *)
Lemma todo_tidy : forall k L a m ts p, good m -> th_of m (block_of a) = Some ts ->
  todo k L a (part a ts) = Some p ->
  tidy (of a) (mem_of m) p
  /\ match lands p with
     | None => True
     | Some (c, l) => c = block_of a /\ exists t th, covers a t /\ nth_error ts t = Some th /\ l = flying (flight th)
     end.
Proof.
  intros k L a m ts p G H Hp.
  assert (Calls : forall q : prog (list thread), calls (of a) q -> tidy (of a) (mem_of m) q /\ match lands q with None => True | Some _ => False end).
  { intros q Hq. split; [apply tidy_calls; exact Hq |]. destruct q as [| | r k0]; try exact Logic.I.
    cbn [calls] in Hq. destruct Hq as [_ [Hq _]]. destruct r; try exact Logic.I. destruct Hq. }
  assert (Weak : forall q : prog (list thread), calls (of a) q -> q = p ->
    tidy (of a) (mem_of m) p /\ match lands p with None => True
     | Some (c, l) => c = block_of a /\ exists t th, covers a t /\ nth_error ts t = Some th /\ l = flying (flight th) end).
  { intros q Hq ->. destruct (Calls p Hq) as [T Hl]. split; [exact T |].
    destruct (lands p) as [[] |]; [destruct Hl | exact Logic.I]. }
  destruct a as [c t | c w | c]; cbn [part todo block_of] in *.
  - destruct (nth_error ts t) as [th |] eqn:Et; [| discriminate].
    assert (Own : of (AThread c t) c t) by (split; reflexivity).
    destruct (look k th) as [| o | | w]; try discriminate.
    + injection Hp as <-. eapply Weak; [| reflexivity]. exact Logic.I.
    + destruct (kind_of o); try discriminate. injection Hp as <-.
      destruct (is_wait o) eqn:W.
      * destruct o; try discriminate; cbn [exec_prog pbind]; cbv zeta; (split;
          [ eapply tidy_land; [exact Own | eapply good_safe; eauto | reflexivity]
          | cbn [lands]; split; [reflexivity |]; exists t, th; repeat split; auto ]).
      * eapply Weak; [| reflexivity]. apply calls_pbind; [apply exec_prog_calls; assumption | intros; exact Logic.I].
    + injection Hp as <-. eapply Weak; [| reflexivity]. exact Logic.I.
  - destruct (common_op k WarpWide (warp_of w ts)) as [o |]; [| discriminate].
    injection Hp as <-. eapply Weak; [| reflexivity].
    destruct (Nat.eqb_spec (List.length (warp_of w ts)) 32) as [E |]; cbn [negb]; [| exact Logic.I].
    apply warp_prog_calls. exact E.
  - destruct (common_op k BlockWide ts) as [o |]; [| discriminate].
    injection Hp as <-. eapply Weak; [| reflexivity].
    cbn. repeat split; auto.
Qed.

(* ------------------------------------------------------------------ *)
(** ** Any two steps can change places                                 *)
(* ------------------------------------------------------------------ *)

Definition faults (k : kernel) (L : launch) (a : action) (m : machine) : Prop := exists w, act k L a m = Faults w.

Lemma move_inv : forall k L a m m', act k L a m = Moved m' ->
  exists ts p new s, th_of m (block_of a) = Some ts /\ todo k L a (part a ts) = Some p
    /\ run L p (mem_of m) = Ok (new, s)
    /\ (forall d, th_of m' d = if Nat.eqb d (block_of a) then Some (put_part a ts new) else th_of m d)
    /\ mem_eq (mem_of m') s.
Proof.
  intros k L a m m' H. destruct (th_of m (block_of a)) as [ts |] eqn:E.
  2: { rewrite (no_block_no_move k L a m E) in H. discriminate. }
  pose proof (an_action_is_its_program k L a m ts E) as P.
  destruct (todo k L a (part a ts)) as [p |] eqn:T; [| congruence].
  rewrite H in P. destruct (run L p (mem_of m)) as [[new s] |] eqn:R; [| destruct P].
  destruct P as [P1 P2]. exists ts, p, new, s. auto.
Qed.

Lemma fault_inv : forall k L a m, faults k L a m ->
  exists ts p, th_of m (block_of a) = Some ts /\ todo k L a (part a ts) = Some p /\ is_bad (run L p (mem_of m)).
Proof.
  intros k L a m [w H]. destruct (th_of m (block_of a)) as [ts |] eqn:E.
  2: { rewrite (no_block_no_move k L a m E) in H. discriminate. }
  pose proof (an_action_is_its_program k L a m ts E) as P.
  destruct (todo k L a (part a ts)) as [p |] eqn:T; [| congruence].
  rewrite H in P. exists ts, p. repeat split; auto.
  destruct (run L p (mem_of m)) as [[] |]; [destruct P | exact Logic.I].
Qed.

(** An action over a machine whose memory is [s]. *)
Lemma act_over : forall k L a m ts p s, th_of m (block_of a) = Some ts -> todo k L a (part a ts) = Some p ->
  mem_eq (mem_of m) s ->
  match run L p s with
  | Ok (new, s') => exists m', act k L a m = Moved m'
      /\ (forall d, th_of m' d = if Nat.eqb d (block_of a) then Some (put_part a ts new) else th_of m d)
      /\ mem_eq (mem_of m') s'
  | Bad _ => faults k L a m
  end.
Proof.
  intros k L a m ts p s E T Hs. pose proof (an_action_is_its_program k L a m ts E) as P. rewrite T in P.
  pose proof (run_respects _ L p _ _ Hs) as R.
  destruct (run L p (mem_of m)) as [[x s1] |], (run L p s) as [[y s2] |]; simpl in R; try tauto;
    destruct (act k L a m) as [m' | | w] eqn:Ea; simpl in P; try tauto.
  - destruct R as [<- R], P as [P1 P2]. exists m'. split; [reflexivity | split; [exact P1 |]].
    eapply mem_eq_trans; eauto.
  - exists w. exact Ea.
Qed.

Lemma pair_comm : forall k L a b m ta tb p q, wf_kernel k = true -> good m -> a <> b ->
  th_of m (block_of a) = Some ta -> todo k L a (part a ta) = Some p ->
  th_of m (block_of b) = Some tb -> todo k L b (part b tb) = Some q ->
  comm_at (mem_of m) (run L p) (run L q).
Proof.
  intros k L a b m ta tb p q Hwf G Hab Ea Ta Eb Tb.
  assert (Ap : block_of a = block_of b -> forall i, covers a i -> covers b i -> False).
  { intros E. assert (ta = tb) by congruence. subst tb. eapply movers_apart; eauto. }
  destruct (todo_tidy k L a m ta p G Ea Ta) as [Tp Lp]. destruct (todo_tidy k L b m tb q G Eb Tb) as [Tq Lq].
  eapply prog_comm; [| exact Tp | exact Tq |].
  - intros c t [-> Ca] [E Cb]. eapply Ap; eauto.
  - unfold no_meeting. destruct (lands p) as [[c l] |], (lands q) as [[d l'] |]; auto.
    destruct Lp as [-> [t [x [Ct [Nt ->]]]]], Lq as [-> [u [y [Cu [Nu ->]]]]].
    intros E z Hx Hy. assert (ta = tb) by congruence. subst tb.
    destruct (G _ _ Ea) as [N _].
    eapply (flat_map_apart _ (fun th => flying (flight th)) ta t u x y z N Nt Nu); auto.
    intros ->. eapply Ap; eauto.
Qed.

(** After [a], [b] finds its own threads as they were. *)
Lemma still_there : forall k L a b m ma ta tb p q na, wf_kernel k = true -> a <> b ->
  th_of m (block_of a) = Some ta -> todo k L a (part a ta) = Some p -> fits a ta na ->
  th_of m (block_of b) = Some tb -> todo k L b (part b tb) = Some q ->
  (forall d, th_of ma d = if Nat.eqb d (block_of a) then Some (put_part a ta na) else th_of m d) ->
  exists tb', th_of ma (block_of b) = Some tb' /\ part b tb' = part b tb
    /\ tb' = if Nat.eqb (block_of b) (block_of a) then put_part a ta na else tb.
Proof.
  intros k L a b m ma ta tb p q na Hwf Hab Ea Ta Fa Eb Tb Hma. rewrite Hma.
  destruct (Nat.eqb_spec (block_of b) (block_of a)) as [E |]; [| eauto].
  eexists. split; [reflexivity | split; [| reflexivity]].
  assert (ta = tb) by congruence. subst tb. apply part_same. intros i Cb. apply put_part_outside; [exact Fa |].
  intros Ca. eapply (movers_apart k L a b ta p q); eauto.
Qed.

(** Two steps that can both be taken: in either order the same machine, or
    in both orders the second is a fault. *)
Theorem two_steps_change_places : forall k L a b m ma mb, wf_kernel k = true -> good m -> a <> b ->
  act k L a m = Moved ma -> act k L b m = Moved mb ->
  (exists m1 m2, act k L b ma = Moved m1 /\ act k L a mb = Moved m2 /\ meq m1 m2)
  \/ (faults k L b ma /\ faults k L a mb).
Proof.
  intros k L a b m ma mb Hwf G Hab Ha Hb.
  destruct (move_inv _ _ _ _ _ Ha) as [ta [p [na [sa [Ea [Ta [Ra [Hma Sa]]]]]]]].
  destruct (move_inv _ _ _ _ _ Hb) as [tb [q [nb [sb [Eb [Tb [Rb [Hmb Sb]]]]]]]].
  pose proof (todo_fits _ _ _ _ _ _ _ _ Ta Ra) as Fa. pose proof (todo_fits _ _ _ _ _ _ _ _ Tb Rb) as Fb.
  pose proof (pair_comm k L a b m ta tb p q Hwf G Hab Ea Ta Eb Tb) as C. unfold comm_at in C. rewrite Ra, Rb in C.
  destruct (still_there k L a b m ma ta tb p q na Hwf Hab Ea Ta Fa Eb Tb Hma) as [tb' [E1 [P1 D1]]].
  destruct (still_there k L b a m mb tb ta q p nb Hwf ltac:(congruence) Eb Tb Fb Ea Ta Hmb) as [ta' [E2 [P2 D2]]].
  pose proof Ta as Ta0. pose proof Tb as Tb0. rewrite <- P1 in Tb. rewrite <- P2 in Ta.
  pose proof (act_over k L b ma tb' q sa E1 Tb Sa) as A1. pose proof (act_over k L a mb ta' p sb E2 Ta Sb) as A2.
  destruct C as [[s12 [s21 [C1 [C2 C3]]]] | [C1 C2]].
  - left. rewrite C1 in A1. rewrite C2 in A2.
    destruct A1 as [m1 [A1 [T1 S1]]], A2 as [m2 [A2 [T2 S2]]]. exists m1, m2.
    split; [exact A1 | split; [exact A2 |]]. split.
    + intros d. rewrite T1, T2, Hma, Hmb, D1, D2.
      destruct (Nat.eqb_spec d (block_of b)) as [B | B], (Nat.eqb_spec d (block_of a)) as [A | A]; auto.
      * assert (E : block_of b = block_of a) by congruence. rewrite E, Nat.eqb_refl.
        assert (Et : ta = tb) by congruence. rewrite <- Et in *. f_equal.
        apply put_parts_swap; auto.
        intros i Ca Cb. exact (movers_apart k L a b ta p q Hwf Hab (eq_sym E) Ta0 Tb0 i Ca Cb).
      * destruct (Nat.eqb_spec (block_of b) (block_of a)); [congruence | reflexivity].
      * destruct (Nat.eqb_spec (block_of a) (block_of b)); [congruence | reflexivity].
    + eapply mem_eq_trans; [exact S1 |]. eapply mem_eq_trans; [exact C3 | apply mem_eq_sym; exact S2].
  - right. split.
    + destruct (run L q sa) as [[] |]; [destruct C1 | exact A1].
    + destruct (run L p sb) as [[] |]; [destruct C2 | exact A2].
Qed.

(** A step that is a fault stays one when another is taken first. *)
Theorem a_fault_stays : forall k L a b m ma, wf_kernel k = true -> good m -> a <> b ->
  act k L a m = Moved ma -> faults k L b m -> faults k L b ma.
Proof.
  intros k L a b m ma Hwf G Hab Ha Hb.
  destruct (move_inv _ _ _ _ _ Ha) as [ta [p [na [sa [Ea [Ta [Ra [Hma Sa]]]]]]]].
  destruct (fault_inv _ _ _ _ Hb) as [tb [q [Eb [Tb Rb]]]].
  pose proof (todo_fits _ _ _ _ _ _ _ _ Ta Ra) as Fa.
  pose proof (pair_comm k L a b m ta tb p q Hwf G Hab Ea Ta Eb Tb) as C. unfold comm_at in C. rewrite Ra in C.
  destruct (run L q (mem_of m)) as [[] |]; [destruct Rb |].
  destruct (still_there k L a b m ma ta tb p q na Hwf Hab Ea Ta Fa Eb Tb Hma) as [tb' [E1 [P1 _]]].
  rewrite <- P1 in Tb. pose proof (act_over k L b ma tb' q sa E1 Tb Sa) as A1.
  destruct (run L q sa) as [[] |]; [destruct C | exact A1].
Qed.

(** An action does the same on the same machine. *)
Definition out_same (o o' : outcome) : Prop :=
  match o, o' with Moved m, Moved m' => meq m m' | Waits, Waits => True | Faults _, Faults _ => True | _, _ => False end.

Theorem act_respects : forall k L a m m', meq m m' -> out_same (act k L a m) (act k L a m').
Proof.
  intros k L a m m' [Ht Hm]. destruct (th_of m (block_of a)) as [ts |] eqn:E.
  - assert (E' : th_of m' (block_of a) = Some ts) by (rewrite <- Ht; exact E).
    pose proof (an_action_is_its_program k L a m ts E) as P.
    pose proof (an_action_is_its_program k L a m' ts E') as P'.
    destruct (todo k L a (part a ts)) as [p |]; [| rewrite P, P'; exact Logic.I].
    pose proof (run_respects _ L p _ _ Hm) as R.
    destruct (run L p (mem_of m)) as [[x s] |], (run L p (mem_of m')) as [[y s'] |]; simpl in R; try tauto;
      destruct (act k L a m), (act k L a m'); simpl in *; try tauto.
    destruct R as [<- R], P as [P1 P2], P' as [P1' P2']. split.
    + intros d. rewrite P1, P1', Ht. reflexivity.
    + eapply mem_eq_trans; [exact P2 |]. eapply mem_eq_trans; [exact R | apply mem_eq_sym; exact P2'].
  - rewrite (no_block_no_move k L a m E). rewrite (no_block_no_move k L a m'); [exact Logic.I |].
    rewrite <- Ht. exact E.
Qed.

(* ------------------------------------------------------------------ *)
(** ** The bookkeeping of copies holds at every step                   *)
(* ------------------------------------------------------------------ *)

Lemma calls_keep_flight : forall A L W (p : prog A) s x s', calls W p -> run L p s = Ok (x, s') ->
  forall c q, tget q (fst s c) = Some InFlight -> tget q (fst s' c) = Some InFlight.
Proof.
  induction p as [y | w | r k IH]; intros s x s' C R c q H; cbn [run] in R; [injection R as _ <-; exact H | discriminate |].
  destruct C as [_ [Hl Hk]]. destruct (prun L r s) as [[z s1] |] eqn:E; [| discriminate].
  eapply IH; [apply Hk | exact R |]. eapply flight_kept; eauto.
Qed.

Lemma in_flight_map : forall ts, in_flight ts = flat_map flying (map flight ts).
Proof. intros. unfold in_flight. rewrite flat_map_concat_map, (flat_map_concat_map flying), map_map. reflexivity. Qed.

Lemma put_split : forall (ts : list thread) t th x, nth_error ts t = Some th ->
  exists l1 l2, ts = l1 ++ th :: l2 /\ put ts t x = l1 ++ x :: l2.
Proof.
  induction ts as [| y ts IH]; intros [| t] th x H; cbn in H; try discriminate.
  - injection H as <-. exists [], ts. split; reflexivity.
  - destruct (IH t th x H) as [l1 [l2 [E1 E2]]]. exists (y :: l1), l2. cbn [put app]. split; congruence.
Qed.

Lemma in_flight_put : forall ts t th x, nth_error ts t = Some th ->
  exists rest, Permutation (in_flight ts) (flying (flight th) ++ rest)
            /\ Permutation (in_flight (put ts t x)) (flying (flight x) ++ rest).
Proof.
  intros ts t th x H. destruct (put_split ts t th x H) as [l1 [l2 [E1 E2]]].
  exists (in_flight l1 ++ in_flight l2). rewrite E2. rewrite E1. unfold in_flight. rewrite !flat_map_app. cbn [flat_map].
  split; rewrite !app_assoc; apply Permutation_app_tail; apply Permutation_app_comm.
Qed.

(** The bytes a copy starts to write were not in flight, and now are. *)
Lemma copies_start : forall L c t n s a s1, run L (copy_all c t a n) s = Ok (tt, s1) ->
  (forall i, (i < n)%nat -> 0 <= a + Z.of_nat i
     /\ tget (key (a + Z.of_nat i)) (fst s c) <> Some InFlight
     /\ tget (key (a + Z.of_nat i)) (fst s1 c) = Some InFlight).
Proof.
  induction n; intros [f g] a s1 H i Hi; [lia |]. cbn [copy_all run prun fst snd] in H.
  pose proof (copy_is_single L t a (f c)) as K.
  destruct (start_copy L t (f c) a) as [sh |]; [| discriminate].
  unfold single in K. destruct (inside L a) eqn:In; [| destruct K].
  assert (Ha : 0 <= a) by (unfold inside in In; apply andb_prop in In; destruct In as [_ In]; apply Z.leb_le; exact In).
  destruct (op_copy t (tget (key a) (f c))) as [[v x] |] eqn:Eo; [| destruct K]. destruct K as [_ K].
  assert (Before : tget (key a) (f c) <> Some InFlight).
  { intros E. rewrite E in Eo. discriminate. }
  assert (x = InFlight).
  { unfold op_copy in Eo. destruct (was (tget (key a) (f c))) as [| y w r]; [discriminate |].
    destruct (mine t w && only_mine t r); [| discriminate]. congruence. } subst x.
  destruct i as [| i].
  - rewrite Z.add_0_r. repeat split; auto.
    eapply (calls_keep_flight _ L (fun c' t' => c' = c /\ t' = t)); [apply calls_copy; split; reflexivity | exact H |].
    cbn [fst]. rewrite upd_same, <- K. apply tget_tset_same.
  - destruct (IHn _ _ _ H i ltac:(lia)) as [I1 [I2 I3]]. cbn [fst] in I2. rewrite upd_same in I2.
    replace (a + Z.of_nat (S i)) with (a + 1 + Z.of_nat i) by lia. repeat split; auto.
    intros E. apply I2. rewrite <- K, tget_tset. destruct (Pos.eqb (key (a + 1 + Z.of_nat i)) (key a)); [reflexivity | exact E].
Qed.

Lemma get_all_length : forall L n a s bs s', run L (get_all a n) s = Ok (bs, s') -> List.length bs = n.
Proof.
  induction n; intros a s bs s' H; cbn [get_all run] in H; [injection H as <- _; reflexivity |].
  destruct (prun L (PGet a) s) as [[v s1] |]; [| discriminate].
  apply run_pbind_ok in H. destruct H as [l [s2 [H1 H2]]]. cbn [run] in H2. injection H2 as <- _.
  cbn [List.length]. f_equal. eapply IHn. exact H1.
Qed.

Lemma run_plift_ok : forall A B L (r : res A) (f : A -> prog B) s y s', run L (pbind (plift r) f) s = Ok (y, s') ->
  exists x, r = Ok x /\ run L (f x) s = Ok (y, s').
Proof. intros A B L [x |] f s y s' H; [eauto | discriminate]. Qed.

(** Only [cp.async] and the waits change a thread's copies. *)
Definition is_copy (o : op) : bool := match o with CpAsync _ _ _ _ _ => true | _ => false end.
Lemma flights_unchanged : forall k L c t th o s th' s', is_wait o = false -> is_copy o = false ->
  run L (exec_prog k L c t th o) s = Ok (th', s') -> flight th' = flight th.
Proof.
  intros k L c t th o s th' s' Hw Hc H. destruct o; try discriminate; cbn [exec_prog] in H;
    try (unfold still_prog in H; cbn [exec] in H;
         repeat match type of H with context [match ?x with _ => _ end] =>
           match x with context [match _ with _ => _ end] => fail 1 | _ => destruct x end end;
         cbn [run] in H; try discriminate; injection H as <- _; reflexivity);
    repeat (apply run_plift_ok in H; destruct H as [? [_ H]]).
  - destruct (aligned _ 8); [| discriminate]. apply run_pbind_ok in H. destruct H as [[] [s1 [_ H]]].
    cbn [run] in H. injection H as <- _. reflexivity.
  - cbn [run] in H. destruct (prun L _ s) as [[] |]; [| discriminate]. injection H as <- _. reflexivity.
  - destruct (aligned _ 4); [| discriminate]. apply run_pbind_ok in H. destruct H as [bs [s1 [_ H]]].
    cbn [run] in H. injection H as <- _. reflexivity.
  - destruct (aligned _ 8); [| discriminate]. apply run_pbind_ok in H. destruct H as [[] [s1 [_ H]]].
    cbn [run] in H. injection H as <- _. reflexivity.
Qed.

(** What a wait leaves in flight: the copies it does not cover. *)
Lemma left_in_flight : forall t done fl sh, Permutation (flying fl)
  (flying (filter (fun e => done (fst (fst e))) fl) ++ flying (snd (land_flight t done sh fl))).
Proof.
  induction fl as [| [[g a] bs] fl IH]; intros sh; cbn [land_flight filter fst]; [reflexivity |].
  destruct (done g).
  - unfold flying in *. cbn [flat_map]. rewrite <- app_assoc. apply Permutation_app_head. apply IH.
  - specialize (IH sh). destruct (land_flight t done sh fl) as [sh' fl']. unfold flying in *. cbn [flat_map snd] in *.
    rewrite IH. rewrite !app_assoc. apply Permutation_app_tail. apply Permutation_app_comm.
Qed.
Lemma landed_filter : forall done fl p,
  landed done fl p = landed done (filter (fun e => done (fst (fst e))) fl) p.
Proof.
  induction fl as [| [[g a] bs] fl IH]; intros p; cbn [landed filter fst]; [reflexivity |].
  destruct (done g) eqn:E; cbn [landed]; rewrite IH, ?E; [reflexivity |].
  destruct (landed done (filter _ fl) p); reflexivity.
Qed.

Lemma good_after_the_same_flights : forall m m' (a : action) ts new s,
  good m -> th_of m (block_of a) = Some ts -> in_flight (put_part a ts new) = in_flight ts ->
  (forall d, th_of m' d = if Nat.eqb d (block_of a) then Some (put_part a ts new) else th_of m d) ->
  mem_eq (mem_of m') s ->
  (forall c q, tget q (fst (mem_of m) c) = Some InFlight -> tget q (fst s c) = Some InFlight) -> good m'.
Proof.
  intros m m' a ts new s G E Hf Ht [Hs _] Hk c l Hl. rewrite Ht in Hl.
  destruct (Nat.eqb_spec c (block_of a)) as [-> |].
  - injection Hl as <-. rewrite Hf. destruct (G _ _ E) as [N F]. split; [exact N |].
    intros x Hx. destruct (F x Hx) as [F1 F2]. split; [exact F1 |]. rewrite Hs. apply Hk. exact F2.
  - destruct (G _ _ Hl) as [N F]. split; [exact N |].
    intros x Hx. destruct (F x Hx) as [F1 F2]. split; [exact F1 |]. rewrite Hs. apply Hk. exact F2.
Qed.

Lemma addr_key : forall z, 0 <= z -> addr (key z) = z.
Proof. intros. unfold addr, key. lia. Qed.

Lemma good_after_a_wait : forall m m' c t ts th x done s,
  good m -> th_of m c = Some ts -> nth_error ts t = Some th ->
  flight x = snd (land_flight t done Leaf (flight th)) ->
  (forall d, th_of m' d = if Nat.eqb d c then Some (put ts t x) else th_of m d) ->
  mem_eq (mem_of m') s ->
  s = (upd (fst (mem_of m)) c (fst (land_flight t done (fst (mem_of m) c) (flight th))), snd (mem_of m)) -> good m'.
Proof.
  intros m m' c t ts th x done s G E Et Hx Ht [Hs _] -> e l Hl. rewrite Ht in Hl. cbn [fst] in Hs.
  destruct (Nat.eqb_spec e c) as [-> | N].
  2: { destruct (G _ _ Hl) as [H1 H2]. split; [exact H1 |]. intros y Hy. destruct (H2 y Hy) as [F1 F2].
       split; [exact F1 |]. rewrite Hs, upd_other by exact N. exact F2. }
  injection Hl as <-. destruct (G _ _ E) as [Nd F].
  destruct (in_flight_put ts t th x Et) as [rest [P1 P2]].
  pose proof (left_in_flight t done (flight th) Leaf) as P3. rewrite <- Hx in P3.
  assert (P4 : Permutation (in_flight ts)
     (flying (filter (fun e => done (fst (fst e))) (flight th)) ++ (flying (flight x) ++ rest))).
  { rewrite P1, P3, <- app_assoc. reflexivity. }
  pose proof (Permutation_NoDup P4 Nd) as N1. split.
  - eapply Permutation_NoDup; [apply Permutation_sym; exact P2 |]. eapply NoDup_app_remove_l. exact N1.
  - intros y Hy. pose proof (Permutation_in _ P2 Hy) as Hy2.
    assert (Hy1 : In y (in_flight ts)).
    { eapply Permutation_in; [apply Permutation_sym; exact P4 |]. apply in_or_app. right. exact Hy2. }
    destruct (F y Hy1) as [F1 F2]. split; [exact F1 |]. rewrite Hs, upd_same.
    pose proof (good_safe m c ts t th G E Et) as Sf.
    rewrite land_flight_get by (eapply safe_placed; exact Sf).
    destruct (landed done (flight th) (key y)) as [b |] eqn:El; [exfalso | exact F2].
    rewrite landed_filter in El.
    assert (Pl : placed (filter (fun e => done (fst (fst e))) (flight th))).
    { intros z Hz. apply (safe_placed _ _ Sf). eapply Permutation_in; [apply Permutation_sym; exact P3 |].
      apply in_or_app. left. exact Hz. }
    apply landed_flies in El; [| exact Pl]. rewrite addr_key in El by exact F1.
    revert N1 El Hy2. generalize (flying (filter (fun e => done (fst (fst e))) (flight th))) as l1.
    induction l1 as [| z l1 IH]; intros N1 I1 I2; [destruct I1 |]. cbn [app] in N1. inversion N1; subst.
    destruct I1 as [-> | I1]; [| auto]. apply H1. apply in_or_app. right. exact I2.
Qed.

Lemma good_after_a_copy : forall m m' c t ts th x g a bs s,
  good m -> th_of m c = Some ts -> nth_error ts t = Some th ->
  flight x = flight th ++ [(g, a, bs)] ->
  (forall d, th_of m' d = if Nat.eqb d c then Some (put ts t x) else th_of m d) ->
  mem_eq (mem_of m') s ->
  (forall i, (i < List.length bs)%nat -> 0 <= a + Z.of_nat i
     /\ tget (key (a + Z.of_nat i)) (fst (mem_of m) c) <> Some InFlight
     /\ tget (key (a + Z.of_nat i)) (fst s c) = Some InFlight) ->
  (forall d q, tget q (fst (mem_of m) d) = Some InFlight -> tget q (fst s d) = Some InFlight) -> good m'.
Proof.
  intros m m' c t ts th x g a bs s G E Et Hx Ht [Hs _] Hc Hk e l Hl. rewrite Ht in Hl.
  destruct (Nat.eqb_spec e c) as [-> | N].
  2: { destruct (G _ _ Hl) as [H1 H2]. split; [exact H1 |]. intros y Hy. destruct (H2 y Hy) as [F1 F2].
       split; [exact F1 |]. rewrite Hs. apply Hk. exact F2. }
  injection Hl as <-. destruct (G _ _ E) as [Nd F].
  destruct (in_flight_put ts t th x Et) as [rest [P1 P2]]. rewrite Hx in P2.
  assert (P3 : Permutation (in_flight (put ts t x)) (flying_of (g, a, bs) ++ in_flight ts)).
  { rewrite P2, P1. unfold flying. rewrite flat_map_app. cbn [flat_map]. rewrite app_nil_r.
    rewrite !app_assoc. apply Permutation_app_tail. apply Permutation_app_comm. }
  assert (New : forall y, In y (flying_of (g, a, bs)) -> 0 <= y
      /\ tget (key y) (fst (mem_of m) c) <> Some InFlight /\ tget (key y) (fst s c) = Some InFlight).
  { intros y Hy. apply flying_of_in in Hy. specialize (Hc (Z.to_nat (y - a)) ltac:(lia)).
    replace (a + Z.of_nat (Z.to_nat (y - a))) with y in Hc by lia. exact Hc. }
  split.
  - eapply Permutation_NoDup; [apply Permutation_sym; exact P3 |]. apply NoDup_app.
    + unfold flying_of. cbn [fst snd]. apply FinFun.Injective_map_NoDup; [| apply seq_NoDup].
      intros i j Hij. lia.
    + exact Nd.
    + intros y H1 H2. destruct (New y H1) as [_ [N1 _]]. destruct (F y H2) as [_ N2]. contradiction.
  - intros y Hy. apply (Permutation_in _ P3) in Hy. apply in_app_or in Hy. rewrite Hs. destruct Hy as [Hy | Hy].
    + destruct (New y Hy) as [N1 [_ N2]]. auto.
    + destruct (F y Hy) as [F1 F2]. auto.
Qed.

Lemma in_flight_same : forall ts t th x, nth_error ts t = Some th -> flight x = flight th ->
  in_flight (put ts t x) = in_flight ts.
Proof.
  intros ts t th x H Hx. destruct (put_split ts t th x H) as [l1 [l2 [E1 E2]]].
  rewrite E2, E1. unfold in_flight. rewrite !flat_map_app. cbn [flat_map]. rewrite Hx. reflexivity.
Qed.

Lemma each_lane_flights : forall f, (forall i t, flight (f i t) = flight t) ->
  forall ts i, map flight (each_lane f i ts) = map flight ts.
Proof. intros f Hf. induction ts; intros i; cbn [each_lane map]; [reflexivity |]. rewrite Hf, IHts. reflexivity. Qed.
Lemma put4_flight : forall t q f, flight (put4 t q f) = flight t.
Proof. intros t [[[a b] c] d] f. reflexivity. Qed.

Theorem good_at_every_step : forall k L a m m', good m -> act k L a m = Moved m' -> good m'.
Proof.
  intros k L a m m' G H.
  destruct (move_inv _ _ _ _ _ H) as [ts [p [new [s [E [T [R [Ht Hs]]]]]]]].
  destruct (todo_tidy k L a m ts p G E T) as [Td _].
  destruct a as [c t | c w | c]; cbn [part todo block_of put_part] in *.
  - destruct (nth_error ts t) as [th |] eqn:Et; [| discriminate].
    destruct (look k th) as [| o | | w]; try discriminate.
    + injection T as <-. cbn [run] in R. injection R as <- <-.
      eapply (good_after_the_same_flights m m' (AThread c t) ts [next th]); eauto.
      cbn [put_part]. eapply in_flight_same; eauto.
    + destruct (kind_of o); try discriminate. injection T as <-.
      pose proof R as R0. apply run_pbind_ok in R. destruct R as [x [s1 [R1 R2]]]. cbn [run] in R2. injection R2 as <- <-.
      destruct (is_wait o) eqn:W.
      * destruct o; try discriminate; cbn [exec_prog run prun] in R1; injection R1 as <- <-;
          (eapply good_after_a_wait; [exact G | exact E | exact Et | | exact Ht | exact Hs | reflexivity]);
          unfold after_wait, waited;
          match goal with |- context [land_flight ?a ?b ?c ?d] => destruct (land_flight a b c d) end; reflexivity.
      * assert (Keep : forall d q, tget q (fst (mem_of m) d) = Some InFlight -> tget q (fst s1 d) = Some InFlight).
        { eapply (calls_keep_flight _ L (of (AThread c t))); [| exact R1].
          apply exec_prog_calls; [split; reflexivity | exact W]. }
        destruct (is_copy o) eqn:Cp.
        -- assert (exists a off ga go n, o = CpAsync a off ga go n) as [a [off [ga [go [n ->]]]]].
           { destruct o; try discriminate. do 5 eexists. reflexivity. }
           cbn [exec_prog] in R1.
           apply run_plift_ok in R1. destruct R1 as [sa [_ R1]].
           apply run_plift_ok in R1. destruct R1 as [g0 [_ R1]].
           apply run_plift_ok in R1. destruct R1 as [b [_ R1]].
           destruct (aligned (sa + off) 16 && aligned (g0 + go) 16); [| discriminate].
           apply run_pbind_ok in R1. destruct R1 as [[] [s2 [C1 R1]]].
           apply run_pbind_ok in R1. destruct R1 as [bs [s3 [C2 R1]]].
           cbn [run] in R1. injection R1 as <- <-.
           set (Q := if b =? 16 then get_all (g0 + go) 16 else if b =? 0 then Ret (repeat 0 16) else Fail ""%string) in C2.
           assert (Hl : List.length bs = 16%nat).
           { unfold Q in C2. destruct (b =? 16); [eapply get_all_length; exact C2 |].
             destruct (b =? 0); [| discriminate]. cbn [run] in C2. injection C2 as <- _. reflexivity. }
           assert (KQ : forall d q, tget q (fst s2 d) = Some InFlight -> tget q (fst s3 d) = Some InFlight).
           { eapply (calls_keep_flight _ L (of (AThread c t)) Q); [| exact C2]. unfold Q.
             destruct (b =? 16); [apply calls_get |]. destruct (b =? 0); exact Logic.I. }
           eapply (good_after_a_copy m m' c t ts th _ (commits th) (sa + off) bs s3 G E Et); [| exact Ht | exact Hs | | exact Keep]; [reflexivity |].
           rewrite Hl. intros i Hi. destruct (copies_start _ _ _ _ _ _ _ C1 i Hi) as [K1 [K2 K3]]. auto.
        -- eapply (good_after_the_same_flights m m' (AThread c t) ts [x]); eauto.
           cbn [put_part]. eapply in_flight_same; [exact Et |]. eapply flights_unchanged; eauto.
    + injection T as <-. discriminate.
  - pose proof (todo_fits k L (AWarp c w) ts p (mem_of m) new s) as Ft. cbn [part todo] in Ft. specialize (Ft T R).
    cbn [fits] in Ft. destruct Ft as [F1 F2].
    destruct (common_op k WarpWide (warp_of w ts)) as [o |]; [| discriminate]. injection T as <-.
    destruct (Nat.eqb_spec (List.length (warp_of w ts)) 32) as [El |]; [| discriminate]. cbn [negb] in *.
    assert (Fl : map flight new = map flight (warp_of w ts)).
    { destruct o; cbn [warp_prog exec_warp] in R; try discriminate.
      - apply run_plift_ok in R. destruct R as [ads [_ R]].
        apply run_pbind_ok in R. destruct R as [rows [s2 [_ R]]]. cbn [run] in R. injection R as <- _.
        apply each_lane_flights. intros. apply put4_flight.
      - destruct (all (fun t => get4 t a) (warp_of w ts)); [| discriminate].
        destruct (all (fun t => get2 t b) (warp_of w ts)); [| discriminate].
        destruct (all (fun t => get4 t c0) (warp_of w ts)); [| discriminate].
        cbn [run] in R. injection R as <- _. apply each_lane_flights. intros. apply put4_flight. }
    eapply (good_after_the_same_flights m m' (AWarp c w) ts new); eauto.
    + cbn [put_part]. rewrite !in_flight_map. f_equal. unfold put_warp. rewrite !map_app, Fl. unfold warp_of.
      rewrite <- !map_app. f_equal.
      rewrite <- (firstn_skipn (32 * w) ts) at 4. f_equal.
      rewrite <- (firstn_skipn 32 (skipn (32 * w) ts)) at 2. f_equal. rewrite skipn_skipn. f_equal. lia.
    + eapply (calls_keep_flight _ L (of (AWarp c w))); [apply warp_prog_calls; exact El | exact R].
  - destruct (common_op k BlockWide ts) as [o |]; [| discriminate]. injection T as <-.
    pose proof R as R0. cbn [run prun] in R. injection R as <- <-.
    eapply (good_after_the_same_flights m m' (ABlock c) ts (map next ts)); eauto.
    + cbn [put_part]. rewrite !in_flight_map, map_map. reflexivity.
    + intros d q Hq. cbn [fst]. unfold upd. destruct (Nat.eqb_spec d c) as [-> |]; [| exact Hq].
      rewrite tget_tmap. cbn [mem_of fst] in Hq |- *. rewrite Hq. reflexivity.
Qed.

Lemma good_at_the_start : forall k L, good (start k L).
Proof.
  intros k L c ts H. unfold th_of, start in H. cbn [blocks] in H.
  destruct (nth_error (repeat _ _) c) as [b |] eqn:E; [| discriminate]. apply nth_error_In in E. apply repeat_spec in E.
  subst b. injection H as <-. cbn [threads].
  assert (Z0 : forall n t, flight t = [] -> in_flight (repeat t n) = []).
  { intros n t Ht. unfold in_flight. induction n; cbn [repeat flat_map]; [reflexivity |]. rewrite Ht. exact IHn. }
  rewrite Z0 by reflexivity. split; [constructor | intros x []].
Qed.

(* ------------------------------------------------------------------ *)
(** ** One good order decides every order                              *)
(* ------------------------------------------------------------------ *)

(** [n] steps, the first one first. *)
Inductive run_of (k : kernel) (L : launch) : nat -> machine -> machine -> Prop :=
| run_none : forall m, run_of k L 0 m m
| run_more : forall n a m m1 m2, act k L a m = Moved m1 -> run_of k L n m1 m2 -> run_of k L (S n) m m2.

Lemma run_snoc : forall k L n m m1, run_of k L n m m1 -> forall a m2, act k L a m1 = Moved m2 -> run_of k L (S n) m m2.
Proof.
  induction 1; intros b m3 Hb.
  - eapply run_more; [exact Hb | apply run_none].
  - eapply run_more; [exact H | apply (IHrun_of b m3 Hb)].
Qed.

Lemma msteps_run : forall k L m m', msteps k L m m' -> exists n, run_of k L n m m'.
Proof.
  induction 1 as [m | a b c _ [n IH] [x Hx]]; [exists 0%nat; apply run_none |].
  exists (S n). eapply run_snoc; eauto.
Qed.
Lemma run_msteps : forall k L n m m', run_of k L n m m' -> msteps k L m m'.
Proof.
  induction 1; [apply no_step |]. eapply msteps_trans; [| exact IHrun_of].
  eapply then_step; [apply no_step | exists a; exact H].
Qed.

Lemma run_respects_meq : forall k L n m mE, run_of k L n m mE -> forall m', meq m m' ->
  exists mE', run_of k L n m' mE' /\ meq mE mE'.
Proof.
  induction 1 as [m | n a m m1 m2 Ha _ IH]; intros m' Hm; [exists m'; split; [apply run_none | exact Hm] |].
  pose proof (act_respects k L a m m' Hm) as R. rewrite Ha in R.
  destruct (act k L a m') as [m1' | |] eqn:Ea; simpl in R; try tauto.
  destruct (IH m1' R) as [mE' [H1 H2]]. exists mE'. split; [| exact H2]. eapply run_more; eauto.
Qed.

Definition all_dead (m : machine) : Prop :=
  forall c ts, th_of m c = Some ts -> forall th, In th ts -> live th = false.
Lemma ended_is : forall m, ended m = true <-> all_dead m.
Proof.
  intros m. unfold ended, all_dead, th_of. split.
  - intros H c ts Hc th Hin. destruct (nth_error (blocks m) c) as [b |] eqn:E; [| discriminate]. injection Hc as <-.
    rewrite forallb_forall in H. specialize (H b (nth_error_In _ _ E)). rewrite forallb_forall in H.
    specialize (H th Hin). destruct (live th); [discriminate | reflexivity].
  - intros H. apply forallb_forall. intros b Hb. apply forallb_forall. intros th Hin.
    destruct (In_nth_error _ _ Hb) as [c Hc]. rewrite (H c (threads b)) with (th := th); auto. rewrite Hc. reflexivity.
Qed.
Lemma ended_meq : forall m m', meq m m' -> ended m = true -> ended m' = true.
Proof. intros m m' [H _] E. rewrite ended_is in *. intros c ts Hc. apply (E c). rewrite H. exact Hc. Qed.

(** Where every thread has ended there is nothing to do, not even a fault. *)
Lemma ended_waits : forall k L a m, ended m = true -> act k L a m = Waits.
Proof.
  intros k L a m H. rewrite ended_is in H. destruct (th_of m (block_of a)) as [ts |] eqn:E.
  2: apply no_block_no_move; exact E.
  pose proof (an_action_is_its_program k L a m ts E) as P. specialize (H _ _ E).
  assert (No : forall which l, (forall th, In th l -> In th ts) -> common_op k which l = None).
  { intros which [| t0 l] Hin; [reflexivity |]. cbn [common_op].
    rewrite (look_ended k t0); [reflexivity |]. apply H. apply Hin. left. reflexivity. }
  destruct a as [c t | c w | c]; cbn [part todo block_of] in *.
  - destruct (nth_error ts t) as [th |] eqn:Et; [| exact P].
    rewrite (look_ended k th) in P by (apply H; eapply nth_error_In; eauto). exact P.
  - rewrite No in P; [exact P |]. intros th. apply warp_in.
  - rewrite No in P; [exact P |]. auto.
Qed.

Lemma action_dec : forall a b : action, {a = b} + {a <> b}.
Proof. decide equality; apply Nat.eq_dec. Qed.

(** The core: from a machine with one run to an end, nothing faults, and
    any step leads to a machine whose own run is one step shorter and ends
    the same. *)
Lemma one_run_decides : forall k L, wf_kernel k = true ->
  forall n m mE, run_of k L n m mE -> ended mE = true -> good m ->
  (forall a, ~ faults k L a m)
  /\ forall a ma, act k L a m = Moved ma ->
       exists n' mE', n = S n' /\ run_of k L n' ma mE' /\ meq mE' mE.
Proof.
  intros k L Hwf n m mE R HE. induction R as [m | n a m m1 m2 Ha R IH]; intros G.
  - split.
    + intros a [w Hw]. rewrite (ended_waits k L a m HE) in Hw. discriminate.
    + intros a ma Hm. rewrite (ended_waits k L a m HE) in Hm. discriminate.
  - specialize (IH HE (good_at_every_step _ _ _ _ _ G Ha)). destruct IH as [NoF Next]. split.
    + intros b Hb. destruct (action_dec a b) as [<- | Hab].
      * destruct Hb as [w Hb]. congruence.
      * apply (NoF b). eapply a_fault_stays; eauto.
    + intros b mb Hb. destruct (action_dec a b) as [<- | Hab].
      * assert (m1 = mb) by congruence. subst mb. exists n, m2. auto using meq_refl.
      * destruct (two_steps_change_places k L a b m m1 mb Hwf G Hab Ha Hb) as [[x [y [H1 [H2 H3]]]] | [F _]].
        2: { destruct (NoF b F). }
        destruct (Next b x H1) as [n' [mE' [-> [R' E']]]].
        destruct (run_respects_meq _ _ _ _ _ R' y H3) as [mE'' [R'' E'']].
        exists (S n'), mE''. split; [reflexivity |]. split; [eapply run_more; eauto |].
        eapply meq_trans; [apply meq_sym; exact E'' | exact E'].
Qed.

(** If one order of a launch's steps ends without a fault, then from every
    machine ANY order can reach: no step is a fault, the steps taken and the
    steps left add up to the same number, and the end is the same end. *)
Theorem one_good_order_decides : forall k L n m0 mE, wf_kernel k = true -> good m0 ->
  run_of k L n m0 mE -> ended mE = true ->
  forall j m, run_of k L j m0 m ->
    (forall a, ~ faults k L a m)
    /\ exists i mE', (j + i = n)%nat /\ run_of k L i m mE' /\ meq mE' mE.
Proof.
  intros k L n m0 mE Hwf G R HE j m Hj. revert n mE G R HE.
  induction Hj as [m | j a m m1 m2 Ha _ IH]; intros n mE G R HE.
  - split; [apply (one_run_decides k L Hwf n m mE R HE G) |]. exists n, mE. auto using meq_refl.
  - destruct (one_run_decides k L Hwf n m mE R HE G) as [_ Next].
    destruct (Next a m1 Ha) as [n' [mE' [-> [R' E']]]].
    destruct (IH n' mE' (good_at_every_step _ _ _ _ _ G Ha) R' (ended_meq _ _ (meq_sym _ _ E') HE)) as [H1 [i [mE'' [H2 [H3 H4]]]]].
    split; [exact H1 |]. exists i, mE''. split; [lia | split; [exact H3 | eapply meq_trans; eauto]].
Qed.

(** What global memory holds is the same on the same machine. *)
Lemma final_byte_meq : forall L m m' a, meq m m' -> final_byte L (gmem m) a = final_byte L (gmem m') a.
Proof.
  intros L m m' a [_ [_ H]]. cbn [mem_of snd] in H. unfold final_byte. rewrite H. reflexivity.
Qed.

(** The whole launch.  [run_launch] is one order, made to be run.  If it gives
    an answer, then that answer is EVERY order's: however the threads, warps
    and blocks take turns, no step faults, the launch can always go on to its
    end, it cannot go on for ever, and when it has ended every global byte
    holds what [run_launch] says. *)
Theorem every_order_gives_the_answer : forall fuel_rounds fuel k L mE,
  run_launch fuel_rounds fuel k L = Ok mE ->
  exists n, forall j m, run_of k L j (start k L) m ->
    (j <= n)%nat
    /\ (forall a w, act k L a m <> Faults w)
    /\ (exists mE', msteps k L m mE' /\ ended mE' = true)
    /\ (ended m = true -> j = n /\ forall a, final_byte L (gmem m) a = final_byte L (gmem mE) a)
    /\ (ended m = false -> exists a m', act k L a m = Moved m').
Proof.
  intros fr fuel k L mE H.
  assert (Hwf : wf_kernel k = true).
  { unfold run_launch in H. destruct (launch_ok k L) eqn:E; [| discriminate]. unfold launch_ok in E.
    destruct (wf_kernel k); [reflexivity | discriminate]. }
  destruct (the_runner_only_takes_steps _ _ _ _ _ H) as [Hs HE].
  destruct (msteps_run _ _ _ _ Hs) as [n R]. exists n. intros j m Hj.
  destruct (one_good_order_decides k L n _ mE Hwf (good_at_the_start k L) R HE j m Hj) as [NoF [i [mE' [Hij [Ri Ei]]]]].
  split; [lia |]. split; [intros a w Hw; apply (NoF a); exists w; exact Hw |].
  split; [exists mE'; split; [eapply run_msteps; exact Ri | eapply ended_meq; [apply meq_sym; exact Ei | exact HE]] |].
  split.
  - intros Em. inversion Ri as [x | i' a x m1 y Ha Rest]; subst.
    + split; [lia |]. intros a. apply final_byte_meq. exact Ei.
    + rewrite (ended_waits k L a m Em) in Ha. discriminate.
  - intros Em. inversion Ri as [x | i' a x m1 y Ha Rest]; subst; [| eauto].
    rewrite (ended_meq _ _ (meq_sym _ _ Ei) HE) in Em. discriminate.
Qed.

Print Assumptions prim_comm.
Print Assumptions prog_comm.
Print Assumptions exec_is_its_program.
Print Assumptions warp_is_its_program.
Print Assumptions an_action_is_its_program.
Print Assumptions two_steps_change_places.
Print Assumptions a_fault_stays.
Print Assumptions act_respects.
Print Assumptions good_at_every_step.
Print Assumptions good_at_the_start.
Print Assumptions one_good_order_decides.
Print Assumptions every_order_gives_the_answer.
