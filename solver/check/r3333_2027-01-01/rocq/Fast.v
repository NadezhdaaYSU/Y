(* The same checker on 16-way tries: literals are four hexadecimal digits, clause numbers six. *)
Require Import List Bool PArith NArith Lia.
Require Import Rup.
Import ListNotations.

Inductive hex := h0 | h1 | h2 | h3 | h4 | h5 | h6 | h7 | h8 | h9 | h10 | h11 | h12 | h13 | h14 | h15.
Inductive node (X : Type) := E16 | N16 (x0 x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13 x14 x15 : X).
Arguments E16 {X}. Arguments N16 {X}.
Definition get {X} (e : X) (n : node X) (d : hex) : X :=
  match n with E16 => e | N16 x0 x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13 x14 x15 =>
    match d with h0 => x0 | h1 => x1 | h2 => x2 | h3 => x3 | h4 => x4 | h5 => x5 | h6 => x6 | h7 => x7 | h8 => x8 | h9 => x9 | h10 => x10 | h11 => x11 | h12 => x12 | h13 => x13 | h14 => x14 | h15 => x15 end end.
Definition set {X} (e : X) (n : node X) (d : hex) (v : X) : node X :=
  match n with
  | E16 => match d with h0 => N16 v e e e e e e e e e e e e e e e | h1 => N16 e v e e e e e e e e e e e e e e | h2 => N16 e e v e e e e e e e e e e e e e | h3 => N16 e e e v e e e e e e e e e e e e | h4 => N16 e e e e v e e e e e e e e e e e | h5 => N16 e e e e e v e e e e e e e e e e | h6 => N16 e e e e e e v e e e e e e e e e | h7 => N16 e e e e e e e v e e e e e e e e | h8 => N16 e e e e e e e e v e e e e e e e | h9 => N16 e e e e e e e e e v e e e e e e | h10 => N16 e e e e e e e e e e v e e e e e | h11 => N16 e e e e e e e e e e e v e e e e | h12 => N16 e e e e e e e e e e e e v e e e | h13 => N16 e e e e e e e e e e e e e v e e | h14 => N16 e e e e e e e e e e e e e e v e | h15 => N16 e e e e e e e e e e e e e e e v end
  | N16 x0 x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13 x14 x15 => match d with h0 => N16 v x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13 x14 x15 | h1 => N16 x0 v x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13 x14 x15 | h2 => N16 x0 x1 v x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13 x14 x15 | h3 => N16 x0 x1 x2 v x4 x5 x6 x7 x8 x9 x10 x11 x12 x13 x14 x15 | h4 => N16 x0 x1 x2 x3 v x5 x6 x7 x8 x9 x10 x11 x12 x13 x14 x15 | h5 => N16 x0 x1 x2 x3 x4 v x6 x7 x8 x9 x10 x11 x12 x13 x14 x15 | h6 => N16 x0 x1 x2 x3 x4 x5 v x7 x8 x9 x10 x11 x12 x13 x14 x15 | h7 => N16 x0 x1 x2 x3 x4 x5 x6 v x8 x9 x10 x11 x12 x13 x14 x15 | h8 => N16 x0 x1 x2 x3 x4 x5 x6 x7 v x9 x10 x11 x12 x13 x14 x15 | h9 => N16 x0 x1 x2 x3 x4 x5 x6 x7 x8 v x10 x11 x12 x13 x14 x15 | h10 => N16 x0 x1 x2 x3 x4 x5 x6 x7 x8 x9 v x11 x12 x13 x14 x15 | h11 => N16 x0 x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 v x12 x13 x14 x15 | h12 => N16 x0 x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 v x13 x14 x15 | h13 => N16 x0 x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 v x14 x15 | h14 => N16 x0 x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13 v x15 | h15 => N16 x0 x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13 x14 v end end.
Lemma get_set {X} (e : X) n d v d' : get e (set e n d v) d' = v /\ d' = d \/ get e (set e n d v) d' = get e n d' /\ d' <> d.
Proof. destruct n; destruct d; destruct d'; ((left; split; reflexivity) || (right; split; [reflexivity|discriminate])). Qed.
Definition flip (d : hex) : hex := match d with h0 => h1 | h1 => h0 | h2 => h3 | h3 => h2 | h4 => h5 | h5 => h4 | h6 => h7 | h7 => h6 | h8 => h9 | h9 => h8 | h10 => h11 | h11 => h10 | h12 => h13 | h13 => h12 | h14 => h15 | h15 => h14 end.
Definition hval (d : hex) : N := match d with h0 => 0 | h1 => 1 | h2 => 2 | h3 => 3 | h4 => 4 | h5 => 5 | h6 => 6 | h7 => 7 | h8 => 8 | h9 => 9 | h10 => 10 | h11 => 11 | h12 => 12 | h13 => 13 | h14 => 14 | h15 => 15 end%N.
Definition hex_of (b3 b2 b1 b0 : bool) : hex :=
  match b3, b2, b1, b0 with
  | false, false, false, false => h0
  | false, false, false, true => h1
  | false, false, true, false => h2
  | false, false, true, true => h3
  | false, true, false, false => h4
  | false, true, false, true => h5
  | false, true, true, false => h6
  | false, true, true, true => h7
  | true, false, false, false => h8
  | true, false, false, true => h9
  | true, false, true, false => h10
  | true, false, true, true => h11
  | true, true, false, false => h12
  | true, true, false, true => h13
  | true, true, true, false => h14
  | true, true, true, true => h15
  end.


(* literals *)
Record lit16 := L16 { la : hex; lb : hex; lc : hex; ld : hex }.
Definition neg16 (l : lit16) : lit16 := let '(L16 a b c d) := l in L16 a b c (flip d).
Definition decN (l : lit16) : N := let '(L16 a b c d) := l in (16 * ((hval a * 16 + hval b) * 16 + hval c) + hval d)%N.
Definition dec (l : lit16) : lit := match decN l with N0 => xH | Npos p => p end.
Definition split1 (n : N) : bool * N :=
  match n with N0 => (false, N0) | Npos xH => (true, N0) | Npos (xO p) => (false, Npos p) | Npos (xI p) => (true, Npos p) end.
Definition low4 (n : N) : hex * N :=
  let '(b0,n) := split1 n in let '(b1,n) := split1 n in let '(b2,n) := split1 n in let '(b3,n) := split1 n in (hex_of b3 b2 b1 b0, n).
Definition enc (p : lit) : lit16 :=
  let '(d,n) := low4 (Npos p) in let '(c,n) := low4 n in let '(b,n) := low4 n in let '(a,_) := low4 n in L16 a b c d.
Lemma dec_neg l : dec (neg16 l) = neg (dec l).
Proof.
  destruct l as [a b c d]. unfold dec, decN, neg16. generalize ((hval a * 16 + hval b) * 16 + hval c)%N. intros m.
  destruct m as [|p]; destruct d; reflexivity.
Qed.

(* sets of literals: four levels of 16-way nodes *)
Definition s1 := node bool. Definition s2 := node s1. Definition s3 := node s2. Definition s4 := node s3.
Definition smem (F : s4) (l : lit16) : bool :=
  let '(L16 a b c d) := l in get false (get E16 (get E16 (get E16 F a) b) c) d.
Definition sadd (l : lit16) (F : s4) : s4 :=
  let '(L16 a b c d) := l in
  let F1 := get E16 F a in let F2 := get E16 F1 b in let F3 := get E16 F2 c in
  set E16 F a (set E16 F1 b (set E16 F2 c (set false F3 d true))).
Lemma smem_add l F x : smem (sadd l F) x = true -> x = l \/ smem F x = true.
Proof.
  destruct l as [a b c d], x as [a' b' c' d']. unfold smem, sadd.
  destruct (get_set E16 F a (set E16 (get E16 F a) b (set E16 (get E16 (get E16 F a) b) c (set false (get E16 (get E16 (get E16 F a) b) c) d true))) a') as [[-> ->]|[-> _]]; [|auto].
  destruct (get_set E16 (get E16 F a) b (set E16 (get E16 (get E16 F a) b) c (set false (get E16 (get E16 (get E16 F a) b) c) d true)) b') as [[-> ->]|[-> _]]; [|auto].
  destruct (get_set E16 (get E16 (get E16 F a) b) c (set false (get E16 (get E16 (get E16 F a) b) c) d true) c') as [[-> ->]|[-> _]]; [|auto].
  destruct (get_set false (get E16 (get E16 (get E16 F a) b) c) d true d') as [[_ ->]|[-> _]]; auto.
Qed.

(* clauses by number: six levels *)
Definition cl16 := list lit16.
Record id16 := I16 { i1 : hex; i2 : hex; i3 : hex; i4 : hex; i5 : hex; i6 : hex }.
Definition d1 := node (option cl16). Definition d2 := node d1. Definition d3 := node d2.
Definition d4 := node d3. Definition d5 := node d4. Definition d6 := node d5.
Definition dfind (i : id16) (D : d6) : option cl16 :=
  let '(I16 a b c d e f) := i in get None (get E16 (get E16 (get E16 (get E16 (get E16 D a) b) c) d) e) f.
Definition dset (i : id16) (v : option cl16) (D : d6) : d6 :=
  let '(I16 a b c d e f) := i in
  let D1 := get E16 D a in let D2 := get E16 D1 b in let D3 := get E16 D2 c in let D4 := get E16 D3 d in let D5 := get E16 D4 e in
  set E16 D a (set E16 D1 b (set E16 D2 c (set E16 D3 d (set E16 D4 e (set None D5 f v))))).
Lemma dfind_set i v D j : dfind j (dset i v D) = v \/ dfind j (dset i v D) = dfind j D.
Proof.
  destruct i as [a b c d e f], j as [a' b' c' d' e' f']. unfold dfind, dset.
  match goal with |- context [get E16 (set E16 D a ?v) a'] => destruct (get_set E16 D a v a') as [[-> ->]|[-> _]]; [|auto] end.
  match goal with |- context [get E16 (set E16 ?D b ?v) b'] => destruct (get_set E16 D b v b') as [[-> ->]|[-> _]]; [|auto] end.
  match goal with |- context [get E16 (set E16 ?D c ?v) c'] => destruct (get_set E16 D c v c') as [[-> ->]|[-> _]]; [|auto] end.
  match goal with |- context [get E16 (set E16 ?D d ?v) d'] => destruct (get_set E16 D d v d') as [[-> ->]|[-> _]]; [|auto] end.
  match goal with |- context [get E16 (set E16 ?D e ?v) e'] => destruct (get_set E16 D e v e') as [[-> ->]|[-> _]]; [|auto] end.
  match goal with |- context [get None (set None ?D f ?v) f'] => destruct (get_set None D f v f') as [[-> ->]|[-> _]]; auto end.
Qed.

Inductive res16 := Conf16 | Unit16 (l : lit16) | Stuck16.
Fixpoint sc1 (F : s4) (c : cl16) (l : lit16) : res16 :=
  match c with [] => Unit16 l | x :: c' => if smem F x then sc1 F c' l else Stuck16 end.
Fixpoint sc0 (F : s4) (c : cl16) : res16 :=
  match c with [] => Conf16 | x :: c' => if smem F x then sc0 F c' else sc1 F c' x end.
Fixpoint rup16 (D : d6) (F : s4) (hints : list id16) : bool :=
  match hints with
  | [] => false
  | h :: hs => match dfind h D with None => false | Some c =>
      match sc0 F c with Conf16 => true | Unit16 l => rup16 D (sadd (neg16 l) F) hs | Stuck16 => false end end
  end.
Inductive step16 := Add16 (id : id16) (c : cl16) (hints : list id16) | Del16 (ids : list id16).
Inductive out16 := Done16 | More16 (D : d6) | Bad16.
Fixpoint run16 (D : d6) (p : list step16) : out16 :=
  match p with
  | [] => More16 D
  | Add16 id c h :: p' =>
    if rup16 D (fold_left (fun F l => sadd l F) c E16) h
    then match c with [] => Done16 | _ :: _ => run16 (dset id (Some c) D) p' end else Bad16
  | Del16 ids :: p' => run16 (fold_left (fun D i => dset i None D) ids D) p'
  end.
Fixpoint pieces16 (D : d6) (ps : list (list step16)) : bool :=
  match ps with [] => false | p :: ps' => match run16 D p with Done16 => true | More16 D' => pieces16 D' ps' | Bad16 => false end end.
(* the formula's clauses, numbered by a list of ids given with the proof (any ids will do) *)
Fixpoint load16 (D : d6) (ids : list id16) (f : list clause) {struct f} : option d6 :=
  match f with
  | [] => Some D
  | c :: f' => let c16 := map enc c in
    if forallb (fun l => Pos.eqb (dec (enc l)) l) c then
      match ids with i :: ids' => load16 (dset i (Some c16) D) ids' f' | [] => None end
    else None
  end.
Definition check16 (f : list clause) (ids : list id16) (ps : list (list step16)) : bool :=
  match load16 E16 ids f with Some D => pieces16 D ps | None => false end.

Section Sound.
Variable s : val.
Definition ls (l : lit16) := lsat s (dec l).
Definition cs (c : cl16) : Prop := existsb ls c = true.
Definition finv16 (F : s4) := forall l, smem F l = true -> ls l = false.
Definition dinv16 (D : d6) := forall i c, dfind i D = Some c -> cs c.
Lemma ls_neg l : ls l = true -> ls (neg16 l) = false.
Proof. unfold ls. rewrite dec_neg. apply lsat_neg. Qed.
Lemma finv16_add F l : finv16 F -> ls l = false -> finv16 (sadd l F).
Proof. intros H E x Hx. destruct (smem_add _ _ _ Hx) as [->|h]; auto. Qed.
Lemma sc1_sound F c l x : finv16 F -> sc1 F c l = Unit16 x -> x = l /\ existsb ls c = false.
Proof.
  intros HF. induction c as [|y c IH]; cbn; intros H; [injection H as <-; auto|].
  destruct (smem F y) eqn:E; [|discriminate]. destruct (IH H) as [-> ->]. rewrite (HF _ E). auto.
Qed.
Lemma sc1_nc F c l : sc1 F c l <> Conf16.
Proof. induction c as [|y c IH]; cbn; [discriminate|]. destruct (smem F y); [exact IH|discriminate]. Qed.
Lemma sc0_conf F c : finv16 F -> sc0 F c = Conf16 -> existsb ls c = false.
Proof.
  intros HF. induction c as [|y c IH]; cbn; intros H; [reflexivity|].
  destruct (smem F y) eqn:E; [rewrite (HF _ E); auto|now apply sc1_nc in H].
Qed.
Lemma sc0_unit F c l : finv16 F -> sc0 F c = Unit16 l -> cs c -> ls l = true.
Proof.
  intros HF. unfold cs. induction c as [|y c IH]; cbn; intros H; [discriminate|].
  destruct (smem F y) eqn:E; [rewrite (HF _ E); auto|].
  destruct (sc1_sound _ _ _ _ HF H) as [-> ->]. now rewrite orb_false_r.
Qed.
Lemma rup16_sound D hs : forall F, dinv16 D -> finv16 F -> rup16 D F hs = true -> False.
Proof.
  induction hs as [|h hs IH]; cbn; intros F HD HF H; [discriminate|].
  destruct (dfind h D) as [c|] eqn:E; [|discriminate]. specialize (HD _ _ E) as HC.
  destruct (sc0 F c) eqn:S; [| |discriminate].
  - unfold cs in HC. rewrite (sc0_conf _ _ HF S) in HC. discriminate.
  - apply (IH _ HD) in H; [exact H|]. apply finv16_add; [exact HF|]. apply ls_neg. eapply sc0_unit; eauto.
Qed.
Lemma fals_inv c : forall F, finv16 F -> existsb ls c = false -> finv16 (fold_left (fun F l => sadd l F) c F).
Proof.
  induction c as [|x c IH]; cbn; intros F HF H; [exact HF|]. apply orb_false_iff in H as [H1 H2].
  apply IH; [apply finv16_add|]; auto.
Qed.
Lemma rup16_clause D c h : dinv16 D -> rup16 D (fold_left (fun F l => sadd l F) c E16) h = true -> cs c.
Proof.
  intros HD H. unfold cs. destruct (existsb ls c) eqn:E; [reflexivity|]. exfalso.
  eapply rup16_sound; [exact HD| |exact H]. apply fals_inv; [|exact E]. intros [a b c0 d] M. discriminate M.
Qed.
Lemma dset_inv D i v : dinv16 D -> (forall c, v = Some c -> cs c) -> dinv16 (dset i v D).
Proof. intros HD Hv j c E. destruct (dfind_set i v D j) as [Q|Q]; rewrite Q in E; eauto. Qed.
Lemma del_inv ids : forall D, dinv16 D -> dinv16 (fold_left (fun D i => dset i None D) ids D).
Proof. induction ids as [|i ids IH]; cbn; intros D HD; [exact HD|]. apply IH, dset_inv; [exact HD|discriminate]. Qed.
Lemma run16_sound p : forall D, dinv16 D -> match run16 D p with Done16 => False | More16 D' => dinv16 D' | Bad16 => True end.
Proof.
  induction p as [|[id c h|ids] p IH]; cbn; intros D HD; [exact HD| |].
  - destruct (rup16 D _ h) eqn:E; [|exact I]. pose proof (rup16_clause _ _ _ HD E) as HC.
    destruct c as [|x c]; [discriminate HC|]. apply IH, dset_inv; [exact HD|]. intros c' Ec. injection Ec as <-. exact HC.
  - apply IH. now apply del_inv.
Qed.
Lemma pieces16_sound ps : forall D, dinv16 D -> pieces16 D ps = true -> False.
Proof.
  induction ps as [|p ps IH]; cbn; intros D HD H; [discriminate|].
  pose proof (run16_sound p D HD) as R. destruct (run16 D p); [exact R|eauto|discriminate].
Qed.
Lemma load16_inv f : forall D ids D', dinv16 D -> sat s f -> load16 D ids f = Some D' -> dinv16 D'.
Proof.
  induction f as [|c f IH]; intros D ids D' HD HS H; simpl load16 in H; [injection H as <-; exact HD|].
  destruct (forallb _ c) eqn:E; [|discriminate]. destruct ids as [|i ids]; [discriminate|].
  apply IH in H; auto. - apply dset_inv; [exact HD|]. intros c' Ec. inversion Ec; subst c'; clear Ec.
    assert (HC := HS c (or_introl eq_refl)). unfold csat in HC. unfold cs.
    apply existsb_exists in HC as (l & Il & Hl). apply existsb_exists. exists (enc l). split; [now apply in_map|].
    unfold ls. rewrite forallb_forall in E. apply E in Il. apply Pos.eqb_eq in Il. now rewrite Il.
  - intros c' I. apply HS. now right.
Qed.
End Sound.
Theorem check16_sound f ids ps : check16 f ids ps = true -> unsat f.
Proof.
  unfold check16. intros H s HS. destruct (load16 E16 ids f) as [D|] eqn:E; [|discriminate].
  eapply pieces16_sound; [|exact H]. eapply load16_inv; [|exact HS|exact E].
  intros [a b c d e f'] c' Q. discriminate Q.
Qed.
