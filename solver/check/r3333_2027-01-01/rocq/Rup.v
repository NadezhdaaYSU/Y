(* A small verified checker for RUP proofs with hints (the LRAT format without RAT steps). *)
Require Import List Bool PArith NArith FMapPositive.
Import ListNotations.
Module PM := PositiveMap.

(* Literals: xO v is "v is true", xI v is "v is false". *)
Definition lit := positive.
Definition neg (l : lit) : lit :=
  match l with xO v => xI v | xI v => xO v | xH => xH end.
Definition clause := list lit.
Definition val := positive -> bool.
Definition lsat (s : val) (l : lit) : bool :=
  match l with xO v => s v | xI v => negb (s v) | xH => false end.
Definition csat (s : val) (c : clause) : Prop := existsb (lsat s) c = true.
Definition sat (s : val) (f : list clause) : Prop := forall c, In c f -> csat s c.
Definition unsat (f : list clause) : Prop := forall s, ~ sat s f.

Definition fset := PM.t unit.
Definition falsified (F : fset) (l : lit) : bool :=
  match PM.find l F with Some _ => true | None => false end.

Inductive scan_result := Conflict | Unit (l : lit) | Stuck.
Fixpoint scan1 (F : fset) (c : clause) (l : lit) : scan_result :=
  match c with
  | [] => Unit l
  | x :: c' => if falsified F x then scan1 F c' l else Stuck
  end.
Fixpoint scan0 (F : fset) (c : clause) : scan_result :=
  match c with
  | [] => Conflict
  | x :: c' => if falsified F x then scan0 F c' else scan1 F c' x
  end.

Definition db := PM.t clause.
Fixpoint rup (d : db) (F : fset) (hints : list positive) : bool :=
  match hints with
  | [] => false
  | h :: hs =>
    match PM.find h d with
    | None => false
    | Some c =>
      match scan0 F c with
      | Conflict => true
      | Unit l => rup d (PM.add (neg l) tt F) hs
      | Stuck => false
      end
    end
  end.

Inductive step := Add (id : positive) (c : clause) (hints : list positive) | Del (ids : list positive).
Definition falsify (c : clause) : fset := fold_left (fun F l => PM.add l tt F) c (PM.empty unit).

Inductive outcome := Done | More (d : db) | Bad.
Fixpoint run (d : db) (p : list step) : outcome :=
  match p with
  | [] => More d
  | Add id c h :: p' =>
    if rup d (falsify c) h
    then match c with [] => Done | _ :: _ => run (PM.add id c d) p' end
    else Bad
  | Del ids :: p' => run (fold_left (fun d i => PM.remove i d) ids d) p'
  end.
(* A long proof is read piece by piece. *)
Fixpoint run_pieces (d : db) (ps : list (list step)) : bool :=
  match ps with
  | [] => false
  | p :: ps' => match run d p with Done => true | More d' => run_pieces d' ps' | Bad => false end
  end.
Fixpoint load (d : db) (i : positive) (f : list clause) : db :=
  match f with [] => d | c :: f' => load (PM.add i c d) (Pos.succ i) f' end.
Definition start (f : list clause) : db := load (PM.empty clause) 1%positive f.
Definition check (f : list clause) (ps : list (list step)) : bool := run_pieces (start f) ps.

Section Sound.
Variable s : val.
Definition finv (F : fset) := forall l, falsified F l = true -> lsat s l = false.
Definition dinv (d : db) := forall i c, PM.find i d = Some c -> csat s c.

Lemma falsified_add F l x : falsified (PM.add l tt F) x = true -> x = l \/ falsified F x = true.
Proof.
  unfold falsified. destruct (Pos.eq_dec x l) as [->|n]; [now left|].
  rewrite PM.gso by exact n. auto.
Qed.
Lemma finv_add F l : finv F -> lsat s l = false -> finv (PM.add l tt F).
Proof. intros H E x Hx. destruct (falsified_add _ _ _ Hx) as [->|h]; auto. Qed.
Lemma lsat_neg l : lsat s l = true -> lsat s (neg l) = false.
Proof. destruct l; cbn; try discriminate; destruct (s l); cbn; congruence. Qed.

Lemma scan1_sound F c l x : finv F -> scan1 F c l = Unit x ->
  x = l /\ existsb (lsat s) c = false.
Proof.
  intros HF. induction c as [|y c IH]; cbn; intros H.
  - injection H as <-. auto.
  - destruct (falsified F y) eqn:E; [|discriminate].
    destruct (IH H) as [-> ->]. rewrite (HF _ E). auto.
Qed.
Lemma scan1_not_conflict F c l : scan1 F c l <> Conflict.
Proof. induction c as [|y c IH]; cbn; [discriminate|]. destruct (falsified F y); [exact IH|discriminate]. Qed.
Lemma scan0_conflict F c : finv F -> scan0 F c = Conflict -> existsb (lsat s) c = false.
Proof.
  intros HF. induction c as [|y c IH]; cbn; intros H; [reflexivity|].
  destruct (falsified F y) eqn:E; [rewrite (HF _ E); auto | now apply scan1_not_conflict in H].
Qed.
Lemma scan0_unit F c l : finv F -> scan0 F c = Unit l -> csat s c -> lsat s l = true.
Proof.
  intros HF. unfold csat. induction c as [|y c IH]; cbn; intros H; [discriminate|].
  destruct (falsified F y) eqn:E; [rewrite (HF _ E); auto|].
  destruct (scan1_sound _ _ _ _ HF H) as [-> ->]. now rewrite orb_false_r.
Qed.

Lemma rup_sound d hs : forall F, dinv d -> finv F -> rup d F hs = true -> False.
Proof.
  induction hs as [|h hs IH]; cbn; intros F HD HF H; [discriminate|].
  destruct (PM.find h d) as [c|] eqn:E; [|discriminate].
  specialize (HD _ _ E) as HC. destruct (scan0 F c) eqn:S; [| |discriminate].
  - unfold csat in HC. rewrite (scan0_conflict _ _ HF S) in HC. discriminate.
  - apply (IH _ HD) in H; [exact H|].
    apply finv_add; [exact HF|]. apply lsat_neg. eapply scan0_unit; eauto.
Qed.

Lemma falsify_inv c : forall F, finv F -> existsb (lsat s) c = false ->
  finv (fold_left (fun F l => PM.add l tt F) c F).
Proof.
  induction c as [|x c IH]; cbn; intros F HF H; [exact HF|].
  apply orb_false_iff in H as [H1 H2]. apply IH; [apply finv_add|]; auto.
Qed.
Lemma empty_inv : finv (PM.empty unit).
Proof. intros l H. unfold falsified in H. rewrite PM.gempty in H. discriminate. Qed.

Lemma rup_clause d c h : dinv d -> rup d (falsify c) h = true -> csat s c.
Proof.
  intros HD H. unfold csat. destruct (existsb (lsat s) c) eqn:E; [reflexivity|].
  exfalso. eapply rup_sound; [exact HD| |exact H]. apply falsify_inv; [apply empty_inv|exact E].
Qed.
Lemma remove_inv ids : forall d, dinv d -> dinv (fold_left (fun d i => PM.remove i d) ids d).
Proof.
  induction ids as [|i ids IH]; cbn; intros d HD; [exact HD|]. apply IH. intros j c H.
  destruct (Pos.eq_dec j i) as [->|n]; [rewrite PM.grs in H; discriminate|].
  rewrite PM.gro in H by exact n. eauto.
Qed.
Lemma add_inv d i c : dinv d -> csat s c -> dinv (PM.add i c d).
Proof.
  intros HD HC j c' H. destruct (Pos.eq_dec j i) as [->|n].
  - rewrite PM.gss in H. injection H as <-. exact HC.
  - rewrite PM.gso in H by exact n. eauto.
Qed.
Lemma run_sound p : forall d, dinv d -> match run d p with Done => False | More d' => dinv d' | Bad => True end.
Proof.
  induction p as [|[id c h|ids] p IH]; cbn; intros d HD; [exact HD| |].
  - destruct (rup d (falsify c) h) eqn:E; [|exact I].
    pose proof (rup_clause _ _ _ HD E) as HC. destruct c as [|x c]; [discriminate HC|].
    apply IH. now apply add_inv.
  - apply IH. now apply remove_inv.
Qed.
Lemma run_pieces_sound ps : forall d, dinv d -> run_pieces d ps = true -> False.
Proof.
  induction ps as [|p ps IH]; cbn; intros d HD H; [discriminate|].
  pose proof (run_sound p d HD) as R. destruct (run d p); [exact R|eauto|discriminate].
Qed.
Lemma load_inv f : forall d i, dinv d -> sat s f -> dinv (load d i f).
Proof.
  induction f as [|c f IH]; cbn; intros d i HD HS; [exact HD|].
  apply IH; [apply add_inv; [exact HD|apply HS; now left]|]. intros c' H. apply HS. now right.
Qed.
End Sound.

Theorem check_sound f ps : check f ps = true -> unsat f.
Proof.
  intros H s HS. eapply run_pieces_sound; [|exact H]. apply load_inv; [|exact HS].
  intros i c E. rewrite PM.gempty in E. discriminate.
Qed.
