(* From a balanced colouring to one of the listed balanced cases. *)
Require Import List Bool PArith NArith Arith Lia Permutation FMapPositive.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps Cover Cover2 Apply Local Ticket Deg Pair2 Strong Chart Bal BalSat BalEmb BalGuard Bdata.
Require U_w555.
Import ListNotations.
Local Open Scope N_scope.

Definition s555 : shape := (5,5,5).
Definition bgroup := ((bool * N) * list N * list positive)%type.
(* the action read one letter at a time, so that a mismatch is seen early *)
Definition P55 : list (N * N) := list_prod (range 5) (range 5).
Definition L75 : list (N * (N * N)) := map (fun p => (0,p)) P55 ++ map (fun p => (1,p)) P55 ++ map (fun p => (2,p)) P55.
Definition letter (w a b c : list N) (p : N * (N * N)) : N :=
  let '(t,(i,j)) := p in
  if t =? 0 then nthN w (nthN a i * 5 + nthN b j) else if t =? 1 then nthN w (25 + (nthN a i * 5 + nthN c j)) else nthN w (25 + (25 + (nthN b i * 5 + nthN c j))).
Fixpoint lazy_eq {A} (f : A -> N) (l : list A) (m : list N) : bool :=
  match l, m with [], [] => true | x :: l', y :: m' => if f x =? y then lazy_eq f l' m' else false | _, _ => false end.
Lemma lazy_eq_ok {A} (f : A -> N) l : forall m, lazy_eq f l m = true -> map f l = m.
Proof. induction l as [|x l IH]; intros [|y m]; cbn; try discriminate; auto. destruct (N.eqb_spec (f x) y) as [->|]; [|discriminate]. intros E. now rewrite (IH m E). Qed.
Lemma act_letters w a b c : act s555 w a b c = map (letter w a b c) L75.
Proof.
  unfold L75. rewrite !map_app, !map_map. unfold act, s555, P55.
  apply (f_equal2 (@app N)); [|apply (f_equal2 (@app N))]; apply map_ext; intros [i j]; reflexivity.
Qed.
Definition bgroup_ok (W : list (list N)) (G : bgroup) : bool :=
  let '((t,n),q,keys) := G in let K := map unkey keys in let As := refauts 5 in let Cs := map snd (stabs t n q) in
  forallb (fun w => existsb (fun c => existsb (fun a => existsb (fun b => existsb (lazy_eq (letter w a b c) L75) K) As) As) Cs) W.
Definition bpresent (Gs : list bgroup) (t : bool) (n : N) (q : list N) : bool := existsb (fun '((t',n'),q',_) => eqb t' t && (n' =? n) && leq q' q) Gs.
Definition bcases : list bcase := flat_map (fun '((t,n),q,keys) => flat_map (fun k => map (fun t3 => B t t3 n q (unkey k)) [false;true]) keys) bal_groups.
Lemma bgroups_ok : (let W := words s555 in forallb (bgroup_ok W) bal_groups) = true. Proof. vm_compute. reflexivity. Qed.
Lemma bgroups_all : forallb (fun t => forallb (fun n => forallb (fun q => bpresent bal_groups t n q) (reps t n 5)) [15;16]) [false;true] = true.
Proof. vm_compute. reflexivity. Qed.
Lemma aut_trans : forallb (fun t => let G := filter (aut_ok t 16) (auts t 16) in forallb (fun x => existsb (fun g => nthN g 15 =? x) G) (range 16)) [false;true] = true.
Proof. vm_compute. reflexivity. Qed.
Lemma move_to t x : x < 16 -> exists g, aut_ok t 16 g = true /\ nthN g 15 = x.
Proof.
  intros Hx. pose proof aut_trans as Q. rewrite forallb_forall in Q. specialize (Q t ltac:(destruct t; cbn; auto)). cbv zeta in Q.
  rewrite forallb_forall in Q. specialize (Q x ltac:(now apply in_range)). apply existsb_exists in Q as (g & I & E). apply filter_In in I as [_ I]. apply N.eqb_eq in E. eauto.
Qed.
