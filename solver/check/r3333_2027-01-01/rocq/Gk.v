(* The coverage computations, one shape at a time. *)
Require Import List Bool PArith NArith FMapPositive.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps Cover F1data Edata Cover2 Apply Local Ticket.
Import ListNotations.
Local Open Scope N_scope.
Definition shof (G : group) : shape := let '((_,_,sh),_,_) := G in sh.
Definition gk (n1 n2 : N) (s : shape) (Gs : list group) : bool :=
  let W := words s in forallb (fun G => if shape_eq (shof G) s then group_ok n1 n2 W G else true) Gs.
Definition only (shs : list shape) (Gs : list group) : bool := forallb (fun G => existsb (shape_eq (shof G)) shs) Gs.
Lemma gk_fine n1 n2 shs Gs : only shs Gs = true -> (forall s, In s shs -> gk n1 n2 s Gs = true) -> groups_fine n1 n2 Gs.
Proof.
  intros O A G I. unfold only in O. rewrite forallb_forall in O. specialize (O G I). apply existsb_exists in O as (s & Is & Es).
  specialize (A s Is). unfold gk in A. rewrite forallb_forall in A. specialize (A G I). rewrite Es in A. apply shape_eq_eq in Es.
  destruct G as [[[[t1 t2] sh] [r1 r2]] keys]. cbn [shof] in Es. now subst.
Qed.
