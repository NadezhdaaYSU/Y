(* Every marked neighbourhood can be renamed to a listed case. *)
Require Import List Bool PArith NArith Arith Lia Permutation FMapPositive.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps F1data Edata.
Import ListNotations.
Local Open Scope N_scope.

(* ---- palettes and templates placed on a colour neighbourhood ---- *)
Definition unpal (i c : N) : N := if c =? i then 3 else if c <? i then c else c - 1.
Lemma unpal_perm : forallb (fun i => perm4 (unpal i)) colours = true. Proof. vm_compute. reflexivity. Qed.
Lemma unpal_inv i c k : i < 4 -> c < 4 -> c <> i -> unpal i c = k -> c = pal i k.
Proof.
  intros Hi Hc Hn <-. unfold unpal, pal. destruct (N.eqb_spec c i); [contradiction|].
  destruct (N.ltb_spec c i); [destruct (N.ltb_spec c i); lia|]. destruct (N.ltb_spec (c-1) i); lia.
Qed.
Definition placed (col : coloring) (i : N) (P : list nat) (t : bool) (n : N) : Prop :=
  len P = n /\ forall x y, x < n -> y < n -> x <> y -> wcol col P x y = pal i (tcol t x y).
Theorem place col i L n : host col -> i < 4 -> vlist L -> (forall x y, In x L -> In y L -> x <> y -> col x y <> i) ->
  len L = n -> n = 15 \/ n = 16 -> exists t P, Permutation L P /\ placed col i P t n.
Proof.
  intros H Hi V A E D.
  assert (PP : perm4 (unpal i) = true).
  { pose proof unpal_perm as U. rewrite forallb_forall in U. apply U. now apply in_colours. }
  destruct (classify (cperm (unpal i) col) L n (host_perm _ _ PP H) V) as (t & P & Pm & T1 & T2); auto.
  - intros x y Ix Iy Dn E3. apply (A x y Ix Iy Dn). unfold cperm, unpal in E3.
    destruct (N.eqb_spec (col x y) i); [assumption|]. pose proof (h_rng _ H x y).
    destruct (N.ltb_spec (col x y) i); lia.
  - exists t, P. split; [exact Pm|]. split; [exact T1|]. intros x y Hx Hy Dn.
    specialize (T2 x y Hx Hy Dn). unfold wcol, cperm in *. apply unpal_inv in T2; auto; [apply (h_rng _ H)|].
    assert (VP := vlist_perm _ _ Pm V).
    apply A; [apply (Permutation_in _ (Permutation_sym Pm)), at_in; lia|apply (Permutation_in _ (Permutation_sym Pm)), at_in; lia|].
    intros E2. apply at_inj in E2; [auto|apply VP|lia|lia].
Qed.

(* ---- automorphisms ---- *)
Fixpoint autsearch (t : bool) (V : list N) (n : nat) (acc : list N) : list (list N) :=
  match n with
  | O => [acc]
  | S n' => let j := N.of_nat (length acc) in
    flat_map (fun v => if forallb (fun '(i,u) => negb (u =? v) && (tcol t u v =? tcol t i j)) (combine (range 16) acc)
                       then autsearch t V n' (acc ++ [v]) else []) V
  end.
Definition auts (t : bool) (n : N) := autsearch t (range n) (N.to_nat n) [].
Definition aut_ok (t : bool) (n : N) (g : list N) : bool :=
  Nat.eqb (length g) (N.to_nat n) && forallb (fun x => x <? n) g &&
  forallb (fun '(i,j) => negb (nthN g i =? nthN g j) && (tcol t (nthN g i) (nthN g j) =? tcol t i j)) (pairs (range n)).
Lemma tcol_sym t x y : tcol t x y = tcol t y x.
Proof. unfold tcol. rewrite (N.lxor_comm y x), (orb_comm (memN x [1;2;8;11] && _)). reflexivity. Qed.

Lemma at_map L g x : x < len g -> at_ (map (at_ L) g) x = at_ L (nthN g x).
Proof.
  intros Hx. unfold at_ at 1. rewrite (nth_indep _ 0%nat (at_ L 0)) by (rewrite map_length; lia). now rewrite map_nth.
Qed.
Lemma nthN_in g x : x < len g -> In (nthN g x) g.
Proof. intros. unfold nthN. apply nth_In. lia. Qed.

Section Move.
Variable col : coloring.
Hypothesis H : host col.
Variables (i : N) (P : list nat) (t : bool) (n : N).
Hypothesis V : vlist P.
Hypothesis T : placed col i P t n.
Variable g : list N.
Hypothesis G : aut_ok t n g = true.
Lemma g_len : len g = n.
Proof. pose proof G as G0. unfold aut_ok in G0. apply andb_true_iff in G0 as [G1 _]. apply andb_true_iff in G1 as [G1 _]. apply Nat.eqb_eq in G1. lia. Qed.
Lemma g_lt x : x < n -> nthN g x < n.
Proof.
  intros Hx. pose proof G as G0. unfold aut_ok in G0. apply andb_true_iff in G0 as [G1 _]. apply andb_true_iff in G1 as [_ G1].
  rewrite forallb_forall in G1. apply N.ltb_lt. apply G1. apply nthN_in. rewrite g_len. exact Hx.
Qed.
Lemma g_pair x y : x < n -> y < n -> x <> y -> nthN g x <> nthN g y /\ tcol t (nthN g x) (nthN g y) = tcol t x y.
Proof.
  intros Hx Hy D. pose proof G as G0. unfold aut_ok in G0. apply andb_true_iff in G0 as [_ G1]. rewrite forallb_forall in G1.
  destruct (N.lt_ge_cases x y) as [L|L].
  - specialize (G1 (x,y)). rewrite in_pairs in G1. specialize (G1 (conj L Hy)). cbv beta iota in G1.
    apply andb_true_iff in G1 as [A B]. apply negb_true_iff, N.eqb_neq in A. apply N.eqb_eq in B. auto.
  - assert (L' : y < x) by lia. specialize (G1 (y,x)). rewrite in_pairs in G1. specialize (G1 (conj L' Hx)). cbv beta iota in G1.
    apply andb_true_iff in G1 as [A B]. apply negb_true_iff, N.eqb_neq in A. apply N.eqb_eq in B. split; [auto|].
    rewrite tcol_sym, B. apply tcol_sym.
Qed.
Lemma move_perm : Permutation P (map (at_ P) g).
Proof.
  destruct T as [T1 _]. apply Permutation_sym, NoDup_Permutation_bis.
  - apply NoDup_nth with (d := 0%nat). intros a b Ha Hb E. rewrite map_length in Ha, Hb.
    assert (E' : at_ (map (at_ P) g) (N.of_nat a) = at_ (map (at_ P) g) (N.of_nat b)) by (unfold at_; now rewrite !Nat2N.id).
    pose proof g_len as GL. rewrite !at_map in E' by lia.
    destruct (N.eq_dec (N.of_nat a) (N.of_nat b)) as [D|D]; [lia|exfalso].
    apply at_inj in E'; [|apply V|rewrite T1; apply g_lt; lia|rewrite T1; apply g_lt; lia].
    now apply (g_pair (N.of_nat a) (N.of_nat b) ltac:(lia) ltac:(lia) D).
  - rewrite map_length. pose proof g_len. lia.
  - intros v I. apply in_map_iff in I as (x & <- & I). apply at_in. rewrite T1.
    destruct (In_nth _ _ 0 I) as (k & Hk & E). pose proof g_len as GL. specialize (g_lt (N.of_nat k) ltac:(lia)).
    unfold nthN. rewrite Nat2N.id, E. auto.
Qed.
Lemma move_placed : placed col i (map (at_ P) g) t n.
Proof.
  destruct T as [T1 T2]. pose proof g_len as GL. split; [rewrite map_length; exact GL|].
  intros x y Hx Hy D. unfold wcol. rewrite !at_map by lia. fold (wcol col P (nthN g x) (nthN g y)).
  destruct (g_pair x y Hx Hy D) as [D' E]. rewrite T2 by (try apply g_lt; auto). now rewrite E.
Qed.
End Move.

(* sublists given by positions *)
Lemma sub_perm P s s' : NoDup P -> NoDup s -> (forall x, In x s -> x < len P) -> (forall x, In x s' -> x < len P) ->
  length s = length s' -> (forall x, In x s -> In x s') -> Permutation (map (at_ P) s) (map (at_ P) s').
Proof.
  intros VP Ns A B L I. apply Permutation_map. apply NoDup_Permutation_bis; auto. lia.
Qed.

(* ---- normalising one foreign support ---- *)
Definition sup_check (t : bool) (n k : N) : bool :=
  let gs := filter (aut_ok t n) (auts t n) in let rs := reps t n k in
  forallb (fun s => existsb (fun g => existsb (fun rp => forallb (fun x => memN (nthN g x) s) rp) rs) gs)
    (supports t (range n) k 0 1).
Definition rep_check (t : bool) (n k : N) : bool :=
  forallb (fun rp => (N.of_nat (length rp) =? k) && forallb (fun x => x <? n) rp &&
    forallb (fun '(i,j) => negb (nthN rp i =? nthN rp j) && (tcol t (nthN rp i) (nthN rp j) =? refcol 0 1 k i j)) (pairs (range k))) (reps t n k).
Definition bools := [false; true].
Lemma sup_all : forallb (fun t => forallb (fun n => forallb (fun k => sup_check t n k && rep_check t n k) [4;5]) [15;16]) bools = true.
Proof. vm_compute. reflexivity. Qed.
