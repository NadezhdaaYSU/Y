(* Word orbits: from any arranged support triple to a listed case. *)
Require Import List Bool PArith NArith Arith Lia Permutation FMapPositive.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps Cover F1data Edata.
Import ListNotations.
Local Open Scope N_scope.

Definition act (sh : shape) (w a b c : list N) : list N :=
  let '(k0,k1,k2) := sh in
  map (fun '(i,j) => nthN w (nthN a i * k1 + nthN b j)) (list_prod (range k0) (range k1)) ++
  map (fun '(i,j) => nthN w (k0 * k1 + (nthN a i * k2 + nthN c j))) (list_prod (range k0) (range k2)) ++
  map (fun '(i,j) => nthN w (k0 * k1 + (k0 * k2 + (nthN b i * k2 + nthN c j)))) (list_prod (range k1) (range k2)).
Definition refauts (k : N) : list (list N) :=
  filter (fun p => forallb (fun '(i,j) => eqb (adj k (nthN p i) (nthN p j)) (adj k i j)) (pairs (range k))) (perms (range k)).
Definition stabs (t : bool) (n : N) (rp : list N) : list (list N * list N) :=
  flat_map (fun g => let b := map (fun x => index_of (nthN g x) rp) rp in
    if forallb (fun i => i <? len rp) b then [(g,b)] else []) (filter (aut_ok t n) (auts t n)).
Definition group := ((bool * bool * shape) * (list N * list N) * list positive)%type.
Definition keyset (l : list positive) : PM.t unit := fold_left (fun s k => PM.add k tt s) l (PM.empty unit).
Definition has (s : PM.t unit) (k : positive) : bool := match PM.find k s with Some _ => true | None => false end.
Definition group_ok (n1 n2 : N) (W : list (list N)) (G : group) : bool :=
  let '((t1,t2,sh),(r1,r2),keys) := G in let '(k0,_,_) := sh in
  let s := keyset keys in let As := refauts k0 in let Bs := stabs t1 n1 r1 in let Cs := stabs t2 n2 r2 in
  forallb (fun w => existsb (fun a => existsb (fun '(_,b) => existsb (fun '(_,c) => has s (key (act sh w a b c))) Cs) Bs) As) W.
Definition shape_eq (a b : shape) : bool := let '(x,y,z) := a in let '(x',y',z') := b in (x =? x') && (y =? y') && (z =? z').
Definition leq (a b : list N) : bool := if list_eq_dec N.eq_dec a b then true else false.
Definition hdr_eq (G : group) (t1 t2 : bool) (sh : shape) (r1 r2 : list N) : bool :=
  let '((u1,u2,sh'),(q1,q2),_) := G in eqb u1 t1 && eqb u2 t2 && shape_eq sh' sh && leq q1 r1 && leq q2 r2.
Definition present (Gs : list group) t1 t2 sh r1 r2 : bool := existsb (fun G => hdr_eq G t1 t2 sh r1 r2) Gs.

(* ---- words as lists of colours ---- *)
Definition wd (col : coloring) (A B C : list nat) : list N :=
  map (fun '(x,y) => col x y) (list_prod A B ++ list_prod A C ++ list_prod B C).
Lemma prod_map {A B C D} (f : A -> C) (g : B -> D) l m :
  list_prod (map f l) (map g m) = map (fun '(x,y) => (f x, g y)) (list_prod l m).
Proof.
  induction l as [|x l IH]; [reflexivity|]. cbn. rewrite map_app, <- IH. f_equal. rewrite !map_map. reflexivity.
Qed.
Lemma nth_prod {A B} (l : list A) (m : list B) da db i j : (i < length l)%nat -> (j < length m)%nat ->
  nth (i * length m + j) (list_prod l m) (da,db) = (nth i l da, nth j m db).
Proof.
  revert i. induction l as [|x l IH]; intros i Hi Hj; [cbn in Hi; lia|]. cbn [list_prod].
  destruct i as [|i].
  - cbn [Nat.mul Nat.add nth]. rewrite app_nth1 by (now rewrite map_length).
    rewrite (nth_indep _ _ ((fun y => (x,y)) db)) by (now rewrite map_length). now rewrite map_nth.
  - rewrite app_nth2 by (rewrite map_length; cbn; lia). rewrite map_length. cbn [nth].
    replace (S i * length m + j - length m)%nat with (i * length m + j)%nat by (cbn; lia). apply IH; cbn in Hi; lia.
Qed.
Section Act.
Variable col : coloring.
Lemma nth_wd1 A B i j : i < len A -> j < len B ->
  nthN (map (fun '(x,y) => col x y) (list_prod A B)) (i * len B + j) = col (at_ A i) (at_ B j).
Proof.
  intros Hi Hj. unfold nthN, at_. set (f := fun '(x,y) => col x y).
  rewrite (nth_indep _ 0 (f (0%nat,0%nat))).
  2:{ rewrite map_length, prod_length. nia. }
  rewrite (map_nth f). replace (N.to_nat (i * len B + j)) with (N.to_nat i * length B + N.to_nat j)%nat by lia.
  rewrite nth_prod by lia. reflexivity.
Qed.
Lemma nthN_app1 A B i : i < len A -> nthN (A ++ B) i = nthN A i.
Proof. intros. unfold nthN. apply app_nth1. lia. Qed.
Lemma nthN_app2 A B i : nthN (A ++ B) (len A + i) = nthN B i.
Proof. unfold nthN. rewrite app_nth2 by lia. f_equal. lia. Qed.
Lemma map_range_at (g : list N) : g = map (nthN g) (range (len g)).
Proof.
  apply nth_ext with (d := 0) (d' := nthN g 0).
  - rewrite map_length, range_length. lia.
  - intros i Hi. rewrite map_nth. unfold range. rewrite nth_range_from by lia. unfold nthN. f_equal. lia.
Qed.
Theorem act_wd S0 S1 S2 k0 k1 k2 a b c : len S0 = k0 -> len S1 = k1 -> len S2 = k2 ->
  len a = k0 -> len b = k1 -> len c = k2 ->
  (forall x, In x a -> x < k0) -> (forall x, In x b -> x < k1) -> (forall x, In x c -> x < k2) ->
  act (k0,k1,k2) (wd col S0 S1 S2) a b c = wd col (map (at_ S0) a) (map (at_ S1) b) (map (at_ S2) c).
Proof.
  intros L0 L1 L2 La Lb Lc Ba Bb Bc. unfold act, wd. rewrite !map_app.
  assert (N1 : len (map (fun '(x,y) => col x y) (list_prod S0 S1)) = k0 * k1) by (rewrite map_length, prod_length; lia).
  assert (N2 : len (map (fun '(x,y) => col x y) (list_prod S0 S2)) = k0 * k2) by (rewrite map_length, prod_length; lia).
  assert (Ia : forall i, i < k0 -> nthN a i < k0) by (intros; apply Ba, nthN_in; lia).
  assert (Ib : forall i, i < k1 -> nthN b i < k1) by (intros; apply Bb, nthN_in; lia).
  assert (Ic : forall i, i < k2 -> nthN c i < k2) by (intros; apply Bc, nthN_in; lia).
  assert (Ea : map (at_ S0) a = map (fun i => at_ S0 (nthN a i)) (range k0)) by (rewrite (map_range_at a) at 1; rewrite map_map, La; reflexivity).
  assert (Eb : map (at_ S1) b = map (fun i => at_ S1 (nthN b i)) (range k1)) by (rewrite (map_range_at b) at 1; rewrite map_map, Lb; reflexivity).
  assert (Ec : map (at_ S2) c = map (fun i => at_ S2 (nthN c i)) (range k2)) by (rewrite (map_range_at c) at 1; rewrite map_map, Lc; reflexivity).
  rewrite Ea, Eb, Ec, !prod_map, !map_map. f_equal; [|f_equal].
  - apply map_ext_in. intros [i j] I. apply in_prod_iff in I as [Hi Hj]. apply in_range in Hi, Hj.
    rewrite nthN_app1 by (rewrite N1; specialize (Ia i Hi); specialize (Ib j Hj); nia).
    rewrite <- L1. rewrite nth_wd1; rewrite ?L0, ?L1; auto.
  - apply map_ext_in. intros [i j] I. apply in_prod_iff in I as [Hi Hj]. apply in_range in Hi, Hj.
    rewrite <- N1, nthN_app2. rewrite nthN_app1 by (rewrite N2; specialize (Ia i Hi); specialize (Ic j Hj); nia).
    rewrite <- L2. rewrite nth_wd1; rewrite ?L0, ?L2; auto.
  - apply map_ext_in. intros [i j] I. apply in_prod_iff in I as [Hi Hj]. apply in_range in Hi, Hj.
    rewrite <- N1, nthN_app2. rewrite <- N2, nthN_app2.
    rewrite <- L2. rewrite nth_wd1; rewrite ?L1, ?L2; auto.
Qed.
End Act.
Lemma the_word_wd col S0 S1 S2 k0 k1 k2 : len S0 = k0 -> len S1 = k1 -> len S2 = k2 ->
  the_word col S0 S1 S2 k0 k1 k2 = wd col S0 S1 S2.
Proof.
  intros L0 L1 L2. unfold the_word, wd, cross_idx, sup_idx.
  assert (E0 : S0 = map (at_ (S0 ++ S1 ++ S2)) (range k0)).
  { rewrite <- (map_at_range S0) at 1. rewrite L0. apply map_ext_in. intros i I. apply in_range in I. symmetry. now apply (at0 S0 S1 S2 k0 k1 k2). }
  assert (E1 : S1 = map (at_ (S0 ++ S1 ++ S2)) (map (N.add k0) (range k1))).
  { rewrite map_map. rewrite <- (map_at_range S1) at 1. rewrite L1. apply map_ext_in. intros i I. apply in_range in I. symmetry. now apply (at1 S0 S1 S2 k0 k1 k2). }
  assert (E2 : S2 = map (at_ (S0 ++ S1 ++ S2)) (map (N.add (k0 + k1)) (range k2))).
  { rewrite map_map. rewrite <- (map_at_range S2) at 1. rewrite L2. apply map_ext_in. intros i I. symmetry. now apply (at2 S0 S1 S2 k0 k1). }
  set (vs := S0 ++ S1 ++ S2) in *. rewrite E0 at 1 2. rewrite E1 at 1 2. rewrite E2 at 1 2.
  rewrite !prod_map, <- !map_app, map_map. apply map_ext. intros [u v]. reflexivity.
Qed.

(* ---- keys are faithful ---- *)
Fixpoint unkey (p : positive) : list N :=
  match p with
  | xO (xO p') => 0 :: unkey p' | xI (xO p') => 1 :: unkey p' | xO (xI p') => 2 :: unkey p' | xI (xI p') => 3 :: unkey p'
  | _ => [] end.
Lemma unkey_key w : (forall x, In x w -> x < 4) -> unkey (key w) = w.
Proof.
  induction w as [|x w IH]; intros B; [reflexivity|]. assert (Hx := B x (or_introl eq_refl)).
  assert (IH' := IH (fun y I => B y (or_intror I))).
  assert (D : x = 0 \/ x = 1 \/ x = 2 \/ x = 3) by lia.
  destruct D as [->|[->|[->| ->]]]; cbn [key unkey]; now rewrite IH'.
Qed.
Lemma has_in l k : has (keyset l) k = true -> In k l.
Proof.
  unfold keyset. assert (A : forall s, has (fold_left (fun s k => PM.add k tt s) l s) k = true -> In k l \/ has s k = true).
  { induction l as [|x l IH]; cbn; intros s Hh; [auto|]. apply IH in Hh as [Hh|Hh]; [auto|].
    unfold has in Hh. destruct (Pos.eq_dec k x) as [->|D]; [auto|]. rewrite PM.gso in Hh by exact D. auto. }
  intros Hh. apply A in Hh as [Hh|Hh]; [exact Hh|]. unfold has in Hh. rewrite PM.gempty in Hh. discriminate.
Qed.

(* ---- the listed cases ---- *)
Definition cases_of (n1 n2 : N) (G : group) : list case :=
  let '((t1,t2,(k0,_,_)),(r1,r2),keys) := G in map (fun k => C t1 t2 n1 n2 k0 r1 r2 (unkey k)) keys.
Definition f1_cases : list case := flat_map (cases_of 15 16) f1_groups.
Definition e_cases : list case := flat_map (cases_of 15 15) e_groups.

Lemma stabs_in t n rp g b : In (g,b) (stabs t n rp) ->
  aut_ok t n g = true /\ b = map (fun x => index_of (nthN g x) rp) rp /\ (forall i, In i b -> i < len rp).
Proof.
  unfold stabs. rewrite in_flat_map. intros (g' & Ig & I). apply filter_In in Ig as [_ Ig].
  destruct (forallb _ _) eqn:E in I; [|destruct I]. destruct I as [I|[]]. injection I as <- <-.
  split; [exact Ig|split; [reflexivity|]]. intros i Hi. rewrite forallb_forall in E. apply E in Hi. now apply N.ltb_lt.
Qed.
Lemma index_of_nth x l : index_of x l < len l -> nthN l (index_of x l) = x.
Proof.
  induction l as [|y l IH]; cbn [index_of length]; intros B; [lia|].
  destruct (N.eqb_spec x y) as [->|D]; [reflexivity|].
  unfold nthN. rewrite N2Nat.inj_succ. cbn [nth]. apply IH. lia.
Qed.
Lemma refauts_in k a : In a (refauts k) -> Permutation (range k) a /\
  (forall i j, i < j -> j < k -> adj k (nthN a i) (nthN a j) = adj k i j).
Proof.
  unfold refauts. intros I. apply filter_In in I as [I E]. apply perms_perm in I. split; [exact I|].
  intros i j Hi Hj. rewrite forallb_forall in E. specialize (E (i,j)). rewrite in_pairs in E. now apply eqb_prop, E.
Qed.
