(* Marked cases: templates, layout of the chosen vertices, and the facts of each case. *)
Require Import List Bool PArith NArith.
Require Import Rup Cnf.
Import ListNotations.
Local Open Scope N_scope.

Definition memN (x : N) (l : list N) : bool := existsb (N.eqb x) l.
(* the two good 3-colourings of K16 (false = untwisted U, true = twisted T), as printed in the paper *)
Definition tcol (t : bool) (x y : N) : N :=
  let d := N.lxor x y in
  let c := if memN d [1;8;10;12;15] then 0 else if memN d [2;3;7;11;13] then 1 else 2 in
  if t && ((memN x [1;2;8;11] && memN y [5;6;12;15]) || (memN y [1;2;8;11] && memN x [5;6;12;15]))
  then (match c with 0 => 0 | 1 => 2 | _ => 1 end) else c.

(* host colours seen inside N_i(r): the three colours other than i, in increasing order *)
Definition pal (i c : N) : N := if c <? i then c else c + 1.

(* reference colouring of a support: path 0123 or cycle 01234, smaller colour on the path or cycle *)
Definition adj (k i j : N) : bool :=
  let d := if i <? j then j - i else i - j in (d =? 1) || ((k =? 5) && (d =? 4)).
Definition refcol (lo hi k i j : N) : N := if adj k i j then lo else hi.

(* words are stored base 4, first letter lowest *)
Fixpoint digits (n : nat) (x : N) : list N :=
  match n with O => [] | S n' => (x mod 4) :: digits n' (x / 4) end.

Record case := C { ct1 : bool; ct2 : bool; cn1 : N; cn2 : N; ck : N; cS1 : list N; cS2 : list N; cw : list N }.

Fixpoint pairs (l : list N) : list (N * N) :=
  match l with [] => [] | x :: l' => map (fun y => (x,y)) l' ++ pairs l' end.
Definition pos (a : N) (u v c : N) : fact := F (a + u) (a + v) c true.

(* clauses saying that u comes before v in lexicographic order of their colours to the vertices ks *)
Fixpoint lex_clauses (ks : list N) (u v : N) (pre : clause) : list clause :=
  match ks with
  | [] => []
  | x :: ks' =>
    flat_map (fun k => map (fun l => pre ++ [neg_lit x u k; neg_lit x v l]) (range k)) colours ++
    flat_map (fun k => lex_clauses ks' u v (pre ++ [neg_lit x u k; neg_lit x v k])) colours
  end.
Fixpoint sorted_clauses (ks l : list N) : list clause :=
  match l with
  | u :: (v :: _) as l' => lex_clauses ks u v [] ++ sorted_clauses ks l'
  | _ => []
  end.

Section Facts.
Variable c : case.
Definition o1 := ck c.
Definition o2 := ck c + cn1 c.
Definition q := ck c + cn1 c + cn2 c.
Definition s0 := range (ck c).
Definition s1 := map (N.add o1) (cS1 c).
Definition s2 := map (N.add o2) (cS2 c).
Definition crossing := list_prod s0 s1 ++ list_prod s0 s2 ++ list_prod s1 s2.
Definition core_facts : list fact :=
  map (fun '(i,j) => F i j (refcol 1 2 (ck c) i j) true) (pairs s0) ++
  map (fun '(x,y) => F (o1 + x) (o1 + y) (pal 1 (tcol (ct1 c) x y)) true) (pairs (range (cn1 c))) ++
  map (fun '(x,y) => F (o2 + x) (o2 + y) (pal 2 (tcol (ct2 c) x y)) true) (pairs (range (cn2 c))) ++
  map (fun '((u,v),k) => F u v k true) (combine crossing (cw c)).
(* larger version: p = q, r = q+1, then a vertices of N0(r), b of N3(r), e in N0(r) or N3(r) *)
Definition big_facts (a b e : N) : list fact :=
  let S := s0 ++ s1 ++ s2 in let p := q in let r := q + 1 in
  let A := map (N.add (q+2)) (range a) in let B := map (N.add (q+2+a)) (range b) in
  let E := map (N.add (q+2+a+b)) (range e) in
  core_facts ++
  map (fun v => F v p 3 (memN v S)) (range q) ++
  map (fun v => F p v 3 false) (A ++ B ++ E) ++
  F p r 3 true ::
  map (fun v => F v r (if v <? o1 then 0 else if v <? o2 then 1 else 2) true) (range q) ++
  map (fun v => F r v 0 true) A ++ map (fun v => F r v 3 true) B ++
  flat_map (fun v => [F r v 1 false; F r v 2 false]) E.
Definition core_formula := formula q core_facts [].
(* interchangeable vertices are listed in lexicographic order of their colours to 0 (first vertex of S0) and p *)
Definition big_order (a b e : N) : list clause :=
  let p := q in let r := q + 1 in
  let A := map (N.add (q+2)) (range a) in let B := map (N.add (q+2+a)) (range b) in
  let E := map (N.add (q+2+a+b)) (range e) in
  sorted_clauses [0;p] A ++ sorted_clauses [0;p] B ++ sorted_clauses [r;0;p] E.
Definition big_formula (a b e : N) := formula (q + 2 + a + b + e) (big_facts a b e) (big_order a b e).
End Facts.
(* tier 0 = core; otherwise the counts of extra vertices *)
Inductive tier := Core | Big (a b e : N).
Definition formula_of (c : case) (t : tier) := match t with Core => core_formula c | Big a b e => big_formula c a b e end.
