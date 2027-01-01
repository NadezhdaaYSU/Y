(* The 600 words of each shape, from the two templates, and the small formulas saying there are no others. *)
Require Import List Bool PArith NArith FMapPositive.
Require Import Rup Cnf Case.
Import ListNotations.
Local Open Scope N_scope.

(* ordered n-tuples of positions in V coloured lo on the path/cycle and hi elsewhere *)
Fixpoint tuples (t : bool) (V : list N) (k lo hi : N) (n : nat) (acc : list N) : list (list N) :=
  (* acc holds the tuple so far, in order *)
  match n with
  | O => [acc]
  | S n' =>
    let j := N.of_nat (length acc) in
    flat_map (fun v =>
      if forallb (fun '(i,u) => negb (u =? v) && (tcol t u v =? refcol lo hi k i j)) (combine (range k) acc)
      then tuples t V k lo hi n' (acc ++ [v]) else []) V
  end.
Definition supports (t : bool) (V : list N) (k lo hi : N) := tuples t V k lo hi (N.to_nat k) [].

(* colours missing i among 0,1,2 *)
Definition lo_of (i : N) : N := if i =? 0 then 1 else 0.
Definition hi_of (i : N) : N := if i =? 2 then 1 else 2.
Definition shape := (N * N * N)%type.
Definition class (t : bool) (b n i : N) : list N :=
  filter (fun v => negb (v =? b) && (tcol t b v =? i)) (range n).
Definition word_of (t : bool) (a b c : list N) : list N :=
  map (fun '(x,y) => tcol t x y) (list_prod a b ++ list_prod a c ++ list_prod b c).
(* a word together with a template and the positions of the root and of the three supports *)
Definition sources_at (t : bool) (n b : N) (sh : shape) : list (list N * (bool * list N)) :=
  let '(k0,k1,k2) := sh in
  flat_map (fun x => flat_map (fun y => map (fun z => (word_of t x y z, (t, b :: x ++ y ++ z)))
     (supports t (class t b n 2) k2 (lo_of 2) (hi_of 2)))
     (supports t (class t b n 1) k1 (lo_of 1) (hi_of 1)))
     (supports t (class t b n 0) k0 (lo_of 0) (hi_of 0)).
Definition size_ok (t : bool) (n b : N) (sh : shape) : bool :=
  let '(k0,k1,k2) := sh in
  (N.of_nat (length (class t b n 0)) =? k0) && (N.of_nat (length (class t b n 1)) =? k1) && (N.of_nat (length (class t b n 2)) =? k2).
Definition sources (n : N) (sh : shape) : list (list N * (bool * list N)) :=
  flat_map (fun t => flat_map (fun b => if size_ok t n b sh then sources_at t n b sh else []) (if n =? 16 then [15] else range n)) [false; true].

(* words as positives, for fast lookup *)
Fixpoint key (w : list N) : positive :=
  match w with [] => xH | a :: w' =>
    match a with 0 => xO (xO (key w')) | 1 => xI (xO (key w')) | 2 => xO (xI (key w')) | _ => xI (xI (key w')) end end.
Definition dedup {A} (l : list (list N * A)) : list (list N * A) :=
  rev (snd (fold_left (fun '(seen, out) '(w,a) =>
    match PM.find (key w) seen with Some _ => (seen, out) | None => (PM.add (key w) tt seen, (w,a) :: out) end)
    l (PM.empty unit, []))).
Definition words_src (sh : shape) := let '(k0,k1,k2) := sh in dedup (sources (1 + k0 + k1 + k2) sh).
Definition words (sh : shape) : list (list N) := map fst (words_src sh).

(* formula: the three supports carry the reference colourings, colour 3 is absent, and the word is none of those listed *)
Definition sup_idx (sh : shape) : list N * list N * list N :=
  let '(k0,k1,k2) := sh in (range k0, map (N.add k0) (range k1), map (N.add (k0 + k1)) (range k2)).
Definition cross_idx (sh : shape) : list (N * N) :=
  let '(a,b,c) := sup_idx sh in list_prod a b ++ list_prod a c ++ list_prod b c.
Definition ref_facts (o k lo hi : N) : list fact :=
  map (fun '(i,j) => F (o + i) (o + j) (refcol lo hi k i j) true) (pairs (range k)).
Definition no3 (l : list (N * N)) : list fact := map (fun '(u,v) => F u v 3 false) l.
Definition word_facts (sh : shape) : list fact :=
  let '(k0,k1,k2) := sh in
  ref_facts 0 k0 (lo_of 0) (hi_of 0) ++ ref_facts k0 k1 (lo_of 1) (hi_of 1) ++ ref_facts (k0 + k1) k2 (lo_of 2) (hi_of 2) ++
  no3 (cross_idx sh).
Definition size_of (sh : shape) : N := let '(k0,k1,k2) := sh in k0 + k1 + k2.
Definition block (sh : shape) (w : list N) : clause := map (fun '((u,v),k) => neg_lit u v k) (combine (cross_idx sh) w).
Definition word_formula (sh : shape) : list clause := formula (size_of sh) (word_facts sh) (map (block sh) (words sh)).

(* a four-vertex support coloured as a 4-cycle and a perfect matching cannot occur *)
Definition cyc4 (i j : N) : bool := let d := if i <? j then j - i else i - j in (d =? 1) || (d =? 3).
Definition c4_facts (o a b : N) : list fact :=
  map (fun '(i,j) => F (o + i) (o + j) (if cyc4 i j then a else b) true) (pairs (range 4)).
Definition c4_formula (i : N) (sw : bool) : list clause :=
  let sh := (if i =? 0 then (4,5,5) else if i =? 1 then (5,4,5) else (5,5,4)) in
  let '(k0,k1,k2) := sh in
  let a := if sw then hi_of i else lo_of i in let b := if sw then lo_of i else hi_of i in
  let part j o k := if j =? i then c4_facts o a b else ref_facts o k (lo_of j) (hi_of j) in
  formula 14 (part 0 0 k0 ++ part 1 k0 k1 ++ part 2 (k0 + k1) k2 ++ no3 (cross_idx sh)) [].
