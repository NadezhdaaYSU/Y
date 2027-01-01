(* The balanced cases: both ends of the edge rp have 16 neighbours of its colour, 3. Facts, guards and embedding clauses. *)
Require Import List Bool PArith NArith FMapPositive.
Require Import Rup Cnf Case Words Host Small.
Import ListNotations.
Local Open Scope N_scope.

Record bcase := B { bt2 : bool; bt3 : bool; bn : N; bS : list N; bw : list N }.

(* layout: S0 at 0..4, S1 at 5..9, Y = N2(r) from 10, X = N3(r) from 10 + n with p last, r at the end *)
Section Layout.
Variable c : bcase.
Definition yo := 10. Definition xo := 10 + bn c. Definition bp := 25 + bn c. Definition br := 26 + bn c. Definition bm := 27 + bn c.
Definition b0 := range 5. Definition b1 := map (N.add 5) (range 5). Definition b2 := map (N.add yo) (bS c).
Definition Ys := map (N.add yo) (range (bn c)). Definition Xs := map (N.add xo) (range 16).
Definition bcross := list_prod b0 b1 ++ list_prod b0 b2 ++ list_prod b1 b2.
Definition bfacts : list fact :=
  map (fun '(i,j) => F i j (refcol 1 2 5 i j) true) (pairs (range 5)) ++
  map (fun '(i,j) => F (5 + i) (5 + j) (refcol 0 2 5 i j) true) (pairs (range 5)) ++
  map (fun '(x,y) => F (yo + x) (yo + y) (pal 2 (tcol (bt2 c) x y)) true) (pairs (range (bn c))) ++
  map (fun '(x,y) => F (xo + x) (xo + y) (pal 3 (tcol (bt3 c) x y)) true) (pairs (range 16)) ++
  map (fun '((u,v),k) => F u v k true) (combine bcross (bw c)) ++
  map (fun v => F v bp 3 (memN v (b0 ++ b1 ++ b2))) (b0 ++ b1 ++ Ys) ++
  map (fun v => F v br 0 true) b0 ++ map (fun v => F v br 1 true) b1 ++ map (fun v => F v br 2 true) Ys ++ map (fun v => F v br 3 true) Xs.
End Layout.

(* colours known from the facts *)
Definition ekey (u v : N) : positive := if u <? v then var u v 0 else var v u 0.
Definition kmap (fs : list fact) : PM.t N := fold_left (fun m f => if fb f then PM.add (ekey (fu f) (fv f)) (fc f) m else m) fs (PM.empty N).
Definition known (m : PM.t N) (u v : N) : option N := if u =? v then None else PM.find (ekey u v) m.
Definition kis (m : PM.t N) (u v c : N) : bool := match known m u v with Some k => k =? c | None => false end.

(* ---- auxiliary variables ---- *)
Definition avar (i : N) : positive := N.succ_pos (7080 + i).
Definition selv (g i : N) : positive := avar (120 * g + i).
Definition role (b w j : N) : positive := avar (3720 + (300 * b + (11 * w + j))).
Definition tabv (b k : N) : positive := avar (3720 + (300 * b + (286 + k))).
Definition slots := range 11.
Definition table := (bool * list N * list N)%type.
Definition tables : list table :=
  [(false,[0;1;11;3;12],[2;4;5;6;7;8;9;10;13;14;15]);
   (true,[0;1;11;3;15],[2;4;6;5;7;8;9;10;13;14;12]);
   (true,[0;1;13;2;10],[3;6;4;5;7;12;14;15;11;9;8]);
   (true,[0;10;2;13;1],[7;14;4;9;3;12;6;8;11;5;15]);
   (true,[0;12;3;2;8],[13;9;5;4;11;1;14;15;7;6;10]);
   (true,[0;12;13;7;15],[8;5;9;14;1;10;6;2;3;4;11])].
Definition tty (T : table) : bool := fst (fst T).
Definition tanc (T : table) : list N := snd (fst T).
Definition trest (T : table) : list N := snd T.
Definition numbered {A} (l : list A) : list (N * A) := combine (range (N.of_nat (length l))) l.
Fixpoint gpairs {A} (l : list A) : list (A * A) := match l with [] => [] | x :: l' => map (fun y => (x,y)) l' ++ gpairs l' end.
Definition eqlb (a b : list N) : bool := if list_eq_dec N.eq_dec a b then true else false.
Definition same_all (l : list N) : bool := match l with [] => false | x :: l' => forallb (N.eqb x) l' end.
Definition samel_all (l : list (list N)) : bool := match l with [] => false | x :: l' => forallb (eqlb x) l' end.
(* colour, inside the neighbourhood of colour o, of anchor i to slot j in a table; slots with colour k to slot j *)
Definition acol (o : N) (T : table) (i j : N) : N := pal o (tcol (tty T) (nthN (tanc T) i) (nthN (trest T) j)).
Definition scol (o : N) (T : table) (j j' : N) : N := pal o (tcol (tty T) (nthN (trest T) j) (nthN (trest T) j')).
Definition mslots (o : N) (T : table) (j k : N) : list N := filter (fun j' => negb (j' =? j) && (scol o T j j' =? k)) slots.
Definition amo2 (l : list positive) : list clause := map (fun '(x,y) => [xI x; xI y]) (gpairs l).

(* block b: centre u, colour o, anchor A (five neighbours of u, a pentagon of known colours), candidate members W *)
Definition anchor_part (b w i : N) (o v : N) (a : N) : list clause :=
  (* member w at index i, anchor vertex v at index a *)
  flat_map (fun j => let cs := map (fun T => acol o T a j) tables in
      if same_all cs then [[xI (role b i j); pos_lit v w (hd 0 cs)]]
      else map (fun k => [xI (role b i j); neg_lit v w k]) (filter (fun k => negb (memN k cs)) colours) ++
           map (fun '(k,q) => [xI (tabv b k); xI (role b i j); pos_lit v w q]) (numbered cs)) slots.
Definition pair_part (b i i' : N) (na : lit) (MS : list (N * list (list N))) : list clause :=
  flat_map (fun '(j,ls) => if samel_all ls then [xI (role b i j) :: na :: map (fun j' => xO (role b i' j')) (hd [] ls)]
      else map (fun '(k,l) => xI (tabv b k) :: xI (role b i j) :: na :: map (fun j' => xO (role b i' j')) l) (numbered ls)) MS.
Definition emb_clauses (m : PM.t N) (b u o : N) (A W : list N) : list clause :=
  let NW := numbered W in let TV := map (tabv b) (range 6) in
  let MS := map (fun q => map (fun j => (j, map (fun T => mslots o T j q) tables)) slots) colours in
  (map xO TV :: amo2 TV) ++
  flat_map (fun '(i,w) => (neg_lit u w o :: map (fun j => xO (role b i j)) slots) :: map (fun j => [xI (role b i j); pos_lit u w o]) slots ++ amo2 (map (role b i) slots)) NW ++
  flat_map (fun '(i,i') => map (fun j => [xI (role b i j); xI (role b i' j)]) slots) (gpairs (range (N.of_nat (length W)))) ++
  flat_map (fun '(i,w) => flat_map (fun '(a,v) => anchor_part b w i o v a) (numbered A)) NW ++
  flat_map (fun '((i,w),(i',w')) => match known m w w' with
      | Some q => if q =? o then [] else pair_part b i i' (neg_lit u w' o) (nth (N.to_nat q) MS [])
      | None => [] end) (gpairs NW).
Definition pent (m : PM.t N) (o : N) (A : list N) : bool :=
  forallb (fun '(i,j) => kis m (nthN A i) (nthN A j) (pal o (refcol 0 1 5 i j))) (pairs (range 5)).
Fixpoint nodupb (l : list N) : bool := match l with [] => true | x :: l' => negb (memN x l') && nodupb l' end.
Definition block_ok (m : PM.t N) (n u o : N) (A W : list N) : bool :=
  (N.of_nat (length A) =? 5) && (N.of_nat (length W) <=? 26) && forallb (fun a => kis m u a o) A && pent m o A && nodupb (u :: A ++ W) && forallb (fun v => v <? n) (u :: A ++ W).
Definition emb_block (m : PM.t N) (n b : N) (K : N * N * list N * list N) : list clause :=
  let '(u,o,own,cand) := K in
  match find (pent m o) (perms (filter (fun w => kis m u w o) own)) with
  | Some A => let W := filter (fun w => negb (w =? u) && match known m u w with Some k => k =? o | None => true end) cand in
              if block_ok m n u o A W then emb_clauses m b u o A W else []
  | None => [] end.

(* guard g: the vertices of W joined to u by colour k form one of the listed sets, given as bit masks *)
Definition mask (s : list N) : N := fold_right (fun x a => N.lor (N.shiftl 1 x) a) 0 s.
Definition fam (t : bool) (n : N) : list N := nodup N.eq_dec (map mask (supports t (range n) 5 0 1) ++ map mask (supports t (range n) 4 0 1)).
Definition guard_clauses (g u k : N) (W FM : list N) : list clause :=
  map (fun i => xO (selv g i)) (range (N.of_nat (length FM))) ::
  flat_map (fun '(i,s) => map (fun '(x,w) => [xI (selv g i); if N.testbit s x then pos_lit u w k else neg_lit u w k]) (numbered W)) (numbered FM).

Definition amo_edges (m : N) : list clause := flat_map (fun v => flat_map (fun u => amo2 (map (var u v) colours)) (range v)) (range m).

Section Formula.
Variable c : bcase.
Definition centres : list (N * N * list N * list N) :=
  let S := b0 ++ b1 ++ b2 c in
  map (fun u => (u, 2, Xs c, Ys c ++ b0 ++ b1)) (Xs c) ++ map (fun u => (u, 3, Ys c, Xs c)) (Ys c) ++
  map (fun u => (u, 2, br c :: S, Xs c ++ filter (fun y => negb (memN y (b2 c))) (Ys c))) S.
Definition bguards : list clause :=
  let FY := fam (bt2 c) (bn c) in let FX := fam (bt3 c) 16 in
  flat_map (fun '(g,(u,k,W,FM)) => guard_clauses g u k W FM)
    (numbered (map (fun u => (u, 3, Ys c, FY)) (map (N.add (xo c)) (range 15)) ++ map (fun u => (u, 2, Xs c, FX)) (Ys c))).
Definition bformula : list clause :=
  let fs := bfacts c in let m := kmap fs in
  formula (bm c) fs (amo_edges (bm c) ++ bguards ++ flat_map (fun '(b,K) => emb_block m (bm c) b K) (numbered centres)).
End Formula.
