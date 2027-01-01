
type nat =
| O
| S of nat

(** val fst : ('a1 * 'a2) -> 'a1 **)

let fst = function
| (x, _) -> x

(** val app : 'a1 list -> 'a1 list -> 'a1 list **)

let rec app l m =
  match l with
  | [] -> m
  | a :: l1 -> a :: (app l1 m)

type comparison =
| Eq
| Lt
| Gt

module Coq__1 = struct
 (** val add : nat -> nat -> nat **)

 let rec add n0 m =
   match n0 with
   | O -> m
   | S p -> S (add p m)
end
include Coq__1

(** val map : ('a1 -> 'a2) -> 'a1 list -> 'a2 list **)

let rec map f = function
| [] -> []
| a :: t -> (f a) :: (map f t)

(** val flat_map : ('a1 -> 'a2 list) -> 'a1 list -> 'a2 list **)

let rec flat_map f = function
| [] -> []
| x :: t -> app (f x) (flat_map f t)

(** val fold_left : ('a1 -> 'a2 -> 'a1) -> 'a2 list -> 'a1 -> 'a1 **)

let rec fold_left f l a0 =
  match l with
  | [] -> a0
  | b :: t -> fold_left f t (f a0 b)

(** val existsb : ('a1 -> bool) -> 'a1 list -> bool **)

let rec existsb f = function
| [] -> false
| a :: l0 -> (||) (f a) (existsb f l0)

(** val forallb : ('a1 -> bool) -> 'a1 list -> bool **)

let rec forallb f = function
| [] -> true
| a :: l0 -> (&&) (f a) (forallb f l0)

(** val combine : 'a1 list -> 'a2 list -> ('a1 * 'a2) list **)

let rec combine l l' =
  match l with
  | [] -> []
  | x :: tl ->
    (match l' with
     | [] -> []
     | y :: tl' -> (x, y) :: (combine tl tl'))

(** val list_prod : 'a1 list -> 'a2 list -> ('a1 * 'a2) list **)

let rec list_prod l l' =
  match l with
  | [] -> []
  | x :: t -> app (map (fun y -> (x, y)) l') (list_prod t l')

type positive =
| XI of positive
| XO of positive
| XH

type n =
| N0
| Npos of positive

module Pos =
 struct
  type mask =
  | IsNul
  | IsPos of positive
  | IsNeg
 end

module Coq_Pos =
 struct
  (** val succ : positive -> positive **)

  let rec succ = function
  | XI p -> XO (succ p)
  | XO p -> XI p
  | XH -> XO XH

  (** val add : positive -> positive -> positive **)

  let rec add x y =
    match x with
    | XI p ->
      (match y with
       | XI q0 -> XO (add_carry p q0)
       | XO q0 -> XI (add p q0)
       | XH -> XO (succ p))
    | XO p ->
      (match y with
       | XI q0 -> XI (add p q0)
       | XO q0 -> XO (add p q0)
       | XH -> XI p)
    | XH -> (match y with
             | XI q0 -> XO (succ q0)
             | XO q0 -> XI q0
             | XH -> XO XH)

  (** val add_carry : positive -> positive -> positive **)

  and add_carry x y =
    match x with
    | XI p ->
      (match y with
       | XI q0 -> XI (add_carry p q0)
       | XO q0 -> XO (add_carry p q0)
       | XH -> XI (succ p))
    | XO p ->
      (match y with
       | XI q0 -> XO (add_carry p q0)
       | XO q0 -> XI (add p q0)
       | XH -> XO (succ p))
    | XH ->
      (match y with
       | XI q0 -> XI (succ q0)
       | XO q0 -> XO (succ q0)
       | XH -> XI XH)

  (** val pred_double : positive -> positive **)

  let rec pred_double = function
  | XI p -> XI (XO p)
  | XO p -> XI (pred_double p)
  | XH -> XH

  type mask = Pos.mask =
  | IsNul
  | IsPos of positive
  | IsNeg

  (** val succ_double_mask : mask -> mask **)

  let succ_double_mask = function
  | IsNul -> IsPos XH
  | IsPos p -> IsPos (XI p)
  | IsNeg -> IsNeg

  (** val double_mask : mask -> mask **)

  let double_mask = function
  | IsPos p -> IsPos (XO p)
  | x0 -> x0

  (** val double_pred_mask : positive -> mask **)

  let double_pred_mask = function
  | XI p -> IsPos (XO (XO p))
  | XO p -> IsPos (XO (pred_double p))
  | XH -> IsNul

  (** val sub_mask : positive -> positive -> mask **)

  let rec sub_mask x y =
    match x with
    | XI p ->
      (match y with
       | XI q0 -> double_mask (sub_mask p q0)
       | XO q0 -> succ_double_mask (sub_mask p q0)
       | XH -> IsPos (XO p))
    | XO p ->
      (match y with
       | XI q0 -> succ_double_mask (sub_mask_carry p q0)
       | XO q0 -> double_mask (sub_mask p q0)
       | XH -> IsPos (pred_double p))
    | XH -> (match y with
             | XH -> IsNul
             | _ -> IsNeg)

  (** val sub_mask_carry : positive -> positive -> mask **)

  and sub_mask_carry x y =
    match x with
    | XI p ->
      (match y with
       | XI q0 -> succ_double_mask (sub_mask_carry p q0)
       | XO q0 -> double_mask (sub_mask p q0)
       | XH -> IsPos (pred_double p))
    | XO p ->
      (match y with
       | XI q0 -> double_mask (sub_mask_carry p q0)
       | XO q0 -> succ_double_mask (sub_mask_carry p q0)
       | XH -> double_pred_mask p)
    | XH -> IsNeg

  (** val mul : positive -> positive -> positive **)

  let rec mul x y =
    match x with
    | XI p -> add y (XO (mul p y))
    | XO p -> XO (mul p y)
    | XH -> y

  (** val compare_cont : comparison -> positive -> positive -> comparison **)

  let rec compare_cont r x y =
    match x with
    | XI p ->
      (match y with
       | XI q0 -> compare_cont r p q0
       | XO q0 -> compare_cont Gt p q0
       | XH -> Gt)
    | XO p ->
      (match y with
       | XI q0 -> compare_cont Lt p q0
       | XO q0 -> compare_cont r p q0
       | XH -> Gt)
    | XH -> (match y with
             | XH -> r
             | _ -> Lt)

  (** val compare : positive -> positive -> comparison **)

  let compare =
    compare_cont Eq

  (** val eqb : positive -> positive -> bool **)

  let rec eqb p q0 =
    match p with
    | XI p0 -> (match q0 with
                | XI q1 -> eqb p0 q1
                | _ -> false)
    | XO p0 -> (match q0 with
                | XO q1 -> eqb p0 q1
                | _ -> false)
    | XH -> (match q0 with
             | XH -> true
             | _ -> false)

  (** val coq_Nsucc_double : n -> n **)

  let coq_Nsucc_double = function
  | N0 -> Npos XH
  | Npos p -> Npos (XI p)

  (** val coq_Ndouble : n -> n **)

  let coq_Ndouble = function
  | N0 -> N0
  | Npos p -> Npos (XO p)

  (** val coq_lxor : positive -> positive -> n **)

  let rec coq_lxor p q0 =
    match p with
    | XI p0 ->
      (match q0 with
       | XI q1 -> coq_Ndouble (coq_lxor p0 q1)
       | XO q1 -> coq_Nsucc_double (coq_lxor p0 q1)
       | XH -> Npos (XO p0))
    | XO p0 ->
      (match q0 with
       | XI q1 -> coq_Nsucc_double (coq_lxor p0 q1)
       | XO q1 -> coq_Ndouble (coq_lxor p0 q1)
       | XH -> Npos (XI p0))
    | XH ->
      (match q0 with
       | XI q1 -> Npos (XO q1)
       | XO q1 -> Npos (XI q1)
       | XH -> N0)

  (** val iter_op : ('a1 -> 'a1 -> 'a1) -> positive -> 'a1 -> 'a1 **)

  let rec iter_op op p a =
    match p with
    | XI p0 -> op a (iter_op op p0 (op a a))
    | XO p0 -> iter_op op p0 (op a a)
    | XH -> a

  (** val to_nat : positive -> nat **)

  let to_nat x =
    iter_op Coq__1.add x (S O)
 end

module N =
 struct
  (** val succ_double : n -> n **)

  let succ_double = function
  | N0 -> Npos XH
  | Npos p -> Npos (XI p)

  (** val double : n -> n **)

  let double = function
  | N0 -> N0
  | Npos p -> Npos (XO p)

  (** val succ : n -> n **)

  let succ = function
  | N0 -> Npos XH
  | Npos p -> Npos (Coq_Pos.succ p)

  (** val succ_pos : n -> positive **)

  let succ_pos = function
  | N0 -> XH
  | Npos p -> Coq_Pos.succ p

  (** val add : n -> n -> n **)

  let add n0 m =
    match n0 with
    | N0 -> m
    | Npos p -> (match m with
                 | N0 -> n0
                 | Npos q0 -> Npos (Coq_Pos.add p q0))

  (** val sub : n -> n -> n **)

  let sub n0 m =
    match n0 with
    | N0 -> N0
    | Npos n' ->
      (match m with
       | N0 -> n0
       | Npos m' ->
         (match Coq_Pos.sub_mask n' m' with
          | Coq_Pos.IsPos p -> Npos p
          | _ -> N0))

  (** val mul : n -> n -> n **)

  let mul n0 m =
    match n0 with
    | N0 -> N0
    | Npos p -> (match m with
                 | N0 -> N0
                 | Npos q0 -> Npos (Coq_Pos.mul p q0))

  (** val compare : n -> n -> comparison **)

  let compare n0 m =
    match n0 with
    | N0 -> (match m with
             | N0 -> Eq
             | Npos _ -> Lt)
    | Npos n' -> (match m with
                  | N0 -> Gt
                  | Npos m' -> Coq_Pos.compare n' m')

  (** val eqb : n -> n -> bool **)

  let eqb n0 m =
    match n0 with
    | N0 -> (match m with
             | N0 -> true
             | Npos _ -> false)
    | Npos p -> (match m with
                 | N0 -> false
                 | Npos q0 -> Coq_Pos.eqb p q0)

  (** val leb : n -> n -> bool **)

  let leb x y =
    match compare x y with
    | Gt -> false
    | _ -> true

  (** val ltb : n -> n -> bool **)

  let ltb x y =
    match compare x y with
    | Lt -> true
    | _ -> false

  (** val pos_div_eucl : positive -> n -> n * n **)

  let rec pos_div_eucl a b =
    match a with
    | XI a' ->
      let (q0, r) = pos_div_eucl a' b in
      let r' = succ_double r in
      if leb b r' then ((succ_double q0), (sub r' b)) else ((double q0), r')
    | XO a' ->
      let (q0, r) = pos_div_eucl a' b in
      let r' = double r in
      if leb b r' then ((succ_double q0), (sub r' b)) else ((double q0), r')
    | XH ->
      (match b with
       | N0 -> (N0, (Npos XH))
       | Npos p -> (match p with
                    | XH -> ((Npos XH), N0)
                    | _ -> (N0, (Npos XH))))

  (** val div_eucl : n -> n -> n * n **)

  let div_eucl a b =
    match a with
    | N0 -> (N0, N0)
    | Npos na -> (match b with
                  | N0 -> (N0, a)
                  | Npos _ -> pos_div_eucl na b)

  (** val div : n -> n -> n **)

  let div a b =
    fst (div_eucl a b)

  (** val coq_lxor : n -> n -> n **)

  let coq_lxor n0 m =
    match n0 with
    | N0 -> m
    | Npos p -> (match m with
                 | N0 -> n0
                 | Npos q0 -> Coq_Pos.coq_lxor p q0)

  (** val to_nat : n -> nat **)

  let to_nat = function
  | N0 -> O
  | Npos p -> Coq_Pos.to_nat p
 end

type lit = positive

type clause = lit list

(** val var : n -> n -> n -> positive **)

let var u v c =
  N.succ_pos
    (N.add
      (N.mul (Npos (XO (XO XH)))
        (N.add (N.div (N.mul v (N.sub v (Npos XH))) (Npos (XO XH))) u)) c)

(** val pos_lit : n -> n -> n -> lit **)

let pos_lit u v c =
  XO (if N.ltb u v then var u v c else var v u c)

(** val neg_lit : n -> n -> n -> lit **)

let neg_lit u v c =
  XI (if N.ltb u v then var u v c else var v u c)

(** val range_from : n -> nat -> n list **)

let rec range_from a = function
| O -> []
| S k' -> a :: (range_from (N.succ a) k')

(** val range : n -> n list **)

let range n0 =
  range_from N0 (N.to_nat n0)

(** val colours : n list **)

let colours =
  N0 :: ((Npos XH) :: ((Npos (XO XH)) :: ((Npos (XI XH)) :: [])))

(** val alo : n -> clause list **)

let alo m =
  flat_map (fun v ->
    map (fun u -> map (fun c -> XO (var u v c)) colours) (range v)) (range m)

(** val tri : n -> clause list **)

let tri m =
  flat_map (fun x ->
    flat_map (fun v ->
      flat_map (fun u ->
        map (fun c -> (XI (var u v c)) :: ((XI (var u x c)) :: ((XI
          (var v x c)) :: []))) colours) (range v)) (range x)) (range m)

(** val base : n -> clause list **)

let base m =
  app (alo m) (tri m)

type fact = { fu : n; fv : n; fc : n; fb : bool }

(** val unit_of : fact -> clause **)

let unit_of f =
  (if f.fb then pos_lit f.fu f.fv f.fc else neg_lit f.fu f.fv f.fc) :: []

(** val formula : n -> fact list -> clause list -> clause list **)

let formula m facts extra =
  app (map unit_of facts) (app extra (base m))

(** val memN : n -> n list -> bool **)

let memN x l =
  existsb (N.eqb x) l

(** val tcol : bool -> n -> n -> n **)

let tcol t x y =
  let d = N.coq_lxor x y in
  let c =
    if memN d ((Npos XH) :: ((Npos (XO (XO (XO XH)))) :: ((Npos (XO (XI (XO
         XH)))) :: ((Npos (XO (XO (XI XH)))) :: ((Npos (XI (XI (XI
         XH)))) :: [])))))
    then N0
    else if memN d ((Npos (XO XH)) :: ((Npos (XI XH)) :: ((Npos (XI (XI
              XH))) :: ((Npos (XI (XI (XO XH)))) :: ((Npos (XI (XO (XI
              XH)))) :: [])))))
         then Npos XH
         else Npos (XO XH)
  in
  if (&&) t
       ((||)
         ((&&)
           (memN x ((Npos XH) :: ((Npos (XO XH)) :: ((Npos (XO (XO (XO
             XH)))) :: ((Npos (XI (XI (XO XH)))) :: [])))))
           (memN y ((Npos (XI (XO XH))) :: ((Npos (XO (XI XH))) :: ((Npos (XO
             (XO (XI XH)))) :: ((Npos (XI (XI (XI XH)))) :: []))))))
         ((&&)
           (memN y ((Npos XH) :: ((Npos (XO XH)) :: ((Npos (XO (XO (XO
             XH)))) :: ((Npos (XI (XI (XO XH)))) :: [])))))
           (memN x ((Npos (XI (XO XH))) :: ((Npos (XO (XI XH))) :: ((Npos (XO
             (XO (XI XH)))) :: ((Npos (XI (XI (XI XH)))) :: [])))))))
  then (match c with
        | N0 -> N0
        | Npos p -> (match p with
                     | XH -> Npos (XO XH)
                     | _ -> Npos XH))
  else c

(** val pal : n -> n -> n **)

let pal i c =
  if N.ltb c i then c else N.add c (Npos XH)

(** val adj : n -> n -> n -> bool **)

let adj k i j =
  let d = if N.ltb i j then N.sub j i else N.sub i j in
  (||) (N.eqb d (Npos XH))
    ((&&) (N.eqb k (Npos (XI (XO XH)))) (N.eqb d (Npos (XO (XO XH)))))

(** val refcol : n -> n -> n -> n -> n -> n **)

let refcol lo hi k i j =
  if adj k i j then lo else hi

type case = { ct1 : bool; ct2 : bool; cn1 : n; cn2 : n; ck : n; cS1 : 
              n list; cS2 : n list; cw : n list }

(** val pairs : n list -> (n * n) list **)

let rec pairs = function
| [] -> []
| x :: l' -> app (map (fun y -> (x, y)) l') (pairs l')

(** val lex_clauses : n list -> n -> n -> clause -> clause list **)

let rec lex_clauses ks u v pre =
  match ks with
  | [] -> []
  | x :: ks' ->
    app
      (flat_map (fun k ->
        map (fun l -> app pre ((neg_lit x u k) :: ((neg_lit x v l) :: [])))
          (range k)) colours)
      (flat_map (fun k ->
        lex_clauses ks' u v
          (app pre ((neg_lit x u k) :: ((neg_lit x v k) :: [])))) colours)

(** val sorted_clauses : n list -> n list -> clause list **)

let rec sorted_clauses ks = function
| [] -> []
| u :: l' ->
  (match l' with
   | [] -> []
   | v :: _ -> app (lex_clauses ks u v []) (sorted_clauses ks l'))

(** val o1 : case -> n **)

let o1 c =
  c.ck

(** val o2 : case -> n **)

let o2 c =
  N.add c.ck c.cn1

(** val q : case -> n **)

let q c =
  N.add (N.add c.ck c.cn1) c.cn2

(** val s0 : case -> n list **)

let s0 c =
  range c.ck

(** val s1 : case -> n list **)

let s1 c =
  map (N.add (o1 c)) c.cS1

(** val s2 : case -> n list **)

let s2 c =
  map (N.add (o2 c)) c.cS2

(** val crossing : case -> (n * n) list **)

let crossing c =
  app (list_prod (s0 c) (s1 c))
    (app (list_prod (s0 c) (s2 c)) (list_prod (s1 c) (s2 c)))

(** val core_facts : case -> fact list **)

let core_facts c =
  app
    (map (fun pat ->
      let (i, j) = pat in
      { fu = i; fv = j; fc = (refcol (Npos XH) (Npos (XO XH)) c.ck i j); fb =
      true }) (pairs (s0 c)))
    (app
      (map (fun pat ->
        let (x, y) = pat in
        { fu = (N.add (o1 c) x); fv = (N.add (o1 c) y); fc =
        (pal (Npos XH) (tcol c.ct1 x y)); fb = true }) (pairs (range c.cn1)))
      (app
        (map (fun pat ->
          let (x, y) = pat in
          { fu = (N.add (o2 c) x); fv = (N.add (o2 c) y); fc =
          (pal (Npos (XO XH)) (tcol c.ct2 x y)); fb = true })
          (pairs (range c.cn2)))
        (map (fun pat ->
          let (y, k) = pat in
          let (u, v) = y in { fu = u; fv = v; fc = k; fb = true })
          (combine (crossing c) c.cw))))

(** val big_facts : case -> n -> n -> n -> fact list **)

let big_facts c a b e =
  let s = app (s0 c) (app (s1 c) (s2 c)) in
  let p = q c in
  let r = N.add (q c) (Npos XH) in
  let a0 = map (N.add (N.add (q c) (Npos (XO XH)))) (range a) in
  let b0 = map (N.add (N.add (N.add (q c) (Npos (XO XH))) a)) (range b) in
  let e0 =
    map (N.add (N.add (N.add (N.add (q c) (Npos (XO XH))) a) b)) (range e)
  in
  app (core_facts c)
    (app
      (map (fun v -> { fu = v; fv = p; fc = (Npos (XI XH)); fb =
        (memN v s) }) (range (q c)))
      (app
        (map (fun v -> { fu = p; fv = v; fc = (Npos (XI XH)); fb = false })
          (app a0 (app b0 e0))) ({ fu = p; fv = r; fc = (Npos (XI XH)); fb =
        true } :: (app
                    (map (fun v -> { fu = v; fv = r; fc =
                      (if N.ltb v (o1 c)
                       then N0
                       else if N.ltb v (o2 c) then Npos XH else Npos (XO XH));
                      fb = true }) (range (q c)))
                    (app
                      (map (fun v -> { fu = r; fv = v; fc = N0; fb = true })
                        a0)
                      (app
                        (map (fun v -> { fu = r; fv = v; fc = (Npos (XI XH));
                          fb = true }) b0)
                        (flat_map (fun v -> { fu = r; fv = v; fc = (Npos XH);
                          fb = false } :: ({ fu = r; fv = v; fc = (Npos (XO
                          XH)); fb = false } :: [])) e0)))))))

(** val core_formula : case -> clause list **)

let core_formula c =
  formula (q c) (core_facts c) []

(** val big_order : case -> n -> n -> n -> clause list **)

let big_order c a b e =
  let p = q c in
  let r = N.add (q c) (Npos XH) in
  let a0 = map (N.add (N.add (q c) (Npos (XO XH)))) (range a) in
  let b0 = map (N.add (N.add (N.add (q c) (Npos (XO XH))) a)) (range b) in
  let e0 =
    map (N.add (N.add (N.add (N.add (q c) (Npos (XO XH))) a) b)) (range e)
  in
  app (sorted_clauses (N0 :: (p :: [])) a0)
    (app (sorted_clauses (N0 :: (p :: [])) b0)
      (sorted_clauses (r :: (N0 :: (p :: []))) e0))

(** val big_formula : case -> n -> n -> n -> clause list **)

let big_formula c a b e =
  formula (N.add (N.add (N.add (N.add (q c) (Npos (XO XH))) a) b) e)
    (big_facts c a b e) (big_order c a b e)

type tier =
| Core
| Big of n * n * n

(** val formula_of : case -> tier -> clause list **)

let formula_of c = function
| Core -> core_formula c
| Big (a, b, e) -> big_formula c a b e

type hex =
| H0
| H1
| H2
| H3
| H4
| H5
| H6
| H7
| H8
| H9
| H10
| H11
| H12
| H13
| H14
| H15

type 'x node =
| E16
| N16 of 'x * 'x * 'x * 'x * 'x * 'x * 'x * 'x * 'x * 'x * 'x * 'x * 
   'x * 'x * 'x * 'x

(** val get : 'a1 -> 'a1 node -> hex -> 'a1 **)

let get e n0 d =
  match n0 with
  | E16 -> e
  | N16 (x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15) ->
    (match d with
     | H0 -> x0
     | H1 -> x1
     | H2 -> x2
     | H3 -> x3
     | H4 -> x4
     | H5 -> x5
     | H6 -> x6
     | H7 -> x7
     | H8 -> x8
     | H9 -> x9
     | H10 -> x10
     | H11 -> x11
     | H12 -> x12
     | H13 -> x13
     | H14 -> x14
     | H15 -> x15)

(** val set : 'a1 -> 'a1 node -> hex -> 'a1 -> 'a1 node **)

let set e n0 d v =
  match n0 with
  | E16 ->
    (match d with
     | H0 -> N16 (v, e, e, e, e, e, e, e, e, e, e, e, e, e, e, e)
     | H1 -> N16 (e, v, e, e, e, e, e, e, e, e, e, e, e, e, e, e)
     | H2 -> N16 (e, e, v, e, e, e, e, e, e, e, e, e, e, e, e, e)
     | H3 -> N16 (e, e, e, v, e, e, e, e, e, e, e, e, e, e, e, e)
     | H4 -> N16 (e, e, e, e, v, e, e, e, e, e, e, e, e, e, e, e)
     | H5 -> N16 (e, e, e, e, e, v, e, e, e, e, e, e, e, e, e, e)
     | H6 -> N16 (e, e, e, e, e, e, v, e, e, e, e, e, e, e, e, e)
     | H7 -> N16 (e, e, e, e, e, e, e, v, e, e, e, e, e, e, e, e)
     | H8 -> N16 (e, e, e, e, e, e, e, e, v, e, e, e, e, e, e, e)
     | H9 -> N16 (e, e, e, e, e, e, e, e, e, v, e, e, e, e, e, e)
     | H10 -> N16 (e, e, e, e, e, e, e, e, e, e, v, e, e, e, e, e)
     | H11 -> N16 (e, e, e, e, e, e, e, e, e, e, e, v, e, e, e, e)
     | H12 -> N16 (e, e, e, e, e, e, e, e, e, e, e, e, v, e, e, e)
     | H13 -> N16 (e, e, e, e, e, e, e, e, e, e, e, e, e, v, e, e)
     | H14 -> N16 (e, e, e, e, e, e, e, e, e, e, e, e, e, e, v, e)
     | H15 -> N16 (e, e, e, e, e, e, e, e, e, e, e, e, e, e, e, v))
  | N16 (x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15) ->
    (match d with
     | H0 ->
       N16 (v, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14,
         x15)
     | H1 ->
       N16 (x0, v, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14,
         x15)
     | H2 ->
       N16 (x0, x1, v, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14,
         x15)
     | H3 ->
       N16 (x0, x1, x2, v, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14,
         x15)
     | H4 ->
       N16 (x0, x1, x2, x3, v, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14,
         x15)
     | H5 ->
       N16 (x0, x1, x2, x3, x4, v, x6, x7, x8, x9, x10, x11, x12, x13, x14,
         x15)
     | H6 ->
       N16 (x0, x1, x2, x3, x4, x5, v, x7, x8, x9, x10, x11, x12, x13, x14,
         x15)
     | H7 ->
       N16 (x0, x1, x2, x3, x4, x5, x6, v, x8, x9, x10, x11, x12, x13, x14,
         x15)
     | H8 ->
       N16 (x0, x1, x2, x3, x4, x5, x6, x7, v, x9, x10, x11, x12, x13, x14,
         x15)
     | H9 ->
       N16 (x0, x1, x2, x3, x4, x5, x6, x7, x8, v, x10, x11, x12, x13, x14,
         x15)
     | H10 ->
       N16 (x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, v, x11, x12, x13, x14,
         x15)
     | H11 ->
       N16 (x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, v, x12, x13, x14,
         x15)
     | H12 ->
       N16 (x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, v, x13, x14,
         x15)
     | H13 ->
       N16 (x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, v, x14,
         x15)
     | H14 ->
       N16 (x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, v,
         x15)
     | H15 ->
       N16 (x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14,
         v))

(** val flip : hex -> hex **)

let flip = function
| H0 -> H1
| H1 -> H0
| H2 -> H3
| H3 -> H2
| H4 -> H5
| H5 -> H4
| H6 -> H7
| H7 -> H6
| H8 -> H9
| H9 -> H8
| H10 -> H11
| H11 -> H10
| H12 -> H13
| H13 -> H12
| H14 -> H15
| H15 -> H14

(** val hval : hex -> n **)

let hval = function
| H0 -> N0
| H1 -> Npos XH
| H2 -> Npos (XO XH)
| H3 -> Npos (XI XH)
| H4 -> Npos (XO (XO XH))
| H5 -> Npos (XI (XO XH))
| H6 -> Npos (XO (XI XH))
| H7 -> Npos (XI (XI XH))
| H8 -> Npos (XO (XO (XO XH)))
| H9 -> Npos (XI (XO (XO XH)))
| H10 -> Npos (XO (XI (XO XH)))
| H11 -> Npos (XI (XI (XO XH)))
| H12 -> Npos (XO (XO (XI XH)))
| H13 -> Npos (XI (XO (XI XH)))
| H14 -> Npos (XO (XI (XI XH)))
| H15 -> Npos (XI (XI (XI XH)))

(** val hex_of : bool -> bool -> bool -> bool -> hex **)

let hex_of b3 b2 b1 b0 =
  if b3
  then if b2
       then if b1 then if b0 then H15 else H14 else if b0 then H13 else H12
       else if b1 then if b0 then H11 else H10 else if b0 then H9 else H8
  else if b2
       then if b1 then if b0 then H7 else H6 else if b0 then H5 else H4
       else if b1 then if b0 then H3 else H2 else if b0 then H1 else H0

type lit16 = { la : hex; lb : hex; lc : hex; ld : hex }

(** val neg16 : lit16 -> lit16 **)

let neg16 l =
  let { la = a; lb = b; lc = c; ld = d } = l in
  { la = a; lb = b; lc = c; ld = (flip d) }

(** val decN : lit16 -> n **)

let decN l =
  let { la = a; lb = b; lc = c; ld = d } = l in
  N.add
    (N.mul (Npos (XO (XO (XO (XO XH)))))
      (N.add
        (N.mul
          (N.add (N.mul (hval a) (Npos (XO (XO (XO (XO XH)))))) (hval b))
          (Npos (XO (XO (XO (XO XH)))))) (hval c))) (hval d)

(** val dec : lit16 -> lit **)

let dec l =
  match decN l with
  | N0 -> XH
  | Npos p -> p

(** val split1 : n -> bool * n **)

let split1 = function
| N0 -> (false, N0)
| Npos p0 ->
  (match p0 with
   | XI p -> (true, (Npos p))
   | XO p -> (false, (Npos p))
   | XH -> (true, N0))

(** val low4 : n -> hex * n **)

let low4 n0 =
  let (b0, n1) = split1 n0 in
  let (b1, n2) = split1 n1 in
  let (b2, n3) = split1 n2 in
  let (b3, n4) = split1 n3 in ((hex_of b3 b2 b1 b0), n4)

(** val enc : lit -> lit16 **)

let enc p =
  let (d, n0) = low4 (Npos p) in
  let (c, n1) = low4 n0 in
  let (b, n2) = low4 n1 in
  let (a, _) = low4 n2 in { la = a; lb = b; lc = c; ld = d }

type s3 = bool node

type s4 = s3 node

type s5 = s4 node

type s6 = s5 node

(** val smem : s6 -> lit16 -> bool **)

let smem f l =
  let { la = a; lb = b; lc = c; ld = d } = l in
  get false (get E16 (get E16 (get E16 f a) b) c) d

(** val sadd : lit16 -> s6 -> s6 **)

let sadd l f =
  let { la = a; lb = b; lc = c; ld = d } = l in
  let f1 = get E16 f a in
  let f2 = get E16 f1 b in
  let f3 = get E16 f2 c in
  set E16 f a (set E16 f1 b (set E16 f2 c (set false f3 d true)))

type cl16 = lit16 list

type id16 = { i1 : hex; i2 : hex; i3 : hex; i4 : hex; i5 : hex; i6 : hex }

type d1 = cl16 option node

type d2 = d1 node

type d3 = d2 node

type d4 = d3 node

type d5 = d4 node

type d6 = d5 node

(** val dfind : id16 -> d6 -> cl16 option **)

let dfind i d =
  let { i1 = a; i2 = b; i3 = c; i4 = d0; i5 = e; i6 = f } = i in
  get None (get E16 (get E16 (get E16 (get E16 (get E16 d a) b) c) d0) e) f

(** val dset : id16 -> cl16 option -> d6 -> d6 **)

let dset i v d =
  let { i1 = a; i2 = b; i3 = c; i4 = d0; i5 = e; i6 = f } = i in
  let d7 = get E16 d a in
  let d8 = get E16 d7 b in
  let d9 = get E16 d8 c in
  let d10 = get E16 d9 d0 in
  let d11 = get E16 d10 e in
  set E16 d a
    (set E16 d7 b
      (set E16 d8 c (set E16 d9 d0 (set E16 d10 e (set None d11 f v)))))

type res16 =
| Conf16
| Unit16 of lit16
| Stuck16

(** val sc1 : s6 -> cl16 -> lit16 -> res16 **)

let rec sc1 f c l =
  match c with
  | [] -> Unit16 l
  | x :: c' -> if smem f x then sc1 f c' l else Stuck16

(** val sc0 : s6 -> cl16 -> res16 **)

let rec sc0 f = function
| [] -> Conf16
| x :: c' -> if smem f x then sc0 f c' else sc1 f c' x

(** val rup16 : d6 -> s6 -> id16 list -> bool **)

let rec rup16 d f = function
| [] -> false
| h :: hs ->
  (match dfind h d with
   | Some c ->
     (match sc0 f c with
      | Conf16 -> true
      | Unit16 l -> rup16 d (sadd (neg16 l) f) hs
      | Stuck16 -> false)
   | None -> false)

type step16 =
| Add16 of id16 * cl16 * id16 list
| Del16 of id16 list

type out16 =
| Done16
| More16 of d6
| Bad16

(** val run16 : d6 -> step16 list -> out16 **)

let rec run16 d = function
| [] -> More16 d
| s :: p' ->
  (match s with
   | Add16 (id, c, h) ->
     if rup16 d (fold_left (fun f l -> sadd l f) c E16) h
     then (match c with
           | [] -> Done16
           | _ :: _ -> run16 (dset id (Some c) d) p')
     else Bad16
   | Del16 ids -> run16 (fold_left (fun d0 i -> dset i None d0) ids d) p')

(** val load16 : d6 -> id16 list -> clause list -> d6 option **)

let rec load16 d ids = function
| [] -> Some d
| c :: f' ->
  let c16 = map enc c in
  if forallb (fun l -> Coq_Pos.eqb (dec (enc l)) l) c
  then (match ids with
        | [] -> None
        | i :: ids' -> load16 (dset i (Some c16) d) ids' f')
  else None
