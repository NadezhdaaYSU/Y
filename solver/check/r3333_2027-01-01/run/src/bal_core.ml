
(** val negb : bool -> bool **)

let negb = function
| true -> false
| false -> true

type nat =
| O
| S of nat

(** val option_map : ('a1 -> 'a2) -> 'a1 option -> 'a2 option **)

let option_map f = function
| Some a -> Some (f a)
| None -> None

(** val fst : ('a1 * 'a2) -> 'a1 **)

let fst = function
| (x, _) -> x

(** val snd : ('a1 * 'a2) -> 'a2 **)

let snd = function
| (_, y) -> y

(** val length : 'a1 list -> nat **)

let rec length = function
| [] -> O
| _ :: l' -> S (length l')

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

module type EqLtLe =
 sig
  type t
 end

module MakeOrderTac =
 functor (O:EqLtLe) ->
 functor (P:sig
 end) ->
 struct
 end

(** val hd : 'a1 -> 'a1 list -> 'a1 **)

let hd default = function
| [] -> default
| x :: _ -> x

(** val in_dec : ('a1 -> 'a1 -> bool) -> 'a1 -> 'a1 list -> bool **)

let rec in_dec h a = function
| [] -> false
| y :: l0 -> let s = h y a in if s then true else in_dec h a l0

(** val nth : nat -> 'a1 list -> 'a1 -> 'a1 **)

let rec nth n0 l default =
  match n0 with
  | O -> (match l with
          | [] -> default
          | x :: _ -> x)
  | S m -> (match l with
            | [] -> default
            | _ :: t0 -> nth m t0 default)

(** val list_eq_dec : ('a1 -> 'a1 -> bool) -> 'a1 list -> 'a1 list -> bool **)

let rec list_eq_dec eq_dec0 l l' =
  match l with
  | [] -> (match l' with
           | [] -> true
           | _ :: _ -> false)
  | y :: l0 ->
    (match l' with
     | [] -> false
     | a :: l1 -> if eq_dec0 y a then list_eq_dec eq_dec0 l0 l1 else false)

(** val map : ('a1 -> 'a2) -> 'a1 list -> 'a2 list **)

let rec map f = function
| [] -> []
| a :: t0 -> (f a) :: (map f t0)

(** val flat_map : ('a1 -> 'a2 list) -> 'a1 list -> 'a2 list **)

let rec flat_map f = function
| [] -> []
| x :: t0 -> app (f x) (flat_map f t0)

(** val fold_left : ('a1 -> 'a2 -> 'a1) -> 'a2 list -> 'a1 -> 'a1 **)

let rec fold_left f l a0 =
  match l with
  | [] -> a0
  | b :: t0 -> fold_left f t0 (f a0 b)

(** val fold_right : ('a2 -> 'a1 -> 'a1) -> 'a1 -> 'a2 list -> 'a1 **)

let rec fold_right f a0 = function
| [] -> a0
| b :: t0 -> f b (fold_right f a0 t0)

(** val existsb : ('a1 -> bool) -> 'a1 list -> bool **)

let rec existsb f = function
| [] -> false
| a :: l0 -> (||) (f a) (existsb f l0)

(** val forallb : ('a1 -> bool) -> 'a1 list -> bool **)

let rec forallb f = function
| [] -> true
| a :: l0 -> (&&) (f a) (forallb f l0)

(** val filter : ('a1 -> bool) -> 'a1 list -> 'a1 list **)

let rec filter f = function
| [] -> []
| x :: l0 -> if f x then x :: (filter f l0) else filter f l0

(** val find : ('a1 -> bool) -> 'a1 list -> 'a1 option **)

let rec find f = function
| [] -> None
| x :: tl -> if f x then Some x else find f tl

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
  | x :: t0 -> app (map (fun y -> (x, y)) l') (list_prod t0 l')

(** val nodup : ('a1 -> 'a1 -> bool) -> 'a1 list -> 'a1 list **)

let rec nodup decA = function
| [] -> []
| x :: xs0 ->
  if in_dec decA x xs0 then nodup decA xs0 else x :: (nodup decA xs0)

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
       | XI q -> XO (add_carry p q)
       | XO q -> XI (add p q)
       | XH -> XO (succ p))
    | XO p ->
      (match y with
       | XI q -> XI (add p q)
       | XO q -> XO (add p q)
       | XH -> XI p)
    | XH -> (match y with
             | XI q -> XO (succ q)
             | XO q -> XI q
             | XH -> XO XH)

  (** val add_carry : positive -> positive -> positive **)

  and add_carry x y =
    match x with
    | XI p ->
      (match y with
       | XI q -> XI (add_carry p q)
       | XO q -> XO (add_carry p q)
       | XH -> XI (succ p))
    | XO p ->
      (match y with
       | XI q -> XO (add_carry p q)
       | XO q -> XI (add p q)
       | XH -> XO (succ p))
    | XH ->
      (match y with
       | XI q -> XI (succ q)
       | XO q -> XO (succ q)
       | XH -> XI XH)

  (** val pred_double : positive -> positive **)

  let rec pred_double = function
  | XI p -> XI (XO p)
  | XO p -> XI (pred_double p)
  | XH -> XH

  (** val pred_N : positive -> n **)

  let pred_N = function
  | XI p -> Npos (XO p)
  | XO p -> Npos (pred_double p)
  | XH -> N0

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
       | XI q -> double_mask (sub_mask p q)
       | XO q -> succ_double_mask (sub_mask p q)
       | XH -> IsPos (XO p))
    | XO p ->
      (match y with
       | XI q -> succ_double_mask (sub_mask_carry p q)
       | XO q -> double_mask (sub_mask p q)
       | XH -> IsPos (pred_double p))
    | XH -> (match y with
             | XH -> IsNul
             | _ -> IsNeg)

  (** val sub_mask_carry : positive -> positive -> mask **)

  and sub_mask_carry x y =
    match x with
    | XI p ->
      (match y with
       | XI q -> succ_double_mask (sub_mask_carry p q)
       | XO q -> double_mask (sub_mask p q)
       | XH -> IsPos (pred_double p))
    | XO p ->
      (match y with
       | XI q -> double_mask (sub_mask_carry p q)
       | XO q -> succ_double_mask (sub_mask_carry p q)
       | XH -> double_pred_mask p)
    | XH -> IsNeg

  (** val mul : positive -> positive -> positive **)

  let rec mul x y =
    match x with
    | XI p -> add y (XO (mul p y))
    | XO p -> XO (mul p y)
    | XH -> y

  (** val iter : ('a1 -> 'a1) -> 'a1 -> positive -> 'a1 **)

  let rec iter f x = function
  | XI n' -> f (iter f (iter f x n') n')
  | XO n' -> iter f (iter f x n') n'
  | XH -> f x

  (** val compare_cont : comparison -> positive -> positive -> comparison **)

  let rec compare_cont r x y =
    match x with
    | XI p ->
      (match y with
       | XI q -> compare_cont r p q
       | XO q -> compare_cont Gt p q
       | XH -> Gt)
    | XO p ->
      (match y with
       | XI q -> compare_cont Lt p q
       | XO q -> compare_cont r p q
       | XH -> Gt)
    | XH -> (match y with
             | XH -> r
             | _ -> Lt)

  (** val compare : positive -> positive -> comparison **)

  let compare =
    compare_cont Eq

  (** val eqb : positive -> positive -> bool **)

  let rec eqb p q =
    match p with
    | XI p0 -> (match q with
                | XI q0 -> eqb p0 q0
                | _ -> false)
    | XO p0 -> (match q with
                | XO q0 -> eqb p0 q0
                | _ -> false)
    | XH -> (match q with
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

  (** val coq_lor : positive -> positive -> positive **)

  let rec coq_lor p q =
    match p with
    | XI p0 ->
      (match q with
       | XI q0 -> XI (coq_lor p0 q0)
       | XO q0 -> XI (coq_lor p0 q0)
       | XH -> p)
    | XO p0 ->
      (match q with
       | XI q0 -> XI (coq_lor p0 q0)
       | XO q0 -> XO (coq_lor p0 q0)
       | XH -> XI p0)
    | XH -> (match q with
             | XO q0 -> XI q0
             | _ -> q)

  (** val coq_lxor : positive -> positive -> n **)

  let rec coq_lxor p q =
    match p with
    | XI p0 ->
      (match q with
       | XI q0 -> coq_Ndouble (coq_lxor p0 q0)
       | XO q0 -> coq_Nsucc_double (coq_lxor p0 q0)
       | XH -> Npos (XO p0))
    | XO p0 ->
      (match q with
       | XI q0 -> coq_Nsucc_double (coq_lxor p0 q0)
       | XO q0 -> coq_Ndouble (coq_lxor p0 q0)
       | XH -> Npos (XI p0))
    | XH ->
      (match q with
       | XI q0 -> Npos (XO q0)
       | XO q0 -> Npos (XI q0)
       | XH -> N0)

  (** val shiftl : positive -> n -> positive **)

  let shiftl p = function
  | N0 -> p
  | Npos n1 -> iter (fun x -> XO x) p n1

  (** val testbit : positive -> n -> bool **)

  let rec testbit p n0 =
    match p with
    | XI p0 -> (match n0 with
                | N0 -> true
                | Npos n1 -> testbit p0 (pred_N n1))
    | XO p0 -> (match n0 with
                | N0 -> false
                | Npos n1 -> testbit p0 (pred_N n1))
    | XH -> (match n0 with
             | N0 -> true
             | Npos _ -> false)

  (** val iter_op : ('a1 -> 'a1 -> 'a1) -> positive -> 'a1 -> 'a1 **)

  let rec iter_op op p a =
    match p with
    | XI p0 -> op a (iter_op op p0 (op a a))
    | XO p0 -> iter_op op p0 (op a a)
    | XH -> a

  (** val to_nat : positive -> nat **)

  let to_nat x =
    iter_op Coq__1.add x (S O)

  (** val of_succ_nat : nat -> positive **)

  let rec of_succ_nat = function
  | O -> XH
  | S x -> succ (of_succ_nat x)

  (** val eq_dec : positive -> positive -> bool **)

  let rec eq_dec p x0 =
    match p with
    | XI p0 -> (match x0 with
                | XI p1 -> eq_dec p0 p1
                | _ -> false)
    | XO p0 -> (match x0 with
                | XO p1 -> eq_dec p0 p1
                | _ -> false)
    | XH -> (match x0 with
             | XH -> true
             | _ -> false)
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
                 | Npos q -> Npos (Coq_Pos.add p q))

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
                 | Npos q -> Npos (Coq_Pos.mul p q))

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
                 | Npos q -> Coq_Pos.eqb p q)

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
      let (q, r) = pos_div_eucl a' b in
      let r' = succ_double r in
      if leb b r' then ((succ_double q), (sub r' b)) else ((double q), r')
    | XO a' ->
      let (q, r) = pos_div_eucl a' b in
      let r' = double r in
      if leb b r' then ((succ_double q), (sub r' b)) else ((double q), r')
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

  (** val coq_lor : n -> n -> n **)

  let coq_lor n0 m =
    match n0 with
    | N0 -> m
    | Npos p -> (match m with
                 | N0 -> n0
                 | Npos q -> Npos (Coq_Pos.coq_lor p q))

  (** val coq_lxor : n -> n -> n **)

  let coq_lxor n0 m =
    match n0 with
    | N0 -> m
    | Npos p -> (match m with
                 | N0 -> n0
                 | Npos q -> Coq_Pos.coq_lxor p q)

  (** val shiftl : n -> n -> n **)

  let shiftl a n0 =
    match a with
    | N0 -> N0
    | Npos a0 -> Npos (Coq_Pos.shiftl a0 n0)

  (** val testbit : n -> n -> bool **)

  let testbit a n0 =
    match a with
    | N0 -> false
    | Npos p -> Coq_Pos.testbit p n0

  (** val to_nat : n -> nat **)

  let to_nat = function
  | N0 -> O
  | Npos p -> Coq_Pos.to_nat p

  (** val of_nat : nat -> n **)

  let of_nat = function
  | O -> N0
  | S n' -> Npos (Coq_Pos.of_succ_nat n')

  (** val eq_dec : n -> n -> bool **)

  let eq_dec n0 m =
    match n0 with
    | N0 -> (match m with
             | N0 -> true
             | Npos _ -> false)
    | Npos p -> (match m with
                 | N0 -> false
                 | Npos p0 -> Coq_Pos.eq_dec p p0)
 end

type 'x compare0 =
| LT
| EQ
| GT

module type OrderedType =
 sig
  type t

  val compare : t -> t -> t compare0

  val eq_dec : t -> t -> bool
 end

module OrderedTypeFacts =
 functor (O:OrderedType) ->
 struct
  module TO =
   struct
    type t = O.t
   end

  module IsTO =
   struct
   end

  module OrderTac = MakeOrderTac(TO)(IsTO)

  (** val eq_dec : O.t -> O.t -> bool **)

  let eq_dec =
    O.eq_dec

  (** val lt_dec : O.t -> O.t -> bool **)

  let lt_dec x y =
    match O.compare x y with
    | LT -> true
    | _ -> false

  (** val eqb : O.t -> O.t -> bool **)

  let eqb x y =
    if eq_dec x y then true else false
 end

module KeyOrderedType =
 functor (O:OrderedType) ->
 struct
  module MO = OrderedTypeFacts(O)
 end

module PositiveOrderedTypeBits =
 struct
  type t = positive

  (** val compare : t -> t -> positive compare0 **)

  let rec compare p y =
    match p with
    | XI p0 -> (match y with
                | XI p1 -> compare p0 p1
                | _ -> GT)
    | XO p0 -> (match y with
                | XO p1 -> compare p0 p1
                | _ -> LT)
    | XH -> (match y with
             | XI _ -> LT
             | XO _ -> GT
             | XH -> EQ)

  (** val eq_dec : positive -> positive -> bool **)

  let eq_dec x y =
    match Coq_Pos.compare x y with
    | Eq -> true
    | _ -> false
 end

(** val append : positive -> positive -> positive **)

let rec append i j =
  match i with
  | XI ii -> XI (append ii j)
  | XO ii -> XO (append ii j)
  | XH -> j

module PositiveMap =
 struct
  module E = PositiveOrderedTypeBits

  module ME = KeyOrderedType(E)

  type key = positive

  type 'a tree =
  | Leaf
  | Node of 'a tree * 'a option * 'a tree

  type 'a t = 'a tree

  (** val empty : 'a1 t **)

  let empty =
    Leaf

  (** val is_empty : 'a1 t -> bool **)

  let rec is_empty = function
  | Leaf -> true
  | Node (l, o, r) ->
    (match o with
     | Some _ -> false
     | None -> (&&) (is_empty l) (is_empty r))

  (** val find : key -> 'a1 t -> 'a1 option **)

  let rec find i = function
  | Leaf -> None
  | Node (l, o, r) ->
    (match i with
     | XI ii -> find ii r
     | XO ii -> find ii l
     | XH -> o)

  (** val mem : key -> 'a1 t -> bool **)

  let rec mem i = function
  | Leaf -> false
  | Node (l, o, r) ->
    (match i with
     | XI ii -> mem ii r
     | XO ii -> mem ii l
     | XH -> (match o with
              | Some _ -> true
              | None -> false))

  (** val add : key -> 'a1 -> 'a1 t -> 'a1 t **)

  let rec add i v = function
  | Leaf ->
    (match i with
     | XI ii -> Node (Leaf, None, (add ii v Leaf))
     | XO ii -> Node ((add ii v Leaf), None, Leaf)
     | XH -> Node (Leaf, (Some v), Leaf))
  | Node (l, o, r) ->
    (match i with
     | XI ii -> Node (l, o, (add ii v r))
     | XO ii -> Node ((add ii v l), o, r)
     | XH -> Node (l, (Some v), r))

  (** val remove : key -> 'a1 t -> 'a1 t **)

  let rec remove i m =
    match i with
    | XI ii ->
      (match m with
       | Leaf -> Leaf
       | Node (l, o, r) ->
         (match l with
          | Leaf ->
            (match o with
             | Some _ -> Node (l, o, (remove ii r))
             | None ->
               (match remove ii r with
                | Leaf -> Leaf
                | Node (t0, o0, t1) -> Node (Leaf, None, (Node (t0, o0, t1)))))
          | Node (_, _, _) -> Node (l, o, (remove ii r))))
    | XO ii ->
      (match m with
       | Leaf -> Leaf
       | Node (l, o, r) ->
         (match o with
          | Some _ -> Node ((remove ii l), o, r)
          | None ->
            (match r with
             | Leaf ->
               (match remove ii l with
                | Leaf -> Leaf
                | Node (t0, o0, t1) -> Node ((Node (t0, o0, t1)), None, Leaf))
             | Node (_, _, _) -> Node ((remove ii l), o, r))))
    | XH ->
      (match m with
       | Leaf -> Leaf
       | Node (l, _, r) ->
         (match l with
          | Leaf ->
            (match r with
             | Leaf -> Leaf
             | Node (_, _, _) -> Node (l, None, r))
          | Node (_, _, _) -> Node (l, None, r)))

  (** val xelements : 'a1 t -> key -> (key * 'a1) list **)

  let rec xelements m i =
    match m with
    | Leaf -> []
    | Node (l, o, r) ->
      (match o with
       | Some x ->
         app (xelements l (append i (XO XH))) ((i,
           x) :: (xelements r (append i (XI XH))))
       | None ->
         app (xelements l (append i (XO XH))) (xelements r (append i (XI XH))))

  (** val elements : 'a1 t -> (key * 'a1) list **)

  let elements m =
    xelements m XH

  (** val cardinal : 'a1 t -> nat **)

  let rec cardinal = function
  | Leaf -> O
  | Node (l, o, r) ->
    (match o with
     | Some _ -> S (Coq__1.add (cardinal l) (cardinal r))
     | None -> Coq__1.add (cardinal l) (cardinal r))

  (** val xfind : key -> key -> 'a1 t -> 'a1 option **)

  let rec xfind i j m =
    match i with
    | XI ii ->
      (match j with
       | XI jj -> xfind ii jj m
       | XO _ -> None
       | XH -> find i m)
    | XO ii ->
      (match j with
       | XI _ -> None
       | XO jj -> xfind ii jj m
       | XH -> find i m)
    | XH -> (match j with
             | XH -> find i m
             | _ -> None)

  (** val xmapi : (key -> 'a1 -> 'a2) -> 'a1 t -> key -> 'a2 t **)

  let rec xmapi f m i =
    match m with
    | Leaf -> Leaf
    | Node (l, o, r) ->
      Node ((xmapi f l (append i (XO XH))), (option_map (f i) o),
        (xmapi f r (append i (XI XH))))

  (** val mapi : (key -> 'a1 -> 'a2) -> 'a1 t -> 'a2 t **)

  let mapi f m =
    xmapi f m XH

  (** val map : ('a1 -> 'a2) -> 'a1 t -> 'a2 t **)

  let map f m =
    mapi (fun _ -> f) m

  (** val xmap2_l :
      ('a1 option -> 'a2 option -> 'a3 option) -> 'a1 t -> 'a3 t **)

  let rec xmap2_l f = function
  | Leaf -> Leaf
  | Node (l, o, r) -> Node ((xmap2_l f l), (f o None), (xmap2_l f r))

  (** val xmap2_r :
      ('a1 option -> 'a2 option -> 'a3 option) -> 'a2 t -> 'a3 t **)

  let rec xmap2_r f = function
  | Leaf -> Leaf
  | Node (l, o, r) -> Node ((xmap2_r f l), (f None o), (xmap2_r f r))

  (** val _map2 :
      ('a1 option -> 'a2 option -> 'a3 option) -> 'a1 t -> 'a2 t -> 'a3 t **)

  let rec _map2 f m1 m2 =
    match m1 with
    | Leaf -> xmap2_r f m2
    | Node (l1, o1, r1) ->
      (match m2 with
       | Leaf -> xmap2_l f m1
       | Node (l2, o2, r2) ->
         Node ((_map2 f l1 l2), (f o1 o2), (_map2 f r1 r2)))

  (** val map2 :
      ('a1 option -> 'a2 option -> 'a3 option) -> 'a1 t -> 'a2 t -> 'a3 t **)

  let map2 f =
    _map2 (fun o1 o2 ->
      match o1 with
      | Some _ -> f o1 o2
      | None -> (match o2 with
                 | Some _ -> f o1 o2
                 | None -> None))

  (** val xfoldi :
      (key -> 'a1 -> 'a2 -> 'a2) -> 'a1 t -> 'a2 -> key -> 'a2 **)

  let rec xfoldi f m v i =
    match m with
    | Leaf -> v
    | Node (l, o, r) ->
      (match o with
       | Some x ->
         xfoldi f r (f i x (xfoldi f l v (append i (XO XH))))
           (append i (XI XH))
       | None ->
         xfoldi f r (xfoldi f l v (append i (XO XH))) (append i (XI XH)))

  (** val fold : (key -> 'a1 -> 'a2 -> 'a2) -> 'a1 t -> 'a2 -> 'a2 **)

  let fold f m i =
    xfoldi f m i XH

  (** val equal : ('a1 -> 'a1 -> bool) -> 'a1 t -> 'a1 t -> bool **)

  let rec equal cmp m1 m2 =
    match m1 with
    | Leaf -> is_empty m2
    | Node (l1, o1, r1) ->
      (match m2 with
       | Leaf -> is_empty m1
       | Node (l2, o2, r2) ->
         (&&)
           ((&&)
             (match o1 with
              | Some v1 ->
                (match o2 with
                 | Some v2 -> cmp v1 v2
                 | None -> false)
              | None -> (match o2 with
                         | Some _ -> false
                         | None -> true)) (equal cmp l1 l2)) (equal cmp r1 r2))
 end

module PM = PositiveMap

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

let tcol t0 x y =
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
  if (&&) t0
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

(** val pairs : n list -> (n * n) list **)

let rec pairs = function
| [] -> []
| x :: l' -> app (map (fun y -> (x, y)) l') (pairs l')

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

let hex_of b3 b4 b5 b6 =
  if b3
  then if b4
       then if b5 then if b6 then H15 else H14 else if b6 then H13 else H12
       else if b5 then if b6 then H11 else H10 else if b6 then H9 else H8
  else if b4
       then if b5 then if b6 then H7 else H6 else if b6 then H5 else H4
       else if b5 then if b6 then H3 else H2 else if b6 then H1 else H0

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
  let (b3, n1) = split1 n0 in
  let (b4, n2) = split1 n1 in
  let (b5, n3) = split1 n2 in
  let (b6, n4) = split1 n3 in ((hex_of b6 b5 b4 b3), n4)

(** val enc : lit -> lit16 **)

let enc p =
  let (d, n0) = low4 (Npos p) in
  let (c, n1) = low4 n0 in
  let (b, n2) = low4 n1 in
  let (a, _) = low4 n2 in { la = a; lb = b; lc = c; ld = d }

type s1 = bool node

type s2 = s1 node

type s3 = s2 node

type s4 = s3 node

(** val smem : s4 -> lit16 -> bool **)

let smem f l =
  let { la = a; lb = b; lc = c; ld = d } = l in
  get false (get E16 (get E16 (get E16 f a) b) c) d

(** val sadd : lit16 -> s4 -> s4 **)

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

(** val sc1 : s4 -> cl16 -> lit16 -> res16 **)

let rec sc1 f c l =
  match c with
  | [] -> Unit16 l
  | x :: c' -> if smem f x then sc1 f c' l else Stuck16

(** val sc0 : s4 -> cl16 -> res16 **)

let rec sc0 f = function
| [] -> Conf16
| x :: c' -> if smem f x then sc0 f c' else sc1 f c' x

(** val rup16 : d6 -> s4 -> id16 list -> bool **)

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

(** val tuples :
    bool -> n list -> n -> n -> n -> nat -> n list -> n list list **)

let rec tuples t0 v k lo hi n0 acc =
  match n0 with
  | O -> acc :: []
  | S n' ->
    let j = N.of_nat (length acc) in
    flat_map (fun v0 ->
      if forallb (fun pat ->
           let (i, u) = pat in
           (&&) (negb (N.eqb u v0))
             (N.eqb (tcol t0 u v0) (refcol lo hi k i j)))
           (combine (range k) acc)
      then tuples t0 v k lo hi n' (app acc (v0 :: []))
      else []) v

(** val supports : bool -> n list -> n -> n -> n -> n list list **)

let supports t0 v k lo hi =
  tuples t0 v k lo hi (N.to_nat k) []

(** val inserts : n -> n list -> n list list **)

let rec inserts x l = match l with
| [] -> (x :: []) :: []
| y :: l' -> (x :: l) :: (map (fun x0 -> y :: x0) (inserts x l'))

(** val perms : n list -> n list list **)

let rec perms = function
| [] -> [] :: []
| x :: l' -> flat_map (inserts x) (perms l')

(** val nthN : n list -> n -> n **)

let nthN p i =
  nth (N.to_nat i) p N0

type bcase = { bt2 : bool; bt3 : bool; bn : n; bS : n list; bw : n list }

(** val yo : n **)

let yo =
  Npos (XO (XI (XO XH)))

(** val xo : bcase -> n **)

let xo c =
  N.add (Npos (XO (XI (XO XH)))) c.bn

(** val bp : bcase -> n **)

let bp c =
  N.add (Npos (XI (XO (XO (XI XH))))) c.bn

(** val br : bcase -> n **)

let br c =
  N.add (Npos (XO (XI (XO (XI XH))))) c.bn

(** val bm : bcase -> n **)

let bm c =
  N.add (Npos (XI (XI (XO (XI XH))))) c.bn

(** val b0 : n list **)

let b0 =
  range (Npos (XI (XO XH)))

(** val b1 : n list **)

let b1 =
  map (N.add (Npos (XI (XO XH)))) (range (Npos (XI (XO XH))))

(** val b2 : bcase -> n list **)

let b2 c =
  map (N.add yo) c.bS

(** val ys : bcase -> n list **)

let ys c =
  map (N.add yo) (range c.bn)

(** val xs : bcase -> n list **)

let xs c =
  map (N.add (xo c)) (range (Npos (XO (XO (XO (XO XH))))))

(** val bcross : bcase -> (n * n) list **)

let bcross c =
  app (list_prod b0 b1) (app (list_prod b0 (b2 c)) (list_prod b1 (b2 c)))

(** val bfacts : bcase -> fact list **)

let bfacts c =
  app
    (map (fun pat ->
      let (i, j) = pat in
      { fu = i; fv = j; fc =
      (refcol (Npos XH) (Npos (XO XH)) (Npos (XI (XO XH))) i j); fb = true })
      (pairs (range (Npos (XI (XO XH))))))
    (app
      (map (fun pat ->
        let (i, j) = pat in
        { fu = (N.add (Npos (XI (XO XH))) i); fv =
        (N.add (Npos (XI (XO XH))) j); fc =
        (refcol N0 (Npos (XO XH)) (Npos (XI (XO XH))) i j); fb = true })
        (pairs (range (Npos (XI (XO XH))))))
      (app
        (map (fun pat ->
          let (x, y) = pat in
          { fu = (N.add yo x); fv = (N.add yo y); fc =
          (pal (Npos (XO XH)) (tcol c.bt2 x y)); fb = true })
          (pairs (range c.bn)))
        (app
          (map (fun pat ->
            let (x, y) = pat in
            { fu = (N.add (xo c) x); fv = (N.add (xo c) y); fc =
            (pal (Npos (XI XH)) (tcol c.bt3 x y)); fb = true })
            (pairs (range (Npos (XO (XO (XO (XO XH))))))))
          (app
            (map (fun pat ->
              let (y, k) = pat in
              let (u, v) = y in { fu = u; fv = v; fc = k; fb = true })
              (combine (bcross c) c.bw))
            (app
              (map (fun v -> { fu = v; fv = (bp c); fc = (Npos (XI XH)); fb =
                (memN v (app b0 (app b1 (b2 c)))) }) (app b0 (app b1 (ys c))))
              (app
                (map (fun v -> { fu = v; fv = (br c); fc = N0; fb = true })
                  b0)
                (app
                  (map (fun v -> { fu = v; fv = (br c); fc = (Npos XH); fb =
                    true }) b1)
                  (app
                    (map (fun v -> { fu = v; fv = (br c); fc = (Npos (XO
                      XH)); fb = true }) (ys c))
                    (map (fun v -> { fu = v; fv = (br c); fc = (Npos (XI
                      XH)); fb = true }) (xs c))))))))))

(** val ekey : n -> n -> positive **)

let ekey u v =
  if N.ltb u v then var u v N0 else var v u N0

(** val kmap : fact list -> n PM.t **)

let kmap fs =
  fold_left (fun m f -> if f.fb then PM.add (ekey f.fu f.fv) f.fc m else m)
    fs PM.empty

(** val known : n PM.t -> n -> n -> n option **)

let known m u v =
  if N.eqb u v then None else PM.find (ekey u v) m

(** val kis : n PM.t -> n -> n -> n -> bool **)

let kis m u v c =
  match known m u v with
  | Some k -> N.eqb k c
  | None -> false

(** val avar : n -> positive **)

let avar i =
  N.succ_pos
    (N.add (Npos (XO (XO (XO (XI (XO (XI (XO (XI (XI (XI (XO (XI
      XH))))))))))))) i)

(** val selv : n -> n -> positive **)

let selv g i =
  avar (N.add (N.mul (Npos (XO (XO (XO (XI (XI (XI XH))))))) g) i)

(** val role : n -> n -> n -> positive **)

let role b w j =
  avar
    (N.add (Npos (XO (XO (XO (XI (XO (XO (XO (XI (XO (XI (XI XH))))))))))))
      (N.add (N.mul (Npos (XO (XO (XI (XI (XO (XI (XO (XO XH))))))))) b)
        (N.add (N.mul (Npos (XI (XI (XO XH)))) w) j)))

(** val tabv : n -> n -> positive **)

let tabv b k =
  avar
    (N.add (Npos (XO (XO (XO (XI (XO (XO (XO (XI (XO (XI (XI XH))))))))))))
      (N.add (N.mul (Npos (XO (XO (XI (XI (XO (XI (XO (XO XH))))))))) b)
        (N.add (Npos (XO (XI (XI (XI (XI (XO (XO (XO XH))))))))) k)))

(** val slots : n list **)

let slots =
  range (Npos (XI (XI (XO XH))))

type table = (bool * n list) * n list

(** val tables : table list **)

let tables =
  ((false, (N0 :: ((Npos XH) :: ((Npos (XI (XI (XO XH)))) :: ((Npos (XI
    XH)) :: ((Npos (XO (XO (XI XH)))) :: [])))))), ((Npos (XO XH)) :: ((Npos
    (XO (XO XH))) :: ((Npos (XI (XO XH))) :: ((Npos (XO (XI XH))) :: ((Npos
    (XI (XI XH))) :: ((Npos (XO (XO (XO XH)))) :: ((Npos (XI (XO (XO
    XH)))) :: ((Npos (XO (XI (XO XH)))) :: ((Npos (XI (XO (XI
    XH)))) :: ((Npos (XO (XI (XI XH)))) :: ((Npos (XI (XI (XI
    XH)))) :: [])))))))))))) :: (((true, (N0 :: ((Npos XH) :: ((Npos (XI (XI
    (XO XH)))) :: ((Npos (XI XH)) :: ((Npos (XI (XI (XI XH)))) :: [])))))),
    ((Npos (XO XH)) :: ((Npos (XO (XO XH))) :: ((Npos (XO (XI XH))) :: ((Npos
    (XI (XO XH))) :: ((Npos (XI (XI XH))) :: ((Npos (XO (XO (XO
    XH)))) :: ((Npos (XI (XO (XO XH)))) :: ((Npos (XO (XI (XO
    XH)))) :: ((Npos (XI (XO (XI XH)))) :: ((Npos (XO (XI (XI
    XH)))) :: ((Npos (XO (XO (XI XH)))) :: [])))))))))))) :: (((true,
    (N0 :: ((Npos XH) :: ((Npos (XI (XO (XI XH)))) :: ((Npos (XO
    XH)) :: ((Npos (XO (XI (XO XH)))) :: [])))))), ((Npos (XI XH)) :: ((Npos
    (XO (XI XH))) :: ((Npos (XO (XO XH))) :: ((Npos (XI (XO XH))) :: ((Npos
    (XI (XI XH))) :: ((Npos (XO (XO (XI XH)))) :: ((Npos (XO (XI (XI
    XH)))) :: ((Npos (XI (XI (XI XH)))) :: ((Npos (XI (XI (XO
    XH)))) :: ((Npos (XI (XO (XO XH)))) :: ((Npos (XO (XO (XO
    XH)))) :: [])))))))))))) :: (((true, (N0 :: ((Npos (XO (XI (XO
    XH)))) :: ((Npos (XO XH)) :: ((Npos (XI (XO (XI XH)))) :: ((Npos
    XH) :: [])))))), ((Npos (XI (XI XH))) :: ((Npos (XO (XI (XI
    XH)))) :: ((Npos (XO (XO XH))) :: ((Npos (XI (XO (XO XH)))) :: ((Npos (XI
    XH)) :: ((Npos (XO (XO (XI XH)))) :: ((Npos (XO (XI XH))) :: ((Npos (XO
    (XO (XO XH)))) :: ((Npos (XI (XI (XO XH)))) :: ((Npos (XI (XO
    XH))) :: ((Npos (XI (XI (XI XH)))) :: [])))))))))))) :: (((true,
    (N0 :: ((Npos (XO (XO (XI XH)))) :: ((Npos (XI XH)) :: ((Npos (XO
    XH)) :: ((Npos (XO (XO (XO XH)))) :: [])))))), ((Npos (XI (XO (XI
    XH)))) :: ((Npos (XI (XO (XO XH)))) :: ((Npos (XI (XO XH))) :: ((Npos (XO
    (XO XH))) :: ((Npos (XI (XI (XO XH)))) :: ((Npos XH) :: ((Npos (XO (XI
    (XI XH)))) :: ((Npos (XI (XI (XI XH)))) :: ((Npos (XI (XI XH))) :: ((Npos
    (XO (XI XH))) :: ((Npos (XO (XI (XO XH)))) :: [])))))))))))) :: (((true,
    (N0 :: ((Npos (XO (XO (XI XH)))) :: ((Npos (XI (XO (XI XH)))) :: ((Npos
    (XI (XI XH))) :: ((Npos (XI (XI (XI XH)))) :: [])))))), ((Npos (XO (XO
    (XO XH)))) :: ((Npos (XI (XO XH))) :: ((Npos (XI (XO (XO XH)))) :: ((Npos
    (XO (XI (XI XH)))) :: ((Npos XH) :: ((Npos (XO (XI (XO XH)))) :: ((Npos
    (XO (XI XH))) :: ((Npos (XO XH)) :: ((Npos (XI XH)) :: ((Npos (XO (XO
    XH))) :: ((Npos (XI (XI (XO XH)))) :: [])))))))))))) :: [])))))

(** val tty : table -> bool **)

let tty t0 =
  fst (fst t0)

(** val tanc : table -> n list **)

let tanc t0 =
  snd (fst t0)

(** val trest : table -> n list **)

let trest =
  snd

(** val numbered : 'a1 list -> (n * 'a1) list **)

let numbered l =
  combine (range (N.of_nat (length l))) l

(** val gpairs : 'a1 list -> ('a1 * 'a1) list **)

let rec gpairs = function
| [] -> []
| x :: l' -> app (map (fun y -> (x, y)) l') (gpairs l')

(** val eqlb : n list -> n list -> bool **)

let eqlb a b =
  if list_eq_dec N.eq_dec a b then true else false

(** val same_all : n list -> bool **)

let same_all = function
| [] -> false
| x :: l' -> forallb (N.eqb x) l'

(** val samel_all : n list list -> bool **)

let samel_all = function
| [] -> false
| x :: l' -> forallb (eqlb x) l'

(** val acol : n -> table -> n -> n -> n **)

let acol o t0 i j =
  pal o (tcol (tty t0) (nthN (tanc t0) i) (nthN (trest t0) j))

(** val scol : n -> table -> n -> n -> n **)

let scol o t0 j j' =
  pal o (tcol (tty t0) (nthN (trest t0) j) (nthN (trest t0) j'))

(** val mslots : n -> table -> n -> n -> n list **)

let mslots o t0 j k =
  filter (fun j' -> (&&) (negb (N.eqb j' j)) (N.eqb (scol o t0 j j') k)) slots

(** val amo2 : positive list -> clause list **)

let amo2 l =
  map (fun pat -> let (x, y) = pat in (XI x) :: ((XI y) :: [])) (gpairs l)

(** val anchor_part : n -> n -> n -> n -> n -> n -> clause list **)

let anchor_part b w i o v a =
  flat_map (fun j ->
    let cs = map (fun t0 -> acol o t0 a j) tables in
    if same_all cs
    then ((XI (role b i j)) :: ((pos_lit v w (hd N0 cs)) :: [])) :: []
    else app
           (map (fun k -> (XI (role b i j)) :: ((neg_lit v w k) :: []))
             (filter (fun k -> negb (memN k cs)) colours))
           (map (fun pat ->
             let (k, q) = pat in
             (XI (tabv b k)) :: ((XI (role b i j)) :: ((pos_lit v w q) :: [])))
             (numbered cs))) slots

(** val pair_part :
    n -> n -> n -> lit -> (n * n list list) list -> clause list **)

let pair_part b i i' na mS =
  flat_map (fun pat ->
    let (j, ls) = pat in
    if samel_all ls
    then ((XI
           (role b i j)) :: (na :: (map (fun j' -> XO (role b i' j'))
                                     (hd [] ls)))) :: []
    else map (fun pat0 ->
           let (k, l) = pat0 in
           (XI (tabv b k)) :: ((XI
           (role b i j)) :: (na :: (map (fun j' -> XO (role b i' j')) l))))
           (numbered ls)) mS

(** val emb_clauses :
    n PM.t -> n -> n -> n -> n list -> n list -> clause list **)

let emb_clauses m b u o a w =
  let nW = numbered w in
  let tV = map (tabv b) (range (Npos (XO (XI XH)))) in
  let mS =
    map (fun q ->
      map (fun j -> (j, (map (fun t0 -> mslots o t0 j q) tables))) slots)
      colours
  in
  app ((map (fun x -> XO x) tV) :: (amo2 tV))
    (app
      (flat_map (fun pat ->
        let (i, w0) = pat in
        ((neg_lit u w0 o) :: (map (fun j -> XO (role b i j)) slots)) :: 
        (app
          (map (fun j -> (XI (role b i j)) :: ((pos_lit u w0 o) :: [])) slots)
          (amo2 (map (role b i) slots)))) nW)
      (app
        (flat_map (fun pat ->
          let (i, i') = pat in
          map (fun j -> (XI (role b i j)) :: ((XI (role b i' j)) :: [])) slots)
          (gpairs (range (N.of_nat (length w)))))
        (app
          (flat_map (fun pat ->
            let (i, w0) = pat in
            flat_map (fun pat0 ->
              let (a0, v) = pat0 in anchor_part b w0 i o v a0) (numbered a))
            nW)
          (flat_map (fun pat ->
            let (y, y0) = pat in
            let (i, w0) = y in
            let (i', w') = y0 in
            (match known m w0 w' with
             | Some q ->
               if N.eqb q o
               then []
               else pair_part b i i' (neg_lit u w' o) (nth (N.to_nat q) mS [])
             | None -> [])) (gpairs nW)))))

(** val pent : n PM.t -> n -> n list -> bool **)

let pent m o a =
  forallb (fun pat ->
    let (i, j) = pat in
    kis m (nthN a i) (nthN a j)
      (pal o (refcol N0 (Npos XH) (Npos (XI (XO XH))) i j)))
    (pairs (range (Npos (XI (XO XH)))))

(** val nodupb : n list -> bool **)

let rec nodupb = function
| [] -> true
| x :: l' -> (&&) (negb (memN x l')) (nodupb l')

(** val block_ok : n PM.t -> n -> n -> n -> n list -> n list -> bool **)

let block_ok m n0 u o a w =
  (&&)
    ((&&)
      ((&&)
        ((&&)
          ((&&) (N.eqb (N.of_nat (length a)) (Npos (XI (XO XH))))
            (N.leb (N.of_nat (length w)) (Npos (XO (XI (XO (XI XH)))))))
          (forallb (fun a0 -> kis m u a0 o) a)) (pent m o a))
      (nodupb (u :: (app a w))))
    (forallb (fun v -> N.ltb v n0) (u :: (app a w)))

(** val emb_block :
    n PM.t -> n -> n -> (((n * n) * n list) * n list) -> clause list **)

let emb_block m n0 b = function
| (p, cand) ->
  let (p0, own) = p in
  let (u, o) = p0 in
  (match find (pent m o) (perms (filter (fun w -> kis m u w o) own)) with
   | Some a ->
     let w =
       filter (fun w ->
         (&&) (negb (N.eqb w u))
           (match known m u w with
            | Some k0 -> N.eqb k0 o
            | None -> true)) cand
     in
     if block_ok m n0 u o a w then emb_clauses m b u o a w else []
   | None -> [])

(** val mask0 : n list -> n **)

let mask0 s =
  fold_right (fun x a -> N.coq_lor (N.shiftl (Npos XH) x) a) N0 s

(** val fam : bool -> n -> n list **)

let fam t0 n0 =
  nodup N.eq_dec
    (app
      (map mask0 (supports t0 (range n0) (Npos (XI (XO XH))) N0 (Npos XH)))
      (map mask0 (supports t0 (range n0) (Npos (XO (XO XH))) N0 (Npos XH))))

(** val guard_clauses : n -> n -> n -> n list -> n list -> clause list **)

let guard_clauses g u k w fM =
  (map (fun i -> XO (selv g i)) (range (N.of_nat (length fM)))) :: (flat_map
                                                                    (fun pat ->
                                                                    let (
                                                                    i, s) =
                                                                    pat
                                                                    in
                                                                    map
                                                                    (fun pat0 ->
                                                                    let (
                                                                    x, w0) =
                                                                    pat0
                                                                    in
                                                                    (XI
                                                                    (selv g i)) :: ((
                                                                    if 
                                                                    N.testbit
                                                                    s x
                                                                    then 
                                                                    pos_lit u
                                                                    w0 k
                                                                    else 
                                                                    neg_lit u
                                                                    w0 k) :: []))
                                                                    (numbered
                                                                    w))
                                                                    (numbered
                                                                    fM))

(** val amo_edges : n -> clause list **)

let amo_edges m =
  flat_map (fun v ->
    flat_map (fun u -> amo2 (map (var u v) colours)) (range v)) (range m)

(** val centres : bcase -> (((n * n) * n list) * n list) list **)

let centres c =
  let s = app b0 (app b1 (b2 c)) in
  app
    (map (fun u -> (((u, (Npos (XO XH))), (xs c)), (app (ys c) (app b0 b1))))
      (xs c))
    (app (map (fun u -> (((u, (Npos (XI XH))), (ys c)), (xs c))) (ys c))
      (map (fun u -> (((u, (Npos (XO XH))), ((br c) :: s)),
        (app (xs c) (filter (fun y -> negb (memN y (b2 c))) (ys c))))) s))

(** val bguards : bcase -> clause list **)

let bguards c =
  let fY = fam c.bt2 c.bn in
  let fX = fam c.bt3 (Npos (XO (XO (XO (XO XH))))) in
  flat_map (fun pat ->
    let (g, y) = pat in
    let (y0, fM) = y in
    let (y1, w) = y0 in let (u, k) = y1 in guard_clauses g u k w fM)
    (numbered
      (app
        (map (fun u -> (((u, (Npos (XI XH))), (ys c)), fY))
          (map (N.add (xo c)) (range (Npos (XI (XI (XI XH)))))))
        (map (fun u -> (((u, (Npos (XO XH))), (xs c)), fX)) (ys c))))

(** val bformula : bcase -> clause list **)

let bformula c =
  let fs = bfacts c in
  let m = kmap fs in
  formula (bm c) fs
    (app (amo_edges (bm c))
      (app (bguards c)
        (flat_map (fun pat -> let (b, k) = pat in emb_block m (bm c) b k)
          (numbered (centres c)))))
