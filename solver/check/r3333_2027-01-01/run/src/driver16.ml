(* Unproved shell around the extracted checker of Fast.v. The loop is Fast.pieces16 on the pieces it reads. *)
open Fast_core
let rec pos_of_int n = if n = 1 then XH else if n land 1 = 0 then XO (pos_of_int (n lsr 1)) else XI (pos_of_int (n lsr 1))
let rec int_of_pos = function XH -> 1 | XO p -> 2 * int_of_pos p | XI p -> 2 * int_of_pos p + 1
let n_of_int n = if n = 0 then N0 else Npos (pos_of_int n)
let int_of_lit = function XO p -> int_of_pos p | XI p -> - (int_of_pos p) | XH -> failwith "lit"
let nlist s = List.map (fun x -> n_of_int (int_of_string x)) (String.split_on_char ',' s)
let case_of_line l = match String.split_on_char ' ' l with
  | _ :: t1 :: t2 :: n1 :: n2 :: sh :: s1 :: s2 :: w :: _ ->
    { ct1 = t1 = "T"; ct2 = t2 = "T"; cn1 = n_of_int (int_of_string n1); cn2 = n_of_int (int_of_string n2);
      ck = n_of_int (Char.code sh.[0] - 48); cS1 = nlist s1; cS2 = nlist s2;
      cw = List.init (String.length w) (fun i -> n_of_int (Char.code w.[i] - 48)) }
  | _ -> failwith "case line"
let find_case file id = let ic = open_in file in
  let rec go () = let l = input_line ic in if int_of_string (List.hd (String.split_on_char ' ' l)) = id then l else go () in
  let l = go () in close_in ic; case_of_line l
let tier_of s = if s = "core" then Core else Scanf.sscanf s "%d,%d,%d" (fun a b e -> Big (n_of_int a, n_of_int b, n_of_int e))
let hx = [|H0;H1;H2;H3;H4;H5;H6;H7;H8;H9;H10;H11;H12;H13;H14;H15|]
let h n k = Array.unsafe_get hx ((n lsr k) land 15)
let mk code = { la = h code 12; lb = h code 8; lc = h code 4; ld = h code 0 }
let table = Array.init 65536 mk
let lit l = table.(if l > 0 then 2*l else -2*l+1)
let ident n = if n lsr 24 <> 0 then failwith "id too large" else { i1 = h n 20; i2 = h n 16; i3 = h n 12; i4 = h n 8; i5 = h n 4; i6 = h n 0 }
(* binary proof: 32-bit little-endian words; an added clause is  id nl l1..  nh h1.. , a deletion is  0 n id1.. *)
let read_pieces ic f =
  let cap = 1 lsl 22 in let buf = Bytes.create cap and len = ref 0 and i = ref 0 in
  let refill () = let r = !len - !i in Bytes.blit buf !i buf 0 r; i := 0; len := r;
    let rec go () = if !len < cap then (let k = input ic buf !len (cap - !len) in if k > 0 then (len := !len + k; go ())) in go () in
  let word () = if !len - !i < 4 then refill (); if !len - !i < 4 then failwith "short proof"; let x = Int32.to_int (Bytes.get_int32_le buf !i) in i := !i + 4; x in
  let eof () = if !len - !i < 4 then refill (); !len = !i in
  let rec take g n acc = if n = 0 then List.rev acc else let x = g (word ()) in take g (n-1) (x :: acc) in
  let rec piece k acc = if k = 0 || eof () then List.rev acc else
      let id = word () in let n = word () in
      if id = 0 then (let d = take ident n [] in piece (k-1) (Del16 d :: acc))
      else let c = take lit n [] in let m = word () in let hs = take ident m [] in piece (k-1) (Add16 (ident id, c, hs) :: acc) in
  let rec loop () = match piece 300 [] with [] -> false | p -> (match f p with `Done -> true | `Bad -> false | `More -> loop ()) in loop ()
let () = match Array.to_list Sys.argv with
  | [_; "gen"; file; id; t] ->
    let f = formula_of (find_case file (int_of_string id)) (tier_of t) in
    let b = Buffer.create 4000000 in let mv = ref 0 and n = ref 0 in
    List.iter (fun c -> incr n; List.iter (fun l -> let x = int_of_lit l in mv := max !mv (abs x); Buffer.add_string b (string_of_int x); Buffer.add_char b ' ') c; Buffer.add_string b "0\n") f;
    Printf.printf "p cnf %d %d\n" !mv !n; print_string (Buffer.contents b)
  | [_; "check"; file; id; t; proof] ->
    let f = formula_of (find_case file (int_of_string id)) (tier_of t) in
    (match load16 E16 (List.init (List.length f) (fun i -> ident (i+1))) f with
     | None -> print_endline "s NOT VERIFIED (formula)"; exit 1
     | Some d -> let db = ref d in
       let ok = read_pieces (open_in_bin proof) (fun p -> match run16 !db p with Done16 -> `Done | Bad16 -> `Bad | More16 d -> db := d; `More) in
       print_endline (if ok then "s VERIFIED" else "s NOT VERIFIED"); exit (if ok then 0 else 1))
  | _ -> prerr_endline "usage"; exit 2
