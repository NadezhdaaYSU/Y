(* driver_launch.ml with one change: a change the check refuses is not run,
   since only "accepted but wrong" matters (mutants_other_tiles.py).  This
   makes every one-step change of the mid and large tiles cheap to judge. *)

(* Tries proofs/PtxBlockSym.v's [check] on kernels it should accept and on
   kernels it should not (launch_checks.py builds and runs this).

   [check] and the semantics are EXTRACTED from the proofs.  The theorem
   [PtxBlockLaunch.a_checked_kernel_gives_the_product] says a kernel [check]
   accepts gives the product on every launch.  This file asks the same question
   another way: it runs the kernel on some launches and compares C with a plain
   matrix product written here.  "Accepted, but wrong" must never happen; if it
   did, the theorem's words or the extraction would not mean what they seem to.

     driver_launch shapes NAME       is the emitted kernel NAME accepted?
     driver_launch changes NAME I N  every one-step change number I, I + N, ...
                                     of NAME: accepted or not, right or not
     driver_launch wrong NAME        NAME said to have another shape

   One line per answer: name, change, accepted/refused, right/why not. *)

open Ptxlaunch
module B = Big_int_Z

let bi = B.big_int_of_int
let int = B.int_of_big_int

(* ---- The shape, as launch_checks.py names it: M N K, the tile, threads,
        tile rows visited together, stages ---- *)

let ceil_div a b = (a + b - 1) / b
let shape (m, n, k, cm, cn, ck, th, g, st) =
  { sM = bi m; sN = bi n; sK = bi k; sCM = bi cm; sCN = bi cn; sCK = bi ck;
    sTM = bi (ceil_div m cm); sTN = bi (ceil_div n cn); sKT = bi (ceil_div k ck);
    sG = bi g; sTh = th; sSm = bi (st * (cm + cn) * ck); sSt = st }

let starts_with p s = String.length s >= String.length p && String.sub s 0 (String.length p) = p
let label p k = List.find_map (function Label l when starts_with p l -> Some l | _ -> None) k.k_body
let line_of p k = match label p k with None -> 0 | Some l -> (match label_at l k.k_body 0 with Some i -> i | None -> 0)
let accepts k s = check k s 200 3000 (line_of "$I8S_TILE_" k) (line_of "$I8S_K_" k)

(* ---- One launch, inside the contract, and what is wrong with it ---- *)

let base i = B.mult_big_int (bi (i + 1)) (B.power_int_positive_int 2 32)

(* C has 16 bytes on each side that must stay as they are.  A and B end where
   their buffers end.  Shared memory starts at 384. *)
let margin = 16

let run k s (gx, gy, gz) seed =
  let m, n, kk = (int s.sM, int s.sN, int s.sK) in
  let g = Random.State.make [| 20261223; seed |] in
  let bytes len = Bytes.init len (fun _ -> Char.chr (Random.State.int g 256)) in
  let a = bytes (m * kk) and b = bytes (n * kk) and c = bytes ((4 * m * n) + (2 * margin)) in
  let bufs = [| a; b; c |] in
  let mem x =
    if B.sign_big_int x < 0 then None
    else
      let i = int (B.shift_right_big_int x 32) - 1 and off = int (B.extract_big_int x 0 32) in
      if i < 0 || i > 2 then None else if off < Bytes.length bufs.(i) then Some (bi (Char.code (Bytes.get bufs.(i) off))) else None
  in
  let l =
    { l_grid = ((bi gx, bi gy), bi gz); l_block = ((bi s.sTh, bi 1), bi 1); l_shared_at = bi 384; l_shared_bytes = s.sSm;
      l_args = [ base 0; base 1; B.add_big_int (base 2) (bi margin) ]; l_mem = mem }
  in
  match run_launch 400 20000 k l with
  | Bad why -> Some why
  | Ok mach ->
      let after off = match final_byte l mach.gmem (B.add_big_int (base 2) (bi off)) with Some v -> int v | None -> -1 in
      let was off = Char.code (Bytes.get c off) in
      let wrong = ref None in
      for off = 0 to margin - 1 do
        if after off <> was off || after (Bytes.length c - 1 - off) <> was (Bytes.length c - 1 - off) then wrong := Some "a byte beside C changed"
      done;
      for r = 0 to m - 1 do
        for q = 0 to n - 1 do
          let at = margin + (4 * ((r * n) + q)) in
          let word f = f at lor (f (at + 1) lsl 8) lor (f (at + 2) lsl 16) lor (f (at + 3) lsl 24) in
          let sum = ref (if gz = 1 then 0 else word was) in
          for x = 0 to kk - 1 do sum := !sum + (Bytes.get_int8 a ((r * kk) + x) * Bytes.get_int8 b ((q * kk) + x)) done;
          if word after <> !sum land 0xffffffff then wrong := Some "not the product"
        done
      done;
      !wrong

(* One block; K split over two, and over more blocks than there are K tiles;
   a block for each tile, then a grid with y used and blocks to spare. *)
let grids s =
  let tiles = int s.sTM * int s.sTN and kt = int s.sKT in
  List.sort_uniq compare ([ (1, 1, 1); (1, 1, 2); (1, 1, kt + 1) ] @ if tiles > 1 then [ (tiles, 1, 1); (2, 2, 2) ] else [ (2, 1, 1) ])
  |> List.sort (fun (a, b, c) (d, e, f) -> compare (a * b * c) (d * e * f))

let judge k s =
  let rec go i = function
    | [] -> "right"
    | ((x, y, z) as grid) :: rest -> (
        match run k s grid i with Some why -> Printf.sprintf "wrong on %dx%dx%d: %s" x y z why | None -> go (i + 1) rest)
  in
  go 1 (grids s)

(* ---- Every one-step change ---- *)

let reg n = if n = 0 then 1 else n - 1
let up z d = B.add_big_int z (bi d)

let other_bin = function
  | Add -> [ Sub ] | Sub -> [ Add ] | MulLo -> [ MulHi; Add ] | MulHi -> [ MulLo ] | Div -> [ Rem ] | Rem -> [ Div ]
  | Min -> [ Add ] | And -> [ Xor ] | Xor -> [ And; Add ] | Shl -> [ Shr ] | Shr -> [ Shl ]
let other_cmp = function
  | CEq -> [ CNe ] | CNe -> [ CEq ] | CLt -> [ CLe; CGe ] | CLe -> [ CLt; CGt ] | CGt -> [ CGe; CLe ] | CGe -> [ CGt; CLt ]
let other_sreg = function
  | TidX -> [ CtaidX ] | NtidX -> [ NtidY ] | NtidY -> [ NtidX ] | NtidZ -> [ NtidX ]
  | CtaidX -> [ CtaidY ] | CtaidY -> [ CtaidX ] | CtaidZ -> [ CtaidX ]
  | NctaidX -> [ NctaidY ] | NctaidY -> [ NctaidX ] | NctaidZ -> [ NctaidX ]

let src = function R n -> [ ("a register", R (reg n)) ] | I z -> [ ("an immediate + 1", I (up z 1)) ]
let quad (((a, b), c), d) =
  [ ("the 1st of four", (((reg a, b), c), d)); ("the 2nd of four", (((a, reg b), c), d)); ("the 3rd of four", (((a, b), reg c), d));
    ("the 4th of four", (((a, b), c), reg d)); ("two of four swapped", (((b, a), c), d)) ]

(* Each part of an instruction, changed alone. *)
let parts o =
  let r what n f = [ (what, f (reg n)) ] and s what x f = List.map (fun (w, y) -> (what ^ ": " ^ w, f y)) (src x) in
  let q what x f = List.map (fun (w, y) -> (what ^ ": " ^ w, f y)) (quad x) in
  match o with
  | LdParam (d, p) -> r "result" d (fun d -> LdParam (d, p)) @ [ ("another parameter", LdParam (d, if p = "A_0" then "B_1" else "A_0")) ]
  | CvtaGlobal (d, a) -> r "result" d (fun d -> CvtaGlobal (d, a)) @ r "source" a (fun a -> CvtaGlobal (d, a))
  | MovSreg (d, x) -> r "result" d (fun d -> MovSreg (d, x)) @ List.map (fun y -> ("another special register", MovSreg (d, y))) (other_sreg x)
  | MovSym (d, x) -> r "result" d (fun d -> MovSym (d, x)) @ [ ("the symbol is 0", MovB (d, bi 0)) ]
  | Mov (d, a) -> r "result" d (fun d -> Mov (d, a)) @ s "source" a (fun a -> Mov (d, a))
  | MovB (d, z) -> r "result" d (fun d -> MovB (d, z)) @ [ ("constant + 1", MovB (d, up z 1)) ]
  | Bin (b, d, x, y) ->
      r "result" d (fun d -> Bin (b, d, x, y)) @ s "1st source" x (fun x -> Bin (b, d, x, y)) @ s "2nd source" y (fun y -> Bin (b, d, x, y))
      @ List.map (fun b -> ("another operation", Bin (b, d, x, y))) (other_bin b) @ [ ("sources swapped", Bin (b, d, y, x)) ]
  | MadLo (d, x, y, z) ->
      r "result" d (fun d -> MadLo (d, x, y, z)) @ s "1st source" x (fun x -> MadLo (d, x, y, z)) @ s "2nd source" y (fun y -> MadLo (d, x, y, z))
      @ s "3rd source" z (fun z -> MadLo (d, x, y, z)) @ [ ("2nd and 3rd swapped", MadLo (d, x, z, y)) ]
  | Selp (d, x, y, p) ->
      r "result" d (fun d -> Selp (d, x, y, p)) @ s "1st source" x (fun x -> Selp (d, x, y, p)) @ s "2nd source" y (fun y -> Selp (d, x, y, p))
      @ r "predicate" p (fun p -> Selp (d, x, y, p)) @ [ ("sources swapped", Selp (d, y, x, p)) ]
  | MulWide (d, x, y) -> r "result" d (fun d -> MulWide (d, x, y)) @ s "1st source" x (fun x -> MulWide (d, x, y)) @ s "2nd source" y (fun y -> MulWide (d, x, y))
  | CvtU64 (d, a) -> r "result" d (fun d -> CvtU64 (d, a)) @ r "source" a (fun a -> CvtU64 (d, a))
  | AddS64 (d, a, b) -> r "result" d (fun d -> AddS64 (d, a, b)) @ r "1st source" a (fun a -> AddS64 (d, a, b)) @ r "2nd source" b (fun b -> AddS64 (d, a, b))
  | Setp (c, p, x, y) ->
      r "result" p (fun p -> Setp (c, p, x, y)) @ s "1st source" x (fun x -> Setp (c, p, x, y)) @ s "2nd source" y (fun y -> Setp (c, p, x, y))
      @ List.map (fun c -> ("another comparison", Setp (c, p, x, y))) (other_cmp c)
  | Setp64 (c, p, a, z) ->
      r "result" p (fun p -> Setp64 (c, p, a, z)) @ r "source" a (fun a -> Setp64 (c, p, a, z)) @ [ ("constant + 1", Setp64 (c, p, a, up z 1)) ]
      @ List.map (fun c -> ("another comparison", Setp64 (c, p, a, z))) (other_cmp c)
  | AndPred (d, a, b) -> r "result" d (fun d -> AndPred (d, a, b)) @ r "1st source" a (fun a -> AndPred (d, a, b)) @ r "2nd source" b (fun b -> AndPred (d, a, b))
  | Trap -> [ ("ret for trap", Ret) ]
  | Ret -> [ ("trap for ret", Trap) ]
  | CpAsync (a, o, ga, go, n) ->
      r "shared address" a (fun a -> CpAsync (a, o, ga, go, n)) @ [ ("shared offset + 16", CpAsync (a, up o 16, ga, go, n)) ]
      @ r "global address" ga (fun ga -> CpAsync (a, o, ga, go, n)) @ [ ("global offset + 16", CpAsync (a, o, ga, up go 16, n)) ]
      @ r "size" n (fun n -> CpAsync (a, o, ga, go, n))
  | CpWaitGroup n -> [ ("one group more", CpWaitGroup (n + 1)); ("one group fewer", CpWaitGroup (max 0 (n - 1))); ("every group", CpWaitAll) ]
  | CpWaitAll -> [ ("all but one group", CpWaitGroup 1); ("wait_group 0", CpWaitGroup 0) ]
  | CpCommit -> [ ("wait_all for commit", CpWaitAll) ]
  | BarSync -> [ ("wait_all for a barrier", CpWaitAll) ]
  | LdMatrix (d, a, o) ->
      q "result" d (fun d -> LdMatrix (d, a, o)) @ r "address" a (fun a -> LdMatrix (d, a, o)) @ [ ("offset + 16", LdMatrix (d, a, up o 16)) ]
  | Mma (d, a, (b1, b2), c) ->
      q "result" d (fun d -> Mma (d, a, (b1, b2), c)) @ q "A" a (fun a -> Mma (d, a, (b1, b2), c)) @ q "sum" c (fun c -> Mma (d, a, (b1, b2), c))
      @ [ ("B: the 1st of two", Mma (d, a, (reg b1, b2), c)); ("B: swapped", Mma (d, a, (b2, b1), c)) ]
  | StV2 (a, o, v, w) ->
      r "address" a (fun a -> StV2 (a, o, v, w)) @ [ ("offset + 8", StV2 (a, up o 8, v, w)) ] @ r "1st word" v (fun v -> StV2 (a, o, v, w))
      @ r "2nd word" w (fun w -> StV2 (a, o, v, w)) @ [ ("words swapped", StV2 (a, o, w, v)); ("an add of one word", RedAdd (a, o, v)) ]
  | RedAdd (a, o, v) -> r "address" a (fun a -> RedAdd (a, o, v)) @ [ ("offset + 4", RedAdd (a, up o 4, v)) ] @ r "word" v (fun v -> RedAdd (a, o, v))
  | Bra _ | LdGlobalU32 _ | StGlobalU64 _ -> []

let guards = function
  | Always -> [ ("only if %p1", GIf 1) ]
  | GIf p -> [ ("guard gone", Always); ("guard turned round", GIfNot p); ("another guard", GIf (reg p)) ]
  | GIfNot p -> [ ("guard gone", Always); ("guard turned round", GIf p); ("another guard", GIfNot (reg p)) ]

let is_note = function Note _ -> true | _ -> false

let changes k =
  let body = Array.of_list k.k_body in
  let labels = List.filter_map (function Label l -> Some l | _ -> None) k.k_body in
  let with_ i xs = { k with k_body = List.concat (List.mapi (fun j y -> if j = i then xs else [ y ]) k.k_body) } in
  let next i = let rec go j = if j >= Array.length body then None else if is_note body.(j) then go (j + 1) else Some j in go (i + 1) in
  let line i =
    let at what k' = (Printf.sprintf "line %d: %s" i what, k') in
    match body.(i) with
    | Note _ -> []
    | x ->
        let gone = match x with Label l when List.exists (function Ins (_, Bra m) -> m = l | _ -> false) k.k_body -> [] | _ -> [ at "gone" (with_ i []) ] in
        let swap =
          match next i with
          | Some j -> [ at "swapped with the next" { k with k_body = List.mapi (fun q y -> if q = i then body.(j) else if q = j then x else y) k.k_body } ]
          | None -> []
        in
        let twice = match x with Ins _ -> [ at "twice" (with_ i [ x; x ]) ] | _ -> [] in
        let inside =
          match x with
          | Ins (g, o) ->
              List.map (fun (w, g) -> at w (with_ i [ Ins (g, o) ])) (guards g)
              @ List.map (fun (w, o) -> at w (with_ i [ Ins (g, o) ])) (parts o)
              @ (match o with Bra l -> List.filter_map (fun m -> if m = l then None else Some (at ("to " ^ m) (with_ i [ Ins (g, Bra m) ]))) labels | _ -> [])
          | _ -> []
        in
        gone @ swap @ twice @ inside
  in
  let header =
    match k.k_params with
    | [ a; b; c ] ->
        [ ("parameters A and B swapped", { k with k_params = [ b; a; c ] }); ("parameters B and C swapped", { k with k_params = [ a; c; b ] });
          ("no parameter C", { k with k_params = [ a; b ] }); ("no shared memory", { k with k_shared = None }) ]
    | _ -> failwith "not three parameters"
  in
  header @ List.concat (List.init (Array.length body) line)

(* ---- *)

let find name = try List.assoc name kernels with Not_found -> failwith ("no kernel " ^ name)

let () =
  let numbers from = List.init 9 (fun i -> int_of_string Sys.argv.(from + i)) in
  let nine = function [ a; b; c; d; e; f; g; h; i ] -> (a, b, c, d, e, f, g, h, i) | _ -> assert false in
  let say name what k s =
    let yes = accepts k s in
    Printf.printf "%s\t%s\t%s\t%s\n%!" name what (if yes then "accepted" else "refused") (if yes then judge k s else "not run")
  in
  match Sys.argv.(1) with
  | "shapes" ->
      let name = Sys.argv.(2) and t = Unix.gettimeofday () in
      let yes = accepts (find name) (shape (nine (numbers 3))) in
      Printf.printf "%s\t%s\t%s\t%.1f s\n" name (String.concat " " (List.map string_of_int (numbers 3)))
        (if yes then "accepted" else "refused") (Unix.gettimeofday () -. t)
  | "changes" ->
      let name = Sys.argv.(2) in
      let s = shape (nine (numbers 3)) and first = int_of_string Sys.argv.(12) and every = int_of_string Sys.argv.(13) in
      let k = find name in
      List.iteri (fun i (what, k') -> if i mod every = first then say name what k' s) (("nothing", k) :: changes k)
  | "wrong" ->
      let name = Sys.argv.(2) and first = int_of_string Sys.argv.(12) and every = int_of_string Sys.argv.(13) in
      let k = find name and m, n, kk, cm, cn, ck, th, g, st = nine (numbers 3) in
      let all =
        [ ("M + 16", (m + 16, n, kk, cm, cn, ck, th, g, st)); ("M - 16", (m - 16, n, kk, cm, cn, ck, th, g, st)); ("N + 8", (m, n + 8, kk, cm, cn, ck, th, g, st));
          ("N - 8", (m, n - 8, kk, cm, cn, ck, th, g, st)); ("K + 32", (m, n, kk + 32, cm, cn, ck, th, g, st)); ("K - 32", (m, n, kk - 32, cm, cn, ck, th, g, st));
          ("M and N swapped", (n, m, kk, cm, cn, ck, th, g, st)); ("a tile of twice the rows", (m, n, kk, 2 * cm, cn, ck, th, g, st));
          ("a tile of half the rows", (m, n, kk, cm / 2, cn, ck, th, g, st)); ("a tile of twice the columns", (m, n, kk, cm, 2 * cn, ck, th, g, st));
          ("a tile of half the columns", (m, n, kk, cm, cn / 2, ck, th, g, st)); ("a K tile twice as long", (m, n, kk, cm, cn, 2 * ck, th, g, st));
          ("a K tile half as long", (m, n, kk, cm, cn, ck / 2, th, g, st)); ("twice the threads", (m, n, kk, cm, cn, ck, 2 * th, g, st));
          ("half the threads", (m, n, kk, cm, cn, ck, th / 2, g, st)); ("one tile row at a time", (m, n, kk, cm, cn, ck, th, 1, st));
          ("one tile row more at a time", (m, n, kk, cm, cn, ck, th, g + 1, st)); ("one stage more", (m, n, kk, cm, cn, ck, th, g, st + 1));
          ("one stage fewer", (m, n, kk, cm, cn, ck, th, g, st - 1)) ]
      in
      List.iteri (fun i (what, s) -> let a, b, c, _, _, _, _, _, _ = s in if i mod every = first && a > 0 && b > 0 && c > 0 then say name what k (shape s)) all
  | _ -> failwith "shapes, changes or wrong"
