(* The verified check on many emitted kernels, and launches of them whose
   inputs and answers live in files (shape_sweep.py writes and reads them).

   [check] and the semantics are EXTRACTED from the proofs (ExtractSweep.v).

     driver_sweep accept NAME M N K CM CN CK TH G ST
         one line: NAME, accepted or refused, seconds
     driver_sweep run NAME M N K CM CN CK TH G ST GX GY GZ DIR
         reads DIR/a, DIR/b, DIR/c (bytes of A, B and C), runs the launch with
         PtxBlock.run_launch and writes DIR/out: C's bytes after the launch,
         plus 16 bytes on each side of C; or prints "bad: WHY".

   Nothing here computes a matrix product: the comparison with the
   specification is shape_sweep.py's, in Python. *)

open Ptxsweep
module B = Big_int_Z

let bi = B.big_int_of_int
let int = B.int_of_big_int
let ceil_div a b = (a + b - 1) / b
let shape (m, n, k, cm, cn, ck, th, g, st) =
  { sM = bi m; sN = bi n; sK = bi k; sCM = bi cm; sCN = bi cn; sCK = bi ck;
    sTM = bi (ceil_div m cm); sTN = bi (ceil_div n cn); sKT = bi (ceil_div k ck);
    sG = bi g; sTh = th; sSm = bi (st * (cm + cn) * ck); sSt = st }

let starts_with p s = String.length s >= String.length p && String.sub s 0 (String.length p) = p
let label p k = List.find_map (function Label l when starts_with p l -> Some l | _ -> None) k.k_body
let line_of p k = match label p k with None -> 0 | Some l -> (match label_at l k.k_body 0 with Some i -> i | None -> 0)
let accepts k s = check k s 200 3000 (line_of "$I8S_TILE_" k) (line_of "$I8S_K_" k)
let find name = try List.assoc name kernels with Not_found -> failwith ("no kernel " ^ name)

let read_file p = In_channel.with_open_bin p In_channel.input_all |> Bytes.of_string
let base i = B.mult_big_int (bi (i + 1)) (B.power_int_positive_int 2 32)
let margin = 16

let () =
  let nine from = match List.init 9 (fun i -> int_of_string Sys.argv.(from + i)) with
    | [ a; b; c; d; e; f; g; h; i ] -> (a, b, c, d, e, f, g, h, i) | _ -> assert false in
  match Sys.argv.(1) with
  | "accept" ->
      let name = Sys.argv.(2) and t = Unix.gettimeofday () in
      let yes = accepts (find name) (shape (nine 3)) in
      Printf.printf "%s\t%s\t%.2f\n%!" name (if yes then "accepted" else "refused") (Unix.gettimeofday () -. t)
  | "run" ->
      let name = Sys.argv.(2) and s = shape (nine 3) in
      let gx = int_of_string Sys.argv.(12) and gy = int_of_string Sys.argv.(13) and gz = int_of_string Sys.argv.(14) and dir = Sys.argv.(15) in
      let a = read_file (Filename.concat dir "a") and b = read_file (Filename.concat dir "b") and c = read_file (Filename.concat dir "c") in
      let bufs = [| a; b; c |] in
      let mem x =
        if B.sign_big_int x < 0 then None
        else
          let i = int (B.shift_right_big_int x 32) - 1 and off = int (B.extract_big_int x 0 32) in
          if i < 0 || i > 2 then None else if off < Bytes.length bufs.(i) then Some (bi (Char.code (Bytes.get bufs.(i) off))) else None
      in
      let l = { l_grid = ((bi gx, bi gy), bi gz); l_block = ((bi s.sTh, bi 1), bi 1); l_shared_at = bi 384; l_shared_bytes = s.sSm;
                l_args = [ base 0; base 1; B.add_big_int (base 2) (bi margin) ]; l_mem = mem } in
      (match run_launch 4000 200000 (find name) l with
       | Bad why -> Printf.printf "bad: %s\n" why
       | Ok mach ->
           let out = Bytes.make (Bytes.length c) '\255' in
           for off = 0 to Bytes.length c - 1 do
             match final_byte l mach.gmem (B.add_big_int (base 2) (bi off)) with
             | Some v -> Bytes.set out off (Char.chr (int v))
             | None -> failwith "a byte of C is gone"
           done;
           Out_channel.with_open_bin (Filename.concat dir "out") (fun oc -> Out_channel.output_bytes oc out);
           print_endline "ok")
  | _ -> failwith "accept or run"
