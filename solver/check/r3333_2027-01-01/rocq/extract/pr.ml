(* print the case lists of the Rocq development in the format of f1.txt and e.txt *)
open Lists_core
let rec ip = function XH -> 1 | XO p -> 2 * ip p | XI p -> 2 * ip p + 1
let i = function N0 -> 0 | Npos p -> ip p
let js s l = String.concat s (List.map (fun x -> string_of_int (i x)) l)
let pr l tier = List.iteri (fun k c -> let ((a,b),e) = tier c in
  let k0 = i c.ck in let k1 = List.length c.cS1 and k2 = List.length c.cS2 in
  Printf.printf "%d %s %s %d %d %d%d%d %s %s %s | %d,%d,%d\n" k (if c.ct1 then "T" else "U") (if c.ct2 then "T" else "U") (i c.cn1) (i c.cn2) k0 k1 k2 (js "," c.cS1) (js "," c.cS2) (js "" c.cw) (i a) (i b) (i e)) l
let () = if Sys.argv.(1) = "f1" then pr f1_cases f1_tier else pr e_cases e_tier
