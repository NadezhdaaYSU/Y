(* print the 104 balanced cases of the Rocq development: templates, size, support, word *)
open Blist_core
let rec ip = function XH -> 1 | XO p -> 2 * ip p | XI p -> 2 * ip p + 1
let i = function N0 -> 0 | Npos p -> ip p
let js s l = String.concat s (List.map (fun x -> string_of_int (i x)) l)
let () = List.iter (fun c -> Printf.printf "%s %s %d %s %s\n" (if c.bt2 then "T" else "U") (if c.bt3 then "T" else "U") (i c.bn) (js "," c.bS) (js "" c.bw)) bcases
