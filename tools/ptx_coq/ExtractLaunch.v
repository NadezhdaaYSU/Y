(* Extracts proofs/PtxBlockSym.v's check, proofs/PtxBlock.v's semantics and the
   int8 GEMMs that launch_checks.py put into Kernels.v to OCaml, for
   driver_launch.ml.  The same mappings as ExtractBlock.v: nat goes to OCaml
   int, Z to zarith, string to OCaml strings. *)
From Stdlib Require Import Extraction.
From Stdlib Require Import ExtrOcamlBasic ExtrOcamlNatInt ExtrOcamlZBigInt ExtrOcamlNativeString.
Require PtxBlock PtxBlockSym Kernels.
Extraction Language OCaml.
Extraction "ptxlaunch.ml" PtxBlockSym.check PtxBlock.run_launch PtxBlock.final_byte
  PtxBlock.label_at Kernels.kernels.
