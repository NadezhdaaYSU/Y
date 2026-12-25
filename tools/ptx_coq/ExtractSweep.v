(* Extracts proofs/PtxBlockSym.v's check, proofs/PtxBlock.v's semantics and the
   kernels shape_sweep.py put into Kernels.v to OCaml, for driver_sweep.ml.
   The same mappings as ExtractLaunch.v. *)
From Stdlib Require Import Extraction.
From Stdlib Require Import ExtrOcamlBasic ExtrOcamlNatInt ExtrOcamlZBigInt ExtrOcamlNativeString.
Require PtxBlock PtxBlockSym Kernels.
Extraction Language OCaml.
Extraction "ptxsweep.ml" PtxBlockSym.check PtxBlock.run_launch PtxBlock.final_byte
  PtxBlock.label_at Kernels.kernels.
