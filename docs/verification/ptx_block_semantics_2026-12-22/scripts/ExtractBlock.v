(* Extracts proofs/PtxBlock.v's printer and semantics, and the int8 GEMMs that
   build_block.sh put into Kernels.v, to OCaml for driver_block.ml.  nat goes
   to OCaml int, Z to zarith, string to OCaml strings: these mappings and
   zarith are trusted by the GPU check, not by any proof. *)
From Stdlib Require Import Extraction.
From Stdlib Require Import ExtrOcamlBasic ExtrOcamlNatInt ExtrOcamlZBigInt ExtrOcamlNativeString.
Require PtxBlock Kernels.
Extraction Language OCaml.
Extraction "ptxblock.ml" PtxBlock.run_launch PtxBlock.print_kernel PtxBlock.wf_kernel
  PtxBlock.final_byte Kernels.kernels.
