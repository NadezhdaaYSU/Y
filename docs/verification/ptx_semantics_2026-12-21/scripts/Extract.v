(* Extracts proofs/PtxSubset.v's printer and semantics, and exact_pv's term
   from proofs/ExactPvPtx.v, to OCaml for tools/ptx_coq/driver.ml.  nat goes
   to OCaml int, Z to zarith, string to OCaml strings: these mappings and
   zarith are trusted by the GPU check, not by any proof. *)
From Stdlib Require Import Extraction.
From Stdlib Require Import ExtrOcamlBasic ExtrOcamlNatInt ExtrOcamlZBigInt ExtrOcamlNativeString.
Require PtxSubset ExactPvPtx.
Extraction Language OCaml.
Extraction "ptxsem.ml" PtxSubset.run_thread PtxSubset.print_kernel PtxSubset.wf_kernel
  PtxSubset.load_bytes ExactPvPtx.exact_pv ExactPvPtx.exact_pv_text.
