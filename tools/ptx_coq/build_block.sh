#!/bin/sh
# Build the block driver: build_block.sh PROOFS KERNELS BUILD
#   PROOFS   holds PtxSubset.v and PtxBlock.v (the repository's proofs/, or a
#            copy with one change, for the deliberate breaks)
#   KERNELS  holds g*.v, one emitted int8 GEMM each, written by
#            `cargo run --example ptx_to_coq` (each defines a kernel of its name)
#   BUILD    is created.
# coqc must accept each kernel's print-back theorem, so a kernel the reader
# misread stops the build.  The caller caps memory (systemd-run).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
proofs=$1
kernels=$2
build=$3
mkdir -p "$build"
cp "$proofs/PtxSubset.v" "$proofs/PtxBlock.v" "$kernels"/g*.v "$here/ExtractBlock.v" "$here/driver_block.ml" "$build/"
cd "$build"
one() { timeout 600 coqc -w none -Q . "" "$1.v" > "$1.coqlog" 2>&1 || { cat "$1.coqlog"; exit 1; }; }
one PtxSubset
one PtxBlock
names=$(ls g*.v | sed 's/\.v$//')
pids=
for n in $names; do one "$n" & pids="$pids $!"; done
for p in $pids; do wait "$p"; done
{
  echo "From Stdlib Require Import List String."
  echo "Require $(echo $names)."
  echo "Definition kernels := ("
  for n in $names; do echo "  (\"$n\"%string, $n.$n) ::"; done
  echo "  nil)%list."
} > Kernels.v
one Kernels
one ExtractBlock
ocamlfind ocamlopt -O3 -package zarith -linkpkg -w -a ptxblock.mli ptxblock.ml driver_block.ml -o driver_block 2> ocaml.log \
  || { cat ocaml.log; exit 1; }
