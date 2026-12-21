#!/bin/sh
# Build the driver from a proofs directory: build.sh PROOFS BUILD
#   PROOFS holds PtxSubset.v and ExactPvPtx.v (the repository's proofs/, or a
#   copy with one change, for the deliberate breaks); BUILD is created.
# The caller caps memory (systemd-run); coqc also gets a timeout here.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
proofs=$1
build=$2
mkdir -p "$build"
cp "$proofs/PtxSubset.v" "$proofs/ExactPvPtx.v" "$here/Extract.v" "$here/driver.ml" "$build/"
cd "$build"
for f in PtxSubset ExactPvPtx Extract; do
  timeout 600 coqc -Q . "" "$f.v" > "$f.coqlog" 2>&1 || { cat "$f.coqlog"; exit 1; }
done
ocamlfind ocamlopt -package zarith -linkpkg -w -a ptxsem.mli ptxsem.ml driver.ml -o driver
