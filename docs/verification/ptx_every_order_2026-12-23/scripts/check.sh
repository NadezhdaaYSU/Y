#!/bin/sh
# check.sh REPO WORK: coqc on this record's proof files and on what they need,
# in coqdep's order. The caller caps memory. WORK/<file>.out is the whole output.
set -eu
repo=$1; work=$2; mkdir -p "$work"
for f in PtxSubset PtxBlock PtxBlockOrders Int8GemmPtx MixedRadix Decomposition ExactGemmSchedule ExactGemmKsplit \
         AttentionSchedule GridStrideSplit Int8GemmSchedule ExactGemmMicro Int8GemmExact Int8GemmPtxRuns; do
    cp "$repo/proofs/$f.v" "$work/"
    (cd "$work" && coqc -w none -Q . "" "$f.v" > "$f.out" 2>&1) && r=0 || r=$?
    echo "$f exit $r closed $(grep -c 'Closed under the global context' "$work/$f.out") axioms $(grep -c '^Axioms' "$work/$f.out")"
done
coqc --version | head -1
