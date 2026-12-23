#!/bin/sh
# check.sh REPO WORK: coqc on this record's proof files and on what they need,
# in coqdep's order. WORK must be new: Coq keeps solved arithmetic in a cache
# there, and these are the times without one. The caller caps memory.
# WORK/<file>.out is the whole output.
set -eu
repo=$1; work=$2; mkdir "$work"
for f in PtxSubset PtxBlock PtxBlockOrders Int8GemmPtx MixedRadix Decomposition ExactGemmSchedule ExactGemmKsplit \
         AttentionSchedule GridStrideSplit Int8GemmSchedule ExactGemmMicro Int8GemmExact Int8GemmPtxRuns \
         PtxBlockSym PtxBlockSymValues PtxBlockSymRuns PtxBlockLaunch Int8GemmPtxLaunch; do
    cp "$repo/proofs/$f.v" "$work/"
    s=$(date +%s)
    (cd "$work" && coqc -w none -Q . "" "$f.v" > "$f.out" 2>&1) && r=0 || r=$?
    echo "$f exit $r closed $(grep -c 'Closed under the global context' "$work/$f.out") axioms $(grep -c '^Axioms' "$work/$f.out") seconds $(($(date +%s) - s))"
done
coqc --version | head -1
