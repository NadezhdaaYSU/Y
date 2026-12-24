#!/bin/sh
# check.sh REPO WORK: coqc on this record's proof files and on what they need,
# in dependency order, each with a raised stack (the printed text of a large
# emitted kernel overflows coqc's default 8 MB stack). WORK must be new.
# WORK/<file>.out is the whole output; one summary line per file.
set -eu
repo=$1; work=$2; mkdir "$work"
ulimit -s unlimited 2>/dev/null || ulimit -s 1048576
for f in PtxSubset PtxBlock PtxBlockOrders PtxBlockSym PtxBlockSymValues PtxBlockSymRuns PtxBlockLaunch Int8GemmShapes \
         Int8GemmAt_16_8_32 Int8GemmAt_80_72_96 Int8GemmAt_1088_72_96 Int8GemmAt_528_1032_96 Int8GemmAt_1040_1032_4128 \
         Int8GemmAt_4112_136_160 Int8GemmAt_64_128_131040 Int8GemmAt_32_4096_11008 Int8GemmAt_2048_4096_4096 \
         Int8GemmShapesFamily; do
    cp "$repo/proofs/$f.v" "$work/"
    s=$(date +%s)
    (cd "$work" && coqc -w none -Q . "" "$f.v" > "$f.out" 2>&1) && r=0 || r=$?
    echo "$f exit $r closed $(grep -c 'Closed under the global context' "$work/$f.out") axioms $(grep -c '^Axioms' "$work/$f.out") seconds $(($(date +%s) - s))"
done
coqc --version | head -1
