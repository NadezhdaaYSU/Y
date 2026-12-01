#!/bin/bash
# The LM head's dX as one compiled qmm call (working tree) against 88e67b6 (head88): fresh-cache warm-ups, then interleaved.
S=$SCRATCH
A="bash $S/ab_planes/arm.sh"; O=$S/next; NEW="$REPO/python"; OLD=$S/next/head88/python
$A warm_lm $O "$NEW" $O/c_lm fresh || exit
$A warm_head $O "$OLD" $O/c_head fresh || exit
$A lm1 $O "$NEW" $O/c_lm || exit
$A head1 $O "$OLD" $O/c_head || exit
$A head2 $O "$OLD" $O/c_head || exit
$A lm2 $O "$NEW" $O/c_lm || exit
