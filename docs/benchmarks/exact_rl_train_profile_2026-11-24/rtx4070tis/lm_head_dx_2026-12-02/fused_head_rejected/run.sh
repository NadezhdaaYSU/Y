#!/bin/bash
# The loss rows with the LM head's quantizer (Y_EXACT_FUSED_HEAD=1) against the separate calls (=0), the same package.
S=$SCRATCH
A="bash $S/ab_planes/arm.sh"; O=$S/fh; P="$REPO/python"
$A warm_on $O "$P" $O/c_on fresh Y_EXACT_FUSED_HEAD=1 || exit
$A warm_off $O "$P" $O/c_off fresh Y_EXACT_FUSED_HEAD=0 || exit
$A on1 $O "$P" $O/c_on Y_EXACT_FUSED_HEAD=1 || exit
$A off1 $O "$P" $O/c_off Y_EXACT_FUSED_HEAD=0 || exit
$A off2 $O "$P" $O/c_off Y_EXACT_FUSED_HEAD=0 || exit
$A on2 $O "$P" $O/c_on Y_EXACT_FUSED_HEAD=1 || exit
