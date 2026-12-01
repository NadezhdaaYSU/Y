#!/bin/bash
# After the fixed long-sum tile: the working tree against 88e67b6, interleaved, warm caches.
S=$SCRATCH
A="bash $S/ab_planes/arm.sh"; O=$S/next; NEW="$REPO/python"; OLD=$S/next/head88/python
$A tile1 $O "$NEW" $O/c_lm || exit
$A head3 $O "$OLD" $O/c_head || exit
$A head4 $O "$OLD" $O/c_head || exit
$A tile2 $O "$NEW" $O/c_lm || exit
