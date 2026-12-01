#!/bin/bash
# The current code, Inductor's C++ launcher (TORCHINDUCTOR_CPP_WRAPPER=1) against the default, both through
# $NOSPACE with torch imported from there; warm-up of base with an empty cache, then interleaved.
S=$SCRATCH
A="bash $S/next/arm_ns.sh"; P=$NOSPACE/python; TP=PYTHONPATH=$NOSPACE/venv/lib/python3.14/site-packages
$A warm_base $S/next $P $S/next/c_base fresh $TP || exit
$A cpp1 $S/next $P $S/next/c_cpp2 TORCHINDUCTOR_CPP_WRAPPER=1 $TP || exit
$A base1 $S/next $P $S/next/c_base $TP || exit
$A base2 $S/next $P $S/next/c_base $TP || exit
$A cpp2 $S/next $P $S/next/c_cpp2 TORCHINDUCTOR_CPP_WRAPPER=1 $TP || exit
