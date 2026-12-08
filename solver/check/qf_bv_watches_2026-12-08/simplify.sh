#!/bin/bash
# CaDiCaL (near.sh) writes minxor016 after 1 and 3 rounds of its simplification, before any
# conflict: cad_P1.cnf and cad_P3.cnf.
#     bash simplify.sh CADICAL MINXOR016.cnf
CAD=$1; F=$2
. "$(dirname "$0")/near.sh"
for P in 1 3; do $CAD $F $NEAR -P$P -c 0 -o cad_P$P.cnf > /dev/null 2>&1; head -c 200 cad_P$P.cnf | grep "p cnf"; done
