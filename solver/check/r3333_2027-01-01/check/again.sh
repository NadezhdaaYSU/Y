#!/bin/bash
# again.sh FAMILY CASE [TIER] : make the formula of a case again with the program extracted from Rocq, compare its SHA-256 with
# the log of the run, solve it with CaDiCaL, trim the proof and check it with the extracted checker.
# FAMILY is b, f1 or e; TIER is "core" or the size of the large formula, by default what the log of the run says.
# With "hash" as fourth argument only the SHA-256 is printed, in the format of hashes.txt. Needs the programs of run/build.sh.
cd "$(dirname "$0")/../run" || exit 1; f=$1; i=$2; t=$3; ulimit -s unlimited; export OCAMLRUNPARAM="s=8M,o=200"
line=$(grep "^$i " log/$f.log); [ $f = b ] && { t=-; p="./rqb"; a="b.txt $i"; } || { [ -n "$t" ] || t=$(echo "$line" | cut -d' ' -f2); p="./rq16"; a="$f.txt $i $t"; }
W=$(mktemp -d); trap 'rm -r "$W"' EXIT; $p gen $a > $W/f.cnf; h=$(sha256sum $W/f.cnf | cut -c1-64)
if [ "$4" = hash ]; then echo "$f $i $t $h"; exit; fi
same=no; echo "$line" | grep -q "cnf=$h" && same=yes; c=none
s=$(date +%s); cadical -q -n --lrat --no-binary $W/f.cnf $W/f.lrat > /dev/null; rc=$?; e=$(( $(date +%s)-s ))
if [ $rc = 20 ]; then ./trim2 $W/f.lrat $(head -1 $W/f.cnf | cut -d' ' -f4) $W/t.lrat $W/t.bin 2> /dev/null; c=$($p check $a $W/t.bin | tail -1); fi
echo "$f $i $t rc=$rc solve=${e}s Rocq=[$c] same_formula_as_in_the_run=$same"
