#!/bin/sh
# run.sh <binary> <max count>: run with 0..max arguments, print output and exit code
b="$1"; max="$2"; n=0
while [ $n -le $max ]; do
  args=""; i=0; while [ $i -lt $n ]; do args="$args a"; i=$((i+1)); done
  out=$(sh -c "ulimit -v 4000000; $b $args" 2>&1); rc=$?
  echo "c=$n rc=$rc : $(echo "$out" | tr '\n' ' ')"
  n=$((n+1))
done
