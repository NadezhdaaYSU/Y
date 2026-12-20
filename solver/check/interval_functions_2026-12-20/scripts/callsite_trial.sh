#!/bin/sh
# callsite_trial.sh SWEEP_OUT: the trial that chose call-site `nobuiltin`.
# SWEEP_OUT is the sweep of the first version (raw/sweep_definition_nobuiltin/,
# `nobuiltin` on every definition). For each program whose --emit-llvm module
# both compilers wrote, callsite.py moves the word from the definitions of the
# new module to the calls of its own functions; both modules are compiled with
# clang -O2 -c and the objects compared with the old compiler's (objdump -d
# -r -s). Writes res.csv here (raw/callsite_trial/objects.csv).
W="$1"; : > res.csv
for d in "$W"/*.old; do
  name=$(basename "$d" .old); n="$W/$name.new"
  [ -f "$d/m.out" ] && [ -f "$n/m.out" ] || continue
  python3 callsite.py "$n/m.out" "cs_$name.ll"
  clang -O2 -c -x ir "$d/m.out" -o "o_$name.o" 2>/dev/null; clang -O2 -c -x ir "cs_$name.ll" -o "c_$name.o" 2>/dev/null
  a=$(objdump -d -r -s "o_$name.o" | sed 1,3d); b=$(objdump -d -r -s "c_$name.o" | sed 1,3d)
  [ "$a" = "$b" ] && s=same || s=DIFFERENT
  echo "$name,$s,$(grep -c ' nobuiltin$' cs_$name.ll)" >> res.csv
done
cut -d, -f2 res.csv | sort | uniq -c
