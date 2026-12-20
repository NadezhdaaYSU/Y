#!/bin/sh
# objects.sh SWEEP_OUT: for every program whose --emit-llvm module both
# compilers wrote, compiles each module with clang -O2 -c (and -O0) and
# compares the two object files' code and data (objdump -d -r and -s of
# every section, file names masked), to see whether the `nobuiltin` this
# change writes changed any code (on every definition in the first version,
# raw/sweep_definition_nobuiltin/; after every call of the program's own
# functions in the final one, raw/sweep/). Writes SWEEP_OUT/objects.csv
# (program, O0 result, O2 result: same, DIFFERENT, or clang_failed_both /
# clang_failed_one) and prints the counts.
out="$1"
: > "$out/objects.csv"
for d in "$out"/work/*.old; do
  name=$(basename "$d" .old); n="$out/work/$name.new"
  [ -f "$d/m.out" ] && [ -f "$n/m.out" ] || continue
  line="$name"
  for opt in O0 O2; do
    o=$(clang -$opt -c -x ir "$d/m.out" -o "$d/m.$opt.o" 2>/dev/null && echo ok)
    w=$(clang -$opt -c -x ir "$n/m.out" -o "$n/m.$opt.o" 2>/dev/null && echo ok)
    if [ -z "$o" ] && [ -z "$w" ]; then s=clang_failed_both
    elif [ -z "$o" ] || [ -z "$w" ]; then s=clang_failed_one
    else
      a=$(cd "$d" && objdump -d -r -s "m.$opt.o" | sed 1,3d)
      b=$(cd "$n" && objdump -d -r -s "m.$opt.o" | sed 1,3d)
      [ "$a" = "$b" ] && s=same || s=DIFFERENT
    fi
    line="$line,$s"
  done
  echo "$line" >> "$out/objects.csv"
done
for i in 2 3; do cut -d, -f$i "$out/objects.csv" | sort | uniq -c | tr '\n' ' '; echo; done
