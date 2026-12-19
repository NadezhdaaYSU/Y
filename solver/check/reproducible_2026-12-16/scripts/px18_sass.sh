#!/bin/sh
# Does break PX18 (a @reproducible kernel's F32 literals written in decimal
# for ptxas to round, instead of as exact bits) change the machine code?
# usage: px18_sass.sh NORMAL_Y PX18_Y PTXAS CUOBJDUMP PROGRAM.ysu...
# Run in an empty folder; writes PTX, cubins and SASS there and prints, per
# program, how many lines of PTX and of SASS differ.
set -e
normal=$1; px18=$2; ptxas=$3; cuobjdump=$4; shift 4
printf 'SM_VERSION=8.9\n' > .ysu_hw_profile
for src in "$@"; do
  f=$(basename "$src" .ysu)
  cp "$src" "$f.ysu"
  for n in normal px18; do
    if [ $n = normal ]; then y=$normal; else y=$px18; fi
    CUDA_VISIBLE_DEVICES= "$y" "$f.ysu" --emit-ptx --no-autotune -o "$f.$n.ptx" >/dev/null 2>&1
    "$ptxas" -arch=sm_89 "$f.$n.ptx" -o "$f.$n.cubin"
    "$cuobjdump" -sass "$f.$n.cubin" | grep -v '^\s*$' | sed 's#/\*[0-9a-f]*\*/##' > "$f.$n.sass"
  done
  p=$(diff "$f.normal.ptx" "$f.px18.ptx" | grep -c '^[<>]' || true)
  s=$(diff "$f.normal.sass" "$f.px18.sass" | grep -c '^[<>]' || true)
  echo "$f: PTX lines differ $p, SASS lines differ $s, SASS lines $(wc -l < "$f.normal.sass")"
done
