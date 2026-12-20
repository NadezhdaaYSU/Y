#!/bin/sh
# probes.sh SRC OLD_Y NEW_Y PROBES_DIR: compiles each probe with both
# compilers in a fresh folder holding the pinned profile (scripts/profile),
# the GPU hidden. A program with a kernel is compiled with --emit-guarantees;
# a host program is built and run. Prints, per probe and compiler, the exit
# code, the checker's error, warning and hazard lines (colours removed), and
# what the program printed with its exit code. SRC is a source tree of the
# old commit, for its runtime (c_src/runtime.c).
src="$1"; old="$2"; new="$3"; dir="$4"; here=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES= Y_RUNTIME_C="$src/c_src/runtime.c"
for p in "$dir"/*.ysu; do
  n=$(basename "$p" .ysu)
  for v in old new; do
    y="$new"; [ $v = old ] && y="$old"
    w=$(mktemp -d); cp "$here/profile" "$w/.ysu_hw_profile"; cp "$p" "$w/p.ysu"
    if grep -q '^kernel' "$p"; then
      (cd "$w" && timeout 120 "$y" p.ysu --emit-guarantees -o g.out > log 2>&1; echo $? > rc)
      run=""
    else
      (cd "$w" && timeout 120 "$y" p.ysu -o prog > log 2>&1; echo $? > rc)
      if [ -x "$w/prog" ]; then "$w/prog" > "$w/out"; prc=$?; run=" run: [$(tr '\n' ' ' < "$w/out")] exit=$prc"; else run=""; fi
    fi
    lines=$(sed 's/\x1b\[[0-9;]*m//g' "$w/log" | grep -E '\[Error\]|\[Warning\]|\[!\] \[|: error:' | sed 's/^ *//' | sort -u | tr '\n' '|')
    echo "$n $v: compile exit=$(cat $w/rc)$run | $lines"
    rm -rf "$w"
  done
done
