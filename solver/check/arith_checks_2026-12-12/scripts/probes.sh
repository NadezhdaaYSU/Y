#!/bin/sh
# probes.sh <probes dir> <old Y> <old runtime.c> <new Y> <new runtime.c> <work dir>
# Builds each probe with both compilers (LLVM, from a folder holding the
# pinned profile) and runs it with 0 to N arguments (run.sh); the native
# probes are built with --emit-native by the new compiler and run once.
# Prints what each printed and its exit code.
p="$1"; old="$2"; ort="$3"; new="$4"; nrt="$5"; w="$6"; here=$(dirname "$0")
mkdir -p "$w"; cp "$here/profile.txt" "$w/.ysu_hw_profile"
for f in probe:11 strict:2 lit:2; do
  n=${f%%:*}; max=${f##*:}
  for v in old new; do
    if [ $v = old ]; then b="$old"; rt="$ort"; else b="$new"; rt="$nrt"; fi
    (cd "$w" && Y_RUNTIME_C="$rt" "$b" "$p/$n.ysu" -o "$n.$v.bin" > "$n.$v.log" 2>&1); echo "== $n.ysu, $v compiler (build exit $?)"
    "$here/run.sh" "$w/$n.$v.bin" "$max"
  done
done
for n in native_div0 native_shl33 native_min_div native_control; do
  (cd "$w" && "$new" "$p/$n.ysu" --emit-native -o "$n.bin" > "$n.log" 2>&1); echo "== $n.ysu, new compiler, --emit-native (build exit $?)"
  sh -c "ulimit -v 1000000; $w/$n.bin"; echo "exit $?"
done
