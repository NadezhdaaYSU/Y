#!/bin/sh
# census.sh Y CHECKER_DIR PROBLEMS_DIR HARTMAN_DIR OUT RUNTIME_C: proves every
# PROBLEMS_DIR/*.ysu (FPBench with functions) and HARTMAN_DIR/minus_3.4.ysu
# with the default split rule, CPU only, in fresh folders with the pinned
# profile, and runs precision_census.py on all their certificates: how many
# of the checker's comparisons were settled at 64 bits, 128 bits and so on.
# Writes OUT/census.txt.
y="$1"; ck="$2"; problems="$3"; hart="$4"; out="$5"; export Y_RUNTIME_C="$6"; here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out/work"
set --
for f in "$problems"/*.ysu "$hart/minus_3.4.ysu"; do
  name=$(basename "$f" .ysu); w="$out/work/$name"; rm -rf "$w"; mkdir -p "$w"
  cp "$here/profile" "$w/.ysu_hw_profile"; cp "$f" "$w/$name.ysu"
  (cd "$w" && CUDA_VISIBLE_DEVICES= "$y" "$name.ysu" --prove-on=cpu --prove-boxes=20000000 --prove-seconds=600 -o p.bin > log.txt 2>&1)
  for c in "$w"/*.ycert; do [ -f "$c" ] && set -- "$@" "$w/$name.ysu" "$c"; done
done
python3 -I "$here/precision_census.py" "$ck" "$@" > "$out/census.raw" 2>&1; rc=$?
sed "s#$out/work/##g" "$out/census.raw" > "$out/census.txt"; rm -f "$out/census.raw"
echo "exit $rc" >> "$out/census.txt"
rm -rf "$out/work"
cat "$out/census.txt"
