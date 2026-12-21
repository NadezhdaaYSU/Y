#!/bin/sh
# sweep_one.sh <repo> <old Y> <new Y> <out dir> <relative .ysu path>
# Compiles one program with both compilers, each from a fresh folder holding
# the pinned profile, four ways: --emit-guarantees, --emit-llvm, --emit-llvm -g
# and --emit-ptx --no-autotune. Writes <out>/<name>.<old|new>.txt with each
# way's exit code and the sha256 of its output and log (folder and repository
# paths replaced by W and R first), and <out>/<name>.csv saying, per way,
# whether the two compilers gave the same exit code, output and log.
repo="$1"; old="$2"; new="$3"; out="$4"; rel="$5"
here=$(dirname "$0")
name=$(printf '%s' "$rel" | tr '/' '_')
h() { [ -f "$1" ] && sha256sum < "$1" | cut -c1-16 || echo none; }
for v in old new; do
  b="$new"; [ "$v" = old ] && b="$old"
  w="$out/../work/$name.$v"; mkdir -p "$w"; cp "$here/profile" "$w/.ysu_hw_profile"
  line="$v"
  for way in g m d p; do
    case $way in
      g) set -- --emit-guarantees -o g.out ;;
      m) set -- --emit-llvm -o m.out ;;
      d) set -- --emit-llvm -g -o d.out ;;
      p) set -- --emit-ptx --no-autotune -o p.out ;;
    esac
    (cd "$w" && timeout 120 "$b" "$repo/$rel" "$@" > $way.log 2>&1; echo "$?" > $way.rc)
    sed -i "s#$w#W#g; s#$repo#R#g" "$w/$way.log" 2>/dev/null
    [ -f "$w/$way.out" ] && sed -i "s#$w#W#g; s#$repo#R#g" "$w/$way.out"
    line="$line $way=$(cat $w/$way.rc) $(h $w/$way.out) $(h $w/$way.log)"
  done
  echo "$line" > "$out/$name.$v.txt"
done
res="$rel"
for way in g m d p; do
  o=$(sed -n "s/.* $way=\([0-9]*\) \([0-9a-f]*\|none\) \([0-9a-f]*\|none\).*/\1 \2 \3/p" "$out/$name.old.txt")
  n=$(sed -n "s/.* $way=\([0-9]*\) \([0-9a-f]*\|none\) \([0-9a-f]*\|none\).*/\1 \2 \3/p" "$out/$name.new.txt")
  if [ "$o" = "$n" ]; then
    case "$o" in *" none "*) s=same_refusal ;; *) s=same ;; esac
  else s=DIFFERENT; fi
  res="$res,$s"
done
echo "$res" > "$out/$name.csv"
