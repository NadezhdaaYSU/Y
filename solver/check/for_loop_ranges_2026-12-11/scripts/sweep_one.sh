#!/bin/sh
# one.sh <repo> <old Y> <new Y> <out dir> <relative .ysu path>
# Compiles the program with both compilers from a fresh folder holding a
# pinned profile: --emit-guarantees and --emit-llvm. Writes one line per
# compiler to <out>/<name>.txt: exit codes and sha256 of what came out.
repo="$1"; old="$2"; new="$3"; out="$4"; rel="$5"
name=$(printf '%s' "$rel" | tr '/' '_')
for v in old new; do
  b="$old"; [ "$v" = new ] && b="$new"
  w="$out/../work/$name.$v"; mkdir -p "$w"; cp "$out/../profile" "$w/.ysu_hw_profile"
  (cd "$w" && timeout 120 "$b" "$repo/$rel" --emit-guarantees -o g.json > g.log 2>&1; echo "$?" > g.rc
   timeout 120 "$b" "$repo/$rel" --emit-llvm -o m.ll > m.log 2>&1; echo "$?" > m.rc)
  sed -i "s#$w#W#g" "$w/g.log" "$w/m.log" 2>/dev/null
  h() { [ -f "$1" ] && sha256sum < "$1" | cut -c1-16 || echo none; }
  printf '%s g=%s %s %s m=%s %s %s\n' "$v" "$(cat $w/g.rc)" "$(h $w/g.json)" "$(h $w/g.log)" "$(cat $w/m.rc)" "$(h $w/m.ll)" "$(h $w/m.log)" >> "$out/$name.txt"
done
