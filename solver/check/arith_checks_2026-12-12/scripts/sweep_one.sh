#!/bin/sh
# sweep_one.sh <repo> <old Y> <old runtime.c> <new Y> <out dir> <relative .ysu path>
# Compiles one program with both compilers from fresh folders holding a pinned
# profile (--emit-guarantees, then --emit-llvm), and writes <out>/<name>.txt:
# per compiler, the exit codes and sha256 of the table, the module and the
# logs; then whether the modules are the same, the same once normalize.py
# takes the new checks out (with how many it took out), and whether clang
# compiles the new module.
repo="$1"; old="$2"; ort="$3"; new="$4"; out="$5"; rel="$6"
here=$(dirname "$0")
name=$(printf '%s' "$rel" | tr '/' '_')
h() { [ -f "$1" ] && sha256sum < "$1" | cut -c1-16 || echo none; }
for v in old new; do
  b="$new"; [ "$v" = old ] && b="$old"
  w="$out/../work/$name.$v"; mkdir -p "$w"; cp "$here/profile" "$w/.ysu_hw_profile"
  (cd "$w" && Y_RUNTIME_C="$ort" timeout 120 "$b" "$repo/$rel" --emit-guarantees -o g.json > g.log 2>&1; echo "$?" > g.rc
   Y_RUNTIME_C="$ort" timeout 120 "$b" "$repo/$rel" --emit-llvm -o m.ll > m.log 2>&1; echo "$?" > m.rc)
  sed -i "s#$w#W#g; s#$repo#R#g" "$w/g.log" "$w/m.log" 2>/dev/null
  printf '%s g=%s %s %s m=%s %s %s\n' "$v" "$(cat $w/g.rc)" "$(h $w/g.json)" "$(h $w/g.log)" "$(cat $w/m.rc)" "$(h $w/m.ll)" "$(h $w/m.log)" > "$out/$name.$v.txt"
done
wo="$out/../work/$name.old"; wn="$out/../work/$name.new"
if [ -f "$wo/m.ll" ] && [ -f "$wn/m.ll" ]; then
  if cmp -s "$wo/m.ll" "$wn/m.ll"; then mod=same; checks=0; cl=-
  else
    python3 "$here/normalize.py" "$wo/m.ll" > "$wo/m.n" 2>/dev/null
    python3 "$here/normalize.py" "$wn/m.ll" > "$wn/m.n" 2> "$wn/m.cnt"
    if cmp -s "$wo/m.n" "$wn/m.n"; then mod=checks_only; else mod=DIFFERENT; fi
    checks=$(tr ' ' '+' < "$wn/m.cnt")
    clang -c -x ir -Wno-override-module "$wn/m.ll" -o "$wn/m.o" > "$wn/clang.log" 2>&1 && cl=ok || cl=FAILED
  fi
else mod=no_module; checks=-; cl=-; fi
printf '%s,%s,%s,%s\n' "$rel" "$mod" "$checks" "$cl" > "$out/$name.csv"
