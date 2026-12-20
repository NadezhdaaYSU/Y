#!/bin/sh
# sweep_timing.sh SWEEP_OUT SRC OLD_Y NEW_Y: for each program sweep.sh marked
# DIFFERENT, compares the two compilers again per way with the prover's
# measured time masked in the log (", 0.128 s (on the CPU" becomes ", T s (on
# the CPU", "pieces evaluated in 0.222 s)" becomes "pieces evaluated in T s)",
# and an @error_bound's "(25 pieces, 0.175 s)" becomes "(25 pieces, T s)"),
# and the word `nobuiltin` this change writes after every call of a
# program's own function masked in the LLVM output (`@f(i64 %a) nobuiltin`
# becomes `@f(i64 %a)`, also before `, !dbg`), and
# compiles the program once more with each compiler in its own
# fresh folder (--emit-guarantees, pinned profile) to compare the
# certificates byte for byte. Writes SWEEP_OUT/timing_masked.csv.
out="$1"; src="$2"; old="$3"; new="$4"; here=$(cd "$(dirname "$0")" && pwd)
unbuiltin() { [ -f "$1" ] && sed -E '/ call /s/\) nobuiltin(, !dbg |$)/)\1/' "$1"; }
mask() { sed -E 's/, [0-9]+\.[0-9]+ s \(on the CPU/, T s (on the CPU/g; s/ pieces evaluated in [0-9]+\.[0-9]+ s\)/ pieces evaluated in T s)/g; s/ pieces, [0-9]+\.[0-9]+ s\)/ pieces, T s)/g' "$1" 2>/dev/null; }
: > "$out/timing_masked.csv"
grep DIFFERENT "$out/results.csv" | cut -d, -f1 | while read -r rel; do
  name=$(printf '%s' "$rel" | tr '/' '_')
  line="$rel"
  for way in g m d p; do
    o="$out/work/$name.old"; n="$out/work/$name.new"
    if cmp -s "$o/$way.rc" "$n/$way.rc" && { [ ! -f "$o/$way.out" ] && [ ! -f "$n/$way.out" ] || [ "$(unbuiltin "$o/$way.out")" = "$(unbuiltin "$n/$way.out")" ]; } \
       && [ "$(mask "$o/$way.log")" = "$(mask "$n/$way.log")" ]; then
      if [ -f "$o/$way.out" ]; then cmp -s "$o/$way.out" "$n/$way.out" && s=same_but_time || s=same_but_nobuiltin_or_time
      else s=same_refusal_but_time; fi
    else s=DIFFERENT; fi
    line="$line,$s"
  done
  for v in old new; do
    w="$out/certs/$name.$v"; mkdir -p "$w"; cp "$here/profile" "$w/.ysu_hw_profile"; cp "$src/$rel" "$w/prog.ysu"
    b="$new"; [ "$v" = old ] && b="$old"
    (cd "$w" && timeout 300 "$b" prog.ysu --emit-guarantees -o g.out > log 2>&1)
  done
  c=0; d=0
  for f in "$out/certs/$name.old"/*.ycert; do
    [ -f "$f" ] || continue
    c=$((c + 1)); cmp -s "$f" "$out/certs/$name.new/$(basename "$f")" || d=$((d + 1))
  done
  nn=$(ls "$out/certs/$name.new"/*.ycert 2>/dev/null | wc -l)
  echo "$line,certs_old=$c,certs_new=$nn,certs_differing=$d" >> "$out/timing_masked.csv"
done
