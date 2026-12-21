#!/bin/sh
# sweep_masked.sh SWEEP_OUT SRC OLD_Y NEW_Y CHECKER: for each program
# sweep.sh marked DIFFERENT, compares the two compilers again per way with
# the prover's measured time masked in the log (", 0.128 s (on the CPU"
# becomes ", T s (on the CPU", "pieces evaluated in 0.222 s)" becomes
# "pieces evaluated in T s)", and an @error_bound's "(25 pieces, 0.175 s)"
# becomes "(25 pieces, T s)"). Then, for every program with a `prove` block
# (DIFFERENT or not), compiles it once more with each compiler in its own
# fresh folder (--emit-guarantees, pinned profile), compares the
# certificates byte for byte and checks the new compiler's with CHECKER
# (tools/ycert_check.py). Writes SWEEP_OUT/masked.csv and
# SWEEP_OUT/certificates.csv.
out="$1"; src="$2"; old="$3"; new="$4"; checker="$5"; here=$(cd "$(dirname "$0")" && pwd)
mask() { sed -E 's/, [0-9]+\.[0-9]+ s \(on the CPU/, T s (on the CPU/g; s/ pieces evaluated in [0-9]+\.[0-9]+ s\)/ pieces evaluated in T s)/g; s/ pieces, [0-9]+\.[0-9]+ s\)/ pieces, T s)/g' "$1" 2>/dev/null; }
: > "$out/masked.csv"
grep DIFFERENT "$out/results.csv" | cut -d, -f1 | while read -r rel; do
  name=$(printf '%s' "$rel" | tr '/' '_')
  line="$rel"
  for way in g m d p; do
    o="$out/work/$name.old"; n="$out/work/$name.new"
    if cmp -s "$o/$way.rc" "$n/$way.rc" && { [ ! -f "$o/$way.out" ] && [ ! -f "$n/$way.out" ] || cmp -s "$o/$way.out" "$n/$way.out"; } \
       && [ "$(mask "$o/$way.log")" = "$(mask "$n/$way.log")" ]; then
      [ -f "$o/$way.out" ] && s=same_but_time || s=same_refusal_but_time
    else s=DIFFERENT; fi
    line="$line,$s"
  done
  echo "$line" >> "$out/masked.csv"
done
echo "program,certs_old,certs_new,certs_differing,new_checked_ok" > "$out/certificates.csv"
cut -d, -f1 "$out/results.csv" | while read -r rel; do
  grep -q '^[[:space:]]*prove ' "$src/$rel" || continue
  name=$(printf '%s' "$rel" | tr '/' '_')
  for v in old new; do
    w="$out/certs/$name.$v"; rm -rf "$w"; mkdir -p "$w"; cp "$here/profile" "$w/.ysu_hw_profile"; cp "$src/$rel" "$w/prog.ysu"
    b="$new"; [ "$v" = old ] && b="$old"
    (cd "$w" && timeout 300 "$b" prog.ysu --emit-guarantees -o g.out > log 2>&1)
  done
  c=0; d=0; ok=0
  for f in "$out/certs/$name.old"/*.ycert; do
    [ -f "$f" ] || continue
    c=$((c + 1)); cmp -s "$f" "$out/certs/$name.new/$(basename "$f")" || d=$((d + 1))
  done
  nn=0
  for f in "$out/certs/$name.new"/*.ycert; do
    [ -f "$f" ] || continue
    nn=$((nn + 1))
    (cd "$out/certs/$name.new" && python3 -I "$checker" prog.ysu "$(basename "$f")" > /dev/null 2>&1) && ok=$((ok + 1))
  done
  echo "$rel,$c,$nn,$d,$ok" >> "$out/certificates.csv"
done
