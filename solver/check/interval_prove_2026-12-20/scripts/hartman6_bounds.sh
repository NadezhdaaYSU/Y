#!/bin/sh
# hartman6_bounds.sh Y CHECKER HARTMAN6_YSU OUT RUNTIME_C: the `lower`
# statement of FPBench's hartman6 (as fpbench_to_y.py wrote it; its sampled
# bound -3.24266 is false) with the bound moved to -3.4 and to -3.33, below
# the published least value -3.32237, each proved with the default split
# rule, CPU only, --prove-boxes=20000000 --prove-seconds=600, in a fresh
# folder with the pinned profile, and its certificate checked. Writes
# OUT/<bound>.ysu, OUT/<bound>.log (paths masked), OUT/<bound>.check.txt,
# OUT/results.csv (bound, compile exit code, compile seconds, check exit
# code, check seconds, certificate bytes) and OUT/certs.sha256.
y="$1"; checker="$2"; src="$3"; out="$4"; export Y_RUNTIME_C="$5"; here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
games() { echo "sober: $(pgrep -x sober >/dev/null && echo running || echo none), steam: $(pgrep -x steam >/dev/null && echo running || echo none)"; }
echo "start $(date '+%F %T') $(games)" > "$out/when"
echo "bound,compile_exit,compile_seconds,check_exit,check_seconds,cert_bytes" > "$out/results.csv"
: > "$out/certs.sha256"
for b in 3.4 3.33; do
  w="$out/work_$b"; rm -rf "$w"; mkdir -p "$w"
  cp "$here/profile" "$w/.ysu_hw_profile"
  # Keep the `lower` block only, with the new bound.
  sed -e "s/> -3.24266\$/> -$b/" -e '/^prove upper/,/^}/d' "$src" > "$w/h.ysu"
  grep -q "> -$b\$" "$w/h.ysu" || { echo "the bound was not replaced"; exit 1; }
  cp "$w/h.ysu" "$out/minus_$b.ysu"
  t0=$(date +%s.%N)
  (cd "$w" && CUDA_VISIBLE_DEVICES= "$y" h.ysu --prove-on=cpu --prove-boxes=20000000 --prove-seconds=600 -o h.bin > log.txt 2>&1; echo $? > rc)
  t1=$(date +%s.%N)
  sed "s#$w#W#g" "$w/log.txt" > "$out/minus_$b.log"
  if [ -f "$w/h.lower.ycert" ]; then
    c0=$(date +%s.%N)
    (cd "$w" && python3 -I "$checker" h.ysu h.lower.ycert > check.txt 2>&1; echo $? > crc)
    c1=$(date +%s.%N)
    cp "$w/check.txt" "$out/minus_$b.check.txt"
    (cd "$w" && sha256sum h.lower.ycert | sed "s#  #  minus_$b/#") >> "$out/certs.sha256"
    echo "-$b,$(cat "$w/rc"),$(echo "$t1 - $t0" | bc),$(cat "$w/crc"),$(echo "$c1 - $c0" | bc),$(wc -c < "$w/h.lower.ycert")" >> "$out/results.csv"
  else
    echo "-$b,$(cat "$w/rc"),$(echo "$t1 - $t0" | bc),-,-,0" >> "$out/results.csv"
  fi
  rm -rf "$w"
done
echo "end $(date '+%F %T') $(games)" >> "$out/when"
cat "$out/results.csv"
