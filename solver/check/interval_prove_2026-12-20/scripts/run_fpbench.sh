#!/bin/sh
# run_fpbench.sh Y CHECKER PROBLEMS_DIR OUT RUNTIME_C: proves every PROBLEMS_DIR/*.ysu
# (both prove blocks, `upper` and `lower`) with each split rule, CPU only,
# --prove-boxes=20000000 --prove-seconds=600, each in a fresh folder with the
# pinned profile, then checks every certificate written with CHECKER
# (tools/ycert_check.py). Writes OUT/results.csv (problem, rule, compile exit
# code, the whole compile's wall time in seconds (the proofs and the rest;
# the column is named prove_seconds), check exit code, check seconds,
# certificate bytes in total) and keeps each log (folder paths masked as W)
# and the checker's report in OUT/logs/. Certificates are not
# kept; their SHA-256 are in OUT/certs.sha256. RUNTIME_C is c_src/runtime.c,
# which the compiler links into each program after the proofs.
y="$1"; checker="$2"; problems="$3"; out="$4"; export Y_RUNTIME_C="$5"; here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out/logs" "$out/work"
games() { echo "sober: $(pgrep -x sober >/dev/null && echo running || echo none), steam: $(pgrep -x steam >/dev/null && echo running || echo none)"; }
echo "start $(date '+%F %T') $(games)" > "$out/when"
echo "problem,rule,compile_exit,prove_seconds,check_exit,check_seconds,cert_bytes" > "$out/results.csv"
: > "$out/certs.sha256"
for f in "$problems"/*.ysu; do
  name=$(basename "$f" .ysu)
  for rule in best widest; do
    w="$out/work/$name.$rule"; rm -rf "$w"; mkdir -p "$w"
    cp "$here/profile" "$w/.ysu_hw_profile"; cp "$f" "$w/p.ysu"
    t0=$(date +%s.%N)
    (cd "$w" && CUDA_VISIBLE_DEVICES= timeout 2400 "$y" p.ysu --prove-on=cpu --prove-split=$rule \
       --prove-boxes=20000000 --prove-seconds=600 -o p.bin > log.txt 2>&1; echo $? > rc)
    t1=$(date +%s.%N)
    sed -i "s#$w#W#g" "$w/log.txt"
    cp "$w/log.txt" "$out/logs/$name.$rule.log"
    certs=$(ls "$w"/*.ycert 2>/dev/null)
    if [ -n "$certs" ]; then
      c0=$(date +%s.%N)
      (cd "$w" && python3 -I "$checker" p.ysu *.ycert > check.txt 2>&1; echo $? > crc)
      c1=$(date +%s.%N)
      cp "$w/check.txt" "$out/logs/$name.$rule.check.txt"
      crc=$(cat "$w/crc"); cs=$(echo "$c1 - $c0" | bc)
      bytes=$(cat "$w"/*.ycert | wc -c)
      (cd "$w" && sha256sum *.ycert | sed "s#  #  $name.$rule/#") >> "$out/certs.sha256"
    else
      crc=-; cs=-; bytes=0
    fi
    echo "$name,$rule,$(cat "$w/rc"),$(echo "$t1 - $t0" | bc),$crc,$cs,$bytes" >> "$out/results.csv"
    rm -rf "$w"
  done
done
echo "end $(date '+%F %T') $(games)" >> "$out/when"
cat "$out/results.csv"
