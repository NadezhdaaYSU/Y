#!/bin/sh
# run_ladder.sh OUT Y CDCL: the interval ladder, then the LRAT ladder, each in
# order of size, each stopping at its first failed gate.
# Run from the repository root. Each gate: 12 GB, no swap, 3600 s.
OUT="$1"; Y="$2"; CDCL="$3"; HERE=$(cd "$(dirname "$0")" && pwd)
P=solver/check/prove_2026-12-13/problems
L=$P/literature; F=$P/fpbench
games() { echo "sober: $(pgrep -x sober >/dev/null && echo running || echo none), steam: $(pgrep -x steam >/dev/null && echo running || echo none)"; }
mkdir -p "$OUT/cnf"
echo "start $(date '+%F %T') $(games)" > "$OUT/when"
python3 "$HERE/ladder.py" interval "$OUT/interval" "$Y" "$HERE/profile" 3600 \
  $L/schwefel.ysu:schwefel:best \
  $F/rosa_sine.ysu:lower:best \
  $F/fptaylor_extra_nonlin2.ysu:lower:widest \
  $F/rosa_jetengine.ysu:lower:best \
  $F/rosa_turbine2.ysu:upper:widest \
  $L/magnetism.ysu:magnetism:best \
  $F/fptaylor_tests_test05_nonlin1_r4.ysu:upper:widest \
  $F/fptaylor_tests_test04_dqmom9.ysu:upper:best \
  $L/heart.ysu:heart:best \
  $L/flyspeck_4717061266.ysu:delta:best \
  $L/motzkin_margin.ysu:motzkin:best \
  $F/daisy_matrixdeterminant.ysu:upper:best \
  $F/fptaylor_extra_nonlin2.ysu:upper:best \
  $L/caprasse.ysu:caprasse:best \
  $F/fptaylor_real2float_kepler1.ysu:upper:best \
  $F/daisy_matrixdeterminant.ysu:upper:widest \
  $L/camel6.ysu:camel6:best \
  $L/camel6.ysu:camel6:widest
echo "interval done $(date '+%F %T') $(games)" >> "$OUT/when"
python3 "$HERE/php.py" "$OUT/cnf" 2 3 4 5 6 7 8 9
python3 "$HERE/rand3.py" "$OUT/cnf" 200 900 1
python3 "$HERE/rand3.py" "$OUT/cnf" 225 1013 1
python3 "$HERE/rand3.py" "$OUT/cnf" 240 1080 1
python3 "$HERE/rand3.py" "$OUT/cnf" 250 1100 1
cp solver/check/qf_bv_watches_2026-12-08/cad_P1.cnf solver/check/qf_bv_watches_2026-12-08/cad_P3.cnf "$OUT/cnf/"
C="$OUT/cnf"
python3 "$HERE/ladder.py" lrat "$OUT/lrat" "$CDCL" 3600 \
  $C/php2.cnf $C/php3.cnf $C/php4.cnf $C/php5.cnf $C/php6.cnf $C/php7.cnf $C/php8.cnf \
  $C/r3_200_900_1.cnf $C/r3_225_1013_1.cnf $C/r3_240_1080_1.cnf $C/php9.cnf \
  $C/cad_P1.cnf $C/cad_P3.cnf $C/r3_250_1100_1.cnf
echo "end $(date '+%F %T') $(games)" >> "$OUT/when"
