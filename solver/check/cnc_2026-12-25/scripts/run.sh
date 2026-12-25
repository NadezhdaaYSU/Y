# run.sh BIN: setting 0 on every multiplier CNF here, user time and conflicts
for f in m*.cnf; do python3 ../ut.py 1 $1 $f /dev/null 0 | sed "s#^#$f #"; done | awk -v b=$1 '{t+=$3; c+=$4; print} END {printf "TOTAL %s %.2f s %d conflicts\n", b, t, c}'
