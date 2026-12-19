#!/bin/sh
# cost_host.sh DIR ROUNDS: runs DIR/bench_rp and DIR/bench_plain (the same
# program with and without @reproducible, built natively at -O2) ROUNDS
# times each, interleaved, the order alternating, pinned to one core; prints
# "round R rp|plain SECONDS" and each binary's output once.
d="$1"; n="$2"
games() { echo "sober: $(pgrep -x sober >/dev/null && echo running || echo none), steam: $(pgrep -x steam >/dev/null && echo running || echo none)"; }
echo "start $(date '+%F %T') $(games)"
for v in rp plain; do echo "output $v: $(taskset -c 2 "$d/bench_$v" | tr '\n' ' ')"; done
r=0
while [ $r -lt "$n" ]; do
  if [ $((r % 2)) -eq 0 ]; then order="rp plain"; else order="plain rp"; fi
  for v in $order; do
    s=$(date +%s.%N); taskset -c 2 "$d/bench_$v" > /dev/null; e=$(date +%s.%N)
    echo "round $r $v $(echo "$e - $s" | bc)"
  done
  r=$((r + 1))
done
echo "end $(date '+%F %T') $(games)"
