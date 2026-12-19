#!/bin/sh
# cost_gpu.sh DIR TIME_LAUNCH ROUNDS REPS: times each @reproducible kernel
# against its plain twin with time_launch (interleaved in one process) and
# prints the GPU, its clocks and whether a game was running, before and after.
d="$1"; t="$2"; n="$3"; reps="$4"
games() { echo "sober: $(pgrep -x sober >/dev/null && echo running || echo none), steam: $(pgrep -x steam >/dev/null && echo running || echo none)"; }
gpu() { nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu --format=csv,noheader; }
cd "$d"
echo "start $(date '+%F %T') $(games)"; gpu
z9() { k=0; while [ $k -lt 9 ]; do if [ $k -ge 5 ]; then printf 'z:%s ' $((8 * $1)); else printf 'z:%s ' $((4 * $1)); fi; k=$((k + 1)); done; }
echo "== kinline vs kinline_plain (200000 elements, grid 782, block 256)"
"$t" "$n" "$reps" 782 256 kinline.ptx inline_values kinline_plain.ptx inline_values f:x.bin f:y.bin f:k.bin f:xd.bin f:yd.bin $(z9 200000) s:200000; echo "exit $?"
echo "== scale vs scale_plain (1000000 elements, grid 3907, block 256)"
"$t" "$n" "$reps" 3907 256 scale.ptx scale scale_plain.ptx scale f:terms.bin z:4000000 s:1000000; echo "exit $?"
echo "== sum_big vs sum_plain (1000000 terms, grid 3907, block 256)"
"$t" "$n" "$reps" 3907 256 sum_big.ptx total sum_plain.ptx total f:terms.bin z:24 z:4 s:1000000; echo "exit $?"
echo "end $(date '+%F %T') $(games)"; gpu
