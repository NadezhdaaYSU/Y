#!/bin/sh
# cost_gpu_big.sh DIR TIME_LAUNCH ROUNDS REPS: as cost_gpu.sh at sizes past
# the RTX 4070 Ti SUPER's 48 MB L2: kinline 4,000,000 elements (112 MB in,
# 208 MB out), scale and the exact sum 32,000,000 (128 MB in). Inputs are
# random (scripts/make_big_inputs.py, seed 12345).
d="$1"; t="$2"; n="$3"; reps="$4"
games() { echo "sober: $(pgrep -x sober >/dev/null && echo running || echo none), steam: $(pgrep -x steam >/dev/null && echo running || echo none)"; }
gpu() { nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu --format=csv,noheader; }
cd "$d"
echo "start $(date '+%F %T') $(games)"; gpu
z9() { k=0; while [ $k -lt 9 ]; do if [ $k -ge 5 ]; then printf 'z:%s ' $((8 * $1)); else printf 'z:%s ' $((4 * $1)); fi; k=$((k + 1)); done; }
echo "== kinline vs kinline_plain (4000000 elements, grid 15625, block 256)"
"$t" "$n" "$reps" 15625 256 kinline.ptx inline_values kinline_plain.ptx inline_values f:bx.bin f:by.bin f:bk.bin f:bxd.bin f:byd.bin $(z9 4000000) s:4000000; echo "exit $?"
echo "== scale vs scale_plain (32000000 elements, grid 125000, block 256)"
"$t" "$n" "$reps" 125000 256 scale.ptx scale scale_plain.ptx scale f:big_terms.bin z:128000000 s:32000000; echo "exit $?"
echo "== sum_big vs sum_plain (32000000 terms, grid 125000, block 256)"
"$t" "$n" "$reps" 125000 256 sum_big.ptx total sum_plain.ptx total f:big_terms.bin z:24 z:4 s:32000000; echo "exit $?"
echo "end $(date '+%F %T') $(games)"; gpu
