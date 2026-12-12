#!/bin/sh
# campaign.sh <proof_fuzz test binary> <Y> <runtime.c> <first seed> <programs> <jobs> <out dir>
# One run of the fuzzer (tests/proof_fuzz.rs, its built test binary) with the
# compiler <Y>: PF_SEED, PF_N, PF_JOBS; the files of each finding are kept in
# <out>/keep. <runtime.c> is c_src/runtime.c of a checkout (Y_RUNTIME_C), for
# a compiler copied away from its repository. Writes <out>/log (the report)
# and <out>/when (start and end, exit code, whether a game was running).
bin="$1"; y="$2"; rt="$3"; seed="$4"; n="$5"; jobs="$6"; out="$7"
mkdir -p "$out/keep"
games() { echo "sober:$(pgrep -x sober >/dev/null && echo running || echo none) steam:$(pgrep -x steam >/dev/null && echo running || echo none)"; }
echo "start $(date '+%F %T') $(games)" > "$out/when"
Y_RUNTIME_C="$rt" PF_Y="$y" PF_SEED="$seed" PF_N="$n" PF_JOBS="$jobs" PF_KEEP="$out/keep" \
  "$bin" proved_checks_hold_when_the_program_runs --exact --nocapture > "$out/log" 2>&1
echo "exit $?" >> "$out/when"
echo "end $(date '+%F %T') $(games)" >> "$out/when"
