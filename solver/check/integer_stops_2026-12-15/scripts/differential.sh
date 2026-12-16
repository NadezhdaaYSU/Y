#!/bin/sh
# differential.sh OUT_FILE FIRST_SEED COUNT [COMPILER]
# Runs tests/proof_fuzz.rs's cross-backend differential
# (every_backend_prints_and_stops_alike) on COUNT random programs from
# FIRST_SEED, 8 at a time: each program natively (LLVM), under --jit,
# through --emit-cpu built by rustc and, for programs of 32- and 64-bit
# integers only, as a one-thread kernel on the GPU, each against the
# test's own oracle. COMPILER (XB_Y) replaces the compiler under test; the
# generator and the oracle are this tree's either way. Run from the
# repository. The test's report (programs, stops by kind, refusals,
# differences) goes to OUT_FILE with the start and end times and whether
# Sober or Steam was running.
out="$1"; first="$2"; count="$3"; y="$4"
games() { echo "sober: $(pgrep -x sober >/dev/null && echo running || echo none), steam: $(pgrep -x steam >/dev/null && echo running || echo none)"; }
{
  echo "start $(date '+%F %T') $(games)"
  echo "seeds $first to $((first + count - 1)), compiler: ${y:-this tree's}"
} > "$out"
if [ -n "$y" ]; then export XB_Y="$y"; fi
XB_SEED="$first" XB_N="$count" XB_JOBS=8 cargo test --release --test proof_fuzz every_backend_prints_and_stops_alike -- --nocapture 2>&1 \
  | sed -n '/^programs /,/^test result/p' >> "$out"
echo "end $(date '+%F %T') $(games)" >> "$out"
