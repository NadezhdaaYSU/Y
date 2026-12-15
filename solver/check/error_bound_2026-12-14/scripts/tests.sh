#!/bin/sh
# The final test runs for the record, from the repository folder, one after
# another: tests/error_bound.rs with its reports (Gappa required), the
# module's unit tests, and tests/prove.rs. OUT is the folder for the logs.
OUT="$1"
export Y_REQUIRE_GAPPA=1
games() { echo "sober: $(pgrep -x sober >/dev/null && echo running || echo none), steam: $(pgrep -x steam >/dev/null && echo running || echo none)"; }
echo "start $(date '+%F %T') $(games)" > "$OUT/when"
cargo test --release --test error_bound -- --nocapture --test-threads=1 > "$OUT/error_bound.txt" 2>&1; echo "error_bound exit $? $(date '+%F %T') $(games)" >> "$OUT/when"
cargo test --release --lib error_bound > "$OUT/lib.txt" 2>&1; echo "lib exit $? $(date '+%F %T') $(games)" >> "$OUT/when"
cargo test --release --test prove > "$OUT/prove.txt" 2>&1; echo "prove exit $? $(date '+%F %T') $(games)" >> "$OUT/when"
