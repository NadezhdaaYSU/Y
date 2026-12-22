#!/bin/sh
# The suites of the build instructions except the zk one (it runs once, after
# the last stage; the user said to leave it for now), one after another, each with its log, after a release build (the Python
# suites load target/release/liby.so). Y_REQUIRE_LEAN=1 makes the
# Lean bridge tests fail, not skip, if Lean is missing; Y_REQUIRE_GAPPA=1 makes the error-bound
# tests fail, not skip, if Gappa is missing (put it on the PATH or set Y_GAPPA first).
# TORCH_LOGS=recompiles: a test in python/tests counts torch.compile's graphs and
# failed twice on 2026-12-22 with the reason for the extra graph lost.
L="$1"
export Y_REQUIRE_LEAN=1 Y_REQUIRE_GAPPA=1
games() { echo "sober: $(pgrep -x sober >/dev/null && echo running || echo none), steam: $(pgrep -x steam >/dev/null && echo running || echo none)"; }
echo "start $(date) $(games)" > "$L/when"
cargo build --release > "$L/build.log" 2>&1; echo "release build exit $? $(date) $(games)" >> "$L/when"
cargo test --no-fail-fast > "$L/root.log" 2>&1; echo "root exit $? $(date) $(games)" >> "$L/when"
cargo test -p y-gpu > "$L/ygpu.log" 2>&1; echo "y-gpu exit $? $(date) $(games)" >> "$L/when"
TORCH_LOGS=recompiles PYTHONPATH=python python3 -m unittest discover -s python/tests -p 'test_*.py' > "$L/py1.log" 2>&1; echo "python/tests exit $? $(date) $(games)" >> "$L/when"
PYTHONPATH=python python3 -m unittest discover -s python/y_lang/tests -p 'test_*.py' > "$L/py2.log" 2>&1; echo "python/y_lang/tests exit $? $(date) $(games)" >> "$L/when"
echo "end $(date) $(games)" >> "$L/when"
