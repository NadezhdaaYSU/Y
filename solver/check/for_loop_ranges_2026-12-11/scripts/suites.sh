#!/bin/sh
# The suites CLAUDE.md lists, one after another, each with its log.
L="$1"
g() { echo "sober: $(pgrep -x sober >/dev/null && echo running || echo none), steam: $(pgrep -x steam >/dev/null && echo running || echo none)"; }
echo "start $(date) $(g)" > "$L/when"
cargo test --no-fail-fast > "$L/root.log" 2>&1; echo "root exit $? $(date) $(g)" >> "$L/when"
cargo test --features zk --no-fail-fast > "$L/zk.log" 2>&1; echo "zk exit $? $(date) $(g)" >> "$L/when"
cargo test -p y-gpu > "$L/ygpu.log" 2>&1; echo "y-gpu exit $? $(date) $(g)" >> "$L/when"
PYTHONPATH=python python3 -m unittest discover -s python/tests -p 'test_*.py' > "$L/py1.log" 2>&1; echo "python/tests exit $? $(date) $(g)" >> "$L/when"
PYTHONPATH=python python3 -m unittest discover -s python/y_lang/tests -p 'test_*.py' > "$L/py2.log" 2>&1; echo "python/y_lang/tests exit $? $(date) $(g)" >> "$L/when"
echo "end $(date) $(g)" >> "$L/when"
