#!/usr/bin/env python3
"""timed.py LABEL CMD...: runs CMD, prints `LABEL rc seconds max_rss_kb
cpu_s` (wall seconds; the peak resident memory of the largest process it
waited for, in KB; user + system CPU seconds of them all), then the last
lines of CMD's output."""
import resource, subprocess, sys, time
label, cmd = sys.argv[1], sys.argv[2:]
t0 = time.monotonic()
p = subprocess.run(cmd, capture_output=True, text=True)
dt = time.monotonic() - t0
ru = resource.getrusage(resource.RUSAGE_CHILDREN)
print(f"{label} rc={p.returncode} seconds={dt:.2f} max_rss_kb={ru.ru_maxrss} cpu_s={ru.ru_utime + ru.ru_stime:.2f}", flush=True)
out = (p.stdout + p.stderr).strip().splitlines()
print("\n".join(out[-12:]))
