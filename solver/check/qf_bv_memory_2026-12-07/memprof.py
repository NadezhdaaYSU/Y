"""Memory of one job over time: memprof.py CPUS LIMIT_S MEMMAX CMD...

Runs CMD in its own systemd scope (MemoryMax=MEMMAX, no swap), pinned to CPUS,
samples the scope's memory.current every 0.25 s, prints the time of each line
CMD writes, a sample every 5 s, and the peak.
"""
import os, subprocess, sys, threading, time

cpus, limit, mem = sys.argv[1], float(sys.argv[2]), sys.argv[3]
cmd = sys.argv[4:]
unit = f"memprof-{os.getpid()}"
full = ["systemd-run", "--user", "--scope", "-q", f"--unit={unit}", "-p", f"MemoryMax={mem}", "-p", "MemorySwapMax=0",
        "-p", "OOMPolicy=continue", "taskset", "-c", cpus, "nice", "-n", "10"] + cmd
cg = f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{unit}.scope/"
t0 = time.perf_counter()
p = subprocess.Popen(full, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def read_out():
    for line in p.stdout:
        if not line.startswith("v"):
            print(f"{time.perf_counter() - t0:7.2f}s out: {line.rstrip()[:150]}", flush=True)


th = threading.Thread(target=read_out)
th.start()
peak, last = 0, -5.0
while p.poll() is None and time.perf_counter() - t0 < limit:
    try:
        cur = int(open(cg + "memory.current").read())
        peak = max(peak, cur)
        if time.perf_counter() - t0 - last >= 5:
            last = time.perf_counter() - t0
            print(f"{last:7.2f}s mem {cur / 2**30:6.2f} GiB", flush=True)
    except (OSError, ValueError):
        pass
    time.sleep(0.25)
oom = 0
try:
    oom = int([l.split()[1] for l in open(cg + "memory.events") if l.startswith("oom_kill")][0])
except (OSError, IndexError):
    pass
if p.poll() is None:
    subprocess.run(["systemctl", "--user", "kill", "-s", "KILL", f"{unit}.scope"], stderr=subprocess.DEVNULL)
    p.wait()
th.join()
print(f"end {time.perf_counter() - t0:.2f}s exit {p.returncode} peak {peak / 2**30:.2f} GiB oom_kill {oom}")
