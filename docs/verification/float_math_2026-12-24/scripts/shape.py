"""What ptxas makes of each kernel: registers, stack, spills if any, and the
number of machine instructions with what the kernel calls.
usage: shape.py (in the work folder, after `run.sh WORK build`)"""
import re
import subprocess

for f in ("kernels", "speed_y", "speed_cuda"):
    log = subprocess.run(["ptxas", "-arch=sm_89", "-v", f + ".ptx", "-o", f + ".cubin"], capture_output=True, text=True)
    assert log.returncode == 0, log.stderr
    text = log.stdout + log.stderr
    sass = subprocess.run(["cuobjdump", "-sass", f + ".cubin"], capture_output=True, text=True).stdout
    count = {p.split()[0]: len(re.findall(r"^ +/\*[0-9a-f]{4,}\*/ ", p, re.M)) for p in sass.split("Function : ")[1:]}
    print(f"== {f}.ptx: {len(open(f + '.ptx').read().splitlines())} lines")
    rows = {}
    for part in text.split("Compiling entry function '")[1:]:
        stack = re.search(r"(\d+) bytes cumulative stack", part)
        spill = sum(int(a) + int(b) for a, b in re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", part))
        rows[part.split("'")[0]] = (int(re.search(r"Used (\d+) registers", part)[1]), int(stack[1]) if stack else 0, spill)
    assert set(rows) == set(count), (sorted(rows), sorted(count))
    for name in sorted(rows):
        r, stack, spill = rows[name]
        print(f"{name:9} {r:>3} registers, {stack:>4} bytes of stack, {spill} bytes of spills, {count[name]:>5} instructions")
