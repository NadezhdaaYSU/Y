#!/usr/bin/env python3
"""List the functions of an x86-64 executable that contain AVX instructions.

    avx_scan.py BINARY [BINARY ...]

An instruction counts as AVX when it is VEX or EVEX encoded: a mnemonic of the
AVX families (v...), or an operand that is a ymm/zmm register, xmm16-31 or a k
mask register. A static glibc carries its own AVX, AVX2 and AVX-512 copies of
the string functions and picks one at start-up from CPUID (ifunc); those are
listed apart, by name. Any other function with AVX would run on a CPU without
it and fault there, so the script exits 1 when it finds one.
"""
import re
import subprocess
import sys

FUNC = re.compile(r"^[0-9a-f]+ <([^>]+)>:$")
INSN = re.compile(r"^\s+[0-9a-f]+:\s+(\S+)\s*(.*)$")
AVX_REG = re.compile(r"\b(ymm\d+|zmm\d+|xmm(1[6-9]|2\d|3[01])|k[0-7])\b")
# glibc's CPU-dispatched variants: memcpy_avx_unaligned_erms, strlen_evex,
# __memset_avx512_unaligned, strchr_avx2_rtm, wcsnlen_evex512, ...
GLIBC_VARIANT = re.compile(r"(avx|evex|_rtm\b|x86_64_v[34])", re.I)
# VEX mnemonics that are not AVX: none start with v except vmcall/vmlaunch/...
NOT_AVX = {"vmcall", "vmlaunch", "vmresume", "vmxoff", "vmread", "vmwrite", "verr", "verw"}


def scan(path):
    out = subprocess.run(["objdump", "-d", "--no-show-raw-insn", "-M", "intel", path],
                         capture_output=True, text=True, check=True).stdout
    funcs = {}
    cur = None
    total = 0
    for line in out.splitlines():
        m = FUNC.match(line)
        if m:
            cur = m.group(1)
            continue
        m = INSN.match(line)
        if not m or cur is None:
            continue
        total += 1
        mnem, ops = m.group(1), m.group(2)
        avx = (mnem.startswith("v") and mnem not in NOT_AVX) or AVX_REG.search(ops)
        if avx:
            funcs[cur] = funcs.get(cur, 0) + 1
    glibc = {f: n for f, n in funcs.items() if GLIBC_VARIANT.search(f)}
    other = {f: n for f, n in funcs.items() if f not in glibc}
    return total, glibc, other


def main():
    bad = False
    for path in sys.argv[1:]:
        total, glibc, other = scan(path)
        print(f"{path}: {total} instructions; AVX in {len(glibc)} glibc CPU-dispatched "
              f"functions ({sum(glibc.values())} instructions), in {len(other)} other functions")
        for f, n in sorted(other.items()):
            print(f"  OTHER {f}: {n}")
            bad = True
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
