#!/usr/bin/env python3
"""oracle_hashes.py ORACLE BUNDLE: what the bundle's programs should give,
computed by tests/reproducible_oracle.py (which shares nothing with the
compiler), as the SHA-256 a run record holds for each result. Prints JSON:

  values      the standard output of values.ysu (host_n inputs)
  kvalues     the nine buffers of kvalues.ysu (terms_n threads)
  kinline     the nine buffers of kinline.ysu (inline_n inputs from x.bin ...)
  scale       the buffer Y of scale.ysu, g(x, 2.5) for each x of terms.bin
  sum_big     the buffer OUT of sum_big.ysu, the exact total of terms.bin

kinline's inputs are checked to be the oracle's own inputs for i < inline_n
first, so its buffers are those of `values`.
"""
import hashlib
import importlib.util
import json
import struct
import sys

import numpy as np

spec = importlib.util.spec_from_file_location("oracle", sys.argv[1])
o = importlib.util.module_from_spec(spec)
spec.loader.exec_module(o)
b = sys.argv[2]
sizes = dict(l.split() for l in open(f"{b}/sizes.txt"))
host_n, inline_n, terms_n = (int(sizes[k]) for k in ("host_n", "inline_n", "terms_n"))
h = lambda data: hashlib.sha256(data).hexdigest()
out = {}
with np.errstate(all="ignore"):
    v = o.values(host_n)
    out["values"] = {"stdout_sha256": h("".join(f"{x}\n" for x in v).encode()), "stdout_bytes": len("".join(f"{x}\n" for x in v))}

    def buffers(n):
        v = o.values(n)
        fmt = ["<I"] * 4 + ["<i"] + ["<Q"] * 4
        bufs = [bytearray() for _ in range(9)]
        for i in range(n):
            for k in range(9):
                x = v[9 * i + k]
                if fmt[k] == "<Q":
                    x &= (1 << 64) - 1
                bufs[k] += struct.pack(fmt[k], x)
        return [h(bytes(x)) for x in bufs]

    out["kvalues"] = buffers(terms_n)
    # kinline's inputs are the oracle's for i < inline_n.
    names = ["x.bin", "y.bin", "k.bin", "xd.bin", "yd.bin"]
    files = [open(f"{b}/{n}", "rb").read() for n in names]
    for i in range(inline_n):
        z = [o.mix(5 * i + k) for k in range(5)]
        want = [
            struct.pack("<f", o.f32_of(z[0])) if not np.isnan(o.f32_of(z[0])) else None,
            struct.pack("<f", o.f32_of(z[1])) if not np.isnan(o.f32_of(z[1])) else None,
            struct.pack("<i", (z[2] & 255) - 128),
            struct.pack("<d", o.f64_of(z[3])) if not np.isnan(o.f64_of(z[3])) else None,
            struct.pack("<d", o.f64_of(z[4])) if not np.isnan(o.f64_of(z[4])) else None,
        ]
        widths = [4, 4, 4, 8, 8]
        for k in range(5):
            got = files[k][widths[k] * i : widths[k] * (i + 1)]
            if want[k] is None:
                # A NaN input: compare the bits the oracle made.
                bits = o.f32_of(z[k]) if widths[k] == 4 else o.f64_of(z[k])
                if got != bits.tobytes():
                    sys.exit(f"{names[k]}[{i}] is not the oracle's input")
            elif got != want[k]:
                sys.exit(f"{names[k]}[{i}] is not the oracle's input")
    out["kinline"] = buffers(inline_n)
    t = np.frombuffer(open(f"{b}/terms.bin", "rb").read(), dtype=np.float32)
    ys = bytearray()
    two5 = np.float32(2.5)
    tenth = np.float32(0.1)
    for x in t:
        a = np.float32(np.float32(x * tenth) + two5)
        ys += struct.pack("<I", o.bits32(np.float32(a / two5)))
    out["scale"] = h(bytes(ys))
    out["sum_big"] = h(struct.pack("<I", o.exact_sum(f"{b}/terms.bin")))
print(json.dumps(out, indent=1))
