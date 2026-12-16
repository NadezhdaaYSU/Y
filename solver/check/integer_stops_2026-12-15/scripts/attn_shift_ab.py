"""exact_decode_attention compiled by two compilers (argv: two .ptx files,
the first the baseline; more files after the benchmark path are further arms), timed in one process exactly as
docs/benchmarks/exact_attention_staging_2026-11-11/attn_ab.py times builds:
the same operands, output bits compared with the first's, L2-hot and cold,
without and with a mask, CUDA graphs, 15 shuffled rounds, minimum and median
(microseconds per call). Only the kernels' PTX text differs: each
TorchKernel's .ptx is replaced before its first launch."""
import os
import sys
import importlib.util

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("attn_ab", sys.argv[3])
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)
import torch
from y_lang.torch_interop import TorchKernel

major, minor = torch.cuda.get_device_capability()
src = open(os.path.join(os.path.dirname(sys.argv[1]), "exact_decode_attention.ysu")).read()
kerns = {}
arms = [("old", sys.argv[1]), ("new", sys.argv[2])] + [(f"arm{i}", a) for i, a in enumerate(sys.argv[4:], 3)]
for label, path in arms:
    k = TorchKernel(src, kernel_name="exact_decode_attention", target_sm=f"sm_{major}{minor}")
    k.ptx = open(path).read()
    kerns[label] = k
print("device", torch.cuda.get_device_name(0), "torch", torch.__version__, flush=True)
ab.warm()
shapes = {"0.5B": (32, 2, 7, 64), "7B": (32, 4, 7, 128)}
print("shape,T,cond," + ",".join(f"{l}_min_us,{l}_med_us" for l, _ in arms) + "," + ",".join(f"{l}_over_old_min" for l, _ in arms[1:]), flush=True)
for label, (B, NKV, rep, D) in shapes.items():
    for T in ab.TS_LIST:
        res = ab.bench(kerns, B, NKV, rep, D, T)
        for cond in sorted({c for _, c in res}, key=lambda c: ("cold" in c, "mask" in c)):
            o = res[("old", cond)]
            cols = [f"{res[(l, cond)][0]:.2f},{res[(l, cond)][1]:.2f}" for l, _ in arms]
            ratios = [f"{res[(l, cond)][0] / o[0]:.4f}" for l, _ in arms[1:]]
            print(f"{label},{T},{cond}," + ",".join(cols) + "," + ",".join(ratios), flush=True)
