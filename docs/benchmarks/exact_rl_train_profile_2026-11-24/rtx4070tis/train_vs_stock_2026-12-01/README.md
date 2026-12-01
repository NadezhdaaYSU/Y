# Exact training against stock bf16, and the norm kernel in training: 2026-12-01

## What was measured

Training only: the ten RL steps of the `rtx4070tis_fast2` run
(`docs/benchmark_data/exact_rl_vs_stock/rtx4070tis_fast2/exact_a.pt`: each
step's prompts, sampled tokens and pieces), replayed by

- **exact**: `profile_train.py` through `profile_train_ab.py` (which imports
  the repository's `python/` and prints its path), Y at c0800d1, with
  `Y_EXACT_GEMM=torch Y_EXACT_KV_PACK=inplace Y_EXACT_ATTN=y Y_EXACT_V_INT8=1`;
  "base" as is, "norm" with `Y_EXACT_NORM=triton` (the norms through
  `norm_kernel`, the same bits as the formula);
- **stock**: `tools/exact_rl_stock_speed.py --arms train_compile,train_eager
  --rounds 2`, the stock Qwen2.5-0.5B-Instruct in bf16 with the same LoRA
  adapters on the same pieces: `train_compile` is its fastest (compiled),
  `train_eager` eager.

## How

- RTX 4070 Ti SUPER, driver 620.73.04, torch 2.13.0+cu130, Triton 3.7.1,
  transformers 5.15.0. No game running before any run.
- Each exact arm with its own compile cache, first run once with an empty
  one (`warm_base.txt`, `warm_norm.txt`, not counted). Then, interleaved:
  `base1`, `norm1`, `norm2`, `base2`. The two stock runs between them failed:
  their CPU-side compile cannot link from a path with a space, so they ran
  again through a link without one (`stock_rerun.sh`): `stock1`, `base3`,
  `stock2`, the same session. Scripts: `run.sh`, `arm.sh`, `stock_rerun.sh`;
  summary: `summary.py` -> `summary.txt`.
- Step 1 compiles, and the exact runs profile step 10; the sums below are
  over steps 2 to 9, of each step's minimum over the runs.

## Results

| seconds | steps 2-9 | steps 4-9 |
|---|---|---|
| stock, compiled bf16 (`train_compile`) | 2.535 | 1.824 |
| stock, eager bf16 (`train_eager`) | 3.228 | 2.322 |
| exact | 5.189 | 3.731 |
| exact with the norm kernel | 5.048 | 3.638 |

- Exact takes **2.05x** the time of compiled bf16 (1.61x eager bf16); with
  the norm kernel **1.99x** (1.56x).
- The norm kernel: 2.7% less over steps 2-9, less at every step.
- Every step of every exact run, the warm-ups included, gave the record's
  p(target), mismatch 0.
- Stock's compiled training over steps 4-9 is 1.824 s here and 1.824 s in
  the 2026-11-24 run (`exact_rl_vs_stock_2026-11-23/rtx4070tis_fast2`).

## Against the 2026-11-24 figure

That run put exact training at 3.38x compiled bf16 (0.998 s against 0.295 s
a step, steps 4-10). Its exact figure is the trainer's time inside the full
RL run, between sampling steps; this one is a replay of the same pieces with
nothing else running. The code changed between them too (whole-layer calls,
grouped checks, fused attention weights and dA/dB products, static model
sizes), each measured only against its parent. The two methods are not
separated here, so the change from 3.38x to 2.05x is not all the code's.
The full RL run at the current code is not measured.

## The change

Training's norms take `norm_kernel` by default on a GPU
(`lora._module_forward`, `lora.NORM_KERNEL`, `Y_EXACT_LORA_NORM=0` to keep
the formula); serving keeps its own opt-in switch (`Y_EXACT_NORM`), since
no decode has shown the kernel faster (`model.py`: it adds kernels to the
0.5B forward that cannot fuse with their neighbours). Measured above as the "norm" arm,
which reached the kernel through `Y_EXACT_NORM`: the same computation.
