# The attention fold in the weights kernel: speed, 2026-11-29

`attn_weights_kernel.folded` forms `kv.fold_scale_into_weights` on each row
in registers and writes the int32 weights W, the row scales and l, never p.
Before, Inductor wrote p (int64), read it twice (the row maximum of p sv,
then W) and divided 2^28 / safe once per element in float64.

## How it was measured

- RTX 4070 Ti SUPER, driver 620.73.04, torch 2.13.0+cu130, Triton 3.7.1.
  Nothing else on the GPU.
- `profile_train.py` on the fast2 dump, `--steps 10`, with `Y_EXACT_GEMM=torch
  Y_EXACT_KV_PACK=inplace Y_EXACT_ATTN=y Y_EXACT_V_INT8=1`, through a copy
  that imports each arm's package and prints its path (both checked).
- "fold" is this commit's `python/`, "HEAD" its parent's (2f6c6bc). Order:
  head1, fold1, head2, fold2, head3, fold3, each arm with its own warm
  compile cache. Raw outputs: `fold1.txt` to `fold3.txt`, `head1.txt` to
  `head3.txt`.
- Kernel times: nsys of step 6 (CUDA trace, the step between
  cudaProfilerStart and Stop), and `fold_bench.py` for the kernel alone.

## Results

Wall time of each step in seconds, best and median of 3 runs:

| step | tokens | fold best | fold median | HEAD best | HEAD median |
|---|---|---|---|---|---|
| 2 | 3403 | 0.968 | 0.981 | 0.993 | 1.002 |
| 3 | 2687 | 0.793 | 0.815 | 0.809 | 0.810 |
| 4 | 3012 | 0.857 | 0.860 | 0.878 | 0.882 |
| 5 | 2507 | 0.680 | 0.684 | 0.691 | 0.691 |
| 6 | 2547 | 0.679 | 0.684 | 0.687 | 0.688 |
| 7 | 2974 | 0.695 | 0.696 | 0.705 | 0.705 |
| 8 | 3172 | 0.791 | 0.792 | 0.803 | 0.808 |
| 9 | 3269 | 0.714 | 0.716 | 0.725 | 0.725 |

Every step is faster at its best; over steps 2 to 9 the best times sum to
6.177 s against 6.291 s (1.8% less), the medians to 6.228 s against
6.311 s (1.3% less). Every step of every run gave the record's p(target)
with mismatch 0.

In the trace of step 6 the attention weights and fold took 25.8 ms of GPU
time in the one kernel, against 36.9 ms in three (the weights kernel 7.8 ms,
Inductor's row maximum 11.7 ms and its W kernel 17.4 ms).

## Notes

- The first version of the fold, with float64 max, clamp and a two-add
  rounding, took as long as the kernels it replaced (35.9 ms in the trace;
  wall time 3.622 s against HEAD's 3.616 s over steps 3, 5, 6, 7 and 9).
  Triton compiles a float64 max or min to a float64 compare, which runs on
  the same 1/64-rate unit as the arithmetic. The kept version takes the row
  maximum as an integer maximum of the bits and rounds by one add of 2^52,
  reading the integer from the bits (proofs/ExactFoldKernel.v).
- `fold_bench.py` (kernel alone, minimum of 5 rounds of 20 calls, causal
  masks): R 14196, T 507: p kernel 158 us, fold kernel 283 us; R 6132,
  T 438: 47 us and 124 us; R 13664, T 976: 277 us and 428 us.
