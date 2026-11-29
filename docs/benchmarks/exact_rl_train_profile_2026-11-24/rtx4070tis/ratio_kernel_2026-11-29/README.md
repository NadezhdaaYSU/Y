# Training's backward P = p / l in the weights kernel: speed, 2026-11-29

`attn_weights_kernel.ratios` forms the softmax weights training's backward
reads, P = float32(float64(p) / max(float64(l), 1)), from each row's p in
registers and writes P as float32, never p. It divides once per row (1 / L)
and multiplies per element, with `norm_kernel`'s guard and float32 rounding
on the product's bits (proved in `proofs/ExactNormKernel.v`). Before
(0f80e6b), Inductor fused the softmax recompute and P into one kernel that
divided each element in float64, and wrote P as float64 for the three
kernels that read it.

## How it was measured

- RTX 4070 Ti SUPER, driver 620.73.04, torch 2.13.0+cu130, Triton 3.7.1.
  No game running before any run; nothing else on the GPU but the desktop.
- `profile_train.py` on the fast2 dump, `--steps 10`, with `Y_EXACT_GEMM=torch
  Y_EXACT_KV_PACK=inplace Y_EXACT_ATTN=y Y_EXACT_V_INT8=1`, through a copy
  that imports each arm's package and prints its path (both checked).
- "ratio" is this commit's `python/`, "HEAD" its parent's (0f80e6b). Each
  arm first ran once with an empty compile cache (not counted), then head1,
  ratio1, head2, ratio2, head3, ratio3, each with its own warm cache. Raw
  outputs: `head1.txt` to `head3.txt`, `ratio1.txt` to `ratio3.txt`.
- Kernel times: nsys of step 6 (CUDA trace, the step between
  cudaProfilerStart and Stop) of this commit, against the trace of the same
  step that `fold_kernel_2026-11-29/` took of its parent's code earlier the
  same day. `ratio_bench.py` times the kernel alone; `ratio_search.py` is the
  search that found the test's rows.

## Results

Wall time of each step in seconds, best and median of 3 runs:

| step | tokens | ratio best | ratio median | HEAD best | HEAD median |
|---|---|---|---|---|---|
| 2 | 3403 | 0.937 | 0.946 | 1.000 | 1.001 |
| 3 | 2687 | 0.790 | 0.801 | 0.822 | 0.824 |
| 4 | 3012 | 0.833 | 0.843 | 0.886 | 0.889 |
| 5 | 2507 | 0.689 | 0.695 | 0.706 | 0.707 |
| 6 | 2547 | 0.676 | 0.678 | 0.694 | 0.701 |
| 7 | 2974 | 0.703 | 0.708 | 0.714 | 0.718 |
| 8 | 3172 | 0.786 | 0.787 | 0.808 | 0.817 |
| 9 | 3269 | 0.725 | 0.725 | 0.733 | 0.738 |

Every step is faster at its best; over steps 2 to 9 the best times sum to
6.139 s against 6.363 s (3.5% less), the medians to 6.183 s against
6.395 s (3.3% less). Every step of every run, the warm-ups included, gave
the record's p(target) with mismatch 0.

In the trace of step 6, the GPU's busy time is 643.9 ms against 679.0 ms
and the span 712.1 ms against 755.0 ms. The backward's kernels take
387.8 ms against 419.0 ms: the two kernels that formed P (one for rows up to
128 keys, one for longer rows) took 38.2 ms, the ratio kernel takes 16.1 ms,
and the rest of the backward 9.1 ms less (its kernels now read P as float32
where they read float64; not attributed kernel by kernel). The forward is
unchanged (161.4 ms against 163.6 ms). Float64 glue is 89.4 ms against
135.3 ms.

## Notes

- HEAD's best times here sum to 6.363 s; the same code measured 6.177 s
  in `fold_kernel_2026-11-29/` earlier the same day. Only runs interleaved
  within one session are compared.
- `ratio_bench.py` (kernel alone, minimum of 5 rounds of 20 calls, causal
  masks; bits checked against the Python divide): R 14196, T 507: p kernel
  134 us, ratio kernel 183 us, the compiled float64 path 961 us; R 6132,
  T 438: 46, 78 and 417 us; R 13664, T 976: 260, 263 and 1750 us;
  R 1792, T 128: 17, 17 and 71 us. No row took the divide there.
- The guard: `ratio_search.py` over 3-key rows with large weights (seeds 2
  and 3, TOP_N 6) drew 1.65e11 elements and found 27 rows (23 distinct:
  at this range the draws repeat) where float32(p * (1 / L)) is not
  float32(p / L). In each, the first such element has p * (1 / L) on a
  float32 midpoint or one float64 step from it, so the kernel's guard
  (3 steps) sends it to the divide. The search counted with an earlier draft's
  guard of 8 steps (4.1e-8 of the elements). Rows whose other keys are tiny
  (seed 1, TOP_N 30) put 2^28 / (2^28 + k) near a midpoint for small k: that
  guard fired on 1.3e-3 of those elements, with no mismatch in 3.0e9.
- An earlier draft rounded with a float64 to float32 conversion and a guard
  of 8: 203 us at R 14196, T 507, against 183 us for the bit rounding kept.
