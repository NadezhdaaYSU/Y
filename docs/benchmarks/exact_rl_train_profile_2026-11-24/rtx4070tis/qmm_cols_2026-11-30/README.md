# dA and dB with their column quantizers in the product kernel: speed, 2026-11-30

LoRA's backward has two products summed over the tokens of a batch, for
every projection: dB = qmm(q8(dyc^T, 12), q8(u^T, 8)) and dA = qmm(q8(du^T,
12), q8(xf^T, 8)). Each quantizes one wide float32 operand ([tokens][N], N
up to 4864) by column. Compiled, that was two of Inductor's kernels per
product (a column maximum over the tokens, then a quantizer writing the
transposed integers) and the `qmm` product reading them back.

`qmm_cols` (python/y_lang/exact/qmm_cols.py) does each product in one
kernel: each program owns a strip of columns, takes their maxima over the
tokens in a first loop, then quantizes each tile in registers (q8's float32
formula) and multiplies it on int8 tensor cores with the narrow operand,
which `q8` quantizes beforehand ([r][tokens], tiny). The epilogue is
`qmm`'s, so the bits are `qmm`'s. `lora._exact_mm_tokens` calls it and
forms q8's checks from the kernel's column maxima, the same conditions in
the same order. For dB the kernel reads dy and multiplies by the LoRA scale
(a power of two) itself, so dyc = dy * scale is not written to memory.

## How it was measured

- RTX 4070 Ti SUPER, driver 620.73.04, torch 2.13.0+cu130, Triton 3.7.1.
  No game running before any run; nothing else on the GPU but the desktop.
- `profile_train.py` on the fast2 dump, `--steps 10`, with `Y_EXACT_GEMM=torch
  Y_EXACT_KV_PACK=inplace Y_EXACT_ATTN=y Y_EXACT_V_INT8=1`, through a copy
  that imports each arm's package and prints its path (both checked).
- "new" is this commit's `python/`, "HEAD" its parent's (c106342). Each arm
  first ran once with an empty compile cache (not counted), then head1, new1,
  head2, new2, head3, new3, each with its own warm cache. Raw outputs:
  `head1.txt` to `head3.txt`, `new1.txt` to `new3.txt`.
- Kernel times: nsys of step 6 (CUDA trace, the step between
  cudaProfilerStart and Stop) of each arm, with its warm cache, after the
  six runs, the same session.

## Results

Wall time of each step in seconds, best and median of 3 runs:

| step | tokens | new best | new median | HEAD best | HEAD median |
|---|---|---|---|---|---|
| 2 | 3403 | 0.869 | 0.892 | 0.930 | 0.969 |
| 3 | 2687 | 0.734 | 0.755 | 0.776 | 0.801 |
| 4 | 3012 | 0.759 | 0.791 | 0.809 | 0.847 |
| 5 | 2507 | 0.634 | 0.650 | 0.666 | 0.699 |
| 6 | 2547 | 0.617 | 0.634 | 0.659 | 0.681 |
| 7 | 2974 | 0.638 | 0.644 | 0.677 | 0.713 |
| 8 | 3172 | 0.714 | 0.716 | 0.757 | 0.794 |
| 9 | 3269 | 0.655 | 0.659 | 0.713 | 0.728 |

Every step is faster at its best; over steps 2 to 9 the best times sum to
5.620 s against 5.987 s (6.1% less), the medians to 5.741 s against
6.232 s (7.9% less). Every step of every run, the warm-ups included, gave
the record's p(target) with mismatch 0. The profiled step 10 launched
97,379 to 99,283 kernels against 103,980 to 105,675.

In the trace of step 6:

| | new | HEAD |
|---|---|---|
| kernels | 58,070 | 63,110 |
| GPU busy (sum of kernel times) | 608.1 ms | 655.9 ms |
| span, first kernel to last | 682.7 ms | 735.2 ms |
| backward phase | 390.8 ms, 44,829 kernels | 436.2 ms, 49,869 kernels |
| forward phase | 163.7 ms | 165.3 ms |
| Inductor's kernels in the layer backwards | 193.1 ms | 259.7 ms |
| `_cols_kernel` (1,680 calls) | 41.2 ms | |
| `_qmm_kernel` | 20.7 ms (2,184 calls) | 34.7 ms (3,864 calls) |
| `_qmm_sum_kernel` (833 calls) | 74.0 ms | 76.9 ms |

The new kernel takes 41.2 ms and replaces 66.6 ms of Inductor's kernels and
14.0 ms of `qmm` products.

## What did not help

- Quantizing dx's operand in registers too (the same idea for `qmm_sum`):
  dx's wide operand is read once per block of output columns, and as
  float32 that is twice the int16 copy's bytes. Measured alone (979 tokens,
  gate's shape, kernel time): du and dx in one kernel 291 us; du in its own
  kernel, then dx, 216 us, of which the dx kernel 164 us, where `qmm_sum`
  reading the int16 copy takes 116 us. Not used. dx's quantizers need the
  column maxima from the kernel that makes dy (its epilogue), not a
  second read.
- A separate kernel for the column maxima (atomic maxima into a buffer,
  then the product): about the same as the maxima loop inside the product
  kernel, which rereads its strip mostly from L2 (whole `_lora_backward`
  calls at 979 tokens, graph replay: 247 against 245 us for gate's shape,
  259 against 266 for down's, 112 against 110 for o's, 122 against 120 for
  qkv's). The one kernel was kept: no atomics, no zeroed buffer.
- The kernel takes q8's rounding as `softmax_kernel`'s add of 2^23 (proved,
  and Triton's interpreter runs it) rather than libdevice's `nearbyint`,
  which the interpreter lacks: alone, 28.9 us against 26.5 us at 979 tokens
  by 4864 columns.

## Same bits

`python/tests/test_exact_qmm_cols.py`: the kernel against `exact_product`
under Triton's interpreter on the CPU and on a GPU (and against `qmm` on the
GPU) on the training shapes, shapes off the tiles, an all-zero column, a
subnormal column maximum, values that round past the top, positive and
negative ties, power-of-two multipliers, both of the epilogue's float64
cases, and inf and NaN columns; `_exact_mm_tokens` against `_exact_mm` of
the transposes, results and check conditions element for element;
`_lora_backward` with it and without it; compiled training with it, without
it and on the per-module path, against the CPU's adapters and p(target)s.
`qmm_cols_mutants.py` changes one step at a time; every one of its 20
mutants fails the checks and the unchanged control passes (`mutants.txt`).
