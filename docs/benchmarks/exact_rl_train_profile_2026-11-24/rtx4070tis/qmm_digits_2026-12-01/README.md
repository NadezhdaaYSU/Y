# qmm's 12-bit operand as two int8 digit tensors: speed, 2026-12-01

`qmm` and `qmm_sum` multiply a 12-bit operand (a gradient) by an int8 one
on int8 tensor cores. The 12-bit values came as int16, and the kernel split
each tile into two int8 digits, lo = ((q + 64) & 127) - 64 and
hi = (q - lo) >> 7, in its main loop: for every tile of columns again
(14 times at N = 896). Now `qmm.digit_planes` splits them once, into two
int8 tensors, and the kernels load the digits. The digits are the same
(`proofs/ExactQmmSplit.v`: lo is ExactTrainArith's digit, hi its carry), so
the bits are.

## The kernel alone (`microbench.py`, `microbench.txt`)

RTX 4070 Ti SUPER, the backward's shapes (r = 16), median of 50 calls, the
two-digit kernel against `qmm_sum` at 5270059; the same bits on every shape:

| M | K | N | before | digits | |
|---|---|---|---|---|---|
| 512 | 4864 | 896 | 102.4 us | 66.6 us | 1.54x |
| 512 | 896 | 4864 | 116.7 us | 86.0 us | 1.36x |
| 512 | 896 | 1152 | 56.4 us | 41.7 us | 1.35x |
| 512 | 896 | 896 | 47.8 us | 34.8 us | 1.38x |
| 300 | 4864 | 896 | 82.0 us | 56.7 us | 1.45x |

## In training

`profile_train.py` on the `rtx4070tis_fast2` dump, steps 2 to 9, the sum of
each step's minimum, each arm with its own compile cache after a warm-up
with an empty one (`warm_*.txt`, not counted), interleaved; "head" is
5270059's `python/`, exported with `git archive` (with the `.ysu` sources
its links point at), the other arm the working tree; `Y_EXACT_GEMM=torch
Y_EXACT_KV_PACK=inplace Y_EXACT_ATTN=y Y_EXACT_V_INT8=1`; every step of every
run gave the record's p(target), mismatch 0.

- **First version, the digits stacked into one int8 [2][M][K] tensor:**
  5.837 s against head's 5.263 s (`planes3`, `planes4` against `head1`,
  `head2`), 10.9% MORE. In step 6's trace (`trace_stacked_vs_head.txt`) the
  products took 22.3 ms less, but Inductor computed the stacked digits in
  int32, wrote them, and copied them to int8 in another kernel (+50.0 ms,
  1,673 calls), and the MLP backward's quantizer kernel, which wrote the
  int32 digits, took +33.1 ms. (`planes1`, `planes2` ran before head's
  package could run, and are not compared.)
- **As committed, two int8 tensors, each cast where it is made:** 5.121 s
  against head's 5.281 s (`two1`, `two2` against `head3`, `head4`), **3.0%
  less**, less at every step.

Against stock bf16 (`../train_vs_stock_2026-12-01`, a session earlier the
same day, where exact took 5.048 s): head measured 4% to 5% slower in this
session, so the ratio is not restated here.
