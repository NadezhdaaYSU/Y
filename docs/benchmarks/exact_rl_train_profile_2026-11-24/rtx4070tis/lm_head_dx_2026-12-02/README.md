# The LM head's dX as one compiled call on `qmm`: speed, 2026-12-02

RTX 4070 Ti SUPER, torch 2.13.0+cu130, Triton 3.7.1. No game running before
any run.

## Where step 6's time went (88e67b6, `trace_step6_gaps_and_calls.txt`)

An nsys trace of step 6 of `profile_train.py` on the `rtx4070tis_fast2` dump
(`gaps.py`, `calls.py`): 57,549 kernels in 657.8 ms, the GPU idle for
155.9 ms. In the layers' compiled calls the host took longer than the GPU
(the backward: 399 ms of host time against 269 ms of GPU time over 168
calls), but only 95 ms of the backward's host time was in CUDA's launch
calls, the rest Python; and nsys slows the host, so without it (0.56 s for
step 6) the GPU is busy most of the step.

- **Inductor's C++ launcher** (`TORCHINDUCTOR_CPP_WRAPPER=1`, `cpp_wrapper/`):
  steps 2 to 9 (the sum of each step's minimum over two runs, after a
  fresh-cache warm-up, interleaved) 5.089 s against 5.153 s, 1.2% less, every
  step the record's. Its C++ build links only when torch is imported from a
  path without a space (both arms ran that way). Not adopted.
- **The LM head and the loss** took about 80 ms of GPU time: the eager
  multiplies, copies and casts over [tokens][151,936] in the head's forward
  and backward, the loss's rows (`_vocab_rows`), a cat of their float32
  gradients, and the head's dX: an eager multiply by the row scales, then
  `exact_product`'s quantizer, digit stack, pads and two K pieces of Y's
  int8 GEMM (`y_int8_mm`, 10.9 ms over 14 calls).

## The change

`Frozen.dx_base` on a GPU with compiled ops runs `_frozen_dx`, one compiled
call: dY * sw (the frozen weight's row scales), `q8`, and `qmm` on the
digits. `qmm` took K up to 131,040 (one digit: 127 * 127 * K below 2^31); a
two-digit operand's digits are smaller (|lo| <= 64, |hi| <= 16), so its
int32 sums hold to K = 264,208 (`qmm.max_k`; `proofs/ExactQmmSplit.v`,
`the_two_digit_accumulators_fit_int32`, and one more term can overflow), past
the vocabulary.

## The product alone (`lmhead_bench.py`, `lmhead_bench.txt`)

[n][151,936] gradients shaped like the loss's (P - onehot) * w, the old path
against the new, median of 20 calls, the same bits at every n:

| rows | before | one compiled call | |
|---|---|---|---|
| 64 | 1148 us | 644 us | 1.8x |
| 300 | 4897 us | 1689 us | 2.9x |
| 600 | 8704 us | 3460 us | 2.5x |

## In training

`profile_train.py` through `profile_train_ab.py` (the same script, importing
the package named by `AB_PKG` and printing its path) via `arm.sh`, steps 2 to
9, the sum of each step's minimum over two runs, each arm with its own
compile cache after a warm-up with an empty one; "head" is 88e67b6's
`python/` exported with `git archive` (with the `.ysu` sources its links
point at). Every step of every run gave the record's p(target), mismatch 0.

- **First version** (`run_lm.sh`: `warm_*`, `lm1`, `lm2` against `head1`,
  `head2`): every step faster but step 7, which took 1.64 to 1.86 s in all
  three runs, against 0.59 to 0.76 s. Triton's autotuner timed all fourteen
  tiles of `_qmm_kernel` at each new row count, and at K = 151,936 each
  tile runs for milliseconds: 1.0 to 2.9 s a count (`lmhead_tiles.txt`).
- **As committed:** past `MAX_K`, `_qmm` launches a fixed tile (32x64x128 up
  to 512 rows, 64x128x64 past them; timed in `lmhead_tiles.txt`, within 8% of
  the best tile at 64 rows and the best or within 4% elsewhere; any tile
  gives the same bits). `run_lm2.sh`: `tile1`, `tile2` against `head3`,
  `head4`: **4.703 s against 4.907 s, 4.2% less**, every step faster.

Runs of one arm differ by up to 4.5% here (`tile1` 4.703 s, `tile2`
4.924 s), so only the interleaved pairs are compared.

## Tried after: the dX's quantizer in the loss's rows (rejected)

`fused_head_rejected/`: the loss's 64-row compiled call (`_vocab_rows`) also
quantizing d * sw into `qmm`'s digit planes (`fused_head.patch`), so the
float32 gradient was never written, joined or read again; a test showed the
same adapters and p(target), p and l as the separate calls and the CPU over
three weighted steps. Measured the same way (`run.sh`: the same package,
`Y_EXACT_FUSED_HEAD=1` against `=0`): steps 2 to 9 4.827 s against 4.681 s,
3.1% MORE, slower at every step. Not traced; the likely reason: the
quantizer needs each row's maximum of |d * sw| before it can quantize, so in
one call the exact softmax's integers (the exp2 table, int64 arithmetic) are
computed again in more passes over the row, which would cost more than
writing the float32 gradient once and reading it twice (the MLP's table SiLU
recomputed in a two-pass quantizer lost the same way, 2026-11-27).
