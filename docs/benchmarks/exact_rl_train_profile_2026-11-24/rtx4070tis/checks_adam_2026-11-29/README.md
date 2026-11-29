# Grouped checks and a compiled Adam: speed, 2026-11-29

Two changes to compiled exact training:

1. Each compiled graph ors its check conditions per message inside the
   graph (`lora._grouped`): one 0-d flag for each distinct message. Before,
   a layer's graph returned every condition as its own tensor, 27,411 in a
   training step, and `reduce_checks` joined them in a Python loop at the
   step's end while the GPU waited (about 70 ms idle in a 0.84 s step, nsys,
   2026-11-28).
2. Adam's update is one compiled call (`train_lm.adam_update` through
   `lora._run`), where it was about 90 eager kernels over the adapters'
   8 M float64 values (34 ms of the same step).

## How it was measured

- RTX 4070 Ti SUPER, driver 620.73.04, torch 2.13.0+cu130, Triton 3.7.1.
  Nothing else on the GPU.
- `profile_train.py` on the fast2 dump (`exact_a.pt`, `exact_a.json`),
  `--steps 10`, with `Y_EXACT_GEMM=torch Y_EXACT_KV_PACK=inplace
  Y_EXACT_ATTN=y Y_EXACT_V_INT8=1`.
- "new" is this commit's `python/`, "old" its parent's (8c7ceca).
  `profile_train.py` puts the repo's own `python/` first on `sys.path`, so
  setting `PYTHONPATH` runs the same code in both arms. These runs used a
  copy whose line 20 takes the package's directory from an environment
  variable and which prints the path it imported; every run printed its
  arm's path.
- Order: new1, old1, new2, old2, old3, new3, pw1, old4, new4. Run 1 of
  each arm started with an empty compile cache; runs 2 to 4 used that
  arm's own cache.
- Raw outputs: `new1.txt` to `new4.txt`, `old1.txt` to `old4.txt`,
  `pw1.txt`.

## Results

Wall time of each step in seconds, best and median of 4 runs:

| step | tokens | new best | new median | old best | old median | pointwise packing (1 run) |
|---|---|---|---|---|---|---|
| 2 | 3403 | 0.995 | 1.067 | 1.109 | 1.657 | 1.014 |
| 3 | 2687 | 0.818 | 0.861 | 0.884 | 0.992 | 0.996 |
| 4 | 3012 | 0.886 | 0.911 | 0.922 | 1.524 | 0.908 |
| 5 | 2507 | 0.704 | 0.728 | 0.746 | 0.792 | 0.738 |
| 6 | 2547 | 0.693 | 0.705 | 0.750 | 0.838 | 0.710 |
| 7 | 2974 | 0.723 | 0.730 | 0.770 | 0.847 | 0.882 |
| 8 | 3172 | 0.806 | 0.819 | 0.885 | 1.404 | 0.832 |
| 9 | 3269 | 0.729 | 0.740 | 0.793 | 0.851 | 0.748 |

Over steps 3, 5, 6, 7 and 9, the sum of the best times is 3.667 s new
against 3.943 s old (7.0% less), and the sum of the medians 3.764 s against
4.321 s (12.9% less). Every step of every run gave the record's p(target)
with mismatch 0.

## Notes

- The old code's warm runs took about 0.6 s more at steps 2, 4 and 8 (and
  old1 at step 6). Its fresh run did not, and the cause is not known, so
  those steps are left out of the sums.
- Step 10 is the profiled step and is not a training time. Its new shape
  buckets start Triton's autotuning of `_qmm_kernel` and `_qmm_sum_kernel`
  in both arms: about 23,000 extra launches, each after a 256 MB fill
  (`FillFunctor<int>`), about 10 s. Autotune results are not kept between
  processes.
- The new code launches about 21,000 more kernels in the profiled step
  (new4 104,813 against old4 83,397, with about the same autotuning: 22,721
  against 22,406 fills). They are the small `any` and `stack` reductions of
  the grouping, one per condition.
- `pw1.txt` is the new code with Inductor's `combo_kernels` and
  `combo_kernels_pointwise_only` on: 45 compiled files held packed kernels,
  and it was no faster. With `combo_kernels` alone the compile fails here
  ("Dynamic shape on reduction dimension is not supported"), since the
  graphs are compiled with dynamic token counts.
