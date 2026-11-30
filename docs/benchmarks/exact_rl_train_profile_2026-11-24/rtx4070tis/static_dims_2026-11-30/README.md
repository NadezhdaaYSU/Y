# The model's sizes static in the compiled layers: speed, 2026-11-30

Compiled training runs each decoder layer's forward and backward as one
graph each (`lora._LayerFn`), compiled with dynamic shapes so that a new
batch length does not compile again. That made every size a symbol, the
model's too (width, heads, head dim, rank, the intermediate width), and
Inductor's index arithmetic divided by those symbols and took remainders at
run time, for every element. The rotary backward and its `cat` into the
q/k/v gradient moved about 9 MB in 109 us a layer; alone it took 53 us, and
15.5 us with the head counts and head dim fixed (979 tokens, the same bits).

`lora._static` now marks the model's sizes static by position in the
layers' compiled calls (the last dim of each activation, the heads and head
dim of a [b][heads][T][d] tensor, every dim of the adapters, the frozen
weights and the norms' weights; the vocabulary of the loss rows), on fresh
views. Only the batch rows and lengths stay symbols. The graphs compiled are
the same in number as before: 13, 0, 0, 0, 0, 0, 2 over a tiny model's steps
of 3, 3, 1, 1, 2, 4 and 1 rows of 30, 30, 30, 26, 24, 17 and 41 tokens on
the layer path (15, 0, 0, 0, 0, 0, 1 on the per-module path).

## How it was measured

- RTX 4070 Ti SUPER, driver 620.73.04, torch 2.13.0+cu130, Triton 3.7.1.
  No game running before any run; nothing else on the GPU but the desktop.
- `profile_train.py` on the fast2 dump, `--steps 10`, with `Y_EXACT_GEMM=torch
  Y_EXACT_KV_PACK=inplace Y_EXACT_ATTN=y Y_EXACT_V_INT8=1`, through a copy
  that imports each arm's package and prints its path (checked).
- "static" is this commit's `python/`; "HEAD" its parent's (f187c2b), with
  its warm compile cache. "static" first ran once with an empty compile
  cache (not counted), then HEAD, static, HEAD, static. Raw outputs:
  `dyn3.txt`, `dyn4.txt` (HEAD), `pin1.txt`, `pin2.txt` (static).
- Earlier the same day, the same way: HEAD against `dynamic=None` for the
  same compiled calls (PyTorch's default: static until a size changes), the
  experiment that showed the sizes mattered. Raw outputs: `dyn1.txt`,
  `dyn2.txt` (HEAD), `none1.txt`, `none2.txt`.
- Kernel times: nsys of step 6 of each arm with its warm cache.

## Results

Best wall time of each step in seconds (2 runs each):

| step | tokens | static | HEAD beside it | `dynamic=None` | HEAD beside it |
|---|---|---|---|---|---|
| 2 | 3403 | 0.836 | 0.912 | 0.784 | 0.857 |
| 3 | 2687 | 0.704 | 0.763 | 0.660 | 0.723 |
| 4 | 3012 | 0.732 | 0.807 | 0.695 | 0.759 |
| 5 | 2507 | 0.608 | 0.666 | 0.574 | 0.629 |
| 6 | 2547 | 0.600 | 0.653 | 0.565 | 0.624 |
| 7 | 2974 | 0.625 | 0.680 | 0.592 | 0.641 |
| 8 | 3172 | 0.698 | 0.757 | 0.658 | 0.721 |
| 9 | 3269 | 0.641 | 0.696 | 0.603 | 0.657 |

Over steps 2 to 9 the best times sum to 5.444 s against HEAD's 5.934 s
beside it (8.3% less), every step faster; `dynamic=None` gave 5.131 s
against 5.611 s (8.6% less). HEAD measured 5.6% slower in the second session
than in the first; only arms run beside each other are compared. Every step
of every run, the warm-ups included, gave the record's p(target) with
mismatch 0.

Step 1, which compiles: 57.5 and 57.2 s with a warm cache against HEAD's
98.3 and 97.8 s beside it; 157.5 s with an empty cache, where HEAD took
263.9 s in `qmm_cols_2026-11-30/` earlier the same day. `dynamic=None`:
75.2 and 76.1 s warm, 253.7 s empty.

In the trace of step 6, the GPU's busy time is 535.4 ms (static) and
537.3 ms (`dynamic=None`) against 608.1 ms (HEAD): the backward 326.5 ms and
327.6 ms against 390.8 ms, the forward 157.6 ms and 157.6 ms against
163.7 ms.

## Why not `dynamic=None`

It gave the same GPU time but compiled every graph again at the first change
of a piece's rows and again of its length: 13, 0, 11, 11, 0, 0, 2 graphs over
the tiny model's steps above, where the T4 took 3 to 4 minutes for each whole
layer backward. Marking the token dims dynamic by their size instead still
compiled 9 and 7 graphs again: sizes collide (a piece of one row runs as 2
rows, and Qwen2.5-0.5B has 2 K/V heads). Marking by position does not. A mark
on a module's own tensor (a frozen weight, a norm's weight) rather than a
fresh view changed the guards of the forward graph that reads it through
the module, and compiled 4 graphs again at the second step.

## Same bits

The same operations compiled with fixed sizes: every step of the replay is
the record's, and the tests' compiled training is the CPU's.
`test_exact_lora.Recompiles`: the graphs per step on the plan above
(nothing new at a step of the same shapes, nor at pieces of one row), a
marked size is a guarded constant of a graph (a new width or head count
compiles again, a new length or row count does not; unmarked, the control,
a new width compiles nothing new), and a compiled step marks only sizes of the model. Each
of six mutants of the marks (a length marked, rows marked, nothing marked, a
module's own tensors marked) fails them and the unchanged control passes
(`static_mutants.py`, `mutants.txt`).
