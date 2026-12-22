# The PTX semantics on eleven GPUs, and kernels launched millions of times (2026-12-22)

## In short

- `proofs/PtxSubset.v` and `proofs/PtxBlock.v` say what `exact_pv`'s and the
  int8 GEMM's PTX does. They are trusted, not proved, and had been compared with
  one GPU, an RTX 4070 Ti SUPER. The same comparison now ran on ten rented ones,
  from a T4 to a B300: **every output byte of every case is the one Coq says**,
  on every card, compiled three ways.
- The semantics refuses a kernel with a race. It accepts the emitted GEMMs, so
  their answer may not depend on who is faster. They, and copies with one line
  changed that Coq also accepts, were launched **417,336,320 times**, many
  launches at once: **0 wrong answers**.
- 39 copies with one barrier, wait or commit removed or weakened are refused by
  Coq. All 39 were seen giving wrong answers on some card, so the refusals are
  not too strict here. But a test could easily have missed them:
  - 16 of the 39 were right in all 4,096 launches done one at a time, on
    every card.
  - The rarest was wrong once in 1,943,552 launches, on one card only.
  - One missing barrier (`g1_05`) was never wrong on the A100 and wrong in
    nearly every launch on a 4070 Ti SUPER, an A10, an L4 and an L40S.
- **A bug found and fixed**: Y wrote a PTX version that does not support the
  target for `sm_103` (the B300), `sm_88`, `sm_107`, `sm_110` and `sm_121`, so
  nothing it emitted for those cards assembled.
- **Not proved here**: anything. These are measurements. That every order of a
  launch gives one answer is the next proof (stage 3b).

## Why

The first check of the block semantics
([its record](../ptx_block_semantics_2026-12-22/README.md)) listed two things
that stay trusted: that a GPU does what the semantics says, compared on one GPU
only, and that a launch free of races behaves as if each step were one whole
step. The first asks for more kinds of GPU. The second asks for many launches at
once, since a rare order does not show in one.

## The GPUs

| Card | Family | Emitted for | Where |
| --- | --- | --- | --- |
| RTX 4070 Ti SUPER | Ada | `sm_89`, PTX 7.8 | at home |
| Tesla T4 | Turing | `sm_75`, PTX 6.3 | rented |
| A100 80GB PCIe | Ampere | `sm_80`, PTX 7.0 | rented |
| A10 | Ampere | `sm_86`, PTX 7.1 | rented |
| L4 | Ada | `sm_89`, PTX 7.8 | rented |
| L40S | Ada | `sm_89`, PTX 7.8 | rented |
| H100 80GB HBM3 | Hopper | `sm_90`, PTX 8.0 | rented |
| H200 | Hopper | `sm_90`, PTX 8.0 | rented |
| B200 | Blackwell | `sm_100`, PTX 8.7 | rented |
| B300 | Blackwell | `sm_103`, PTX 8.8 | rented |
| RTX PRO 6000 | Blackwell | `sm_120`, PTX 8.7 | rented |

The rented cards ran at Modal in containers with Python and numpy only
(`scripts/modal_gpus.py`); driver 620.70.10. The local card has driver
620.85.02 and also draws the desktop. A request for an "A100 40 GB" was answered
with an 80 GB PCIe card.

The compiler emits the same body for every family from `sm_80` up: only the
`.version` and `.target` lines differ. For each family the files were emitted
again, read into Coq again (Coq prints each back byte for byte), and `exact_pv`'s
bytes were compared with what Coq prints for that target. The T4's int8 GEMM is
another kernel (it has no `cp.async`), outside `PtxBlock.v`, so the T4 ran
`exact_pv` and its instructions only.

## The cases, on every card

`scripts/other_gpus.sh prepare` does everything but the GPU's part at home: the
kernels, the inputs, Coq's answers, and cubins from ptxas 13.5 (`-O3` and `-O0`,
for the card's own family). The card runs the cases with the driver's own
compiler and with both cubins and sends back what each kernel stored.
`other_gpus.sh judge` then compares that with Coq's answers, at home.

| Card | `exact_pv` cases that agree (JIT, O3, O0) | int8 GEMM cases that agree (JIT, O3, O0) |
| --- | --- | --- |
| RTX 4070 Ti SUPER | 379/379 379/379 379/379 | 398/398 398/398 398/398 |
| Tesla T4 | 379/379 379/379 379/379 | not run |
| A100 80GB PCIe | 379/379 379/379 379/379 | 398/398 398/398 398/398 |
| A10 | 379/379 379/379 379/379 | 398/398 398/398 398/398 |
| L4 | 379/379 379/379 379/379 | 398/398 398/398 398/398 |
| L40S | 379/379 379/379 379/379 | 398/398 398/398 398/398 |
| H100 80GB HBM3 | 379/379 379/379 379/379 | 398/398 398/398 398/398 |
| H200 | 379/379 379/379 379/379 | 398/398 398/398 398/398 |
| B200 | 379/379 379/379 379/379 | 398/398 398/398 398/398 |
| B300 | 379/379 379/379 379/379 | 398/398 398/398 398/398 |
| RTX PRO 6000 | 379/379 379/379 379/379 | 398/398 398/398 398/398 |

These are the cases of the two earlier records: 379 for `PtxSubset.v` (543,449
threads) and 398 for `PtxBlock.v` (1,402,848 threads, 57 of them whole GEMMs).
`raw/<card>/outputs.sha256` has one hash a mode over all output bytes: it is the
same on every card and in every mode.

## Many launches at once

`driver_block races` writes the kernels and `gpu_repeat.py` launches them:

- **The emitted GEMMs**: nine shapes and tiles, each on three grids (whole, K
  split over 2 blocks, K split over 3 for every tile): 27.
- **One line changed**: in four of them (2, 3 and 4 stages), every barrier, wait
  and commit is removed in turn, and each `wait_group n` becomes `n + 1`: 47.
  Coq's semantics runs each on the same launch and says accepted or refused. It
  accepts 8 (the last wait and the last barrier, after which nothing reads
  shared memory) and refuses 39.

Launches go out 1,024 at a time over 16 streams. Four sets of inputs take turns
and every output is reset first, so bytes left behind by an earlier launch are
wrong bytes. Each output is compared whole with the matrix product. Every kernel
ran for 12 s (emitted) or 8 s (changed) on a rented card, 6 s or 5 s on the local
one, after 4,096 launches one at a time.

| Card | Accepted by Coq: launches | Wrong | Refused: launches | Seen wrong, of 39 | Seen wrong one at a time |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4070 Ti SUPER | 43,513,856 | 0 | 46,621,696 | 39 | 23 |
| A100 80GB PCIe | 39,844,864 | 0 | 39,475,200 | 20 | 19 |
| A10 | 34,714,624 | 0 | 30,955,520 | 27 | 23 |
| L4 | 22,939,648 | 0 | 20,581,376 | 27 | 23 |
| L40S | 49,790,976 | 0 | 42,330,112 | 23 | 23 |
| H100 80GB HBM3 | 38,827,008 | 0 | 34,195,456 | 27 | 23 |
| H200 | 44,569,600 | 0 | 39,854,080 | 25 | 23 |
| B200 | 35,904,512 | 0 | 33,608,704 | 26 | 23 |
| B300 | 35,432,448 | 0 | 32,130,048 | 23 | 23 |
| RTX PRO 6000 | 71,798,784 | 0 | 67,655,680 | 23 | 23 |

Total: **417,336,320** launches of kernels Coq accepts, **0** wrong;
387,407,872 launches of the 39 it refuses.

### How often a refused kernel is wrong

The share of wrong launches with many at once. "(n alone)" is given where that
is 0 but some of the 4,096 single launches were wrong. The number in a name
counts the kernel's barriers, waits and commits from the top. `g1` is 64 x 32 x
128, `g3` 48 x 24 x 96, `g5` 128 x 128 x 160, `g6` 64 x 64 x 96.

| Kernel | RTX 4070 Ti SUPER | A100 80GB PCIe | A10 | L4 | L40S | H100 80GB HBM3 | H200 | B200 | B300 | RTX PRO 6000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `g1_01_no_commit` | all | 0 (4 alone) | all | all | all | all | all | all | all | all |
| `g1_02_no_commit` | all | 99.9% | all | all | all | all | all | all | all | all |
| `g1_03_no_commit` | all | 2.8% | all | all | all | all | all | 99.9% | all | all |
| `g1_04_no_wait_group` | all | 1 in 60,602 | all | all | all | all | all | 99.9% | all | all |
| `g1_04_wait_group_3_for_2` | all | 1 in 2,130 | all | all | all | 99.9% | all | 99.9% | all | all |
| `g1_05_no_barrier` | 99.9% | 0 | 99.8% | all | 99.9% | 25.3% | 20.9% | 28.6% | 1.4% | 96.5% |
| `g1_06_no_commit` | 1 in 1,688,576 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `g1_07_no_wait_group` | 1 in 168,038 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `g1_07_wait_group_3_for_2` | 1 in 420,352 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `g1_08_no_barrier` | 1 in 120,247 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `g3_01_no_commit` | all | 1 in 290 | all | all | all | all | all | 99.9% | all | all |
| `g3_02_no_commit` | 99.9% | 40.6% | all | all | all | all | all | 99.9% | all | all |
| `g3_03_no_commit` | all | 64.0% | all | all | all | all | all | all | all | all |
| `g3_04_no_wait_group` | all | 24.2% | all | all | 99.9% | all | all | all | all | all |
| `g3_04_wait_group_3_for_2` | 99.9% | 42.8% | all | all | all | all | all | 99.9% | all | all |
| `g3_05_no_barrier` | 74.9% | 0 | 94.0% | 50.0% | 75.0% | 1.3% | 2.8% | 26.1% | 34.9% | 54.4% |
| `g3_06_no_commit` | 1 in 323,243 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `g3_07_no_wait_group` | 1 in 975,360 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `g3_07_wait_group_3_for_2` | 1 in 1,943,552 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `g3_08_no_barrier` | 1 in 92,648 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `g5_01_no_commit` | all | 1 in 155 | all | all | all | 1 in 229 | 1 in 251 | 2.1% | 2.0% | all |
| `g5_02_no_commit` | all | 1 in 162 | all | all | all | 1 in 255 | 1 in 254 | 1.4% | 1 in 473 | all |
| `g5_03_no_wait_group` | all | 1 in 170 | all | all | all | 1 in 255 | 1 in 256 | 1 in 210 | 1 in 324 | all |
| `g5_03_wait_group_2_for_1` | all | 1 in 162 | all | all | all | 1 in 256 | 1 in 256 | 1 in 212 | 1 in 320 | all |
| `g5_04_no_barrier` | 99.9% | 0 | 99.9% | 99.9% | 99.9% | 8.5% | 8.1% | 7.2% | 6.3% | 99.9% |
| `g5_05_no_commit` | 1 in 4,757 | 0 | 0 | 1 in 15,990 | 0 | 1 in 15,095 | 1 in 58,880 | 0 | 0 | 0 |
| `g5_06_no_wait_group` | 1 in 10,286 | 0 | 0 | 1 in 25,472 | 0 | 1 in 15,019 | 1 in 45,363 | 0 | 0 | 0 |
| `g5_06_wait_group_2_for_1` | 1 in 5,657 | 1 in 82,505 | 0 | 1 in 72,021 | 0 | 1 in 22,756 | 0 | 0 | 0 | 0 |
| `g5_07_no_barrier` | 1 in 19,634 | 0 | 0 | 1 in 14,336 | 0 | 1 in 32,954 | 0 | 0 | 0 | 0 |
| `g6_01_no_commit` | all | all | all | all | all | all | all | all | 99.9% | all |
| `g6_02_no_commit` | 99.9% | 98.9% | all | all | all | all | all | all | 99.9% | all |
| `g6_03_no_commit` | all | all | all | all | all | all | all | 99.9% | 99.9% | all |
| `g6_04_no_wait_group` | all | 95.5% | all | all | all | all | all | all | 99.9% | all |
| `g6_04_wait_group_3_for_2` | 99.9% | 93.7% | all | all | all | 99.9% | all | all | 99.9% | all |
| `g6_05_no_barrier` | 43.9% | 0 | 1 in 340 | 3.2% | 1 in 548,864 | 15.2% | 13.6% | 7.0% | 7.0% | 12.9% |
| `g6_06_no_commit` | 1 in 63,539 | 0 | 1 in 4,167 | 0 | 0 | 0 | 0 | 1 in 186,982 | 0 | 0 |
| `g6_07_no_wait_group` | 1 in 50,094 | 0 | 1 in 3,596 | 0 | 0 | 0 | 0 | 1 in 310,955 | 0 | 0 |
| `g6_07_wait_group_3_for_2` | 1 in 43,220 | 0 | 1 in 5,615 | 0 | 0 | 0 | 0 | 1 in 944,128 | 0 | 0 |
| `g6_08_no_barrier` | 1 in 38,074 | 0 | 1 in 5,196 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

What this shows, and what it does not:

- **0 means not seen, not right.** Coq names the reason each has a race.
- The rare ones are the barrier, wait and commit **inside** the main loop. There
  the copy has nearly always landed long before it is read.
- They are not a cold start: none of the rare wrong answers came in a kernel's
  first 1,024 launches on the local card (`raw/rtx4070tis/repeat.tsv`).
- Eight kernels were seen wrong on the local card only. Why is not known. It is
  the only card that also draws a desktop, which may change the timing.
- A rate depends on what else runs on the GPU. These are for these launches, and
  the ones seen a few times only are rough.

## The PTX version bug

`ptx_version_for_sm` gives each target the lowest PTX version that supports it.
It had no line for the later parts of a family:

| Target | Y wrote | ptxas 13.5 needs at least |
| --- | --- | --- |
| `sm_103` (B300), `sm_121` | 8.7 | 8.8 |
| `sm_107` | 8.7 | 9.4 |
| `sm_88`, `sm_110` | 7.8 | 9.0 |

ptxas refuses such a file ("PTX .version 8.7 does not support .target sm_103"),
so this never gave a wrong answer. It is fixed in its own commit, and
`tests/ptx_portability.rs` now measures the floor for these five too.
The B300 above ran the fixed output.

My first B300 job used `sm_110`, on the guess that a B300 is that family. It is
`sm_103`; the driver refused every kernel of that job
(`raw/b300_wrong_target.txt`), and the job was repeated with the right one.

## Can these checks fail?

- A racing kernel whose verdict was edited to "accepted" makes `gpu_repeat.py`
  print BROKEN and exit 1.
- The 39 refused kernels are the control for the repeated launches: the same
  launches do show races.
- The deliberate breaks of the semantics are in the two earlier records.
- `tests/ptx_block_semantics_gpu.rs` now also runs a short version of the
  repeated launches: no accepted kernel may be wrong, and some refused one must
  be wrong in more than half of its launches.

## Limits

- Ten kinds of card is not every card, and one driver version ran on all rented
  ones. No AMD or Intel GPU is covered: this is PTX.
- Coq judged each changed kernel in one order of its launch. That one order is
  enough to find every race is not proved yet.
- The rented containers run under gVisor. The driver is NVIDIA's, but the
  timing of launches may differ from a plain machine.
- Correctness only. No speed is measured.

## Cost

Modal, 2026-12-22: USD 7.92 of the free monthly credit, by its own billing report,
the smoke test on two cards and the B300's failed job included.

## Suites

All suites except zk (it runs once after the last stage; the user said to leave
it for now), in a worktree of 51491b3 holding this change and the version fix,
with the GPU visible, Gappa on the PATH and `Y_REQUIRE_LEAN=1
Y_REQUIRE_GAPPA=1`, 2026-12-22 22:44:53 to 23:31:06. No game ran at the start;
Sober (Roblox) was started some time before 23:16 (`raw/suites/when`):

| Suite | Result |
| --- | --- |
| `cargo test` | 1,687 passed, 1 failed, 30 ignored |
| `cargo test -p y-gpu` | 8 passed, 1 ignored |
| `python/tests` | 268 OK |
| `python/y_lang/tests` | 204 OK |

The failure was `tests/proofs_are_checked.rs`
`every_path_a_proof_or_a_gate_cites_exists`: `tests/ptx_block_semantics_gpu.rs`
cites this README, which was not written yet.
After the suites started, only two comments in the Rust files, one word of
`other_gpus.sh`'s help, the documents and this record were written. Every test
that reads one of them then passed on the final files (`raw/suites/reruns.txt`,
Sober running): `proofs_are_checked` 8, `ptx_portability` 14, `ptx_block_semantics_gpu` 1, `source_surface` 6, `generated_files_are_ignored` 2, `committed_ptx_artifacts` 5, `ptx_coq_int8_gemm` 4, the library tests 289, `python/tests/test_proof_inventory.py` 4.

## Files

- `scripts/`: `other_gpus.sh`, `on_gpu.py`, `gpu_run.py`, `gpu_repeat.py`,
  `cubins.sh`, `run.sh`, `run_block.sh`, `driver.ml`, `driver_block.ml` (all from
  `tools/ptx_coq/`), `modal_gpus.py` (the rented part), `collect.py` and
  `table.py` (the tables), `commands.txt`, `suites.sh`.
- `raw/<card>/`: `log.txt` (what the card's run printed), `judge.txt` (the
  comparison with Coq), `gpu.txt` (device, driver, ptxas, cases run),
  `outputs.sha256`, `repeat.tsv` (per kernel: Coq's verdict, launches, wrong
  launches and words, wrong in the first batch, the single launches).
- `raw/summary.tsv`, `raw/races.tsv`: all cards side by side.
- `raw/when.txt`: times, and what else ran on the local GPU (no game).
- `raw/suites/`, `SHA256`. The PTX and the buffers are not kept; they come back
  from the scripts.
