# The Golay searches on the GPU (2026-12-24)

## In short

- The earlier record (`docs/verification/golay_rebuild_2026-12-23/`) found
  that Y's GPU code lacked a popcount, `!`, `break` and arrays. All four were
  added since: popcount, `!` and `break` in 7fb1b32 and arrays in the commit
  before this one. This record measures what they bought.
- **Elimination now runs on the GPU** (`tools/golay/golay_elim_gpu.ysu`). Its
  packed sums (a count plus a checksum of which pairs were found) equal the
  earlier record's at every even length from 4 to 70 and at 74, and every
  count is the known one. At 82 it found no pair, as known, in 3,007 s (50
  minutes).
- **Length 80, counted in full on the CPU**: 102,912 ordered pairs, the
  number in OEIS A208924. Borwein and Ferguson's search at 80 was restricted
  and their total came from theory, so this checks a number that was not
  counted directly before, as far as we found. It is a check, not new
  mathematics.
- **Speed depends on the length.** On the GPU, elimination was 5.9 to 9.0
  times faster than on 30 CPU processes at 50, 54, 58, 60 and 62, and slower
  at 48, 52, 56 and 64 (11 to 21 times slower at 48, 56 and 64). At 56 a few
  prefixes hold most of the work, and a launch takes as long as its slowest
  thread.
- **Popcount**: with `popcount_u64` the quad walk ran 1.3 to 1.5 times faster
  on the GPU than with the bit trick it replaced (three interleaved rounds,
  one compiler).
- **Length 100**: a line through the GPU's times at 58 to 82 predicts about
  25 days on this GPU. That is a model, not a measurement, and heavy prefixes
  like those at 56 (100 is also divisible by 4) could make it much longer.

## What changed in tools/golay

- `golay_bits.ysu`: `popc` is `popcount_u64` (one `popc.b64` on the GPU,
  `popcnt` on this CPU) instead of the bit trick (94 PTX lines with a 64-bit
  multiply per copy).
- `golay_elim.ysu`: every function is `@reproducible` (before `@unsafe`,
  which keeps the run-time index checks), so it compiles for the GPU too.
  Its header comment says so; nothing else changed in it.
- `golay_elim_gpu.ysu` (new): the kernel, one thread per prefix, as for the
  quad walk.
- `run_golay.py`: `elim gpu`, and `--launch-times T`, which prints every
  launch that took T seconds or more.
- `tests/golay_searches.rs`: elimination on the GPU at 4 to 32 must give the
  quad sums written in the test, and `--launch-times 0` must print each of
  the four launches of 64 prefixes run 16 at a time, with the sum unchanged.

The compiler is unchanged by this commit.

## Results

### The same bits

`scripts/compare.py` reads every raw file here and the earlier record's raw
files. For every length, every run here must give one packed sum, equal to
the earlier record's quad sum where that record has one (the quad walk,
elimination and the Python quad reference agree there), every count with a
known value must be that value, every run must reach every length it names
and exit 0, and every timed round must be there.

| n | ordered pairs | packed sum | runs here | earlier record |
| ---: | ---: | --- | ---: | --- |
| 4 | 32 | `5c1ff63300000004` | 2 | same |
| 6 | 0 | `0000000000000000` | 2 | same |
| 8 | 192 | `a7d6554f00000018` | 2 | same |
| 10 | 128 | `2ad6874700000010` | 2 | same |
| 12 | 0 | `0000000000000000` | 2 | same |
| 14 | 0 | `0000000000000000` | 2 | same |
| 16 | 1536 | `70ef8f8d000000c0` | 2 | same |
| 18 | 0 | `0000000000000000` | 2 | same |
| 20 | 1088 | `04aaf75900000088` | 2 | same |
| 22 | 0 | `0000000000000000` | 2 | same |
| 24 | 0 | `0000000000000000` | 2 | same |
| 26 | 64 | `76b0820000000008` | 2 | same |
| 28 | 0 | `0000000000000000` | 2 | same |
| 30 | 0 | `0000000000000000` | 2 | same |
| 32 | 15360 | `7b2cbd3c00000780` | 2 | same |
| 34 | 0 | `0000000000000000` | 2 | same |
| 36 | 0 | `0000000000000000` | 2 | same |
| 38 | 0 | `0000000000000000` | 2 | same |
| 40 | 9728 | `dbb404e6000004c0` | 7 | same |
| 42 | 0 | `0000000000000000` | 7 | same |
| 44 | 0 | `0000000000000000` | 7 | same |
| 46 | 0 | `0000000000000000` | 1 | same |
| 48 | 0 | `0000000000000000` | 4 | same |
| 50 | 0 | `0000000000000000` | 4 | same |
| 52 | 512 | `7b53197300000040` | 4 | same |
| 54 | 0 | `0000000000000000` | 4 | same |
| 56 | 0 | `0000000000000000` | 10 | same |
| 58 | 0 | `0000000000000000` | 4 | same |
| 60 | 0 | `0000000000000000` | 4 | same |
| 62 | 0 | `0000000000000000` | 4 | same |
| 64 | 184320 | `ee50287300005a00` | 4 | same |
| 66 | 0 | `0000000000000000` | 1 | same |
| 68 | 0 | `0000000000000000` | 1 | same |
| 70 | 0 | `0000000000000000` | 1 | same |
| 74 | 0 | `0000000000000000` | 1 | same |
| 80 | 102912 | `814a37ba00003240` | 1 | - |
| 82 | 0 | `0000000000000000` | 1 | - |

`raw/compare.txt`: 37 lengths, 22 runs, 106 results, 0 problems.

### Popcount: the quad walk on the GPU, before and after

Variant A is `tools/golay` as committed in ab47d5e (the bit trick); variant B
is this commit's (`popcount_u64`). Only `golay_bits.ysu` differs, and both
were compiled by the same compiler. Three rounds, in the order A B, B A, A B
(`raw/hv_gpu_ab.txt`); a time is the minimum over the rounds, every round
beside it.

| n | A min (s) | A rounds | B min (s) | B rounds | A / B |
| ---: | ---: | --- | ---: | --- | ---: |
| 40 | 7.46 | 8.36, 8.07, 7.46 | 5.66 | 5.68, 5.83, 5.66 | 1.32 |
| 42 | 1.92 | 1.92, 1.92, 1.92 | 1.43 | 1.44, 1.44, 1.43 | 1.34 |
| 44 | 44.59 | 44.59, 52.35, 47.46 | 29.27 | 29.57, 29.27, 29.92 | 1.52 |

What the change did to the kernel (`raw/shape.txt`, `ptxas -O3 -v`, sm_89):
PTX lines 3,077 to 2,197, 64-bit multiplies 22 to 12, `popc` 0 to 10,
registers 55 to 51, no spills either way.

### Elimination: 30 CPU processes against the GPU

Two rounds, in the order CPU GPU, GPU CPU (`raw/elim_cpu_gpu.txt`); the CPU
at depth 16 over 30 processes, the GPU at depth 20 (1,048,576 threads, one
launch).

| n | CPU min (s) | CPU rounds | GPU min (s) | GPU rounds | CPU / GPU |
| ---: | ---: | --- | ---: | --- | ---: |
| 48 | 0.33 | 0.33, 0.52 | 7.04 | 7.18, 7.04 | 0.05 |
| 50 | 0.23 | 0.23, 0.31 | 0.03 | 0.03, 0.03 | 7.67 |
| 52 | 0.50 | 0.50, 0.53 | 0.85 | 0.85, 0.85 | 0.59 |
| 54 | 0.99 | 0.99, 1.00 | 0.11 | 0.11, 0.12 | 9.00 |
| 56 | 3.04 | 3.04, 3.10 | 45.75 | 45.76, 45.75 | 0.07 |
| 58 | 4.10 | 4.10, 4.19 | 0.48 | 0.48, 0.48 | 8.54 |
| 60 | 8.37 | 8.37, 8.50 | 1.41 | 1.41, 1.41 | 5.94 |
| 62 | 17.73 | 17.73, 17.86 | 2.06 | 2.07, 2.06 | 8.61 |
| 64 | 45.10 | 45.10, 52.67 | 503.59 | 504.13, 503.59 | 0.09 |

The CPU times here are lower than in the earlier record (64: 45.10 s against
116.27 s there), whose runs shared the CPU with the run at 74.

Longer lengths, on the GPU only (`raw/elim_gpu_66_70.txt`,
`raw/elim_gpu_74.txt`, `raw/elim_gpu_82.txt`), beside the earlier record's
CPU times. Those CPU runs were not paired with these and ran at nice 15, the
one at 74 beside other work, so the last column is a rough guide only:

| n | GPU (s) | earlier record's CPU, 30 processes (s) | CPU / GPU |
| ---: | ---: | ---: | ---: |
| 66 | 9.11 | 73.02 | 8.0 |
| 68 | 31.24 | 158.29 | 5.1 |
| 70 | 38.41 | 313.74 | 8.2 |
| 74 | 165.50 | 1579.53 (shared the CPU) | 9.5 |
| 82 | 3006.93 | - | - |

### Why the GPU is slow at some lengths

The depth of the prefixes does not change the time at 56 (45.9 to 49.0 s
from depth 14 to 22, `raw/elim_gpu_56_depths.txt`), so more threads do not
help. Running 56 as 1,024 launches of 1,024 prefixes each
(`raw/elim_gpu_56_launches.txt`, 219.92 s in all) shows where the work is:
six launches took 12.7 to 45.9 s each, 159.8 s together, and the other 1,018
under 1 s each. The launch holding prefixes 0 to 1,023 took 45.9 s, the time
of the whole length in one launch. Below a prefix, once all of H is fixed, the
search tries each of the 2^f solutions V of the parity rows in turn (f free
unknowns), in one thread. Where some H leave many unknowns free, one GPU
thread does that alone, and one GPU thread is much slower than one CPU core.
That this is the cause, and not only where the time goes, is an inference
from the code; f was not counted.

Splitting that work (by the free bits of V, or by sending such prefixes to the
CPU) is not done.

## What length 100 would need now

The GPU times at 58, 62, 66, 70, 74 and 82 lie on one line in log scale:
each step of 2 in n multiplies the time by 2.07, and the line gives each of
the six within 2% (82: 3,036 s on the line, 3,006.93 s measured; the line
through the first five, drawn before 82 ran, gave 3,089 s, 3% off). At 60 and 68
the times sat 1.4 and 1.7 times above the line. The line predicts **about 25
days for 100** on this GPU, and about 35 to 42 days with the factor of 60 and
68. That is a model, not a measurement, and it can be far off: 100 is
divisible by 4, the case where Borwein and Ferguson found H with many free V,
and at 48, 52, 56 and 64, also divisible by 4, the GPU lost to the CPU (at
56 because a few prefixes held the work), while at 60 and 68 it won. If 100
is like 56, the time is set by its slowest prefixes, which this model does
not see. For comparison, the
earlier record's line through CPU times at 66 to 70 gave about 200 days.

So the GPU brings 100 from months to weeks at best. What could bring it to
days (none of it done): splitting the work below a heavy prefix over many
threads, or running such prefixes on the CPU beside the GPU; more of Borwein
and Ferguson's symmetry; and measuring a sample of the prefixes at 100
before trusting any line.

## Can the checks fail?

`scripts/controls.sh` changes one thing in a copy of `raw/` and asks
`compare.py` again, six times: a GPU sum at 64 in one round, the count at 80,
the last round of the quad walk taken away, a run that did not exit 0, the
sum at 40 in one run, a length taken out of a run. Each is reported and
`compare.py` exits 1 (`raw/compare_control.txt`). The searches' own controls
(one-line changes that must give wrong counts) are in
`tests/golay_searches.rs`, as in the earlier record.

## Machine and what was running

- AMD Ryzen 9 9950X (16 cores, 32 threads), 46 GB; NVIDIA GeForce RTX 4070 Ti
  SUPER, driver 620.85.02; Linux 7.3.10 (CachyOS).
- The compiler built from this commit's sources (the commit before it, as
  this one changes no compiler source), rustc 1.97.1, Python 3.14.10, numpy
  2.5.1, ptxas 13.5.
- No game was running at any note in the raw files (each run notes Sober and
  Steam before and after, with the GPU's clock, temperature and power).
- The CPU was shared with the long CPU searches at nice 15: the last 2
  processes of the run at 80 until 02:45, then the 30 processes of the run at
  82 (each note counts the processes at nice 15). The runs here had priority.
  The GPU runs need one CPU core, which they had. The second CPU round of
  elimination ran beside the run at 82 and was slower than the first (64:
  52.67 s against 45.10 s); the tables use the minimum.
- When each ran, 2026-12-24: the depth sweep about 02:27 to 02:31;
  `elim_gpu_4_46`, `hv_gpu_B_4_38`, `hv_gpu_ab` and `elim_cpu_gpu` 02:31 to
  02:58; `elim_gpu_66_70` 03:05; `elim_gpu_56_launches` 03:10 to 03:14;
  `elim_gpu_74` 03:14 to 03:17; `elim_gpu_82` 03:17:42 to 04:07:49. Length 80 ran from 2026-12-23
  22:49:39 to 02:45:09.

## Not done

- No proof of any search. The evidence is agreement between methods, CPU and
  GPU, the Python references of the earlier record and the published counts.
- The work at the slow lengths is not split, so the GPU loses there.
- The CPU result at 82 was not in when this was committed (it will be added
  later).
- Length 100 and above.

## Files

- `raw/elim_gpu_4_46.txt`: elimination on the GPU, 4 to 46.
- `raw/hv_gpu_B_4_38.txt`: the quad walk (B) on the GPU, 4 to 38.
- `raw/hv_gpu_ab.txt`: the quad walk, A and B, three rounds at 40 to 44.
- `raw/elim_cpu_gpu.txt`: elimination, CPU and GPU, two rounds at 48 to 64.
- `raw/elim_gpu_66_70.txt`, `raw/elim_gpu_74.txt`, `raw/elim_gpu_82.txt`:
  longer lengths on the GPU.
- `raw/elim_gpu_56_depths.txt`: 56 at depths 14 to 22 (result lines only).
- `raw/elim_gpu_56_launches.txt`: 56 in 1,024 launches, with the slow ones.
- `raw/elim_cpu_80.txt`: length 80 on 30 processes (result lines only).
- `raw/shape.txt`: PTX counts and `ptxas -v` of the three kernels. No PTX is
  kept.
- `raw/compare.txt`, `raw/compare_control.txt`: the check and its controls.
- `raw/suites/`: the test suites (below).
- `scripts/run.sh`: every command, from the repository root.
- `scripts/compare.py`, `scripts/controls.sh`, `scripts/shape.sh`.
- `SHA256`: hashes of every file here.

## Suites

All suites except zk (it runs once after the last stage; the user said to leave
it for now), run once for this commit and the one before it (arrays in GPU
code), in a worktree of 7fb1b32 holding both, with the GPU visible, Gappa on
the PATH and `Y_REQUIRE_LEAN=1 Y_REQUIRE_GAPPA=1`, new files marked with
`git add -N` first, 2026-12-24 04:10:09 to 05:10:38 (`raw/suites/when`). The
length 82 search ran beside them the whole time (30 processes at nice 15); no
game was seen.

| Suite | Result |
| --- | --- |
| `cargo test` | 1,706 passed, 6 failed, 30 ignored |
| `cargo test -p y-gpu` | 8 passed, 1 ignored |
| `python/tests` | 268 OK |
| `python/y_lang/tests` | 204 OK |

The 6 failures were the tests of `tests/lean_bridge.rs` that need Lean. The
worktree had no built Lean library (`proofs/lean/.lake` is not tracked; the
earlier worktrees had a copy, this one did not), and `Y_REQUIRE_LEAN=1` makes
that a failure, not a skip. With the library copied in, `tests/lean_bridge.rs`
passed 7 of 7 on the same build, 05:11:30 to 05:16:59
(`raw/suites/lean_bridge_rerun.txt`). So every test has passed on these
sources, though not all in one run.

After the suites only this section, `raw/suites/` and `SHA256` were written.
The tests that read them passed again on the final files
(`raw/suites/reruns.txt`). `raw/suites/python_tests.txt` leaves out torch's
recompile log and says how many lines that is.
