# The affine Golay search (2026-12-24)

## In short

- **A new search, `tools/golay/golay_aff.ysu`**, written in Y, for the CPU
  and the GPU. It walks the same tree as elimination
  (`golay_elim.ysu`), but keeps the solutions V of the parity rows as an
  affine set, so a new row costs a few parities instead of a reduction
  against every row. On the GPU, a prefix that does too much work gives up
  and runs again, deeper or cut into slices of its V and sign solutions.
- **The same pairs.** Its packed sums (a count plus a checksum of which
  pairs were found) equal the earlier records' at every even length from 4
  to 70 (8 runs each: GPU and CPU, two rounds of each search), at 74 and at
  82. Every count is the known one. 72 and 76 ran for the first time here:
  no pair, as the theorem says (both have a prime factor 3 mod 4).
- **Faster on the GPU, most of all where elimination was slow.** In two
  interleaved rounds against elimination on the GPU, it was 14 to 31 times
  faster at 48, 56 and 64 (64: 16.22 s against 504.33 s), 1.8 to 3.7 times
  faster at 40, 54, 58, 62, 66, 68 and 70, 1.37 times at 60, and level at 52.
  On 30 CPU processes it was 1.0 to 4.2 times faster (70: 63.99 s against
  268.32 s).
- **Length 82** on the GPU: no pair, as known, in 698 s and 735 s (two
  runs), against 3,007 s for elimination on the GPU in the earlier record
  (not paired with these). The earlier record's run of elimination at 82 on
  30 CPU processes also finished: no pair, in 21,847 s (6.1 hours, at nice
  15, beside other work).
- **Length 100: about 5 days on this GPU, if heavy pieces are rare.** On 8
  chunks of 2^20 prefixes the new search was 5.2 to 5.5 times faster than
  elimination, with the same sums. 64 random chunks took 0.364 to 0.404 s
  each; times the number of chunks that is 4.72 days. A line through the GPU
  times at 66 to 82 gives 3.49 days. Both are models. Two patterned chunks
  took 100 s and 69 s (about 250 times a typical chunk) and finished; how
  many such chunks length 100 has is not known.

## What changed

- `tools/golay/golay_aff.ysu` (new): the search. `golay_aff_cpu.ysu` (new)
  runs it natively; `golay_aff_gpu.ysu` (new) is its GPU kernel, one thread
  per prefix and slice, `@reproducible`.
- `tools/golay/run_golay.py`: method `aff`, and three options for it on the
  GPU: `--budget B` (the work after which a thread gives up), `--split K`
  (how a prefix that gave up is run again) and `--prefixes A:B` (run only
  prefixes A to B-1 of one length and print that part's packed sum, so a
  long length can run in pieces). A part run now says that it compared no
  count, instead of "all as known".
- `tools/golay/README.md`: the new search, and which search to use where.
- `tests/golay_searches.rs`: the new search at small lengths (below).

The compiler is unchanged.

## How the search works

The walk over H, the long rows (shifts below n/2, fixed by a prefix of H)
and the short rows (fixed only by all of H) are elimination's. What
changes is how the solutions V of the rows so far are kept: as
x = V0 ^ (any XOR of N_0 .. N_{f-1}), with f free choices. A row is a
condition on those choices: its parity against each N_i and against V0,
f + 1 popcounts. If it meets no N_i, it is always true or never. Otherwise
the highest N_i it meets, P, removes one choice: V0 gets P if the row is
false at V0, every other N_i the row meets gets P, and the last N moves
into P's slot. Taking the walk back undoes the row from two words kept per
depth. At a complete H, the short rows are applied to a copy, and each of
the 2^g solutions V goes to the signs, as in elimination.

At length 100 a complete H has about 45 long rows in 49 unknowns, so about
4 choices stay free, and most H fail after about 4.5 short rows. That is
why a row cheaper than a reduction pays.

### Splitting heavy work on the GPU

A work item is a prefix and a slice s of 2^(kvb + ksb): the slice takes the
V whose lowest kv = min(kvb, g) choice bits equal the low part of s, and,
for each such V, the sign words whose lowest ks = min(ksb, gs) free bits
equal the high part. So every (H, V, S) lies in exactly one slice. Each item
counts its work, 8 units per V and 1 per sign word tested, and gives up past
the budget (default 2^16). The units are counted, not timed, so the result
does not depend on the machine. A prefix that gave up runs again:

1. as its 2^K children (K = `--split`, default 6), down to subtrees of 16
   complete H;
2. then in 2^K times as many V slices or sign slices, whichever cost more;
3. past 2^22 slices (the launch size), with 16 times the budget, while the
   budget stays below 2^30; past that it stops with a message.

A slice walks its prefix's whole subtree again, so slicing costs repeated
walks; at 72 the last round, 2,359,296 slices of 9 prefixes, took 43 of the
81 s.

## Results

### The same bits

`scripts/compare.py` reads every raw file here and the raw files of the two
earlier records (`docs/verification/golay_rebuild_2026-12-23/`,
`docs/verification/golay_gpu_2026-12-24/`). Every run here must give one
packed sum per length, equal to the earlier records' quad walk and
elimination sum where they have one; every count with a known value must be
that value; every run must reach every length it names and exit 0; the parts
of length 64 must cover its prefixes once and add up to the whole; the
length-100 sample must hold every chunk it names, with equal sums from both
searches on the paired ones; and every timed round must be there.

| n | ordered pairs | packed sum | runs here | earlier records |
| ---: | ---: | --- | ---: | --- |
| 4 | 32 | `5c1ff63300000004` | 8 | same |
| 6 | 0 | `0000000000000000` | 8 | same |
| 8 | 192 | `a7d6554f00000018` | 8 | same |
| 10 | 128 | `2ad6874700000010` | 8 | same |
| 12 | 0 | `0000000000000000` | 8 | same |
| 14 | 0 | `0000000000000000` | 8 | same |
| 16 | 1536 | `70ef8f8d000000c0` | 8 | same |
| 18 | 0 | `0000000000000000` | 8 | same |
| 20 | 1088 | `04aaf75900000088` | 8 | same |
| 22 | 0 | `0000000000000000` | 8 | same |
| 24 | 0 | `0000000000000000` | 8 | same |
| 26 | 64 | `76b0820000000008` | 8 | same |
| 28 | 0 | `0000000000000000` | 8 | same |
| 30 | 0 | `0000000000000000` | 8 | same |
| 32 | 15360 | `7b2cbd3c00000780` | 8 | same |
| 34 | 0 | `0000000000000000` | 8 | same |
| 36 | 0 | `0000000000000000` | 8 | same |
| 38 | 0 | `0000000000000000` | 8 | same |
| 40 | 9728 | `dbb404e6000004c0` | 8 | same |
| 42 | 0 | `0000000000000000` | 8 | same |
| 44 | 0 | `0000000000000000` | 8 | same |
| 46 | 0 | `0000000000000000` | 8 | same |
| 48 | 0 | `0000000000000000` | 8 | same |
| 50 | 0 | `0000000000000000` | 8 | same |
| 52 | 512 | `7b53197300000040` | 8 | same |
| 54 | 0 | `0000000000000000` | 8 | same |
| 56 | 0 | `0000000000000000` | 8 | same |
| 58 | 0 | `0000000000000000` | 8 | same |
| 60 | 0 | `0000000000000000` | 8 | same |
| 62 | 0 | `0000000000000000` | 8 | same |
| 64 | 184320 | `ee50287300005a00` | 8 | same |
| 66 | 0 | `0000000000000000` | 8 | same |
| 68 | 0 | `0000000000000000` | 8 | same |
| 70 | 0 | `0000000000000000` | 8 | same |
| 72 | 0 | `0000000000000000` | 1 | - |
| 74 | 0 | `0000000000000000` | 1 | same |
| 76 | 0 | `0000000000000000` | 1 | - |
| 82 | 0 | `0000000000000000` | 3 | same |

`raw/compare.txt`: 38 lengths, 15 runs, 278 results, 3 parts, 0 problems.
The "runs here" at 4 to 70 are 4 of elimination and 4 of the new search;
at 82, two runs of the new search on the GPU and elimination on the CPU.

### On the GPU: elimination against the new search

Two rounds, in the order new, elimination; elimination, new
(`raw/aff_elim_gpu.txt`), at depth 20 (1,048,576 threads), every length from
4 to 70 in each run. A time is the minimum over the rounds, every round
beside it. Below 40 every time is under 0.06 s.

| n | elim min (s) | elim rounds | new min (s) | new rounds | elim / new |
| ---: | ---: | --- | ---: | --- | ---: |
| 40 | 0.53 | 0.53, 0.54 | 0.29 | 0.31, 0.29 | 1.83 |
| 42 | 0.01 | 0.01, 0.01 | 0.01 | 0.01, 0.02 | 1.00 |
| 44 | 0.02 | 0.02, 0.02 | 0.03 | 0.03, 0.03 | 0.67 |
| 46 | 0.01 | 0.01, 0.01 | 0.01 | 0.01, 0.01 | 1.00 |
| 48 | 7.06 | 7.06, 7.18 | 0.47 | 0.47, 0.47 | 15.02 |
| 50 | 0.03 | 0.03, 0.03 | 0.03 | 0.03, 0.03 | 1.00 |
| 52 | 0.85 | 0.85, 0.87 | 0.85 | 0.85, 0.85 | 1.00 |
| 54 | 0.11 | 0.11, 0.11 | 0.05 | 0.05, 0.05 | 2.20 |
| 56 | 45.86 | 45.86, 46.78 | 3.21 | 3.23, 3.21 | 14.29 |
| 58 | 0.48 | 0.48, 0.50 | 0.17 | 0.17, 0.17 | 2.82 |
| 60 | 1.40 | 1.40, 1.47 | 1.02 | 1.02, 1.02 | 1.37 |
| 62 | 2.05 | 2.05, 2.16 | 0.66 | 0.67, 0.66 | 3.11 |
| 64 | 504.33 | 504.33, 513.14 | 16.22 | 16.30, 16.22 | 31.09 |
| 66 | 9.19 | 9.21, 9.19 | 3.27 | 3.29, 3.27 | 2.81 |
| 68 | 31.81 | 32.06, 31.81 | 12.23 | 12.26, 12.23 | 2.60 |
| 70 | 39.06 | 39.93, 39.06 | 10.64 | 10.70, 10.64 | 3.67 |

Times of 0.01 to 0.03 s are at the timer's resolution here; their ratios
mean nothing.

### On 30 CPU processes: elimination against the new search

The same, natively, at depth 16 over 30 processes (`raw/aff_elim_cpu.txt`).
The CPU rounds ran after the GPU rounds, not interleaved with them.

| n | elim min (s) | elim rounds | new min (s) | new rounds | elim / new |
| ---: | ---: | --- | ---: | --- | ---: |
| 40 | 0.02 | 0.02, 0.02 | 0.02 | 0.02, 0.02 | 1.00 |
| 42 | 0.01 | 0.01, 0.01 | 0.01 | 0.01, 0.01 | 1.00 |
| 44 | 0.03 | 0.03, 0.03 | 0.01 | 0.01, 0.01 | 3.00 |
| 46 | 0.06 | 0.06, 0.06 | 0.02 | 0.02, 0.02 | 3.00 |
| 48 | 0.29 | 0.36, 0.29 | 0.28 | 0.28, 0.30 | 1.04 |
| 50 | 0.23 | 0.25, 0.23 | 0.09 | 0.09, 0.09 | 2.56 |
| 52 | 0.51 | 0.54, 0.51 | 0.20 | 0.20, 0.21 | 2.55 |
| 54 | 0.99 | 1.06, 0.99 | 0.35 | 0.35, 0.37 | 2.83 |
| 56 | 3.11 | 3.26, 3.11 | 1.85 | 1.85, 1.95 | 1.68 |
| 58 | 4.16 | 4.39, 4.16 | 1.40 | 1.40, 1.47 | 2.97 |
| 60 | 8.51 | 8.89, 8.51 | 2.82 | 2.82, 2.95 | 3.02 |
| 62 | 17.39 | 18.03, 17.39 | 5.56 | 5.56, 5.92 | 3.13 |
| 64 | 54.87 | 56.87, 54.87 | 31.46 | 31.46, 32.88 | 1.74 |
| 66 | 72.90 | 76.13, 72.90 | 22.65 | 22.65, 23.67 | 3.22 |
| 68 | 154.69 | 158.03, 154.69 | 46.45 | 46.45, 47.63 | 3.33 |
| 70 | 268.32 | 268.32, 283.21 | 63.99 | 65.75, 63.99 | 4.19 |

### GPU or CPU for the new search

From the two tables (not interleaved with each other): the GPU was faster
at 54 and at every length from 58 to 70 (58: 8.2 times, 62: 8.4 times, 70:
6.0 times, 64: 1.9 times), the CPU at 48, 52 and 56 (56: 1.85 s against
3.21 s), all three divisible by 4.

### Longer lengths on the GPU

| n | time (s) | launches | where the time went |
| ---: | ---: | ---: | --- |
| 72 | 81.00 | 6 | first launch 23.93 s; then 152,095 prefixes at depth 26, 113,545 at depth 31, 4,247 of those in slices, the last 9 in 2^6 V x 2^12 sign slices (43.41 s) |
| 74 | 45.76 | 4 | first launch 44.98 s |
| 76 | 93.12 | 5 | first launch 91.13 s |
| 82 | 735.13 | 5 | first launch 733.30 s |
| 82 (first run) | 698.23 | 5 | first launch 696.47 s |

(`raw/aff_gpu_72_76.txt`, `raw/aff_gpu_82.txt`, `raw/aff_gpu_82_first.txt`;
the splits of each are on its result line.) The earlier record's times for
elimination on the GPU, not paired with these: 74: 165.50 s, 82:
3,006.93 s. The second run at 82 was 5% slower than the first; no game was
running at either, and what else used the GPU then was not recorded beyond
the notes.

### Parts

Length 64 at depth 20 in three parts (`--prefixes`, `raw/aff_gpu_64_parts.txt`):

| prefixes | count | packed sum | time (s) |
| --- | ---: | --- | ---: |
| 0 to 299999 | 61440 | `812df18700001e00` | 10.79 |
| 300000 to 699999 | 92160 | `f744579e00002d00` | 11.70 |
| 700000 to 1048575 | 30720 | `75dddf4e00000f00` | 10.48 |

They add up to 184,320 pairs and `ee50287300005a00`, the sum of the whole
length.

### What the kernels compile to

`raw/shape.txt` (`ptxas -O3 -v`, sm_89): elimination 77 registers, 2,080
bytes of stack, no spills; the new search 88 registers, 3,136 bytes of
stack (seven arrays of the thread's own), no spills, and 77 index checks
that can stop the kernel (its functions are `@unsafe`, which keeps them).

## Length 100

`scripts/sample_aff.py` cut the 2^40 prefixes of depth 40 into 2^20 chunks
of 2^20 prefixes and drew 64 chunks with seed 1 (`raw/sample100.txt`):

- The first 8 ran as elimination, new, elimination, new: the same sum each
  time, and elimination took 5.23 to 5.51 times as long (minimum of two
  each).
- The new search took 0.364 to 0.404 s per chunk, mean 0.389 s, and found
  no pair. Times the 2^20 chunks: **4.72 days**, a model. It does not see
  heavy chunks the sample missed.
- A line through the GPU times at 66, 70, 74 and 82 (1.97 times per step of
  2; through the minimum times) gives 3.49 days, a second model. It leaves
  out 72, whose heavy pieces took most of its time.
- Four patterned chunks (the chunk number is h_20 .. h_39): all 0 took
  99.95 s, its last prefix needing the budget raised twice by 16 (to 2^24)
  and slices of 2^12 V x 2^6 signs; h_k = 1 at even k took 69.29 s, split
  the same way; at odd k 0.39 s and all 1 0.35 s. None held a pair.

So the bulk of length 100 is about 5 days on this GPU, and heavy chunks add
an unknown amount. The sample bounds their share only loosely: 64 chunks
with none heavy does not rule out a few percent of them. At 74, 76 and 82
the work after the first launch was 0.25 to 2% of the time; at 72, divisible
by 8, it was 70%. 100 is divisible by 4 but not by 8. A full run would go in
`--prefixes` parts, which can stop and resume.

## Can the checks fail?

`scripts/controls.sh` changes one thing in a copy of `raw/` and asks
`compare.py` again, ten times: the new search's sum at 64 in its second GPU
round, a count at 52, the last CPU round taken away, a run that did not exit
0, the first run at 82 without its last line, a length taken out of a run,
the sum of a part, a part taken away, an extra chunk at 100 that did not
finish, and a drawn chunk taken away. Each is reported and `compare.py`
exits 1 (`raw/compare_control.txt`).

`tests/golay_searches.rs` (5 tests) runs the new search natively at 4 to 44
against elimination and the sums written in the test, in four ways of
slicing at 4 to 32, and on the GPU at 4 to 32 with the default budget and
with budget 400 (which must split some prefixes deeper, some into V slices
and some into sign slices), plus two parts of length 20 that must add up.
Five planted bugs, each run in 2^2 V x 2^3 sign slices, must each get some
count wrong at 4 to 26, and each does: a row false at V0 that does not move
V0, an undo that does not put P back, a V slice and a sign slice that each
also take the next slice's work, and the walk over V choices starting at
choice 0. A sixth planted bug, an undo that does not move the last free word
back, changed no count: in this walk every row is added just after a new
unit word is put on top, and every undo is followed by dropping the top
word, which is the word that line moves. So that line does nothing here;
`aff_undo` keeps it so that it undoes `aff_add` in general, and the test now
asks that the sums stay the same without it.

## Machine and what was running

- AMD Ryzen 9 9950X (16 cores, 32 threads), 46 GB; NVIDIA GeForce RTX 4070 Ti
  SUPER, driver 620.85.02; Linux 7.3.10 (CachyOS).
- The compiler built from this commit's sources (no compiler source changed
  since a3d80f9), rustc 1.97.1, Python 3.14.10, numpy 2.5.1, ptxas 13.5.
- No game was running at any note (each run notes Sober and Steam before and
  after, with the GPU's clock, temperature, power and load). Chromium,
  Discord and VS Code were open, and some notes taken between runs show the
  GPU 22 to 51% busy at idle clocks, which is them. No long search ran
  beside these (the notes count 0 processes at nice 15). From 18:40 the
  computer may also have been in light use, so the CPU rounds and the runs
  after them may have shared the machine.
- When each ran, 2026-12-24: `aff_gpu_82_first` 18:00:40 to 18:12:19 (before
  `scripts/run.sh`); the GPU rounds 18:14:21 to 18:37:39; the CPU rounds
  18:37:39 to 19:04:12; 72 to 76 19:04:12 to 19:07:53; 82 19:07:53 to
  19:20:09; the parts 19:20:09 to 19:20:43; the sample at 100 19:20:43 to
  19:24:36. The elimination run at 82 on the CPU ended at 08:49:24 (the
  machine was restarted later that day).

## Not done

- No proof of any search. The evidence is agreement between methods, CPU and
  GPU, the Python references of the first record and the published counts.
- Length 100 itself, and a count of its heavy chunks.
- A check by another method at the middle lengths (for example periodic
  pairs with compression and spectrum tests, as Đoković and Kotsireas do),
  which would test the count independently of the quad method.

## Files

- `raw/aff_elim_gpu.txt`, `raw/aff_elim_cpu.txt`: both searches, two rounds,
  on the GPU and on 30 processes, every length 4 to 70.
- `raw/aff_gpu_72_76.txt`, `raw/aff_gpu_82.txt`: longer lengths, with every
  launch of a second or more.
- `raw/aff_gpu_82_first.txt`: the first run at 82 (its own notes; no exit
  line, so the check asks for its "all as known").
- `raw/aff_gpu_64_parts.txt`: 64 in three parts.
- `raw/sample100.txt`: the sample at 100.
- `raw/elim_cpu_82.txt`: elimination at 82 on 30 CPU processes, from the
  first record's run (result line and end time only).
- `raw/shape.txt`: `ptxas -v` of the two kernels. No PTX is kept.
- `raw/compare.txt`, `raw/compare_control.txt`: the check and its controls.
- `raw/suites/`: the test suites (below).
- `scripts/run.sh`: every command, from the repository root.
- `scripts/compare.py`, `scripts/controls.sh`, `scripts/shape.sh`,
  `scripts/sample_aff.py`.
- `SHA256`: hashes of every file here.

## Suites

All suites except zk (it runs once after the last stage; the user said to
leave it for now), run once for this commit in a worktree of a3d80f9 holding
only this change, with the GPU visible, Gappa on the PATH and
`Y_REQUIRE_LEAN=1 Y_REQUIRE_GAPPA=1`, new files marked with `git add -N`
first, 2026-12-24 19:28:53 to 20:29:12 (`raw/suites/when`). No long search
ran beside them. Sober (Roblox) was running at every note from 20:04 on
(not at 19:29).

| Suite | Result |
| --- | --- |
| `cargo test` | 1,713 passed, 0 failed, 30 ignored |
| `cargo test -p y-gpu` | 8 passed, 1 ignored |
| `python/tests` | 268 OK |
| `python/y_lang/tests` | 204 OK |

After the suites only this section, `raw/suites/` and `SHA256` were written.
The tests that read the repository's files passed again on the final files
(`raw/suites/reruns.txt`). `raw/suites/python_tests.txt` leaves out torch's
recompile log and says how many lines that is; local paths in the logs are
written as `<repo>`, `<home>` and `<tmp>`.
