# Products as factors, on 499 QF_BV problems, 2026-12-06

`bvblast.ysu` of the commit that adds this record (`keys`) against that of
commit 234ce4a (`head`). `keys` adds three rules to the word-level rules
(described in `solver/README.md`, "Products as factors"):

- **Keys:** at widths up to 64, a product of two terms that are not
  constants, and a `bvshl` by a term that is not a constant, get a key: a
  coefficient mod 2^w and the sorted factors and shift amounts. Terms with
  one key are equal, and the first one made stands for the rest. The term
  kept is the one as written, so nothing is blasted differently; equal
  terms only merge.
- **Stand-ins:** a factor or amount `~s`, with `s` a sum, is entered in a
  key as the sum `-s - 1`.
- **Absorption:** `y | (x & y)` and `y & (x | y)` are `y`, either way
  round.

Four runs:

1. **Blasting:** each of 499 files blasted by both builds; the CNF's size,
   and the sha256 of the CNF and of the map (`blast_pair.py`,
   `sizes.csv`).
2. **Solving the 9 files whose CNF became tiny**, with `keys`
   (`solve.py`, `small9_60s.csv`, `small9.log`).
3. **Solving all 15 files whose CNF changed**, with both builds, three
   rounds (`solve.py`, `changed15_*.csv`).
4. **Breaks:** 40 deliberate breaks of the new code, one at a time, against
   `tests/bvblast.rs` (`breaks.py`, `breaks.txt`).

`summarize.py` prints every number below from the CSVs.

## Setup

- **Problems:** `sizes_list.txt`, 499 files of SMT-COMP 2026's 2,540
  QF_BV problems: the 344 of `../qf_bv_rules_2026-12-05/files_344.txt`
  (300 at random and the 51 that 6f5f3b7 lost to Bitwuzla) and the 237
  that ours-3 left unsolved in the fair race (`../qf_bv_gap_2026-12-06/`),
  82 in both.
- **Programs:** built with `target/release/Y FILE.ysu -o NAME`.
  `bvblast.ysu`: this commit's and 234ce4a's. `cdcl.ysu` and
  `lrat_check.ysu`: those of 234ce4a, for both builds. CaDiCaL 3.1.0 built
  from its source. z3 5.0.0.
- **Limits:** blasting: 60 s of wall clock and 8 GB (a systemd scope with
  `MemoryMax=8G` and no swap), `nice 10`, one at a time on CPU 31.
  Solving: as in the fair race and the gap record (`solve.py` is that
  record's `step1.py` with one change: the CPUs of each slot can be given
  in `CPUS`): 60 s of wall clock for bvblast and cdcl together, 6 GB,
  `nice 10`; every UNSAT proof checked by `lrat_check`, every model read
  back through the map and checked by z3 on the original file; when ours
  does not answer, CaDiCaL on our CNF with the time left.
- **Machine:** AMD Ryzen 9 9950X (16 cores, 32 threads; CPU i and i+16
  share a core), 48 GB, Linux 7.3.6 (CachyOS), Python 3.14.
- **When (UTC+3), and what ran alongside:** 2026-12-06. The blasting run
  (22:33:01 to 22:38:14) and the solving of the 9 (22:40) ran on CPU 31
  while CaDiCaL ran on CPUs 0 to 15 for the step 2 record of
  `../qf_bv_gap_2026-12-06/`; CPU 31 shares a core with CPU 15. Sizes
  and answers do not depend on that; the times of those two runs may.
  The tests and the breaks also ran on CPU 31, at `nice 19`. No game was
  running (`pgrep -x sober`, `pgrep -x steam`).

## Blasting: 499 files

- One file, `20230221-oisc-gurtner/AND-NESTED-32-32-src-sp-not-excluded`,
  ran out of 8 GB with both builds (as in the gap record, with and
  without the rules).
- 483 files: the same CNF and the same map, byte for byte.
- 15 files: the CNF changed. 14 are smaller, 1 larger:

| file | head: variables, clauses | keys: variables, clauses |
|---|---:|---:|
| Noetzli bv-term-small-rw_1309 | 6,325 / 22,002 | 65 / 2 |
| Noetzli bv-term-small-rw_1422 | 6,064 / 20,776 | 65 / 2 |
| Noetzli bv-term-small-rw_1432 | 6,130 / 21,002 | 65 / 2 |
| Noetzli bv-term-small-rw_1468 | 6,164 / 21,107 | 65 / 2 |
| Noetzli bv-term-small-rw_1474 | 6,325 / 22,002 | 65 / 2 |
| Noetzli bv-term-small-rw_1518 | 6,164 / 21,107 | 65 / 2 |
| Noetzli bv-term-small-rw_426 | 5,794 / 19,173 | 65 / 2 |
| Noetzli bv-term-small-rw_672 | 5,683 / 18,836 | 65 / 2 |
| wienand-cav2008 commute08 | 2,050 / 6,779 | 1,345 / 4,394 |
| float/newton.4.1.i | 64,805 / 259,825 | 64,793 / 259,789 |
| float/newton.6.3.i | 194,119 / 778,501 | 194,083 / 778,393 |
| float/sqrt.c.15 | 865,156 / 3,893,518 | 865,124 / 3,893,422 |
| float/sin2.c.75 | 3,605,343 / 16,479,720 | 3,605,193 / 16,479,270 |
| float/sin2.c.125 | 6,005,545 / 27,453,674 | 6,005,295 / 27,452,924 |
| float/gaussian.c.175 | 4,320,129 / 16,366,960 | 4,320,130 / 16,366,964 |

In the 8 Noetzli files the assertion is false before anything is blasted:
the CNF is the clauses `1 0` and `-1 0`. (With a map, as here, the bits
of every declared constant get variables, so the header says 65.) In the 6 float files only
absorption changed anything: in the terms after the rules (`-smt`), the
products and shifts are the same with both builds, and 1 to 125 `bvand`
and as many `bvor` terms are gone (newton.4.1.i 6, newton.6.3.i 18,
sqrt.c.15 16, sin2.c.75 75, sin2.c.125 125, gaussian.c.175 1). In
gaussian.c.175 that one absorption, two 1-bit terms fewer, gives one
variable and 4 clauses more; why is not known yet. It is not the
stand-ins: with them turned off the file is the same size.

In all, over the 498 files both builds blasted: 0.99960 of the variables
and 0.99968 of the clauses. The slowest blast took 26.95 s (one at a time
on CPU 31, beside the step 2 run).

## Solving the 9 files whose CNF became tiny

With `keys`, all 9 are UNSAT in at most 0.023 s, and all 9 proofs pass
`lrat_check`. With `head` (the gap record, `step1_60s.csv`) all 9 ran out
of 60 s, as ours did in the fair race. Six of the 9 have status `unknown`
in the benchmark set; every solver in the fair race that answered any of
the 9 said UNSAT (Bitwuzla and Bitwuzla-MachBV answered all 9).

## Solving the 15 files whose CNF changed

Both builds on all 15 files, three rounds, each round `head` then `keys`
(`changed15_{head,keys}_r{1,2,3}.csv`, `changed15_run.log`), with
`solve.py` as above, 4 files at a time, each slot on 4 physical cores of
its own (CPUs 4k to 4k+3). 2026-12-07 (UTC+3), 16:52:21 to 17:15:22, on
an otherwise quiet machine (it had just been restarted; alongside, only
short commands reading or writing files). No game was running at the
start.

Every round gave the same answers. No answer is wrong: every UNSAT proof
passed `lrat_check`, every model passed z3 on the original file, and no
answer disagrees with a file's status or with the fair race's solvers.

| file | status | `head`: ours (median of 3) | `keys`: ours (median of 3) |
|---|---|---|---|
| 8 Noetzli files | unsat or unknown | out of 60 s | UNSAT in at most 0.04 s |
| wienand Commute/commute08.sf | unsat | out of 60 s | UNSAT in 0.01 s |
| float/newton.4.1.i | sat | SAT in 16.96 s | SAT in 3.29 s |
| float/sqrt.c.15 | sat | SAT in 53.07 s | SAT in 48.82 s |
| float/sin2.c.125 | unknown | SAT in 7.22 s | SAT in 7.33 s |
| float/newton.6.3.i | sat | out of 60 s | out of 60 s |
| float/gaussian.c.175 | sat | out of 6 GB at 55.2 to 57.0 s | out of 60 s |
| float/sin2.c.75 | unknown | out of 6 GB at 17.6 to 20.9 s | out of 6 GB at 22.7 to 23.5 s |

- **Answered:** `head` 3 of the 15, `keys` 12. The 9 gained are the 9
  above.
- **Times** of the 3 both answer: newton.4.1.i 5.2 times faster (6
  `bvand` and 6 `bvor` terms fewer, the same products); sqrt.c.15 8%
  faster; sin2.c.125 the same. These are one search each, and a CNF that
  differs by a few clauses can change the search a lot, so this says
  little about the rules in general.
- **The 3 left:** `cdcl` of 234ce4a ran out of 6 GB on sin2.c.75 with
  both builds and on gaussian.c.175 with `head`. That is its memory leak,
  not the CNF: on `head`'s CNFs of these two files the fixed `cdcl` peaks
  at 4.06 and 3.68 GiB in 60 s, against 10 GiB (killed) and 7.31 GiB
  (`../qf_bv_memory_2026-12-07/`). CaDiCaL, given the time
  left on our CNF, answered newton.6.3.i SAT in 12.0 to 12.7 s on `keys`'
  CNF and ran out of time on `head`'s in every round: a CNF only 36
  variables and 108 clauses smaller, so this too is one search, not a
  measure of the rules.

## Breaks

40 breaks, each one piece of text replaced in `bvblast.ysu`, every test of
`tests/bvblast.rs` run, the file put back byte for byte (checked).
`breaks.py` holds each break; `breaks.txt` the runs, in order:

1. **First pass** (22:04), the first 25 breaks against the tests as they
   were then: 14 failed them, 11 did not. One of the 11 was unsound: B25
   read a factor `x + c` as the scaled term `x` (so `(x + 1) y` had the
   key of `x y`), and no test had such a factor. Tests were added for 5
   of the 11 (B3, B8, B16, B19, B25): the cases `(x + 1) y is not x y`
   and `(x + 1) << u is not x << u`, a random change "a constant added to
   a factor", and size cases that each need its piece of code.
2. **All 40** (22:16), against those tests: 31 fail them, 9 do not.
3. **Again** (22:31 and 22:34), after size cases were added for 3 of the
   9: absorption with the absorbed term as the first argument (B29), and
   a product and a shift that are 0 by their coefficients alone (B13,
   B21). These 3 now fail; B20 still passes, as it must (below).

The control (`head`, commit 234ce4a's `bvblast.ysu`) fails
`products_as_factors_stay_small` each time: the tests see the change.

So 34 of the 40 fail the tests. The 6 left cannot make an answer wrong:

- B7, no cap on a key's entries: only time (a key of n entries is sorted
  in n^2 steps).
- B9, the width left out of a key: every key holds a term of its own
  width, so keys of two widths never match.
- B20, a zero coefficient in a shift gives the shifted term: the
  coefficient is 0 only when that term is the constant 0, which is the
  value it would give.
- B24, the key's operator not checked when a product's key is read: a
  product's or shift's memo is only ever set to its key (the other writes
  to a memo are to sums, equalities and extracts).
- B33, `~s` entered as a sum past 64 bits too: no sum is made past 64
  bits, so the check it removes never fails.
- B34, `~t` entered as `-t - 1` for any `t`, not only a sum: true for
  every `t`, a wider rule, not a wrong one.

## Not checked here

- The other 2,041 of the 2,540 problems: whether a CNF changed there, and
  whether ours still answers every file that ours-3 answered.
