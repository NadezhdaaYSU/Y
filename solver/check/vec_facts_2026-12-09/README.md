# Range facts for Y's vectors, and cdcl annotated with them (2026-12-09)

A change to Y, not to the search: cdcl gives the same answers, the same conflicts and the
same proof bytes as before. What changes is how many of its vector index checks run.

## Why

An earlier experiment (2026-12-09, not in the repository) built 0cf0420's cdcl with every
index check taken out: on 24 files of the full run, time with checks over time without had
a median of 1.187 (1.084 to 1.343), the same answers and conflicts in all 144 runs. So the
checks cost about 16% of cdcl's time, the most a prover could give back by showing checks
are never needed. Counted (`scripts/count_all.py`), 75.8% of the checks run index with a
value read from memory (a literal, a variable), 18.6% with a loop counter.

## What Y now has

`@min_len(e)` and `@elems(lo, hi)` on a vector's `let` or parameter, `@bounds(lo, hi)` on an
integer parameter, and `Vec::filled(n, x)` (the manual, section 8.3, "Range facts"):

- `@min_len(e)`: the length is never below `e`; `pop`, `clear` and `free` are refused. A
  `let` that does not prove it checks it once after the `let`.
- `@elems(lo, hi)`: every element lies in `[lo, hi]`; each `push` and `v[i] = x` is proved
  or checked when the program runs; `v[i] += x` is refused. A read (`pop` too) has the range.
- An index `i` of a `@min_len(m)` vector is proved when `0 <= i` and `i <= m - 1` hold for
  every value of the names in them (linear forms over names declared once and never
  assigned; `>>`, `/`, `&`, `^ 1`, products and casts where exact; nothing that can wrap).
  A proved index is emitted with no check.
- A vector with facts must start new and may only be indexed, have a method called, or be
  passed by reference; passed as `&mut`, the parameter must carry the same facts.
- A call proves its callee's parameter facts from the caller's. What it cannot prove it
  checks at the call, if its arguments are names, literals and arithmetic (evaluated again
  after all of them: none can change another); else the callee checks all its facts on
  entry. The entry checks of an internal function run only if `@NAME.vf_entry` is true,
  which the backend sets at the end of the module when some reference to `@NAME` (counted
  in the module's text) is not a call it proved or checked: a call form it does not know
  leaves the checks on.

## cdcl

`scripts/annotate.py cdcl_orig.ysu cdcl.ysu` makes the new `solver/cdcl.ysu` from 0cf0420's:
the arrays indexed by a variable or a literal are made with `Vec::filled` and carry
`@min_len(nvb + 1)` or `@min_len(2 * nvb + 2)`; the vectors of literals (lits, trail, lem)
carry `@elems(0, 2 * nvb + 1)`, those of variables (mv, mtouch, dstack, qbl, rsb)
`@elems(0, nvb)`; eight functions take `nvb` and the facts of what they are passed;
`hn = head.len() / 2` is written `2 * nvb + 2` (head is filled with 2 * nl entries and never
grows). Nothing else changes.

The least literal is 0, not 2: with 2, `tests/cdcl.rs`'s `edge_cases` failed on
`p cnf 0 0` (`raw/edge_case_least_literal_2.txt`): there the decision queue's walk starts at
variable 0, unused otherwise, and decides it, as it always has; the check of enqueue's
`@bounds` at the call stopped the program instead of letting a false fact through.

## Checks

- `raw/same_24_final.txt`: the final build (`cdcl_final`) and 0cf0420's (`cdcl_chk`) on the
  24 files of the experiment: the same output and the same proof bytes on all 24
  (`scripts/same.py`). `raw/same_24_step3.txt`: the same for the step before the least
  literal was 0.
- Built from 0cf0420's cdcl.ysu, the new compiler gives the same machine code as the old
  (`objdump -d`, 0 lines differ; the module gains three unused helpers that clang removes),
  so `cdcl_chk` is the baseline for both compilers.
- `tests/vec_facts.rs`, 5 tests: proved indexes lose their checks and the program prints
  what the one without facts prints, one past the end still stops; stores into `@elems`
  vectors are proved or checked (and stop outside, either side); a `@min_len` not proved
  stops after its `let`, a negative `Vec::filled` length stops; ten ways to break a fact are
  refused next to the accepted program; a call checks only what it did not prove, at the
  call, and a call whose argument indexes a vector leaves the callee its entry checks.
  Each reads the module the compiler hands clang (a `clang` on `PATH` that keeps a copy).
- `raw/breaks.txt` (`scripts/run_mut.py`): 16 deliberate breaks of the compiler, one at a
  time, each fails at least one of the 5 tests: entry checks never run; the flag's own name
  counted as a reference; arguments evaluated again when they are not pure; unproved facts
  not checked at the call; `@bounds` or `@min_len` never unproved; the checked facts
  inverted; every call counted as handled; the entry branch swapped; the wrong argument
  substituted; an index proved one past the end; `pop`/`clear`/`free` allowed; every store
  proved; every `let` length proved; copies allowed; `pop` given no range.
- `tests/cdcl.rs`, 13 tests, pass with the new cdcl.ysu.

## Measured

Counts, not times: the machine was in use. `scripts/icount.c` reads the CPU's counters of
user-space instructions and cycles (perf_event_open; the instruction counts of one build
and file repeat to within the spread given below), one run at a time on core 2, nice 10,
3 rounds with the builds interleaved (`scripts/run_icount.sh`), proof to /dev/null; the
median of the 3. Ryzen 9 9950X, Linux 7.3.6, clang 23.1.5, rustc 1.97.1. 5 CNFs of the
experiment (Sage2 bench_3470, mcm 03, bruttomesso lfsr_004_127_048, pspace
shift1add.19970, float div.c.50).

`raw/icount_final.csv`, `raw/icount_final.when`: 2026-12-09 23:09:42 to 23:13:45, Roblox
running (so cycles vary by up to 10.3% between rounds; instructions do not vary). Builds:
`chk_cdcl` 0cf0420's cdcl, `nochk_cdcl` the same with every check's branch taken out (the
experiment's), `b_final` the new cdcl.ysu built by the new compiler.

instructions (median of 3, 1e9; in brackets, over chk_cdcl)

| file | chk_cdcl | nochk_cdcl | b_final |
|---|---|---|---|
| Sage2__bench_3470 | 46.17 | 28.32 (0.613) | 41.17 (0.892) |
| mcm__03 | 35.23 | 21.56 (0.612) | 31.03 (0.881) |
| bruttomesso__lfsr__lfsr_004_127_048 | 78.08 | 48.31 (0.619) | 68.86 (0.882) |
| pspace__shift1add.19970 | 152.60 | 104.56 (0.685) | 136.20 (0.893) |
| float__div.c.50 | 78.36 | 53.08 (0.677) | 73.94 (0.944) |
| all 5 | 390.43 | 255.83 (0.655) | 351.20 (0.900) |

largest spread of the 3 rounds of one build and file: 0.000%

cycles (median of 3, 1e9; in brackets, over chk_cdcl)

| file | chk_cdcl | nochk_cdcl | b_final |
|---|---|---|---|
| Sage2__bench_3470 | 24.99 | 21.71 (0.868) | 24.67 (0.987) |
| mcm__03 | 21.27 | 17.30 (0.814) | 19.65 (0.924) |
| bruttomesso__lfsr__lfsr_004_127_048 | 22.58 | 16.78 (0.743) | 21.06 (0.933) |
| pspace__shift1add.19970 | 31.85 | 23.68 (0.743) | 30.15 (0.946) |
| float__div.c.50 | 54.49 | 46.76 (0.858) | 51.42 (0.944) |
| all 5 | 155.19 | 126.23 (0.813) | 146.95 (0.947) |

largest spread of the 3 rounds of one build and file: 10.268%

exit codes per file, every build and round: [('Sage2__bench_3470', '10'),
('bruttomesso__lfsr__lfsr_004_127_048', '20'), ('float__div.c.50', '10'), ('mcm__03', '10'),
('pspace__shift1add.19970', '20')]

checks run (1e9; count_all.py; in brackets, over checks_orig)

| file | checks_orig | checks_vf1 | checks_vf3 | checks_final |
|---|---|---|---|---|
| Sage2__bench_3470 | 4.82 | 3.35 (0.70) | 2.96 (0.61) | 2.96 (0.61) |
| mcm__03 | 3.63 | 2.68 (0.74) | 2.16 (0.59) | 2.16 (0.59) |
| bruttomesso__lfsr__lfsr_004_127_048 | 7.68 | 5.02 (0.65) | 3.58 (0.47) | 3.58 (0.47) |
| pspace__shift1add.19970 | 12.36 | 8.33 (0.67) | 6.85 (0.55) | 6.85 (0.55) |
| float__div.c.50 | 6.88 | 5.76 (0.84) | 4.93 (0.72) | 4.93 (0.72) |
| all 5 | 35.37 | 25.15 (0.71) | 20.48 (0.58) | 20.48 (0.58) |

So the facts take away 29% of the instructions the checks cost (10.0 of 34.5 points) and
about 28% of the cycles (5.3 of 18.7, under load), and 42% of the checks run.

The steps (`raw/icount_steps.csv`, `raw/icount_steps.when`: 2026-12-09 22:57:51 to
23:06:10, Roblox running): `vf1` the first facts (enqueue's entry checks on every call),
`vf3` with checks at the call and `lem`'s facts (literals from 2):

instructions (median of 3, 1e9; in brackets, over chk_cdcl)

| file | chk_cdcl | nochk_cdcl | b_vf1 | b_vf3 |
|---|---|---|---|---|
| Sage2__bench_3470 | 46.17 | 28.32 (0.613) | 41.36 (0.896) | 41.15 (0.891) |
| mcm__03 | 35.23 | 21.56 (0.612) | 32.33 (0.918) | 31.01 (0.880) |
| bruttomesso__lfsr__lfsr_004_127_048 | 78.08 | 48.31 (0.619) | 73.42 (0.940) | 68.94 (0.883) |
| pspace__shift1add.19970 | 152.60 | 104.56 (0.685) | 140.18 (0.919) | 136.24 (0.893) |
| float__div.c.50 | 78.36 | 53.08 (0.677) | 75.33 (0.961) | 73.97 (0.944) |
| all 5 | 390.43 | 255.83 (0.655) | 362.61 (0.929) | 351.31 (0.900) |

largest spread of the 3 rounds of one build and file: 0.000%

cycles (median of 3, 1e9; in brackets, over chk_cdcl)

| file | chk_cdcl | nochk_cdcl | b_vf1 | b_vf3 |
|---|---|---|---|---|
| Sage2__bench_3470 | 24.82 | 21.93 (0.884) | 25.67 (1.034) | 24.65 (0.993) |
| mcm__03 | 21.07 | 17.82 (0.846) | 20.57 (0.976) | 20.12 (0.955) |
| bruttomesso__lfsr__lfsr_004_127_048 | 22.86 | 16.80 (0.735) | 22.08 (0.966) | 23.85 (1.043) |
| pspace__shift1add.19970 | 33.34 | 25.51 (0.765) | 32.37 (0.971) | 31.47 (0.944) |
| float__div.c.50 | 62.21 | 51.17 (0.822) | 54.92 (0.883) | 58.69 (0.943) |
| all 5 | 164.30 | 133.23 (0.811) | 155.62 (0.947) | 158.77 (0.966) |

largest spread of the 3 rounds of one build and file: 15.615%

Of the checks the final build still runs, most are in propagate and the analysis, where
the index is a clause's position (`cs[c]`, `clen[c]`, `dead[c]`, `lits[cs[c] + k]`) or a
watch slot (`nxt[s]`): proving them needs facts that relate two vectors (a clause's start
plus its length within `lits`), which these facts cannot state.

## Answers on the 147 the full run missed (2026-12-10)

The 147 files the full run of 2026-12-09 did not answer (`raw/unsolved147.txt`), run again with
this commit's builds under the race's limits (60 s, 6 GB, 4 at a time on a Ryzen 9 9950X, the
ties record's `solve.py`), 2026-12-10 16:53:53 to 17:30:18, no game running at the start or the
end; alongside, short commands only (reading and editing text files, nothing built or run).
bvblast and lrat_check are byte for byte the full run's; cdcl is this commit's, with the same
code and data as `cdcl_final` (only the build id and symbol names differ, the source file
having another name); sha256 in `raw/u147_vf_SHA256`.

Answered: 0 of 147; 144 out of time, 3 out of memory (the same 3 as without checks).
cdcl with every check removed answered 2 of them the day before (bruttomesso
lfsr_008_159_096, unsat in 57.38 s; 2019-Wolf-fmbench picorv32_mutAY, sat in 56.93 s); with
this commit's checks both are still out of time at 60 s. Raw: `raw/u147_vf.csv`, `raw/u147_vf.log`.

## Files

- `scripts/`: `annotate.py`, `same.py`, `run_icount.sh` (`ICOUNT`, `CNF_DIR`), `icount.c`,
  `count_all.py`, `run_mut.py` (`Y_REPO`, `Y_MUT_TARGET`), `summarize.py` (prints the tables).
- `raw/`: the icount CSVs and their start and end times, the check counts of each build
  (`checks_*/cnt_FILE.txt`, `check LINE COUNT`), the comparisons, the breaks, the edge case.
- SHA256 of the builds: `SHA256`; of the 147 run's: `raw/u147_vf_SHA256`.
