# NamingFeltTooHard on 4 cores: a portfolio of cdcl copies (measured 2026-12-09)

SMT-COMP 2026's single-query track gives each solver run one Intel Xeon E3-1230 v5 with 4 cores
("Each processor has 4 cores, which will be available to the solver", smt-comp.github.io/2026/specs;
rules: about 30 GB, 20 minutes of wall clock). cdcl uses one. This record runs several copies of
cdcl at once, each searching from another start; the first answer wins.

## What is committed

- `solver/cdcl.ysu`: an optional third argument, the setting: 0 (or none) is the search as it was;
  1 starts in a stable phase instead of a focused one. Anything else is refused (exit 2). Every
  setting is the same search procedure from another start, with the same check of every model and
  the same LRAT proof.
- `solver/portfolio.sh PROBLEM.smt2 WORKDIR`: bvblast once, then the copies of NTFH_SETTINGS at once
  (default "0 raw 1": setting 0, setting 0 on the CNF of `bvblast -raw`, setting 1). Each copy is a
  process group of its own. The first copy to answer wins, and the others are killed and their files
  deleted. `winner.txt` names the winner's CNF, map, proof and output, so the answer can be checked:
  lrat_check for unsat, z3 on the original file for sat. Each copy but the first is held to
  NTFH_HELPER_KB of address space (default 1,400,000 KB), so a helper that runs out stops alone. A
  CNF over NTFH_SOLO_BYTES (default 100,000,000) gets the first copy only. The defaults are the
  values measured here.
- With no answer, `portfolio.sh` now exits with the main copy's exit code (137 when it was killed,
  as by running out of memory), or bvblast's if bvblast failed. The script measured here exited 0,
  and in the four-copy run one row read `exit 0`: unconstrained09 (a 2.7 GB CNF, main copy alone),
  killed for memory before the runner saw the kill. That row was not an answer either way.
- Tests in `tests/cdcl.rs`, below.

The measured builds are in `SHA256`. Their cdcl was made by `scripts/add_configs.py` from 0cf0420's
cdcl.ysu, with settings 0 to 4 (2 decides true first, 3 fills the focused queue in reverse, 4 is 1
and 2 together). Only 0 and 1 are committed, since the portfolio uses only those. The committed cdcl
is 23c083a's (the range facts) with settings 0 and 1. **Same search** (`scripts/same_cfg.py`,
`raw/same24.*`): on the 24 CNFs of the index-check timing, with no setting, 0 and 1, the measured
cdcl and the committed one printed the same bytes and wrote the same proofs in 71 of 72 runs. The
72nd (setting 1 on Wolf picorv32_mutCY) ran out of 300 s in both, so their partial proofs were cut
at different points. Run 2026-12-10 17:52:06 to 17:59:15, 16 at a time, no game running. The
committed `portfolio.sh` differs from the measured one (`scripts/portfolio_measured.sh`) in its
defaults (the runs set them by the environment) and in the exit code with no answer.

## cdcl's settings alone (`scripts/check_cfg.py`, `scripts/screen_cfg.py`)

`check_cfg.py` on the 24 CNFs (`raw/check24.csv`): with no setting and with 0, the answer and the
conflict count are 0cf0420's on all 24 (the same search). Every answer of every setting is the
file's (140 of 144 runs answered within 300 s), and lrat_check accepted all 72 proofs of UNSAT.

The screen covered the 146 files the full run of 2026-12-09 left unanswered after blasting
(`raw/list_screen.txt`, `raw/unsolved_cdcl.txt`). It used the CNFs of the full run's bvblast
(`scripts/blast.sh`), and of `bvblast -raw` for the raw arm. Each setting ran alone with the time
cdcl had in the full run (60 s less its blast time). Runs went 16 at a time, each on a physical core
of its own (as 4 copies in a 4-core slot would run), 6 GB each, all in a slice held to 34 GB, with
the proof sent to /dev/null. 2026-12-09 19:07:34 to 20:01:14 (`raw/screen.when`), no game running;
alongside, short commands only.

| setting | answered of 146 |
|---|---:|
| 0 | 0 (144 out of time, 2 out of memory) |
| 1 | 7 |
| 2 | 4 |
| 3 | 2 |
| 4 | 5 |
| raw (setting 0 on the CNF of `-raw`) | 12 |
| any | 17 |

No two settings disagree on an answer, and cdcl's own check of every model passed. With 0 always in,
0 + raw answers 12, 0 + raw + 4 answers 16, and 0 + raw + 1 + 4 (or 0 + raw + 2 + 4) answers all
17. The raw CNF gets back 4 of the files the word-level rules lost (Noetzli bv-term-small-rw_1531,
Sage2 bench_15461, 15937 and 9422, about 1 s each before the rules). Raw: `raw/screen_rules.*`,
`raw/screen_raw.*`.

Memory: of the 146, the CNFs up to 100 MB (128 files) peaked at most 1.04 GB in their 60 s with
setting 0. The 17 answers peaked at most 1.03 GB (sqrt.c.15, setting 4, a 91 MB CNF). Hence
helpers are held to 1.4 GB and CNFs over 100 MB run alone.

## The portfolio on 513 files (`scripts/solve_port.py`)

The 513 files are the 499 of the ties record and the 147 the full run missed (`raw/list513.txt`).
The race's limits applied: 60 s for all of portfolio.sh (bvblast included), 6 GB for the whole job,
4 jobs at a time, each pinned to 4 physical cores of a Ryzen 9 9950X. The runner checks each answer
on the winner's files: lrat_check on the proof (600 s, not timed) for unsat; for sat, the model is
read back through the winner's map and z3 5.0.0 is asked about the original file with those values.

**"0 raw 1 4"** (`scripts/run513.sh`, `raw/run513.log`, `raw/port513.csv`), 2026-12-09 20:03:19
to 20:43:32, no game running; alongside, short commands and, from about 20:05, nothing else.
375 answered (201 sat, 174 unsat). All 174 proofs and all 201 models were accepted, and none was
against a file's status. The full run answered 366 of the same 513, so this is 16 more and 7 fewer.
Winners: setting 0 177 times, 1 113, 4 66, raw 19.

- **Gained (16):** Noetzli bv-term-small-rw_1531 (raw, 0.41 s); Sage2 bench_15461 (raw, 1.00 s),
  15937 (raw, 0.82 s), 9422 (raw, 0.78 s), 1975 (raw, 25.3 s), 5462 (raw, 9.4 s), 6512 (raw,
  6.1 s), 5687 (1, 21.7 s), 8458 (4, 54.3 s); asp 15-puzzle.init11 (raw, 36.1 s), Sokoban duthen
  (raw, 42.9 s), GraphColouring nodes=135 instance=2 (1, 5.3 s); bruttomesso ext_con_052_004_0512
  (1, 0.75 s), lfsr_004_063_128 (1, 59.5 s), simple_processors_008_007_0008 (4, 32.0 s); Wolf
  picorv32_mutAY (1, 31.5 s).
- **Lost (7)**, each answered by one copy in 30 to 60 s: Wolf picorv32_mutCY (30.4 s),
  brummayerbiere2 smulov2bw192 (51.5 s), brummayerbiere3 isqrtadd (59.8 s), float
  test_v7_r12_vr5_c1_s14336 (48.2 s), log-slicing bvashr_0319 (48.7 s), bvslt_5000 (46.0 s),
  bvurem_13 (42.7 s).
- **Why lost:** copy 0 runs slower beside the others. On the 22 files where it won and one copy took
  over 2 s, it took 1.34 times as long (median; at most 1.68).

**Where the slowdown comes from** (`raw/cont6.txt`, `raw/cont.log`, `raw/cont_one_alone.csv`,
`raw/cont_four_alone.csv`, `raw/cont.when`): 6 of those 22 files, `solve_port.py` with one job at a
time (SLOTS 1), settings "0" and then "0 raw 1 4", 2026-12-09 20:44:22 to 20:48:02, no game running.
Times in seconds:

| file | 1 copy, 4 jobs at once (full run) | 1 copy, 1 job | 4 copies, 1 job | 4 copies, 4 jobs at once (513 run) |
|---|---:|---:|---:|---:|
| Sage2 bench_15096 | 10.14 | 9.51 | 13.29 | 16.89 |
| mcm 11 | 12.46 | 11.72 | 14.23 | 17.52 |
| float sin2.c.125 | 7.75 | 11.51 | 11.22 | 12.33 |
| Sage2 bench_3712 | 9.74 | 8.97 | 11.62 | 14.88 |
| mcm 49 | 27.06 | 26.59 | 30.53 | 41.17 |
| Bouvier vlsat3_g19 | 8.03 | 9.01 | 8.87 | 12.88 |

Both effects count. The copies of one job slow each other (up to 1.40 times here, on their own 4
cores), and 16 processes on the machine slow each other more. In the competition each job has a
machine of its own (a Xeon E3-1230 v5: 4 cores, 8 MB of shared cache). There the second effect would
be gone, and the first could be larger or smaller; this was not measured.

**"0 raw 1"**, the committed default (`scripts/run513_3.sh`, `raw/run513_3.log`,
`raw/port513_3.csv`): the same files, limits and builds with three copies, 2026-12-09 20:48:14 to
21:28:17, no game running; alongside, short commands only. 380 answered (202 sat, 178 unsat), 130
out of time, 3 out of memory. All 178 proofs and all 202 models were accepted, and none was against
a file's status. Winners: setting 0 196 times, 1 164, raw 20. On the same 513: one copy 366, three
copies 380, four copies 375.

- **Against one copy: 17 more, 3 fewer.** Gained: the 16 of the four copies, except that
  simple_processors_008_007_0008 moved to setting 1 (43.4 s) and Sage2 bench_8458 to setting 1
  (50.9 s), plus log-slicing bvmul_12 (raw, 56.7 s), which is new. Lost: brummayerbiere2
  smulov2bw192 (51.5 s with one copy), brummayerbiere3 isqrtadd (59.8 s), float
  test_v7_r12_vr5_c1_s14336 (48.2 s).
- Copy 0, where it won and one copy took over 2 s (32 files): 1.29 times as long (median; at most
  1.63), against 1.34 with four copies.
- unconstrained09 was counted out of memory this time (the runner saw the kill before the portfolio
  ended).

Not measured: the 2,027 files outside the 513. One copy answered 5 of them in over 40 s, the ones
three copies could lose. So on all 2,540 the portfolio would answer about 2,393 + 14 - 5 to
2,393 + 14 (an estimate, not a measurement).

## Tests (`tests/cdcl.rs`)

- `a_setting_starts_the_search_elsewhere_and_is_checked_the_same`: 8 Sage2-like problems (SAT) and
  8 minXOR problems (UNSAT), blasted by bvblast. With no setting and with 0, cdcl must print the same
  bytes and write the same proof. With 1, every answer is checked (the model against every clause,
  the proof by lrat_check), and the conflict count must differ on at least 12 of the 16 (16 when
  written). The settings 2, 9, 01, a, the empty one, -1 and a fourth argument are refused with
  exit 2.
- `the_portfolio_answers_with_the_winners_own_files`: the real bvblast and cdcl on a SAT problem
  with one solution (x 3 = 0x51 and x + y = 0 at 8 bits: x = 27, y = 229) and a minXOR problem
  (UNSAT). It runs the default copies, "raw" alone, "1" alone, "0 raw", and helpers held to
  1,000 KB, which cannot run at all, so the unlimited main copy must answer. Each answer is checked
  on the winner's own files: the proof by lrat_check on the winner's CNF, and the model read back
  through the winner's map must give x = 27 and y = 229. The raw copy has a CNF and a map of its
  own, so a pairing with the other copies' files fails. No loser's proof, output, CNF or map may be
  left behind.
- `the_portfolio_takes_the_first_answer_and_stops_the_rest`: stand-ins for bvblast and cdcl (bash
  scripts that log their arguments and their address-space limit, wait as long as told and exit as
  told). They check that the first answer wins at once (under 3 s while the others take 4 s) and
  that the copies still running are stopped, a raw copy's `bvblast -raw` too (nothing they would
  log after 4 s appears within 5 s). Only the main copy runs without a limit. The winner's files are
  named and kept. Failing copies do not end the race. With no answer, the exit code is the main
  copy's: 137 when it is killed, 1 when it fails before the others fail with 5 and 6. A failing
  bvblast gives its own exit code and starts no copy. A CNF of 14 bytes runs alone with
  NTFH_SOLO_BYTES 13 but not with 14. The defaults are "0 raw 1" and 1,400,000 KB.

## Breaks (`scripts/breaks.py`, `raw/breaks.txt`)

26 deliberate breaks, one at a time, 2026-12-10 17:59:23 to 18:07:05. A break of cdcl.ysu runs all
of tests/cdcl.rs (16 tests); a break of portfolio.sh runs the three tests above, the only tests that
run it. **All 26 fail at least one test**, so none survives:

- cdcl (7): setting 1 ignored; every run starting stable; any digit accepted; the setting's length
  unchecked (`01` taken as 0); a third argument refused; a fourth accepted; `1` read as 0 (and `0`
  then refused). Each fails the setting test; two also fail the portfolio test with the real
  builds.
- portfolio.sh (19): losers not stopped; a loser's process stopped but not its group (a raw copy's
  `bvblast -raw` lives on); the main copy limited too; helpers not limited; never the main copy
  alone; alone at NTFH_SOLO_BYTES itself; a raw winner named with the main CNF and map; the winner's
  files deleted too; any copy that ends winning; sat and unsat swapped; no answer exiting 0 (as
  before); no answer exiting with the last copy's code; bvblast's failure not passed on; the raw copy
  solving the main CNF; the raw copy blasted with the rules; every copy given setting 0; a copy's
  output not kept; the default settings one copy; the default helper limit changed.

Which tests fail for each break: `raw/breaks.txt`.

## Files

- `SHA256`: the measured builds (bvblast and lrat_check are those of the full run of 2026-12-09
  and of 23c083a; cdcl is `add_configs.py` applied to 0cf0420's cdcl.ysu), and `cdcl_committed`,
  the build of the committed cdcl.ysu that `same_cfg.py` compared.
- `scripts/`: `add_configs.py`, `check_cfg.py`, `blast.sh`, `screen_cfg.py`, `solve_port.py`,
  `run513.sh`, `run513_3.sh`, `portfolio_measured.sh` (the script the runs used), `same_cfg.py`,
  `breaks.py`. The run scripts read the folders they need from the environment.
- `raw/`: the lists, CSVs, logs and start and end times named above.
