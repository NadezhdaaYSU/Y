# Where the gap to Bitwuzla is, 2026-12-06

The race of `../qf_bv_2026_fair_2026-12-04/` left 237 of SMT-COMP 2026's
2,540 QF_BV problems unanswered by ours-3 in 60 s. Bitwuzla-MachBV
answered 165 of them. This record sorts the 237 by what stops us now,
so the work goes where the problems are.

## Step 1: the 237 files, sorted

### Setup

- **Problems:** the 237 files that ours-3 did not answer in that record's
  `ours3_60s.csv` (`list237.txt`, paths relative to the SMT-LIB 2025
  non-incremental tree described there).
- **Ours:** `bvblast.ysu`, `cdcl.ysu` and `lrat_check.ysu` of commit
  234ce4a, each built with `target/release/Y FILE.ysu -o NAME` (strict
  mode). sha256: bvblast `2b3ab392c6a5641cd1f66a600497c7aa8c5923c37b60c70374f6abdbd05a5906`,
  cdcl `e4bfdd5e0ff2f488b695d8de0b733e1795b47c61dcb21dc0ed66382af7f41140`,
  lrat_check `ec45c6e525f749127ffd618a37fe7def34241905717cd5f3bdcf4d336da34a44`.
  These are bf3f892's solver (the race's ours-3 had older `bvblast` and
  `cdcl`).
- **CaDiCaL:** 3.1.0, built from its source (GitHub master at commit
  `e4d9bd93af444c6575a908a24da2c4130cb2a1c7`, which reports 3.1.0), run as
  `cadical -q -n FILE.cnf`.
- **z3:** 5.0.0, only to check models.
- **Limits:** as in the race: for each file, 60 s of wall clock for
  `bvblast` and `cdcl` together, 6 GB (a systemd scope with
  `MemoryMax=6G` and no swap; over it, the whole step is stopped and
  counted out of memory), 4 files at a time, each pinned with `taskset` to
  4 physical cores of its own (CPUs 4k to 4k+3; CPU i and i+16 share a
  core on this machine), `nice 10`, files shuffled with the seed 20261206.
- **For each file** (`step1.py`):
  1. `bvblast` writes the CNF and the map; `cdcl` gets what is left of
     the 60 s.
  2. UNSAT: `lrat_check` checks the proof (600 s, not timed). SAT: the
     model is read back through the map, its values are asserted into the
     original problem, and z3 must answer sat.
  3. If ours did not answer and a CNF exists, CaDiCaL runs on our CNF
     with the budget `cdcl` had (60 s minus the blast), under the same
     limits.
- **Machine:** AMD Ryzen 9 9950X (16 cores, 32 threads), 48 GB, Linux
  7.3.6 (CachyOS).
- **When (UTC+3):** 2026-12-06 18:48:56 to 20:15. No game was running at
  the start (`pgrep -x sober`, `pgrep -x steam`). Alongside: one test
  program at 18:50 on CPU 31 (1 s, 786 MB). Nothing else.

### What each class means (`table.py`)

- **solved now:** today's solver answers it in 60 s.
- **memory:** ours ran out of 6 GB.
- **SAT gap:** not memory; CaDiCaL answers our own CNF in the time
  `cdcl` had. Our encoding is good enough; our SAT solver is not.
- **CNF gap:** none of the above, and Bitwuzla-MachBV or Bitwuzla
  answered the problem in the race.
- **nobody:** none of the above.

### Results (`step1_60s.csv`, `step1_table.txt`, `step1_run.log`)

| family | files | solved now | SAT gap | CNF gap | memory | nobody |
|---|---|---|---|---|---|---|
| Sage2 | 82 | 58 | 15 | 8 |  | 1 |
| log-slicing | 30 |  | 19 | 5 |  | 6 |
| mcm | 21 | 2 | 3 |  | 3 | 13 |
| bruttomesso | 13 | 1 | 12 |  |  |  |
| float | 13 | 2 | 1 | 3 | 2 | 5 |
| 20221214-p4dfa-XiaoqiChen | 12 |  |  |  | 1 | 11 |
| 20190311-bv-term-small-rw-Noetzli | 10 | 2 | 2 | 6 |  |  |
| 20230221-oisc-gurtner | 10 |  | 3 | 4 | 2 | 1 |
| asp | 10 | 2 | 2 |  |  | 6 |
| pspace | 8 |  | 5 | 3 |  |  |
| 20210312-Bouvier | 7 |  |  | 7 |  |  |
| brummayerbiere3 | 3 |  | 2 |  |  | 1 |
| wienand-cav2008 | 3 |  |  | 1 |  | 2 |
| 20220315-ecrw | 2 |  |  | 2 |  |  |
| brummayerbiere2 | 2 |  |  | 2 |  |  |
| fft | 2 |  | 1 |  |  | 1 |
| 2019-Wolf-fmbench | 1 |  |  | 1 |  |  |
| 20210219-Sydr | 1 | 1 |  |  |  |  |
| 20230224-grsbits-truby | 1 |  |  | 1 |  |  |
| 20230321-UltimateAutomizerSvcomp2023 | 1 |  |  |  |  | 1 |
| brummayerbiere4 | 1 |  |  |  | 1 |  |
| calypto | 1 |  |  |  |  | 1 |
| galois | 1 |  |  |  |  | 1 |
| stp_samples | 1 |  |  |  |  | 1 |
| uum | 1 |  |  |  |  | 1 |
| all | 237 | 68 | 65 | 43 | 9 | 52 |

- **Checks:** 47 models and 21 proofs, all accepted. No answer of ours or
  of CaDiCaL disagrees with a file's status or with Bitwuzla's answers.
- **Solved now:** 68 files, 66 of them among the 165 Bitwuzla-MachBV
  answered. Most are Sage2 (58). ours-3 had no word-level rules (they
  came in efa8917 and bf3f892); which rule each file needed was not
  measured.
- **SAT gap:** CaDiCaL answered 54 UNSAT and 11 SAT, 34 of them in
  under 10 s and 54 in under 30 s. Bitwuzla-MachBV answered 60 of the 65.
  This is the largest class.
- **Memory:** `cdcl` ran out on 8 and `bvblast` on 1 (an 89 MB
  `oisc-gurtner` file, which also runs out with `-raw`). Only one of the 9
  was answered by any Bitwuzla in the race (`brummayerbiere4/unconstrained09`,
  21.5 million variables; CaDiCaL also runs out of memory on our CNF of it).
  So memory alone costs one file, and that file needs a smaller CNF.
- **Not checked here:** whether today's solver still answers every one
  of the 2,303 files that ours-3 answered.

## Step 2: which CaDiCaL features the SAT gap needs

### Setup

- **CNFs:** the 65 SAT-gap files, as Step 1 kept their CNFs
  (`satgap65.txt`: each CNF and the seconds CaDiCaL may take on it, the
  budget `cdcl` had: 60 s minus the blast).
- **CaDiCaL:** as in Step 1, run as `cadical -q -n [FLAGS] FILE.cnf`.
  Its answers are not proof-checked here; each is compared with the
  file's status and with the answers of every other run on that file.
- **Variants** (`ablate.py`): full CaDiCaL twice ("default", "default
  again", so the noise of two identical runs shows), and full CaDiCaL
  with one feature turned off, 27 variants, each by its own flags
  (`ablate_60s.csv` has the flags of every run). `factor` and `flush` are
  off by default in 3.1.0, so those two are full CaDiCaL again.
- **Limits:** as in Step 1: the budget above, 6 GB, 4 runs at a time each
  pinned to 4 physical cores of its own, `nice 10`, runs shuffled with
  the seed 20261206. 1,885 runs.
- **When (UTC+3):** 2026-12-06 20:15:30 to 20:46:34, paused (the PC was
  wanted), then 21:46:43 to 23:32 (`ablate_run.log`). No game was running
  at the start or the resume. Alongside, on CPU 31 only (it shares a core
  with CPU 15, in the fourth slot), at `nice 19` or `nice 10`: builds of
  the solver, `tests/cdcl.rs` and `tests/bvblast.rs`, their deliberate
  breaks, memory profiles of `cdcl` and the blasting runs of
  `../qf_bv_products_2026-12-06/`; and short commands (scripts reading
  CSVs, `bvblast` and z3 on small files) on any CPU.

### Results (`ablate_table.txt`, from `analyze.py ablate_60s.csv step1_60s.csv`)

No two answers on a file disagree, and none contradicts a file's status.
"Lost" counts the files both default runs answered and the variant did
not; no variant answered a file that neither default run did.

| feature off | answered (of 65) | lost |
|---|---:|---:|
| none ("default", "default again") | 65, 64 | |
| `factor`, `flush` (off already), tier2 glue 6 to 2 | 65 | 0 |
| probe, ternary | 64 | 1 |
| eagersubsume, lucky, sweep, tier recompute | 63 | 2 |
| backbone, shrink, transred | 62 | 3 |
| congruence, deduplicate, otfs, reluctant | 61 | 3 to 4 |
| bumpreason, decompose (ELS), rephase, subsume, target, vivify | 60 | 4 to 5 |
| minimize | 59 | 6 |
| chrono | 58 | 6 |
| stabilize (stable mode) | 53 | 11 |
| elim (variable elimination) | 46 | 18 |
| all inprocessing | 40 | 24 |

- **Noise:** the 21 variants that lose 1 to 6 files lose 73 in all, and
  39 of those are three files that take full CaDiCaL 35 to 50 s, close to
  the budget: Sage2 bench_1975 (lost 16 times), fft Sz512_15128_0 (14)
  and log-slicing bvslt_18374 (9). Almost any change of flags moves
  them over it. So a loss of 6 or fewer says little about the feature.
- **Two features matter:** variable elimination (18 files) and stable
  mode (11). `cdcl.ysu` has both, with limits CaDiCaL does not have.
- **Most of the gap is not a feature:** with all inprocessing off,
  CaDiCaL still answers 40 of the 65 files, every one of which `cdcl`
  did not answer in the same time. On those 40 the difference is the
  search itself: its speed, or its heuristics.

### CaDiCaL cut down to what `cdcl` has (`near_table.txt`, from `analyze.py near_60s.csv step1_60s.csv`)

- **Variants** (`ablate.py` with `SET=near`): "near cdcl" is CaDiCaL
  with every feature `cdcl.ysu` lacks turned off (29 flags, listed in
  `ablate.py` and in every row of `near_60s.csv`): it keeps variable
  elimination without gates, at `cdcl`'s limits of 48 occurrences and
  24 literals, probing without hyper binaries, lucky phases, both search
  modes, target phases, rephasing without walks, reason-side bumping and
  minimisation, and learnt clauses at glue 2 only. Then near cdcl with
  one group of features given back, 12 variants, and full CaDiCaL
  ("default") again. Same CNFs, budgets and limits as above; 910 runs.
- **When (UTC+3):** 2026-12-06 23:32:59 to 2026-12-07 01:31
  (`near_run.log`). No game was running at the start or at 01:09.
  Alongside: one test of the speed script on a tiny CNF on CPU 31 at
  about 23:34, and short commands reading files.

No two answers on a file disagree, and none contradicts a file's status.
Here "lost" and "gained" count against near cdcl.

| variant | answered (of 65) | lost | gained |
|---|---:|---:|---:|
| default (full CaDiCaL) | 65 | 0 | 24 |
| near cdcl + congruence and sweep | 56 | 0 | 15 |
| near cdcl + chronological backtracking | 48 | 0 | 7 |
| near cdcl + subsumption (with eager and on-the-fly) | 45 | 0 | 4 |
| near cdcl + CaDiCaL's elimination limits | 43 | 0 | 2 |
| near cdcl + gates in elimination | 42 | 1 | 2 |
| near cdcl + shrink | 42 | 1 | 2 |
| near cdcl + vivify | 42 | 0 | 1 |
| **near cdcl** | **41** | | |
| near cdcl + ELS, transitive reduction, deduplication, backbone, ternary | 41 | 2 | 2 |
| near cdcl + hyper binaries, tier 2, trail reuse | 41 | 0 | 0 |
| near cdcl + walk | 41 | 1 | 1 |

- **The search is the main gap:** near cdcl answers 41 of the 65 files,
  and `cdcl`, which has about the same features, answered none of them
  in the same time. So 41 of the 65 are lost by how `cdcl` searches
  (its speed per step, or details of its choices), not by a missing
  feature.
- **Congruence and sweeping** give back 15 files: 10 of them
  log-slicing shift problems (bvshl, bvlshr, bvashr), both Noetzli
  files, fft, asp and bruttomesso one each. These find gates with the
  same inputs or the same value. On the log-slicing files that may also
  be sharing the bit-blaster could keep (not checked yet).
- **Chronological backtracking** gives back 7, 5 of them not given back
  by congruence (2 bruttomesso ext_con, oisc SRLI-SAFE-28, asp
  EdgeMatching, log-slicing bvslt_13916). **Subsumption** gives back 4,
  2 of them not given back by congruence.
- 21 of the 24 files full CaDiCaL answers and near cdcl does not are
  given back by one group or another; the other 3 (oisc SRL-SAFE-32,
  log-slicing bvslt_18374 and bvult_16967) need more than one group.

### Speed per step or number of steps (`engine_300s.csv`, `engine_table.py`)

- **What:** 12 of the 65 CNFs (`engine12.txt`: ones that plain CaDiCaL
  answers in seconds, from several families) through `cdcl` of 234ce4a
  and CaDiCaL three ways (full, "plain" with all inprocessing off, "near
  cdcl" as above), each run for up to 300 s, so that `cdcl` answers some
  and both print how many conflicts and propagations they needed
  (`engine.py`). A propagation is one literal of the trail processed, in
  both. `cdcl`'s proof is written and deleted, not checked here; its
  answers agree with every CaDiCaL run and with each file's status.
- **Limits:** 6 GB, 4 runs at a time each pinned to 4 physical cores of
  its own, `nice 10`, shuffled with the seed 20261207.
- **When (UTC+3):** 2026-12-07 17:20:22 to 17:34:37 (`engine.log`), on an
  otherwise quiet machine (alongside, only short commands reading or
  writing files). No game was running at the start.

Each cell: seconds, millions of propagations per second, thousands of
conflicts.

| CNF | answer | `cdcl` | near cdcl | plain | default |
|---|---|---|---|---|---|
| Sage2 bench_2689 | sat | 73.5 s, 4.5 M/s, 2,016k | 2.7 s, 4.3 M/s, 9k | 3.6 s, 5.3 M/s, 41k | 6.3 s, 0.6 M/s, 17k |
| Sage2 bench_5001 | sat | 186.6 s, 3.7 M/s, 6,787k | 5.9 s, 4.9 M/s, 37k | 6.5 s, 5.8 M/s, 74k | 12.0 s, 1.7 M/s, 72k |
| Sage2 bench_8817 | sat | out of 300 s | 3.1 s, 5.5 M/s, 73k | 3.1 s, 7.9 M/s, 104k | 5.9 s, 2.1 M/s, 105k |
| Sage2 bench_11092 | sat | out of 6 GB at 81 s | 6.2 s, 2.1 M/s, 11k | 7.3 s, 2.2 M/s, 47k | 16.0 s, 0.4 M/s, 15k |
| brummayerbiere3 minxor016 | unsat | out of 300 s | 0.3 s, 9.1 M/s, 23k | 0.6 s, 10.3 M/s, 41k | 0.3 s, 6.8 M/s, 26k |
| bruttomesso ext_con_040 | unsat | out of 300 s | out of 300 s | 1.3 s, 17.9 M/s, 25k | 1.2 s, 14.3 M/s, 22k |
| bruttomesso ext_con_060 | unsat | out of 300 s | out of 300 s | 2.3 s, 14.6 M/s, 39k | 2.1 s, 11.8 M/s, 37k |
| bruttomesso lfsr_004_143_128 | unsat | 65.6 s, 17.4 M/s, 485k | 16.2 s, 19.0 M/s, 271k | 10.3 s, 15.2 M/s, 171k | 5.2 s, 7.6 M/s, 313k |
| bruttomesso simple_processors_008_004_0008 | unsat | 125.9 s, 2.1 M/s, 2,732k | 9.1 s, 7.3 M/s, 493k | 4.9 s, 10.3 M/s, 246k | 0.4 s, 7.1 M/s, 36k |
| log-slicing bvslt_5000 | unsat | 65.8 s, 15.1 M/s, 354k | 13.9 s, 17.8 M/s, 82k | 6.7 s, 15.7 M/s, 66k | 5.2 s, 18.1 M/s, 82k |
| mcm 38 | unsat | 159.5 s, 5.6 M/s, 2,176k | 5.5 s, 8.6 M/s, 136k | 9.0 s, 15.0 M/s, 224k | 10.9 s, 8.7 M/s, 308k |
| mcm 85 | sat | 291.4 s, 6.9 M/s, 2,187k | 53.4 s, 9.2 M/s, 518k | 7.3 s, 16.9 M/s, 85k | 10.8 s, 10.2 M/s, 126k |

- **Speed per step is not the gap.** On the 7 files `cdcl` answered, it
  propagates at 0.30 to 1.04 times near cdcl's rate (0.65 to 1.04 on 6
  of them; 0.30 on simple_processors).
- **The number of steps is.** On those 7 it needs 1.8 to 220 times near
  cdcl's conflicts: 183 and 220 times on the two Sage2 SAT files, 16 on
  mcm 38, 4.2 to 5.5 on three more, 1.8 on lfsr. So `cdcl` searches in a
  worse order: which variable and value it picks, when it restarts, which
  learnt clauses it keeps. Those are the parts to compare next.
- **bruttomesso ext_con:** near cdcl runs out of 300 s too, and plain
  CaDiCaL answers in 1.3 and 2.3 s. Near cdcl turns off chronological
  backtracking and plain keeps it, and above, giving chronological
  backtracking back gave these files back.
- Sage2 bench_11092 ran out of 6 GB with `cdcl` of 234ce4a, the build
  that keeps memory from every simplification round
  (`../qf_bv_memory_2026-12-07/`); not run again with the fixed one.

## Scripts

- `step1.py OURSDIR CADICAL Z3 LIBDIR LIST RACE_CSV OUT_CSV CNFDIR [TIMEOUT] [SLOTS] [MEM]`
  runs Step 1 (resumable: rows already in OUT_CSV are skipped); it keeps
  the CNF of every file ours does not answer, for Step 2.
- `table.py STEP1_CSV` prints the table and the checks above.
- `ablate.py CADICAL LIST OUT_CSV [SLOTS] [MEM]` runs Step 2's variants
  (resumable); `SET=near` runs the near-cdcl set instead
  (`near_60s.csv`, `near_run.log`, `near_table.txt`).
- `engine.py CADICAL CDCL LIST OUT_CSV LIMIT_S [SLOTS] [MEM]` runs the
  speed comparison (`engine12.txt`, `engine_300s.csv`, `engine.log`);
  `engine_table.py` prints its table.
- `analyze.py ABLATE_CSV STEP1_CSV` prints Step 2's tables and checks.
