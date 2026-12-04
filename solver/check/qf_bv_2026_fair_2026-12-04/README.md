# SMT-COMP 2026's QF_BV problems, every solver on one machine, 2026-12-04

The 2,540 QF_BV problems of SMT-COMP 2026's single-query track, run
through six of that year's entries and through ours (`bvblast.ysu`, then
`cdcl.ysu`, every UNSAT proof checked by `lrat_check.ysu`), all on the
same machine under the same limits. Ours was then run twice more, alone,
under the same rules, as `cdcl.ysu` changed:

- **ours:** the committed solver before this record (commit 5047b15).
- **ours-2:** the `cdcl.ysu` of the commit that adds this record, without
  its reason-side bumping (see below).
- **ours-3:** the `cdcl.ysu` of the commit that adds this record.

`bvblast.ysu` and `lrat_check.ysu` are those of 5047b15 in all three.

## Setup

- **Problems:** every QF_BV file in SMT-COMP 2026's single-query results
  (`data/results-sq-2026.json.gz` of github.com/SMT-COMP/smt-comp.github.io,
  fetched 2026-12-03, sha256
  `7abe5cadf800cc84db00506f85176378f714cdaa8c02a0e491059835f5039c58`),
  listed by `make_list.py` in `qfbv_2026.txt`. The files come from
  SMT-LIB 2025, non-incremental QF_BV (Zenodo record 15493090,
  `QF_BV.tar.zst`, md5 `9bb268ced812a004edfd9876aea025bb`). 1,272 say
  `:status unsat`, 814 `sat`, 451 `unknown`, and 3 give none.
- **Solvers:** each one's 2026 submission, downloaded from Zenodo and run
  with the command its submission gives for QF_BV single query, from its
  own folder:

  | solver | Zenodo record | file | md5 | command |
  |---|---|---|---|---|
  | Bitwuzla-MachBV | 20610415 | `Bitwuzla-MachBV.zip` | `93f17c4d47e578286879b1118cb0ca72` | `./bin/SMTStabilizer` |
  | Bitwuzla | 20636334 | `bitwuzla-submission-smtcomp-2026.zip` | `7a667f69cfb5bb94464689a77f764f73` | `bin/bitwuzla` |
  | Yices2 | 20639538 | `yices2-smtcomp-2026.zip` | `276eb1e10f0921a09e310a6015cee996` | `./yices_smt2 --delegate=cadical` |
  | cvc5 | 20571963 | `cvc5-default.zip` | `86262a8fe31d394fe1e2f3c6af5254ae` | `bin/starexec_run_sq` |
  | Z3-GEX | 20642639 | `Z3_GEX.zip` | `9e7f5e2d3ba0aa0f9d3be43a5367c9db` | `./z3gex` |
  | bv_decide | 20600607 | `bv_decide_2026.zip` | `e445051221536a3dad1f331d97791b6e` | `./leanwuzla.sh` and the flags in `run_fair.py` |

- **Ours:** each program built with `target/release/Y FILE.ysu -o NAME`
  (strict mode). Building the committed sources again gives the same
  bytes as the binaries of ours and ours-3 (for ours-3, the source of
  this commit). ours-2's source differs from this commit's only by the
  reason-side bumping (the `rsb` and `bmk` code of the conflict
  analysis) and by comments.
- **Limits:** 60 s of wall clock for each (file, solver) job (for ours,
  bit-blasting and solving together), 6 GB of memory (a systemd scope with
  `MemoryMax=6G` and no swap; over it, the whole job is stopped and counted
  out of memory), 4 jobs at a time, each pinned to 4 physical cores of
  its own with `taskset`, `nice 10`. The competition gave 1200 s and more
  memory. Proof checking is not timed (600 s limit; every check
  finished within it).
- **Order:** every (file, solver) job in one list, shuffled with a fixed
  seed (20261204), so that anything else on the machine falls on every
  solver alike.
- **Machine:** AMD Ryzen 9 9950X (16 cores, 32 threads), 48 GB, Linux
  7.3.6 (CachyOS).
- **Wrong answer:** sat or unsat against the file's `:status`. Where the
  status is unknown, two solvers answering differently is a dispute.

**When (UTC+3).** The first run, all seven solvers, took 2026-12-04 00:26
to 11:01. It was stopped and resumed three times (4 jobs at a time, then
3, then 4 again, when the desktop ran short of memory); a stopped job left
no row and ran again later. During parts of it other single-core
experiments ran on the second hardware threads of the run's cores
(logical CPUs 16 to 31), so a job could share its core with one. ours-2
ran from 11:05 to 12:35 and ours-3 from 13:25 to 14:46, with nothing else
running. To bound what the first run's extra load could have cost: in
it, each solver solved at most 16 files in their last 12 s (48 to 60 s),
bv_decide 62.

## Results

| solver | solved | sat | unsat | wrong | out of time | out of memory | other |
|---|---|---|---|---|---|---|---|
| Bitwuzla-MachBV | 2467 | 1212 | 1255 | 0 | 70 | 3 | |
| Bitwuzla | 2461 | 1211 | 1250 | 0 | 77 | 2 | |
| Yices2 | 2422 | 1192 | 1230 | **3** | 111 | 7 | |
| Z3-GEX | 2341 | 1139 | 1202 | 0 | 148 | 19 | 32 exit 1 |
| cvc5 | 2313 | 1172 | 1141 | 0 | 215 | 7 | 5 unknown |
| ours-3 | 2303 | 1155 | 1148 | 0 | 222 | 15 | |
| ours-2 | 2268 | 1149 | 1119 | 0 | 258 | 14 | |
| ours | 2186 | 1069 | 1117 | 0 | 350 | 4 | |
| bv_decide | 2048 | 1118 | 930 | 0 | 468 | 22 | 2 exit 1 |

- **Yices2's 3 wrong answers:** `unsat` on three `20210219-Sydr/readelf`
  files whose status is `sat` (`predicate_7707`, `predicate_484`,
  `predicate_1247`); every other solver, ours included, says `sat`. The
  competition's own results for 2026 have the same three answers from
  Yices2. There are no other disputes.
- **Our proofs:** every UNSAT answer of ours, ours-2 and ours-3 (1,117,
  1,119 and 1,148) had its LRAT proof checked by `lrat_check`, and every
  one was verified.
- **Z3-GEX's `exit 1`:** stderr was not kept, so the reason is not
  recorded. On the one such file it solves within 60 s in the competition
  (`20210312-Bouvier/vlsat3_g92`), it used 7.4 GB there, more than the
  6 GB here; on the other 31 it took over 60 s there too.
- **cvc5's 5 `unknown`:** all five run out of time in the competition,
  where they used 12.7 to 30.7 GB.
- **Our out of memory:** 15 for ours-3, none solved by ours, ours-2 or
  cvc5 either. Elimination writes new clauses and does not reuse the
  memory of deleted ones; on `float/gaussian.c.175` (4.6 million
  variables, 17.4 million clauses) ours-2 held 8.3 GB after 25 s.
- **This machine is faster than the competition's:** the six solvers each
  solve more files here in 60 s than the competition's results show
  within 60 s of wall clock (for example cvc5 2,313 against 2,128,
  bv_decide 2,048 against 1,852).

Files solved by one and not the other:

| | ours only | theirs only | ours-3 only | theirs only |
|---|---|---|---|---|
| Bitwuzla-MachBV | 0 | 281 | 1 | 165 |
| Bitwuzla | 0 | 275 | 0 | 158 |
| Yices2 | 10 | 246 | 17 | 136 |
| Z3-GEX | 13 | 168 | 36 | 74 |
| cvc5 | 92 | 219 | 104 | 114 |
| bv_decide | 288 | 150 | 327 | 72 |

ours-3 against ours: 124 solved by ours-3 only, 7 by ours only.

On the 1,792 files that all six and both ours and ours-3 solved, the time
in all: Bitwuzla 772 s, Bitwuzla-MachBV 981 s, Yices2 981 s, Z3-GEX
2,094 s, ours-3 3,163 s, ours 5,126 s, cvc5 5,257 s, bv_decide 11,889 s.

## Per family

Files solved in each family:

| family | files | ours | ours-2 | ours-3 | Bitwuzla-MachBV | Bitwuzla | Yices2 | Z3-GEX | cvc5 | bv_decide |
|---|---|---|---|---|---|---|---|---|---|---|
| Sage2 | 862 | 735 | 777 | 780 | 859 | 856 | 847 | 793 | 763 | 823 |
| sage | 561 | 561 | 561 | 561 | 561 | 561 | 561 | 561 | 561 | 334 |
| 20221012-MCMPC | 413 | 413 | 413 | 413 | 413 | 413 | 413 | 413 | 413 | 413 |
| spear | 202 | 201 | 202 | 202 | 202 | 202 | 202 | 201 | 201 | 198 |
| 20190311-bv-term-small-rw-Noetzli | 77 | 66 | 67 | 67 | 77 | 77 | 77 | 76 | 68 | 69 |
| bruttomesso | 74 | 45 | 29 | 61 | 73 | 73 | 73 | 73 | 73 | 70 |
| asp | 58 | 33 | 45 | 48 | 51 | 50 | 50 | 48 | 40 | 24 |
| 20210219-Sydr | 56 | 45 | 56 | 55 | 55 | 56 | 54 | 46 | 54 | 43 |
| uclid | 53 | 38 | 53 | 53 | 53 | 53 | 53 | 53 | 53 | 18 |
| log-slicing | 30 | 0 | 2 | 0 | 22 | 22 | 17 | 9 | 16 | 7 |
| float | 24 | 11 | 12 | 11 | 15 | 14 | 13 | 11 | 12 | 13 |
| mcm | 24 | 1 | 2 | 3 | 7 | 8 | 6 | 6 | 6 | 5 |
| 20210312-Bouvier | 17 | 7 | 10 | 10 | 17 | 17 | 3 | 7 | 7 | 1 |
| 20221214-p4dfa-XiaoqiChen | 15 | 1 | 2 | 3 | 3 | 3 | 2 | 2 | 2 | 1 |
| brummayerbiere2 | 12 | 8 | 10 | 10 | 12 | 12 | 11 | 6 | 9 | 9 |
| 20230221-oisc-gurtner | 12 | 2 | 2 | 2 | 8 | 9 | 3 | 6 | 3 | 0 |
| pspace | 11 | 0 | 3 | 3 | 10 | 6 | 11 | 3 | 8 | 1 |
| brummayerbiere3 | 5 | 2 | 3 | 2 | 4 | 4 | 4 | 4 | 4 | 3 |
| bmc-bv-svcomp14 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 3 |
| RWS | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| 2019-Wolf-fmbench | 3 | 1 | 2 | 2 | 3 | 3 | 2 | 3 | 1 | 2 |
| 20190429-UltimateAutomizerSvcomp2019 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| wienand-cav2008 | 3 | 0 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 0 |
| calypto | 2 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| 2018-Goel-hwbench | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| 20220315-ecrw | 2 | 0 | 0 | 0 | 2 | 2 | 1 | 0 | 0 | 0 |
| fft | 2 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 0 |
| bmc-bv | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| brummayerbiere | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| ecc | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| 20230224-grsbits-truby | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| brummayerbiere4 | 1 | 0 | 0 | 0 | 1 | 1 | 1 | 1 | 0 | 0 |
| 20230321-UltimateAutomizerSvcomp2023 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| 2018-Mann | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

Solved by none: `galois` (1), `uum` (1), `stp_samples` (1).

## ours-2 to ours-3: reason-side bumping

ours-2 solved 82 more files than ours, but 16 fewer in `bruttomesso`
(29 against 45): it lost 20 that ours solved, 15 of them in under 5 s,
and gained 4. The cause was
failed-literal probing: the units it learns are true, yet with them the
search goes astray. ours-2 with probing turned off solves
`bruttomesso/core/ext_con_024_032_0256` in 0.04 s; with the 154 units
ours-2 learns on it in its first 3 s added as unit clauses, it runs past
20 s (ours runs past 20 s on it with or without them; ours-3 takes 0.79 s
without them and 0.14 s with them). CaDiCaL 3.1.0 solves the file with
the units in 0.07 s with all simplification off (`--plain`). With
`--bumpreason=false` or `--rephase=0` added it runs past 20 s; with any
one of 11 other search options turned off instead (lucky, stabilize,
stabilizeonly, walk, target, chrono, shrink, minimize, restart,
reluctant, phase) it stays under 0.5 s (one run each,
`reason_bumping/cadical_ablate_2026-12-04.txt`). `cdcl.ysu` rephases
already; reason-side bumping (also bumping the variables in the reasons
of the learnt clause's literals) was what it lacked.

Two smaller runs (the same code as in the full runs, or with the one
change named):

- All 74 `bruttomesso` files at 20 s, 8 at a time, answers not checked
  (`reason_bumping/bruttomesso_20s.csv`): ours 38, ours-2 20, ours-2
  without probing 59, ours-3 56. Two other changes to ours-2 did not help:
  no phase saving after a probe's conflict 19, probing only from the
  second simplification round 25.
- 200 hard files at 60 s, 15 at a time, every model and proof checked
  (`reason_bumping/hard200_60s.csv`; all checked): ours-2 97, ours-3 103,
  ours-3 without probing 99. The 200 (`hard200.txt`) were drawn with seed
  20261204 from the first run's rows while it was still running: 150 that
  ours did not solve and some other solver did, 30 that ours solved in
  over 2 s, 20 in under 2 s.

In the full runs, ours-3 solved 61 `bruttomesso` files and 35 more files
than ours-2 in all.

## Files

- `make_list.py`, `qfbv_2026.txt`: how the list was made, and the list.
- `run_fair.py`: the runner (`ONLY=ours` in the environment for ours-2
  and ours-3).
- `fair_table.py`: the tables above, from the CSVs:
  `python3 -I fair_table.py race_60s.csv ours-2=ours2_60s.csv ours-3=ours3_60s.csv fam`.
- `race_60s.csv`: the first run, one row per (file, solver).
- `ours2_60s.csv`, `ours3_60s.csv`: the runs of ours-2 and ours-3.
- `reason_bumping/`: the smaller runs above. `blast.py` writes the CNFs,
  `run_cnfs.py` and `run_checked.py` run them;
  `cadical_ablate_2026-12-04.txt` is CaDiCaL 3.1.0 `--plain` on
  `ext_con_024_032_0256` with ours-2's units, one search option off at a
  time.

The CSV columns: file, family, solver, the file's status, the answer
(sat, unsat, timeout, memout, unknown, or the exit code), seconds of wall
clock, and for our UNSAT answers the proof check's verdict.
