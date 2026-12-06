# Sums blasted by the ways they were written, on 344 QF_BV problems, 2026-12-06

`bvblast.ysu` of the commit that adds this record (the forms) against that
of commit efa8917 (the rules alone), on the same 344 problems as
`../qf_bv_rules_2026-12-05/`. Three modes:

- `raw`: this commit's bit-blaster with `-raw` (every term blasted as
  written, no rules);
- `rules`: efa8917's bit-blaster (the word-level rules, every sum blasted
  flat or from a shorter sum);
- `forms`: this commit's bit-blaster (the rules, and each sum blasted the
  cheapest of the ways it was written or can be built).

Three runs:

1. **Blasting:** every file in all three modes; the CNF's size, the time
   and the peak memory (`run_blast.py`, `blast_344.csv`).
2. **Solving:** the 51 files that our solver of commit 6f5f3b7 lost to
   Bitwuzla in `../qf_bv_2026_fair_2026-12-04/`: the `rules` and `forms`
   CNFs of each given to `cdcl.ysu` and to CaDiCaL 3.1.0 (`run_solve.py`,
   `solve_51.csv`).
3. **Checking:** every one of the 344 files blasted with `forms` and a map
   of its constants, the CNF given to CaDiCaL for 10 s, every UNSAT answer
   compared with the file's status, every model checked against every
   clause of the CNF and then put into the original problem, which z3 must
   find satisfiable (`run_check.py`, `check_344.csv`).

`summarize.py` prints every number below from the three CSVs
(`summary.txt`).

## Setup

- **Problems:** `../qf_bv_rules_2026-12-05/files_344.txt` (300 of SMT-COMP
  2026's 2,540 QF_BV problems at random and the 51 lost files, 7 in both)
  and `files_lost51.txt` there; how they were picked is in that record.
- **Programs:** built with `target/release/Y FILE.ysu -o NAME` (strict
  mode). `bvblast.ysu`: this commit's and efa8917's. `cdcl.ysu`: that of
  6f5f3b7, unchanged since. CaDiCaL 3.1.0 built from its source, run as
  `cadical -q FILE.cnf` (solving run) and `cadical -q
  --modelalllits=true FILE.cnf` (checking run, so that every variable is in
  the model). z3 5.0.0.
- **Limits:** blasting run: each blast 60 s of wall clock and 8 GB (a
  systemd scope with `MemoryMax=8G` and no swap). Solving run: each blast
  300 s and 5 GB, then each solver 30 s and 5 GB. Checking run: the blast
  60 s and 8 GB, CaDiCaL 10 s, z3 120 s. 4 jobs at a time, each pinned
  with `taskset` to one CPU on a physical core of its own (CPUs 8, 12, 16
  and 20), `nice 10`.
- **Machine:** AMD Ryzen 9 9950X (16 cores, 32 threads), 48 GB, Linux
  7.3.6 (CachyOS), Python 3.14.
- **When (UTC+3):** 2026-12-06: blasting 04:57:00 to 04:57:38, solving to
  05:17:03, checking to 05:20:36. No game was running. Alongside: a
  browser, a chat client, an editor and an idle Steam client, and, at the
  start, a note written to a file and one comparison of two CSV files of
  under a second.
- A first run, at 02:08, was stopped during its solving run and is not
  used. Its blasting run gave the same sizes as this one in every mode.

## Blasting: all 344 files

Every file was blasted in all three modes (exit 0 in all 1,032 runs).
`-raw` here and in the record above give the same CNF sizes on every file,
and so do efa8917's rules.

| files | variables, `raw` | `rules` | `forms` | `forms` / `rules` | clauses, `raw` | `rules` | `forms` | `forms` / `rules` |
|---|---|---|---|---|---|---|---|---|
| all 344 | 138,346,661 | 62,381,197 | 58,705,596 | 0.941 | 511,970,182 | 281,971,534 | 269,436,809 | 0.956 |
| the 293 picked at random only | 96,670,217 | 25,321,108 | 22,367,246 | 0.883 | 330,970,733 | 107,432,847 | 97,352,918 | 0.906 |
| the 51 lost | 41,676,444 | 37,060,089 | 36,338,350 | 0.981 | 180,999,449 | 174,538,687 | 172,083,891 | 0.986 |

Against `raw`, `forms` has 0.424 of the variables and 0.526 of the
clauses (the rules alone: 0.451 and 0.551). With the forms, 159 files
have fewer variables than with the rules, 177 the same and 8 more. No file
has more variables than with `-raw`.

The 11 files that the rules alone made larger than `-raw`:

| file | variables, `raw` | `rules` | `forms` | `forms` / `raw` |
|---|---|---|---|---|
| Sage2/bench_5116 | 37,563 | 80,483 | 27,477 | 0.731 |
| spear/openldap_v2.3.35/servers_slapd_a_vc149789 | 493,882 | 947,218 | 240,775 | 0.488 |
| Sage2/bench_11736 | 19,204 | 32,891 | 14,115 | 0.735 |
| Sage2/bench_11124 | 60,066 | 91,920 | 30,949 | 0.515 |
| Sage2/bench_10946 | 15,796 | 23,705 | 5,085 | 0.322 |
| brummayerbiere3/isqrtadd | 4,259 | 6,163 | 4,259 | 1.000 |
| Sage2/bench_6633 | 203,314 | 243,400 | 29,697 | 0.146 |
| sage/app7/bench_4875 | 4,046 | 4,730 | 3,902 | 0.964 |
| Sage2/bench_11677 | 3,083 | 3,335 | 3,023 | 0.981 |
| Sage2/bench_8562 | 56,882 | 60,044 | 30,303 | 0.533 |
| Sage2/bench_10144 | 223,950 | 227,711 | 90,407 | 0.404 |

The 8 files larger with the forms than with the rules:

| file | clauses, `rules` | `forms` | ratio | variables, `rules` | `forms` | ratio |
|---|---|---|---|---|---|---|
| sage/app9/bench_2961 | 83,888 | 90,089 | 1.074 | 22,091 | 23,492 | 1.063 |
| sage/app9/bench_2972 | 81,914 | 87,778 | 1.072 | 21,631 | 22,946 | 1.061 |
| sage/app8/bench_224 | 79,229 | 84,510 | 1.067 | 21,019 | 22,234 | 1.058 |
| sage/app9/bench_3007 | 74,730 | 78,923 | 1.056 | 19,928 | 20,838 | 1.046 |
| Sage2/bench_3310 | 250,485 | 250,985 | 1.002 | 67,354 | 67,521 | 1.002 |
| 20230221-oisc-gurtner/SRLI-SAFE-64-64 | 407,152 | 407,636 | 1.001 | 95,101 | 95,263 | 1.002 |
| asp/SchurNumbers/20.14.schur.lp | 124,422 | 124,432 | 1.000 | 33,093 | 33,094 | 1.000 |
| asp/SchurNumbers/15.10.schur.lp | 140,465 | 140,472 | 1.000 | 36,686 | 36,687 | 1.000 |

The ways are chosen by a count of adder cells, an estimate. On
sage/app9/bench_2961 the four searches estimate 5,890 to 5,951 half
cells, and the ways kept blast larger than efa8917's. Why the estimate
misses there is not known yet.

The largest gains (clauses, `forms` against `rules`): Sage2/bench_6633
834,460 to 94,834 (0.114), Sage2/bench_10946 0.201,
servers_slapd_a_vc149789 0.254, Sage2/bench_11124 0.336,
Sage2/bench_5116 0.340, Sage2/bench_10144 0.396, Sage2/bench_6883
0.417, Sage2/bench_11736 0.426.

Time: 46.9 s in all with `raw`, 35.1 s with `rules`, 41.9 s with
`forms`. The slowest file in every mode is
brummayerbiere4/unconstrained09 (6.9, 7.0 and 7.1 s, 6,068 MB with the
rules or forms); then asp/Labyrinth/laby_22_22_08.lp (2.7, 4.7 and 6.1 s)
and mcm/184 (3.6, 2.9 and 3.2 s).

By family (clauses):

| family | files | `raw` | `rules` | `forms` | `forms` / `rules` |
|---|---|---|---|---|---|
| Sage2 | 96 | 68,224,461 | 24,198,227 | 16,399,220 | 0.678 |
| sage | 69 | 140,438,967 | 1,095,184 | 1,044,744 | 0.954 |
| 20221012-MCMPC | 50 | 1,197,853 | 1,040,175 | 1,007,506 | 0.969 |
| spear | 25 | 20,647,445 | 15,829,562 | 13,404,617 | 0.847 |
| bruttomesso | 15 | 3,031,392 | 2,997,259 | 2,997,259 | 1.000 |
| 20190311-bv-term-small-rw-Noetzli | 12 | 133,060 | 75,743 | 75,743 | 1.000 |
| asp | 10 | 22,161,744 | 18,122,165 | 18,122,182 | 1.000 |
| log-slicing | 10 | 8,701,442 | 4,551,676 | 4,551,676 | 1.000 |
| float | 8 | 11,604,001 | 9,988,584 | 9,673,621 | 0.968 |
| uclid | 8 | 30,949,765 | 959,014 | 862,397 | 0.899 |
| 20210312-Bouvier | 7 | 14,175,401 | 14,175,401 | 14,175,401 | 1.000 |
| mcm | 7 | 35,535,614 | 25,029,683 | 25,029,683 | 1.000 |
| 20230221-oisc-gurtner | 6 | 13,208,118 | 23,546,855 | 21,835,683 | 0.927 |
| 20210219-Sydr | 4 | 488,354 | 299,077 | 245,040 | 0.819 |
| brummayerbiere3 | 2 | 22,165 | 29,137 | 22,165 | 0.761 |
| 10 others | 15 | 141,450,400 | 140,033,792 | 139,989,872 | 1.000 |

20230221-oisc-gurtner has fewer variables with the rules than with `-raw`
(0.688 of them; 0.528 with the forms) but more clauses (1.78 times; 1.65
with the forms). This record does not look into it.

## Solving: the 51 lost files, 30 s

Files answered (no proof checked: `cdcl` wrote its proof to `/dev/null`;
the tests and `../qf_bv_2026_fair_2026-12-04/` check proofs):

| CNF | `cdcl` | CaDiCaL |
|---|---|---|
| `rules` | 9 | 25 |
| `forms` | 9 | 26 |

- **No wrong answer.** 49 files say `:status`; every answer agrees with
  it. Nobody answered the other 2 (20220315-ecrw, `unknown`). No file got
  two different answers.
- `cdcl` answers 2 files with the forms that it does not without
  (Sage2/bench_10946 in 0.01 s, its CNF 0.20 of the clauses; Sage2/bench_4375
  in 19.8 s) and loses 2 (Sage2/bench_12155 and bench_15866, both
  satisfiable, answered without the forms in 15.5 and 9.1 s). Their CNFs
  with the forms have 0.60 of the clauses; given 300 s afterwards (the
  same machine, CPUs 8 and 12, `cdcl_300s.txt`), `cdcl` answers them in
  31.6 and 69.4 s. CaDiCaL answers both in 30 s either way.
- CaDiCaL answers 2 files with the forms that it does not without
  (Sage2/bench_4375 in 3.6 s, log-slicing/bvslt_13916 in 29.8 s, a CNF the
  same size both ways) and loses 1 (float/test_v7_r7_vr5_c1_s19694,
  answered in 22.7 s without).
- Answers near the 30 s limit move between runs: in the record above, on
  the same `rules` CNFs, `cdcl` also answered
  2019-Wolf-fmbench/picorv32_mutCY (29.94 s; 30.02 s here, no answer) and
  CaDiCaL log-slicing/bvslt_13916 (28.49 s; no answer here).
- On the CNFs with the forms, CaDiCaL answers 17 files that `cdcl` does
  not, and `cdcl` none that CaDiCaL does not: the gap left in the SAT
  search.
- brummayerbiere4/unconstrained09 needs 6.1 GB to blast, so under this
  run's 5 GB it has no CNF in either mode.

| family | files | `cdcl`, `rules` | `cdcl`, `forms` | CaDiCaL, `rules` | CaDiCaL, `forms` |
|---|---|---|---|---|---|
| Sage2 | 8 | 5 | 5 | 6 | 7 |
| 20190311-bv-term-small-rw-Noetzli | 4 | 2 | 2 | 4 | 4 |
| 20210312-Bouvier | 4 | 0 | 0 | 0 | 0 |
| 20230221-oisc-gurtner | 4 | 0 | 0 | 1 | 1 |
| bruttomesso | 4 | 0 | 0 | 4 | 4 |
| log-slicing | 4 | 0 | 0 | 2 | 3 |
| mcm | 4 | 1 | 1 | 3 | 3 |
| float | 3 | 0 | 0 | 1 | 0 |
| asp | 2 | 0 | 0 | 2 | 2 |
| brummayerbiere3 | 2 | 0 | 0 | 1 | 1 |
| 20210219-Sydr | 1 | 1 | 1 | 1 | 1 |
| 7 others | 11 | 0 | 0 | 0 | 0 |

## Checking: all 344 files, 10 s

CaDiCaL answered 287 of the 344 CNFs made with the forms in 10 s: 150 SAT
and 137 UNSAT; 57 had no answer. Every file was blasted (with its map).

- Every UNSAT answer is on a file whose status is `unsat` (137 of 170).
- Every SAT model made every clause of its CNF true, and with the values
  the map gives the declared constants asserted, z3 found the original
  problem satisfiable: 150 of 150, of which 99 on files whose status is
  `sat` and 51 on files whose status is `unknown`.
- No verdict other than `ok`.

## Files

- `run_blast.py`, `blast_344.csv`: a row a file and mode (`raw`, `rules`
  or `forms`): exit status, seconds, peak resident memory in MB, the CNF's
  variables and clauses.
- `run_solve.py`, `solve_51.csv`: a row a file, mode (`rules` or `forms`)
  and solver (`cadical` or `ours`): the file's status, the blast's
  seconds, the CNF's size, the answer (`sat`, `unsat`, or `-` for none in
  time or memory) and seconds.
- `run_check.py`, `check_344.csv`: a row a file: its status, CaDiCaL's
  answer (`sat`, `unsat`, `-` for none in time) and the verdict (`ok`, or
  what failed).
- `cdcl_300s.txt`: the two 300 s runs above.
- `summarize.py`, `summary.txt`: the numbers above.
