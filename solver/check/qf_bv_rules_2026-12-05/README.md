# The bit-blaster's word-level rules on 344 QF_BV problems, 2026-12-05

`bvblast.ysu` of the commit that adds this record, run on 344 of SMT-COMP
2026's QF_BV problems twice: with `-raw` (every term blasted as written,
as the bit-blaster did before the rules) and with the word-level rules
(the default). Two runs:

1. **Blasting:** every file both ways; the CNF's size, the time and the
   peak memory (`run_blast.py`, `blast_344.csv`).
2. **Solving:** the 51 files of the 344 that our solver lost to Bitwuzla
   in `../qf_bv_2026_fair_2026-12-04/`: both CNFs of each given to
   `cdcl.ysu` and to CaDiCaL 3.1.0 (`run_solve.py`, `solve_51.csv`).

`summarize.py` prints every number below from the two CSVs
(`summary.txt`).

## Setup

- **Problems:** the 2,540 files listed in
  `../qf_bv_2026_fair_2026-12-04/qfbv_2026.txt` (SMT-LIB 2025,
  non-incremental QF_BV, Zenodo record 15493090), in their folders.
  `pick.py` picks:
  - 300 at random: all 2,540 paths sorted in the en_US.UTF-8 collation,
    shuffled with Python's `random.Random(20261205)`, the first 300;
  - 51 that our solver of commit 6f5f3b7 did not answer in 60 s and
    Bitwuzla did, in that record's race: by family, the first 4 of each
    family's files shuffled with `random.Random(1)` (8 of Sage2).

  7 are in both, so 344 in all (`files_344.txt`, `files_lost51.txt`).
- **Programs:** built with `target/release/Y FILE.ysu -o NAME` (strict
  mode). `cdcl.ysu` is that of 6f5f3b7, unchanged by this commit.
  `bvblast.ysu` is this commit's, except that its header comment was 4
  lines shorter when it was run: built from the commit, the code is the
  same and only the source line numbers that its runtime checks report
  differ (by 4). CaDiCaL 3.1.0 built from its source, run as
  `cadical -q FILE.cnf`.
- **Limits:** blasting run: 60 s of wall clock and 8 GB for each blast (a
  systemd scope with `MemoryMax=8G` and no swap). Solving run: each blast
  300 s and 5 GB, then each solver 30 s and 5 GB on the CNF. 4 jobs at a
  time, each pinned with `taskset` to one CPU on a physical core of its
  own (CPUs 8, 12, 16 and 20, which are cores 8, 12, 0 and 4), `nice 10`.
- **Checks:** `cdcl` wrote its proof to `/dev/null`, so proofs are not
  checked here (the tests and the record above check them). Every answer
  is compared with the file's `:status`, with Bitwuzla's answer in the
  race above, and with the other answers for the same file.
- **Machine:** AMD Ryzen 9 9950X (16 cores, 32 threads), 48 GB, Linux
  7.3.6 (CachyOS), Python 3.14.
- **When (UTC+3):** 2026-12-05, 21:01 to 21:22: blasting 23 s, solving
  1,242 s. No game was running. Alongside: file edits and short reads,
  and a few `bvblast -smt` runs of under a second each on CPU 0, the other
  thread of core 0, which the CPU 16 worker used.

## Blasting: all 344 files

Every file was blasted both ways (exit 0 in all 688 runs).

| files | variables, `-raw` | variables, rules | ratio | clauses, `-raw` | clauses, rules | ratio |
|---|---|---|---|---|---|---|
| all 344 | 138,346,661 | 62,381,197 | 0.451 | 511,970,182 | 281,971,534 | 0.551 |
| the 293 picked at random only | 96,670,217 | 25,321,108 | 0.262 | 330,970,733 | 107,432,847 | 0.325 |
| the 51 lost | 41,676,444 | 37,060,089 | 0.889 | 180,999,449 | 174,538,687 | 0.964 |

With the rules, 310 files have fewer variables, 23 the same and 11 more:

| file | variables, `-raw` | variables, rules | ratio |
|---|---|---|---|
| Sage2/bench_5116 | 37,563 | 80,483 | 2.14 |
| spear/openldap_v2.3.35/servers_slapd_a_vc149789 | 493,882 | 947,218 | 1.92 |
| Sage2/bench_11736 | 19,204 | 32,891 | 1.71 |
| Sage2/bench_11124 | 60,066 | 91,920 | 1.53 |
| Sage2/bench_10946 | 15,796 | 23,705 | 1.50 |
| brummayerbiere3/isqrtadd | 4,259 | 6,163 | 1.45 |
| Sage2/bench_6633 | 203,314 | 243,400 | 1.20 |
| sage/app7/bench_4875 | 4,046 | 4,730 | 1.17 |
| Sage2/bench_11677 | 3,083 | 3,335 | 1.08 |
| Sage2/bench_8562 | 56,882 | 60,044 | 1.06 |
| Sage2/bench_10144 | 223,950 | 227,711 | 1.02 |

A sum is blasted flat, so it loses the sharing it had as written.
Sage2/bench_5116 evaluates polynomials in Horner form at 32 bits
(`(x 113 + y) 113 + z` and so on, by 113, 111, 110 or 99, in sums of 34
to 41 terms). Flat, a term's coefficient is a power such as `113^k` mod
2^32, which has 10.5 signed digits on average for k up to 60, so about 10
adders a term; a Horner step costs 3 (two for the product by 113, which
has 3 signed digits, and one for the next term). In
servers_slapd_a_vc149789, sums are built of shared sums (353 sums of up to
64 terms after the rules), and each blasts those again.

Time: 42.7 s in all with `-raw`, 33.1 s with the rules. The slowest file
both ways is brummayerbiere4/unconstrained09 (6.5 s raw, 6.9 s with the
rules, 6,068 MB both); then asp/Labyrinth/laby_22_22_08.lp (2.3 s raw,
4.4 s with the rules) and mcm/184 (2.9 s, 2.5 s).

By family (variables):

| family | files | `-raw` | rules | ratio |
|---|---|---|---|---|
| Sage2 | 96 | 19,535,687 | 6,845,395 | 0.350 |
| sage | 69 | 41,354,793 | 309,810 | 0.007 |
| 20221012-MCMPC | 50 | 332,342 | 278,027 | 0.837 |
| spear | 25 | 5,741,363 | 3,611,028 | 0.629 |
| bruttomesso | 15 | 1,017,744 | 1,000,700 | 0.983 |
| 20190311-bv-term-small-rw-Noetzli | 12 | 38,894 | 21,726 | 0.559 |
| asp | 10 | 6,864,802 | 3,897,893 | 0.568 |
| log-slicing | 10 | 3,263,766 | 1,607,758 | 0.493 |
| float | 8 | 2,848,408 | 2,399,189 | 0.842 |
| uclid | 8 | 10,646,266 | 366,548 | 0.034 |
| 20210312-Bouvier | 7 | 3,653,880 | 3,653,880 | 1.000 |
| mcm | 7 | 9,091,930 | 5,833,637 | 0.642 |
| 20230221-oisc-gurtner | 6 | 3,125,545 | 2,151,022 | 0.688 |
| 20210219-Sydr | 4 | 120,639 | 85,537 | 0.709 |
| 11 others | 17 | 30,710,602 | 30,319,047 | 0.987 |

## Solving: the 51 lost files, 30 s

Files answered (no proof checked, see Setup):

| CNF | `cdcl` | CaDiCaL |
|---|---|---|
| `-raw` | 1 | 17 |
| rules | 10 | 26 |

- **No wrong answer.** 49 files say `:status`; every answer agrees with
  it. Nobody answered the other 2 (20220315-ecrw, `unknown`). Every answer
  also agrees with Bitwuzla's in the race above, and no file got two
  different answers.
- With the rules, `cdcl` answers 9 files it did not answer without them
  (Sage2 5, Noetzli 2, picorv32_mutCY, Sydr jasper/predicate_82) and loses
  none.
- On the CNF with the rules, CaDiCaL answers 17 files that `cdcl` does
  not: the gap left in the SAT search. `cdcl` answers 1 that CaDiCaL
  does not (picorv32_mutCY).
- brummayerbiere4/unconstrained09 needs 6.1 GB to blast (see above), so
  under this run's 5 GB it ran out of memory both ways and has no CNF.

| family | files | `cdcl`, `-raw` | `cdcl`, rules | CaDiCaL, `-raw` | CaDiCaL, rules |
|---|---|---|---|---|---|
| Sage2 | 8 | 0 | 5 | 2 | 6 |
| 20190311-bv-term-small-rw-Noetzli | 4 | 0 | 2 | 2 | 4 |
| 20210312-Bouvier | 4 | 0 | 0 | 0 | 0 |
| 20230221-oisc-gurtner | 4 | 0 | 0 | 0 | 1 |
| bruttomesso | 4 | 0 | 0 | 4 | 4 |
| log-slicing | 4 | 0 | 0 | 2 | 3 |
| mcm | 4 | 1 | 1 | 3 | 3 |
| float | 3 | 0 | 0 | 0 | 1 |
| pspace | 3 | 0 | 0 | 0 | 0 |
| 20220315-ecrw | 2 | 0 | 0 | 0 | 0 |
| asp | 2 | 0 | 0 | 2 | 2 |
| brummayerbiere2 | 2 | 0 | 0 | 0 | 0 |
| brummayerbiere3 | 2 | 0 | 0 | 1 | 1 |
| 2019-Wolf-fmbench | 1 | 0 | 1 | 0 | 0 |
| 20210219-Sydr | 1 | 0 | 1 | 1 | 1 |
| 20230224-grsbits-truby | 1 | 0 | 0 | 0 | 0 |
| brummayerbiere4 | 1 | 0 | 0 | 0 | 0 |
| wienand-cav2008 | 1 | 0 | 0 | 0 | 0 |

## Files

- `pick.py`: writes `files_344.txt` and `files_lost51.txt`.
- `run_blast.py`, `blast_344.csv`: a row a file and mode (`raw` or
  `rules`): exit status, seconds, peak resident memory in MB, the CNF's
  variables and clauses.
- `run_solve.py`, `solve_51.csv`: a row a file, mode and solver
  (`cadical` or `ours`): the file's status, the blast's seconds, the
  CNF's size, the answer (`sat`, `unsat`, or `-` for none in time or
  memory) and seconds.
- `summarize.py`, `summary.txt`: the numbers above.
