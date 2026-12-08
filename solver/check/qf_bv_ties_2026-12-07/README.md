# Why `cdcl` searched in a worse order, 2026-12-07

`../qf_bv_gap_2026-12-06/` found that on the CNFs of the SAT gap `cdcl`
propagates at about CaDiCaL's rate but needs 1.8 to 220 times its
conflicts. This record finds the main cause and fixes it.

**The cause:** the heap that picks decisions in stable mode (VSIDS) broke
ties between variables of equal activity in an order nobody chose. Most
variables are never bumped, so most activities are equal (0). The heap
stopped sifting at an equal parent or child, so on a pop the last element
of the array moved to the top and stayed there. The variables are put in
the heap in the order 1 to n, so at the start it gave 1, then n, n - 1,
and so on. `bvblast` numbers the problem's inputs first, so `cdcl`
decided the gates before the inputs they compute.

**The fix** (`solver/cdcl.ysu`, `heap_up` and `heap_down`): CaDiCaL's
rule. Of two variables with the same activity the one with the smaller
index is higher in the heap (CaDiCaL's `score_smaller` compares indices
on equal scores).

| CNF (gap record) | before: 234ce4a, 300 s | with the rule |
|---|---|---|
| Sage2 bench_2689 (sat) | 73.5 s, 2,016,466 conflicts | 1.34 s, 9,112 |
| Sage2 bench_5001 (sat) | 186.6 s, 6,787k | 3.06 s, 14,163 |
| Sage2 bench_8817 (sat) | not in 300 s | 0.89 s, 14,793 |
| mcm 38 (unsat) | 159.5 s, 2,176k | 14.39 s, 298,023 |

"Before" is the gap record's `engine_300s.csv` (the `cdcl` of 234ce4a;
the memory fix of 329ef69 did not change the search); "with the rule" is
`cd3.csv` here, build T.

## Setup

- **Machine:** AMD Ryzen 9 9950X (16 cores, 32 threads; CPU i and i + 16
  share a core), 48 GB, Linux 7.3.6 (CachyOS).
- **CNFs:** the ones Step 1 of the gap record kept (written by the
  `bvblast` of 234ce4a); the 65 of its SAT gap are listed in its
  `satgap65.txt`. Four were used for most tests: Sage2 bench_2689,
  bench_5001, bench_8817 (all sat) and mcm 38 (unsat).
- **CaDiCaL:** 3.1.0, as in the gap record, run as
  `cadical -n FLAGS FILE.cnf` (`probe.py`). "near" is the gap record's
  "near cdcl": CaDiCaL with the 29 flags that turn off what `cdcl` lacks
  (read from `../qf_bv_gap_2026-12-06/engine.py`). Each variant replaces
  near's flags of the same name.
- **`cdcl` builds:** `variants.py` makes each source from ca0bd80's
  `solver/cdcl.ysu`; each was built with `target/release/Y NAME.ysu -o NAME`
  (sha256 below). base is ca0bd80's `cdcl.ysu` itself.
  - S: stable mode only (it starts stable and never switches). F: focused
    mode only.
  - S_noreph: S without rephasing. S_notgt: S without target phases.
    S_ph0: S with the initial phase false (and the rephasing to the
    initial or inverted phases swapped to match). S_nosimp: S simplifying
    before the search only. S_noreduce: S never deleting learnt clauses.
  - S_chk: S printing, at every 1000th decision of the search, how many
    free variables have a higher activity than the one decided.
  - S_tie: S with the tie rule. T: the full solver with the tie rule, the
    same as this commit's `cdcl.ysu` but for the comment above `heap_up`.
  - T1, T2, T8: T with three of the breaks below.
- **`cdcl` runs** (`cdprobe.py`): 3 at a time, pinned to CPUs 4-7, 8-11
  and 12-15, each in its own systemd scope (`MemoryMax=6G`, no swap),
  `nice 10`, the proof written to `/dev/null`, killed at the limit given.
  Its answers here are not checked; they are compared with each file's
  status. The 499-file run below checks every answer.

| build | sha256 |
|---|---|
| base | `68af1881a7f97bee66fcba6b15f51d388c7b596afd9421f8367525379382e4b6` |
| F | `13a1ea64f11afc25f3b9ff0f87d6a816236b35d2842825590b44c0c93392b776` |
| S | `64b4f9b85338dba6531b02829386f5c9d18cce442479ee5c89e35951cbffee25` |
| S_noreph | `696f2978f6a7c6949ff59046223cceb182789ec60d4460988df22e2903e446d7` |
| S_notgt | `d2f6dc3604dbd4d3ecae46659d3760b1ada642762326244550a4e2065ddd1c30` |
| S_ph0 | `579655a727b26738099f3a941237d04a7654d6a37680c2a0bc12ae5f64f95ef5` |
| S_nosimp | `e4011cd03e8611586bc87f01dc61289887ef82d72ca69ae803ec676b1d0da157` |
| S_noreduce | `5065f571374b0cd9c4d69b743fb4fe82f169d5038c255f6d34b915902cbeb5cb` |
| S_chk | `39acb54d594a2932cc5920379fa44600053f5fb57cf6949c5c75e808a5bac487` |
| S_tie | `e0df0b041652e7dbdf26ceb41d71849fd65a760d5dfa8d0e56c4140cba6edfdb` |
| T | `277a9b28eb5a595195d77c9f21d68038ec6bca43046c1b66491bcc59b3266703` |
| T1 | `485bda6ea1311525870358226d11f6f288be5399ea1c5851c764b90d93d65e92` |
| T2 | `a56479e7288582e3e3421bddca30874486575945cfa2f73726c3e4ba37e1e127` |
| T8 | `9a11c7e05e78c45d6c9a0ac40d4468902d1f55c38eb3aa151da7461b847fa4ef` |

(The source file's name is in the binary, so these differ from builds of
the same source named `cdcl.ysu`.)

## How it was found

All times UTC+3, 2026-12-07. Before each timed run `pgrep -x sober` and
`pgrep -x steam` found nothing. Unless said otherwise, nothing else ran
alongside but short commands reading files.

1. **CaDiCaL's Sage2 wins come from stable mode** (`probe1.csv`,
   19:17:20 to 19:21:04, 120 s). near with one change at a time on the
   four CNFs. Focused mode only: 47.8 and 51.3 s (1.18 and 1.30 million
   conflicts) on bench_5001 and bench_2689, and not in 120 s on
   bench_8817 and mcm 38. Stable mode only: all four in 2.7 to 8.4 s.
   Every other single change answered all four, in at most 23.9 s.
2. **`cdcl`'s stable mode fails there** (`cd1.csv`, 19:22:05 to
   19:28:03, 120 s). S answered none of the three Sage2 files in 120 s
   (mcm 38 in 110.6 s); F answered bench_2689 in 6.4 s and nothing else.
3. **No part of `cdcl`'s stable mode is to blame alone** (`cd2.csv`,
   19:29:49 to 19:34:49, 60 s). S_noreph, S_notgt, S_ph0, S_nosimp and
   S_noreduce: none answered any of the three Sage2 files.
4. **In CaDiCaL's stable mode only the scores matter much**
   (`probe2.csv`, 19:35:17 to 19:37:32, 60 s). Stable-only CaDiCaL with
   one part off. Without elimination it lost bench_2689 and took 58.1 s
   on bench_5001. With `--score=false` (the focused queue in place of
   VSIDS) it took 324,625 conflicts on bench_2689 against 8,645 and lost
   bench_8817. Every other part off answered all three in at most 10.8 s.
5. **`cdcl`'s heap is right about activities** (`heapcheck.txt`, 19:38:05
   to 19:38:46, S_chk on bench_2689 for 40 s, CPUs 8-11). At 8,516
   decisions (decision 56,000 to 9,182,000, with 42,959 to 218,949 free
   variables) no free variable had a higher activity than the one
   decided. So the difference had to be among equal activities.
6. **The tie rule** (`cd3.csv`, 19:39:33 to 19:39:51, 120 s). S_tie
   answered all four in 0.47 to 9.22 s, T as in the table above.
7. **The 65 CNFs of the SAT gap** (`t65.csv`, `t65.log`, T, 60 s each,
   19:40:10 to about 19:58). T answered 17 (9 sat, 8 unsat), none against
   a file's status: 12 of the 15 Sage2 files, all 3 mcm, 1 of 12
   bruttomesso (simple_processors_008_004_0008, 57.8 s), 1 of 19
   log-slicing (bvslt_5000, 52.2 s); 4 under 10 s, 14 under 30 s. Before,
   the `cdcl` of 234ce4a answered none of the 65 in the time it had. The
   60 s here is a little more than the gap record's budgets (60 s minus
   the blast, 59.29 to 59.98 s on these). Alongside, on CPUs 16-19 (sharing
   cores with 0-3, none with the runs): the trials and tests below and
   the first pass of the breaks, and the builds of the 499-file run on
   CPUs 0-3 (19:56:36 to 19:56:48).

## The test

`tests/cdcl.rs`, `stable_decisions_take_the_smaller_index_of_equal_activities`:
16 problems shaped like Sage2 (`sage_like`: 64 words, each read
little-endian from four 8-bit inputs; 120 assertions about sums of up to
two words and products `(a - b) c`, 30% products, 40% equalities to the
value at a planted assignment, the rest `bvule` ordered to hold there), so
every one is SAT. Each is blasted by `bvblast` and solved by `cdcl`; each
model must give every variable once and make every clause true, and the
median of the 16 conflict counts may be at most 4,000 (2,054 when the
test was written; 14,617 with ca0bd80's `cdcl`). `sage_like.py` makes the
same problems outside the test.

- **Finding a shape** (`explore.txt`, 19:40:42 to 19:42:45, CPUs 16-19,
  not in a memory-capped scope, each run under 3 s): factoring circuits
  and planted terms moved both ways with the rule (on 8 factoring
  formulas T took fewer conflicts on 3, on 12 planted problems on 6).
  Sage2's shape with comparisons only was answered with 0 conflicts by
  both. With equalities added the rule cut conflicts on most problems
  (on the 18 problems of the last trial, 13 fewer, by up to 28 times).
- **The median, not the sum:** one problem can move tenfold either way
  when decisions change. A first version (the sum over 8 problems of 48
  words and 90 assertions, at most 41,000) let three breaks pass (T1, T2,
  T8). `sweep.csv` (`sweep.log`, 20:01:24 to 20:02:19, 60 s) ran base, T,
  T2 and T8 on 16 problems of each size:

| problems | base | T | T2 | T8 |
|---|---:|---:|---:|---:|
| 48 words, 90 assertions: median | 11,895.5 | 1,683 | 3,898 | 1,578.5 |
| the same: sum | 207,691 | 69,546 | 96,859 | 44,547 |
| 64 words, 120 assertions: median | 14,617 | 2,054.5 | 7,908.5 | 2,072 |
| the same: sum | 359,473 | 115,840 | 184,618 | 119,130 |

## Breaks (`breaks.py`, `breaks.txt`)

Ten breaks of the rule, one at a time, each running all of
`tests/cdcl.rs` (CPUs 16-19, a 16 GB scope, `nice 19`); `head` runs the
tests with ca0bd80's `cdcl.ysu`. First pass 19:56 to 20:00, against the
first version of the test; second pass 20:03:59 to 20:12:14, against the
test as committed.

| break | first test | committed test (median) |
|---|---|---|
| head (ca0bd80, control) | fails | fails (14,617) |
| T1 sift up: an equal parent stops it (the old rule) | passes | fails (5,052) |
| T2 sift up: past an equal parent always | passes | fails (7,908) |
| T3 sift up: tie reversed | fails | fails (9,319) |
| T4 sift down: the right child only if higher (the old rule) | fails | fails (10,607) |
| T5 sift down: the right child on any tie | fails | fails (12,583) |
| T6 sift down: child tie reversed | fails | fails (11,806) |
| T7 sift down: an equal child stops it (the old rule) | fails | fails (12,368) |
| T8 sift down: past an equal child always | passes | **passes** |
| T9 sift down: stop tie reversed | fails | fails (14,273) |
| T10 all three ties reversed | fails | fails (10,410) |

**T8 survives.** It still takes the smaller-index child of two equal
ones, so it differs from the rule only when the variable sinking has a
smaller index than its equal children: then it sinks below them and is
decided later. On the 16 problems of the test its median is 2,072 against
2,054.5, so no test of this size tells the two apart. On the four real
CNFs (`cd4.csv`, 20:00:21 to 20:00:53, 120 s) it is mixed: 8,121 against
9,112 conflicts on bench_2689 and 267,037 against 298,023 on mcm 38, but
31,927 against 14,163 on bench_5001 and 192,491 against 14,793 on
bench_8817. The committed rule is CaDiCaL's.

No break can make an answer wrong: each keeps the heap ordered by
activity and changes only which of the free variables of highest
activity is decided first. Every UNSAT answer still needs a proof that
`lrat_check` accepts, and every model is checked against every clause.

## The 499 files (`m499_tie.csv`, `run.sh`, `solve.py`)

- **Files** (`list499.txt`): the 499 of `../qf_bv_products_2026-12-06/`:
  the 344 of the rules record (300 of the 2,540 drawn at random and the
  51 that 6f5f3b7 lost to Bitwuzla, 7 in both) and the 237 that 6f5f3b7
  left unsolved, 82 in both. They are chosen around our losses, so the
  counts below say nothing about the whole division.
- **Run:** the race's limits: 60 s of wall clock for `bvblast` and `cdcl`
  together, a 6 GB scope with no swap, 4 at a time each pinned to 4
  physical cores of its own (CPUs 4k to 4k + 3), `nice 10`, files
  shuffled with the seed 20261206; no CaDiCaL. Every UNSAT proof through
  `lrat_check`; every model read back through the map, its values
  asserted into the original file, and z3 5.0.0 must answer sat.
- **Builds:** `bvblast` of ca0bd80
  (`3df126ac423f10f8199d5707cbbb7c3aa78b4526d1fc1fcc9832e87945bc4030`),
  this commit's `cdcl.ysu`
  (`d7410c860a1b6dfa701bcbbc59b26a04876d6a68373889f064e50c4b0b1c3669`),
  `lrat_check` (`ec45c6e525f749127ffd618a37fe7def34241905717cd5f3bdcf4d336da34a44`).
- **When:** 20:12:34 to 20:53. No game was running at the start.
  Alongside: short commands only (writing this record, reading CSVs, one
  `git push`).

**Results:** 355 answered (200 sat, 155 unsat); all 155 proofs and all
200 models accepted; no answer against a file's status or a Bitwuzla
answer. 141 ran out of time and 3 out of memory (`bvblast` on oisc-gurtner
AND-NESTED-32-32; `cdcl` on brummayerbiere4 unconstrained09 and
oisc-gurtner SRLI-SAFE-1024-1024, as in `../qf_bv_memory_2026-12-07/`).

Beside ours-3 (6f5f3b7, `../qf_bv_2026_fair_2026-12-04/ours3_60s.csv`)
and two rivals in that race (`race_60s.csv`; the same machine and limits,
2026-12-04), files answered:

| family | files | ours-3 (6f5f3b7) | this commit | cvc5 | Bitwuzla-MachBV |
|---|---:|---:|---:|---:|---:|
| Sage2 | 158 | 76 | 144 | 140 | 155 |
| sage | 69 | 69 | 69 | 69 | 69 |
| 20221012-MCMPC | 50 | 50 | 50 | 50 | 50 |
| log-slicing | 30 | 0 | 1 | 16 | 22 |
| spear | 25 | 25 | 25 | 24 | 25 |
| bruttomesso | 23 | 10 | 10 | 22 | 22 |
| mcm | 21 | 0 | 5 | 3 | 4 |
| 20190311-bv-term-small-rw-Noetzli | 17 | 7 | 17 | 9 | 17 |
| asp | 17 | 7 | 9 | 8 | 10 |
| float | 16 | 3 | 7 | 5 | 7 |
| 20230221-oisc-gurtner | 10 | 0 | 0 | 1 | 6 |
| 20210312-Bouvier | 9 | 2 | 2 | 1 | 9 |
| uclid | 8 | 8 | 8 | 8 | 8 |
| pspace | 8 | 0 | 0 | 5 | 7 |
| 20210219-Sydr | 4 | 3 | 4 | 3 | 4 |
| wienand-cav2008 | 3 | 0 | 1 | 1 | 1 |
| brummayerbiere2 | 3 | 1 | 2 | 0 | 3 |
| brummayerbiere3 | 3 | 0 | 0 | 2 | 2 |
| fft | 2 | 0 | 0 | 1 | 1 |
| 20220315-ecrw | 2 | 0 | 0 | 0 | 2 |
| bmc-bv-svcomp14 | 1 | 1 | 1 | 1 | 1 |
| brummayerbiere4 | 1 | 0 | 0 | 0 | 1 |
| 2019-Wolf-fmbench | 1 | 0 | 0 | 0 | 1 |
| 7 other families | 18 | 0 | 0 | 0 | 0 |
| all | 499 | 262 | 355 | 369 | 427 |

- **Against ours-3:** 95 more and 2 fewer (Sage2 bench_15461 and
  bruttomesso ext_con_028_064_0256, out of time now). Not all of the 95
  are the tie rule's: between 6f5f3b7 and this commit came the word-level
  rules, sum forms and product keys of `bvblast` and the memory fix of
  `cdcl`.
- **On the 237 that 6f5f3b7 left unsolved:** the solver of 234ce4a
  answered 68 (`../qf_bv_gap_2026-12-06/`, Step 1); this commit answers
  95: 66 of those 68 (not Sage2 bench_11937, 12.5 s then, nor
  bruttomesso ext_con_036_064_0256, 39.3 s then), 19 of the 65 of the SAT
  gap and 10 of the 43 of the CNF gap (7 of those 10, 6 Noetzli files and
  wienand commute08, are CNFs the product keys of ca0bd80 changed; the
  other 3 are two float files and brummayerbiere2 smulov2bw192).

### The rule alone (`m499_ca0bd80.csv`)

ca0bd80's solver on the same 499 files, the same limits and order, which
separates the tie rule from everything else. Its build differs from the
one above only in `cdcl`
(`018e2443fc2ffd75066048f01a48b7320a72325af6c7956f508da4371870eb9d`).
`run.sh` runs both builds one after the other; it was stopped after the
first so the test suites could run on a quiet machine (20:53:47 to
21:47:19), and its second half was then started by hand with the same
command. **When:** 21:48:13 to 22:33:21. No game was running at the
start. Alongside: short commands only (editing `solver/README.md`,
reading CSVs).

**Results:** 336 answered (189 sat, 147 unsat); all 147 proofs and all
189 models accepted; no answer against a file's status or a Bitwuzla
answer. 160 ran out of time and the same 3 out of memory. With the rule
(a3c7922), **22 more and 3 fewer**. Of the 95 that a3c7922 answers and
ours-3 does not, ca0bd80 already answers 74 and 21 come with the rule;
ca0bd80 against ours-3 is 76 more and 2 fewer (the word-level rules, sum
forms and product keys of `bvblast`, and the memory fix of `cdcl`).

| family | files | ca0bd80 | a3c7922 (the rule) |
|---|---:|---:|---:|
| Sage2 | 158 | 133 | 144 |
| mcm | 21 | 2 | 5 |
| asp | 17 | 7 | 9 |
| float | 16 | 5 | 7 |
| brummayerbiere2 | 3 | 1 | 2 |
| log-slicing | 30 | 0 | 1 |
| bruttomesso | 23 | 11 | 10 |
| the other 23 families | 231 | 177 | 177 |
| all | 499 | 336 | 355 |

- **Gained (22, 12 sat and 10 unsat):** 12 Sage2 files (bench_2689 in
  1.58 s, bench_8817 in 1.22 s, bench_5001 in 4.00 s, the other 9 in 3.0
  to 36.3 s), mcm 38, 49 and 85 (15.7 to 28.1 s), two asp, two float, and
  brummayerbiere2 smulov2bw192, bruttomesso simple_processors_008_004_0008
  and log-slicing bvslt_5000 (57.8, 56.2 and 51.6 s, close to the limit).
- **Lost (3):** Sage2 bench_11937 (sat, 11.24 s with ca0bd80) and
  bruttomesso ext_con_028_064_0256 and ext_con_036_064_0256 (unsat, 38.71
  and 37.70 s). Above, against ours-3 or 234ce4a, 4 were lost: these 3
  and Sage2 bench_15461, which ca0bd80 does not answer either.
- **On the 333 both answer:** 548.0 s in all with the rule against 897.3
  s. The most slower with the rule: asp graph-colouring nodes=135
  instance 2 by 23.48 s, bruttomesso ext_con_048_032_0512 by 11.47 s;
  the most faster: Sage2 bench_11755 by 38.75 s, bench_10855 by 37.98 s.

## Scripts and data

- `variants.py REPO OUTDIR`: the sources of the builds above.
- `probe.py CADICAL OUT_CSV LIMIT_S CNF... -- NAME=flags,...`: CaDiCaL
  runs (`probe1.csv`, `probe2.csv`).
- `cdprobe.py OUT_CSV LIMIT_S BIN... -- CNF...`: `cdcl` runs (`cd1.csv`
  to `cd4.csv`, `t65.csv`, `sweep.csv`).
- `gen_planted.py`, `gen_sage.py`, `try.sh`, `try2.sh`: the trials of
  `explore.txt` (which also has the factoring commands' output, made with
  `../factor_cnf.py`); `sage_like.py SEED WORDS M PROD EQ OUT`: the
  test's problems (`sweep.csv` used `SEED 48 90 300 400` and
  `SEED 64 120 300 400`, seeds 1 to 16).
- `breaks.py REPO OUT_TXT [NAME...]`: the breaks.
- `run.sh WORK Z3 LIBDIR RACE_CSV`, `solve.py`, `list499.txt`: the
  499-file runs (`m499_tie.csv`, `m499_ca0bd80.csv`, `run.log`).
- `summarize.py`: prints every number of this README from these files.
