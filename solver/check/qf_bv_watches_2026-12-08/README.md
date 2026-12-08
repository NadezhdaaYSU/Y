# Why `cdcl` learnt long clauses, 2026-12-08

After the tie rule of `../qf_bv_ties_2026-12-07/`, `cdcl` still found no
answer for SMT-COMP's brummayerbiere3/minxor016 (a CNF of 1,609 variables
and 6,817 clauses) in 600 s, while CaDiCaL cut down to about what `cdcl`
has answers it in 23,290 conflicts. This record finds the cause and fixes
it.

**The cause:** the order of the watch lists. `cdcl` keeps each literal's
watches in a linked list and put every new or moved watch at the front.
CaDiCaL keeps watches in arrays, adds each at the end and walks each
array from the start, so it visits a literal's watches oldest first. Of
the two, where a moved watch goes is what counts here: with moved
watches at the end and new clauses' watches at the front (break W1
below) the solver does about as well as this commit, and with moved
watches at the front (W2) as badly as before. With the old order
`cdcl`'s learnt clauses were long: on minxor016 they had 29.2 literals
at 30,000 conflicts (24.9 now) and 37.6 at 200,000 (LBD 15.4, then
22.7); CaDiCaL's had 23.7 over its whole run. Why the order changes the
search this much was not measured (which clauses became reasons, for
one).

**The fix** (`solver/cdcl.ysu`, `attach` and `propagate`): each list
also keeps its last slot, in a second half of `head` (`head[hn + l]`,
`hn = head.len() / 2`, -1 for an empty list), and a new or moved watch
goes to the end of its list. Nothing else changes; `head` is twice as
long (4 bytes more for each literal).

| problem | a3c7922 | this commit |
|---|---|---|
| minxor016 | no answer in 600 s (6,972,062 conflicts) | 34,457 conflicts, 0.40 s |
| minXOR, 6 bits | 3,384 | 1,519 |
| minXOR, 8 bits | 17,325 | 4,672 |
| minXOR, 10 bits | 78,022 | 8,879 |
| minXOR, 12 bits | 333,345 | 10,373 |
| minXOR, 14 bits | 1,972,339 | 26,289 |

The minXOR rows are `gen_minxor.py`'s problems (the same question as
minxor016, our own encoding) through `bvblast` (`cmp.txt`); conflicts.

## Setup

- **Machine:** AMD Ryzen 9 9950X (16 cores, 32 threads; CPU i and i + 16
  share a core), 48 GB, Linux 7.3.6 (CachyOS).
- **CNF:** minxor016 blasted by the `bvblast` of a3c7922 (the same bytes
  as `../qf_bv_gap_2026-12-06/`'s CNF from 234ce4a's), sha256
  `976336425fa543ac0166648d8929b17071012561f6444f31b8abd150cf8343eb`.
- **CaDiCaL:** 3.1.0 (e4d9bd93). "near" is CaDiCaL with the 29 flags of
  the gap record's "near cdcl", which turn off what `cdcl` lacks
  (`near.sh`). `simplify.sh` had it write minxor016 after 1 and after 3
  rounds of its simplification, before any conflict: `cad_P1.cnf` and
  `cad_P3.cnf` (1,609 variables; 3,866 and 4,067 clauses).
- **`cdcl` builds:** `variants/NAME.diff` turns a3c7922's
  `solver/cdcl.ysu` into the source of build NAME, each built with
  `target/release/Y NAME.ysu -o NAME`; `SHA256` lists every build.
  - STAT: a3c7922's solver printing statistics every 10,000 conflicts and
    stopping at 200,000 (`make_stats.py`); its search is the same.
  - N_simp, N_reduce, N_rsb: STAT without simplification, clause
    deletion or reason-side bumping. N_stable, N_focused: stable or
    focused mode only.
  - P: STAT with all of these off and focused mode only (the bare core).
    P_nors: no restarts; P_noreph: no rephasing.
  - R_m110, R_slow, R_both (from STAT) and P_m110, P_slow, P_both (from
    P): CaDiCaL's focused restart rule (a margin of 1.10 for our 1.25,
    the slow LBD average over 100,000 conflicts for our 4,096, or both).
    P_both_ph0: P_both deciding true first.
  - A_mode, A_reduce, A_simp, A_rsb: P_both_ph0 with mode switching,
    clause deletion, simplification or reason-side bumping given back.
  - SP: P_both_ph0 in stable mode only. SP_notgt: no target phases;
    SP_ema: the focused restart rule; SP_noreph: no rephasing; SP_rsb:
    reason-side bumping; SP_nors: no restarts; SP_q: decisions by the
    focused mode's queue; SP_d80, SP_d99: activity decay 0.80 or 0.99 for
    our 0.95.
  - STAT_f, P_both_ph0_f, SP_f: those three with the watch order of this
    commit (`fifo.py`; the same code as `apply_fifo.py`, without its
    comments).
  - F and S_tie: the focused-only and stable-only (with the tie rule)
    builds of `../qf_bv_ties_2026-12-07/`.
  - W1: this commit's `cdcl.ysu` with break W1 below (new clauses'
    watches at the front).
- **Runs:** each `cdcl` run in its own systemd scope (4 GB, no swap),
  `nice 19`, not pinned. Conflict counts are the measure: the search does
  not depend on time, so a run gives the same count on a busy machine.
  Times are given only for the 600 s runs, the three timed runs of this
  commit's build and the 499 files. The probes printed only to the
  screen while this was found (CaDiCaL's, `cmp`, `fam`, `fuzz`, `r3`
  and the `_f` builds on the two simplified CNFs) were run again into
  these files on 2026-12-08 from 19:00:58 to 19:03:44 (`rerun_when.txt`,
  no game running, nothing else running), and every count is the same
  as the first time.

## How it was found

1. **600 s on minxor016** (`run600.sh`, `out/run600_*.out`, three at
   once): a3c7922 found no answer (6,972,062 conflicts), nor did stable
   mode alone (S_tie, 7,140,077); focused mode alone (F) answered in
   1,326,162 conflicts (43.1 s). CaDiCaL near answers in 23,290
   (`cad_near_vv.txt`), 57 times fewer than our best mode.
2. **CaDiCaL near with one more option changed** (`cadprobe.sh`,
   `cadprobe.txt`): all 16 settings (near and 15 changes) answer, in
   18,663 to 56,901 conflicts (no restarts the most). In stable mode
   alone (`stprobe.sh`, `stprobe.txt`) it needs 20,426, but 522,228
   without elimination and 594,623 without any simplification: there
   stable mode leans on elimination, which `cdcl` has.
3. **Statistics** (`make_stats.py`, STAT): `cdcl`'s learnt clauses were
   longer than CaDiCaL's (above), and grew as the run went on.
4. **Parts off, one at a time** (N_*): none answers within 200,000
   conflicts. The bare core P answers in 108,548. CaDiCaL's restart rule
   brings that to 71,681 (P_both), and deciding true first to 55,900
   (P_both_ph0). Given back to that one at a time, simplification needs
   54,642, reason-side bumping 71,584, clause deletion 80,464, and mode
   switching no answer within 200,000 (A_*).
5. **Stable mode alone** (SP and 8 changes of it, each tried on
   minxor016, `cad_P1.cnf` or both): no answer within 200,000 conflicts
   (SP on `cad_P3.cnf` answers in 69,465). Bare CaDiCaL in
   stable mode alone (no simplification, deletion or reason bumping:
   `cadbare.sh`, `cadbare.txt`) answers `cad_P1.cnf` in 17,435
   conflicts, and in 9,958 to 36,335 in each of 16 settings tried
   (`cadstable.sh`, `cadstable.txt`: target phases, rephasing, restarts,
   decay and more). So no feature that can be turned off on either side
   explained the gap. What was left was the order in which the two
   solvers do the same steps, and reading CaDiCaL's propagation for that
   found the watch lists: CaDiCaL appends, `cdcl` put watches at the
   front.
6. **The watch order** (`fifo.py`; `proofs.txt`, `out/*_f.txt`): with
   watches at the end, on `cad_P1.cnf` SP_f answers in 10,659 conflicts,
   P_both_ph0_f in 14,117 and STAT_f in 31,643 (before: none within
   200,000, 42,977, none within 200,000); on `cad_P3.cnf` in 11,033,
   16,145 and 42,377 (before: 69,465, 28,429, none within 200,000); on
   minxor016 STAT_f answers in 34,457 and P_both_ph0_f in 17,388 (before:
   none within 200,000, 55,900). SP_f still finds no answer on minxor016
   within 200,000. Every proof was checked by `lrat_check`. This
   commit's build answers minxor016 in 0.40 to 0.41 s (`timed.txt`,
   three runs; the same 34,457 conflicts each time).
7. **Other problems:** minXOR by width (`cmp.sh`, `cmp.txt`, above) and
   a family of 16 (`gen_family.py`, `fam.sh`, `fam.txt`: widths 9 to 11,
   two random bits of a, b, c, d fixed): median 32,760 conflicts before,
   6,491.5 now, fewer on 15 of 16 (the 16th takes 1 conflict either
   way). Random 3-SAT shows no clear difference (`r3.py`, `r3.txt`: 180
   variables, 828 clauses, 16 seeds; median 8,191 before, 7,806.5 now,
   fewer on 8 of 16). Random CNFs (`fuzz.py`, `fuzz3.py`, `fuzz.txt`,
   `fuzz3.txt`): 400 small ones of mixed clause lengths (13 sat, 387
   unsat) and 400 3-SAT near the threshold (223 sat, 177 unsat), every
   model checked against every clause, every proof through `lrat_check`,
   every answer the same as CaDiCaL's: none bad.

## The test

`a_moved_watch_goes_to_the_end_of_its_list` (`tests/cdcl.rs`): 16
minXOR problems made in the test (widths 9 to 11, two random bits of a,
b, c, d fixed; its own generator, so not the problems of `fam.txt`),
each through `bvblast` and `cdcl`, each UNSAT with its proof through
`lrat_check`, and the median of the 16 conflict counts at most 16,000.
With this commit the median is 8,132 (3,991 to 12,221); with a3c7922's
`cdcl.ysu` it is 34,578 (12,551 to 107,984): `test_counts.txt`, by
`measure_test.py`, which sets the test's limit to 0 for one run so that
it prints the counts (it ran while the limit was still 13,000, before
the limit was chosen). The median, not the sum: one problem moves
several times either way when the search changes. Where a new clause's
watches go the test does not decide: break W1 below passes it, and W1
does about as well as this commit on the other problems too
(`w1_cmp.txt`, `w1_fam.txt`: minXOR 6 to 14 bits 2,156, 5,126, 8,788,
15,044 and 19,453 conflicts against 1,519, 4,672, 8,879, 10,373 and
26,289; the family's median 5,020 against 6,491.5, fewer on 5 of 16;
minxor016 33,333 against 34,457, `out/minxor016_W1.txt`).

## Breaks (`watch_breaks.py`, `breaks.txt`)

Ten deliberate breaks of this commit's `cdcl.ysu`, one at a time, each
run against every test of `tests/cdcl.rs` (2026-12-08 from 19:17; about
30 s a run, 300 s allowed), and a control with a3c7922's `cdcl.ysu`:

| break | result |
|---|---|
| control: a3c7922's `cdcl.ysu` | fails the new test (median 34,578) |
| W1 new clauses' watches at the front, the last slots kept right | passes every test |
| W2 moved watches at the front, the last slots kept right | fails the new test (median 36,875) |
| W3 both at the front (the old order, last slots kept) | fails the new test (median 34,578) |
| W4 a moved watch's old list keeps a stale last slot | 10 tests fail |
| W5 an unlinked deleted slot stays the last slot | 8 tests fail |
| W6 a moved watch keeps its old next slot | `cdcl` never ends (killed after 300 s) |
| W7 a new clause's first watch keeps no last slot | 11 tests fail |
| W8 a moved watch appended after its old list's last | 11 tests fail |
| W9 the unlinked slot's next made the last slot | 4 tests fail |
| W10 the second half of `head` never made | 13 tests fail |

Nine of the ten fail. W4, W5 and W7 to W10 break the lists themselves,
and 4 to 13 tests fail with each. Whatever a broken list does, a wrong
answer cannot pass unseen: every UNSAT answer goes through
`lrat_check`, and every model is checked against every clause. W6 makes
a list that loops, so propagation never ends: a test run would hang, not
pass.
W1 passes, and should: it is not worse on the problems tried (above), it
cannot make an answer wrong (the lists stay whole, only their order
changes), and CaDiCaL's order is kept here only because it is the one
measured on the 499 files.

The first run of these breaks (from 19:07) was stopped at W7 by hand:
W6 hung, and the script then allowed 1,800 s. Its timeout was cut to
300 s, the test was given its present name, and all of them were run
again; the results of the first run up to W5 were the same
(`breaks_first_run.txt`, the test under its first name,
`propagation_visits_the_oldest_watches_first`; its W6 line lists one
failing test only because the hung `cdcl` processes were killed by hand).

## The 499 files (`m499_fifo.csv`, `run499.sh`, `run499.log`)

- **Files and run:** the 499 of `../qf_bv_ties_2026-12-07/`
  (`list499.txt`; chosen around our losses, so the counts say nothing
  about the whole division) under the race's limits, with that record's
  `solve.py`: 60 s of wall clock for `bvblast` and `cdcl` together, a
  6 GB scope with no swap, 4 at a time each pinned to 4 physical cores
  of its own, `nice 10`, files shuffled with the seed 20261206. Every
  UNSAT proof through `lrat_check`; every model read back through the
  map, its values asserted into the original file, and z3 5.0.0 must
  answer sat.
- **Builds:** `bvblast` and `lrat_check` of a3c7922, this commit's
  `cdcl` (`SHA256`). The comment above the watch lists was reworded after
  the run, keeping its number of lines; the file as committed builds to
  the same bytes (sha256 checked).
- **When:** 2026-12-08 18:22:16 to 19:00:46. No game was running at the
  start. Alongside: short commands only (writing this record, reading
  CSVs, and for another project a few compiles of a 500-line Y program
  and of its C port, and runs of it under a second each, one at a time,
  `nice 19`).

**Results:** 365 answered (198 sat, 167 unsat); all 167 proofs and all
198 models accepted; no answer against a file's status or a Bitwuzla
answer. 131 ran out of time and the same 3 as before out of memory
(`bvblast` on oisc-gurtner AND-NESTED-32-32; `cdcl` on brummayerbiere4
unconstrained09 and oisc-gurtner SRLI-SAFE-1024-1024).

| family | files | ours-3 (6f5f3b7) | a3c7922 | this commit | cvc5 | Bitwuzla-MachBV |
|---|---:|---:|---:|---:|---:|---:|
| Sage2 | 158 | 76 | 144 | 144 | 140 | 155 |
| log-slicing | 30 | 0 | 1 | 5 | 16 | 22 |
| bruttomesso | 23 | 10 | 10 | 18 | 22 | 22 |
| asp | 17 | 7 | 9 | 7 | 8 | 10 |
| float | 16 | 3 | 7 | 5 | 5 | 7 |
| brummayerbiere3 | 3 | 0 | 0 | 1 | 2 | 2 |
| 2019-Wolf-fmbench | 1 | 0 | 0 | 1 | 0 | 1 |
| the other 23 families | 251 | 166 | 184 | 184 | 176 | 208 |
| all | 499 | 262 | 355 | 365 | 369 | 427 |

ours-3, cvc5 and Bitwuzla-MachBV are the race's answers
(`../qf_bv_2026_fair_2026-12-04/`; the same machine and limits,
2026-12-04).

- **Gained (15):** brummayerbiere3 minxor016 (0.50 s); bruttomesso
  ext_con_028_064_0256 and ext_con_036_064_0256 (0.20 s each; the two
  the tie rule lost), ext_con_040, 052 and 060_256_1024 (3.3 to 11.5 s)
  and simple_processors_006_005, 008_005 and 008_006_0008 (19.8 to
  51.1 s); log-slicing bvashr_0273, bvashr_0319, bvsrem_13 and bvurem_13
  (28.0 to 50.4 s); Sage2 bench_11937 (9.30 s; the other file the tie
  rule lost); 2019-Wolf-fmbench picorv32_mutCY (status unknown; sat in
  30.19 s, its model accepted by z3).
- **Lost (5):** Sage2 bench_8458 (sat, 21.35 s with a3c7922), asp
  graph-colouring nodes=135 instance 2 (sat, 36.06 s) and wire.17
  (unsat, 36.61 s), float sqrt.c.15 (sat, 19.54 s) and
  test_v7_r7_vr5_c1_s19694 (sat, 24.72 s): all took more than 19 s
  before.
- **On the 350 both answer:** 889.0 s in all now against 986.5 s. The
  most slower: Sage2 bench_16371 and bench_12155 by 13.6 s; the most
  faster: bruttomesso ext_con_048_032_0512 by 20.3 s, mcm 85 by 15.3 s.
- **Against ours-3:** 104 more and 1 fewer (Sage2 bench_15461, which
  a3c7922 does not answer either). Of the 237 that ours-3 left unsolved,
  104 are answered now (a3c7922: 95): 29 of the 65 of the SAT gap
  (a3c7922: 19), 10 of the 43 of the CNF gap (10), 65 of the 68 that
  234ce4a answered (66).

## Scripts and data

- `apply_fifo.py IN OUT`: this commit's change, from a3c7922's
  `cdcl.ysu`. `fifo.py IN OUT`: the same change without comments, for
  the variants. `make_stats.py SRC OUT LIMIT`: STAT.
  `variants/NAME.diff`: every build's source.
- `run600.sh CNF NAME:CDCL...`: the 600 s runs (`out/run600_*.out`).
- `near.sh`, `cadprobe.sh`, `stprobe.sh`, `simplify.sh`, `cadbare.sh`,
  `cadstable.sh`: the CaDiCaL runs; the options of each are listed in
  its output.
- `out/CNF_NAME.txt`: build NAME on minxor016, `cad_P1.cnf` or
  `cad_P3.cnf`, stopped at 200,000 conflicts.
- `gen_minxor.py W OUT`, `gen_family.py SEED OUT`, `cmp.sh`, `fam.sh`,
  `fuzz.py`, `fuzz3.py`, `r3.py`: the other problems.
- `measure_test.py REPO OUT_TXT`: the test's counts (`test_counts.txt`).
- `watch_breaks.py REPO OUT_TXT [NAME...]`: the breaks (`breaks.txt`).
- `run499.sh SOLVER_DIR Z3 BENCH_ROOT`: the 499 files, with the ties
  record's `solve.py` and `list499.txt`.
- `summarize.py`: prints every number of this README from these files.
