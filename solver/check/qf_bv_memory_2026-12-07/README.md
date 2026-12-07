# `cdcl`'s memory, 2026-12-07

`cdcl.ysu` of the commit that adds this record (`fixed`) against that of
commit 234ce4a (`head`). A program in Y frees a vector only when told to
(`v.free()`). `head` never freed the vectors each simplification round
makes again (occurrence lists and their counts, marks, the clause and
resolvent lists of each candidate, the elimination heap, its positions,
scores and flags, the counts of two-literal clauses), so every round
added to the solver's size; nor the file's bytes once read, nor the list
of its numbers and the marks once the clauses were made. `fixed` frees
those 20 vectors where they stop being needed: 17 at the end of each
round (the next round makes them again), 3 after reading. Nothing else
changes: the same search, the same proof.

In the fair race (`../qf_bv_2026_fair_2026-12-04/`) ours ran out of 6 GB
on 15 files, and in the gap record (`../qf_bv_gap_2026-12-06/`) `cdcl`
itself ran out on the 8 CNFs below.

## Test and breaks

`tests/cdcl.rs`, `memory_stays_bounded_over_simplification_rounds`: a
formula made to need each of these frees (a 50,000,000-byte comment, one
clause naming one literal 4,000,000 times, 2,000,000 unit clauses,
1,000,000 two-literal clauses over 2,000 variables, and random 3-SAT
that takes 18 simplification rounds) must be answered UNSAT within
836,000 KB of address space (`ulimit -v`), about 10% more than `fixed`
needed (757,031 to 759,863 KB), and its proof must pass `lrat_check`.

`breaks.sh` takes out one `free` at a time and runs the test
(`breaks.txt`, 2026-12-06, see its header). The control, `head`'s source,
fails it. Of the 20 breaks, 11 fail it: the file's bytes, the numbers,
and 9 of the round arrays (`oh`, `on`, `oc`, `ocnt`, `rmark`, `epos`,
`escore`, `etst`, `bocc`). The 9 that pass:

- `mark` (4 bytes a literal) is made once, while reading; not freeing
  it costs that once, not once a round.
- `pcl`, `ncl`, `rbuf`, `rlen`, `rpa`, `rpb`, `etouch` hold one
  candidate's clauses and resolvents. Their size is bounded by the
  elimination limits (48 occurrences, 24 literals), so a round leaves
  at most a few thousand entries.
- `eheap` holds the candidates of a round, 4 bytes each. The test's
  formula has few candidates (each is a variable the search must also
  decide), so leaving it costs too little to see there. On a formula
  with millions of candidates it would cost 4 bytes each a round.

None of these can change an answer: a missing `free` only keeps memory.

## Peak memory on the 8 CNFs (`peaks_60s.csv`, from `summarize.py`)

- **Setup:** `peaks.py` runs each (CNF, build) pair through `memprof.py`:
  its own systemd scope with `MemoryMax=10G` and no swap, pinned to 4
  physical cores, `nice 10`, killed at 60 s of wall clock, the proof to
  `/dev/null`. 3 at a time on CPUs 0-3, 4-7 and 8-11, in a shuffled order
  (seed 20261206). The peak is the most `memory.current` of the scope
  seen, sampled every 0.25 s; like `MemoryMax`, it counts the page cache
  of the file read too.
- **CNFs:** those `bvblast` of 234ce4a made in the gap record (step 1).
- **Programs:** `head`: 234ce4a's `cdcl.ysu`, sha256 of the binary
  `e4bfdd5e0ff2f488...`; `fixed`: this commit's, `018e2443fc2ffd75...`;
  both built with `target/release/Y FILE.ysu -o cdcl` of 234ce4a.
- **Machine:** AMD Ryzen 9 9950X (16 cores, 32 threads), 48 GB, Linux
  7.3.6 (CachyOS), Python 3.14.
- **When (UTC+3):** 2026-12-07 17:15:22 to 17:20:22 (`peaks_run.log`),
  after the timed runs of `../qf_bv_products_2026-12-06/`, on an otherwise
  quiet machine (alongside, only short commands reading or writing
  files). No game was running at 16:52, when that chain of runs started.

| CNF | head | fixed |
|---|---|---|
| float sin2.c.75 | 10.00 GiB, killed at 34.8 s, 7 rounds | 4.06 GiB, out of time, 11 rounds |
| brummayerbiere4 unconstrained09 | 10.00 GiB, killed at 4.2 s | 10.00 GiB, SAT at 11.3 s |
| mcm 183 | 9.96 GiB, ended at 59.5 s, 10 rounds | 3.49 GiB, out of time, 11 rounds |
| oisc SRLI-SAFE-1024-1024 | 9.44 GiB, out of time, 1 round | 7.83 GiB, out of time, 1 round |
| p4dfa compose.s4 | 8.48 GiB, out of time, 11 rounds | 2.74 GiB, out of time, 11 rounds |
| mcm 181 | 8.31 GiB, out of time, 15 rounds | 2.22 GiB, out of time, 16 rounds |
| float gaussian.c.175 | 7.31 GiB, out of time, 5 rounds | 3.68 GiB, out of time, 5 rounds |
| mcm 184 | 6.20 GiB, out of time, 2 rounds | 4.34 GiB, out of time, 2 rounds |

- **"Killed"** is exit -9 before the time limit with the peak at the
  cap: the kernel's out-of-memory kill. Its `oom_kill` count reads 0 in
  the CSV because `memprof.py` reads it after the scope is gone. mcm 183
  with `head` ended at 59.5 s, half a second before the limit, with
  9.96 GiB seen; `peaks.py` calls anything past 59.5 s a timeout, so the
  CSV does not tell whether it was killed.
- **Six of the 8** were the leak: with `fixed` they peak at 2.22 to 4.34
  GiB in 60 s, under the race's 6 GB, and run out of time instead, as
  CaDiCaL did on the same CNFs in the gap record (`step1_60s.csv` there).
  Where both builds ran about 60 s, `fixed` did as many rounds as `head`
  or one more.
- **Two are the formula's size,** not the leak: unconstrained09 is a
  2.7 GB CNF and SRLI-SAFE-1024-1024 a 1.3 GB one (and the page cache of
  the file counts too). `fixed` answers unconstrained09 under 10 GiB
  (SAT, its status; `cdcl` checks its model against every clause before
  printing it; not read back through the map here) and still peaks
  above 6 GB on both. CaDiCaL ran out of 6 GB on both in the gap record
  too.

## Files

- `breaks.sh`, `breaks.txt`: the breaks and their raw output.
- `peaks.py`, `memprof.py`: the peak runs; `peaks_60s.csv` (CNF, build,
  answer, seconds, peak in GiB, `oom_kill`, rounds, start time) and
  `peaks_run.log`.
- `summarize.py`: prints the table above from the CSV.
