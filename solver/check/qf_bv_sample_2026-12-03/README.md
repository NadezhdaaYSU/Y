# bvblast + cdcl against z3 on a sample of SMT-LIB QF_BV, 2026-12-03

A sample of real bit-vector problems run through `bvblast.ysu` and
`cdcl.ysu` (with every UNSAT proof checked by `lrat_check.ysu`) and through
z3, under the same limits.

## Setup

- **Problems:** SMT-LIB 2025, non-incremental QF_BV (Zenodo record
  15493090, `QF_BV.tar.zst`, 1,732,883,333 bytes, md5
  `9bb268ced812a004edfd9876aea025bb`). The sample is at most 6 files from
  each of the 56 families, 290 files, picked at random with a fixed seed
  (`pick_sample.py`, list in `sample.txt`).
- **Limits:** 60 s wall clock per file for each solver (for ours, bvblast
  and cdcl together), 6 GB of address space per process, 4 files at a
  time. Proof checking is not counted in the time.
- **Machine:** AMD Ryzen 9 9950X, Linux. z3 5.0.0.
- **Runner:** `run_sample.py`. Every answer is compared with the file's
  `:status` and with z3's answer.
- **Code:** the main run (`sample_60s.csv`, `sample_60s.log`) used the
  bit-blaster of commit 230dd78, which refused `define-fun` with
  parameters. The 15 files it refused for that were run again with the
  bit-blaster of commit 0172369, which reads them (`define_fun_60s.csv`,
  `define_fun_60s.log`).
  The SAT solver and checker were the same in both runs.

## Results

All 290 files, with the 15 files from the second run:

| | ours | z3 |
|---|---|---|
| solved | 161 (63 sat, 98 unsat) | 199 |
| wrong answers | 0 | 0 |
| UNSAT proofs checked | 98 of 98 | |
| out of time | 121 | 88 |
| out of memory | 8 | 0 |
| errors | 0 | 3 |

- Every answer of ours agrees with the file's status where it has one
  (95 unsat, 57 sat) and with z3's answer where z3 gave one.
- The 8 out of memory: 6 files of `brummayerbiere4` (chains of 1024-bit
  divisions, under 1 KB each) and one of `2019-Mann` (a 2 GB file) in the
  bit-blaster; `stp/testcase15` in cdcl (30.1 million variables, 43.4
  million clauses).
- z3's 3 errors are `20220315-ecrw` files where it printed nothing.

From the main run alone (before the 15 files were read):

- 147 files solved by both: ours 386.1 s in all, z3 220.3 s. Ours was
  faster on 60 of them. Bit-blasting took 6.7 s of our 386.1 s; the rest
  is the SAT search.
- 9 solved by ours only: Sage2 (4), brummayerbiere2 (4), Bouvier (1).
- 52 solved by z3 only: 38 where ours ran out of time, 8 out of memory, 6
  refused (`define-fun` with parameters; 5 of these 6 are now solved, see
  `define_fun_60s.csv`).
- Of those 38, z3 took under 0.2 s on 12 (for example `wienand-cav2008`,
  products of the same values multiplied in another order, and
  `20230321-UltimateAutomizerSvcomp2023`, polynomial identities mod 2^32).
  z3 rewrites terms at the word level before any search; ours does not.

## Files

- `pick_sample.py`, `sample.txt`: how the sample was picked, and the list.
- `run_sample.py`: the runner.
- `sample_60s.csv`, `sample_60s.log`: the main run, 20:13 to 21:09.
- `define_fun_60s.csv`, `define_fun_60s.log`: the 15 files with
  `define-fun` with parameters, 21:25 to 21:31.

The CSV columns: family, file, bytes, the file's status, our answer, a note
(the bit-blaster's message when it stopped), variables and clauses of the
CNF, seconds to bit-blast, to solve and in all, the proof check's verdict
and seconds, z3's answer and seconds, and 1 for a wrong answer.
