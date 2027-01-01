# R(3,3,3,3) <= 60 from 11,580 formulas, with the reduction proved in Rocq (2027-01-01)

**Statement.** Every colouring of the edges of the complete graph on 60 vertices with four colours has a triangle of one colour.

**Status.** The bound and the method are Milos Tatarevic's (arXiv:2610.36648v2, November 2026). 60 is no longer the best bound:
on 1 January 2027 Tomoaki Kobayakawa published a computer-assisted proof of R(3,3,3,3) <= 59
(github.com/meeqinc/ramsey-3333-59), together with a proof of <= 60 that is reported to be checked completely by the Lean
kernel. The files here are another proof of 60: a shorter reduction, 11,580 formulas and not 296,081, and its own formal check in
Rocq. They claim no new bound, and they are not the first fully checked proof of this one. **No mathematician has read or
reviewed the argument.** The second half of the argument (two colours cannot both be critical at every vertex) was already in
the working draft of the r3333-58 project (github.com/jiji7879/r3333-58, November 2026).

The argument in words is in the paper "R(3,3,3,3) <= 60 from 11,580 cases, checked in Rocq" (January 2027).
The programs, proofs and texts were produced with the help of an AI system.

## What is proved, and what is not

`rocq/Final.v` proves, without axioms and with nothing admitted:

    Theorem every_colouring_has_a_triangle : all_checked -> balanced_checked ->
      forall f : nat -> nat -> N,
      (forall u v, (u < 60)%nat -> (v < 60)%nat -> u <> v -> f u v = f v u /\ f u v < 4) ->
      exists u v w, (u < v)%nat /\ (v < w)%nat /\ (w < 60)%nat /\ f u v = f u w /\ f u w = f v w.

`all_checked` and `balanced_checked` say: for each of the 4,132 + 7,344 + 104 listed cases there is a proof that the function
`check16` accepts for the formula of the case. They are hypotheses, not theorems. They were established by running `check16`,
extracted to OCaml, on a proof from a SAT solver for every case. `check16_sound` (in `rocq/Fast.v`) proves that a formula with an
accepted proof is unsatisfiable.

So one has to trust:
1. the kernel of Rocq 8.18 and its virtual machine, and that the statement above says what it should;
2. the extraction to OCaml, the OCaml compiler and two short programs that are not proved (`run/src/driver16.ml`, `run/src/driverB.ml`);
3. the logs in `run/log` and the script that reads them (`run/audit.py`);
4. the computer of the run, for the 9,288 cases that were not solved and checked on a second computer.

Neither the SAT solvers nor the trimming program have to be trusted.

## Files

| | |
|---|---|
| `rocq/` | the proof; start at `Final.v`. `rocq/pf`: ten small refutations that Rocq's kernel checks (`P_*.v` are data) |
| `rocq/extract/` | the extraction commands, and programs that print the lists of cases |
| `run/f1.txt`, `run/e.txt`, `run/b.txt` | the cases: families F (4,132) and E (7,344), balanced cases (104) |
| `run/src/` | the extracted code (`fast_core.ml`, `bal_core.ml`), the two programs around it, the trimming program |
| `run/build.sh`, `run_all.sh`, `one.sh`, `oneb.sh`, `audit.py` | build, run every case, read the logs |
| `run/log/` | the run that the result rests on: one line for each of the 11,580 cases, with both verdicts and SHA-256 values |
| `run/log_2026-12-26/` | an earlier, partial run on a cloud machine |
| `run/pc_runner/` | the scripts that made the run in `run/log`, the versions, and the checks made on that computer |
| `check/` | checks made afterwards, see below |
| `SHA256SUMS` | all files but this one; the paper gives the SHA-256 value of this list |

| step of the argument | names in Rocq | file |
|---|---|---|
| degree bounds; the two good colourings of K16 and K15 | `deg_le16`, `deg_sum`; `classify` | `Deg.v`; `Tmpl3.v` |
| the lists F and E are complete | `f1_fine`, `f1_present`, `e_fine`, `e_present` | `GkAll.v` (computed in `Gka.v` to `Gke.v`) |
| F and E are excluded; a colour critical at one end of its edge is critical at the other | `f1_gen`, `e_gen`; `no_entrance`, `recip` | `Pair.v`, `Upper.v` |
| the same two colours are critical at every vertex | `homog`, `all_same`; `no_triple`, `common_pair` | `Pair2.v`, `Pair3.v` |
| every balanced colouring fits one of the 104 cases | `strong_pair`; `bgroups_ok`, `bgroups_all`; `world_sat` | `Strong.v`; `BalCase.v`; `BalWorld.v` |

## Checking it

**The Rocq proof** (Rocq/Coq 8.18; 45 minutes with three jobs on a cloud machine with four cores):

    cd rocq
    ulimit -s unlimited
    coq_makefile -f _CoqProject -o Makefile && make -j4      # ends with "Closed under the global context"

After that, in a copy of `rocq/extract`, `coqc -R ../pf "" -R .. "" ExtrF.v` and `ExtrB.v` make `fast_core.ml` and `bal_core.ml` again. They
are the files in `run/src`, byte for byte. `ExtrL.v` with `pr.ml` and `ExtrBL.v` with `prb.ml` print the lists of cases.

**One case** (g++, OCaml with ocamlfind, CaDiCaL). In `run`, make the three programs that do not need Y:

    g++ -O2 -o trim2 src/trim2.cpp
    cp src/*.ml /tmp/ && (cd /tmp && ocamlfind ocamlopt -w -a -inline 200 fast_core.ml driver16.ml -o rq16 && ocamlfind ocamlopt -w -a -inline 200 bal_core.ml driverB.ml -o rqb) && cp /tmp/rq16 /tmp/rqb .
    bash ../check/again.sh f1 0      # family and case: f1, e or b

It makes the formula again, compares its SHA-256 value with the log, solves it, and checks the proof with the extracted checker.

**All cases** (Linux; also Rust and z3 for Y's own solver and checker, bc, xz). Move the files in `run/log` away first, because cases that
have a line there are skipped:

    Y=../../../.. bash build.sh
    bash run_all.sh 28               # the number of parallel jobs; about 80 hours of solving in total
    python3 audit.py                 # prints ALL 11580 VERIFIED

Earlier states of these scripts made the partial run of December. A full run has not been made with them. They were tested from an empty log on eight
cases, with CaDiCaL in the place of Y's solver and without Y's checker.

**The run in `run/log`** was made on a desktop computer with `run/pc_runner/run_local.py`: CaDiCaL 3.1.0, OCaml 5.5.0 (`versions.txt`).
The small formulas were solved with Y's `cdcl`, the others with CaDiCaL. Every proof was checked by the extracted checker and by
Y's `lrat_check`. These scripts are here to show how the run was made. They expect the case lists and the compiled programs
beside them and compare their SHA-256 values with `checks/inputs.sha256`, so they do not run from this folder as it is.
`audit-result.txt` and `checks/*.log` are records of that computer: 28 kept proofs accepted by a third checker (`lrat-check`), 15
invalid proofs refused by both checkers, a separate program (`verify_inputs.py`) that builds the formulas of F and E.

**`check/`**, in Python, with `rq16` and `rqb` from above for the two comparisons:

| | |
|---|---|
| `count_cases.py` | counts the lists again: exactly one case from every orbit |
| `templates.py` | finite facts about the two colourings that the paper uses |
| `compare_small_large.py`, `compare_balanced.py` | build all 11,580 formulas from the description in the paper and compare them, clause by clause, with those of the Rocq definitions; `compared.txt` is what they printed |
| `damaged_proofs.py` | changes a proof in 24 places; the extracted checker refuses all 24 |
| `hashes.txt` | SHA-256 values of all 11,580 formulas, made on a second computer; they are those in `run/log` |
| `repeated_1.txt`, `repeated_2.txt` | 35 and 300 random cases of the run, solved and checked on the second computer ("PC" there is the desktop computer of the run) |
| `log_numbers.py` | the numbers in section 7 of the paper, from the files here |
| `rocq_build.txt` | the log of the last complete build of the Rocq proof |

## What is not here

The proofs themselves (489 GB after trimming) were checked one at a time and not kept, apart from 28 samples that are not in this
folder. The compiled programs are left out as well.

`run/pc_runner/checks/lrat-check.c` is by Marijn Heule and keeps its own licence, which is in the file. For everything else the licence
of this repository applies.
