# NamingFeltTooHard: a solver in Y, the trusted checker first

NamingFeltTooHard is the name of the solver the three files below make
together (`bvblast`, `cdcl` and `lrat_check`).

The plan is a bit-vector solver written in Y and trusted the way Lean's
`bv_decide` is. A fast solver does the search and is not trusted. For each
"unsatisfiable" answer it writes a proof, and a small checker decides
whether to believe the answer. Only the checker has to be right (and, for
bit-vector problems, for now the bit-blaster too: see below).

`lrat_check.ysu` is that checker for SAT: it checks LRAT proofs of
unsatisfiability for CNF formulas. `cdcl.ysu` is the first fast half: a
CDCL SAT solver that writes an LRAT proof of every UNSAT answer.
`bvblast.ysu` turns SMT-LIB bit-vector problems (QF_BV) into CNF for them.
All three are written in Y and compiled in Y's default strict mode: every
loop's invariant is proved by z3, and every vector index is proved in
range or checked when the program runs. None of the 389 invariant proofs
is empty (one that would hold whatever the invariant said, because the
facts it starts from contradict each other); 154 are `@invariant(true)`,
which states nothing about its loop (`Y --explain-proofs` lists the facts
each proof used; `check/empty_proofs_2026-12-10/`).

```sh
cargo build --release
target/release/Y solver/lrat_check.ysu -o lrat_check
./lrat_check FORMULA.cnf PROOF.lrat
```

It prints `s VERIFIED` and exits 0 only if every proof line checks and one
of them adds the empty clause. Anything else prints `s NOT VERIFIED` with
the line and the reason, and exits 1. A file that cannot be read also stops
it with exit 1, and wrong usage exits 2.

`./lrat_check FORMULA.cnf PROOF.lrat CUBES K` checks one piece of a split
formula (see "Cube and conquer" below): CUBES holds lines `a l1 l2 ... 0`.
For K >= 1 the proof is checked against the formula and the literals of
cube K, each a clause of its own, numbered after the formula's; for K = 0,
against the formula and one clause per cube, the cube's literals negated.
It then also prints `c piece K of N`. When every piece from 0 to N is
verified, the formula has no model: by piece 0 any model makes all literals
of some cube true, and that cube's piece has none. A malformed cube file or
a K with no cube is refused.

## The rules it checks

- **An added clause** (`id lits 0 hints 0`) follows by unit propagation on
  its hints (RUP). Each hint must be unit or conflicting under the clause's
  negation and the units so far, and the hints must end in a conflict.
- **Or it is a RAT clause on its first literal p.** Every live clause that
  holds -p must have a group of hints (`-id h1 h2 ...`). That group must end
  in a conflict, or the candidate must already be satisfied. A group naming
  a clause without -p is refused.
- **The empty clause** must end in a conflict. It has no first literal, so
  it can never pass as RAT.
- **A tautology** (x and -x) is valid with no hints.
- **Ids of added clauses** must increase. Deleting a clause that is not
  there is counted, not refused, because deleting never makes a proof of
  unsatisfiability wrong.
- **The formula** must have a `p cnf V C` header, exactly C clauses, and
  every literal within V.

## How it is tested

`tests/lrat_check.rs` (cargo test) builds the checker with the compiler
under test and runs it:

- hand-written RUP and RAT proofs, which check;
- 26 broken rules, each refused (for example: a RAT group with no conflict,
  a candidate left out, the empty clause with no hints, a hint to a deleted
  clause, a malformed header);
- resolution proofs of every complete formula over 1 to 12 variables, which
  check, with and without deletions;
- every hint dropped and every literal flipped in a proof over 5 variables,
  each refused;
- formulas made satisfiable with the proof unchanged: none checks.

`check/` holds a wider check against third-party proofs: the ten LRAT proofs
in drat-trim's `examples/` (github.com/marijnheule/drat-trim, 2e3b2dc).

- `check/ref_lrat.py` is a reference checker in plain Python, written from
  the rules above, not from the Y code.
- `check/mutate.py` makes 600 mutants of those proofs (dropped, changed and
  swapped hints, flipped literals, dropped lines and RAT groups, and more).
  Each must get the same verdict from both checkers. It also drops clauses
  from each formula until z3 finds it satisfiable, then runs the proofs
  again: none may check.
- `check/checker_mutants.py` breaks the Y checker 15 ways and runs
  `mutate.py` on each version.

Results, 2026-12-02 (`check/examples_and_mutants_2026-12-02.txt`,
`check/checker_mutants_2026-12-02.txt`):

- All ten proofs check. Their RAT steps (0 to 21 per proof) match a count
  of the files.
- All 600 mutants got the same verdict from both checkers.
- Every satisfiable formula was refused (30 formulas, 6 proofs each).
- 14 of the 15 broken checkers were caught. The last one ("deleted hint
  usable") cannot verify anything wrong: a hint to a deleted clause reads
  index -1, and Y's index check stops the program (`Y: line 153: index -1
  is outside a Vec of length 12`, exit 1).

## A wrong VERIFIED from drat-trim's lrat-check

drat-trim's `lrat-check` (2e3b2dc, 2024-11-25) verifies a proof that adds
the empty clause with no hints, for any formula, even a satisfiable one
(`check/lrat_check_empty_clause_2026-12-02.txt`: `p cnf 2 1 / 1 2 0` with the
proof `2 0 0`, "c VERIFIED", exit 0). In its source the empty clause's
"pivot" is literal 0, and with no RAT hints it accepts when the pivot's
negation never appeared in a clause; that slot is never set, so it never
has. `lrat_check.ysu` refuses the proof (an empty clause has no pivot and
must end in a conflict), and `tests/lrat_check.rs` holds that case.

## What is trusted

- the Y compiler's front end and LLVM backend, and its checks: strict mode,
  the z3 invariant proofs, and the run-time index checks;
- the C runtime's argument and file reading (`c_src/runtime.c`);
- clang, LLVM and libc.

None of this is proved correct yet, just as Lean trusts its kernel and
compiler. The checker itself is 617 lines, comments included (90 of them
added for the pieces of a split formula).

## The solver, `cdcl.ysu`

```sh
target/release/Y solver/cdcl.ysu -o cdcl
./cdcl FORMULA.cnf PROOF.lrat     # exit 10: s SATISFIABLE and v lines
./lrat_check FORMULA.cnf PROOF.lrat   # after exit 20: s UNSATISFIABLE
./cdcl FORMULA.cnf PROOF.lrat 2 CUBES K   # setting 2, piece K (as lrat_check)
```

- Two watched literals (one array of watches per literal, all in one
  vector; a watch is the clause and a literal of it, and when that
  literal is true the clause is not looked at, as CaDiCaL's blocking
  literal; a clause of two literals is marked, so its other literal is the
  one in the watch; each new or moved
  watch put at the end of its list, so propagation visits a literal's
  watches oldest first, as CaDiCaL does; where a moved watch goes is what
  counts: put at the front, the learnt clauses grew long, and on
  SMT-COMP's brummayerbiere3/minxor016 the solver found no answer in
  600 s, against 34,457 conflicts now: `check/qf_bv_watches_2026-12-08/`),
  phase saving,
  first-UIP learning with recursive minimization (a literal goes when its
  reason's other literals are in the clause, at level 0, or removable in
  turn), and deletion of about half the learnt clauses by LBD (never a
  reason, never LBD 2 or less) every 2000 + 300k conflicts.
- **Lucky phases** before any search: every variable true in variable
  order, then false, then both from the last variable down, each decision
  propagated and flipped if it meets a conflict. Bit-blasted problems are
  often satisfied this way. A failed try is undone and adds nothing to the
  proof.
- **Two search modes**, switched back and forth as CaDiCaL does. Focused:
  variables in a move-to-front queue (the variables of each conflict move
  to the end the search starts from, in the order they were last moved),
  restarts when the learnt clauses' average LBD over about the last 32
  conflicts passes 1.25 times its long-run average (at least 2 conflicts
  apart, as in CaDiCaL).
  Stable: VSIDS on a binary heap, Luby restarts, target phases (the
  longest conflict-free assignment so far). Of two variables with the
  same activity the heap puts the one with the smaller index higher, as
  CaDiCaL does. Most variables are never bumped and keep activity 0, and
  the bit-blaster numbers a problem's inputs first, so inputs are decided
  before the gates that compute from them. Before, ties stayed in the
  order of the heap's array (at the start 1, then n, n - 1, ...): on
  SMT-COMP's Sage2/bench_2689 the solver needed 2,016,466 conflicts
  (73.5 s) against 9,112 (1.34 s) now, and Sage2/bench_8817 took more
  than 300 s against 0.89 s (`check/qf_bv_ties_2026-12-07/`). In both, the variables in the
  reasons of the learnt clause's literals are bumped as well (in stable
  mode their reasons' too), unless that adds more than 10 per literal of
  the clause: CaDiCaL's reason-side bumping. Without it, both CaDiCaL
  and `cdcl` got lost on a `bruttomesso` problem once its failed
  literals were known (`check/qf_bv_2026_fair_2026-12-04/`). After 1000,
  2000, 3000, ...
  more conflicts the saved phases are reset (rephasing: to the initial
  ones, their inverse, each flipped, random ones, or the best ones seen).
- **Simplification** at level 0 before the search and again during it
  (2000 * n conflicts after the n-th time, each time with a budget of
  steps tied to the propagations since):
  - clauses with a true literal deleted, false literals removed;
  - bounded variable elimination: variables in at most 48 clauses,
    fewest occurrences first (a heap, rescored as clauses change),
    eliminated when no resolvent is longer than 24 literals and there are
    no more resolvents than the clauses they replace plus a bound (0
    before the search, then 1, 4, 9, 16); a resolvent one literal shorter
    than one of its two clauses replaces that clause (strengthening);
  - learnt clauses holding an eliminated variable deleted;
  - failed-literal probing on the roots of the two-literal-clause graph,
    each probe a decision made at level 0 and then undone, until every
    root is tried or the budget runs out; a probe that meets a conflict
    learns the negated literal through the usual conflict analysis.
- Proofs: each learnt clause is a RUP lemma whose hints are the level-0
  units it uses, then the reasons of the literals removed by minimization
  and of those resolved away, in trail order, then the conflict. Each
  literal fixed at level 0 gets its own unit lemma first. A cleaned clause
  is a lemma whose hints are the units of its removed literals, then the
  clause. A resolvent's hints are its two clauses; a strengthened clause's
  are the other clause, then the clause it replaces. Deleted clauses get
  deletion lines. The proof is collected in a byte vector and appended to
  the file about every MiB.
- Models: an eliminated variable's clauses are kept aside when deleted.
  After the search they are replayed, last eliminated first, each variable
  set so that its clauses hold. Then every clause of the formula, deleted
  or not, is checked against the model before it is printed.
- It refuses a formula whose clauses do not match its header, and stops at
  `%` (SATLIB's files end with `%` and `0`; read as a clause, that `0` made
  a satisfiable formula unsatisfiable).

`tests/cdcl.rs` runs it: 300 random formulas of 3 to 14 variables, each
answer the same as brute force; 40 random formulas of 60 to 120 variables;
pigeonhole formulas of 2 to 6 holes; edge cases (no clauses, an empty
clause, clashing units, repeated literals, tautologies); two 200-variable
formulas whose proofs must delete clauses. Every UNSAT proof must pass
`lrat_check`, and every model must satisfy every clause. Sixteen deliberate
breaks of the solver (hints out of order, a literal left out of a learnt
clause, a reason deleted, a conflict taken for a unit, the model's signs
flipped, a removed literal's reason left out of the hints or out of trail
order, a failed minimization keeping its marks, and more) each fail these
tests.

For what came after, it also checks:

- lucky phases: planted formulas, answered with no conflict at all;
- elimination: adder circuits as a bit-blaster writes them (a + b = b + a
  is unsatisfiable, a + b = K satisfiable, with small gadgets that defeat
  every lucky phase), widths 4 to 16, something must be eliminated;
- elimination again during the search: random 3-SAT near the threshold,
  some formula must have more than one pass;
- probing: a formula made so that only probing finds its failed literal
  (its variables are in too many clauses to be eliminated);
- the tie rule of stable mode: 16 problems shaped like Sage2's (32-bit
  words read from bytes, sums and products of words, equalities to a
  planted value and comparisons that hold there), blasted by `bvblast`,
  each SAT with a model true in every clause, and the median of their
  conflict counts at most 4,000 (2,054 when the test was written, 14,617
  with ties broken the old way). The median, not the sum: one problem
  moves tenfold either way when decisions change.
- where a moved watch goes: 16 problems shaped like
  brummayerbiere3's minxor (is the xor of a word in [a, b] and one in
  [c, d] ever below the least such xor, as Hacker's Delight computes it?
  words of 9 to 11 bits, two random bits of a, b, c, d fixed), blasted by
  `bvblast`, each UNSAT with its proof through the checker, and the
  median of their conflict counts at most 16,000 (8,132 when the test was
  written, 34,578 with every watch put at the front, as before; new
  clauses' watches at the front, moved ones still at the end, pass).

Ten deliberate breaks of the tie rule were tried, one at a time; nine
fail that test. The tenth, sifting down past an equal child whatever its
index, differs from the rule only when the variable sinking has the
smaller index; its median is 2,072, and on four SMT-COMP CNFs it needs
fewer conflicts on two and up to 13 times more on the others. No break
of the tie rule can make an answer wrong: the heap stays ordered by
activity, only the choice among equals changes, and every answer is
checked.

Ten deliberate breaks of the watch order were tried, one at a time; nine
fail the tests of `tests/cdcl.rs`: moved watches put at the front (with
or without new ones) fail the watch test, six breaks of the lists' last
slots fail 4 to 13 tests each, and one (a moved watch keeping its old
next slot) makes a list loop, so the solver never ends. The tenth, new
clauses' watches at the front and moved ones still at the end, passes:
it does about as well on the problems tried and cannot make an answer
wrong (`check/qf_bv_watches_2026-12-08/`).

Thirteen deliberate breaks of the simplification were tried: the model
rebuilt in the wrong order or not at all, an eliminated variable kept
with the wrong sign for the rebuild,
a resolvent or strengthened clause given one hint, strengthening off by
one or of the wrong clause, a cleaned clause given a wrong hint, no
elimination, no probing, the wrong literal probed, no second pass. Twelve
fail the tests. The thirteenth, keeping learnt clauses that hold an
eliminated variable, cannot make an answer wrong: such a clause follows
from the formula, so the final model satisfies it, and the model is
checked against every clause anyway; deleting them only keeps eliminated
variables out of the search.

Y frees a vector only when told to, so each simplification round's work
space (occurrence lists and their counts, marks, each candidate's clause
and resolvent lists, the elimination heap, positions, scores and flags,
the counts of two-literal clauses) is freed when the round ends, and the
file's bytes, its list of numbers and the marks used while reading once
the clauses are made. Before, every round added to the solver's size: on
mcm/181 it peaked at 8.31 GiB in 60 s, now at 2.22 GiB. A test needs each
of these frees: a formula made to need them (a 50 MB comment, one clause
naming one literal 4,000,000 times, 2,000,000 units, 1,000,000
two-literal clauses, and random 3-SAT that takes 18 rounds) must be
answered within 836,000 KB of address space, about 10% more than the
solver needs, and its proof checked. Of 20 breaks, each one `free` left
out, 11 fail it; the 9 left keep memory made once while reading, or
bounded by the elimination limits, or 4 bytes a candidate a round
(`check/qf_bv_memory_2026-12-07/`).

Every vector index in Y is checked when the program runs, unless the
compiler proves it in range from range facts (the manual, section 8.3).
The arrays `cdcl` indexes by a variable or a literal are made with
`Vec::filled` and carry `@min_len(nvb + 1)` or `@min_len(2 * nvb + 2)`;
its vectors of literals carry `@elems(0, 2 * nvb + 1)` and those of
variables `@elems(0, nvb)`; eight functions take `nvb` and the facts of
what they are passed. A value the compiler cannot prove is checked when
it is stored, and a call that cannot prove its callee's facts checks them
at the call. Nothing in the search changes: on 24 files of the full run,
the same output and the same proof bytes as before. On 5 CNFs it runs 42%
fewer checks, 10.0% fewer instructions (34.5% with no checks at all) and
5.3% fewer cycles (18.7%; measured with a game running). The checks left
are mostly in propagation and analysis, indexed by a clause's position or
a watch slot; proving those needs facts that relate two vectors. With 2
as the least literal, a formula with no variables stopped at a check: the
solver decides the unused variable 0 there, as it always has
(`check/vec_facts_2026-12-09/`).

## Cube and conquer: `cube`, `stitch`, `cnc.py`

```sh
for p in cube cdcl lrat_check stitch; do target/release/Y solver/$p.ysu -o bin/$p; done
solver/cnc.py FORMULA.cnf WORKDIR --cubes 1500 --jobs 4 --bin bin [--one-proof]
```

A hard formula split into pieces that run on every core at once, each with
a proof that is checked. Its first use is the palindromic van der Waerden
formulas pdw(2; 3, t) (`check/cnc_2026-12-25/scripts/pdw_cnf.py` writes
them), where one `cdcl` run makes a proof of 565 MB and runs on one core.

- `cube FORMULA.cnf CUBES N` (Y, strict mode) grows a binary tree on the
  formula's variables, best first, until it has N open leaves: the leaf
  with the fewest assigned variables is split on the variable whose two
  sides, set and propagated, make the most new short clauses (two literals
  count 1, a clause shortened to n literals 2^-n; the product of the sides
  plus their sum), among the 60 that constrain most. A side that fails
  fixes the variable. The leaves are the cubes, written `a l1 ... 0`; each
  assignment lies in exactly one. Not trusted.
- `cdcl FORMULA.cnf PROOF 2 CUBES K` solves piece K (setting 2, below):
  for K >= 1 the formula with cube K's literals as clauses, for K = 0 the
  formula with each cube forbidden. A model of a piece is a model of the
  formula. `lrat_check ... CUBES K` checks the proof of that piece.
- `stitch FORMULA.cnf CUBES PROOFS OUT` turns the N + 1 proofs into one
  proof of the formula alone: every clause L of piece K becomes
  L | (cube K negated), its hints replayed so that the cube's own literals
  and the clauses the cube satisfies are left out (Lean's checker,
  `proofs/lean/YCert/Lrat.lean`, takes no satisfied hint and no tautology
  without hints, so neither is written), piece K's empty clause becomes the
  clause forbidding cube K, and piece 0 goes on from those. Not trusted.
- `cnc.py` runs it all (J pieces at once) and believes only `lrat_check`:
  an UNSAT answer needs `c piece K of N` and `s VERIFIED` for every K from
  0 to N on one formula and one cube file (their SHA-256, taken before and
  after, are in `WORKDIR/result.json`), or, with `--one-proof`, `s VERIFIED`
  for the stitched proof against the formula alone; a SAT answer needs its
  model to satisfy every clause of the formula, read again by the script.
  Proofs are deleted once checked. Exit 10, 20, or 1 for no answer.
- A long run can be stopped (Ctrl-C, a signal, a crash) and taken up with
  the same command and `--resume`: each piece goes into `WORKDIR/journal`
  once `lrat_check` has verified it, and `--resume` skips those. The journal
  names the SHA-256 of the formula, the cube file and `lrat_check`, and a
  journal written for any other is refused. A resumed answer also trusts the
  journal as `cnc.py` wrote it (`from_journal` in `result.json`).
- `--sample S [--seed X] [--timeout T]` estimates a run without doing it:
  it makes the N cubes, cuts pieces 1 to N into S runs of equal length,
  solves and checks piece 0 and one piece drawn at random from each run, and
  gives piece 0 plus each run's length times its piece's time as the solving
  time, with a 90% interval (neighbouring runs' differences). The cuber
  writes the hardest pieces first, so drawing from each run matters. A piece stopped at T
  seconds counts as T, which makes the estimate a lower bound. It never
  answers UNSAT; a model it finds is checked and printed.

**Setting 2** is the search `cnc.py` gives each piece: always stable
(VSIDS), a restart after 100 times the next Luby term in conflicts, the
saved phases never replaced (no target phases, no rephasing), learnt
clauses cut every 1000 + 100k conflicts, and, before the first conflict,
activities from the formula: each clause of n literals adds 2^-n (times
10^-6) to its variables. With the tie rule of stable mode, all activities
start equal, so the search began at variables 1, 2, 3, ...: on pdw formulas
that took about twice the conflicts. On the 400 cubes of pdw(2; 3, 17) at
n = 280 made by an earlier cuber (total conflicts):
setting 0 256,166, setting 1 304,622, setting 2 129,612. On the whole
formula pdw(2; 3, 19) at n = 348, one core: 1,935,508 conflicts in 60.2 s
with setting 0 and 1,244,283 in 28.4 to 33.6 s (two runs) with setting 2,
against 1,925,764 in 182.3 s for the solver before these changes.

**The watch lists** are arrays now (a watch is 8 bytes: the clause and a
blocking literal). Each list keeps its order, as before, so the search
is the same but for the clauses a true blocking literal spares. Setting 0,
one core, best of 3, `--portable` builds of both: pdw(2; 3, 17) at n = 280
5.0 against 9.1 s (20.7 against 29.4 microseconds per conflict), two random
3-SAT formulas of 220 variables at ratio 4.26 0.63 and 0.18 against 0.86
and 0.44 s, nine multiplier circuits ("a * b = N" for primes N of 32 to 34
bits, `check/factor_cnf.py`) 50.6 against 57.0 s in all, with 913,985
against 919,571 conflicts. (The pdw and 3-SAT runs were of the build
just before its last change, which writes the common case of adding a
watch in place, not through a call; the multiplier runs after it.) The
memory test of `tests/cdcl.rs` needs 782,421 KB against 776,952 KB
(largest `ulimit -v` it fails at, to 4 MB); its limit is 836,000 KB.

**Timings** (`check/cnc_2026-12-25/`): pdw(2; 3, t) at n = q + 1, 4 pieces
at a time on 4 cores, every proof checked. t = 19 to 22 in 6.4, 19.6, 61.3
and 181.4 s, against 13.4, 35.0, 119.9 and 378.3 s for a plain driver
(`before.py` there) with the solver before these changes, and 9.0, 24.0,
80.9 and 244.8 s for that driver with CaDiCaL 1.7.3, on the same cubes.

## Clauses added as it goes: `incsat`

```sh
target/release/Y solver/incsat.ysu -o bin/incsat
bin/incsat SCRIPT.icnf OUT [LIMIT]
```

`cdcl` reads one formula, simplifies it and answers once. A search that
learns what to forbid from each answer needs a solver that takes clauses
between calls and keeps what it has learnt. `incsat.ysu` is that solver:
an iCNF script (`p inccnf V`, clauses, and lines `a l1 ... 0`, solve with
these literals assumed) gets one answer per `a` line, a model or the
assumed literals that are refuted. Other Y programs import the file and
call `inc_var`, `inc_add` and `inc_solve`: `tools/discover/rado_search.ysu`
and `tools/discover/shrink.ysu`.

- It imports `cdcl.ysu` and uses its propagation, watches, decision heap
  and Luby sequence; `cdcl.ysu` itself is unchanged. The search is
  `cdcl`'s setting 2 without the simplifications, since a clause added
  later may hold any variable.
- A clause added after a model undoes only the decisions that make it
  false, so the next call goes on from there.
- When deleted clauses hold more than half of the clause store, the rest
  are moved together.
- **It writes no proof.** Use it where something else checks the result,
  as the discovery engine does, and `cdcl` where an answer must stand.
- A Y function cannot take a struct of vectors, so the solver's state is
  passed as the vectors themselves, about twenty of them.

Tests (`tests/incsat.rs`): 300 small scripts against trying every
assignment; larger ones where `cdcl` refutes, with a proof `lrat_check`
accepts, every set of clauses and failed assumptions called unsatisfiable;
satisfiable formulas with thousands of conflicts; planted solutions that
must all survive what was learnt; limits and malformed scripts.
`check/incsat_fuzz.py INCSAT SECONDS SEED [JOBS]` runs random scripts of
ten kinds against python-sat's CaDiCaL.

## On 4 cores: `portfolio.sh`

```sh
solver/portfolio.sh PROBLEM.smt2 WORKDIR   # bvblast and cdcl beside it, or NTFH_BIN
```

SMT-COMP gives each run 4 cores; `cdcl` uses one. `portfolio.sh` runs
`bvblast` once, then three copies of `cdcl` at once, and the first answer
wins. The copies are setting 0 (the search as it is), setting 0 on the
CNF of `bvblast -raw` (no word-level rules), and setting 1, which is
`cdcl`'s optional third argument and starts in a stable phase. The others
are then killed, each as a process group. It prints `sat`, `unsat` or
`unknown`, and `WORKDIR/winner.txt` names the winner's CNF, map, proof and
output, so the answer is checked as any other: the proof by `lrat_check`,
the model read back through the winner's own map. Each copy but the first
is held to 1,400,000 KB of address space, and a CNF over 100 MB gets the
first copy alone. With no answer it exits with the first copy's exit code
(137 when it was killed, as by running out of memory). NTFH_SETTINGS,
NTFH_HELPER_KB and NTFH_SOLO_BYTES change these. NTFH_PROOFS=off sends
each copy's proof to `/dev/null` (`winner.txt` then names `-` as the
proof): the search is the same, but a long run no longer fills WORKDIR,
where a proof can grow by gigabytes a minute. Proofs are on unless it
says otherwise, and any value but `on`, `off` or nothing is refused.

Measured on 513 problems (the 499 of the ties record and the 147 the full
run missed) under the race's limits, 4 jobs at once, 4 cores each: one
copy answered 366, three copies 380 (17 more, 3 fewer), four copies
("0 raw 1 4") 375. Every proof and every model was checked, with no wrong
answer. The copies slow each other: where copy 0 won, it took 1.29 times
as long (median). The other 2,027 files are not measured.

Tests (`tests/cdcl.rs`): setting 0 prints the same bytes and proof as no
setting, setting 1 changes the search on 16 of 16 problems with every
answer checked, and other settings are refused. With the real `bvblast`
and `cdcl`, each answer is checked on the winner's own files. With
stand-in scripts, the tests check that the first answer wins at once,
that the losers (a raw copy's `bvblast -raw` too) are stopped, that only
the first copy is unlimited, that failing copies do not end the race, the
exit codes with no answer, the CNF size above which one copy runs alone,
and the defaults. Record, breaks and scripts: `check/qf_bv_portfolio_2026-12-09/`.
NTFH_PROOFS and the competition's command were added later and are tested
in the same two tests (`check/portable_2026-12-20/`).

## The SMT-COMP upload: `package.sh`

```sh
solver/package.sh OUT_DIR    # needs docker; writes OUT_DIR/NamingFeltTooHard.tar.gz
```

SMT-COMP runs each solver in its own image (Ubuntu 26.04, glibc 2.43), on
machines whose CPUs may lack this machine's features (in 2026 a Xeon
E3-1230 v5, which has no AVX-512), with no GPU and no display. The solver
built here did not fit: all three programs needed libX11 and glibc 2.34,
and used AVX-512 registers (`zmm`) in their own code. `package.sh` builds
the Y compiler, then `bvblast`, `cdcl` and `lrat_check` with
`--static --portable -O2`, inside that image (pinned by its digest in
`package/Dockerfile`), and checks them before packing: no program
interpreter and no shared library (readelf), no name of a GPU or X11
library, and AVX only in glibc's CPU-dispatched copies of its string
functions, which glibc picks only on a CPU that has it
(`package/avx_scan.py`). It builds in that image because a static program
carries the C library it was linked with, and this machine's (CachyOS,
built for x86_64_v4) uses AVX-512 when the program starts. The archive
holds `bin/` (the three programs, `portfolio.sh`, and `NamingFeltTooHard`,
the command SMT-COMP runs), BUILD.txt (the sources' commit and hash, the
image, glibc, clang, rustc and the Y compiler's SHA-256) and SHA256. Two
builds gave the same bytes.

`bin/NamingFeltTooHard BENCHMARK.smt2` prints `sat`, `unsat` or `unknown`
and exits 0. It runs the portfolio in a new folder under `$TMPDIR` (or
`/tmp`), removed at the end, with proofs off. In the competition that
folder is in RAM and counts against the memory limit. On 13 problems that
took 7 to 62 s, with proofs on it reached 0.4 to 5.2 GB on 11 of them (up
to 84 MB a second, so a 20-minute run could fill the whole limit); with
proofs off it held at most 74 MB (the CNFs and the copies' outputs), and
every answer was the same. A bash older than 5.1 (the portfolio needs
`wait -n -p`) or a missing program prints the reason on standard error,
nothing on standard output, and exits 2.

The archive was run as the competition runs it: in that image, with no
network, a read-only file system and a 6 GB RAM disk at `/tmp`, 6 GB of
memory and no swap, 4 cores, as user nobody. On 320 problems it gave 302
right answers and no wrong answer or error; the other 18 got no answer in
time (17 reached the limit; on 1, `bvblast` ran out of memory and the
command printed `unknown`). On Ubuntu 24.04 the command answered 12 of 12.
On AlmaLinux 8 (glibc 2.28, bash 4.4) the command refuses by name, and
the programs called directly answered 12 of 12, as they did in busybox,
which has no C library at all. Under QEMU, on emulated CPUs without
AVX-512 (Skylake-Client, the competition's kind), without AVX (Nehalem)
and with nothing past the first x86-64 (qemu64), the three programs gave
the right answers and a proof that checked. On the same CPUs the old
build was refused by the system loader ("CPU ISA level is lower than
required"), and a static build without `--portable` stopped on an
illegal instruction. Against this machine's own build (AVX-512,
dynamically linked) on 12 problems, best of 3 rounds: the same conflict
counts, `cdcl` 0.95 to 1.08 times the time (median 1.00), `bvblast` 1.00
times in total. Record: `check/portable_2026-12-20/`.

## Speed against CaDiCaL

(The solver of commit 4d7c5de, before lucky phases, simplification and
the two search modes.)

`check/vs_cadical.py`, raw output in `check/vs_cadical_2026-12-02.txt`
(Ryzen 9 9950X, one core per run, no other load, one run each; CaDiCaL
3.1.0; both write text LRAT; every UNSAT proof of `cdcl` checked by
`lrat_check`, every model against its formula):

| formulas | cdcl | CaDiCaL |
|---|---|---|
| "a * b = N, a, b > 1" for primes N of 33 to 35 bits (9, unsatisfiable; `check/factor_cnf.py`) | 25.68 s | 16.68 s |
| the same at 36 bits (3) | 38.73 s | 15.48 s |
| random 3-SAT, 250 variables, ratio 4.26: unsatisfiable (5) | 9.08 s | 13.76 s |
| the same: satisfiable (5) | 2.39 s | 1.84 s |
| all 22 | 75.87 s | 47.74 s |

On the multiplier circuits, the kind of formula a bit-blaster makes, CaDiCaL
is 1.5x faster at 33 to 35 bits and 2.5x at 36; on the random
unsatisfiable formulas `cdcl` is faster on all five. Not the language:
on the 36-bit circuit `cdcl` propagates 6.2 million literals a second and
CaDiCaL 7.5 million (counts of an earlier run, beside a game), but CaDiCaL
needs 1.7x fewer conflicts and 3x fewer propagations per conflict (it
shrinks 42% of learnt literals, among much else).

## The bit-blaster, `bvblast.ysu`

```sh
target/release/Y solver/bvblast.ysu -o bvblast
./bvblast PROBLEM.smt2 FORMULA.cnf MAP   # then cdcl and lrat_check as above
./bvblast -raw PROBLEM.smt2 FORMULA.cnf  # without the word-level rules
./bvblast -smt PROBLEM.smt2 FORMULA.cnf  # the terms after the rules, as SMT-LIB
./bvblast -forms PROBLEM.smt2 FORMULA.cnf  # every sum by its form (for the tests)
```

It turns an SMT-LIB 2 QF_BV problem into CNF that is satisfiable exactly
when the problem is. MAP (optional) gets a line per declared constant: its
width (0 for a Bool), the literal of each bit, bit 0 first, then its name,
so a model of the CNF gives the constants' values.

- **What it reads:** `declare-fun` with no arguments, `declare-const`,
  `define-fun` with or without parameters, `assert`, one `check-sat`, and every
  QF_BV operator: the Boolean ones (`not and or xor => = distinct ite`),
  `bvnot bvand bvor bvxor bvnand bvnor bvxnor bvneg bvadd bvsub bvmul
  bvudiv bvurem bvsdiv bvsrem bvsmod bvshl bvlshr bvashr concat bvcomp`,
  the eight comparisons, `extract zero_extend sign_extend rotate_left
  rotate_right repeat`, constants as `#b`, `#x` and `(_ bvN W)` (N taken
  mod 2^W, any length), `let` (bindings see the outer names, as SMT-LIB
  says), and `(! TERM :named NAME)`. `set-info`, `set-option`,
  `set-logic`, `get-model` and the like are skipped. A function's body
  sees its parameters and the names declared or defined before it, never
  the `let` names where it is called, as SMT-LIB says.
- **What it refuses:** a malformed or ill-sorted problem exits 1 (a width
  that does not match, an undeclared name, a name declared, defined or
  named twice, an extract past the width, a call with the wrong number or
  sorts of arguments, a parameter named twice). Anything it does not
  handle exits 3: `declare-fun` with arguments (uninterpreted functions),
  a function called before its definition (so none calls itself),
  `:named` inside a function's body, `push`/`pop`, `check-sat-assuming`,
  more than one `check-sat`, an assertion after it, none at all.
- **How:** the problem is read into word-level terms, each made once (a
  hash table finds it again) and simplified by the rules below as it is
  made. Then only the terms the assertions need are bit-blasted: each a
  vector of literals, each operator a circuit of Tseitin gates (AND, XOR,
  multiplexer). A gate with a constant input is folded, and the same gate
  asked for twice is made once (a hash table), so a ground term makes no
  clauses at all. Adders ripple; a product by a constant is a sum of
  signed digits (plus or minus 2^j, no two next to each other), so a
  coefficient such as 2^63 - 1 costs one adder; other products add
  shifted rows; division restores (dividing by 0 gives all ones and
  the dividend, as SMT-LIB defines it); the signed forms follow SMT-LIB's
  definitions on the magnitudes; shifts are a barrel of `log2(w)` stages
  plus "some higher bit set". Terms are parsed with an explicit stack, so
  deep nesting does not use the call stack. A function's body is read once
  at its definition with every parameter 0 (so a malformed body is refused
  even if it is never called; constant inputs make no clauses), then again
  at each call with the parameters bound to the arguments. 3,000 nested
  `let`s of 64-bit operations (including division) made 11.4 million
  variables and 48.7 million clauses in 4.8 s at commit 230dd78, before
  the rules.

### The word-level rules

Every rule rewrites a term to one equal to it for every value of the
declared constants. They are on unless `-raw` is given; with `-raw` each
term is blasted as written.

- **Sums.** At widths up to 64, `bvadd`, `bvsub`, `bvneg` and `bvmul` by a
  constant make one sum mod 2^w: a constant plus each term times its
  coefficient, the terms in a fixed order, no coefficient 0. So `x + y - x`
  is `y`, `~x` in a sum is `-x - 1`, and `(3 x)(5 y)` is `15 (x y)`. Wider
  terms stay `bvadd`, `bvsub`, `bvneg` and `bvmul`.
- **Equalities.** `a = b` of sums becomes one normal form of `a - b = 0`.
  `c t = k` with `c = 2^z c'`, `c'` odd, is false unless `2^z` divides `k`;
  otherwise it fixes the low `w - z` bits of `t`. A concat against a
  concat or a constant is split into its parts.
- **Comparisons.** When the high bits of both sides are constants, they
  decide unless they are equal.
- **Bits.** Shifts and rotations by a constant, and division or remainder
  by a power of 2, become extract and concat. An extract goes through
  concat, sign_extend and other extracts. It goes into `ite`, `bvand`,
  `bvor` and `bvxor` only when an arm or operand is a constant, and never
  into a sum: pushed into every such term, each bit range taken of a
  shared tree made a copy of the tree, and picorv32_mutCY took 5.7 GB and
  15 s against 115 MB and 0.35 s, servers_slapd_a_vc149789 7.9 million
  variables against 0.96 million.
- **Products as factors.** At widths up to 64, a product of two terms
  that are not constants, and a `bvshl` by a term that is not a constant,
  get a key: a coefficient and the multisets of the factors and of the
  shift amounts (`x << s` is `x` times `2^s` mod `2^w`, which is 0 for
  `s >= w`, as `bvshl` gives). Products mod `2^w` commute and associate,
  so terms with one key are equal, and the first made stands for the
  rest: `(s t) << u` and `s (t << u)` become one term, and so do
  `x (y z)` and `z (x y)`. The term kept is the one as written, so it
  costs what it did to blast; equal terms only merge. A factor or amount
  `~s`, `s` a sum, is entered as the sum `-s - 1`. A key holds at most 32
  entries. With absorption (below), 9 problems of SMT-COMP 2026 (eight
  Noetzli rewrite checks and wienand's commute08) went from 60 s timeouts
  to UNSAT in at most 0.023 s, every proof checked (see Measured).
- **Booleans and constants.** `and` is flattened and sorted, `x and not x`
  is false, `not not x` is `x`, and operators on constants are folded.
  Absorption: `y | (x & y)` and `y & (x | y)` are `y`.

**Values put in.** Then come rounds. An assertion that is a Bool constant
`x`, or `not x`, or `x = t`, gives `x` a value. So does `a = b` when a
declared constant `x` has an odd coefficient in it: it is solved for `x`
with the inverse of that coefficient mod 2^w. Every assertion is then made
again with the values in, until a round finds nothing new (100 rounds at
most). A value must not lead back to its own constant (`x = y + 1` and
`y = x + 1`), so after each round one depth-first search (`drop_cycles`)
finds such cycles and takes one value off each. Taking a value off is
always sound, since the equality it came from is still asserted. A search
of 1,024 steps (`near`) only hints which constant should get the value.
MAP still gives every declared constant's value, those put in included.
On laby_22_22_08.lp (876,000 equalities), checking each value against the
ones before it did not finish its first round in 300 s; with the one
search a round, the whole file is blasted in 4.4 s.

**Sums as written.** A flat sum can lose the sharing it had as written. A
polynomial in Horner form (`(x 113 + y) 113 + z`, Sage2/bench_5116)
becomes coefficients such as `113^k` mod 2^32, of 10.5 signed digits on
average, where a Horner step costs 3 adders. Sums built of shared sums
blast those sums again inside each one (servers_slapd_a_vc149789). So a
sum made of other sums (`a + b`, `c a`, or a sum with values put in) also
keeps that form, and an equality of sums also keeps `a = b` as written. A
form only points to terms older than its sum.

**The ways a term is blasted.** A sum may be blasted term by term; from a
sum with the same pairs (term, coefficient), plus the difference of the
constants; from a sum with its pairs but one, plus that term; or by its
form. An equality may be blasted as made or as written. Partial sums each
used on its own otherwise each get a full chain of adders: Sage2/bench_13659
gave 490,818 variables without the third way, 46,338 with it, and 88,920
for its `bvadd`s as written. `decide` picks one way for each term the
assertions need. It counts the cost in half cells: an adder's bit with
two inputs that are not constant costs 2, with one 1, with none 0 (its
gates fold), and it follows how many low bits of each term may be other
than 0 (a zero-extended byte has 8). It changes one term's way at a time
and keeps a change only if all the terms then needed cost less, in at most
three rounds. One term at a time cannot leave a sum that two equalities
share, so the search runs four times: from every equality as made and as
written, each with newer sums offered and without. The one that costs
least is kept. Every way is sound: the choice only decides how large the
CNF is. A row of a negative signed digit (in a product by a constant) is
now subtracted in an adder of its own, `x + ~(t << j) + 1`, so the `j`
cells below the row fold. Before, the 1s went into the constant, and
those cells did not fold.

**Cycles.** Every way goes to older terms, except a sum blasted from a
newer sum with its pairs but one. Such ways are needed: partial sums
written out in full are made longest first, so the sum one shorter is
newer (39 of them made 421,903 clauses when only older sums were looked
at, 32,878 with newer ones). A newer sum can lead back to its own sum:
`s = n + x` from `n`, with `n` by its form `s - x`. `break_cycle` searches
depth first from the assertions; at a cycle, it blasts the first such sum
on it term by term, and it repeats until there is no cycle. A search is
counted again after its cycles are broken: counted before,
sage/app12/bench_5585 made 1.20 times the clauses. A cycle that could not
be broken would exit 3, which has not happened. A cycle left in place
would make the blaster run out of memory, never write a wrong CNF, since a
term is blasted only after every term its way needs.

`-smt` prints the terms after the rules as SMT-LIB, to check the rules
with another solver and to count terms (a copy of a shared tree does not
show in the CNF, since its gates are shared, but it does show here).
`-smt1` prints them without the values put in.

### Tests

`tests/bvblast.rs` checks it against an evaluator of the SMT-LIB
semantics written in the test (Rust, independent of the Y code). Every
case runs three times: with the rules, with `-raw`, and with `-forms`
(every sum that has a form blasted by it and every equality as written,
so each form's value is checked, not only the forms chosen). The three
answers must agree, every UNSAT proof must pass `lrat_check`, and every
model must make every clause true:

- 250 random ground terms of every operator, widths 1 to 64: each equal to
  its value is satisfiable, and different from it unsatisfiable;
- 300 random formulas over at most 12 bits of constants (Bool and
  bit-vectors, `let`s that shadow other `let`s and declared names,
  `:named`, n-ary forms): the answer is the one trying every assignment
  gives, and every model, read back through MAP, makes every assertion
  true;
- 200 random formulas of the same kind with 1 to 3 functions defined
  first (parameters of both sorts, often named as a declared constant or a
  `let`'s name; bodies with `let`s and calls of earlier functions): calls
  in assertions, in arguments and inside `let`s that hide a declared
  constant the body may use, decided the same way;
- 400 random formulas made for the rules, decided the same way: sums with
  a term repeated or negated, products by 0, 1, all ones, powers of two
  and the top bit, shifts and divisions by constants, extracts of sums,
  products and concats, extensions, comparisons, and `x = t` for a
  declared `x` (values put in);
- 94 hand-written cases: `let` scoping, names, commands skipped and
  refused, malformed input, `(_ bvN W)` past 64 bits, division by zero in
  all five forms, shifts by the width or more, a 100-bit shift, n-ary
  `bvsub`, `=`, `distinct` and `=>`; for functions, which names a body
  sees (a parameter hiding a declared name, the caller's `let`s hidden,
  one body's names not left to the next call), argument order, calls in
  calls, and each way a definition or a call is refused;
- 110 hand-written cases for the rules, each answer checked with z3
  5.0.0 first: values that come back to their own constant, coefficients
  with negative signed digits and 2^63, odd and even coefficients solved
  for, shifts by constants with high bits set, divisions by 1 and 2^63,
  terms past 64 bits (which stay operators, not sums), bits taken out of
  a bitwise term with a constant, sums blasted from shorter sums with
  constants and coefficients that differ; for the forms, `x = -x + y + x
  + 1`, products such as `15 x + 3` and `y - 7 x + 2 z`, the same pairs
  in other orders, pairs plus one, sums of two sums, Horner forms equal
  with a byte given a value, one Horner form against two, comparisons of
  sums given values, and the cycle above; a model from the rules or from
  `-forms`, its values asserted, must be satisfiable through `-raw`, and
  one from `-raw` through the rules;
- 45 hand-written cases for products as factors and absorption, each
  answer checked with z3 5.0.0 first, mostly at 4 bits: products regrouped
  and reordered, shifts swapped, coefficients moved between factors,
  products 0 by their coefficients alone, values put into a product, `~s`
  of a sum in a factor and in an amount, and absorption either way round;
  and look-alikes that are not equal: `x << u` against `x u`, a shift by
  `u + v` that wraps, `lshr` and `ashr`, a factor twice against once,
  `(x + 1) y` against `x y`, `x ~(-y)` against `x y`, `y | (x & z)` and
  `y ^ (x & y)` against `y`; 1-bit and 72-bit cases;
- 300 random products regrouped, widths 1 to 6, decided by trying every
  assignment: two groupings of one product (UNSAT), a grouping against a
  product changed in one place (a factor replaced or plus a constant, a
  shift amount added or turned into a factor, a constant factor added), or
  a grouping equal to a leaf (78 SAT and 222 UNSAT when written);
- six size tests, since some breaks keep every answer right but make
  far larger CNFs: a product by a sparse constant costs at most twice a
  plain adder; ite, bitwise and sum trees of 8 leaves read through 57
  windows of 8 bits make at most 4 terms a window (counted in `-smt`'s
  output), and a ring `x_i = x_(i+1) + 1` of 8 leaves fewer than 64
  variables; 40 partial sums cost at most twice their `bvadd`s as
  written, and the same sums each written out in full at most a quarter
  of theirs; Horner forms equal, against a third, with a byte given a
  value, one long against two short, and trees of 16 sums (as functions
  and as declared constants) are no larger than with `-raw`; 6 sums with
  the same pairs in other orders cost at most 1.5 times one;
  `(x + y) + (x + z)` costs less with the rules than with `-forms` (so
  `-forms` is not the default under another name); a running sum with
  the term `s3 - t` made but not asserted is no larger than without it
  (the cycle above, counted before it was broken, made 3,264 clauses
  against 1,550); and 12 problems made in the shape of Sage2's pointer
  arithmetic (running sums of bytes and words, Horner steps, differences
  that cancel) may not have more clauses than they had when the test was
  written, so any growth fails the test and must be explained; for
  products as factors, at 32 bits, 21 assertions that are false whatever
  the values (6 regroupings, swaps and coefficients that wrap mod 2^32,
  each 2,000 clauses or more with `-raw`; `~s` of a sum in factors and
  amounts; absorption with the absorbed term either argument; a product
  and a shift 0 by their coefficients alone, 994 and 30 clauses with
  `-raw`) must cost at most 2 clauses, one product as written no more
  than with `-raw`, and two groupings of one product in two assertions
  at most 0.6 times `-raw`.

236 deliberate breaks, made one at a time, were run against these tests.
165 are those of commit efa8917 that still apply, moved to where that
code is now: 73 from before the rules (a wrong carry, borrow, sign, fold,
Tseitin clause, hash key or `let` scope; a body seeing the caller's
`let`s, an argument's number or sort unchecked, among others) and 92 in
the rules (a sign in a sum, a normal form, an inverse, the bits an
extract or shift takes, a value put in or rebuilt, the cycle search, the
reuse of a shorter sum, among others). The other 5 of its 170 were in the
code that blasted a sum's signed digits, which this rewrote. 71 are new:
in the forms, the ways, their costs, the cycle search and the rows of
signed digits (a form over newer terms, a coefficient or constant
dropped, a sum with the same pairs not looked for, a newer sum offered
where only older ones may be, a cell's cost, a cycle not found or not
counted again, a row's sign or carry, among others). 220 fail the tests
(2 of them because Y refuses to build them, as before).
16 do not:

- 3 in `drop_cycles`, as before: the search for the value to take off
  starting one place too low, terms left marked after a value is taken
  off, and the count of values taken off not subtracted. None can make an
  answer wrong, since taking a value off is always sound: they take off
  more values or add rounds, and a cycle the first left in place would
  make the rebuild run out of memory, not answer.
- 2 in `same_pairs` (the coefficients, or the last pair, not compared):
  a sum is only looked for among sums with the same hash key, which
  covers the same pairs, so these show only on a hash collision. The
  check is there for that case.
- 2 that change nothing: a constant's coefficient dropped when a form is
  made (it is 1 whenever the term is a constant), and a form's constant
  dropped when it is made again (a form whose terms are all constants is
  never used).
- 8 that only choose other ways, so only the size of the CNF changes. On
  341 of the 344 files of the record below (the 3 left out take seconds
  or gigabytes to blast), against this commit: a carry bit not counted
  after an add makes 20 files larger, at most 1.24 times
  (Sage2/bench_9557), with 0.32% more clauses in all; the terms already
  needed counted in a way's cost, 23 larger, at most 1.012 times, 0.01%
  fewer in all; a form set over one already set, 3 larger, at most 1.006
  times. The other 5 change no file: an old way's uses taken off before
  the new way's are added, a subtracted row that costs nothing, the low
  bits an extract drops not taken off its count, and a term off the
  cycle, or not the newer sum, picked to break a cycle.
- 1 in `main`: cycles not broken after `-forms`. Only `-forms` can reach
  it, since the ways `decide` keeps have no cycle, and no test makes a
  cycle there. A cycle left would make the blaster run out of memory, not
  write a wrong CNF.

For products as factors, 40 more breaks were made, one at a time: a
coefficient dropped or not taken mod 2^w, an amount entered as a factor,
entries not sorted, no key, a stand-in never set or never looked up,
keys for right shifts, past 64 bits or with `-raw`, a sum with a
constant read as a scaled term, absorption giving the wrong side, with
the same operator or looking at one argument only, `~s` entered as `-s`,
among others. A first pass of 25 left 11 alive, one of them unsound
(`x + 1` read as `x`: the tests then had no factor `x + c`); tests were
added for 5 of them. All 40 against those tests: 31 fail and 9 do not;
tests were added for 3 more, which now fail them. The 6 left cannot make
an answer wrong:

- no cap on a key's entries: only time (a key of n entries is sorted in
  n^2 steps);
- the width left out of a key: every key holds a term of its own width,
  so keys of two widths never match;
- a zero coefficient in a shift giving the shifted term: the coefficient
  is 0 only when that term is the constant 0, the value it would give;
- the key's operator not checked when a product's key is read: a
  product's memo is only ever set to its key;
- `~s` entered as a sum past 64 bits too: no sum is made past 64 bits, so
  the check it removes never fails;
- `~t` entered as `-t - 1` for any `t`, not only a sum: true for every
  `t`, a wider rule, not a wrong one.

What is trusted grows: the bit-blaster is tested, not proved. An LRAT proof
shows the CNF has no model; that the CNF says what the problem says rests
on `bvblast.ysu` and its tests. Lean's `bv_decide` has a proved
bit-blaster, and so does not trust this step.

### Measured

On all 2,540 QF_BV problems of SMT-COMP 2026, run on one machine beside
six of that year's entries (their submissions, from Zenodo) under the
same limits (60 s, 6 GB, 4 at a time), the files solved were: Bitwuzla-MachBV 2,467, Bitwuzla 2,461, Yices2 2,422
(with 3 wrong answers, as in the competition), Z3-GEX 2,341, cvc5 2,313,
ours 2,303 (no wrong answer, all 1,148 UNSAT proofs checked), bv_decide
2,048. The solver of commit 5047b15 solved 2,186. This was before the
word-level rules. Setup, raw results and scripts:
`check/qf_bv_2026_fair_2026-12-04/`.

On 344 of those problems (300 at random and the 51 that 6f5f3b7 lost to
Bitwuzla, 7 in both), every file was blasted with the rules and with
`-raw`, in at most 6.9 s. With the rules the CNFs have 0.451 of the
variables and 0.551 of the clauses in all (0.262 and 0.325 on the files
picked at random); 310 files are smaller, 23 the same and 11 larger, at
most 2.14 times (flat sums, see Sums as written). On the 51 lost files,
30 s each, `cdcl` answers 10 with the rules against 1 without, and
CaDiCaL 26 against 17 on the same CNFs, with no wrong answer and no two
answers that disagree. Setup, raw results and scripts:
`check/qf_bv_rules_2026-12-05/`.

On the same 344 problems, sums blasted by the ways they were written
give 0.941 of the variables and 0.956 of the clauses of the rules alone
(0.883 and 0.906 on the files picked at random; 0.424 and 0.526 of
`-raw`). 159 files are smaller, 177 the same and 8 larger, at most 1.074
times; none is larger than with `-raw`, so the 11 above are fixed
(Sage2/bench_5116 80,483 variables to 27,477, servers_slapd_a_vc149789
947,218 to 240,775). Every file was blasted in at most 7.1 s. On the 51
lost files, 30 s each, `cdcl` answers 9 both ways (2 gained, 2 lost; it
answers the 2 lost in 31.6 and 69.4 s given 300 s) and CaDiCaL 26
against 25. On all 344 CNFs, CaDiCaL gave 150 models in 10 s: each made
every clause true, and each, read back through the map, made z3 find the
original problem satisfiable; its 137 UNSAT answers all match the files'
status. Setup, raw results and scripts: `check/qf_bv_forms_2026-12-05/`.

On 499 of those problems (the 344 above and the 237 that 6f5f3b7 left
unsolved in the fair race, 82 in both), products as factors and
absorption change the CNF of 15 and leave 483 the same, byte for byte (1
runs out of 8 GB either way). 8 Noetzli files fall from about 20,000
clauses to 2 and wienand's commute08 from 6,779 to 4,394; these 9 are now
UNSAT in at most 0.023 s, every proof checked, where they ran out of 60 s
before. In 6 float files only absorption changes anything, by under
0.01%: 5 are smaller and 1 has 4 clauses more. Setup, raw results and
scripts: `check/qf_bv_products_2026-12-06/`.

On a sample of 290 SMT-LIB 2025 QF_BV problems (at most 6 from each of the
56 families), 60 s each, before the rules: ours solved 161, z3 5.0.0 199,
with no wrong answer and all 98 UNSAT proofs checked. z3 won mostly by
rewriting terms at the word level before any search. Setup, raw results
and scripts: `check/qf_bv_sample_2026-12-03/`.

## Not yet

- Text LRAT only (no binary LRAT).
- Clause ids index a dense table, so memory grows with the largest id.
- Each RAT step scans every live clause.
- Deleted clauses' memory is not reused, and elimination writes many
  new clauses. In the fair race 15 of the 2,540 problems ran out of
  6 GB. On the 8 CNFs where `cdcl` itself ran out
  (`check/qf_bv_gap_2026-12-06/`), freeing each round's work space
  brought 6 down to 2.2 to 4.3 GiB in 60 s (they now run out of time,
  as CaDiCaL does on them); the other 2 are CNFs of 1.3 and 2.7 GB and
  still need more than 6 GB.
- No subsumption, vivification, equivalent-literal substitution,
  clause shrinking or local search, all of which CaDiCaL has.
- The checker's speed against `lrat-check` or `cake_lpr` is not recorded.
- The bit-blaster: no uninterpreted functions, no `push`/`pop`, no
  incremental solving, no proof that it is right. Its word-level rules are
  far fewer than z3's or Bitwuzla's.
- The ways of blasting a sum are chosen by a count of adder cells, an
  estimate. 8 of the 344 files above make a larger CNF than with the rules
  alone, at most 1.074 times (four sage/app8 and app9 files); why the
  estimate misses there is not known yet. 20230221-oisc-gurtner has more
  clauses with the rules than with `-raw` (1.65 times with the forms),
  though fewer variables.
- The SAT search: on the CNFs of the 51 files above, CaDiCaL answers 17
  in 30 s that `cdcl` does not, and `cdcl` none that CaDiCaL does not.
  A smaller CNF does not always help `cdcl`: two satisfiable Sage2 files
  with 0.60 of the clauses took it 31.6 and 69.4 s, against 15.5 and
  9.1 s before. Of the 237 problems 6f5f3b7 left unsolved, CaDiCaL answers
  65 on our CNF in the time `cdcl` had (`check/qf_bv_gap_2026-12-06/`).
  Turning CaDiCaL's features off one at a time, only elimination (18 of
  the 65) and stable mode (11) cost much, and `cdcl` has both; CaDiCaL cut
  down to about what `cdcl` has still answers 41. On 7 of these CNFs
  `cdcl` propagates at 0.30 to 1.04 times that cut-down CaDiCaL's rate but
  needs 1.8 to 220 times its conflicts: the gap is the order of the
  search, not its speed per step. Most of that order was the tie rule of
  stable mode (above): with it `cdcl` answers 17 of the 65 in 60 s, all
  among the 41 of cut-down CaDiCaL, which still answers 24 more (8
  bruttomesso, 5 pspace, 5 log-slicing); full CaDiCaL answers all 65.
  On 499 problems chosen around our losses, the solver with the rule
  answers 355, ours-3 of the race 262, cvc5 369 and Bitwuzla-MachBV 427;
  the solver of the commit before (ca0bd80) answers 336, so the rule
  itself gains 22 and loses 3 (`check/qf_bv_ties_2026-12-07/`). The
  order of the watch lists (above) was the next part of that order: with
  each moved watch at the end of its list, the solver answers 365
  of the 499 (15 more, 5 fewer: 8 more bruttomesso, 4 more log-slicing)
  and 29 of the 65 (`check/qf_bv_watches_2026-12-08/`). Still behind
  cvc5 on log-slicing (5 of 30 against 16), bruttomesso (18 of 23
  against 22) and pspace (0 of 8 against 5).
