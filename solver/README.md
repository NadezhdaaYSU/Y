# A solver in Y: the trusted checker first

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
loop's invariant is proved by z3, and every vector index is checked when
the program runs.

```sh
cargo build --release
target/release/Y solver/lrat_check.ysu -o lrat_check
./lrat_check FORMULA.cnf PROOF.lrat
```

It prints `s VERIFIED` and exits 0 only if every proof line checks and one
of them adds the empty clause. Anything else prints `s NOT VERIFIED` with
the line and the reason, and exits 1. A file that cannot be read also stops
it with exit 1, and wrong usage exits 2.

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
compiler. The checker itself is 530 lines, comments included.

## The solver, `cdcl.ysu`

```sh
target/release/Y solver/cdcl.ysu -o cdcl
./cdcl FORMULA.cnf PROOF.lrat     # exit 10: s SATISFIABLE and v lines
./lrat_check FORMULA.cnf PROOF.lrat   # after exit 20: s UNSATISFIABLE
```

- Two watched literals (linked lists of watch slots), phase saving,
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
  longest conflict-free assignment so far). In both, the variables in the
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
  (its variables are in too many clauses to be eliminated).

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
- **How:** each term is a vector of literals; each operator a circuit of
  Tseitin gates (AND, XOR, multiplexer). A gate with a constant input is
  folded, and the same gate asked for twice is made once (a hash table),
  so a ground term makes no clauses at all. Adders ripple; multiplication
  adds shifted rows; division restores (dividing by 0 gives all ones and
  the dividend, as SMT-LIB defines it); the signed forms follow SMT-LIB's
  definitions on the magnitudes; shifts are a barrel of `log2(w)` stages
  plus "some higher bit set". Terms are parsed with an explicit stack, so
  deep nesting does not use the call stack. A function's body is read once
  at its definition with every parameter 0 (so a malformed body is refused
  even if it is never called; constant inputs make no clauses), then again
  at each call with the parameters bound to the arguments. 3,000 nested
  `let`s of 64-bit operations (including division) make 11.4 million
  variables and 48.7 million clauses in 4.8 s.

`tests/bvblast.rs` checks it against an evaluator of the SMT-LIB
semantics written in the test (Rust, independent of the Y code):

- 250 random ground terms of every operator, widths 1 to 64: each equal to
  its value is satisfiable, and different from it unsatisfiable;
- 300 random formulas over at most 12 bits of constants (Bool and
  bit-vectors, `let`s that shadow other `let`s and declared names,
  `:named`, n-ary forms): the answer is the one trying every assignment
  gives, every UNSAT proof passes `lrat_check`, and every model, read back
  through MAP, makes every assertion true;
- 200 random formulas of the same kind with 1 to 3 functions defined
  first (parameters of both sorts, often named as a declared constant or a
  `let`'s name; bodies with `let`s and calls of earlier functions): calls
  in assertions, in arguments and inside `let`s that hide a declared
  constant the body may use, decided the same way;
- 94 hand-written cases: `let` scoping, names, commands skipped and
  refused, malformed input, `(_ bvN W)` past 64 bits, division by zero in
  all five forms, shifts by the width or more, a 100-bit shift, n-ary
  `bvsub`, `=`, `distinct` and `=>`; for functions, which names a body
  sees (a parameter hiding a declared name, the caller's `let`s hidden,
  one body's names not left to the next call), argument order, calls in
  calls, and each way a definition or a call is refused.

74 deliberate breaks each fail these tests: 47 in the operators and
scoping (a wrong carry, borrow, sign, fold, Tseitin clause, hash key or
`let` scope, among others) and 27 in functions (a body seeing the caller's
`let`s, a name's scope or context not restored after a body, an argument's
number or sort unchecked, parameters bound in the wrong order, among
others).

What is trusted grows: the bit-blaster is tested, not proved. An LRAT proof
shows the CNF has no model; that the CNF says what the problem says rests
on `bvblast.ysu` and its tests. Lean's `bv_decide` has a proved
bit-blaster, and so does not trust this step.

On all 2,540 QF_BV problems of SMT-COMP 2026, run on one machine beside
six of that year's entries (their submissions, from Zenodo) under the
same limits (60 s, 6 GB, 4 at a time), the files solved were: Bitwuzla-MachBV 2,467, Bitwuzla 2,461, Yices2 2,422
(with 3 wrong answers, as in the competition), Z3-GEX 2,341, cvc5 2,313,
ours 2,303 (no wrong answer, all 1,148 UNSAT proofs checked), bv_decide
2,048. The solver of commit 5047b15 solved 2,186. Setup, raw results and
scripts: `check/qf_bv_2026_fair_2026-12-04/`.

On a sample of 290 SMT-LIB 2025 QF_BV problems (at most 6 from each of the
56 families), 60 s each: ours solved 161, z3 5.0.0 199, with no wrong
answer and all 98 UNSAT proofs checked. z3 wins mostly by rewriting terms
at the word level before any search, which this bit-blaster does not do.
Setup, raw results and scripts: `check/qf_bv_sample_2026-12-03/`.

## Not yet

- Text LRAT only (no binary LRAT).
- Clause ids index a dense table, so memory grows with the largest id.
- Each RAT step scans every live clause.
- Deleted clauses' memory is not reused, and elimination writes many
  new clauses: 15 of the 2,540 problems above run out of 6 GB.
- No subsumption, vivification, equivalent-literal substitution,
  clause shrinking or local search, all of which CaDiCaL has.
- The checker's speed against `lrat-check` or `cake_lpr` is not recorded.
- The bit-blaster: no uninterpreted functions, no `push`/`pop`, no
  incremental solving, no word-level simplification before blasting (z3
  and Bitwuzla rewrite a great deal first), no proof that it is right.
