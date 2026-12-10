# Empty proofs in safe mode, and parameter facts on every backend (2026-12-10)

A change to Y, not to the solver: the LLVM module the new compiler makes of each of cdcl,
bvblast and lrat_check is byte for byte 999717b's. What changes is what the compiler says
about the proofs of their loop invariants.

## The question

In `@safe` code z3 proves two things about each `@invariant`: that it holds when the loop
is entered, and that an iteration which starts with it (and with the loop's condition)
ends with it. If the facts one of those proofs starts from contradict each other, z3
accepts it whatever the invariant says: `@invariant(i == 99)` would pass as well. Such a
proof checks nothing, and until now it was reported as `proved` like any other.

## What the compiler does now

After every proof z3 accepts, the type checker queues two questions, and asks all of a
program's questions in one more run of z3, each in a scope of its own and limited to
5,000,000 units of z3's work (`:rlimit`, the same answer on every run):

1. Do the facts alone contradict each other? Then the proof is **empty**: a warning names
   the facts that clash (z3's unsat core, by line), and the invariant's fact in
   `--emit-guarantees` is `empty`, which `ydb verify` prints as `EMPTY PROOF`.
2. Does the invariant hold from its variables' types alone? Then it is proved, and its fact
   says it states nothing about the loop (a note, not a warning: `@invariant(true)` is how a
   loop with nothing to state is written).

A question z3 does not answer is said in the fact ("not decided"). `--explain-proofs`
prints every invariant with the facts each of its proofs used. The facts go to z3 sorted,
and the facts it names are listed sorted (no line first, by text, then by line), so a report
is the same on every run: before, the order followed a hash set and changed between runs.

A range no value lies in is refused where it is written, since every proof from it would be
empty: a `let`'s `@bounds(5, 1)`, `@elems(5, 2)`, a parameter's `@bounds(n + 1, n)`.

Two programs that have empty proofs (`raw/probes/`):

- `p4.ysu`: `let mut i: I64 = 20;` then `@invariant(i >= 20)` on `while i < 10`. The loop
  never runs; the proof for an iteration starts from `i >= 20` and `i < 10`.
- `q1.ysu`: `@invariant(i >= 5)` on `for i in 5..2`. The clash is `5 <= i <= 1`.

What it does not see (`q2.ysu`): the conditions of `if`s around a loop are not facts of its
proofs, so a loop inside `if x > 5 { if x < 3 { ... } }` is proved or refused as if they
were not there, and its proofs are not empty. The proof on entry gives z3 a variable's type
only when its value on entry is not known, so "holds by itself" is said of an invariant on
a loop counter only when it holds for every whole number.

## The solver

`scripts/solver_reports.sh` (two runs each, byte for byte the same; `raw/solver_reports/`):

| program | invariants | empty | hold by themselves | not decided | warnings |
| --- | ---: | ---: | ---: | ---: | ---: |
| lrat_check | 27 | 0 | 19 | 0 | 0 |
| cdcl | 120 | 0 | 49 | 0 | 0 |
| bvblast | 242 | 0 | 86 | 0 | 0 |
| all | 389 | 0 | 154 | 0 | 0 |

The 154 that hold by themselves are all `@invariant(true)`.

## Two older faults, found on the way (from 23c083a, the range facts)

Testing the refusal of an empty parameter `@bounds` built its control, `@bounds(n, n + 1)`,
and clang refused the module. `raw/param_facts_old/old_compiler.txt`, Y at 999717b:

- `only_param_bounds.ysu`, a program whose only fact is an integer parameter's `@bounds`:
  `use of undefined value '@__y_fact_fail'`. The range check calls that function, which
  was defined only with the vector helpers; every test program of 23c083a used a vector.
- `g40.ysu`, `g(40)` into `@bounds(0, 9) m`: `--emit-native` built it and it exited 40, and
  `--emit-cpu`'s Rust has no check. The circuit and co-processor backends had no code for
  the facts either.

Now the range check asks for the helper, and `--emit-cpu`, `--emit-native`, the circuit
targets and `--emit-coprocessor` refuse a parameter fact by name. `--emit-ptx` compiles
kernels only, and a kernel cannot call such a function.

## Tests

`tests/empty_proofs.rs` (9): an empty `while` proof names its clash and is `empty`, next to
the same loop that runs, `proved`, no warning; a `for` over an empty range; invariants that
hold by themselves (`true`, `(i >= 0) || (i < 0)`, and `n <= 2^63 - 1` for a parameter `n`,
which needs its type) next to `i >= 0`, which does not; `--explain-proofs` names the step,
the condition and the invariant and not an unused `let`; the list is printed only when asked
for; facts in one order on three runs; a proof about a vector's length is decided;
`yverify.py` prints EMPTY PROOF and PROVED; a stub z3 that answers once leaves the fact
`proved` with "not decided"; three empty ranges refused next to the same ranges the right
way round.

`tests/param_facts_every_backend.rs` (2): every backend flag the CLI lists stops `g(40)`
and lets `g(3)` through (the default build returns 3; `--jit` and `--target=jit`), defines and calls the check in its LLVM
text (`--emit-llvm`, `--target=llvm`), refuses the fact by name next to the same program
without it (CPU, native, co-processor, and with `--features zk` the four circuit
spellings), or compiles no such function (PTX); the search for facts finds them in methods
and modules.

## Deliberate breaks

`scripts/breaks.py`, one at a time, each run against both test files (`--features zk` for
the circuit refusal). Final tree: 2026-12-10 19:54:01 to 20:00:28, 28 breaks, 26 caught
(`raw/breaks/final/`). A first run of the first 25 on the tree before the sorting
(19:45:07 to 19:50:59) caught 24 of 25, the same B8 surviving (`raw/breaks/first/`).

The two that survive:

- B8, labels after `;` read as terms when free symbols are declared: that function declares
  only names shaped `name_<digits>` the query does not declare already, so a label word
  can add an unused constant and never change an answer.
- B26, facts not sorted before they go to z3: the facts z3 names are sorted afterwards
  (B27, which removes that, is caught), so the order given to z3 matters only for a proof
  with more than one smallest set of facts that z3 could name. No test has one.

## What ran alongside, and what was not measured

Roblox (`sober`) was running throughout; Steam was not. Nothing here is timed: the cost of
the extra run of z3 per program was not measured, and no number in this folder is a time.

## Files

- `raw/solver_reports/*.txt`: the reports of the solver's three programs.
- `raw/probes/*.ysu`: the programs above, and `q4.ysu`, `vv.ysu`, `ord.ysu` (the unused
  `let`, a vector's length, the five facts in one order).
- `raw/param_facts_old/`: the two programs and what 999717b's compiler did with them.
- `raw/breaks/{first,final}/`: each break's result (`breaks.json`), the log and the times.
- `scripts/`: `solver_reports.sh`, `breaks.py`.
- `SHA256`: of every file here.
