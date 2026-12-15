# A Lean bridge: Y's results become Lean theorems, 2026-12-13

Two kinds of results that Y computes now become theorems that Lean's kernel
checks, without trusting Y, the C compiler, compiled Lean code or
`native_decide`:

- **(a) A proved `prove` block** (manual 20.9). With `--prove-lean`, each
  proved statement also writes `<program>.<name>.lean`: the theorem
  `∀ x ∈ Set.Icc a b, ..., lhs REL rhs` over the reals, with the expression
  taken from the Y source, and a proof that runs a certificate checker in the
  kernel (`decide +kernel`). The checker uses exact rational interval
  arithmetic and is proved correct once, in `proofs/lean/YCert/Interval.lean`.
- **(b) An UNSAT answer of `solver/cdcl.ysu`.** `tools/lrat_to_lean.py`
  turns the CNF and the LRAT proof that `cdcl` writes into the theorem "this
  CNF has no satisfying assignment", checked by an LRAT checker that runs in
  the kernel and is proved correct once, in `proofs/lean/YCert/Lrat.lean`.
  **The theorem is about the CNF.** `solver/bvblast.ysu`, which turns a QF_BV
  problem into that CNF, is not proved, so this is not yet a theorem about
  the original QF_BV problem.

`tools/lean_gate.py` decides whether to believe a generated file. It builds
it with `lake build` beside a statement it writes itself from the Y source
(or the DIMACS file), requires Lean to accept that the proof proves exactly
that statement, requires `#print axioms` to list only `propext`,
`Classical.choice` and `Quot.sound`, and replays the proof with
`leanchecker`.

Machine: AMD Ryzen 9 9950X (16 cores, 32 threads), 46 GB, RTX 4070 Ti SUPER
(driver 620.73.04), Linux 7.3.6-2-cachyos, Python 3.14.10, rustc 1.97.1.
Steam was running during every timed run and Sober (Roblox) during some;
each raw file with timings says which.

## Versions (pinned)

- elan 4.5.0; Lean 4.36.0 (`leanprover/lean4:v4.36.0`, commit
  611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9), in `proofs/lean/lean-toolchain`.
- Mathlib `v4.36.0`, rev fc4f59e577feb1a4956671bc04ac18aaaf8cd842, in
  `proofs/lean/lakefile.toml` and `proofs/lean/lake-manifest.json` with its
  dependencies: plausible 054b228ce0ac61d767c6e71ba73a24728f191b72,
  LeanSearchClient 4fb58e749ef3fc0395fe274f6cab70c2ea85f1c9, importGraph
  8370c640afcd1cc3fb1cb9bf1560cc66eafee5e0, proofwidgets
  2f0f3520daeac2d9310ff25b7a877a0e5cdaa203, aesop
  66ff77cf0c4c898799e4b94d14db55f7a02d0c5a, Qq
  ff055a2fcc835935e0ae607339b455a5f5896b4b, batteries
  b4b25a3886a16daacaf6615c2eea7170a6e8f458, Cli
  50810f72af7618bee62fe9800dc26e806c188703.
- Set up once: `cd proofs/lean && lake exe cache get && lake build`
  (Mathlib's prebuilt files are downloaded; only `YCert` is compiled).

## Prior art, and how Y's bridge differs

- **LeanCert** (Lean 4 library for certified numerics: interval bounds,
  global optimization, root finding, integration bounds; Reservoir
  `@alerad/LeanCert`). It proves bounds on real expressions, including `exp`
  and `cos`, from certificates such as a Taylor depth, by running a checker
  on the certificate. Its checks run with `native_decide` by default (its
  author wrote on Zulip that rational arithmetic was too slow in the kernel,
  because of gcds in deep Taylor series), which trusts the Lean compiler and
  the compiled code; it also has a kernel mode. **Y's bridge**:
  the search is done outside Lean (Y's prover, on CPU threads or the GPU),
  Lean only re-checks the finished split tree; every check runs in the
  kernel (`decide +kernel`), never `native_decide`; and to make that
  affordable the checker's numbers are unreduced fractions over `Nat`
  computed with the kernel's GMP-backed `Nat` functions (no gcd). In
  exchange Y supports only `+ - * /`, unary `-`, `sqrt`, `abs`, `square`,
  `pow`, `min`, `max`: no `exp`, `log` or `sin`, which LeanCert has.
  Reusing LeanCert's checker would have meant its trust in `native_decide`,
  which this stage rules out.
- **FloatSpec** (Beneficial AI Foundation; a port of Coq's Flocq to Lean 4,
  in development, version 0.7.0 targeting Lean 4.29). It formalises
  floating-point formats, rounding and error lemmas. **Y's bridge** does not
  reason about floats at all: the Lean checker recomputes each leaf in exact
  rationals, so the F64 rounding Y used is not part of the proof. FloatSpec
  becomes relevant for Stage 4 (proved float error bounds).
- **Flean** (`MinusGix/flean`; IEEE 754 formats, the rounding modes, `+ - *
  /` and their error bounds, following the Handbook of Floating-Point
  Arithmetic, meant to be computable; its README says parts are unfinished).
  Same relation as FloatSpec: not needed here, a candidate for Stage 4.
- **The LRAT checker behind `bv_decide`** (`Std.Tactic.BVDecide.LRAT`, in
  Lean core since the LeanSAT merge): a checker for RUP and RAT steps with a
  soundness proof (`check_sound` / `unsat_of_check`). `bv_decide` runs it
  through `Lean.ofReduceBool`, which trusts the compiled checker. We tried to
  reuse it in the kernel instead: its functions are defined by well-founded
  recursion over arrays, which the kernel does not unfold, so
  `decide +kernel` cannot evaluate it. **Y's bridge** has its own checker,
  written with structural recursion only (a trie of clauses keyed by id,
  literal sets as bit masks over `Nat`), with its own soundness proof
  (`first_sound`, `part_sound`, `sat_empty`). It checks RUP steps only;
  `tools/lrat_to_lean.py` refuses a RAT step by name (cdcl writes none).

## How it works

### (a) A `prove` block as a Lean theorem

`Y prog.ysu --prove-lean` proves each block as before (manual 20.9) and also
writes `prog.NAME.lean` beside the program, through a `.part` file renamed
when complete. The compiler's report names it (`; Lean theorem
prog.NAME.lean`). The file has four parts:

1. **The statement, as data.** `prog : Prog` holds the lets, `lhs`, `rhs` and
   the relation as a tree of `E` (`.var i`, `.letv j`, `.const q`, `.add`, ...),
   and `dom` the domain as written, each end an exact rational (`0.1` is the
   rational 1/10, not an `F64`). `E.eval` (in `YCert/Interval.lean`) gives the
   real value of a tree, with Mathlib's `Real.sqrt`, `|.|`, `^`, `min`, `max`.
2. **The certificate, as data.** The split tree in preorder as a list of
   tokens: `.S v m` splits the current box on variable `v` at the dyadic `m`
   (low half first), `.L [s₁, ...]` is a leaf with the bounds of its square
   roots, `.X` a subtree checked in another part. A dyadic is written exactly
   (`dp m e` is m / 2^e, `dP m e` is m * 2^e, `dn`, `dN` their negatives). A
   leaf's bound of `lhs - rhs` is not written: Lean recomputes it.
3. **The check.** The tree is cut into parts of about 500 tokens (at most
   1,000 each): a subtree of 500 tokens or more becomes its own part, and the
   root part is last. For each part `k` the file states its box `bK` and its
   tokens `cK`, and proves `partK : partOk prog bK cK [...] = true` with
   `decide +kernel`: Lean's kernel runs the checker. `partOk` walks the
   tokens with a stack of boxes; at each leaf it evaluates `lhs - rhs` (and
   the lets) in exact rational interval arithmetic and requires the bound to
   decide the relation (for `>`, a low end above 0), each square root's
   stated bound `[l, h]` for an argument `[a, b]` to satisfy `a ≥ 0`,
   `l ≤ 0 or l * l ≤ a`, and `b ≤ h * h`, and each divisor's interval to
   exclude 0; it requires the boxes handed to other parts to be exactly the
   ones listed. Then `hK : Holds prog [bK]` follows from `partOk_sound` and
   the `h` theorems of the parts it handed on, and `root := h_last`.
4. **The theorem.** `theorem NAME : ∀ x ∈ Set.Icc (a : ℝ) b, ..., let t :=
   ...; lhs REL rhs` and, when the statement has a division or a square root,
   `theorem defined`: at every point every divisor is not 0 and every square
   root's argument is at least 0. Both follow from `root` and `holds_start`
   by unfolding `E.eval` with `simp only` over a fixed list of lemmas. The
   second one is needed because Lean's `x / 0` is 0 and `Real.sqrt` of a
   negative number is 0: without it, `1 / x > -1` on a box holding 0 would
   be "true" in Lean for a reason Y does not mean.

The library proves once (`partOk_sound`, `holds_start`, `ieval_sound`,
`leafOk_sound`, `inI_mul` and the rest) that parts that check make the
statement true over the reals. The checker's numbers are fractions
`(p - q) / (d + 1)` of natural numbers, never reduced, computed with the
`Nat` functions the kernel runs with GMP (`Nat.add`, `Nat.mul`, `Nat.ble`
called directly). Mathlib's `ℚ` would take a gcd at every step.

### (b) An UNSAT answer as a Lean theorem

`python3 tools/lrat_to_lean.py FORMULA.cnf PROOF.lrat OUT.lean` reads the
DIMACS formula and the LRAT proof (`cdcl FORMULA.cnf PROOF.lrat` writes one),
and writes `cnf : List (List Int)`, the steps, and

    theorem unsat : ¬ ∃ a : Nat → Bool, ∀ c ∈ cnf, ∃ l ∈ c, a l.natAbs = decide (0 < l)

The proof is cut into parts of about 10,000 numbers (`--part-fields=N`). The
first part starts from the formula; each part checks its steps against a
clause database (a binary trie keyed by clause id) and ends by requiring a
list of clauses, the ones later parts use, to be in its database
(`allIn`). Each part is a theorem: "every assignment that satisfies the
clauses this part starts from satisfies the ones it hands on"
(`first_sound`, `part_sound`). The last part hands on only the empty clause,
which no assignment satisfies (`sat_empty`). A step is a RUP lemma (unit
propagation over the hinted clauses, the assignment kept as a bit mask in a
`Nat`) or a deletion. A RAT step (a negative hint) is refused by name; cdcl
writes none.

### The gate

`python3 tools/lean_gate.py PROGRAM.ysu NAME FILE.lean` (or `--cnf
FORMULA.cnf FILE.lean`) decides whether to believe a file:

1. **Text check.** The file must start with `import YCert.Interval` (or
   `YCert.Lrat`). With comments removed, it must not contain `sorry`,
   `admit`, `native_decide`, `ofReduceBool`, `axiom`, `opaque`, `unsafe`,
   `implemented_by`, `extern`, `macro`, `syntax`, `notation`, `elab`,
   `instance`, `attribute`, `import` (again), `@[`, `#` or about 30 other
   words that can change what Lean accepts or how; every top-level line must
   be `namespace`, `end`, `open`, `def`, `noncomputable def`, `theorem` or
   one of five allowed `set_option` lines. Y writes nothing else.
2. **The statement, written by the gate.** It reads the block from the
   program with the parser of `tools/ycert_check.py` (no code shared with the
   compiler) and writes `YGate.stmt` itself, every operation in
   parentheses, and `YGate.defined` when there are conditions. For a CNF it
   reads the DIMACS file with its own strict reader and writes `YGate.cnf`.
3. **Build.** In a fresh folder: `lake build` of the file and a file
   holding `theorem YGate.check_stmt : YGate.stmt := YProve.NAME` (for a
   CNF, `YUnsat.cnf = YGate.cnf` by `decide +kernel`, then `unsat`), so Lean
   itself checks that the file proves exactly the gate's statement.
   `#print axioms` on each check must list only `propext`,
   `Classical.choice` and `Quot.sound`.
4. **Replay.** `leanchecker` re-checks both modules' declarations in a fresh
   kernel from the compiled `.olean` files, so an option that skipped kernel
   checks during the build (`debug.skipKernelTC`) is caught.

What is trusted: Lean's kernel (twice: in the build and in `leanchecker`),
Mathlib's definitions of `ℝ`, `Set.Icc`, `Real.sqrt`, `|.|`, `^`, `min`,
`max`, the gate (its reading of the Y source and of the DIMACS file), and
Python. Not trusted: Y, rustc, LLVM, the GPU, `cdcl`, the generated `.lean`
file, and Lean's compiler.

### Decisions made while building it

The numbers in this list were measured while the bridge was being built,
with `lake build` of a file alone (not the gate), on earlier versions of the
files; whether Sober or Steam was running was not written down. The ladder
below measures the final code.

- **Std's LRAT checker cannot run in the kernel** (`raw/prior_art/`).
  `decide +kernel` of `check_sound` on a four-clause formula with a
  two-step proof stops with "Reduction got stuck at
  `Std.Tactic.BVDecide.LRAT.Internal.check.go`" (`T.lean`; `go` is defined
  by well-founded recursion). Driving its step functions from our own loop
  with fuel (`F.lean`) got stuck one level down, in
  `Assignment.ofClause`, which builds a `Std.HashMap`. `bv_decide` runs
  the checker with `Lean.ofReduceBool` instead, which the gate forbids.
- **Parts.** One declaration's kernel memory grew with its work: php8 (907 KB
  of LRAT) as one theorem was killed at 12 GB; in 27 parts it used 3.50 GB.
  For intervals, R4 upper (2,818 leaves) as one declaration took 8.36 s and
  3.76 GB, in parts 5.6 s and 2.59 GB.
- **Text, not packed numbers.** Lean keeps about 14 to 21 KB of memory per
  element of a written list of `Tok` terms, so packing the data into large
  hexadecimal numbers and decoding them in the kernel was tried; it made the
  check 1.5 to 2.5 times slower (php8 274 s against 130 s), and Lean parses
  big hexadecimal literals in quadratic time. Only the lists of clauses
  handed between LRAT parts are packed (`liveOf`).
- **`autoImplicit` off.** A converter bug wrote `live1` before defining it;
  with Lean's default `autoImplicit`, the name became a variable of the
  theorem, and the proof failed only later, for an unclear reason. Both
  generators now write `set_option autoImplicit false`, the only form of
  that option the gate allows.
- **`native_decide` in Lean 4.36.** It adds an axiom named
  `<declaration>._native.native_decide.ax_1_1`, not `Lean.ofReduceBool`.
  The gate's axiom check catches it either way; the text check refuses the
  word.

## Found during the checks: numbers read as natural numbers

The sweep's control compiles Example 23 of the manual with `--prove-lean`
(`raw/sweep/control/`). Y proved all four statements, but the gate rejected
two of Y's own files (`newton_low`, `newton_high`: `x / 2 + 1 / x`) with
"Type mismatch". The file's `defined` said `∀ x ∈ Set.Icc (1 : ℝ) 2, 2 ≠ 0
∧ x ≠ 0`, and Lean typed the `2` of `2 ≠ 0` as a natural number: nothing
beside it fixed its type. The proof showed the real `2 ≠ 0`, so the build
failed. That failure was safe, but the gate wrote its own statement the
same way, which was not: in a statement of numbers alone the gate's
statement was about natural numbers. `prove trunc: forall x in [0, 1] { 1 -
2 >= 0 }` is false over the reals, and in `ℕ` it is true (`1 - 2` is 0). A
hand-written file proving the `ℕ` reading by `decide` was **accepted** by
the gate as "Lean proves that prove trunc ..." (`raw/natgap/result.txt`,
the gate as it was, then as it is now). No test had a number without a
variable beside it.

Fixed: the writer and the gate write every number as `(c : ℝ)`, the gate
types every let (`let t : ℝ := ...`) and every exponent (`(3 : ℕ)`), and
turns `autoImplicit` off in the files it writes itself. Tests added:
`consts` (a let of numbers alone, a divisor that is a number, a right side of
numbers alone) is proved, its text is checked and the gate accepts it; Y's
file for `1 - 2 < 0` is accepted and the hand-written `ℕ` proof of `1 - 2
>= 0` is rejected. Example 23's four files now pass the gate.

## Tests: `tests/lean_bridge.rs`, 7 tests

The oracle is `tools/lean_gate.py`: it states what was asked itself, from
the Y source (with `tools/ycert_check.py`'s parser) or from the DIMACS file
(its own reader), and Lean decides whether the file proves exactly that.
Each rejection sits next to the same file, or its twin, being accepted.
Without Lean the tests that need it print `SKIPPED` and pass; with
`Y_REQUIRE_LEAN=1` a missing Lean fails them. Lean runs one job at a time.

- `proved_statements_become_lean_theorems_the_gate_accepts`: six
  statements covering lets, every operation, a negative domain, decimals
  (`0.1` is the rational 1/10), `>`, `>=`, `<`, `<=`, `min`, `max`, one
  division and names Lean reserves (`fun`, `at`, `have`, written `«fun»`).
  The exact theorem text is asserted for `pos`, `defined` for `mixed` and
  `frac`; the gate accepts all six with exactly the three standard axioms.
- `a_long_proof_is_checked_in_parts`: FPBench r4 upper, 2,818 leaves with
  the widest-side rule: at least 5 parts with `.X` cut-outs; the gate
  accepts it.
- `the_gate_catches_each_planted_cheat`: the unmodified file passes with and
  without the text check. Four cheats, each planted in `part0`, each
  rejected twice: by the text check, and with the text check turned off, by
  the next check that sees it: `sorry` (`sorryAx` in `#print axioms`), a
  used `native_decide` (its auxiliary axiom), a new `axiom` (`cheat`), and
  `set_option debug.skipKernelTC true` on a tree that does not check
  (`leanchecker rejected Gen.Proof`: the build accepts it, the replay does
  not). An unused `native_decide` is refused by the text check and passes
  without it (it is not in what the theorem depends on).
- `a_weaker_or_different_statement_is_rejected`: four twins of `pos`, each
  true and proved by Y: `>=` for `>`, a narrower domain, a weaker bound, a
  different expression. Each twin's file passes the gate for its own
  program and is rejected for the original. `mixed` with `defined` cut out
  is rejected.
- `an_unsat_answer_becomes_a_lean_theorem`: cdcl (built from
  `solver/cdcl.ysu` by the compiler under test) refutes php2 to php5; each
  converted file passes the gate, as does php5 in several parts
  (`--part-fields=300`). php3 plus the clause `1 2` is UNSAT too: its file
  passes for its own CNF and is rejected for php3's. A proof with one
  lemma's hints removed converts and is rejected by Lean. The converter
  refuses a RAT step and a proof without the empty clause; the gate refuses
  five malformed DIMACS files before running Lean.
- `the_option_and_the_names_it_refuses`: `--prove-lean=1` refused; no file
  without the option; a variable named `Real` refused with the option and
  accepted without it; no file for a statement that is not proved; the
  option with no prove block refused.
- `the_text_check_refuses_what_y_does_not_write`: fifteen lines Y never
  writes (`abbrev`, `example`, two `set_option`s, `@[simp]`, `#eval`, a
  string, `open Lean in`, `instance`, `local notation`, `import Mathlib`,
  `admit`, `implemented_by`, `debug.skipKernelTC`, an unclosed comment),
  each refused by name, and the wrong import; comments may say anything
  (the file with `sorry`, `#eval` and `axiom` inside comments passes the
  gate).

## Deliberate breaks: 50, 45 caught

`scripts/breaks.py` changes one exact string in one file, runs the tests
that should see it (`cargo test --test lean_bridge -- FILTERS`, or `lake
build` of `proofs/lean` for the proved checkers, whose soundness proofs must
then fail), and writes the original bytes back. W: the writer
(`src/prove/lean.rs`, `src/prove.rs`, `src/main.rs`); G: the gate; C: the
converter; L: the Lean library. W1 to W20, G1 to G11, C1 to C8 and L1 to L5
ran first (21:41:43 to 22:15:03), G12 next, and W21 and G13 to G16, which
break the code changed by the fix described below, on the final code
(`raw/breaks/`, one log per break; Steam running throughout, Sober (Roblox)
from the second run). **50 breaks, 45 caught.** Each L break stopped a
soundness proof: `linarith failed` (L1), `Type mismatch` (L2), `Application
type mismatch` (L3, L5), `unsolved goals` (L4).

| break | what it does | result | tests that failed |
|---|---|---|---|
| W1 | a dyadic's sign flipped | CAUGHT | a_long_proof, proved_statements |
| W2 | a dyadic's exponent not adjusted for the zeros shifted out | CAUGHT | a_long_proof, proved_statements |
| W3 | prog's relation >= where the statement says > | CAUGHT | proved_statements |
| W4 | square(x) stated as x * x | CAUGHT | proved_statements |
| W5 | the square root's condition left out of `defined` | CAUGHT | proved_statements |
| W6 | the parts left to others in preorder, not last first | CAUGHT | a_long_proof |
| W7 | a part's box with the domain's high end for its low end | CAUGHT | a_long_proof |
| W8 | the upper half's box the lower half's | CAUGHT | a_long_proof |
| W9 | a square root's bound written high end first | CAUGHT | proved_statements |
| W10 | prog's + written as - | CAUGHT | proved_statements |
| W11 | a negative high end of the domain without parentheses | CAUGHT | proved_statements |
| W12 | a variable named Real no longer refused | CAUGHT | the_option |
| W13 | `defined` written only for two conditions or more | CAUGHT | proved_statements, a_long_proof |
| W14 | a Lean keyword as a name not written «name» | CAUGHT | proved_statements |
| W15 | the tree never cut into parts | CAUGHT | a_long_proof |
| W16 | --prove-lean writes nothing | CAUGHT | a_long_proof, proved_statements, the_option |
| W17 | --prove-lean=VALUE not refused as taking no value | CAUGHT | the_option |
| W18 | the report does not name the Lean file | CAUGHT | proved_statements |
| W19 | unary minus dropped from the statement | CAUGHT | proved_statements |
| W20 | `defined`'s conditions in another order | CAUGHT | proved_statements |
| G1 | sorryAx allowed | CAUGHT | the_gate_catches |
| G2 | leanchecker not run | CAUGHT | the_gate_catches |
| G3 | leanchecker run on the checks only, not the proof | CAUGHT | the_gate_catches |
| G4 | the text check lets sorry through | CAUGHT | the_gate_catches |
| G5 | `defined` not required | CAUGHT | a_weaker |
| G6 | the gate states >= as > | CAUGHT | a_weaker, proved_statements |
| G7 | the proof's statement not compared | CAUGHT | a_weaker, proved_statements, the_gate_catches |
| G8 | the CNF the proof states not compared with the file's | MISSED | — |
| G9 | the text check lets any command through | CAUGHT | the_text_check |
| G10 | the text check lets # commands through | CAUGHT | the_text_check |
| G11 | the axioms line misread | CAUGHT | a_weaker, proved_statements, the_gate_catches, the_text_check |
| C1 | a RAT step not refused | CAUGHT | an_unsat |
| C2 | a clause last used at a part's first step not passed to it | CAUGHT | an_unsat |
| C3 | deletions ignored when passing clauses between parts | MISSED | — |
| C4 | a literal's code with the sign flipped | CAUGHT | an_unsat |
| C5 | -v written as -(v + 1) | CAUGHT | an_unsat |
| C6 | never split into parts | CAUGHT | an_unsat |
| C7 | the last part need not prove the empty clause | CAUGHT | an_unsat |
| C8 | reading goes on past the empty clause | CAUGHT | an_unsat |
| L1 | > decided from the high end | CAUGHT | lake build failed |
| L2 | a product's low end from three of the four products | CAUGHT | lake build failed |
| L3 | every lemma accepted | CAUGHT | lake build failed |
| L4 | a clause passed to the next part need not be in the database | CAUGHT | lake build failed |
| L5 | a part's end not checked | CAUGHT | lake build failed |
| G12 | the CNF comparison removed: same_cnf and its use | CAUGHT | an_unsat |
| W21 | numbers written without `: ℝ` | CAUGHT | proved_statements |
| G13 | the gate's numbers without `: ℝ` | CAUGHT | a_weaker |
| G14 | the gate's lets without `: ℝ` | MISSED | — |
| G15 | the gate's exponents without `: ℕ` | MISSED | — |
| G16 | autoImplicit left on in the gate's statement | MISSED | — |

The five the tests miss:

- **G8** removes the use of `same_cnf` from the CNF check, but `same_cnf`
  itself (`YUnsat.cnf = YGate.cnf` by `decide +kernel`) is still built, and
  it fails for a different CNF. The comparison still happens, so no verdict
  changes. G12 removes both and is caught.
- **C3** passes a clause on to the parts up to its last use, ignoring where
  it is deleted. In a proof that never uses a clause after deleting it, the
  last use always comes first, so the file is the same. In a proof that
  does, Lean rejects it either way: the later part cannot find the clause,
  or (with C3) the part that deletes it fails its end check (`allIn`).
- **G14** writes the gate's lets without `: ℝ`. Every number is already
  typed `(c : ℝ)` (G13 catches that one), so every let's value is a real
  anyway. The annotation is a second guard.
- **G15** writes exponents without `: ℕ`. Lean reads a numeral exponent as a
  natural number by default (`Monoid.npow`), which is the same term.
- **G16** leaves `autoImplicit` on in the gate's own statement file.
  `autoImplicit` only acts on a declaration's header, and the gate's
  statement is in the body of `def stmt : Prop := ...`, where an unknown
  name is an error either way.

## Every tracked program: the same output as before

`scripts/sweep.sh` compiled the 452 `.ysu` files tracked at 895204c with
895204c's compiler and with this one, four ways each (`--emit-guarantees`,
`--emit-llvm`, `--emit-llvm -g`, `--emit-ptx --no-autotune`), each from a
fresh folder with the pinned profile (`scripts/sweep_one.sh`, as in the
prove-block record), from a copy of the commit so that no certificate was
written into the repository; 2026-12-13 22:43:32 to 22:43:54, Sober and
Steam running (`raw/sweep/`). Neither compiler was given `--prove-lean`.

- The 395 programs without a prove block: guarantees tables 370 the same
  and 25 the same refusal; LLVM modules 304 the same and 91 the same
  refusal, with `-g` the same counts; PTX 216 the same and 179 the same
  refusal. These are the counts of the prove-block record.
- The 57 programs with a prove block (the prove-block record's problems)
  differed only in the prover's measured time, printed in the log
  (`0.128 s` against `0.132 s`). `scripts/sweep_timing.sh` masks the two
  places the time is printed and compares again: per way, 45 the same and
  12 the same refusal (statements not proved within the default limits),
  PTX 57 the same refusal (no kernel). It then compiled each of the 57 once
  more with each compiler in its own folder: 88 certificates each, all 88
  the same byte for byte (`raw/sweep/timing_masked.csv`).

Control (`raw/sweep/control/`): Example 23 with `--prove-lean`. 895204c's
compiler refuses the option (`--prove-lean: write it as
--prove-lean=VALUE`); this one proves the four statements, writes four
`.lean` files (in the record compressed), builds the program (it prints
`proved at compile time`), and the gate accepts all four files.

## Checking time against size, and the limit

`scripts/run_ladder.sh` ran the gate on growing proofs, each gate alone in
its own scope capped at 12 GB with no swap and a one-hour limit, each
ladder stopping at its first failure (2026-12-13 22:45:52 to 2026-12-14
00:48:33; Steam running throughout, Sober (Roblox) running until some time
between 23:18 and 23:50: each row says which). The interval statements are the prove-block
record's problems, compiled with `--prove-lean` (`--prove-boxes=20000000`).
The SAT problems are pigeonhole formulas (php*n*: n + 1 pigeons in n holes,
`scripts/php.py`) and random 3-SAT formulas (`r3_N_M_SEED`: M clauses over
N variables, `scripts/rand3.py`), each refuted by cdcl (built from
`solver/cdcl.ysu` by this compiler) and converted with the default part
size. "gate s" is the whole gate; "build s" is `lake build` (elaboration
and the kernel's check); "replay s" is `leanchecker`'s second check of
both modules. Peak RSS is the largest process's (Lean's) and includes
Mathlib's memory-mapped `.olean` files, which the cap can push out of
memory, so it can pass 12 GiB; the kills are in `raw/ladder/oom_journal.txt`
("The kernel OOM killer killed some processes", Lean exit code 137).

**Interval certificates** (`raw/ladder/interval/`):

| problem | statement, split | leaves | certificate bytes | Lean bytes | parts | gate s | build s | replay s | peak RSS GiB | result |
|---|---|---|---|---|---|---|---|---|---|---|
| schwefel | schwefel, best | 1 | 434 | 2234 | 1 | 9.15 | 4.5 | 4.2 | 2.10 | OK |
| rosa_sine | lower, best | 23 | 1887 | 3596 | 1 | 9.16 | 4.4 | 4.2 | 2.10 | OK |
| fptaylor_extra_nonlin2 | lower, widest | 157 | 10809 | 9152 | 1 | 9.36 | 4.5 | 4.3 | 2.10 | OK |
| rosa_jetengine | lower, best | 245 | 14001 | 10374 | 1 | 12.92 | 6.3 | 6.1 | 2.54 | OK |
| rosa_turbine2 | upper, widest | 677 | 46598 | 31079 | 3 | 11.38 | 5.5 | 5.4 | 2.20 | OK |
| magnetism | magnetism, best | 1428 | 77325 | 48200 | 6 | 21.20 | 10.6 | 10.1 | 2.46 | OK |
| fptaylor_tests_test05_nonlin1_r4 | upper, widest | 2818 | 185084 | 122573 | 10 | 17.57 | 8.7 | 8.3 | 2.34 | OK |
| fptaylor_tests_test04_dqmom9 | upper, best | 5432 | 389046 | 240266 | 18 | 59.59 | 30.5 | 28.4 | 2.94 | OK |
| heart | heart, best | 5783 | 364053 | 241208 | 20 | 77.29 | 39.9 | 36.8 | 2.98 | OK |
| flyspeck_4717061266 | delta, best | 26590 | 1826813 | 1154784 | 81 | 268.79 | 140.1 | 127.7 | 4.18 | OK |
| motzkin_margin | motzkin, best | 80024 | 4436312 | 2368256 | 247 | 468.76 | 245.8 | 221.5 | 6.75 | OK |
| daisy_matrixdeterminant | upper, best | 84688 | 2800081 | 2419352 | 241 | 541.38 | 283.4 | 256.4 | 7.05 | OK |
| fptaylor_extra_nonlin2 | upper, best | 127244 | 8429637 | 5472295 | 441 | 434.91 | 230.0 | 202.3 | 9.16 | OK |
| caprasse | caprasse, best | 169512 | 8659180 | 5382877 | 507 | 1898.11 | 1005.0 | 890.4 | 12.04 | OK |
| fptaylor_real2float_kepler1 | upper, best | 172374 | 11957658 | 7409381 | 529 | 1299.12 | 682.1 | 612.3 | 12.11 | OK |
| daisy_matrixdeterminant | upper, widest | 303216 | 10080361 | 8709656 | 985 | 93.33 |  |  | 13.64 | killed at the 12 GB cap |

**LRAT proofs** (`raw/ladder/lrat/`):

| problem | LRAT lemmas | LRAT bytes | Lean bytes | parts | gate s | build s | replay s | peak RSS GiB | result |
|---|---|---|---|---|---|---|---|---|---|
| php2 | 11 | 235 | 1384 | 1 | 12.01 | 8.2 | 3.3 | 0.86 | OK |
| php3 | 49 | 1390 | 3532 | 1 | 6.69 | 2.9 | 3.4 | 0.86 | OK |
| php4 | 60 | 1968 | 5048 | 1 | 6.84 | 2.9 | 3.4 | 0.86 | OK |
| php5 | 189 | 10033 | 17257 | 1 | 8.29 | 3.8 | 4.0 | 0.86 | OK |
| php6 | 805 | 58231 | 102333 | 2 | 16.51 | 8.3 | 7.7 | 1.19 | OK |
| php7 | 2458 | 235973 | 609936 | 8 | 53.76 | 27.5 | 25.6 | 1.76 | OK |
| php8 | 7827 | 906882 | 4057401 | 27 | 238.71 | 123.7 | 113.1 | 3.36 | OK |
| r3_200_900_1 | 17252 | 2503321 | 7478845 | 61 | 676.10 | 353.3 | 319.7 | 6.35 | OK |
| r3_225_1013_1 | 22761 | 3390364 | 10583930 | 81 | 946.10 | 508.5 | 433.5 | 7.88 | OK |
| r3_240_1080_1 | 47920 | 8153135 | 34623285 | 189 | 156.99 |  |  | 12.08 | killed at the 12 GB cap |

What the numbers say:

- **A floor of about 9 s and 2.1 GiB** for a small interval proof and 7 s
  and 0.86 GiB for a small LRAT proof: Lean loading the library and Mathlib
  (the interval checker imports Mathlib's reals), twice (build and replay).
- **Time grows about linearly with size.** LRAT: 263 to 279 s per MB of
  LRAT proof from php8 to r3_225. Intervals: 79 to 233 s per MB of Lean
  file when memory was not short, depending on the expression (nonlin2,
  two variables, is the cheapest per byte; the 9-variable determinant the
  dearest). The replay takes about as long as the build: every proof is
  checked twice.
- **Memory grows with size too**, above the floor about 1.3 to 2.1 GiB per
  MB of interval Lean file and about 2 GiB per MB of LRAT proof. Caprasse (5.4 MB) took 1,898
  s where nonlin2 (5.5 MB) took 435 s: it ran at the cap. A likely cause,
  not measured: Lean re-reading the `.olean` files the cap pushed out.
- **The limit at 12 GB.** Interval: 172,374 leaves (a 7.4 MB Lean file, a
  12 MB certificate) passed in 1,299 s; 303,216 leaves (8.7 MB) were killed
  at the cap. LRAT: a 3.4 MB proof (22,761 lemmas, a 10.6 MB Lean file)
  passed in 946 s; an 8.2 MB proof (47,920 lemmas, 34.6 MB of Lean) was
  killed. php9 (8.2 MB), cad_P1 (9.9 MB) and cad_P3 (12.4 MB) were next in
  line and not run, since the ladder stops at its first failure. So, on
  this machine with 12 GB: interval certificates up to about 170,000
  leaves (about 7 MB of Lean) and LRAT proofs up to about 3.4 MB, each
  check taking up to about half an hour. Bigger proofs need more memory or
  a smaller representation.
- **Speed against Y.** Flyspeck 4717061266 (the same 26,590-leaf
  certificate): Y's prover takes 0.060 s and `tools/ycert_check.py` 2.4 s
  (both from the prove-block record), the gate 269 s, about 110 times the
  Python checker. Per unit, below the memory cap: 3.4 (nonlin2) to 10.1
  (Flyspeck) ms per leaf, and 30 (php8) to 42 (r3_225) ms per LRAT lemma;
  cdcl solves php8 in 0.08 s. The causes: the checker is interpreted by
  Lean's kernel (the price of not using `native_decide`), every proof is
  checked twice, and one Lean process checks a file on one core.

## Not done, and open

- **The size limit** (measured above): at 12 GB, interval certificates up to about
  170,000 leaves (a 7.4 MB Lean file) and LRAT proofs up to about 3.4 MB
  (22,761 lemmas) were checked, in up to about half an hour each; 303,216
  leaves and an 8.2 MB LRAT proof were killed at the cap. php9 and the two
  `cad` formulas of the QF_BV record are past the LRAT limit.
- **An UNSAT theorem is about the CNF**, not the QF_BV problem it came
  from: `solver/bvblast.ysu` is not proved.
- **RUP only.** A RAT step is refused by the converter; cdcl writes none,
  other solvers' LRAT proofs may have them.
- **What the gate trusts**: its own reading of the program (the parser of
  `tools/ycert_check.py`) and of the DIMACS file, Python, Lean's kernel,
  `leanchecker`, and Mathlib's definitions of the reals. The statement it
  prints is the one Lean checked.
- **`#print axioms` sees only what a theorem uses.** A `native_decide` on a
  fact the theorem does not use is caught by the text check alone (tested).
- **Only proved statements** become Lean theorems. "False" and "not proved"
  results of a prove block have no Lean counterpart.
- **No `exp`, `log`, `sin`**: prove blocks refuse them (manual 20.9);
  LeanCert covers them, with `native_decide`.
- **Lean is a separate step.** `--prove-lean` writes the file and does not
  run Lean; the gate does. Setting up Lean takes about 10 GB (Mathlib's
  prebuilt files and the toolchain); the tests that run Lean print SKIPPED
  without it unless `Y_REQUIRE_LEAN=1`.
- **Part sizes** (500 tokens, 10,000 LRAT numbers) were picked from a few
  sizes measured during the work ("Decisions made while building it"), not
  swept.
- **One core.** The parts of a proof are theorems in one file, checked by
  one Lean process. Writing them as separate files, so that Lean can check
  them in parallel, might cut the time on big proofs severalfold; it has
  not been tried. Dropping the `leanchecker` replay would halve the time and
  lose the check that catches a skipped kernel check.

## Suites

**Not run in full before the commit.** The user had to turn the machine off
and asked for the push first. `scripts/suites.sh` (with `Y_REQUIRE_LEAN=1`)
started at 01:02:37 on this tree, the record folder marked by `git add -N`,
the GPU visible, Steam running, Sober not. It was stopped by hand at 01:05:20,
during `cargo test`: 21 test files had finished, 349 tests passed, 0 failed,
16 ignored (`raw/suites/`). The zk, y-gpu and both Python suites did not run.
`tests/lean_bridge.rs` passed 7 of 7 on the final code before that
(`raw/tests/`). The full suites run first thing in the next session; any
failure gets fixed in a new commit.

**Run in full afterwards, on the pushed commit 1dc7ca5:** `scripts/suites.sh`
(with `Y_REQUIRE_LEAN=1`) on 2026-12-14 from 16:20:14 to 17:24:02, the GPU
visible, neither Sober nor Steam running (`raw/suites_full/`). Every suite
passed: `cargo test` 1563 passed, 0 failed, 27 ignored; `--features zk` 1821
passed, 0 failed, 51 ignored; `-p y-gpu` 8 passed, 0 failed, 1 ignored;
`python/tests` 268 OK; `python/y_lang/tests` 199 OK. The ignored tests are
those of the earlier records. No fix was needed.

## Files

- `README.md`: this file. `SHA256`: a hash of every other file here.
- `scripts/`: `breaks.py` (the 50 breaks), `sweep.sh`, `sweep_one.sh`,
  `sweep_timing.sh` and `profile` (the comparison with 895204c),
  `run_ladder.sh`, `ladder.py`, `timed.py`, `php.py`, `rand3.py` and
  `ladder_table.py` (the size ladder), `suites.sh` (the suites).
- `raw/tests/`: `cargo test --test lean_bridge` with `Y_REQUIRE_LEAN=1`,
  before the fix of "numbers read as natural numbers" (7 passed, 239 s) and
  on the final code (7 passed, 260 s), with dates and game status.
- `raw/breaks/`: `summary.tsv` and one log per break; `rebuild.log`.
- `raw/suites/`: `when` (start, each step, the stop, game status) and
  `results.txt` (each test file run and its result line).
- `raw/suites_full/`: the full run afterwards: `when`, and per suite the
  test files run and their result lines (`root`, `zk`, `ygpu`) or the
  summary (`py1`, `py2`).
- `raw/sweep/`: `results.csv`, `counts.txt`, `timing_masked.csv`,
  `per_program/` (exit codes and hashes per way), `programs.txt`,
  `compilers.txt`, `when`; `control/` (Example 23 with `--prove-lean`: both
  compilers' logs, the four `.lean` files compressed, the gate's verdicts).
- `raw/ladder/`: per ladder `results.csv`, `table.md` and every compile,
  solve, convert and gate log; `when`, `run.log`, `oom_journal.txt`.
- `raw/prior_art/`: `T.lean` and `F.lean`, Std's LRAT checker under
  `decide +kernel`, and Lean's output.
- `raw/natgap/`: the program, the hand-written `ℕ` proof, the gate's verdict
  before and after the fix, and the change to the gate's printer.
