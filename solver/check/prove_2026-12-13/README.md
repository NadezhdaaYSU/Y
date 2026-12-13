# `prove` blocks: statements over a box, proved by splitting, 2026-12-13

A `prove` block states that a relation holds at every point of a box:

```ysu
prove pos: forall x in [-1, 2], y in [0, 1] {
    let t = x * y;
    x * x - t + 1 > 0
}
```

The compiler proves it before compiling anything else, by evaluating
`lhs - rhs` with interval arithmetic (`Interval`, manual 20.8) and splitting
the box until every piece is decided. If it is not proved, compiling stops,
naming the piece. A proved statement writes a certificate that a separate
checker, `tools/ycert_check.py`, checks in exact rational arithmetic. Manual
20.9 and Example 23 describe the language side; this record holds the tests,
the deliberate breaks, the sweep, and the runs on problems from the
literature and from FPBench.

Machine: AMD Ryzen 9 9950X (16 cores, 32 threads), 46 GB, RTX 4070 Ti SUPER
(driver 620.73.04), Linux 7.3.6-2-cachyos, Python 3.14.10
(`raw/problems/environment.txt`). Sober (Roblox) and Steam were not running
at the start or end of any timed run (`when` files).

## How it works

- **Syntax.** `prove NAME: forall x in [a, b], y in [c, d] { let t = ...; LHS REL RHS }`
  at the top level of the compiled file. `REL` is `>`, `>=`, `<` or `<=`.
  Expressions: numbers, variables, earlier lets, `+ - * /`, unary `-`,
  `sqrt`, `abs`, `square`, `pow(x, n)` with a whole-number literal `n`,
  `min`, `max`. `prove` and `forall` are words only in that position.
- **Evaluation.** The statement becomes a Y program in single-assignment form:
  an `@unsafe` host function with a loop over the pieces, compiled by the CPU
  JIT, and the same body as a kernel, compiled to PTX by the ordinary
  backends. Each piece's box is read from memory as `interval(lo, hi)` per
  variable; the low and high end of `lhs - rhs` and of every square root are
  written back. The domain ends are rounded outward from the decimals as
  written, as interval literals are, so the root box holds the real domain.
- **Decided, false, open.** A piece is decided when its bound decides the
  relation (`>`: low end above 0; `>=`: at least 0; `<`, `<=` likewise on the
  high end) and no square root's bound has an infinite end. A piece whose
  bound shows the relation fails everywhere (`>`: high end at most 0) proves
  the statement false: every piece has positive width inside the root box, and
  the root box's ends are the F64s next to the domain's ends, so every piece
  meets the domain. Every other piece is split.
- **Splitting.** A side `[l, h]` is split at `l / 2 + h / 2` computed in
  F64 (or the F64 after `l` if that is not strictly inside).
  `--prove-split=best` (the default) evaluates both halves of a split of
  every side and keeps the split whose worse half is closest to deciding, if
  it closes at least a tenth of the gap between the piece's own bound and 0
  (or the piece's bound was NaI); otherwise, the widest side, as a share of
  the root box's side. `--prove-split=widest` always splits the widest side.
  The widest side stays as the second choice because one split alone can
  leave the bound where it was (at the middle of a symmetric function) while
  the next one helps.
- **Rounds and devices.** All open pieces of a round are evaluated in one
  batch. Rounds under 2,048 pieces run on one thread. Larger ones are taken by
  the CPU threads 1,024 pieces at a time. With no `--prove-on=`, the GPU
  starts after the proof has spent 0.5 s evaluating, for rounds of 16,384
  pieces or more; it then takes the first part of each such round, in
  proportion to the speeds measured in the round before, at most 262,144
  pieces per launch. `--prove-on=cpu|gpu|both` choose explicitly.
- **Limits.** Depth 128, 1,000,000 pieces evaluated, 60 s
  (`--prove-depth=`, `--prove-boxes=`, `--prove-seconds=`). The box limit is
  checked before a round: the message says the next round would pass it.
- **The certificate** (`<program>.<name>.ycert`, format `ycert 1`): name,
  variables, each domain as written, the lets and both sides as
  s-expressions, the relation, the number of square roots, the root box, the
  node count, then the split tree in preorder: `S var MpE` for a split (the
  left piece takes the part below the point), `L lo hi [slo shi]...` for a
  leaf (the bound of `lhs - rhs`, then each square root's in post-order),
  then `end`. Numbers are exact: `MpE` is M * 2^E with M odd (`0p0`, `inf`
  and `-inf` aside).
  A leaf's box is not written: it is the one its splits give, so the leaves
  tile the root box and a gap between pieces cannot be written.
- **The checker** shares no code with the compiler. It reads the statement
  from the program with its own tokenizer and parser and requires the
  certificate's copy to be the same; requires the root box to hold the domain
  (decimals as exact rationals); rebuilds the pieces from the splits (each
  point strictly inside its piece); and at each leaf evaluates `lhs - rhs` in
  exact rational interval arithmetic (all four end products, all four end
  quotients, a divisor holding 0 refused) and requires the result inside the
  stated bound and the bound to decide the relation. For a square root with
  argument `[a, b]` it takes the stated `[l, h]` when `a >= 0`, `l <= 0` or
  `l * l <= a`, and `b <= h * h` (both finite), and goes on with `[l, h]`.
- **Refused by name** (`tests/prove.rs` tries 14 statements and the other
  misuses, each next to the accepted form): `==`,
  `!=`, two comparisons, `%`, `lo`/`hi`/`width`/`mid`, `exp`, `log`, `sin` and
  the other C library functions, unknown names, typed lets, an empty domain, a
  variable named twice, two blocks of one name, a block in a module or an
  imported file, an attribute before a block, a `--prove-` option with no
  block, an unknown `--prove-` option. The CPU JIT's source API, the C API and
  any other entry point that runs only the type checker refuse a program with
  a prove block (the type checker names it), so no path drops a statement
  unproved. In a file where some statements are not proved, the proved ones
  are still reported and get their certificates; the compile stops.

## Tests: `tests/prove.rs`, 15 tests, and 3 unit tests in `src/prove.rs`

Run 2026-12-13 17:42:40 to 17:47:13, no game running, the GPU visible
(`raw/tests/`): `tests/prove.rs` 15 passed in 14.67 s, none skipped; the unit
tests (`prove::`) 3 passed; the tests that read the manual, the README and the
sources (`manual_examples`, which compiles Example 23, `source_surface`,
`directives_are_consumed_or_refused`, `emit_cpu_claims_no_simd`,
`attention_certificate`, `proofs_are_checked`, `generated_files_are_ignored`
and five others) all passed.

- `true_statements_are_proved_and_their_certificates_pass`: 11 statements
  (each relation, a decimal domain end, sqrt, ratios, min, max, pow, abs,
  three variables, nested square roots); the checker accepts all 11.
- `false_statements_are_never_proved`: six false statements, each next to a
  true twin that is proved and checked: false on a whole piece (reported
  false), false at one point (`x * x > 0` at 0, `1 / (x * x + 0)`: left
  open, never called false), and `0 * x > 0`, `0 * x < 0` (exactly 0: false)
  next to `0 * x >= 0`, `0 * x <= 0` (proved).
- `one_statement_not_proved_does_not_hide_the_others`.
- `not_proved_names_the_piece_where_it_fails`: the piece holds the failing
  point; a piece called false has every point failing (computed in the test
  from the statement); `[1, 1 + 2^-52]` cannot be split, next to `[1.5, 2]`.
- `each_limit_stops_with_an_undecided_piece`: depth, pieces (exactly 3
  evaluated at `--prove-boxes=3`), time; the same statement within the
  limits is proved.
- `a_square_root_that_overflows_is_never_certified`: `sqrt(x * x)` on
  `[0, 2 * 10^154]` is not proved, naming a piece where `x * x` overflows;
  on `[0, 10^154]` it is proved and checked.
- `the_split_rule_changes_the_pieces_not_the_answer`: the look-ahead takes
  253 pieces where the widest side takes 4,735; both certificates pass; two
  more counts pinned (17 and 253).
- `misuses_are_refused_by_name`: 14 statements, two attributes, duplicates, a
  module, an import, the options; `prove` and `forall` still work as names.
- `entry_points_that_do_not_prove_refuse_prove_blocks`.
- `the_certificate_does_not_depend_on_the_processor`: 2,316,013 pieces
  (the last round alone 567,408: three GPU launches and many CPU chunks;
  read from the limit messages at `--prove-boxes=1800000` and `2200000`) on
  one CPU thread, all threads, the GPU and both: four certificates byte for
  byte the same, each device's share as asked. Without a GPU the GPU runs
  are skipped and say so.
- `tampered_certificates_are_rejected`: 15 tampers, each rejected for its
  own reason (a bound, a dropped leaf, a split outside its piece, square root
  bounds too small, too high or infinite, a leaf with a box written in, the
  expression, a let, the relation, a domain, a gap at either end of the
  domain, the node count, text after `end`), and the untouched certificate
  against a changed program.
- `the_checker_does_not_trust_the_bounds`: forged certificates of false
  statements with bounds that would decide them, including a square root of
  values below 0 and a bound of exactly 0 for `>`; an honest hand-written one
  passes.
- `the_checker_computes_each_operation_exactly`: 18 operations on
  `x in [-1, 2], y in [2, 4]`, each with its exact range worked out by hand:
  the exact bound passes, the bound moved inward by 2^-40 at either end
  fails; a square root's bounds at and past `sqrt(2)` and `sqrt(4)`; a
  divisor holding 0 and one with an end at 0. Y proves each statement too
  and its certificate passes.
- `the_root_box_holds_the_decimal_domain`: a proof over 0.1's nearest F64
  (above 0.1) does not pass for a domain starting at 0.1; Y's own proof does.
- `the_guarantees_table_lists_proved_statements`.

## Deliberate breaks: 50, 47 caught

`scripts/breaks.py`: each break replaces one piece of text, rebuilds, runs
`tests/prove.rs` (and for `src/prove.rs` its unit tests), and writes the text
back; a time limit of 900 s per run. Run 1 (16:20:03 to 16:44:27,
`raw/breaks/run1/`): 44 of 50 caught. Three missed breaks were gaps in the
tests, closed and run again (`run2/`, `run3/`):

- C14 (the checker's `abs` of an interval holding 0 keeps the high end):
  every test interval had `hi >= -lo`. `abs(x - 1)` on `[-1, 2]` added.
- C15 (a divisor with an end at 0 accepted): only a divisor holding 0
  inside was tested. `y / (x + 1)` added.
- P10 (a split scored by its better half): it chose the same splits on the
  tested statements. Two statements where it does not were found
  (`raw/explore/notes.md`, section 6) and their piece counts pinned.

Three change nothing a test can see, as expected:

- P6 (no fallback when `l / 2 + h / 2` is not strictly inside): the
  fallback seems never to be used. `scripts/split_middle_search.py`
  computes the middle as the prover does for 8,772,708 pairs with an F64
  strictly between their ends (every pair of multiples of 2^-1074 from
  -1500 to 1500 units, every pair among the 13 F64s around each power of two
  and its negative, around 0 and the largest F64, and 4,000,000 random
  pairs) and finds none whose middle is not strictly inside
  (`raw/explore/split_middle_search.txt`, 17:40:43 to 17:40:46). This is a
  search, not a proof, so the fallback is kept; without it such a piece
  would be reported as one that cannot be split, never as proved.
- P19 (the GPU's share of a round under `--prove-on=both` set to all of
  it): only the division of work changes. The CPU still takes every round
  under 16,384 pieces and the remainder below a whole chunk of 1,024, so the
  test's check that both did some work still holds; the certificate is the
  same, and no test measures how a round is shared.
- P26, the control (`lo(...) + 0.0` for the low end, the same value for every
  end that is not -0, and -0 is written `0p0` either way).

The tests that failed for each break (run 1 unless named):

| id | break | tests failed (unit tests failed) |
|---|---|---|
| P1 | `>` decided by a low end of 0 | 6 |
| P2 | `<=` not decided by a high end of 0 | 2 |
| P3 | `>=` refuted by a high end of 0 | 2 |
| P4 | `<` not refuted by a low end of 0 | 1 |
| P5 | a split point may be an end of the piece | 1 (1) |
| P6 | no fallback when the rounded middle is not strictly inside | none: missed, see above |
| P7 | the look-ahead tries only the widest side | 1 (1) |
| P8 | `widest` picks the narrowest side | 3 (1) |
| P9 | the look-ahead never gains, so always the widest side | 1 |
| P10 | a split scored by its better half | 1, run3 |
| P11 | a square root's bounds taken from its argument | 4 |
| P12 | a decimal domain end taken as its nearest F64 | 2 |
| P13 | dyadic drops the exponent shift | 10 (1) |
| P14 | the certificate writes the right piece first | 5 |
| P15 | a leaf with an infinite square root bound is certified | 1 |
| P16 | the GPU kernel's piece index | 1 |
| P17 | the GPU's output chunks sized like its input | 1 |
| P18 | the CPU's output chunks sized like its input | 2 |
| P19 | the GPU takes every piece of a shared round | none: missed, see above |
| P20 | the prove blocks stay in the program | 14 |
| P21 | two blocks of one name accepted | 1 |
| P22 | the depth limit one deeper | 1 |
| P23 | the box limit checked after the round | 1 |
| P24 | no time limit | 1 |
| P25 | no piece is shown false | 3 |
| P26 | control: adding +0.0 to the low end (the same value for any non-NaN end but -0) | none: missed, see above |
| P27 | the certificate leaves out the square root bounds | 5 |
| P28 | a piece left open at depth 3 is taken as a leaf | 7 |
| M1 | a prove option on a program with no prove block accepted | 1 |
| M2 | proved statements left out of --emit-guarantees | 1 |
| M3 | proved statements not reported when another fails | 1 |
| R1 | `a - b + c` read as `a - (b + c)` | 6 |
| R2 | `>=` read as `>` | 3 |
| R3 | a function attribute before a prove block not named | 1 |
| T1 | the type checker accepts a prove block | 1 |
| C1 | checker: a square root of values below 0 accepted | 1 |
| C2 | checker: a square root's low end not checked | 2 |
| C3 | checker: a square root's high end not checked | 2 |
| C4 | checker: `>` decided by a low end of 0 | 1 |
| C5 | checker: the leaf's bound not checked | 3 |
| C6 | checker: a leaf line with extra words accepted | 1 |
| C7 | checker: the root box not checked | 2 |
| C8 | checker: the statement not compared with the program's | 1 |
| C9 | checker: the node count not checked | 1 |
| C10 | checker: a split point outside its piece accepted | 1 |
| C11 | checker: a product without its cross terms | 1 |
| C12 | checker: a quotient from two of its four end quotients | 1 |
| C13 | checker: odd and even powers swapped | 1 |
| C14 | checker: abs of an interval holding 0 keeps the high end | 1, run2 |
| C15 | checker: a divisor with an end at 0 accepted | 1, run2 |

`raw/breaks/run*/results.json` has every break with the tests that failed.

## Every tracked program: the same output as before

`scripts/sweep_one.sh` compiled the 395 tracked `.ysu` files with
38575c2's compiler and with this one, four ways (`--emit-guarantees`,
`--emit-llvm`, `--emit-llvm -g`, `--emit-ptx --no-autotune`), each from a
fresh folder with the pinned profile, 17:32:24 to 17:32:42
(`raw/sweep/`). No tracked program has a prove block.

- Guarantees tables: 370 the same, 25 the same refusal.
- LLVM modules: 304 the same, 91 the same refusal; with `-g` the same counts.
- PTX: 216 the same, 179 the same refusal.

Control (`raw/sweep/control/`): Example 23 is refused by 38575c2's compiler
("Unexpected top-level item", line 3) and proved and compiled by this one.

## Problems from the literature and from FPBench

Every statement with both split rules, the compiler choosing the devices,
`--prove-boxes=20000000`, `--prove-seconds=600`, default depth, each certificate then
checked (`scripts/final_runs.sh`; raw rows in `raw/problems/results.csv`;
16:50:46 to 17:30:11). The prover's time is its own, from the first
evaluation to the last piece; "check" is the Python checker's wall time.

**Literature** (`problems/literature/`). heart, schwefel, caprasse and
magnetism are Muñoz and Narkawicz's, as stated by Solovyev and Hales (NFM
2013, arXiv 1301.1702, Table 1), and Flyspeck 4717061266 as stated in their
section 5.3; the domains and bounds are theirs. The six-hump camel and
Goldstein-Price functions are Dixon and Szegő's (1978), the Motzkin
polynomial Motzkin's (1967), Rump's expression Rump's (1988); the bounds of
these are ours, each a little below or above the known least value. Pieces / prover time / check time:

| problem | best | widest |
|---|---|---|
| Flyspeck 4717061266 (6 vars) | 319,069 / 0.060 s / 2.4 s | 57,543 / 0.055 s / 2.5 s |
| heart (8 vars) | 92,513 / 0.073 s / 0.7 s | 6,636,397 / 0.424 s / 357.5 s |
| schwefel (3 vars) | 1 / 0.032 s / 0.0 s | 1 / 0.032 s / 0.0 s |
| caprasse (4 vars) | 1,356,089 / 0.100 s / 14.2 s | 399,423 / 0.084 s / 16.6 s |
| magnetism (7 vars) | 19,979 / 0.046 s / 0.1 s | not proved: 19,987,329 pieces, box limit |
| six-hump camel > -1.0317 | 1,557,925 / 0.076 s / 19.7 s | 1,989,451 / 0.105 s / 51.2 s |
| six-hump camel > -1.0316 (false) | **false**, after 9,676,029 pieces | **false**, after 10,539,683 pieces |
| Goldstein-Price > 2.999 | not proved: box limit (18,280,745) | not proved: box limit (17,018,475) |
| Goldstein-Price > 3.001 (false) | not proved: box limit (16,437,389) | not proved: box limit (18,480,215) |
| Motzkin > -0.01 | 320,093 / 0.045 s / 3.0 s | 161,895 / 0.045 s / 3.0 s |
| Motzkin >= 0 | not proved: box limit (19,951,885) | not proved: box limit (19,973,647) |
| Rump's expression < 0 at one point | not proved: cannot be split | not proved: cannot be split |

Solovyev and Hales report, for a formal proof in HOL Light on an Intel Core
i5 2.67 GHz in VirtualBox (their Tables 1 and 2), total times of 27.1 s
(Flyspeck 4717061266), 17.30 s (heart), 26.33 s (schwefel), 8.06 s
(caprasse) and 7.01 s (magnetism). Those are formal proofs checked by HOL
Light; ours is a certificate checked by a Python program, on another machine
13 years later. The numbers are not a comparison of methods and no speedup
is claimed.

What failed, and why:

- *Goldstein-Price > 2.999* (least value 3 at (0, -1)): with `best`, the
  first undecided piece left at the limit is about 4 * 10^-6 wide next to
  (0, -1), and its bound of `lhs - rhs` is [-1.1 * 10^-6, 0.0062]: wider
  than the gap of 0.001, so it is still not decided. Its false twin
  (`> 3.001`) is not shown false within the limit either: near the least
  value the bound never lies wholly below 0.
- *Motzkin >= 0*: the polynomial is 0 at (+-1, +-1). Pieces around those
  points never get a low end >= 0; with a margin of 0.01 it is proved.
- *Rump's expression*: a single point (77617, 33096), true value about
  -0.827. Its largest terms are about 10^36, where F64s are about 10^20
  apart; the bound is [-5.9 * 10^21, 4.7 * 10^21], which does not decide
  `< 0`, and a point cannot be split. It needs more precision than F64.
- *Six-hump camel > -1.0316* is false (least value -1.0316284534898774) and
  is reported false, with a piece near a minimum where the whole bound is
  below -1.0316.

**FPBench** (`problems/fpbench/`; sources and the conversion in
`sources.txt`, `benchmarks.csv`, `scripts/fpbench_to_y.py`). Of 90
benchmarks in seven files, 44 have a box precondition and use only the
operations above. Of the others, 20 use `exp` (6), `sin` (4), `if` (3),
`atan` (2), `while` (2), `cos`, `log` or a cast (1 each); 7 have no
precondition or a variable without a range; 19 have a precondition that is
not a box, 13 of them the triangle benchmarks' `a + b > c + e`. Each
of the 44 gives two statements, `f < U` and `f > L`, with U and L the
greatest and least values at 200,000 seeded random points, the corners and
the centre, moved out by 1% of the range and rounded outward to 6
significant digits: probably true, not known to be.

| | best | widest |
|---|---|---|
| proved | 86 of 88 | 86 of 88 |
| not proved (box limit) | `fptaylor_extra_delta` and `kepler2` `lower` | `test04_dqmom9` `upper` and `lower` |
| decided on the first piece | 28 | 28 |
| most pieces | 17,321,221 | 14,118,061 |
| prover time, all proved | 3.25 s | 3.90 s |
| check time, all proved | 296.5 s | 1,576.3 s |
| largest certificate | 99,687,109 bytes | 481,864,709 bytes |

Every one of the 88 is proved by at least one rule; every certificate of
both runs, 185 in all, passed the checker (SHA-256 of each in
`raw/problems/certificates.sha256`; the 149 of at most 200,000 bytes are in
`raw/problems/certificates/`, compressed). Neither rule is better: `best`
proves magnetism in 19,979 pieces where `widest` passes 20,000,000, and
`widest` proves the two `lower`s that `best` does not.

## Devices

`scripts/devices.py`, five rounds, the 20 runs of each round in a shuffled
order, 17:30:11 to 17:31:48 (`raw/devices/devices.csv`). Prover time, least
and median of five:

| proof | pieces | CPU 1 thread | CPU 32 threads | GPU | both | default |
|---|---|---|---|---|---|---|
| heart, widest | 6,636,397 | 0.623 / 0.628 s | 0.402 / 0.404 s | 0.611 / 0.696 s | 0.521 / 0.564 s | 0.401 / 0.406 s |
| fptaylor_extra_delta lower, widest | 13,861,001 | 0.956 / 0.964 s | 0.606 / 0.609 s | 0.686 / 0.827 s | 0.673 / 0.677 s | 0.611 / 0.613 s |
| caprasse, best | 1,356,089 | 0.103 / 0.105 s | 0.091 / 0.092 s | 0.192 / 0.205 s | 0.230 / 0.292 s | 0.092 / 0.093 s |
| camel6, best | 1,557,925 | 0.085 / 0.087 s | 0.069 / 0.070 s | 0.183 / 0.234 s | 0.172 / 0.238 s | 0.070 / 0.072 s |

Each proof gave one certificate, byte for byte, in all 25 of its runs. On
these problems the GPU does not pay: in a build with timers added
(`raw/explore/notes.md`, section 3, before the last speed change), the
evaluation of `heart`'s pieces took 0.345 s on the GPU, copies included, and
0.045 s on 32 CPU threads. With no `--prove-on=` the GPU never started (no
proof spent 0.5 s evaluating). 32 threads are only 1.1 to 1.6 times faster
than one, because most of the time is the prover's own bookkeeping on one
thread: in the same build, of `heart`'s 0.677 s on 32 threads, the rest
(building the halves, choosing splits, deciding pieces) took 0.520 s.

## Changes made during the work

`raw/explore/notes.md` has the measurements behind each:

- In a file where one statement failed, the proved ones were not reported
  (found by the first run). Now they are.
- Certificates were written with one `String` per number: heart's took 6.9 s
  of a 7.0 s compile. Now one line buffer: 3.2 s, the same bytes.
- Leaf lines repeated the leaf's box: heart's certificate was 1.35 GB. Now
  only the bounds (208 MB): the box follows from the splits.
- Candidate splits were one small vector per open piece. Now one flat vector
  per round: 1.6 to 1.8 times faster on the two largest proofs, the same
  certificates.

## Not done, and open

- Only polynomial and rational expressions with `sqrt`, `abs`, `min`, `max`:
  no `exp`, `log` or trigonometric functions, because the C library does not
  round them correctly (Stage 1); no preconditions other than a box.
- Plain interval evaluation, no Taylor models, no derivatives (monotonicity),
  no Bernstein bounds. These decide many pieces earlier; their absence is
  why Goldstein-Price and Motzkin are not proved.
- F64 ends only: Rump's expression needs more precision.
- The GPU does not help on these problems. The bookkeeping between rounds
  runs on one thread.
- The Python checker is slow on large certificates (632 s for 6.9 million
  leaves).
- The time limit depends on the machine, so a statement proved here near
  `--prove-seconds=` may not be proved on a slower one.

## Suites

`scripts/suites.sh`, on this tree with the record folder marked by
`git add -N`, the GPU visible, 2026-12-13 17:47:53 to 18:45:24
(`raw/suites/`). Sober and Steam were not running at any step. Also running:
from about 17:55, my own preparation for the next stage (one Lean process at
a time, up to 16 GB, and runs of `solver/cdcl.ysu`), which loaded the
machine during the cargo and zk suites.

| suite | passed | failed | ignored |
|---|---|---|---|
| `cargo test` | 1555 | 1 | 27 |
| `cargo test --features zk` | 1814 | 0 | 51 |
| `cargo test -p y-gpu` | 8 | 0 | 1 |
| `python/tests` | 268 OK | | |
| `python/y_lang/tests` | 199 OK | | |

The ignored tests are those ignored before. The failure is
`exact_gemm_thread_sanitizer` `the_sanitizer_reports_a_race_when_there_is_one`:
ThreadSanitizer did not report the test's deliberate race (eight threads
writing one global after a barrier). It passed in the zk suite of the same
run, then 3 of 3 times alone (18:46), and 19 of 20 times with 32 busy loops
running beside it (18:46:52 to 18:47:18): the check misses its race now and
then on a loaded machine. It builds exact-GEMM code, which this change does
not touch (every tracked program's LLVM module is unchanged); it is written
in `docs/known_issues.md` as a flaky test.

## Files

- `problems/literature/`, `problems/fpbench/` (with `sources.txt` and
  `benchmarks.csv`): the statements.
- `scripts/`: `fpbench_to_y.py`, `run_problems.py`, `run_all.sh`,
  `final_runs.sh`, `devices.py`, `breaks.py`, `sweep_one.sh`, `suites.sh`,
  `profile` (the pinned hardware profile). The runs used copies of these in
  a scratch folder with the problems in `lit/` and `fpb_out/`; the copies
  here point at `../problems/`.
- `raw/problems/`: `results.csv`, the compile and check logs of every
  statement, `certificates.sha256`, the small certificates (xz).
- `raw/devices/`, `raw/breaks/run1-3/`, `raw/sweep/`, `raw/explore/`
  (the first run and `notes.md`), `raw/tests/`, `raw/suites/`.
- `SHA256`: the SHA-256 of every other file here.
