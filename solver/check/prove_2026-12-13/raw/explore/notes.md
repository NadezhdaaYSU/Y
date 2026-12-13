# Exploration, 2026-12-13

Measurements taken while the prover was still changing. The record's
numbers come from the final runs (`../problems/`, `../devices/`); these say
why the last changes were made. Same machine (`../problems/environment.txt`).
Sober and Steam were not running at 15:25, 16:10 and 16:50; the runs below
fall between those times and were not checked one by one.

## 1. The first run of every problem (15:25:32 to 16:10:35)

`first_run_results.csv`, with the compiler of `first_run_environment.txt`
(before the three changes below). Four rows say `no result`: in
`fptaylor_extra_delta` and `fptaylor_real2float_kepler2`, with the split rule
`best`, `lower` was not proved, and the compiler then printed only the
failure. `upper` had been proved and its certificate written, but not
reported. Since then every proved statement is reported even when another in
the file is not (`one_statement_not_proved_does_not_hide_the_others`); in the
final run both `upper`s are proved, 17,321,221 and 17,310,205 pieces.

## 2. Writing the certificate

`heart` with `--prove-split=widest` (6,636,397 pieces, 3,318,199 leaves),
`--emit-guarantees`, whole compile, two rounds each:

| writer | round 1 | round 2 | certificate |
|---|---|---|---|
| one `String` per number, joined | 6.857 s | 7.281 s | 1,351,108,267 bytes |
| numbers appended to one line buffer | 3.155 s | 3.415 s | the same bytes (SHA-256 305f566b82fb3aa4...) |

The prover's own time was 0.656 to 0.695 s in all four. Each leaf line then
repeated the leaf's box (8 variables, 16 dyadic numbers); the checker already
rebuilt every box from the splits. Leaf lines now hold only the bounds, so a
gap between pieces cannot be written at all; that certificate is now
`widest_default/heart/heart.heart.ycert` in `../problems/certificates.sha256`.

## 3. Where the prover's time went

A build of the same source with timers added around the round loop's parts
(not committed), `heart`, `--prove-split=widest`, one run each:

| devices | total | evaluating | building the halves | choosing splits | deciding pieces |
|---|---|---|---|---|---|
| CPU, 1 thread | 0.833 s | 0.288 | 0.061 | 0.152 | 0.239 |
| CPU, 32 threads | 0.677 s | 0.045 | 0.071 | 0.155 | 0.294 |
| GPU | 1.072 s | 0.345 | 0.060 | 0.148 | 0.272 |

Evaluating is a small part with 32 threads. The single-threaded rest
dominated. Part of it was one small vector allocated for every undecided piece
(its candidate splits); they are now kept in one flat vector per round.

## 4. Before and after the flat candidate lists

Prover time as printed, three rounds each, `--prove-on=cpu`:

| statement | before, 32 threads | after, 32 threads | before, 1 thread | after, 1 thread |
|---|---|---|---|---|
| heart, widest | 0.653 to 0.661 s | 0.400 to 0.406 s | 0.830 to 0.835 s | 0.630 to 0.633 s |
| fptaylor_extra_delta lower, widest | 1.109 to 1.117 s | 0.607 to 0.613 s | 1.348 to 1.355 s | 0.960 to 0.970 s |
| fptaylor_extra_delta upper, widest | 0.283 to 0.289 s | 0.183 to 0.185 s | 0.321 to 0.324 s | 0.235 to 0.239 s |
| caprasse, best | 0.095 to 0.100 s | 0.091 to 0.093 s | 0.108 to 0.109 s | 0.104 to 0.107 s |

The four certificates were byte for byte the same before and after (`cmp`).

## 5. Devices before the flat lists (one run each)

| statement | CPU 1 thread | CPU 32 threads | GPU | both |
|---|---|---|---|---|
| heart, widest | 0.856 s | 0.658 s | 1.065 s | 0.779 s (CPU 4,830,061, GPU 1,806,336 pieces) |
| fptaylor_extra_delta lower, widest | 1.360 s | 1.107 s | 1.233 s | 1.185 s |
| caprasse, best | 0.109 s | 0.097 s | 0.302 s | 0.273 s |

## 6. Finding a statement for break P10

Pieces evaluated by this compiler and by one with P10 (a split scored by its
better half), `--prove-split=best`:

| statement | this compiler | with P10 |
|---|---|---|
| pos: x * x - x * y + 1 > 0 on [-1, 2] x [0, 1] | 17 | 21 |
| quartic: x^4 - abs(x) + 0.5 > 0 on [-1, 1] | 63 | 63 |
| ratio: x / y + y / x > 1.9 on [1, 2]^2 | 605 | 605 |
| cube: xyz - x - y - z < 0.1 on [0, 1]^3 | 43 | 31 |
| hyp (two square roots) | 13 | 13 |
| q: y^4 - abs(y) + 0.5 + 0 * x > 0 | 253 | 253 |
| x(1 - x) + y^2 (1 - 0.2y) + 0.2 > 0 | 1 | 1 |
| x^4 - abs(x) + 0.5 + 0.1 y^2 > 0 on [-1, 1]^2 | 253 | 301 |

`the_split_rule_changes_the_pieces_not_the_answer` now pins the first and the
last (17 and 253); P10 was then caught (`../breaks/run3/`).

## 7. Square roots that overflow

`sqrt(x * x) + 1 > 0` on `[0, 10^300]` (written out as a decimal; Y has no
exponent literals) with `--prove-boxes=2000`: not proved, "the bound of lhs -
rhs is [1.0, inf], which decides `> 0`, but a square root's bound has an
infinite end, which a certificate cannot hold", on the piece
`[0.0, 1.953125e297]`, after 1,023 pieces. On `[0, 10^150]` it is proved on
one piece. Before this was changed, such a piece stopped the proof at once;
now it is split like an undecided one (`a_square_root_that_overflows_is_never_certified`).
