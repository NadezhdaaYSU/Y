# The discovery engine

From a family of problems to values, a guessed pattern tested on held-out cases, and proofs that Y's own checkers
accept. Two kinds of problem so far:

```sh
# build the programs in Y once (z3 on the PATH: Y proves their loops); a C++ compiler builds pool.cpp
cargo build --release
mkdir -p bin && for p in solver/cdcl solver/lrat_check tools/discover/rado_search tools/discover/shrink; do
    target/release/Y $p.ysu -I solver -o bin/$(basename $p); done

# Rado numbers of a(x1 + ... + xk) + c = b*y, r colours
tools/discover/discover.py 1 1 3 --k 2 7 --cmax 5 --M 6 --out runs/a1b1r3          # [--resume] [--classes I ...]
tools/discover/faults.py runs/a1b1r3                                                # planted faults, all refused

# two-colour van der Waerden numbers w(2; K, t) and their palindromic versions pdw(2; K, t)
tools/discover/vdw.py --k 3 --t 3 11 --palindromic --out runs/pdw3                  # [--resume] [--cnc-from N]
```

Each writes `OUT/summary.md` and `OUT/summary.json`, and exits 0 only when its last step, which reads every proof
again from the files in OUT, passes. A stopped run goes on with the same command and `--resume`.

## Rado numbers (`discover.py`)

R(a, b, k, c, r) is the least N such that every r-colouring of {1..N} has a monochromatic solution of
a(x1 + ... + xk) + c = b·y (infinity if none). For each k:

| step | what | trusted? |
|---|---|---|
| 1 data | exact R(c) for small c by lazy SAT (`rado_search.ysu`) | no |
| 2 infinite | a colouring of Z/m with no monochromatic solution mod m (`rado_search.ysu`) | checked by brute force |
| 3 guess | g = gcd of t = ak - b + c over the finite c, U = g(R - 1)/t one integer | no (a conjecture) |
| 4 upper | Q(g, U): every r-colouring of {0..U} has a monochromatic solution of a(u1 + .. + uk) + g = b·u0, refuted by Y's `cdcl`; the LRAT proof checked by Y's `lrat_check` and by `rup.py`; every clause (chosen by `rado_search.ysu`) checked to be a real solution | proof |
| 5 lower | a colouring of the reals [0, U/g) in cells of width 1/q with no monochromatic real solution (`rado_search.ysu`; where it finds none, `long_pieces` in `rado.py`) | checked exactly |
| 6 per k | 4 and 5: R = 1 + (ak - b + c)·U/g for every c with g \| t (paper lemmas: x = 1 + (t/g)u, and x -> (x - 1)/t) | PROVED for this k |
| 7 across k | the smallest polynomial through U/g of the proved k but the largest, which must predict the largest | a conjecture |
| 8 all k | per class k = M j + I a parametric certificate (`allk.py`: `pool.cpp` builds polynomial elements and identities, `core.py` keeps what a refutation by `cdcl` uses, `mkcert.py` shrinks it with `shrink.ysu`); counted only when `tools/param/check_cert.py`, `tools/param/check_cert_b.py` (written separately), `lrat_check` and `rup.py` all accept it | proof |
| 9 final | every proof of steps 2, 4, 5 and 8 read again from OUT and checked again (`discover.verify`) | |

The three-colour family x1 + ... + xk + c = y (a = b = 1) is the regression: with no formula given, steps 1 to 7 find
U/g = k² + 3k + 3, and step 8 certifies the classes of k mod 6, which with the per-k proofs gives
R = 1 + (k - 1 + c)(k² + 3k + 3) for every k >= 2 and every c with g(k) | k - 1 + c.

### The search is in Y

`rado_search.ysu` finds every value and colouring of steps 1, 2, 4 and 5, on the incremental SAT solver
`solver/incsat.ysu` (clauses added between calls; what it learnt is kept). It adds the numbers of the interval one at a
time to one solver and stops at the first with no colouring, so it never meets an interval longer than the answer. For
each new number it gives the solver the solutions with two different summands (one of them once or twice), asks for a
colouring, looks for solutions inside each colour from the colour's k-fold sums, kept as bit sets from one check to the
next, and adds those until a colouring has none. 0 (or 1, in step 1) has colour 0, and the first number that must differ
from it colour 1.

The cells of step 5 have one width, 1/q, so the search misses a colouring whose cuts have another denominator.
`long_pieces` in `rado.py` then tries colourings in at most 15 pieces, each as long as an exact bound allows, over the
orders of the colours, with fractions and no solver. On the pairs tried it found every colouring the cells found and
the ones they had missed (three colours at (b, k) = (5, 29); two at (14, 35), (15, 10), (15, 35) and (16, 48)), in
under 10 ms each with up to 7 pieces. Not every colouring has this form, so finding none proves nothing.

`shrink.ysu` leaves out members, then solutions, of a refuted set one at a time, each a call under assumptions.

Nothing found this way is believed: steps 4, 5, 8 and 9 prove or check it, and a search that lies proves nothing
(a test). The search in Python with python-sat that this replaced is `rado_pysat.py`: `--search python` runs it,
`--search both` runs both and stops at the first difference. What is still Python: `discover.py` and `rado.py` (the
steps, the guess, the fit, the checks of clauses and colourings), `allk.py`, `core.py`, `mkcert.py`, the second proof
checker `rup.py` and the two certificate checkers. `pool.cpp` is C++.

## Van der Waerden numbers (`vdw.py`)

w(2; K, t) is the least n such that every 2-colouring of {1..n} has a K-term progression in colour 0 or a t-term one in
colour 1. In the palindromic version colour(v) = colour(n + 1 - v), and pdw(2; K, t) = (p, q) (Ahmed, Kullmann and
Snevily 2014): p is the largest number such that every n <= p has such a colouring, q the smallest such that none
n >= q has one. A palindromic colouring of {1..n} gives one of {1..n - 2} (drop 1 and n, shift down), so for each
parity the n with a colouring are an initial segment, and four answers decide (p, q): colourings at p - 1 and q - 1,
none at p + 1 and q + 1.

| step | what | trusted? |
|---|---|---|
| 1 data | the threshold by bisection with Y's `cdcl` | no |
| 2 proofs | each colouring checked against the definition, without the CNF; each refutation an LRAT proof (`cdcl`, or `solver/cnc.py` from `--cnc-from` variables on) checked by `lrat_check` (and `rup.py` when small), its CNF rebuilt by a second encoder that must give the same clauses | proof (the encoder is checked) |
| 3 pattern | the simplest quasi-polynomial in t (degree <= 2, period <= 4) through all t but the `--hold` largest, which it must predict; if none fits, a power law fitted on the same t, with its errors on the held-out t | a conjecture, or a measurement |
| 4 final | everything read again from OUT | |

For pdw(2; 3, t) the values are compared with the published table (t <= 27). On t = 3..11 they agree (and on t = 3..21 in the recorded run); w(2; 3, t) is compared with the exact values of Ahmed, Kullmann and Snevily (arXiv:1102.5433), t <= 19 (equal on t = 3..14 in the recorded run); no quasi-polynomial
fits, so the engine reports a power law, as a measurement. For pdw(2; 2, t) it finds (p, q) = (t - 1, 2t - 2) for even t
and (t, 2t) for odd t on t = 2..7, and t = 8, 9 held out agree: a conjecture the engine does not prove for all t.

## Tests

`cargo test --release --test discover`: the three-colour regression on k = 2..7 with the classes 0 and 3 mod 6, the
planted faults, resume (and a tampered record caught on resume); the van der Waerden values (also through solver/cnc.py's
checked cube and conquer), patterns and faults; the recorded certificates of `solver/check/discover_2026-12-25/`
checked again with no search; `rado_search` against trying every colouring on about 190 small equations; `shrink` on a
real set, minimal to the last solution; colourings of the reals that the cells miss; the engine's own checks against trying
every multiset; and a search that lies. `-- --ignored` adds all six classes from scratch (a few
minutes on 4 cores). None needs python-sat; with it, the lying test also runs `--search python` and `--search both`.
