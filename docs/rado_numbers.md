# Rado numbers of x1 + ... + xk + c = b·y

What Y's discovery engine ([`tools/discover/`](../tools/discover/README.md)) proved or found in this family, how each
part was checked, and what is only a guess. Written 2026-12-25. Section 5 was updated on 2026-12-30.

**No mathematician outside this project has read any of this, and nothing here is claimed to be new.** The section
"What is published" says what was found in the literature, and what could not be read.

R_r(b, k, c) is the least N such that every colouring of 1, ..., N with r colours has a solution of
x1 + ... + xk + c = b·y in one colour (the x's may repeat), or infinity if there is none. Throughout, t = k - b + c, and
t >= 1.

Four words are used in one sense each:
- **Lean**: stated about the equation itself and proved in Lean 4, from the definitions, with Lean's three standard axioms.
- **certified**: the finite part is a refutation whose proof `lrat_check` and a second checker accept, or a certificate
  that two separately written checkers accept; the rest is the short argument given here.
- **searched**: a program's answer with no proof kept.
- **conjecture**: a pattern that fits the cases above and is not proved.

| | statement | for which k and c | status |
|---|---|---|---|
| 1 | R_3(1, k, c) = 1 + t(k² + 3k + 3) | k >= 2, gcd(k - 1, 6) divides c; infinite for every other c | Lean |
| 2 | R_3(2, k, c) = 1 + t(k² + 2k + 8)/8 | g(k) divides t; every k >= 4 but k = 8 mod 12 from 44 on and k = 5 mod 6 from 23 on | Lean |
| | the same | k = 23, 29, 35, 44 | certified |
| 3 | R_3(b, k, c) = 1 + t(k² + bk + 2b²)/b³ | 30 pairs (b, k), b = 3 to 6, k >= b², g divides t | certified |
| | the same | every b >= 2, k >= b², for the c with g(b, k) dividing t | conjecture |
| 4 | R_2(b, k, c) = 1 + t(k + b)/b² | b = 2 to 19, every k >= 2, G divides t | certified |
| | the same | b >= 20 | conjecture |
| 5 | R_4(1, k, c) = 1 + t((k + 1)⁴ - 1)/k | k = 3 to 8, every c >= 0 that g divides | certified |

The lower bounds in rows 2 to 4 hold more widely than the values and are in Lean: see "Lower bounds".

## The method

**One statement for all c.** Put g for a divisor of t and U = gV, where V is the factor of t in the table. Suppose every
colouring of 0, ..., U with r colours has a solution of u1 + ... + uk + g = b·u0 in one colour; call this Q(g, U). Given a
colouring of 1, ..., 1 + tV, give u the colour of x = 1 + (t/g)u. The solution that Q gives turns into one of
x1 + ... + xk + c = b·y, so R <= 1 + tV for every c with g | t at once. (This substitution is published in general form:
Arora, Dwivedi and Tripathi, Theorem 10.)

**One k.** Q(g, U) for one k is a finite question. The engine lists solutions, each checked to be one, and Y's solver
refutes that they can all avoid having one colour.

**Every k.** For k = m·j + i, a certificate lists polynomials in j and solutions among them: m1·e1 + ... + ms·es + g = b·e0
with multiplicities that are polynomials in j and add up to k. It is good if every polynomial stays in 0, ..., U for all
j >= j0, every solution is an identity with multiplicities >= 0, and no colouring of the finitely many polynomials avoids
all the solutions. Then Q(g, U) holds for every k of the class from j0 on.

**Lower bounds** come from a colouring of the real numbers in [0, V) with no solution of s1 + ... + sk + 1 = b·s0 in one
colour: give x in 1, ..., tV the colour of (x - 1)/t.

## Lower bounds

- **Three colours, b >= 2, k >= b²** (`YRado.lower`). With m = k/b, colour [0, 1/b) and [V - 1/b, V) with A, [1/b, (m + 1)/b)
  with B and the rest with C, V = (m² + m + 2)/b. In B a sum is at least m and b·s0 - 1 is less; in C a sum is at least
  m(m + 1) and b·s0 - 1 is less; in A, s0 < 1/b is impossible, and for s0 in the last piece no number of summands from the
  last piece fits: none gives too little, up to b - 1 give too little exactly when k >= b², and b or more give too much.
- **Three colours, b = 1** (`YRado.lower1`), every k >= 1: repeat the two-colour colouring of [0, k + 2) on both sides of a
  block of the third colour. The same step from n to n + 1 colours gives U_1 = 1, U_(n+1) = (k + 1)U_n + 1, so
  R_n(1, k, c) >= 1 + t((k + 1)^n - 1)/k for every number of colours n (this general form is not in Lean).
- **Two colours, b >= 1, every k** (`YRado.lower2`): [0, 1/b) and [1/b, (k + b)/b²). Published for c > 0 (Lehmann and
  Vestal, Lemma 1).
- **Infinite cases** (`YRado.infinite`): if a prime p <= r divides k - b and not c, colour x by x mod p.

## 1. Three colours, b = 1

`YRado.R3`: for k >= 2 and k - 1 + c >= 1, if c is even when k is odd and divisible by 3 when k = 1 mod 3, then
R = 1 + (k - 1 + c)(k² + 3k + 3); otherwise no N works. Six class certificates (k mod 6, from k = 6, 7, 8, 3, 4, 5) and one for
k = 2 give the upper bound (`tools/param/certs/`).

## 2. Three colours, b = 2

g(k) = 4 for k = 0, 4 mod 6; 6 for k = 2 mod 6; 8 for k = 1, 3 mod 6; 24 for k = 5 mod 6. `YRado.B2` covers nine of the twelve
classes of k mod 12 from k = 9 on, and `YRado.B2full` adds k = 4 to 8, 11, 17, 20 and 32 one at a time. The classes 5, 8 and 11
have no certificate yet: with at most three different summands the solutions of k = 32 do not refute the whole interval, so
class 8 needs other shapes. k = 23, 29, 35 and 44 are certified one at a time outside Lean.

For the other c the formula is not proved, and for odd k it is not always right. R is infinite when k is even and t is odd,
and when k = 2 mod 3 and 3 does not divide t. k = 3 does not follow the formula; k = 4, c = 0 gives 14 and not 9.

## 3. Three colours, other b

Certified for these pairs, each for every c with g | t (`solver/check/rado_2026-12-25/pairs.txt` has the g):
b = 3: k = 9 to 18; b = 4: k = 16 to 22, 24, 28; b = 5: k = 25 to 30; b = 6: k = 36, 38, 39, 40, 42. Eight of them were
predicted in writing before they were run. For 2 <= b <= 6 no pair with k >= b² was found that breaks the pattern. Below
k = b² it can fail:
- (b, k) = (3, 7): the true factor is smaller.
- **(3, 8)**: 1 + 106t/27 is an upper bound for 27 | t (certified), but it is not the value. For t = 108 a search gives
  R = 424, one below 425: 1, ..., 423 has a good colouring and three solvers refute 1, ..., 424, whose clauses were each
  checked to be a solution. No proof was kept, so this is searched, not certified. A colouring of the reals up to 35/9
  exists (cuts at 1/3, 11/9 and 97/27), and none longer was found.

## 4. Two colours

For b = 2 to 19, 197 class certificates cover every k from some k on, and one-k refutations the rest: 816 pairs (b, k) in all,
b = 2 to 20. G is the class's g, or the pair's own for small k. For b = 20 no class certificate was found; 54 pairs are certified.
Not in Lean: the upper bound.

## 5. Four colours, b = 1

For k = 3, 4, 5, 6, 7, 8 the respective values of g are 2, 3, 4, 1, 6, 1.
The factors are 85, 156, 259, 400, 585 and 820. The original runs for k = 3, 4, 5, 6, 8
split the refutations into 64 to 600 pieces, each piece's proof checked by `lrat_check`.

**2026-12-30.** For k = 7 the [proof and reproduction instructions](../solver/check/schur_8_4/README.md)
give R_4(1, 7, 0) = S(8,4) = 3511. Y's `lrat_check` and drat-trim's `lrat-check` accepted
110 refutations and a separate coverage proof. Scaling and the lower-bound construction give
1 + 585(6 + c) for every nonnegative multiple of 6. For the other c, colouring by residue
modulo 2 or 3 avoids the equation on all positive integers.

## What is published

Read at the source, unless marked.
- **Three colours, b = 1.** c = 0, every k: Chang, De Loera and Wesley, arXiv:2210.03262. k - 1 divides c: follows from
  Thanatipanonda, arXiv:1908.11516, Theorem 3, and the case c = 0 (most of the paper was read, not its end). k = 2: arXiv:2612.38934; Schaal 1995 (seen as a citation).
  k = 3 and 4: Adhikari, Boza, Eliahou, Marin, Revuelta and Sanz, Math. Comp. 85 (2016), of which **only the abstract could
  be read**. Not found: the other c for general k, or one proof for every k.
- **Three colours, b >= 2.** Nothing found. That is not evidence that it is new.
- **Two colours.** b = 1: Kosek and Schaal (seen as a citation). b = 2: Lehmann and Vestal, arXiv:1505.05071, whose Lemma 1 is
  also the lower bound for every b and c > 0. c = 0: Saracino, arXiv:1207.0432 (found
  in a search, not read in full). k = 2: Jones and Schaal 2004, Martinelli and
  Schaal 2007, Kezdy, Snevily and White 2009, Kim, Song and Hwang 2023 (all seen as citations only). Not found: the upper bound
  for b >= 3, k >= 3 and general c.
- **Four colours, b = 1.** c = 0 for k = 3, 4, 5 (171, 469, 1037): Chang, De Loera and Wesley, Table 10. Not found: k = 6 and 8, and
  other c.
- **The substitution step**: Arora, Dwivedi and Tripathi, arXiv:2410.16051, Theorem 10.

An expert, or a full reading of the 2016 paper and the citations above, has to settle what is new.

## Checking it again

From the repository's top, with the programs of [`tools/discover/README.md`](../tools/discover/README.md) and
`solver/cube.ysu` built into `bin/`:

```sh
D=solver/check/rado_2026-12-25
python3 tools/rado_lean/build.py WORK              # rows 1 and 2 and the lower bounds: needs Lean 4.36.0 on the PATH, 8 GB
python3 $D/recheck.py certificates                 # row 4: the 197 classes
python3 $D/recheck.py pairs                        # rows 2, 3 and 4: one k at a time (--all adds the three longest)
python3 $D/four_colours.py 3 WORK                  # row 5: also 4, 5, 6 and 8 (hours)
```

The Lean files with content are in `proofs/lean/Rado/` (Lean core only, no Mathlib); the class theorems they import are generated from the
certificates by the first command and are not kept here. What was run, and how long it took:
[the record](../solver/check/rado_2026-12-25/README.md).
