# A computer-assisted proof of S(8,4) = 3511

30 December 2026 · Y source revision `ba64c0c57ae00fd81efa64f0602fb1a3af3f7855`

Every four-colouring of the integers from 1 to 3511 contains a solution of

    x₁ + x₂ + x₃ + x₄ + x₅ + x₆ + x₇ = y

in one colour. Repetition is allowed. There is a colouring through 3510 that avoids every such solution.

This uses the convention in [Chang, De Loera and Wesley, Appendix A, Table 10](https://arxiv.org/pdf/2210.03262#page=18).
In the notation of [Ahmed and Schaal](https://tanbir.github.io/files/preprints/ahmed_schaal_gen_schur.pdf)
the question is about S(4; 8,8,8,8). The general lower bound was already known.
I found no prior proof of equality for this case in the sources checked. Priority is unconfirmed.
The computation has not had independent human review.

## A colouring through 3510

Start with six points in one colour. Given a valid block of length L, put a fresh colour
on positions L+1 through 7L+6 and then append a copy of the old block. The new length
is 8L+6. Three steps give 54, 438 and 3510.

Seven terms in the middle have sum at least 7L+7. For an old colour, seven terms from
the first copy sum to at most 7L, and two terms from the last copy already exceed 8L+6.
If exactly one term is from the last copy, subtract 7L+6 from that term and from the sum.
A solution would give one in the old block. This proves the construction by induction.

This lower bound also follows from [Myers, Theorem 3.3](https://sites.math.rutgers.edu/~zeilberg/Theses/KellenMyersThesis.pdf#page=19)
with m = 8 and r = 4. The Y program [lower.ysu](lower.ysu) checks the seven-fold sums
of the four colour classes of sizes 48, 168, 660 and 2634. [check.py](check.py) constructs
the colouring independently and checks it again with integer bit sets.

## Why 3511 forces a solution

It suffices to consider 404 integers in the interval. The file
[solutions.txt.xz](solutions.txt.xz) lists 55,118 sets of integers. For each sorted
set the last entry is y. The other entries are exactly the distinct summands.
The checker takes one copy of each and tests whether the remaining places can be filled
from them to make y. For example, the line `1 8 49` represents 1 + 6 × 8 = 49.
This check also verifies that every entry lies in the interval.

Write V for the 404 integers and E for the 36 members of V at most 55. Give each
integer four Boolean variables, one per colour. Add a clause requiring some colour
for every integer, and for every listed set and colour add a clause forbidding that
colour on the whole set. Any avoiding colouring satisfies all these clauses.
Consequently a refutation suffices even though some solutions are omitted and the
main formulas do not require at most one colour.

### Renaming the colours

Give 1 colour 0 and 7 colour 1. They must differ because 7 = 7 × 1.
At least one of 8, 49 and 55 has a third colour. Otherwise 49 has colour 0 since
49 = 7 × 7, then 55 has colour 1 since 55 = 49 + 6 × 1. Now 49 = 1 + 6 × 8
rules out colour 0 for 8 and 55 = 7 + 6 × 8 rules out colour 1.

Name the first new colour in the ordered list (8,49,55) colour 2, and the last
available colour 3. These choices only rename colours.

### Exhaustive cases

* **14 cases.** If E omits colour 3, split on the first integer of colour 2 in
  (2,5,6,8,10,13,19,25,37,43,49,50,54,55). This list contains 8, 49 and 55.
* **96 cases.** Otherwise let a be the first member of (8,49,55) with colour 2,
  and b the least member of E with colour 3. Earlier members of (8,49,55) have
  colour 0 or 1. Thus b differs from 1, 7, a and all those earlier members.
  The three choices of a leave 33, 32 and 31 choices of b.

Three cases, (a,b) = (49,36), (49,48) and (49,52), replay faster with 2,884 extra
sets each. They are generated from sums (7−i)x + iy and individually checked.
All three were also refuted with the original sets alone.

A separate **coverage proof** uses just E. It enforces exactly one colour, the five
equations used for renaming above, and the naming convention. It adds the negation
of each of the 110 cases. Its refutation rules out a missed case. The remaining
110 refutations rule out each case individually. This proves the upper bound.

## Reproduction

Run from the repository root on Linux with Python 3, Rust, clang and Z3 on PATH.
The programs use the CPU. The normal Y build reads the hardware profile if present.
Choose a new working directory. Allow about 6 GB of disk for the generated formulas
and proofs. Increase `--jobs` to run more cases at once.

```sh
set -eu
D=solver/check/schur_8_4
W=$(mktemp -d)
echo "$W"
cargo build --release
target/release/Y "$D/lower.ysu" -o "$W/lower"
target/release/Y solver/cdcl.ysu -o "$W/cdcl"
target/release/Y solver/lrat_check.ysu -o "$W/lrat_check"
"$W/lower"
python3 "$D/check.py" "$W/replay" --bin "$W" --jobs 4 --manifest "$W/run.json"
```

The separately saved archive `schur-8-4-proofs.tar.zst` has SHA-256
`cfcb2b710fd24e2e1a30869a0773ce2e26c47546ef1fd38f0a5fb7a8be332a24`.
If using the archive, replace the solving command above with
`tar --zstd -xf schur-8-4-proofs.tar.zst -C "$W"`. All 222 files in the archive
were checked against the manifest after compression.

To recheck existing files without solving, run the following. Omit `--external`
if the separate [drat-trim checker](https://github.com/marijnheule/drat-trim/tree/2e3b2dc)
is unavailable.

```sh
python3 "$D/check.py" "$W/replay" --bin "$W" --jobs 4 --verify-only \
    --external /path/to/drat-trim/lrat-check --manifest "$W/rechecked.json"
```

[manifest.json](manifest.json) records the SHA-256 of every CNF and LRAT file and
each proof's byte count. The recorded run contains 469,401,011 bytes of CNF and
5,183,708,284 bytes of LRAT. A different valid proof may have different bytes.
Verification rebuilds and compares every formula and checks the actual proof.

## Evidence and limits

* Y's incremental Rado search and shrinker found a small three-colour obstruction.
  A separate exploratory C++ search using CaDiCaL collected further solution sets
  from candidate colourings. Only the checked sets are needed to reproduce the proof.
* Y's [cdcl.ysu](../../cdcl.ysu) generated the proofs. Y's
  [lrat_check.ysu](../../lrat_check.ysu) and drat-trim's C `lrat-check` at
  `2e3b2dc` accepted all 111. Both refused the coverage proof with its final
  step removed. The 14 cases omitting colour 3 also passed the separate
  [Python checker](../../../tools/discover/rup.py).
* Both LRAT checkers establish facts about the CNFs. The argument above and
  the small Python encoder connect them to the equation. This is a computer-assisted
  proof with that trust boundary. No Lean formalization is claimed.

## Consequence for the shifted equation

For any integer c ≥ 0, consider seven summands plus c equal to y. If 6 does not
divide c, choose p = 2 or 3 that does not divide c. Colouring by residue modulo p
avoids a solution forever, since seven equal residues sum to that same residue.

For 6 dividing c, the exact four-colour threshold is **1 + 585(6+c)**.
For the upper bound, pull a colouring back along v ↦ 1 + (1+c/6)(v−1) on
1 through 3511. This map takes the unshifted equation to the shifted one.
For the lower bound, start with 6+c points and in the induction above replace
the middle interval's last point by 7L+6+c. The same proof gives lengths
L ↦ 8L+6+c, ending at 585(6+c). This corollary follows mathematically from
the checked case c = 0.
