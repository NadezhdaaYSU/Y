# The discovery engine's search in Y instead of Python (2026-12-25, a 4-core cloud machine, Xeon 2.3 GHz)

What was compared: `tools/discover/discover.py` before (steps 1, 2, 4 and 5 searched in Python with python-sat, step 8's
certificates shrunk with python-sat's Glucose) and after (`rado_search.ysu` and `shrink.ysu` on `solver/incsat.ysu`, and
two of `rado.py`'s own checks rewritten, below),
same commands, same machine; wall seconds. One run at a time unless the table says otherwise (`timings.txt`; `run.sh`
repeats them).

| run | Python search | Y search |
|---|---|---|
| x1 + ... + xk + c = y, 3 colours, `1 1 3 --k 2 7 --cmax 5 --no-allk` | 5.2, 6.0 | 1.8, 1.9 |
| x1 + ... + xk + c = 2y, 3 colours, `1 2 3 --k 4 16 --cmax 8 --no-allk` | 162, 200 | 20.2, 21.0 |
| x1 + ... + xk + c = 3y, 2 colours, `1 3 2 --k 3 16 --cmax 20 --no-allk` | 117, 122 | 1.5, 1.5 |
| the first, with step 8 (every k) | 195 | 197 * |
| the second, with step 8, the two runs side by side and other work on the machine | 505 | 319 * |

\* before the two checks were rewritten; not timed again.

The machine's speed moved by about 20% between runs. Step 8 is not the search: most of its time is `pool.cpp` and
`cdcl` on formulas of up to 32 million clauses, the same in both.

Same answers: for every k of the three families the records agree in the data (each R, each c with R infinite and its
modulus), g, U, the status, the finer g of the upper bound, the period found, the cell width of the lower bound, and
whether U is least (`same.py`). The solution sets and colourings differ, as another solver's would; each is checked
by the engine. The six certificates of the first family start at the same k as before (6, 7, 8, 3, 4, 5) with 115, 914,
130, 238, 248 and 286 solutions (114, 866, 128, 236, 250, 283 before); the nine of the second at the same k and with the
same settings.

Where the time went before: writing clauses into the solver from Python, the k-fold sums, and, for 3y, trying residue
colourings through every multiset. The Y search also differs in method: numbers are added one at a time to one solver
instead of doubling and bisecting, the sums of a colour are kept between checks, and a colouring is carried on from the
last one.

Two checks in Python, not the search, then took nearly half of the 2y run (30.3 s in all, 16.9 s of it in
`rado_search`): `check_sets` (every clause is a solution) went through multisets one by one and `violations_all` (a
colouring has no solution in one colour) kept its sums in a set. Both now keep the sums as the bits of one integer; the
question asked is the same. `checks.py 60000` compares them with trying every multiset (60,000 small cases each, all the
same; six planted faults, each found). It also found that the old `violations_all` could miss a solution when g is below
-1, which the engine never asks (it calls it with g or c at least 0); the new one does not.

Where Y is not faster by itself: with only the solutions a colouring breaks as clauses (none given beforehand), Y's
solver met 20 to 40 times the conflicts and lost to Python on x1 + ... + xk + c = 2y (12 to 13 s against 8.4 s at k = 9);
giving it the solutions with two different summands first, as the Python search did, fixed that.

Four colours, x1 + x2 + c = y: R = 45 for c = 0 in 3.0 s and 83 for c = 1 in 4.6 s; the Python search had no answer for
either after 55 s, when it was stopped (four runs at a time in both). For c = 2 Y's search gave no answer within 1.5
million conflicts either.

`incsat.ysu` alone: `incsat_fuzz.py INCSAT 75 9000 4`: 29,893 scripts, 512,399 calls (160,684 unsatisfiable), 9,571,997 conflicts, at
most 114,838 in one script; every answer agrees with python-sat's CaDiCaL.

Planted bugs: 19, each made alone in a copy of the source, 9 in `incsat.ysu`, 8 in `rado_search.ysu`, 2 in
`shrink.ysu`; `tests/incsat.rs` and `tests/discover.rs` fail on every one (`planted_bugs.txt`). The first version of the
tests missed three: a reason clause deleted (the solver now stops when it meets one), a learnt clause that says too
much (the test with planted solutions was written for it), and colour 1 fixed for a wrong number (two families added).
