# Y's typed vectors against C: speed, 2026-12-02

`Vec<T>` (manual §8.3) on the LLVM host backend, against the same programs in
C. AMD Ryzen 9 9950X, one core (`taskset -c 2`), clang 23.1.5, best of 7
runs each; `run.sh` builds, checks and times everything (`results.txt` is its
output). Y compiles at its default, `-O2` for the machine it runs on; the C
programs at `-O2` and `-O3` with `-march=native` (without it clang targets
generic x86-64 while Y targets the host, and C's sequential sum took 3.8x
Y's: a comparison of instruction sets, not of the languages).

Every Y program runs in strict mode (no `@unsafe`), and every vector index in
it is checked when it runs. The C programs check nothing. Each pair prints the
same result.

| program | Y | C -O2 | C -O3 |
|---|---|---|---|
| `seqx`: sum of `v[j] ^ r` over 1M elements, 2,000 passes | 61 ms | 60 ms | 61 ms |
| `gather`: `data[perm[j]]` read and updated, 4M elements, 20 passes | 214 ms | 204 ms | 206 ms |
| `push`: 10M pushes, 20 times | 127 ms | 132 ms | 133 ms |
| `dpll`: a DPLL SAT solver, 40 random 3-SAT instances, n = 110 | 2001 ms | 1467 ms | 1462 ms |

(`seqx` XORs each element with the pass number, so no pass repeats another
and no compiler can sum the vector once for all of them.)

`dpll` (`dpll.ysu`, `dpll.c`) is the same algorithm step for step: two
watched literals, linked watch lists in flat arrays, chronological
backtracking; both make 3,509,651 decisions and find 20 of the 40 instances
satisfiable, each model checked against every clause. Y takes 1.36x C's
time. Variants of Y's emitted IR (`variants.py`, linked with Y's runtime as Y
links it) attribute it:

| variant | ms |
|---|---|
| Y as compiled | 2001 |
| no index checks | 1793 |
| the solver's functions `internal` (C's are `static`, and clang inlines the solver into `main`) | 1877 |
| both | 1732 |
| both, and the vector parameters `noalias` | 1784 |
| C written with Y's vector handles (`dpll_h.c`: each array behind a `{ data, len, cap }` header) | 1463 |

So the checks cost about 10%, external linkage about 6%, aliasing nothing
measurable, the handles nothing in C; about 18% is not attributed (the Y
program keeps its trail and decision stack as vectors with `push` and `pop`,
the C program as arrays with counters).
