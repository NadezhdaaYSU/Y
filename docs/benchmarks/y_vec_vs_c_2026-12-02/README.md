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
| `seqx`: sum of `v[j] ^ r` over 1M elements, 2,000 passes | 62 ms | 62 ms | 62 ms |
| `gather`: `data[perm[j]]` read and updated, 4M elements, 20 passes | 219 ms | 221 ms | 217 ms |
| `push`: 10M pushes, 20 times | 130 ms | 134 ms | 136 ms |
| `dpll`: a DPLL SAT solver, 40 random 3-SAT instances, n = 110 | 1768 ms | 1489 ms | 1476 ms |

`results.txt` is this run (the compiler that makes an executable's functions
local and keeps a vector's cold paths out of line); `results_354283c.txt` the
first, with the vectors' first commit, where `dpll` took 2001 ms against
1467 and `gather` 214 against 204.

(`seqx` XORs each element with the pass number, so no pass repeats another
and no compiler can sum the vector once for all of them.)

`dpll` (`dpll.ysu`, `dpll.c`) is the same algorithm step for step: two
watched literals, linked watch lists in flat arrays, chronological
backtracking; both make 3,509,651 decisions and find 20 of the 40 instances
satisfiable, each model checked against every clause. Y takes 1.19x plain C's
time. What that is, from C programs and from variants of Y's emitted IR
(`variants.py`, linked with Y's runtime as Y links it):

| program | ms |
|---|---|
| Y | 1768 |
| C, the same algorithm with plain arrays and counters | 1489 |
| C with Y's vector handles (`dpll_h.c`: each array behind a `{ data, len, cap }` header) | 1479 |
| C with Y's semantics (`dpll_ysem.c`: every array a checked vector, the trail and decision stack pushed and popped) | 1814 |
| the same, its index checks off (`-DNO_CHECKS`) | 1762 |
| Y's IR, its index checks off | 1828 |

So Y's code is as fast as C's for the same work (1768 against 1814); the
1.19x is what the Y program asks for: vectors grown by `push` and shrunk by
`pop` where the C program writes fixed arrays and counters, which C pays too
when written that way; the index checks are within the runs' noise. With the
first commit's compiler, the IR with the solver's functions `internal` took
1877 ms against 2001 (`results_354283c.txt`: clang inlines C's `static`
ones), and an edit of that IR keeping growth and the stops out of line
(`noinline`) 1780 against 1925 (one run of 5, another job running, not in
these results): both are what this compiler emits now (`local_linkage.rs`).
