# Golay pairs rebuilt in Y, to length 74 so far (2026-12-23)

## In short

- A **Golay pair** of length n is two sequences of +1 and -1 whose
  autocorrelations cancel at every shift 1 .. n-1.
- Three searches for them were written in Y (`tools/golay/`), and two
  references in plain Python that do not use Y.
- They count **every ordered pair at every even length from 4 to 70, and at
  74**. Every count is the known one (table below). Lengths 80 and 82 were
  still running when this was committed; their results will be added later.
- Two runs are compared by a **packed sum**: a count plus a checksum of *which*
  pairs were found. Where two runs of the same family reach a length, their
  sums are equal: on the CPU and on the GPU, between the two quad methods, and
  with the Python references.
- **Length 74**: no pair, as Borwein and Ferguson found.
- **Length 80** (still running): their search there did not count every pair;
  their total came from theory. So a full count at 80 would check a number that
  was not counted directly before, as far as we found.
- **This is a rebuild, not new mathematics.** Every number here was known. It
  shows that Y can run these searches, on the CPU and on the GPU, with the
  same bits, and it gives the tools for the next step: a complete count at
  length 100, which Borwein and Ferguson searched only in part.

## What is known (claimed in the literature, not checked here unless the table says so)

- Pairs exist at the lengths 2^a 10^b 26^c. Every other length below 100 has
  none: Eliahou, Kervaire and Saffari (1990) proved this for lengths with a
  prime factor 3 mod 4 (72, 76 and 78 among them), and searches showed it for
  34, 50, 58, 68, 74 and 82.
- The counts of ordered pairs up to 80 are OEIS A208924.
- P. B. Borwein and R. A. Ferguson, "A complete description of Golay pairs for
  lengths up to 100", Math. Comp. 73 (2004) 967-985 (peer reviewed). Their
  method, used here too: split the pair into quads, one from each end of both
  sequences; choose the quads' shape bits H, solve for the bits V by Gaussian
  elimination modulo 2, then the signs modulo 4 and exactly. What they say
  about the lengths that matter here:
  - 82: "a 2^(n/2-5) search at length 82 with a running time of two weeks".
  - 80: "the search was restricted to canonical pairs for which no conjugate
    is H-regular. The total number of pairs is that determined by
    composition".
  - 100: "A partial search was conducted at n = 100, finding 96 canonical
    pairs at three separate H values. A total number of 128 ... seems likely."
- We found no complete count at length 100 published since. That means we did
  not find one, not that none exists.

## What was built

| File | What it is |
| --- | --- |
| `tools/golay/golay_search.ysu` | the plain search: both sequences from both ends inwards, 3 bits a step, the shift that becomes known is tested exactly |
| `tools/golay/golay_hv.ysu` | Borwein and Ferguson's quads walked one quad at a time: H and V bit by bit with the parity of each shift, then the signs exactly. No arrays, so a GPU thread runs it |
| `tools/golay/golay_elim.ysu` | the same quads, with V and the signs solved by Gaussian elimination over GF(2) as the paper does. Local arrays, so CPU only |
| `tools/golay/golay_bits.ysu` | bit helpers the three share (popcount, masks, a 64-bit mixer) |
| `tools/golay/golay_{cpu,hv_cpu,elim_cpu}.ysu`, `golay_{gpu,hv_gpu}.ysu` | runners: a native program over a stride of prefixes, or a GPU kernel with one thread per prefix |
| `tools/golay/golay_ref.py` | Python, no Y: brute force over every sequence (to 20 here), and the plain search |
| `tools/golay/golay_hv_ref.py` | Python, no Y: the quad method for every H, no symmetry used, sequences checked against the definition up to 26 |
| `tools/golay/run_golay.py` | compiles a search with the repository's compiler, runs it on J processes or on the GPU, adds the packed sums and compares each count with the known one |
| `tests/golay_searches.rs` | the test (below) |

The compiler is unchanged. Two documents changed: the manual's list of what
`@reproducible` code may use, and two entries in the known issues (below).

The quad methods fix one quad's bits (h_0 = 0, v_0 = 1, s_0 = +1) and multiply
the count by 8. Reversing both sequences flips every h, swapping them flips
every v and negating both flips every sign; `golay_hv_ref.py` uses no symmetry
and checks that its total is exactly 8 times the count with those bits fixed.

## Results

Every run, with the packed sums of the quad methods (the plain search packs
its sums another way; they are in the raw files and equal where they meet).
`scripts/compare.py` reads every raw file, checks every rule below and prints
this table:

| n | ordered pairs | quad sum (hv, elim, Python) | runs (all give this count and their family's sum) | elim time, 30 processes |
| ---: | ---: | --- | --- | ---: |
| 2 | 8 | - | brute force (Python) | - |
| 4 | 32 | `5c1ff63300000004` | elim CPU, hv CPU, hv GPU, quad ref (Python), plain CPU, plain GPU, brute force (Python) | 0.08 s |
| 6 | 0 | `0000000000000000` | elim CPU, hv CPU, hv GPU, quad ref (Python), plain CPU, plain GPU, brute force (Python) | 0.00 s |
| 8 | 192 | `a7d6554f00000018` | elim CPU, hv CPU, hv GPU, quad ref (Python), plain CPU, plain GPU, brute force (Python) | 0.00 s |
| 10 | 128 | `2ad6874700000010` | elim CPU, hv CPU, hv GPU, quad ref (Python), plain CPU, plain GPU, brute force (Python) | 0.00 s |
| 12 | 0 | `0000000000000000` | elim CPU, hv CPU, hv GPU, quad ref (Python), plain CPU, plain GPU, brute force (Python) | 0.00 s |
| 14 | 0 | `0000000000000000` | elim CPU, hv CPU, hv GPU, quad ref (Python), plain CPU, plain GPU, brute force (Python) | 0.00 s |
| 16 | 1536 | `70ef8f8d000000c0` | elim CPU, hv CPU, hv GPU, quad ref (Python), plain CPU, plain GPU, brute force (Python) | 0.00 s |
| 18 | 0 | `0000000000000000` | elim CPU, hv CPU, hv GPU, quad ref (Python), plain CPU, plain GPU, brute force (Python) | 0.00 s |
| 20 | 1088 | `04aaf75900000088` | elim CPU, hv CPU, hv GPU, quad ref (Python), plain CPU, plain GPU, brute force (Python) | 0.00 s |
| 22 | 0 | `0000000000000000` | elim CPU, hv CPU, hv GPU, quad ref (Python), plain CPU, plain GPU | 0.00 s |
| 24 | 0 | `0000000000000000` | elim CPU, hv CPU, hv GPU, quad ref (Python), plain CPU, plain GPU | 0.00 s |
| 26 | 64 | `76b0820000000008` | elim CPU, hv CPU, hv GPU, quad ref (Python), plain CPU, plain GPU | 0.00 s |
| 28 | 0 | `0000000000000000` | elim CPU, hv CPU, hv GPU, quad ref (Python), plain CPU, plain GPU | 0.00 s |
| 30 | 0 | `0000000000000000` | elim CPU, hv CPU, hv GPU, quad ref (Python), plain CPU, plain GPU | 0.00 s |
| 32 | 15360 | `7b2cbd3c00000780` | elim CPU, hv CPU, hv GPU, quad ref (Python), plain CPU, plain GPU | 0.00 s |
| 34 | 0 | `0000000000000000` | elim CPU, hv CPU, hv GPU, quad ref (Python), plain CPU, plain GPU | 0.00 s |
| 36 | 0 | `0000000000000000` | elim CPU, hv CPU, hv GPU, quad ref (Python) | 0.00 s |
| 38 | 0 | `0000000000000000` | elim CPU, hv CPU, hv GPU, quad ref (Python) | 0.00 s |
| 40 | 9728 | `dbb404e6000004c0` | elim CPU, hv CPU, hv GPU, quad ref (Python) | 0.11 s |
| 42 | 0 | `0000000000000000` | elim CPU, hv CPU, hv GPU | 0.05 s |
| 44 | 0 | `0000000000000000` | elim CPU, hv CPU, hv GPU | 0.10 s |
| 46 | 0 | `0000000000000000` | elim CPU, hv CPU, hv GPU | 0.20 s |
| 48 | 0 | `0000000000000000` | elim CPU, hv CPU, hv GPU | 2.08 s |
| 50 | 0 | `0000000000000000` | elim CPU, hv CPU, hv GPU | 0.54 s |
| 52 | 512 | `7b53197300000040` | elim CPU, hv CPU | 1.26 s |
| 54 | 0 | `0000000000000000` | elim CPU, hv CPU | 2.41 s |
| 56 | 0 | `0000000000000000` | elim CPU | 11.08 s |
| 58 | 0 | `0000000000000000` | elim CPU | 9.23 s |
| 60 | 0 | `0000000000000000` | elim CPU | 16.73 s |
| 62 | 0 | `0000000000000000` | elim CPU | 41.41 s |
| 64 | 184320 | `ee50287300005a00` | elim CPU | 116.27 s |
| 66 | 0 | `0000000000000000` | elim CPU | 73.02 s |
| 68 | 0 | `0000000000000000` | elim CPU | 158.29 s |
| 70 | 0 | `0000000000000000` | elim CPU | 313.74 s |
| 74 | 0 | `0000000000000000` | elim CPU | 1579.53 s |

Lengths 72, 76 and 78 were not run: each has a prime factor 3 mod 4, so the
theorem of Eliahou, Kervaire and Saffari rules out a pair.

What `compare.py` checks, for every length: every count is the known one;
the same method gives the same packed sum on the CPU and on the GPU; the two
quad methods and `golay_hv_ref.py` give the same packed sum; the plain search
and `golay_ref.py` give the same packed sum; brute force and the Python search
agree; every runner line says ok. Its output on these files:
`raw/compare.txt`: 36 lengths, 146 results, 0 problems. Five controls each
change one value in a copy of the raw files (a sum on the GPU, a count, a sum
in an earlier run, a plain sum, a Python reference's count); `compare.py`
reports each one and exits 1 (`raw/compare_control.txt`).

The "elim time" column for 4 to 64 comes from `raw/cpu.txt`, which ran while
the run at 74 shared the CPU; those times are high (see below).

## Can the checks fail?

A count of 0 that is right is easy to get by a search that finds nothing.
So `tests/golay_searches.rs` changes one test in each search and asks for a
wrong count:

| change | in | result |
| --- | --- | --- |
| parity of a long shift tested mod 8, not mod 4 | `golay_hv.ysu` | counts wrong |
| exact sign test `!=` made `>` | `golay_hv.ysu` | counts wrong |
| v_0 = 1 no longer folded into the rows | `golay_elim.ysu` | counts wrong |
| the sign rows' right-hand side set to 0 | `golay_elim.ysu` | counts wrong |
| the quad rule flipped (the other 8 of the 16 sign choices) | `golay_search.ysu` | counts wrong |

And one that must *not* change anything: the parity test made weaker (mod 2)
still gives the same sums, because that test only cuts the search short; the
exact sign test decides. The first version of the parity mutation was that
weaker one; it passed, which is how this was found.

## Found on the way

- **The PTX backend refuses `!` and `break`.** The manual (20.12) listed both
  as allowed in `@reproducible` code. The backend refuses them by name, so
  nothing gave a wrong answer; the manual and the known issues now say so.
  The searches use `I32` flags instead.
- **Y has no popcount built-in.** LLVM turns the usual bit trick into
  `popcnt` (11 in the quad walk's native program). The PTX backend inlines it
  as written: 10 copies of 94 PTX lines, each with a 64-bit multiply, and no
  `popc` instruction (ptxas: 55 registers, no spills;
  `raw/ptx_and_native_shape.txt`). The quad walk ran 12 times slower on the
  GPU than on 30 CPU processes (length 44: 58.26 s in `raw/gpu.txt`, against
  4.72 s in `raw/earlier/hv_cpu_4_56.txt` on a quiet CPU). How much of that is
  the popcount and how much the threads' diverging searches was not measured.
  In the known issues.
- **The quad walk blows up when 4 divides n**, because it tries V one value at
  a time. Borwein and Ferguson explain why: for "H-regular" H, about m/2 bits
  of V are free. At 52 the walk took 279.36 s on 30 processes
  (`raw/earlier/hv_cpu_4_56.txt`); the elimination method 1.26 s, even with
  the CPU shared (`raw/cpu.txt`).
- **The invariant checker refuses a loop that passes an array to a call.** The
  elimination functions are marked `@unsafe` instead, which keeps the bounds
  checks at run time. `Y_ALLOW_UNVERIFIED_INVARIANTS` was not used.

## Time, and what length 100 would need

Elimination method, 30 processes at low priority (`raw/elim_cpu_66_74.txt`):

| n | 66 | 68 | 70 | 74 |
| --- | --- | --- | --- | --- |
| seconds | 73.02 | 158.29 | 313.74 | 1579.53 (not clean) |

The run at 74 shared the CPU for about 15 minutes with the short runs of
`raw/cpu.txt` and `raw/gpu.txt`, which had priority, so its time is too high
by an unknown amount. The times at 66, 68 and 70 grow by 2.07 for each step of
2 in n, as 2^(n/2) predicts. A straight line through those three points
predicts 3.4 hours for 80, 7 hours for 82 and **about 200 days for 100** on
this machine. That is a model, not a measurement. To make 100 a run of days,
not months, the search needs to be about 1000 times faster. Where that could
come from (none of it is done):

- the GPU: it needs a popcount built-in and arrays (or global scratch) in PTX;
- more symmetry: Borwein and Ferguson's group of order 64, with care to count
  each orbit exactly once;
- sharing work between neighbouring H (they use a Gray code), and stronger
  congruences modulo higher powers of 2.

## Machine and what was running

- AMD Ryzen 9 9950X (16 cores, 32 threads), 46 GB; NVIDIA GeForce RTX 4070 Ti
  SUPER, driver 620.85.02.
- The compiler built from commit 718985e (its sources unchanged by this work),
  rustc 1.97.1, Python 3.14.10, numpy 2.5.1.
- Sober (Roblox) ran on this machine from 20:45 and was seen at 22:38; at
  23:32 no game was running. Each GPU log names what else held the GPU.
- Each run ran under `systemd-run --user --scope -p MemoryMax=... -p
  MemorySwapMax=0`, with a hard timeout. The long elimination runs (66 and up)
  ran under `nice -n 19` from a shell that itself ran at -4, so at nice 15.
- When each ran, 2026-12-23: `raw/earlier/` 21:39 to 22:01; 66 to 70 22:13 to
  22:22; 74 22:23 to 22:49; `plain_*_4_28` and `ref_plain_20_20` about 22:24;
  `cpu.txt` 22:26 to 22:42 and `gpu.txt` 22:26 to 22:38 (both beside the run
  at 74, so their CPU times are high: the quad walk at 44 took 8.52 s there
  and 4.72 s in `raw/earlier/`); `plain_gpu_30_34` 23:32 and
  `ptx_and_native_shape` 23:34 (beside the run at 80).

## Not done

- No proof of any search. The evidence is agreement: between three methods in
  Y, CPU and GPU, two Python references and the published counts. The Python
  references were written in the same session as the Y searches, so a shared
  mistake in the method is possible; brute force (to 20) and the check of every
  sequence against the definition (to 26) do not share it.
- The elimination method does not run on the GPU (it uses local arrays).
- The quad walk was not run past 54 on the CPU and 50 on the GPU.
- Lengths 80 and 82: running at the time of this commit.
- Length 100 and above.

## Files

- `raw/plain_cpu_4_28.txt`, `raw/plain_gpu_4_28.txt`: the plain search, 4 to 28.
- `raw/ref_plain_20_20.txt`: `golay_ref.py` (brute force and search to 20).
- `raw/gpu.txt`: on the GPU, the plain search at 30 to 34 refused (that kernel
  takes no offset, so all 2^25 prefixes must fit in one launch, and the
  default launch is 2^22 threads), then the quad walk at 4 to 50.
- `raw/plain_gpu_30_34.txt`: the plain search at 30 to 34 with
  `--chunk 33554432`.
- `raw/cpu.txt`: on 30 processes, the plain search at 30 to 34, the quad walk at
  4 to 54 and elimination at 4 to 64; then `golay_hv_ref.py` at 4 to 40.
- `raw/earlier/`: the quad walk on the CPU (4 to 54, stopped by hand during 56)
  and on the GPU (4 to 50), from the same search files with an earlier
  version of `run_golay.py`. `compare.py` reads them too.
- `raw/elim_cpu_66_74.txt`: the long runs (only the result lines kept).
- `raw/ptx_and_native_shape.txt`: what the quad walk compiles to: PTX
  counts, `ptxas -v`, and `popcnt` in the native program. No PTX is kept.
- `raw/compare.txt`, `raw/compare_control.txt`: `scripts/compare.py` on these files.
- `raw/suites/`: the test suites (below).
- `scripts/run.sh`: every command, from the repository root.
- `scripts/compare.py`: the check of the raw files.
- `SHA256`: hashes of every file here.

## Suites

All suites except zk (it runs once after the last stage; the user said to leave
it for now), in a worktree of 718985e holding only this change, with the GPU
visible, Gappa on the PATH and `Y_REQUIRE_LEAN=1 Y_REQUIRE_GAPPA=1`, new files
marked with `git add -N` first, 2026-12-23 23:38:20 to 2026-12-24 01:02:45
(`raw/suites/when`). The length 80 search ran beside them the whole time (30
processes at nice 15), and Sober (Roblox) was seen running at 00:36 and not at
the start or at 01:00.

| Suite | Result |
| --- | --- |
| `cargo test` | 1,693 passed, 0 failed, 30 ignored |
| `cargo test -p y-gpu` | 8 passed, 1 ignored |
| `python/tests` | 268 OK |
| `python/y_lang/tests` | 204 OK |

After the suites only this section, `raw/suites/` and `SHA256` were written. The
tests that read them passed again on the final files
(`raw/suites/reruns.txt`). `raw/suites/python_tests.txt` leaves out torch's
recompile log and says how many lines that is.
