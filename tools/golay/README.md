# Binary Golay pairs, searched in Y

A Golay pair of length n is two sequences a, b of +1 and -1 whose
autocorrelations cancel at every shift 1 .. n-1. They exist at the lengths
2^a 10^b 26^c; at other even lengths up to 100 there are none (by theorem for
lengths with a prime factor 3 mod 4, by search for 34, 50, 58, 68, 74, 82).
Borwein and Ferguson (Math. Comp. 73 (2004) 967-985) searched every length
below 100; their search at 100 was partial and at 80 restricted.

Three searches, each counting every ordered pair:

| file | method | runs |
| --- | --- | --- |
| `golay_search.ysu` | from both ends inwards, 3 bits per step, exact test of one shift per step | CPU and GPU, n <= 100; about 4^(n/2) steps |
| `golay_hv.ysu` | Borwein and Ferguson's quads (H, V, S), walked one quad at a time; parity of each shift, then the signs exactly | CPU and GPU, n <= 126; slow when 4 divides n |
| `golay_elim.ysu` | the same quads, V and the signs solved by Gaussian elimination over GF(2) | CPU and GPU (two local arrays per thread since 2026-12-24), n <= 126; about 2^(n/2) |

`golay_bits.ysu` holds the bit helpers they share. `golay_cpu.ysu`,
`golay_hv_cpu.ysu` and `golay_elim_cpu.ysu` run a search natively;
`golay_gpu.ysu`, `golay_hv_gpu.ysu` and `golay_elim_gpu.ysu` are its GPU
kernels, one thread per prefix of the search. Each search returns a packed sum per prefix: a count
of the pairs found and a checksum of which pairs they are, so two runs can be
compared pair by pair, not only by count.

Two references in plain Python, independent of Y: `golay_ref.py` (brute force
and the search from both ends) and `golay_hv_ref.py` (the quad method as the
paper does it: elimination for every H, no symmetry used). They compute the
same packed sums.

`run_golay.py METHOD WHERE N_LO N_HI D [--jobs J] [--chunk C] [--launch-times T]` compiles a
search with the repository's compiler, runs it (`cpu` over J processes, or
`gpu`) and compares each count with the known one:

    python3 tools/golay/run_golay.py elim cpu 4 64 16 --jobs 30
    python3 tools/golay/run_golay.py elim gpu 66 70 20
    python3 tools/golay/run_golay.py hv gpu 4 40 10

`tests/golay_searches.rs` runs all of them at small lengths, with controls
that must fail. The longer runs are recorded in
`docs/verification/golay_rebuild_2026-12-23/` and, for the GPU,
`docs/verification/golay_gpu_2026-12-24/`.

Which to use (measured on one RTX 4070 Ti SUPER and 30 processes of a Ryzen 9
9950X, 2026-12-24): elimination, on the GPU or the CPU by length. On the GPU
it was 5.9 to 9.0 times faster than on 30 processes at 50, 54, 58, 60 and 62
(62: 2.06 s against 17.73 s), and slower at 48, 52, 56 and 64 (56: 45.75 s
against 3.04 s; 64: 503.59 s against 45.10 s). At 56 a few
prefixes hold most of the work, and a launch takes as long as its slowest
thread: at 56, six of 1,024 launches of 1,024 prefixes took 12 to 46 s each,
160 of the 220 s in all, the first of them holding prefix 0 (see
`--launch-times`). Splitting that work is not done, and which lengths it hits
beyond 64 is not known. The quad walk on the GPU is slower than elimination
at every length measured; `popcount_u64` made it 1.3 to 1.5 times faster than
the bit trick it replaced.
