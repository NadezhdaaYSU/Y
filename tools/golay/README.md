# Binary Golay pairs, searched in Y

A Golay pair of length n is two sequences a, b of +1 and -1 whose
autocorrelations cancel at every shift 1 .. n-1. They exist at the lengths
2^a 10^b 26^c; at other even lengths up to 100 there are none (by theorem for
lengths with a prime factor 3 mod 4, by search for 34, 50, 58, 68, 74, 82).
Borwein and Ferguson (Math. Comp. 73 (2004) 967-985) searched every length
below 100; their search at 100 was partial and at 80 restricted.

Four searches, each counting every ordered pair:

| file | method | runs |
| --- | --- | --- |
| `golay_search.ysu` | from both ends inwards, 3 bits per step, exact test of one shift per step | CPU and GPU, n <= 100; about 4^(n/2) steps |
| `golay_hv.ysu` | Borwein and Ferguson's quads (H, V, S), walked one quad at a time; parity of each shift, then the signs exactly | CPU and GPU, n <= 126; slow when 4 divides n |
| `golay_elim.ysu` | the same quads, V and the signs solved by Gaussian elimination over GF(2) | CPU and GPU (two local arrays per thread since 2026-12-24), n <= 126; about 2^(n/2) |
| `golay_aff.ysu` | the same walk, the solutions V kept as an affine set (V0 plus any XOR of f free words), so a row costs f + 1 parities; on the GPU a prefix that passes a work budget runs again deeper or cut into slices of its V and sign solutions | CPU and GPU, n <= 126 |

`golay_bits.ysu` holds the bit helpers they share. `golay_cpu.ysu`,
`golay_hv_cpu.ysu`, `golay_elim_cpu.ysu` and `golay_aff_cpu.ysu` run a search
natively; `golay_gpu.ysu`, `golay_hv_gpu.ysu`, `golay_elim_gpu.ysu` and
`golay_aff_gpu.ysu` are its GPU kernels, one thread per prefix of the search
(for `aff`, per prefix and slice). Each search returns a packed sum per prefix: a count
of the pairs found and a checksum of which pairs they are, so two runs can be
compared pair by pair, not only by count.

Two references in plain Python, independent of Y: `golay_ref.py` (brute force
and the search from both ends) and `golay_hv_ref.py` (the quad method as the
paper does it: elimination for every H, no symmetry used). They compute the
same packed sums.

`run_golay.py METHOD WHERE N_LO N_HI D [options]` compiles a search with the
repository's compiler, runs it (`cpu` over J processes, or `gpu`) and
compares each count with the known one (its docstring lists the options):

    python3 tools/golay/run_golay.py aff gpu 4 76 20
    python3 tools/golay/run_golay.py aff cpu 4 70 16 --jobs 30
    python3 tools/golay/run_golay.py aff gpu 100 100 40 --prefixes 0:1048576
    python3 tools/golay/run_golay.py elim gpu 66 70 20
    python3 tools/golay/run_golay.py hv gpu 4 40 10

`--prefixes A:B` runs a part of one length and prints its packed sum; the
parts of a length add up like prefixes, so a long length can run in pieces.

`tests/golay_searches.rs` runs all of them at small lengths, with controls
that must fail. The longer runs are recorded in
`docs/verification/golay_rebuild_2026-12-23/`, for the GPU in
`docs/verification/golay_gpu_2026-12-24/`, and for the affine search in
`docs/verification/golay_aff_2026-12-24/`.

Which to use (measured on one RTX 4070 Ti SUPER and 30 processes of a Ryzen 9
9950X, 2026-12-24, in `docs/verification/golay_aff_2026-12-24/`): the affine
search, on the GPU from length 58 up and on the CPU below. In two interleaved
rounds it was 14 to 31 times faster than elimination on the GPU at 48, 56
and 64 (64: 16.22 s against 504.33 s), where elimination was slow (at 56 a
few heavy prefixes held up the launch), 1.4 to 3.7 times faster at the other lengths from 54 to
70, and level at 52; on the CPU 1.0 to 4.2 times faster. Its GPU runs beat
its CPU runs at 54 and at every length from 58 to 70, and lost at 48, 52
and 56. Elimination stays as the simpler second method its sums are checked
against. The quad walk on the GPU is slower than elimination at every length
measured (`docs/verification/golay_gpu_2026-12-24/`).
