# Certified cube-and-conquer, and a faster `cdcl` (2026-12-25)

Of `solver/cube.ysu`, `solver/stitch.ysu`, `solver/cnc.py`, `cdcl FORMULA PROOF SETTING CUBES K` and `lrat_check FORMULA PROOF CUBES K` (solver/README.md, "Cube and conquer").
This record holds the timings. Machine: a 4-core Intel Xeon at 2.30 GHz (a cloud machine), one thread per core.
CaDiCaL 1.7.3 (Debian's package). Every UNSAT answer below had every proof checked by `lrat_check`.

## Formulas

pdw(2; 3, t) at n = q + 1, which the published table (Ahmed, Kullmann and Snevily, Discrete Applied Mathematics 174,
2014) says is unsatisfiable: `scripts/pdw_cnf.py n t out.cnf`, without `--reduce`. SHA-256 in the
`raw/after/*.json` files.

## Before and after, t = 19 to 22, 4 pieces at a time

One cube file per formula, made by the new `cube` with N leaves, used by all three. One run of each, one at a time.

- before, old cdcl: a plain driver (`scripts/before.py`; YBIN names the folder of its programs): each piece is the
  formula and the cube's literals written as one CNF, the cover one more; `cdcl` and `lrat_check` as at 0c8df63.
- before, CaDiCaL: the same driver, CaDiCaL conquering (`--lrat --no-binary`).
- after: `cnc.py --cubes N --jobs 4`, with this commit's `cdcl` (setting 2) and `lrat_check ... CUBES K`.

| t | n | N | old cdcl: wall / solving CPU | CaDiCaL: wall / solving CPU | new: wall / solving CPU | old / new wall |
|---|---|---|---|---|---|---|
| 19 | 348 | 400 | 13.4 s / 48.2 s | 9.0 s / 31.9 s | 6.4 s / 20.6 s | 2.1 |
| 20 | 390 | 1,000 | 35.0 s / 126.9 s | 24.0 s / 85.0 s | 19.6 s / 59.4 s | 1.8 |
| 21 | 406 | 1,500 | 119.9 s / 445.5 s | 80.9 s / 293.6 s | 61.3 s / 211.3 s | 2.0 |
| 22 | 464 | 2,500 | 378.3 s / 1,427.1 s | 244.8 s / 901.1 s | 181.4 s / 640.5 s | 2.1 |

The new wall times include making the cubes (0.5 to 7.6 s); the older driver's do not. Checking: new 2.9, 8.1, 21.9,
54.1 CPU s; old cdcl 4.9, 12.4, 32.7, 83.3; CaDiCaL 4.0, 10.3, 28.7, 75.7. Proofs: new 0.26, 0.70, 2.34, 6.60 GB;
old cdcl 0.45, 1.16, 3.72, 10.25 GB; CaDiCaL 0.35, 0.95, 3.26, 9.32 GB. Longest piece: new 0.59, 1.07, 2.99, 8.50 s;
old cdcl 1.88, 2.36, 7.86, 28.22 s. A first run of the new tools, on the build just before its last change, gave 6.9,
20.1, 63.5 and 198.5 s wall.

One proof, t = 19 (`--one-proof`): 11.1 s wall; the stitched proof is 358 MB (the pieces' 262 MB), stitched in 2.6 s
and checked against the formula alone in 1.9 s.

## t = 23, and the number of cubes

t = 23 at n = 508 (`scripts/grow.sh`, `raw/after/t23_c5000.json`): 5,000 cubes, refuted in 733.7 s on 4 cores, 2,676.3 s
of solving, 192.9 s of checking, 25.3 GB of proofs (each deleted once checked), longest piece 18.6 s, cubes made in
15.9 s.

The number of cubes barely changes the solving time: t = 21 with 750, 1,500 and 3,000 cubes, 213.3, 211.3 and 213.1 s
(`raw/after/t21_c*.json`, `new_t21.json`). More cubes only spread the work more evenly (longest piece 5.8, 3.0 and
1.9 s) and cost more to make and to check.

## Estimates from samples, t = 24 to 28 (`raw/estimates/`)

`cnc.py --sample 200 --seed 1 --timeout T` (`scripts/est2.sh`, `scripts/est3.sh`): piece 0 and one piece drawn from each
of 200 equal runs of the cube file, solved and checked; the estimate is piece 0 plus each run's length times its piece's
time, with a 90% interval from neighbouring runs' differences. Not refutations.

| t | n | cubes | estimated solving time | 90% interval | longest piece seen |
|---|---|---|---|---|---|
| 24 | 594 | 20,001 | 8,305 s | 6,339 to 10,272 s | 11.6 s |
| 25 | 608 | 20,000 | 40,058 s | 29,941 to 50,176 s | 31.7 s |
| 26 | 644 | 40,000 | 106,920 s | 82,008 to 131,832 s | 46.8 s |
| 27 | 700 | 50,000 | 795,260 s | 553,455 to 1,037,065 s | 308.4 s |
| 28 | 744 | 100,000 | 2,492,038 s | 2,037,202 to 2,946,875 s | 297.4 s |

No sampled piece had a model or hit the timeout. The t = 28 sample shared the 4 cores with up to two other processes, so
its times may be high by up to a third. The files `t21_*`, `t22_*` and `t23_*` are the earlier check against the full
runs (100 or 200 pieces drawn from all pieces at random, before the draw per run): 167 and 153 s against 211 s (t = 21),
504 and 498 s against 640 s (t = 22), 2,613 and 2,145 s against 2,676 s (t = 23).

## One core, the whole formula, t = 19 at n = 348

| solver | conflicts | time |
|---|---|---|
| cdcl at 0c8df63 | 1,925,764 | 182.3 s |
| this commit, setting 0 | 1,935,508 | 60.2 s |
| this commit, setting 2 | 1,244,283 | 33.6 s (28.4 s in a first run beside nothing else) |

`raw/before/mono_t19.txt` holds the first run (the old solver, and the new one just before its last change),
`raw/after/mono.txt` the second (the final build, setting 0 and 2 run beside each other on two cores).

## The search setting, the 400 cubes of t = 17 at n = 280

Cubes from an earlier cuber written in C++ (400 leaves), not kept here. Total conflicts over the 400
pieces (`scripts/exp1.py`, `raw/after/c17_settings.txt`): setting 0 256,166, setting 1 304,622, setting 2 129,612.
Steps measured on the way, with the old watch lists: always stable, Luby 100, no target phases, no rephasing and no
reason-side bumping 180,336; the same with the tie rule of stable mode reversed (larger index first) 135,799; with
activities started from the formula instead 129,935.

## The watch lists, other formulas

Nine multiplier circuits, "a * b = N" for random primes N of 32 to 34 bits (`check/factor_cnf.py`), setting 0, one
core, `--portable` builds of both (`raw/*/multipliers.txt`): 57.0 s and 919,571 conflicts before, 50.6 s and 913,985
after.

## Scripts

`scripts/timings.sh` (the before runs and the first after runs, in that order), `scripts/final_new.sh` (the after
runs of the table), `scripts/ut.py` (least user time of N runs), `scripts/exp1.py`, `scripts/run.sh` (the
multipliers). They name the programs in `bin/` and `oldbin/` beside them, built with
`target/release/Y solver/NAME.ysu -o bin/NAME`.
