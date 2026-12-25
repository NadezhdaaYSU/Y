# The Rado numbers of docs/rado_numbers.md, checked again (2026-12-25)

What each file is, and what was run on this branch: a 4-core cloud machine, Xeon 2.3 GHz, 15 GB. The certificates and the
lists of pairs come from runs of the discovery engine the same day; everything below was run again from the files here.

| file | what |
|---|---|
| `two_colour_certificates.jsonl` | 197 class certificates for x1 + ... + xk + c = b·y with two colours, b = 2 to 19 |
| `pairs.txt` | `r b k g`: 866 single k, 816 with two colours (b = 2 to 20) and 50 with three (b = 2 to 6) |
| `recheck.py` | checks both files again (its head says how) |
| `four_colours.py`, `four_colours_k6.txt.xz`, `four_colours_k8.txt.xz` | the four-colour values; for k = 6 and 8 the solutions an incremental search collected, as sets of values |

| check | result | time |
|---|---|---|
| `recheck.py certificates`: both certificate checkers, `cdcl`, `lrat_check`, `rup.py` | 197 of 197 pass | 26 s, 2 at a time |
| `recheck.py pairs`: `cdcl`, `lrat_check`, `rup.py`, every clause a solution, the lower bound's colouring | 863 of 863 pass | about 6 minutes, one at a time beside other work |
| the three pairs that need `--all`: (3, 2, 35), (3, 2, 44), (3, 5, 29) | not run again here | in the earlier runs: k = 44 took 91 minutes, (5, 29) has 7,077,819 clauses |
| `four_colours.py` 3, 4, 5, 6 | all four pass | 1, 1, 6 and 5 minutes, 2 pieces at a time |
| `four_colours.py 8` | its lower bound and its 116,093 sets were checked again, its refutation was not | about 6 hours of solving in the earlier run |
| `tools/rado_lean/build.py WORK --jobs 1`, Lean 4.36.0 | 25 class and one-k theorems, then `R3`, `B2`, `B2full`: all accepted; 110 modules replayed by `leanchecker`; axioms only `propext`, `Classical.choice`, `Quot.sound` | 70 minutes, beside other work |
| `tools/rado_lean/controls.py WORK` | seven changed files refused, the three unchanged ones pass | 26 s |

In the earlier runs the four-colour pieces were refuted by CaDiCaL and checked by `lrat_check`; here by Y's `cdcl`. For
k = 8 the earlier run used two formulas: its first list lacked solutions that two of the 300 pieces need, so 1,845 more were
added; the list here is the longer one, which contains the first.

**(b, k) = (3, 8), three colours: searched, not certified.** For t = 108 (x1 + ... + x8 + 103 = 3y) three SAT solvers agree that
1, ..., 424 has no good colouring and 1, ..., 423 has one, from 37,237 sets of values each checked to hold a solution. No proof
was kept. The formula would give 425.
