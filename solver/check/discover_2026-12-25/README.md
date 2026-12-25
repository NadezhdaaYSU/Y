# Runs of the discovery engine (2026-12-25, a 4-core cloud machine)

`a1b1r3/`: `tools/discover/discover.py 1 1 3 --k 2 7 --cmax 5 --M 6` from scratch, 911 s. The family x1 + ... + xk + c = y
with 3 colours, no formula given: every k = 2..7 proved, U/g = k^2 + 3k + 3 fitted on k = 2..6 and predicting k = 7,
certificates for the six classes of k mod 6 (`certificates/`, each accepted by tools/param/check_cert.py,
tools/param/check_cert_b.py, Y's lrat_check and rup.py), so R = 1 + (k - 1 + c)(k^2 + 3k + 3) for every k >= 2 and every c
with g(k) | k - 1 + c. `summary.md` is what the engine printed; OUT stands for the run's folder. The per-k proofs (LRAT) are
not kept here; the run makes them again.

`pdw3/`: `tools/discover/vdw.py --k 3 --t 3 22 --palindromic --hold 3 --cnc-from 170 --cubes 1000` (t = 3..18 first,
then resumed to 21 and to 22): pdw(2; 3, t) for t = 3..22 with four checked answers per t, equal to the published table
of Ahmed, Kullmann and Snevily (2014); t = 22, (444, 463), took 1,432 s. `results.json` holds the colourings; the refutations are made again by a new run.

`a1b2r3/`: `tools/discover/discover.py 1 2 3 --k 4 16 --cmax 8 --M 12` (fresh, 724 s, then resumed once, 48 s, after the
last setting was added). The family x1 + ... + xk + c = 2y: k = 4 and 6..10, 12..16 proved (k = 5 and 11 need c up to 21
for their class of c, beyond --cmax 8), U/g = (k^2 + 2k + 8)/8 fitted on the others and predicting k = 16, certificates for
9 of the 12 classes of k mod 12 (`certificates/`; none found for 5, 8 and 11), first k
not covered: 17. So the engine says PROVED for the k listed and CONJECTURED for all k.

`w3/`: `tools/discover/vdw.py --k 3 --t 3 16 --hold 3` (stopped after t = 11, then resumed with `--t 3 14 --cnc-from 100
--cubes 1000`): w(2; 3, t) for t = 3..14 = 9, 18, 22, 32, 46, 58, 77, 97, 114, 135, 160, 186, each with a checked colouring
at w - 1 and a refutation at w, equal to the exact values of Ahmed, Kullmann and Snevily (arXiv:1102.5433). t = 12, 13, 14
took 138 s, 387 s and 964 s on the 4 cores.

`a1b3r2/`: `tools/discover/discover.py 1 3 2 --k 3 16 --cmax 20 --M 6` (137 s). A third family, two colours,
x1 + ... + xk + c = 3y: every k = 3..16 proved, U/g = (k + 3)/9 fitted on k = 3..15 and predicting k = 16, each k with
the least g that a separate computation gives (6 when 3 | k, but 3 at k = 6; else 9 for even k and 18 for odd k). Step 8 needs 3 colours, so the engine stops at the per-k proofs: PROVED for k = 3..16 only.
