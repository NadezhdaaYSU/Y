#!/bin/sh
# The proof report of each of the solver's three programs, twice, from the
# repository root (Y built with `cargo build --release`). Writes
# raw/solver_reports/<name>.txt: the lines from "Proofs of loop invariants"
# to the end of the list. The two runs must be byte for byte the same.
set -e
out="$1"; mkdir -p "$out"
for f in lrat_check cdcl bvblast; do
  for k in 1 2; do
    target/release/Y "solver/$f.ysu" -o "$out/$f.bin" --explain-proofs > "$out/$f.full$k" 2>&1
    sed -n '/^Proofs of loop/,/Bank Conflicts/p' "$out/$f.full$k" | grep -v Bank > "$out/$f.rep$k"
  done
  cmp "$out/$f.rep1" "$out/$f.rep2"
  cp "$out/$f.rep1" "$out/$f.txt"
  printf '%s: %s; empty %s; by itself on entry %s; undecided %s; warnings %s\n' "$f" \
    "$(head -1 "$out/$f.txt")" "$(grep -c 'EMPTY PROOF' "$out/$f.txt" || true)" \
    "$(grep -c '  on entry: proved; holds for every value' "$out/$f.txt" || true)" \
    "$(grep -c 'not decided' "$out/$f.txt" || true)" "$(grep -c '^\[Warning\]' "$out/$f.full1" || true)"
done
