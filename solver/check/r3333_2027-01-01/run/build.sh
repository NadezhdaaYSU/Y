#!/bin/bash
# build.sh : build the five programs of the run. Needs g++, OCaml 4.14 (ocamlfind), CaDiCaL with LRAT output (1.7.3 used), bc, xz, Rust, z3 on the PATH, and Y at $Y, by default this repository (commit 8bdc4c3 was used in December 2026).
set -e; cd "$(dirname "$0")"; Y=${Y:-../../../..}
g++ -O2 -o trim2 src/trim2.cpp
T=$(mktemp -d); cp src/*.ml $T/; (cd $T && ocamlfind ocamlopt -w -a -inline 200 fast_core.ml driver16.ml -o rq16 && ocamlfind ocamlopt -w -a -inline 200 bal_core.ml driverB.ml -o rqb); cp $T/rq16 $T/rqb .
if [ ! -x y_lrat_check ] || [ ! -x y_cdcl ]; then (cd "$Y" && cargo build --release); for t in cdcl lrat_check; do "$Y/target/release/Y" "$Y/solver/$t.ysu" -o y_$t; done; fi
cadical --version; echo built
