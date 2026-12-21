#!/bin/sh
# The whole check: run.sh OUT [quick], from the repository root.
#   builds the driver from proofs/, writes the cases, runs them on the GPU
#   three ways (driver JIT, ptxas -O3, ptxas -O0) and compares each with
#   Coq's semantics.  Exits non-zero if any case differs or is refused.
set -eu
out=$1
quick=${2:-}
here=$(cd "$(dirname "$0")" && pwd)
"$here/build.sh" proofs "$out/build"
mkdir -p "$out/cases"
"$out/build/driver" gen "$out/cases" $quick
python3 "$here/gpu_run.py" "$out/cases" jit,O3,O0
status=0
for m in jit O3 O0; do
  "$out/build/driver" check "$out/cases" "$m" $quick || status=1
done
exit $status
