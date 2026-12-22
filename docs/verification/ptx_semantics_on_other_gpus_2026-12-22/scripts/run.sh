#!/bin/sh
# The whole check: run.sh OUT [quick], from the repository root.
#   builds the driver from proofs/, writes the cases, runs them on the GPU
#   three ways (driver JIT, ptxas -O3, ptxas -O0) and compares each with
#   Coq's semantics.  Exits non-zero if any case differs or is refused.
#   To check a GPU elsewhere (other_gpus.sh), PART=prepare stops before the GPU
#   runs and PART=judge only compares.  PTX_TARGET names its family.
set -eu
out=$1
quick=${2:-}
part=${PART:-all}
here=$(cd "$(dirname "$0")" && pwd)
if [ "$part" != judge ]; then
  "$here/build.sh" proofs "$out/build"
  mkdir -p "$out/cases"
  "$out/build/driver" gen "$out/cases" $quick
fi
[ "$part" != prepare ] || exit 0
[ "$part" = judge ] || python3 "$here/gpu_run.py" "$out/cases" jit,O3,O0
# Each mode's check runs Coq's semantics again, so the three run side by side.
pids=
for m in jit O3 O0; do
  "$out/build/driver" check "$out/cases" "$m" $quick > "$out/check_$m.log" 2>&1 & pids="$pids $!"
done
status=0
for p in $pids; do wait "$p" || status=1; done
cat "$out"/check_jit.log "$out"/check_O3.log "$out"/check_O0.log
exit $status
