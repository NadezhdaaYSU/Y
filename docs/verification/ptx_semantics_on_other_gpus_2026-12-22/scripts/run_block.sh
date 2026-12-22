#!/bin/sh
# The whole check of proofs/PtxBlock.v: run_block.sh OUT [quick], from the
# repository root, after `cargo build --bin Y --example ptx_to_coq`.
#   emits int8 GEMMs of nine shapes and tiles (four with quick) and reads each
#   into Coq, builds the driver from proofs/, writes the cases, then runs them
#   on the GPU three ways (driver JIT, ptxas -O3, ptxas -O0) while Coq's
#   semantics runs them on the CPU, and compares every output byte.  Coq's
#   answers for the GEMMs are also compared with a plain matrix product, and
#   the launches that must be refused are checked.  Exits non-zero on any
#   difference.  JOBS (default 10) CPU processes; Y and PTX_TO_COQ name the
#   two programs.  With KERNELS set, the g*.v files there are used instead and
#   nothing is emitted.
#   SM (default 8.9) is the GPU family to emit for.  To check a GPU elsewhere
#   (other_gpus.sh), PART=prepare stops before the GPU runs, and PART=judge only
#   compares, once the GPU's files are in OUT/cases.
set -eu
sm=${SM:-8.9}
part=${PART:-all}
out=$1
quick=${2:-}
jobs=${JOBS:-10}
here=$(cd "$(dirname "$0")" && pwd)
root=$(pwd)
y=${Y:-$root/target/debug/Y}
to_coq=${PTX_TO_COQ:-$root/target/debug/examples/ptx_to_coq}
mkdir -p "$out/kernels" "$out/cases" "$out/coq"
out=$(cd "$out" && pwd)

# emit NAME M N K [TILE]: a folder of its own with a pinned profile, so no GPU
# is probed and no tuned tile is picked up.
emit() {
  d=$out/kernels/emit_$1
  mkdir -p "$d"
  printf 'SM_VERSION=%s\nCOMPUTE_CAPABILITY=%s\nGPU_NAME=NVIDIA GeForce RTX 4070 Ti SUPER\nSM_COUNT=66\n' "$sm" "$sm" > "$d/.ysu_hw_profile"
  printf '@tile(%s, %s, %s)\nkernel %s(A: GlobalMemory<I8>, B: GlobalMemory<I8>, C: GlobalMemory<I32>) {\n}\n\nfn main() {}\n' "$2" "$3" "$4" "$1" > "$d/g.ysu"
  (cd "$d" && if [ -n "${5:-}" ]; then export Y_INT8_TILE="$5"; else unset Y_INT8_TILE; fi; unset Y_CTA_OVERRIDE; "$y" g.ysu --emit-ptx > emit.log 2>&1)
  "$to_coq" "$1" "$d/g.ptx" > "$out/kernels/$1.v"
}
driver=$out/build/driver_block
judge() {
  for m in jit O3 O0; do
    "$driver" check "$out/cases" "$out/coq" "$m" $quick || status=1
  done
}
if [ "$part" = judge ]; then
  status=0
  judge
  exit $status
fi

if [ -n "${KERNELS:-}" ]; then
  cp "$KERNELS"/g*.v "$out/kernels/"
else
  pids=
  emit g1 64 32 128 & pids="$pids $!"
  emit g2 16 8 32 & pids="$pids $!"
  emit g3 48 24 96 & pids="$pids $!"
  emit g6 64 64 96 64,64,32,2,2,4,4,16 & pids="$pids $!"
  if [ -z "$quick" ]; then
    emit g4 128 136 160 & pids="$pids $!"
    emit g5 128 128 160 128,128,64,2,2,3,2,32 & pids="$pids $!"
    emit g7 64 64 256 64,64,128,2,2,2,4,16 & pids="$pids $!"
    emit g8 64 128 128 64,128,64,2,2,3,3,16 & pids="$pids $!"
    emit g9 32 32 1024 & pids="$pids $!"
  fi
  for p in $pids; do wait "$p"; done
fi

"$here/build_block.sh" proofs "$out/kernels" "$out/build"
# The test kernels name the family the emitted GEMMs were emitted for.
PTX_TARGET=$("$driver" target)
export PTX_TARGET
"$driver" refuse
"$driver" gen "$out/cases" $quick

pids=
i=0
while [ "$i" -lt "$jobs" ]; do
  "$driver" want "$out/cases" "$out/coq" "$i" "$jobs" $quick > "$out/want_$i.log" 2>&1 &
  pids="$pids $!"
  i=$((i + 1))
done
status=0
[ "$part" = prepare ] || python3 "$here/gpu_run.py" "$out/cases" jit,O3,O0 || status=1
for p in $pids; do wait "$p" || status=1; done
cat "$out"/want_*.log
[ "$part" = prepare ] || judge
exit $status
