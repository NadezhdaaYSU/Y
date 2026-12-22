#!/bin/sh
# The checks of run.sh and run_block.sh for a GPU in another machine.
#
#   other_gpus.sh prepare OUT SM ARCH   here, from the repository root
#       everything but the GPU's part, for GPU family SM (7.5, 8.0, 8.6, 8.9,
#       9.0, 10.0, 10.3, 12.0) with cubins for ptxas -arch=ARCH: OUT/job is
#       what the other machine needs.  7.5 gets exact_pv only (its int8 GEMM is
#       another kernel, outside PtxBlock.v).
#   python3 on_gpu.py JOB SECONDS SECONDS        there
#       runs it (gpu_run.py, gpu_repeat.py) and leaves JOB/result.tar
#   other_gpus.sh judge OUT RESULT      here
#       unpacks what came back and compares it with Coq's answers.
# The caller caps memory (systemd-run).  JOBS (default 10) CPU processes.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(pwd)
what=$1
out=$2
jobs=${JOBS:-10}
y=${Y:-$root/target/debug/Y}

case $what in
prepare)
  SM=$3
  arch=$4
  mkdir -p "$out/emit_pv" "$out/job"
  out=$(cd "$out" && pwd)
  # exact_pv for this family, from the compiler: its first two lines are the
  # target, and the whole file must be what Coq prints for it.
  printf 'SM_VERSION=%s\nCOMPUTE_CAPABILITY=%s\nGPU_NAME=NVIDIA GeForce RTX 4070 Ti SUPER\nSM_COUNT=66\n' "$SM" "$SM" > "$out/emit_pv/.ysu_hw_profile"
  cp tests/exact_pv.ysu "$out/emit_pv/exact_pv.ysu"
  (cd "$out/emit_pv" && "$y" exact_pv.ysu --emit-ptx > emit.log 2>&1)
  PTX_TARGET=$(awk '/^\.version/ {v=$2} /^\.target/ {print $2, v; exit}' "$out/emit_pv/exact_pv.ptx")
  export PTX_TARGET
  PART=prepare "$here/run.sh" "$out/pv"
  "$out/pv/build/driver" print-exact-pv | cmp - "$out/emit_pv/exact_pv.ptx"
  echo "exact_pv for $PTX_TARGET: the compiler's bytes are the ones Coq prints"
  JOBS=$jobs "$here/cubins.sh" "$out/pv/cases" "$arch"
  parts=pv/cases
  if [ "$SM" != 7.5 ]; then
    SM=$SM PART=prepare JOBS=$jobs "$here/run_block.sh" "$out/block"
    [ "$("$out/block/build/driver_block" target)" = "$PTX_TARGET" ]
    JOBS=$jobs "$here/cubins.sh" "$out/block/cases" "$arch"
    mkdir -p "$out/block/races"
    pids=
    i=0
    while [ "$i" -lt "$jobs" ]; do
      "$out/block/build/driver_block" races "$out/block/races" "$i" "$jobs" & pids="$pids $!"
      i=$((i + 1))
    done
    for p in $pids; do wait "$p"; done
    echo "$(ls "$out/block/races" | grep -c '\.json$') kernels to launch many times"
    parts="$parts block/cases block/races"
  fi
  # The user and the folders of this machine stay out of the archive.
  (cd "$out" && tar --owner=0 --group=0 --numeric-owner --exclude='*.digest' -cf - $parts | gzip -1 > job/cases.tar.gz)
  cp "$here/gpu_run.py" "$here/gpu_repeat.py" "$here/on_gpu.py" "$out/job/"
  ;;
judge)
  result=$(cd "$(dirname "$3")" && pwd)/$(basename "$3")
  (cd "$out" && tar -xf "$result")
  status=0
  PTX_TARGET=$(awk '/^\.version/ {v=$2} /^\.target/ {print $2, v; exit}' "$out/emit_pv/exact_pv.ptx")
  export PTX_TARGET
  echo "exact_pv and its instructions (PtxSubset.v)"
  PART=judge "$here/run.sh" "$out/pv" || status=1
  if [ -d "$out/block" ]; then
    echo "the int8 GEMM and its instructions (PtxBlock.v)"
    PART=judge "$here/run_block.sh" "$out/block" || status=1
  fi
  exit $status
  ;;
*)
  sed -n '2,17p' "$0"
  exit 2
  ;;
esac
