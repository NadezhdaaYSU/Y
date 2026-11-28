#!/bin/bash
# kp.sh NAME OUTDIR: the fast2 dump's 6 training steps on the RTX 4070 Ti with
# fresh compile caches, step 6 profiled (profile_train.py). Run from the Y
# repository root. KP_ENV adds variables, e.g.
#   KP_ENV="Y_EXACT_ATTN_P_KERNEL=0 Y_EXACT_QMM_SUM=0" bash kp.sh off out/
O=${2:-.}
if pgrep -x sober >/dev/null || pgrep -x roblox >/dev/null; then echo "game running, not starting $1"; exit 3; fi
C=$O/cache_$1; rm -rf "$C"; mkdir -p "$C"
t0=$(date +%s)
env Y_EXACT_GEMM=torch Y_EXACT_KV_PACK=inplace Y_EXACT_ATTN=y Y_EXACT_V_INT8=1 PYTHONPATH=python \
  TORCHINDUCTOR_CACHE_DIR=$C/ind TRITON_CACHE_DIR=$C/tri PYTHONUNBUFFERED=1 $KP_ENV \
  nice venv/bin/python docs/benchmarks/exact_rl_train_profile_2026-11-24/profile_train.py \
  docs/benchmark_data/exact_rl_vs_stock/rtx4070tis_fast2/exact_a.pt \
  docs/benchmarks/exact_rl_vs_stock_2026-11-23/rtx4070tis_fast2/exact_a.json --steps 6 \
  --out "$O/$1.txt" > "$O/$1.log" 2>&1
echo "$1 exit $? $(( $(date +%s) - t0 )) s"
grep -E "^step [56]|GPU busy" "$O/$1.txt"
