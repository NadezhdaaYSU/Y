#!/bin/bash
# arm.sh NAME OUTDIR CACHE [fresh] [EXTRA_ENV...]: profile_train on the fast2 dump with the repo's
# python/ (printed by profile_train_ab.py), 10 steps, compile cache CACHE, plus EXTRA_ENV.
N=$1; O=$2; PKG=$3; C=$4; shift 4
F=""; if [ "${1:-}" = fresh ]; then F=1; shift; fi
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
T=docs/claude-history/handoff_2026-11-30/tools
if [ "$(ps -eo args | grep -c -E '[s]teamapps/common|^[s]ober|^[r]oblox')" != 0 ]; then echo "game running, not starting $N"; exit 3; fi
if [ -n "$F" ] && [ -e "$C" ]; then echo "$C exists: a fresh run needs a new cache folder"; exit 4; fi; mkdir -p "$C"
t0=$(date +%s)
env Y_EXACT_GEMM=torch Y_EXACT_KV_PACK=inplace Y_EXACT_ATTN=y Y_EXACT_V_INT8=1 AB_PKG="$PKG" "$@" \
  Y_LIB_PATH="$PWD/target/release/liby.so" \
  TORCHINDUCTOR_CACHE_DIR=$C/ind TRITON_CACHE_DIR=$C/tri PYTHONUNBUFFERED=1 \
  systemd-run --user --scope -q -p MemoryMax=20G nice venv/bin/python $T/profile_train_ab.py \
  docs/benchmark_data/exact_rl_vs_stock/rtx4070tis_fast2/exact_a.pt \
  docs/benchmarks/exact_rl_vs_stock_2026-11-23/rtx4070tis_fast2/exact_a.json --steps 10 \
  --out "$O/$N.txt" > "$O/$N.log" 2>&1
echo "$N exit $? $(( $(date +%s) - t0 )) s, $(grep -m1 'y_lang from' "$O/$N.log")"
grep -E "^step|GPU busy" "$O/$N.txt" | tr '\n' ' ' | sed 's/, [0-9]* tokens, mismatch 0, p(target) the record//g'; echo
