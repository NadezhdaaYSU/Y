#!/bin/bash
# Training only on the fast2 dump: Y (HEAD), Y with the Triton norm, stock bf16 (compiled, eager).
# Warm-ups with fresh caches first (not counted), then interleaved.
O="$(cd "$(dirname "$0")" && pwd)"
A=$O/arm.sh
cd "$(git -C "$O" rev-parse --show-toplevel)"
stock() {
  if [ "$(ps -eo args | grep -c -E '[s]teamapps/common|^[s]ober|^[r]oblox')" != 0 ]; then echo "game running, stopping"; exit 3; fi
  t0=$(date +%s)
  env PYTHONUNBUFFERED=1 systemd-run --user --scope -q -p MemoryMax=20G nice venv/bin/python tools/exact_rl_stock_speed.py \
    docs/benchmark_data/exact_rl_vs_stock/rtx4070tis_fast2/exact_a.pt --arms train_compile,train_eager --rounds 2 \
    --record "$O/$1.json" > "$O/$1.log" 2>&1
  echo "$1 exit $? $(( $(date +%s) - t0 )) s"
}
bash $A warm_base $O $O/c_base fresh || exit 3
bash $A warm_norm $O $O/c_norm fresh Y_EXACT_NORM=triton || exit 3
stock stock1 || exit 3
bash $A base1 $O $O/c_base || exit 3
bash $A norm1 $O $O/c_norm Y_EXACT_NORM=triton || exit 3
stock stock2 || exit 3
bash $A norm2 $O $O/c_norm Y_EXACT_NORM=triton || exit 3
bash $A base2 $O $O/c_base || exit 3
echo done
