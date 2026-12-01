#!/bin/bash
# The stock arms through the no-space link (torch.compile's CPU link fails on a path with a space).
O="$(cd "$(dirname "$0")" && pwd)"
REPO="$(git -C "$O" rev-parse --show-toplevel)"
LINK=/tmp/y_exact_nospace
[ -e "$LINK" ] || ln -s "$REPO" "$LINK"
stock() {
  if [ "$(ps -eo args | grep -c -E '[s]teamapps/common|^[s]ober|^[r]oblox')" != 0 ]; then echo "game running, stopping"; exit 3; fi
  t0=$(date +%s)
  cd "$LINK" && env PYTHONUNBUFFERED=1 systemd-run --user --scope -q -p MemoryMax=20G nice "$LINK/venv/bin/python" "$LINK/tools/exact_rl_stock_speed.py" \
    "$LINK/docs/benchmark_data/exact_rl_vs_stock/rtx4070tis_fast2/exact_a.pt" --arms train_compile,train_eager --rounds 2 \
    --record "$O/$1.json" > "$O/$1.log" 2>&1
  echo "$1 exit $? $(( $(date +%s) - t0 )) s"
}
stock stock1 || exit 3
bash $O/arm.sh base3 $O $O/c_base || exit 3
stock stock2 || exit 3
echo done
