#!/bin/bash
# pause.sh STOP|CONT : pause or resume the case run (only processes started from run_all.sh)
P=$(pgrep -f "bash (./)?run_all.sh"); all="$P"; q="$P"; while [ -n "$q" ]; do n=""; for p in $q; do n="$n $(pgrep -P $p)"; done; q=$(echo $n); all="$all $q"; done; kill -$1 $all 2>/dev/null; echo $1 $(echo $all | wc -w)
