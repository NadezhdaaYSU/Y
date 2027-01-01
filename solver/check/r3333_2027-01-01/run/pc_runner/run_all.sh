#!/usr/bin/env bash
# Run or resume the local replay. run_local.py checks for a concurrent instance.
set -eu
cd -- "$(dirname -- "$0")"
exec nice -n 5 python3 -u run_local.py "${1:-24}"
