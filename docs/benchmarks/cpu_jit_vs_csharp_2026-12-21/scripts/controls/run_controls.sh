#!/bin/bash
# Two runs that must give dropped C# samples. Arguments: REPO CONTROLS_DIR DOTNET10
set -u
repo=$1; c=$2; dotnet10=$3
cd "$repo"
echo "short warmup, no quiet window: $(date -Is)"
python3 tools/benchmark_cpu_jit_fair.py --output "$c/short_warmup" --arms cs10_pgo --repeats 1 \
  --warm-seconds 0.01 --build-dir "$c/mutant_build" --skip-build --dotnet10 "$dotnet10"
echo "one CPU, real harness: $(date -Is)"
python3 tools/benchmark_cpu_jit_fair.py --output "$c/one_cpu" --arms cs10_pgo --repeats 1 \
  --cpus 2 --skip-build --dotnet10 "$dotnet10"
echo "end: $(date -Is)"
