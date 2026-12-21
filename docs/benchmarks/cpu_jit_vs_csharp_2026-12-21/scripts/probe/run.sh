#!/bin/bash
# Probe: 3 rounds x {old (tiering off, R2R off), default (tiered + dynamic PGO)} x {.NET 8, 10, 11},
# rotating order, two CPUs (2,3) for every run, 1.5 s warmup per kernel, 11 rounds of 32 calls.
P=<probe>
O=$P/runs; mkdir -p $O
games() { echo "sober: $(pgrep -x sober >/dev/null && echo running || echo none), steam: $(pgrep -x steam >/dev/null && echo running || echo none)"; }
echo "start $(date '+%F %T %z') $(games)" > $O/when
configs=(old:net8.0:8.0.428 default:net8.0:8.0.428 old:net10.0:10.0.405 default:net10.0:10.0.405 old:net11.0:11.0.101 default:net11.0:11.0.101)
for round in 1 2 3; do
  for k in 0 1 2 3 4 5; do
    c=${configs[$(( (k + 2 * (round - 1)) % 6 ))]}
    mode=${c%%:*}; rest=${c#*:}; t=${rest%%:*}; v=${rest#*:}
    D=<dotnet>/sdk-$v
    env=(DOTNET_ROOT=$D)
    if [ $mode = old ]; then env+=(DOTNET_TieredCompilation=0 COMPlus_TieredCompilation=0 DOTNET_ReadyToRun=0 COMPlus_ReadyToRun=0); fi
    env+=(DOTNET_JitStdOutFile=$O/jit_${round}_${mode}_$t.txt DOTNET_JitDisasmSummary=1)
    echo "round $round $mode $t begin $(date '+%T') $(games)" >> $O/when
    env "${env[@]}" systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 taskset -c 2,3 $D/dotnet $P/bin_$t/Probe.dll 1.5 11 > $O/out_${round}_${mode}_$t.txt 2>&1
    echo "round $round $mode $t exit $? $(date '+%T')" >> $O/when
  done
done
echo "end $(date '+%F %T %z') $(games)" >> $O/when
