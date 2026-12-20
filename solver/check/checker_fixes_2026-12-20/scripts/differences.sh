#!/bin/sh
# differences.sh SWEEP_OUT: for each program sweep_timing.sh still marks
# DIFFERENT, per way: both exit codes, whether the outputs are the same, and
# the log lines only one compiler printed ("<" old, ">" new), with prover
# times masked and each message cut after its kind.
out="$1"
grep -v "same_but_time\|same_refusal_but_time" "$out/timing_masked.csv" | cut -d, -f1 | sort -u | while read -r rel; do
  name=$(printf '%s' "$rel" | tr '/' '_')
  for way in g m d p; do
    o="$out/work/$name.old"; n="$out/work/$name.new"
    if [ -f "$o/$way.out" ] || [ -f "$n/$way.out" ]; then
      cmp -s "$o/$way.out" "$n/$way.out" && oc=outputs_same || oc=OUTPUTS_DIFFER
    else oc=no_output; fi
    dl=$(diff "$o/$way.log" "$n/$way.log" | grep '^[<>]' | sed -E 's/\x1b\[[0-9;]*m//g; s/[0-9]+\.[0-9]+ s/T s/g; s/(Line [0-9]+: \[[A-Za-z ]+\]).*/\1/' | grep -v 'T s' | sort | uniq -c | sed 's/^ *//' | tr '\n' ';')
    echo "$rel $way exit $(cat $o/$way.rc)/$(cat $n/$way.rc) $oc | $dl"
  done
done
