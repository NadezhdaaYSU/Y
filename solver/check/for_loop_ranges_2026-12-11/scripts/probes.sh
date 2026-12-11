#!/bin/sh
# probes.sh <old Y> <new Y> <probes dir> <out dir>
# Each probe, with each compiler, from a folder holding a pinned profile
# (profile.txt beside this script): the build's messages, the program's
# output and exit code, and the index, bounds and vector facts of
# --emit-guarantees. unverified_step runs with Y_ALLOW_UNVERIFIED_INVARIANTS=1.
# dead_tile has no backend (no backend lowers a tile): its table only.
old="$1"; new="$2"; probes="$3"; out="$4"; here=$(dirname "$0")
mkdir -p "$out"
for p in "$probes"/*.ysu; do
  name=$(basename "$p" .ysu)
  for v in old new; do
    b="$old"; [ "$v" = new ] && b="$new"
    w="$out/$name.$v"; mkdir -p "$w"; cp "$here/profile.txt" "$w/.ysu_hw_profile"; cp "$p" "$w/prog.ysu"
    env=""; [ "$name" = unverified_step ] && env="Y_ALLOW_UNVERIFIED_INVARIANTS=1"
    {
      echo "## $name, $v compiler"
      if [ "$name" != dead_tile ]; then
        (cd "$w" && env $env "$b" prog.ysu -o prog.bin > build.log 2>&1; echo "build exit $?")
        grep -a "Warning\|Error\|error" "$w/build.log" | sed 's/\x1b\[[0-9;]*m//g'
        if [ -x "$w/prog.bin" ]; then
          (cd "$w" && timeout 10 ./prog.bin > run.log 2>&1; echo "run exit $?")
          echo "run output: $(cat "$w/run.log")"
        fi
      fi
      (cd "$w" && env $env "$b" prog.ysu --emit-guarantees -o g.json > g.log 2>&1)
      [ -f "$w/g.json" ] && python3 -c "
import json, sys
for x in json.load(open(sys.argv[1]))['facts']:
    if x['kind'] in ('index', 'bounds', 'vec_facts'):
        print('fact line %d %s %s: %s' % (x['line'], x['what'], x['status'], x['detail']))" "$w/g.json"
      echo
    } >> "$out/probes.txt"
  done
done
