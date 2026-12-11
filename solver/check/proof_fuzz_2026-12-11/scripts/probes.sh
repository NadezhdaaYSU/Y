#!/bin/sh
# probes.sh <old Y> <new Y> <probes dir> <out dir>
# Each probe, with each compiler, from a folder holding a pinned profile
# (profile.txt beside this script, so nothing is probed on the GPU).
# A kernel_* probe: --emit-ptx, and the lines that load, add and compare.
# Any other: the build's messages, the native program's output and exit
# code, the same under --jit, and the index facts of --emit-guarantees.
# narrow_forms and u8_literal_values: also the function g of --emit-cpu.
# fuzz_101997_*: the fuzzer's program and twin from seed 101997; main makes
# call c when given c arguments, and call 2 is the one that differed.
old="$1"; new="$2"; probes="$3"; out="$4"; here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
strip() { sed 's/\x1b\[[0-9;]*m//g'; }
for p in "$probes"/*.ysu; do
  name=$(basename "$p" .ysu)
  for v in old new; do
    b="$old"; [ "$v" = new ] && b="$new"
    w="$out/$name.$v"; rm -rf "$w"; mkdir -p "$w"; cp "$here/profile.txt" "$w/.ysu_hw_profile"; cp "$p" "$w/prog.ysu"
    {
      echo "## $name, $v compiler"
      case "$name" in
      kernel_*)
        (cd "$w" && "$b" prog.ysu --emit-ptx -o prog.ptx > build.log 2>&1; echo "emit-ptx exit $?")
        grep -a "Error\|error\|\[!\]" "$w/build.log" | strip
        [ -f "$w/prog.ptx" ] && grep -E "ld\.param|add\.|setp\.eq|setp\.gt|setp\.lt" "$w/prog.ptx" | sed 's/^ *//'
        ;;
      *)
        args=""; case "$name" in fuzz_101997_*) args="x x";; esac
        (cd "$w" && "$b" prog.ysu -o prog.bin > build.log 2>&1; echo "build exit $?")
        grep -a "Warning\|Error\|error\|\[!\]" "$w/build.log" | strip
        if [ -x "$w/prog.bin" ]; then
          (cd "$w" && timeout 10 ./prog.bin $args > run.log 2>&1; echo "run exit $?")
          echo "run output:"; cat "$w/run.log"
        fi
        if [ -z "$args" ]; then
          (cd "$w" && timeout 60 "$b" prog.ysu --jit > jit.log 2>&1; echo "jit exit $?")
          echo "jit output:"; sed -n '/Running main/,$p' "$w/jit.log" | tail -n +2 | strip
        fi
        (cd "$w" && "$b" prog.ysu --emit-guarantees -o g.json > g.log 2>&1)
        [ -f "$w/g.json" ] && python3 -c "
import json, sys
for x in json.load(open(sys.argv[1]))['facts']:
    if x['kind'] == 'index':
        print('fact line %d %s %s' % (x['line'], x['what'], x['status']))" "$w/g.json"
        case "$name" in narrow_forms|u8_literal_values)
          (cd "$w" && "$b" prog.ysu --emit-cpu > cpu.log 2>&1)
          echo "emit-cpu:"; sed -n '/^pub fn g/,/^}/p' "$w/cpu.log";;
        esac
        ;;
      esac
      echo
    } >> "$out/probes.txt"
  done
done
