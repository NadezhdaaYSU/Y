#!/bin/sh
# mbuild.sh <Y> <keep dir> <work dir> <seed dir name>: build the kept twin, keep the clang message
y="$1"; k="$2"; w="$3"; d="$4"
mkdir -p "$w/$d"; cp "$w/profile" "$w/$d/.ysu_hw_profile"; cp "$k/$d/m.ysu" "$w/$d/m.ysu"
(cd "$w/$d" && "$y" m.ysu -o m.bin > build.log 2>&1; echo "$?" > rc)
