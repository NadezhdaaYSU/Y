#!/bin/sh
# to_record.sh <campaign dir> <record campaigns dir> <name> [seeds to keep...]
# Copies a fuzz run's report, times and findings CSV, and the kept files of the
# named seeds, with scratch paths replaced by <scratch>.
src="$1"; dst="$2/$3"; shift 3
mkdir -p "$dst"
clean() { sed -e 's#/tmp/y_pinned_[A-Za-z0-9_]*#<scratch>#g' -e 's#/tmp/claude-[^ "]*#<scratch>#g'; }
clean < "$src/log" > "$dst/log"
cp "$src/when" "$dst/when"
python3 -I "$(dirname "$0")/findings.py" "$dst/log" "$dst/findings.csv" > "$dst/findings_count.txt"
for s in "$@"; do
  mkdir -p "$dst/seed_$s"
  for f in "$src/keep/seed_$s"/*; do clean < "$f" > "$dst/seed_$s/$(basename "$f")"; done
done
