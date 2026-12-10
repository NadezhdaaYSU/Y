#!/bin/sh
# CNFs of the files the full run missed with the full run's bvblast (BVBLAST), 4 at a time, 8 GB
# each, into cnf/; writes list_screen.txt. Run in the work folder; SMTLIB is the unpacked QF_BV
# library (holding non-incremental/QF_BV/...), unsolved_cdcl.txt a file and its blast time a line.
: "${BVBLAST:?}" "${SMTLIB:?}"
export BVBLAST SMTLIB
mkdir -p cnf
: > list_screen.txt
while read f b; do
  o=$(echo "$f" | sed 's|non-incremental/QF_BV/||; s|/|__|g').cnf
  echo "$o $b" >> list_screen.txt
  echo "$f $o"
done < unsolved_cdcl.txt | xargs -P 4 -L 1 sh -c 'systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 -p OOMPolicy=continue nice -n 10 "$BVBLAST" "$SMTLIB/$0" "cnf/$1" /dev/null >/dev/null 2>&1 || echo "BLAST FAILED $0"'
ls cnf | wc -l
du -sh cnf
