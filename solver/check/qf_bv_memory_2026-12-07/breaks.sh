#!/bin/sh
# One break at a time: solver/cdcl.ysu with one `NAME.free();` line removed,
# then tests/cdcl.rs's memory test. Run from the repository root (Y/), with
# no other edit to solver/cdcl.ysu; it puts the source back at the end.
# Control first: the source of 234ce4a (before the fix) must fail the test.
set -u
T=$(mktemp -d)
cp solver/cdcl.ysu "$T/fixed.ysu"
run() {
  systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 -p OOMPolicy=continue \
    taskset -c "${CPU:-31}" nice -n 15 cargo test -j1 --test cdcl memory_stays 2>&1 \
    | grep -E "^test memory|panicked|not UNSAT" | head -2 | cut -c1-160
}
echo "== HEAD"; git show 234ce4a:solver/cdcl.ysu > solver/cdcl.ysu; run
for m in b nums mark oh on oc ocnt rmark pcl ncl rbuf rlen rpa rpb eheap epos escore etst etouch bocc; do
  echo "== no $m.free()"
  sed -E "/^\s*$m\.free\(\);$/d" "$T/fixed.ysu" > solver/cdcl.ysu
  run
done
cp "$T/fixed.ysu" solver/cdcl.ysu && touch solver/cdcl.ysu && cmp solver/cdcl.ysu "$T/fixed.ysu" && echo restored
rm -rf "$T"
