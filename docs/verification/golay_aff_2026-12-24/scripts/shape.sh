#!/bin/sh
# What the two GPU searches compile to: elimination and the affine search.
# shape.sh <folder with tools/golay's .ysu files> <compiler> <profile> <scratch>
# No PTX is kept.
set -u
G="$1"; Y="$2"; prof="$3"; s="$4"
one() {  # one <label> <kernel file> <entry>
  rm -rf "$s"; mkdir -p "$s"
  cp "$G"/*.ysu "$s/"; cp "$prof" "$s/.ysu_hw_profile"
  ( cd "$s" || exit 1
    echo "## $1: $2"
    "$Y" "$2" --emit-ptx -o kernel.ptx > emit.log 2>&1; echo "emit-ptx exit $?"
    grep -m1 "^\.version" kernel.ptx; grep -m1 "^\.target" kernel.ptx
    echo "PTX lines: $(wc -l < kernel.ptx)"
    echo "popc instructions: $(grep -cE '^\s*popc\.' kernel.ptx)"
    echo "Y arrays declared (.local __y_arr_K): $(grep -cE '^\s*\.local .*__y_arr_' kernel.ptx)"
    echo "ld.local / st.local: $(grep -cE '^\s*ld\.local' kernel.ptx) / $(grep -cE '^\s*st\.local' kernel.ptx)"
    echo "index checks that can stop (calls of __y_stop_array_index): $(grep -c 'call.*__y_stop_array_index' kernel.ptx)"
    ptxas -arch=sm_89 -O3 -v kernel.ptx -o kernel.cubin 2>&1 | grep -A3 "entry function '$3'" | sed 's/^ptxas info *: //' )
}
echo "# ptxas: $(ptxas --version | tail -1)"
one "elimination" golay_elim_gpu.ysu golay_elim
one "affine search (new)" golay_aff_gpu.ysu golay_aff
rm -rf "$s"
