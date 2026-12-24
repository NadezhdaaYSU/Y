#!/bin/sh
# What the GPU searches compile to: the quad walk with each popcount, and
# elimination. shape.sh <variant A folder> <variant B folder> <compiler> <profile> <scratch>
# (the folders hold tools/golay's .ysu files). No PTX is kept.
set -u
A="$1"; B="$2"; Y="$3"; prof="$4"; s="$5"
one() {  # one <label> <folder> <kernel file> <entry>
  rm -rf "$s"; mkdir -p "$s"
  cp "$2"/*.ysu "$s/"; cp "$prof" "$s/.ysu_hw_profile"
  ( cd "$s" || exit 1
    echo "## $1: $3"
    "$Y" "$3" --emit-ptx -o kernel.ptx > emit.log 2>&1; echo "emit-ptx exit $?"
    grep -m1 "^\.version" kernel.ptx; grep -m1 "^\.target" kernel.ptx
    echo "PTX lines: $(wc -l < kernel.ptx)"
    echo "64-bit multiplies (mul.lo.[su]64): $(grep -cE 'mul\.lo\.[su]64' kernel.ptx)"
    echo "popc instructions: $(grep -cE '^\s*popc\.' kernel.ptx)"
    echo "Y arrays declared (.local __y_arr_K): $(grep -cE '^\s*\.local .*__y_arr_' kernel.ptx)"
    echo "other .local declarations (argument buffers of the stop messages): $(grep -E '^\s*\.local' kernel.ptx | grep -vc '__y_arr_')"
    echo "ld.local / st.local (arrays and those buffers): $(grep -cE '^\s*ld\.local' kernel.ptx) / $(grep -cE '^\s*st\.local' kernel.ptx)"
    echo "index checks that can stop (calls of __y_stop_array_index): $(grep -c 'call.*__y_stop_array_index' kernel.ptx)"
    ptxas -arch=sm_89 -O3 -v kernel.ptx -o kernel.cubin 2>&1 | grep -A3 "entry function '$4'" | sed 's/^ptxas info *: //' )
}
echo "# ptxas: $(ptxas --version | tail -1)"
one "quad walk, variant A (the bit trick of ab47d5e)" "$A" golay_hv_gpu.ysu golay_hv
one "quad walk, variant B (popcount_u64)" "$B" golay_hv_gpu.ysu golay_hv
one "elimination (new on the GPU)" "$B" golay_elim_gpu.ysu golay_elim
rm -rf "$s"
