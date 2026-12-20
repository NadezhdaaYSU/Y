#!/bin/bash
# Runs inside the image of solver/package/Dockerfile (solver/package.sh starts it): builds the Y
# compiler from /src (read-only), then bvblast, cdcl and lrat_check with `--static --portable`,
# and writes the upload to /out: NamingFeltTooHard/ and NamingFeltTooHard.tar.gz.
#
# Each program is checked before it is packed: no program interpreter and no dynamic section
# (it needs no shared library: not glibc's, not libX11, not libcuda), no AVX instruction outside
# glibc's CPU-dispatched copies (avx_scan.py), no CUDA or X11 library file name inside.
set -euo pipefail
export CARGO_TARGET_DIR=/work/target
cd /src
cargo build --release --locked --bin Y
Y=/work/target/release/Y
export Y_RUNTIME_C=/src/c_src/runtime.c

b=/work/build
rm -rf "$b"
mkdir -p "$b"
cd "$b"
# A profile that names no GPU, so the compiler probes none; the CPU target is --portable's.
printf 'GPU_NAME=none\n' > .ysu_hw_profile
for s in bvblast cdcl lrat_check; do
    cp "/src/solver/$s.ysu" .
    if ! "$Y" "$s.ysu" --static --portable -O2 -o "$s" > "$s.log" 2>&1; then
        cat "$s.log"
        exit 1
    fi
done

fail=0
for s in bvblast cdcl lrat_check; do
    if readelf -lW "$s" | grep -q INTERP; then echo "CHECK FAILED: $s has a program interpreter"; fail=1; fi
    if readelf -lW "$s" | grep -q DYNAMIC; then echo "CHECK FAILED: $s has a dynamic section"; fail=1; fi
    # A library a static program could still open at run time (dlopen) would be named by its
    # file name. (The headless GUI stub's notice says "libX11 was not available", so the bare
    # word is in every program; its file name is not.)
    for lib in libcuda.so libnvidia libX11.so libGL; do
        if grep -q -a "$lib" "$s"; then echo "CHECK FAILED: $s names $lib"; fail=1; fi
    done
done
if ! python3 -I /src/solver/package/avx_scan.py bvblast cdcl lrat_check; then
    echo "CHECK FAILED: AVX outside glibc's CPU-dispatched functions"
    fail=1
fi
[ "$fail" -eq 0 ] || exit 1

p=/out/NamingFeltTooHard
rm -rf "$p" /out/NamingFeltTooHard.tar.gz
mkdir -p "$p/bin"
cp bvblast cdcl lrat_check "$p/bin/"
cp /src/solver/portfolio.sh /src/solver/package/NamingFeltTooHard "$p/bin/"
chmod 755 "$p/bin/"*
{
    echo "NamingFeltTooHard, built by solver/package.sh"
    echo "sources: ${SRC_ID:-unknown}"
    echo "image: $(sed -n 's/^PRETTY_NAME=//p' /etc/os-release | tr -d '"'), built from the digest in solver/package/Dockerfile"
    echo "glibc: $(ldd --version | head -1)"
    echo "clang: $(clang --version | head -1)"
    echo "rustc: $(rustc --version)"
    echo "Y compiler SHA-256: $(sha256sum "$Y" | cut -d' ' -f1)"
    echo "flags: --static --portable -O2"
    echo "command: bin/NamingFeltTooHard BENCHMARK.smt2"
} > "$p/BUILD.txt"
(cd "$p" && sha256sum bin/* BUILD.txt > SHA256)
tar --sort=name --mtime='2026-01-01 00:00Z' --owner=0 --group=0 --numeric-owner \
    -C /out -cf - NamingFeltTooHard | gzip -n > /out/NamingFeltTooHard.tar.gz
if [ -n "${HOST_UID:-}" ]; then
    chown -R "$HOST_UID:${HOST_GID:-$HOST_UID}" "$p" /out/NamingFeltTooHard.tar.gz
fi
cat "$p/BUILD.txt"
sha256sum /out/NamingFeltTooHard.tar.gz
