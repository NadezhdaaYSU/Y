#!/bin/bash
# Build NamingFeltTooHard's SMT-COMP upload:
#
#     solver/package.sh OUT_DIR
#
# Writes OUT_DIR/NamingFeltTooHard/ (bin/NamingFeltTooHard, bin/portfolio.sh, bin/bvblast,
# bin/cdcl, bin/lrat_check, BUILD.txt, SHA256) and OUT_DIR/NamingFeltTooHard.tar.gz.
#
# Everything is built inside the competition's own run image (solver/package/Dockerfile) from the
# sources of this folder: the Y compiler first, then the three programs with `--static --portable`.
# So the programs need no shared library, no GPU, no display and no hardware profile, and run on
# any x86-64 CPU (solver/package/build.sh checks each one). Needs Docker and the network for the
# image's first build (the image, rustup, the crates); the run itself is offline.
set -euo pipefail
if [ $# -ne 1 ]; then
    echo "usage: $0 OUT_DIR" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
mkdir -p "$1"
out=$(cd "$1" && pwd)
# The sources the upload is built from: the commit and a hash of every tracked source file as it is
# now. The records in solver/check/ are left out, so that a record can name the upload it measured.
src_id="unknown"
if git -C "$repo" rev-parse HEAD > /dev/null 2>&1; then
    tree=$(cd "$repo" && git ls-files -z src crates c_src solver Cargo.toml Cargo.lock build.rs \
        ':(exclude)solver/check' | xargs -0 sha256sum | sha256sum | cut -c1-16)
    src_id="commit $(git -C "$repo" rev-parse --short=12 HEAD), tracked sources $tree"
fi
docker build -t ntfh-build "$here/package"
docker run --rm --memory 16g --memory-swap 16g \
    -e SRC_ID="$src_id" -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
    -v "$repo:/src:ro" -v "$out:/out" \
    -v ntfh-cargo-registry:/opt/cargo/registry -v ntfh-target:/work/target \
    ntfh-build bash /src/solver/package/build.sh
