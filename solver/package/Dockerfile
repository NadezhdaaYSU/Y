# The image the SMT-COMP upload of NamingFeltTooHard is built in.
#
# It is the competition's own run image, pinned by digest (rules 2026: the solver "will be executed
# on a computer that has the same installation as the following docker image"; this digest was
# `latest` on 2026-12-20, Ubuntu 26.04.1, glibc 2.43, clang 21.1.8), plus the Rust toolchain that
# builds the Y compiler. The solver programs are linked statically against this image's glibc,
# which is built for any x86-64 CPU: a static link against a glibc built for newer CPUs copies
# their instructions into the program (CachyOS's x86_64_v4 glibc puts AVX-512 into _IO_init).
FROM registry.gitlab.com/sosy-lab/benchmarking/competition-scripts/user@sha256:4fd5047eab8986d9be041ba0a1ac932fcf87a713bc9006a323a2dfaa458c2ff3

ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:$PATH
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates python3-venv \
 && rm -rf /var/lib/apt/lists/* \
 && curl -sSf https://sh.rustup.rs -o /tmp/rustup.sh \
 && sh /tmp/rustup.sh -y --profile minimal --default-toolchain 1.97.1 --no-modify-path \
 && rm /tmp/rustup.sh \
 && chmod -R a+rwX /opt/cargo /opt/rustup
# z3 proves the solver's @invariant obligations while it is compiled (Y refuses to compile them
# unchecked); 5.0.0 is the version the solver's records were made with.
RUN python3 -m venv /opt/z3 && /opt/z3/bin/pip install --no-cache-dir z3-solver==5.0.0.0
ENV Y_Z3_PATH=/opt/z3/bin/z3
