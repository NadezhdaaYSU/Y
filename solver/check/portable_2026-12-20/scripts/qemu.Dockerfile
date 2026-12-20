# x86-64 CPUs without AVX-512 (and without AVX), emulated in user mode by QEMU, for running the
# SMT-COMP upload where this machine's AVX-512 is absent. libx11-6 is there so that the old,
# dynamically linked build fails only for the CPU, not for a missing library.
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends qemu-user libx11-6 && rm -rf /var/lib/apt/lists/*
