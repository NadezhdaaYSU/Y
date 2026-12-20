# The SMT-COMP upload: NamingFeltTooHard where the competition runs it, 2026-12-20

The 2026 entry of NamingFeltTooHard (the solver in `solver/`) did not run in
the competition: its programs needed libX11 and glibc 2.34, and were built
for this machine's CPU. On 2026-12-16 the user decided the next job: make
the solver's programs portable (no libX11, nothing that needs a new glibc)
and test the exact upload in a clean container with no GPU. This record
says what was wrong, what changed, how it was tested, what was broken on
purpose to test the tests, and what was measured. `solver/README.md`
("The SMT-COMP upload") is the short version for users.

Machine: AMD Ryzen 9 9950X (Zen 5, with AVX-512), 46 GB, Linux
7.3.6-2-cachyos, glibc 2.44, clang 23.1.5, rustc 1.97.1, Docker 29.10.1.
The competition's image, pinned by its digest in `solver/package/Dockerfile`:
`registry.gitlab.com/sosy-lab/benchmarking/competition-scripts/user@sha256:4fd5047eab8986d9be041ba0a1ac932fcf87a713bc9006a323a2dfaa458c2ff3`
(Ubuntu 26.04.1, glibc 2.43, bash 5.3.9, clang 21.1.8). Problems: the
2,540 QF_BV files of SMT-LIB; the four lists measured are in `raw/lists/`,
made by `scripts/make_lists.py` from the table of the full run of 0cf0420
(2026-12-09, not in the repository), which rebuilds them byte for byte.

## What the competition runs

From the SMT-COMP 2026 rules and the image itself: an archive with a
precompiled executable ("statically linked is preferable"), run by
BenchExec in that image on machines with a Xeon E3-1230 v5 (Skylake: AVX2,
no AVX-512), 4 cores and 20 minutes a problem. The file system is read-only
with a writable layer in RAM that counts against the memory limit. There is
no GPU and no display. The benchmark is the only argument, and the answer
goes to standard output. (The rules' page names Ubuntu 24.04; the image is
26.04.1.)

## Before

The three programs built here by 4dbf7d4's compiler, with its default
flags (`raw/before/`):

| | needs | built for | AVX-512 registers in its own code |
|---|---|---|---|
| bvblast | libm, libX11, libc; GLIBC_2.34 | znver5 (this CPU) | zmm 138 times, mask registers 39 |
| cdcl | the same | the same | zmm 86, mask registers 47 |
| lrat_check | the same | the same | zmm 13 |

- In `almalinux:8` and `busybox` they did not start (`libX11.so.6: cannot
  open shared object file`, exit 127). In the competition image they started
  on this CPU, because that image has libX11 and glibc 2.43.
- On an emulated CPU without AVX-512 the system loader refuses them before
  they start: their ELF note says "x86 ISA needed: ... x86-64-v4" (from
  CachyOS's own libraries) and glibc's loader prints "CPU ISA level is
  lower than required" (exit 127; `raw/cpu/`). So on the competition's
  machines they would not have run at all.

Why: every program was linked with `-lX11` on a machine that has libX11,
whether it drew anything or not (the ShadowPlay GUI surface of
`c_src/shadowplay_gui.h`); the LLVM backend builds for the CPU it runs on;
and nothing linked statically.

## What changed

1. **libX11 only for a program that draws.** `GUI_SYMBOLS` in
   `src/llvm_emitter.rs` lists the 18 functions of the GUI surface, and
   `gui_calls()` the ones a program calls and does not define. A program
   calling none is linked with `-DY_NO_X11` (the header's stubs) and no
   libX11; one that calls one is linked with `-lX11` as before, falling back
   to the stubs with the old message where libX11 is missing.
2. **`--static`** links with `clang -static`: no program interpreter, no
   shared library. Refused for a program that calls the GUI surface (libX11
   is a shared library), beside `--jit`, beside every `--emit-*` and for
   circom input, each by name.
3. **`--portable` covers every path.** The exact `@ZeroDrift` GEMM chose
   `vpdpwssd` (AVX-512 VNNI) by asking the live CPU itself
   (`plan_exact_gemm`), so a `--portable` build on this machine still had
   it. It now asks the target (`exact_gemm_plan`: no AVX-512, no `vpdpwssd`,
   and the report says why; the scalar lowering is exact too). The target's
   AVX-512 flag was set only after the function bodies were emitted, so the
   first version of that check turned the fast path off on every machine;
   the test's control (`vpdpwssd` present without `--portable` on a VNNI
   machine) found it, and the flag is now set before the bodies.
4. **`solver/package.sh`** builds the upload in the competition's image:
   the Y compiler (`cargo build --release --locked`), then the three
   programs with `--static --portable -O2` and `GPU_NAME=none` as the
   hardware profile; then it checks them (no program interpreter, no dynamic
   section, no name of a GPU or X11 library, AVX only in glibc's
   CPU-dispatched functions: `solver/package/avx_scan.py`), and packs `bin/`,
   `BUILD.txt` and `SHA256` into a tar.gz with fixed owners, dates and order.
   z3 (5.0.0.0, from PyPI, in a venv in the build image) proves the
   programs' loop invariants while they are built.
5. **The command, `bin/NamingFeltTooHard`**, runs `portfolio.sh` in a new
   folder under `$TMPDIR` (or `/tmp`), removed at the end, prints `sat`,
   `unsat` or `unknown`, exits 0, and writes the portfolio's exit code to
   standard error. A bash older than 5.1 or a missing program: the reason on
   standard error, nothing on standard output, exit 2.
6. **`NTFH_PROOFS=off`** in `portfolio.sh` sends each copy's proof to
   `/dev/null` (`winner.txt` then names `-`); the command sets it. Proofs stay
   on by default, and any value but `on`, `off` or nothing is refused.

## Decisions

- **Static, not an old glibc.** A static program needs no C library where it
  runs, and the rules prefer it. (Stage 6 used a glibc 2.28 build of the
  compiler for another purpose; linking the solver against an old glibc would
  still need libc and libm where it runs.)
- **Built in the competition's image, not here.** A static program carries
  the C library it was linked with. CachyOS's glibc is built for x86_64_v4:
  linked here with `--static --portable`, the programs' own code had no AVX,
  but 242 of glibc's functions did, outside its CPU dispatch, `_IO_init`
  among them (`vmovdqu64 %zmm0`; `raw/before/static_linked_here.txt`). The
  image's glibc is built for any x86-64 CPU and has AVX only in the
  dispatched copies of its string functions (69 functions), which it picks
  only on a CPU that has it.
- **`@require` still asks this machine under `--portable`.** `require.rs`
  reads the live CPU on purpose and `tests/require_is_enforced.rs` pins it,
  so it was left alone and listed in `docs/known_issues.md`.
- **Proofs off only in the competition's command** (below, "The work
  folder"). Everywhere else proofs stay on.
- **The records are left out of `BUILD.txt`'s source hash** (`solver/check/`
  is excluded), so a record can name the upload it measured without changing
  it.

## Tests

- `tests/portable_binaries.rs` (5, new):
  `the_gui_list_is_the_headers_gui_surface` (the list equals the header's
  stub branch); `only_a_program_that_draws_links_libx11` (a program that
  prints 42 and exits 7 has no libX11 in its NEEDED list, one that calls
  `get_recording_state` does); `static_executables_need_no_shared_library`
  (no INTERP, no DYNAMIC, no NEEDED, read by an ELF reader written in the
  test; `cdcl` built by default and with `--static --portable` both answer
  10 and 20 on a satisfiable and an unsatisfiable CNF);
  `static_refuses_what_it_cannot_link` (the GUI program, four `--emit-*`
  backends, `--jit`); `portable_modules_ask_for_no_cpu_feature` (the GEMM
  program and `cdcl` under `--portable`: only `target-cpu="x86-64"`, no
  `target-features`, no `avx512`, no `vpdpwssd`, and the report's reason;
  without `--portable` on a VNNI machine, `vpdpwssd` is there).
- `tests/cdcl.rs`, the two portfolio tests, extended: with the real
  programs and `NTFH_PROOFS=off`, the same answers, the model read back
  through the winner's map, `-` as the proof, no `.lrat` file; with
  stand-ins, every copy (the raw one too) given `/dev/null`, proofs on when
  the variable is empty, `yes`, `OFF`, `0` and ` off` refused before
  `bvblast` runs; and the command beside the stand-ins: the answer on
  standard output and exit 0 for sat, unsat and no answer, proofs off,
  nothing left in `TMPDIR`, a missing `cdcl` and a missing argument exit 2
  with nothing on standard output.
- `tests/unknown_flags_are_rejected.rs` and `tests/cpu_jit_cli.rs` know
  `--static`.

## Deliberate breaks

`scripts/breaks.py`: each break changes the tree, runs its check with a time
limit, and writes the original back; the tree was checked unchanged after
each run (`git status` and the hash of `git diff`). Kinds: `cargo` (the three
test files above), `package` (`solver/package.sh` into a fresh folder),
`scan` (`avx_scan.py` on a `cdcl` built here with the default flags, which
has AVX in 3 of its own functions), `portfolio` (the two portfolio tests).
Run 2026-12-20 01:52:06 to 01:53:47 (16) and 02:08:33 to 02:10:23 (9);
`raw/breaks/`.

| Break | Check | What it breaks | Caught by |
| :--- | :--- | :--- | :--- |
| X1 | cargo | x11: no program counts as calling the GUI surface | `only_a_program_that_draws_links_libx11`, `static_refuses_what_it_cannot_link` |
| X2 | cargo | x11: a program that draws nothing is linked -lX11 (as before) | `only_a_program_that_draws_links_libx11`, `static_executables_need_no_shared_library` |
| X3 | cargo | x11: a program that draws nothing gets the real GUI surface without libX11 | `only_a_program_that_draws_links_libx11`, `static_executables_need_no_shared_library`, `the_bare_invocation_still_works` |
| X4 | cargo | x11: get_recording_state is left off the GUI list | `only_a_program_that_draws_links_libx11`, `static_refuses_what_it_cannot_link`, `the_gui_list_is_the_headers_gui_surface` |
| S1 | cargo | static: -static is not passed to clang | `static_executables_need_no_shared_library` |
| S2 | cargo | static: a program calling the GUI surface is not refused (it falls back to the stubs) | `static_refuses_what_it_cannot_link` |
| S3 | cargo | static: accepted beside backends that write no executable | `static_refuses_what_it_cannot_link` |
| S4 | cargo | static: --jit does not refuse it | `cli_refuses_wrong_entry_abi_and_conflicting_flags`, `static_refuses_what_it_cannot_link` |
| S5 | cargo | static: not a known option | `every_real_flag_still_compiles`, `static_executables_need_no_shared_library`, `static_refuses_what_it_cannot_link` |
| P1 | cargo | portable: the exact GEMM asks this machine for VNNI again | `portable_modules_ask_for_no_cpu_feature` |
| P2 | cargo | portable: the target's AVX-512 is set after the bodies (the fast path is lost everywhere) | `portable_modules_ask_for_no_cpu_feature` |
| P3 | cargo | portable: --portable leaves AVX-512 on | `portable_modules_ask_for_no_cpu_feature` |
| K1 | package | package: the solver is built for this machine's CPU | `CHECK FAILED: AVX outside glibc's CPU-dispatched functions` |
| K2 | package | package: the solver is linked dynamically | `CHECK FAILED: bvblast has a dynamic section`, `CHECK FAILED: bvblast has a program interpreter`, `CHECK FAILED: cdcl has a dynamic section`, `CHECK FAILED: cdcl has a program interpreter`, `CHECK FAILED: lrat_check has a dynamic section`, `CHECK FAILED: lrat_check has a program interpreter` |
| K3 | scan | scan: AVX outside glibc's dispatched copies is listed but not failed | `scan exit 0` |
| K4 | scan | scan: every function counts as one of glibc's dispatched copies | `scan exit 0` |
| F1 | portfolio | proofs: off is ignored, every copy writes its proof | `the_portfolio_answers_with_the_winners_own_files`, `the_portfolio_takes_the_first_answer_and_stops_the_rest` |
| F2 | portfolio | proofs: the raw copy keeps its proof when proofs are off | `the_portfolio_takes_the_first_answer_and_stops_the_rest` |
| F3 | portfolio | proofs: winner.txt names a proof file that was never written | `the_portfolio_answers_with_the_winners_own_files`, `the_portfolio_takes_the_first_answer_and_stops_the_rest` |
| F4 | portfolio | proofs: an unknown value counts as on | `the_portfolio_takes_the_first_answer_and_stops_the_rest` |
| F5 | portfolio | proofs: off by default | `the_portfolio_answers_with_the_winners_own_files`, `the_portfolio_takes_the_first_answer_and_stops_the_rest` |
| F6 | portfolio | command: proofs left on | `the_portfolio_takes_the_first_answer_and_stops_the_rest` |
| F7 | portfolio | command: the temporary folder is left behind | `the_portfolio_takes_the_first_answer_and_stops_the_rest` |
| F8 | portfolio | command: exits with the portfolio's code instead of 0 | `the_portfolio_takes_the_first_answer_and_stops_the_rest` |
| F9 | portfolio | command: a missing cdcl is not noticed (the answer is unknown, not an error) | `the_portfolio_takes_the_first_answer_and_stops_the_rest` |

25 of 25 caught.

## The upload

`NamingFeltTooHard.tar.gz`, SHA-256
`8b6b46180ad804e8f7f5f293878e044e4b988020bbf9d6aad16113bc979e3bcf`
(`raw/package/`): `bin/bvblast`, `bin/cdcl`, `bin/lrat_check` (static, no
dynamic section, AVX only in glibc's 69 dispatched functions),
`bin/portfolio.sh`, `bin/NamingFeltTooHard`, `BUILD.txt` and `SHA256`. Two
builds gave the same bytes. Its `BUILD.txt` names commit 4dbf7d4 and the
source hash `79d232473e42ca3c`: it was built from the tree of this change
before it was committed, and the committed tree gives that hash.

The tests below ran on an earlier build of the same tree,
`04861b1427fe3aab5eaa043fe64dfdd2e8c6c917984c3a666ec4549a7e461183`. Its five
files in `bin/` are the same bytes as the final upload's (`raw/package/tested_SHA256`
against `raw/package/SHA256`); only `BUILD.txt` differs, because the docs and
`package.sh` (the exclusion above) changed afterwards.

## Run as the competition runs it

`scripts/run_in_image.py`: each problem in a fresh container from the
unpacked archive, no network, no GPU device, the image's file system
read-only with a 6 GB RAM disk at `/tmp` (inside the memory limit, as the
competition's writable layer is), 6 GB of memory and no swap, 4 CPUs, user
65534 (nobody), no new privileges, two containers at a time. A verdict is
`ok` (the expected answer), `WRONG`, `ERROR` (a crash, a missing library, an
exit code the command does not give, anything else on standard output) or
`none` (no answer within the limit). 2026-12-20 02:22:29 to 02:30:46; at
02:33 Steam was running and Sober was not (`raw/image/`).

| image | how | problems | ok | WRONG | ERROR | none |
|---|---|---|---|---|---|---|
| competition image | the command | 320 | 302 | 0 | 0 | 18 |
| ubuntu:24.04 | the command | 12 | 12 | 0 | 0 | 0 |
| almalinux:8 (glibc 2.28, bash 4.4) | the command | 12 | 0 | 0 | 12 | 0 |
| almalinux:8 | `bvblast` then `cdcl`, no script | 12 | 12 | 0 | 0 | 0 |
| busybox (no C library) | `bvblast` then `cdcl`, no script | 12 | 12 | 0 | 0 | 0 |

- The 320: 292 answered in at most 20 s by the full run, taken in turn from
  each family (60 s each); the 8 answered problems with the most clauses
  (90 s each); 20 that the full run did not answer (15 s each, to see runs
  end without an answer). All 292 and all 8 right; of the 20, 2 answered
  (Sage2 `bench_5462` and `bench_6512`, unsat), 17 reached the limit, and on
  `brummayerbiere4/unconstrained09` `bvblast` ran out of the 6 GB in 4.6 s
  and the command printed `unknown` (portfolio exit 137).
- On AlmaLinux 8 the 12 errors are the command's refusal: "NamingFeltTooHard
  needs bash 5.1 or newer; this is bash 4.4.20(1)-release", exit 2.
- The first upload (proofs on, otherwise the same programs), 2026-12-20
  01:48:04 to 01:56:13 with Sober and Steam running, gave the same verdict on
  every one of the 320 and the same counts elsewhere
  (`raw/image/first_upload/`).

## On CPUs without AVX-512

This machine has AVX-512, so running the upload here cannot show it runs
without. `scripts/cpu_check.sh`, in an Ubuntu 24.04 image with QEMU 8.2.2
(`scripts/qemu.Dockerfile`), runs each program under `qemu-x86_64` with an
emulated CPU: Skylake-Client (AVX2, no AVX-512: the competition's kind),
Nehalem (no AVX) and qemu64 (the first x86-64), plus this CPU with no
emulator. Problems: `QF_BV_needham.4.prop3_cc_ref_max` (unsat) and
`float/newton.8.2.i` (sat). Three builds: the old one (above), a control
built in the competition image with `--static` but without `--portable`, and
the upload. When a build's `bvblast` fails, its `cdcl` and `lrat_check` still
run, on a CNF and proof the upload makes (`raw/cpu/`, 2026-12-20 02:31).

| CPU | old build | static, not portable | upload |
|---|---|---|---|
| this one, no emulator | right, proof checked | right, proof checked | right, proof checked |
| Skylake-Client | refused by the loader (exit 127) | `bvblast` and `lrat_check` killed by signal 4 (illegal instruction); `cdcl` killed on the unsat problem, right on the sat one | right, proof checked |
| Nehalem | refused by the loader | every program killed by signal 4 | right, proof checked |
| qemu64 | refused by the loader | every program killed by signal 4 | right, proof checked |

The control's `cdcl` holds AVX-512 instructions in its own code, but on
Skylake the sat problem did not reach them (on the two CPUs without AVX it
was stopped on both problems). So a run that passes does not show that a
program has no such instructions; the instruction scan in `package.sh`
does. The control's ELF note says "x86 ISA needed: x86-64-baseline" although
its code needs AVX-512 (`raw/cpu/isa_notes.txt`): the note does not describe
the program's own code, so it cannot be relied on either way.

## The work folder

In the competition the command's folder is in RAM and counts against the
memory limit. `scripts/disk_peak.py` runs `portfolio.sh` on the 13 slowest
answers of the full run (10 unsat, 3 sat) and adds up the folder's files
every 0.2 s, with proofs on (2026-12-20 01:57:39 to 02:07:04) and off
(02:13:03 to 02:22:29); `raw/disk/`.

| problem | answer | proofs on: s | peak MB | proofs off: s | peak MB |
|---|---|---|---|---|---|
| brummayerbiere3/isqrtadd.smt2 | unsat | 61.8 | 5167.4 | 60.4 | 0.5 |
| brummayerbiere2/smulov2bw192.smt2 | unsat | 60.5 | 1845.5 | 62.0 | 29.2 |
| log-slicing/bvashr_0319.smt2 | unsat | 46.8 | 717.5 | 49.0 | 11.8 |
| bruttomesso/simple_processor/simple_processors_008_005_0008.smt2 | unsat | 28.0 | 2224.5 | 28.6 | 0.5 |
| log-slicing/bvslt_5000.smt2 | unsat | 45.4 | 1275.5 | 46.6 | 23.4 |
| bruttomesso/simple_processor/simple_processors_008_006_0008.smt2 | unsat | 45.8 | 3565.4 | 46.6 | 0.6 |
| bruttomesso/simple_processor/simple_processors_008_004_0008.smt2 | unsat | 29.6 | 2438.3 | 30.4 | 0.4 |
| log-slicing/bvurem_13.smt2 | unsat | 43.0 | 2524.7 | 44.4 | 3.9 |
| Sage2/bench_6621.smt2 | unsat | 7.4 | 396.3 | 7.4 | 4.4 |
| Sage2/bench_5698.smt2 | unsat | 33.8 | 1716.0 | 33.8 | 12.3 |
| 20221012-MCMPC/dualexecution_affine/dualexecution.t1.i28.62d1ce89.smt2 | sat | 56.2 | 2.0 | 55.4 | 1.0 |
| 20221012-MCMPC/dualexecution_affine/dualexecution.t1.i28.e7c7849e.smt2 | sat | 53.4 | 2.0 | 52.0 | 1.0 |
| asp/EdgeMatching/edge-matching-width=7-height=7-colours=15.smt2 | sat | 52.2 | 1968.7 | 49.0 | 73.5 |

With proofs on the folder grew by up to 84 MB a second, so a 20-minute run
could fill the whole limit; with them off it held at most 74 MB (the CNFs
and the copies' outputs). Every answer was the same.

## Speed against this machine's own build

`scripts/speed.py`: 12 problems the full run answered in 3 to 15 s where
`cdcl` did the work, one per family; for each, `bvblast` then `cdcl`
(setting 0, one copy, proof to `/dev/null`), the upload's programs against
the ones this change's compiler builds here with the default flags
(dynamically linked, `target-cpu` znver5 with AVX-512; `raw/speed/native_build.txt`),
3 rounds in a shuffled order, the least time of each. 2026-12-20 02:33:12 to
02:41:10, Steam running, Sober not, load average 0.80 at the start;
`raw/speed/`, summed up by `scripts/speed_summary.py`.

| file | bvblast native s | upload s | ratio | cdcl native s | upload s | ratio | conflicts | exit |
|---|---|---|---|---|---|---|---|---|
| pspace/shift1add.19970.smt2 | 0.021 | 0.020 | 0.95 | 5.438 | 5.220 | 0.96 | 17670 (same) | 20 |
| 20221214-p4dfa-XiaoqiChen/StringMatching/string1x8.6._bit8_na6_nr3_paired.smt2 | 0.018 | 0.017 | 0.94 | 10.502 | 10.268 | 0.98 | 211500 (same) | 10 |
| asp/Fastfood/a7.3.5.tweaked.5.asp.smt2 | 0.113 | 0.108 | 0.96 | 7.597 | 8.173 | 1.08 | 26134 (same) | 10 |
| Sage2/bench_9614.smt2 | 0.111 | 0.113 | 1.02 | 3.301 | 3.332 | 1.01 | 31716 (same) | 10 |
| float/div.c.50.smt2 | 0.120 | 0.120 | 1.00 | 8.742 | 8.744 | 1.00 | 32580 (same) | 10 |
| bruttomesso/lfsr/lfsr_004_047_064.smt2 | 0.013 | 0.011 | 0.85 | 5.467 | 5.270 | 0.96 | 26989 (same) | 20 |
| mcm/85.smt2 | 0.020 | 0.017 | 0.85 | 8.960 | 8.505 | 0.95 | 65707 (same) | 10 |
| 20221012-MCMPC/dualexecution_affine/dualexecution.t1.i32.5dc0062f.smt2 | 10.344 | 10.418 | 1.01 | 0.004 | 0.004 | 1.00 | 0 (same) | 10 |
| spear/samba_v3.0.24/bin_libsmbsharemodes_vc4310.smt2 | 0.058 | 0.057 | 0.98 | 0.745 | 0.793 | 1.06 | 607 (same) | 10 |
| 20210312-Bouvier/vlsat3_g44.smt2 | 0.610 | 0.588 | 0.96 | 4.135 | 4.429 | 1.07 | 7 (same) | 10 |
| 20230221-oisc-gurtner/SRAI-SAFE-20-20.smt2 | 0.008 | 0.007 | 0.88 | 3.283 | 3.256 | 0.99 | 103058 (same) | 20 |
| brummayerbiere2/smulov2bw128.smt2 | 0.014 | 0.016 | 1.14 | 7.358 | 7.141 | 0.97 | 32507 (same) | 20 |

runs: 72; bvblast ratio median 0.96 (0.85 to 1.14), total 11.49 s / 11.45 s = 1.004
cdcl ratio median 1.00 (0.95 to 1.08), total 65.14 s / 65.53 s = 0.994

The conflict count of each problem was the same in all six runs, so both
builds made the same search. `bvblast` takes 0.007 to 0.6 s on 11 of these,
too short for its ratios to mean much.

## Still open

In `docs/known_issues.md`, "Executables for other machines": `--static`
carries the linking machine's C library; `@require` asks this machine under
`--portable`; the command needs bash 5.1; its unsat answers in the
competition come with no proof; `bvblast` has no memory bound of its own.

## Suites

The suites of the build instructions except the zk one (from Stage 6 on it
runs once, after the last stage; the user said to leave it for now):
`scripts/suites.sh`, with `Y_REQUIRE_LEAN=1` and `Y_REQUIRE_GAPPA=1`, the
GPU visible and the new files marked with `git add -N` first, in a git
worktree of 4dbf7d4 holding only this change (its `proofs/lean/.lake` a
symbolic link to the main checkout's built Mathlib), 2026-12-20 02:47:49 to
03:27:03, Steam running and Sober not, nothing measured meanwhile
(`raw/suites/`):

- cargo test: 1613 passed, 1 failed, 30 ignored;
- `cargo test -p y-gpu`: 8 passed, 1 ignored;
- python/tests: 268 OK; python/y_lang/tests: 204 OK.

The failure was `generated_files_are_ignored`, as in Stage 6's record: git
will not check a path beyond a symbolic link, and the worktree's
`proofs/lean/.lake` is one. With the link moved aside it passed 2 of 2,
twice. The ignored tests are those of the earlier records. The tests ran on
the final code; after them only this section, `raw/suites/` and `SHA256`
were written.

## Files

- `raw/before/`: the old build's libraries and glibc versions (`needed.txt`),
  its AVX (`scan.txt`, `avx_kind.txt`), it in three containers
  (`in_containers.txt`), and the static build linked here
  (`static_linked_here.txt`).
- `raw/package/`: the final upload's `BUILD.txt`, `SHA256`, archive listing,
  program headers and checks, its hash and the second build's; the tested
  upload's (`tested_*`); glibc's dispatched AVX functions.
- `raw/lists/`: the four problem lists.
- `raw/image/`: each run's table (file, group, expected, answer, exit,
  seconds, verdict, standard error) and times; `first_upload/`.
- `raw/cpu/`: the emulated-CPU runs, their inputs and hashes, the ELF notes.
- `raw/disk/`: both disk runs.
- `raw/speed/`: the timings, the summary, the native build, the games running.
- `raw/breaks/`: results, log, times, table.
- `raw/suites/`: the suites' result lines and times.
- `scripts/`: `make_lists.py`, `run_in_image.py`, `cpu_check.sh` and
  `qemu.Dockerfile`, `disk_peak.py`, `speed.py` and `speed_summary.py`,
  `breaks.py` and `breaks_table.py`.
- `SHA256`: every file here but itself.
