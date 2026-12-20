#!/bin/bash
# cpu_check.sh: in the ntfh-qemu image, run each build's bvblast, cdcl and lrat_check under
# qemu-x86_64 on emulated CPUs, on /bench/unsat.smt2 and /bench/sat.smt2.
# The loader refuses a program marked for a newer CPU (exit 127, "CPU ISA level is lower than
# required"); an instruction the CPU lacks stops it with signal 4 (Illegal instruction, exit 132).
# Mounts: each build read-only at /b/NAME, the problems at /bench; /b/upload must be one of them.
# When a build's bvblast fails, its cdcl and lrat_check still run, on the CNF the upload's
# bvblast makes on this machine's CPU (marked "cnf from upload").
# CPU "native" runs on this machine's own CPU with no emulator (the control).
# One line per run: CPU BUILD PROBLEM STEP EXIT [note].
set -u
cpus="native qemu64 Nehalem Skylake-Client"
on() { local cpu=$1; shift; if [ "$cpu" = native ]; then "$@"; else qemu-x86_64 -cpu "$cpu" "$@"; fi; }
why() {   # the reason a run failed, from its exit code and standard error
    local rc=$1 err=$2
    if [ "$rc" -ge 128 ]; then echo "killed by signal $((rc - 128))"; fi
    grep -o -m1 "CPU ISA level is lower than required\|error while loading[^:]*: [^:]*" "$err"
}
for cpu in $cpus; do
  for b in /b/*; do
    name=$(basename "$b")
    for prob in unsat sat; do
      w=$(mktemp -d)
      on "$cpu" "$b/bvblast" /bench/$prob.smt2 $w/f.cnf $w/f.map > $w/blast.out 2> $w/blast.err
      rc=$?
      echo "$cpu $name $prob bvblast $rc $(why $rc $w/blast.err)"
      src=""
      if [ $rc -ne 0 ]; then
        /b/upload/bvblast /bench/$prob.smt2 $w/f.cnf $w/f.map > /dev/null || { echo "upload bvblast failed"; exit 1; }
        src=" (cnf from upload)"
      fi
      on "$cpu" "$b/cdcl" $w/f.cnf $w/p.lrat 0 > $w/cdcl.out 2> $w/cdcl.err
      rc=$?
      echo "$cpu $name $prob cdcl $rc $(why $rc $w/cdcl.err; grep -m1 '^s ' $w/cdcl.out)$src"
      if [ $rc -eq 20 ]; then
        on "$cpu" "$b/lrat_check" $w/f.cnf $w/p.lrat > $w/chk.out 2> $w/chk.err
        rc=$?
        echo "$cpu $name $prob lrat_check $rc $(why $rc $w/chk.err; grep -m1 '^s ' $w/chk.out)$src"
      elif [ $rc -ne 10 ]; then
        /b/upload/cdcl $w/f.cnf $w/p.lrat 0 > /dev/null
        on "$cpu" "$b/lrat_check" $w/f.cnf $w/p.lrat > $w/chk.out 2> $w/chk.err
        rc=$?
        echo "$cpu $name $prob lrat_check $rc $(why $rc $w/chk.err; grep -m1 '^s ' $w/chk.out) (proof from upload)"
      fi
      rm -rf "$w"
    done
  done
done
