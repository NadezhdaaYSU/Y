#!/bin/sh
# probes.sh OLD_Y NEW_Y OUT RUNTIME_C: builds and runs each probe program
# with both compilers, in a fresh folder holding the pinned profile, the GPU
# hidden, both linking RUNTIME_C (c_src/runtime.c, which this change does not
# touch), and writes OUT/results.txt: compiler, program, flags, compile exit
# code, run exit code and output (the JIT's: its last lines).
#   own_sin.ysu: a program's own sin, exp and series; returns 3 + 4 + 1 = 8.
#   own_sin_old_form.ysu: its own sin only, as found; returns 3.
#   functions.ysu: sin(1), log(2), exp(1), pi() and e by series, printed as
#     the bits of each end (refused by the old compiler).
old="$1"; new="$2"; out="$3"; export Y_RUNTIME_C="$4"; here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out/work"
cat > "$out/own_sin.ysu" <<'Y'
fn sin(x: F64) -> F64 {
    return x + 1.0;
}
fn exp(x: F64) -> F64 {
    return x + 0.5;
}
fn series(a: I32, b: I32, c: I32, d: I32) -> I32 {
    return a + b + c + d;
}
fn main() -> I32 {
    let s: F64 = sin(2.0);
    let e: F64 = exp(0.0) * 2.0;
    let t: I32 = series(1, 1, 1, 1);
    return (s as I32) + t + (e as I32);
}
Y
cat > "$out/own_sin_old_form.ysu" <<'Y'
fn sin(x: F64) -> F64 {
    return x + 1.0;
}
fn main() -> I32 {
    let s: F64 = sin(2.0);
    return s as I32;
}
Y
cat > "$out/functions.ysu" <<'Y'
fn show(x: Interval) {
    print_int(f64_to_bits(lo(x)) as I64);
    println(" ");
    print_int(f64_to_bits(hi(x)) as I64);
    println("");
}
fn main() -> I32 {
    let one: Interval = interval(1.0, 1.0);
    show(sin(one));
    show(log(interval(2.0, 2.0)));
    show(exp(one));
    show(pi());
    let e: Interval = series(k, 20, interval(1.0, 1.0), one / (k + 1));
    show(e);
    return 0;
}
Y
: > "$out/results.txt"
for c in old new; do
  y="$new"; [ "$c" = old ] && y="$old"
  for p in own_sin own_sin_old_form functions; do
    for flags in "-O0" "-O1" "-O2" "-O3" "--jit"; do
      w="$out/work/$c.$p.$(echo $flags | tr -d ' -')"; mkdir -p "$w"; cp "$here/profile" "$w/.ysu_hw_profile"
      cp "$out/$p.ysu" "$w/p.ysu"
      if [ "$flags" = "--jit" ]; then
        (cd "$w" && CUDA_VISIBLE_DEVICES= timeout 120 "$y" p.ysu --jit > run.txt 2>&1; echo "$?" > rc)
        echo "$c $p $flags compile+run exit $(cat $w/rc) output: $(sed 's/\x1b\[[0-9;]*m//g' $w/run.txt | grep -v '^\(\[\|===\| \)' | grep -v '^$' | tail -6 | tr '\n' '|')" >> "$out/results.txt"
      else
        (cd "$w" && CUDA_VISIBLE_DEVICES= timeout 120 "$y" p.ysu $flags -o prog > build.txt 2>&1; echo "$?" > crc)
        if [ "$(cat $w/crc)" = 0 ]; then (cd "$w" && timeout 60 ./prog > run.txt 2>&1; echo "$?" > rc); else echo - > "$w/rc"; : > "$w/run.txt"; fi
        echo "$c $p $flags compile exit $(cat $w/crc) run exit $(cat $w/rc) output: $(tr '\n' '|' < $w/run.txt)" >> "$out/results.txt"
      fi
    done
  done
done
cat "$out/results.txt"
