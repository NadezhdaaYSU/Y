# @error_bound on `fptaylor_tests_test03_nonlin2` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_x);  # parameter `x`, an F64
x1 = r64(in_y);  # parameter `y`, an F64
n2 = r64(x0 + x1);
m2 = x0 + x1;
n3 = r64(x0 - x1);
m3 = x0 - x1;
n4 = r64(n2 / n3);
m4 = m2 / m3;
{ x0 in [0, 1] /\ x1 in [-1, -0.1] ->
  |n4 - m4| <= 0.000000000000000333762 }
$ x1 in 32, x0 in 32;
