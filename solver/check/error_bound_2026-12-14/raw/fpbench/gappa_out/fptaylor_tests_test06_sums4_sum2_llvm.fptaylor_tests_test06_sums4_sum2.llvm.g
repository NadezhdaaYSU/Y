# @error_bound on `fptaylor_tests_test06_sums4_sum2` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r32(in_x0);  # parameter `x0`, an F32
x1 = r32(in_x1);  # parameter `x1`, an F32
x2 = r32(in_x2);  # parameter `x2`, an F32
x3 = r32(in_x3);  # parameter `x3`, an F32
n4 = r32(x0 + x1);
m4 = x0 + x1;
n5 = r32(x2 + x3);
m5 = x2 + x3;
n6 = r32(n4 + n5);
m6 = m4 + m5;
{ x0 in [-0.00001, 1.00001] /\ x1 in [0, 1] /\ x2 in [0, 1] /\ x3 in [0, 1] ->
  |n6 - m6| <= 0.000000478286 }
$ x3 in 8, x2 in 8, x1 in 8, x0 in 8;
