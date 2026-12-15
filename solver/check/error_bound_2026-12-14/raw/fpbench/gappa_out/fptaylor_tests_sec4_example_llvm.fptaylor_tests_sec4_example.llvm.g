# @error_bound on `fptaylor_tests_sec4_example` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_x);  # parameter `x`, an F64
x1 = r64(in_y);  # parameter `y`, an F64
n2 = r64(x0 * x1);
m2 = x0 * x1;
n3 = 1b0;
n4 = r64(n2 - n3);
m4 = m2 - n3;
n5 = r64(n2 * n2);
m5 = m2 * m2;
n7 = r64(n5 - n3);
m7 = m5 - n3;
n8 = r64(n4 / n7);
m8 = m4 / m7;
{ x0 in [1.001, 2] /\ x1 in [1.001, 2] ->
  |n8 - m8| <= 0.0000000000000697831 }
$ x1 in 32, x0 in 32;
