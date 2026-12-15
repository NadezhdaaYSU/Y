# @error_bound on `fptaylor_tests_test05_nonlin1_r4` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_x);  # parameter `x`, an F64
n1 = 1b0;
n2 = r64(x0 - n1);
m2 = x0 - n1;
n3 = r64(x0 * x0);
m3 = x0 * x0;
n5 = r64(n3 - n1);
m5 = m3 - n1;
n6 = r64(n2 / n5);
m6 = m2 / m5;
{ x0 in [1.00001, 2] ->
  |n6 - m6| <= 0.00000000000278813 }
$ x0 in 256;
