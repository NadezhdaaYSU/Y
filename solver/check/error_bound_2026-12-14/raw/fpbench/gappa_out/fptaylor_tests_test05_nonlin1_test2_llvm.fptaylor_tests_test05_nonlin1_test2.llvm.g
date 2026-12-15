# @error_bound on `fptaylor_tests_test05_nonlin1_test2` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_x);  # parameter `x`, an F64
n1 = 1b0;
n3 = r64(x0 + n1);
m3 = x0 + n1;
n4 = r64(n1 / n3);
m4 = n1 / m3;
{ x0 in [1.00001, 2] ->
  |n4 - m4| <= 0.000000000000000111397 }
$ x0 in 256;
