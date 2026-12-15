# @error_bound on `fptaylor_tests_intro_example` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_t);  # parameter `t`, an F64
n1 = 1b0;
n2 = r64(x0 + n1);
m2 = x0 + n1;
n3 = r64(x0 / n2);
m3 = x0 / m2;
{ x0 in [0, 999] ->
  |n3 - m3| <= 0.000000000000000222667 }
$ x0 in 256;
