# @error_bound on `fptaylor_extra_himmilbeau` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_x1);  # parameter `x1`, an F64
x1 = r64(in_x2);  # parameter `x2`, an F64
n2 = r64(x0 * x0);
m2 = x0 * x0;
n3 = r64(n2 + x1);
m3 = m2 + x1;
n4 = 11b0;
n5 = r64(n3 - n4);
m5 = m3 - n4;
n6 = r64(x1 * x1);
m6 = x1 * x1;
n7 = r64(x0 + n6);
m7 = x0 + m6;
n8 = 7b0;
n9 = r64(n7 - n8);
m9 = m7 - n8;
n10 = r64(n5 * n5);
m10 = m5 * m5;
n11 = r64(n9 * n9);
m11 = m9 * m9;
n12 = r64(n10 + n11);
m12 = m10 + m11;
{ x0 in [-5, 5] /\ x1 in [-5, 5] ->
  |n12 - m12| <= 0.000000000000913982 }
$ x1 in 32, x0 in 32;
