# @error_bound on `rosa_sine` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_x);  # parameter `x`, an F64
n1 = r64(x0 * x0);
m1 = x0 * x0;
n2 = r64(n1 * x0);
m2 = m1 * x0;
n3 = 3b1;
n4 = r64(n2 / n3);
m4 = m2 / n3;
n5 = r64(x0 - n4);
m5 = x0 - m4;
n8 = r64(n2 * x0);
m8 = m2 * x0;
n9 = r64(n8 * x0);
m9 = m8 * x0;
n10 = 15b3;
n11 = r64(n9 / n10);
m11 = m9 / n10;
n12 = r64(n5 + n11);
m12 = m5 + m11;
n17 = r64(n9 * x0);
m17 = m9 * x0;
n18 = r64(n17 * x0);
m18 = m17 * x0;
n19 = 315b4;
n20 = r64(n18 / n19);
m20 = m18 / n19;
n21 = r64(n12 - n20);
m21 = m12 - m20;
{ x0 in [-1.57079632679, 1.57079632679] ->
  |n21 - m21| <= 0.000000000000000593523 }
$ x0 in 256;
