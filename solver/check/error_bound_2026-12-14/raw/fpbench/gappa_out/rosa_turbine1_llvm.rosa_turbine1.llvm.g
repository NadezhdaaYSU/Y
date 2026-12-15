# @error_bound on `rosa_turbine1` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_v);  # parameter `v`, an F64
x1 = r64(in_w);  # parameter `w`, an F64
x2 = r64(in_r);  # parameter `r`, an F64
n3 = 3b0;
n4 = 1b1;
n5 = r64(x2 * x2);
m5 = x2 * x2;
n6 = r64(n4 / n5);
m6 = n4 / m5;
n7 = r64(n3 + n6);
m7 = n3 + m6;
n8 = 1b-3;
n11 = r64(n4 * x0);
m11 = n4 * x0;
n12 = r64(n3 - n11);
m12 = n3 - m11;
n13 = r64(n8 * n12);
m13 = n8 * m12;
n14 = r64(x1 * x1);
m14 = x1 * x1;
n15 = r64(n14 * x2);
m15 = m14 * x2;
n16 = r64(n15 * x2);
m16 = m15 * x2;
n17 = r64(n13 * n16);
m17 = m13 * m16;
n18 = 1b0;
n19 = r64(n18 - x0);
m19 = n18 - x0;
n20 = r64(n17 / n19);
m20 = m17 / m19;
n21 = r64(n7 - n20);
m21 = m7 - m20;
n22 = 9b-1;
n23 = r64(n21 - n22);
m23 = m21 - n22;
{ x0 in [-4.5, -0.3] /\ x1 in [0.4, 0.9] /\ x2 in [3.8, 7.8] ->
  |n23 - m23| <= 0.0000000000000194564 }
$ x2 in 16, x1 in 16, x0 in 16;
