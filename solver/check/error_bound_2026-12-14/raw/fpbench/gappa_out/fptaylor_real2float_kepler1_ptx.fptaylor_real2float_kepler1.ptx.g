# @error_bound on `fptaylor_real2float_kepler1` (line 2), the PTX backend.
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_x1);  # parameter `x1`, an F64
x1 = r64(in_x2);  # parameter `x2`, an F64
x2 = r64(in_x3);  # parameter `x3`, an F64
x3 = r64(in_x4);  # parameter `x4`, an F64
n4 = r64(x1 * x2);
m4 = x1 * x2;
n5 = r64(x0 + x1);
m5 = x0 + x1;
n6 = r64(n5 - x2);
m6 = m5 - x2;
n7 = r64(n6 + x3);
m7 = m6 + x3;
n8 = r64(x0 * x3);
m8 = x0 * x3;
n9 = -x0;
n10 = r64(n9 + x1);
m10 = n9 + x1;
n11 = r64(n10 + x2);
m11 = m10 + x2;
n12 = r64(n11 - x3);
m12 = m11 - x3;
n13 = r64(x0 - x1);
m13 = x0 - x1;
n14 = r64(n13 + x2);
m14 = m13 + x2;
n15 = r64(n14 + x3);
m15 = m14 + x3;
n16 = r64(x1 * n15);
m16 = x1 * m15;
n17 = r64(n8 * n12 + n16);
m17 = m8 * m12 + m16;
n18 = r64(x2 * n7 + n17);
m18 = x2 * m7 + m17;
n19 = -n4;
m19 = -m4;
n20 = r64(n19 * x3 + n18);
m20 = m19 * x3 + m18;
n22 = r64(n9 * x2 + n20);
m22 = n9 * x2 + m20;
n24 = r64(n9 * x1 + n22);
m24 = n9 * x1 + m22;
n25 = r64(n24 - x3);
m25 = m24 - x3;
{ x0 in [4, 6.36] /\ x1 in [4, 6.36] /\ x2 in [4, 6.36] /\ x3 in [4, 6.36] ->
  |n25 - m25| <= 0.000000000000226709 }
$ x3 in 8, x2 in 8, x1 in 8, x0 in 8;
