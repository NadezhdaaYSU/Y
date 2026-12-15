# @error_bound on `fptaylor_real2float_kepler0` (line 2), the PTX backend.
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_x1);  # parameter `x1`, an F64
x1 = r64(in_x2);  # parameter `x2`, an F64
x2 = r64(in_x3);  # parameter `x3`, an F64
x3 = r64(in_x4);  # parameter `x4`, an F64
x4 = r64(in_x5);  # parameter `x5`, an F64
x5 = r64(in_x6);  # parameter `x6`, an F64
n6 = -x0;
n7 = r64(n6 + x1);
m7 = n6 + x1;
n8 = r64(n7 + x2);
m8 = m7 + x2;
n9 = r64(n8 - x3);
m9 = m8 - x3;
n10 = r64(n9 + x4);
m10 = m9 + x4;
n11 = r64(n10 + x5);
m11 = m10 + x5;
n12 = r64(x2 * x5);
m12 = x2 * x5;
n13 = r64(x1 * x4 + n12);
m13 = x1 * x4 + m12;
n14 = -x1;
n15 = r64(n14 * x2 + n13);
m15 = n14 * x2 + m13;
n16 = -x4;
n17 = r64(n16 * x5 + n15);
m17 = n16 * x5 + m15;
n18 = r64(x0 * n11 + n17);
m18 = x0 * m11 + m17;
{ x0 in [4, 6.36] /\ x1 in [4, 6.36] /\ x2 in [4, 6.36] /\ x3 in [4, 6.36] /\ x4 in [4, 6.36] /\ x5 in [4, 6.36] ->
  |n18 - m18| <= 0.0000000000000518614 }
$ x5 in 4, x4 in 4, x3 in 4, x2 in 4, x1 in 4, x0 in 4;
