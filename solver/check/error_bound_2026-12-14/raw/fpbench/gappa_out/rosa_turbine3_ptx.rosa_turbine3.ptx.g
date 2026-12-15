# @error_bound on `rosa_turbine3` (line 2), the PTX backend.
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_v);  # parameter `v`, an F64
x1 = r64(in_w);  # parameter `w`, an F64
x2 = r64(in_r);  # parameter `r`, an F64
n3 = r64(x2 * x2);
m3 = x2 * x2;
n4 = 1b1;
n5 = r64(n4 / n3);
m5 = n4 / m3;
n6 = 3b0;
n7 = r64(n6 - n5);
m7 = n6 - m5;
n9 = 1b0;
n10 = r64(n4 * x0 + n9);
m10 = n4 * x0 + n9;
n11 = 1b-3;
n12 = r64(n11 * n10);
m12 = n11 * m10;
n13 = r64(x1 * x1);
m13 = x1 * x1;
n14 = r64(n13 * x2);
m14 = m13 * x2;
n15 = r64(n14 * x2);
m15 = m14 * x2;
n16 = r64(n12 * n15);
m16 = m12 * m15;
n18 = r64(n9 - x0);
m18 = n9 - x0;
n19 = r64(n16 / n18);
m19 = m16 / m18;
n20 = r64(n7 - n19);
m20 = m7 - m19;
n21 = 1b-1;
n22 = r64(n20 - n21);
m22 = m20 - n21;
{ x0 in [-4.5, -0.3] /\ x1 in [0.4, 0.9] /\ x2 in [3.8, 7.8] ->
  |n22 - m22| <= 0.0000000000000109411 }
$ x2 in 16, x1 in 16, x0 in 16;
