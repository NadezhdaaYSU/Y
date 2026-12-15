# @error_bound on `rosa_turbine2` (line 2), the PTX backend.
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_v);  # parameter `v`, an F64
x1 = r64(in_w);  # parameter `w`, an F64
x2 = r64(in_r);  # parameter `r`, an F64
n3 = 1b-1;
n4 = r64(n3 * x0);
m4 = n3 * x0;
n5 = r64(x1 * x1);
m5 = x1 * x1;
n6 = r64(n5 * x2);
m6 = m5 * x2;
n7 = r64(n6 * x2);
m7 = m6 * x2;
n8 = r64(n4 * n7);
m8 = m4 * m7;
n9 = 1b0;
n10 = r64(n9 - x0);
m10 = n9 - x0;
n11 = r64(n8 / n10);
m11 = m8 / m10;
n12 = 3b1;
n13 = -n11;
m13 = -m11;
n14 = r64(n12 * x0 + n13);
m14 = n12 * x0 + m13;
n15 = 5b-1;
n16 = r64(n14 - n15);
m16 = m14 - n15;
{ x0 in [-4.5, -0.3] /\ x1 in [0.4, 0.9] /\ x2 in [3.8, 7.8] ->
  |n16 - m16| <= 0.0000000000000174658 }
$ x2 in 16, x1 in 16, x0 in 16;
