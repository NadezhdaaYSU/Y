# @error_bound on `rosa_carbongas` (line 2), the PTX backend.
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_v);  # parameter `v`, an F64
n1 = 546875b6;
n2 = 1805943450575569b-52;
m2 = 0.401;
n3 = 6301407775579183b-67;
m3 = 0.0000427;
n4 = 75b2;
n5 = 125b3;
n6 = 2349054759870519b-127;
m6 = 0.000000000000000000000013806503;
n7 = r64(n5 / x0);
m7 = n5 / x0;
n8 = r64(n2 * n7);
m8 = m2 * m7;
n10 = r64(n8 * n7 + n1);
m10 = m8 * m7 + n1;
n11 = -125b3;
n12 = r64(n11 * n3 + x0);
m12 = n11 * m3 + x0;
n13 = r64(n6 * n5);
m13 = m6 * n5;
n14 = r64(n13 * n4);
m14 = m13 * n4;
n15 = -n14;
m15 = -m14;
n16 = r64(n10 * n12 + n15);
m16 = m10 * m12 + m15;
{ x0 in [0.1, 0.5] ->
  |n16 - m16| <= 0.00000000593523 }
$ x0 in 256;
