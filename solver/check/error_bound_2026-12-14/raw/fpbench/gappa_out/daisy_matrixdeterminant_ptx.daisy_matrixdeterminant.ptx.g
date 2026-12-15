# @error_bound on `daisy_matrixdeterminant` (line 2), the PTX backend.
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_a);  # parameter `a`, an F64
x1 = r64(in_b);  # parameter `b`, an F64
x2 = r64(in_c);  # parameter `c`, an F64
x3 = r64(in_d);  # parameter `d`, an F64
x4 = r64(in_e);  # parameter `e`, an F64
x5 = r64(in_f);  # parameter `f`, an F64
x6 = r64(in_g);  # parameter `g`, an F64
x7 = r64(in_h);  # parameter `h`, an F64
x8 = r64(in_i);  # parameter `i`, an F64
n9 = r64(x2 * x3);
m9 = x2 * x3;
n10 = r64(x0 * x4);
m10 = x0 * x4;
n11 = r64(x1 * x5);
m11 = x1 * x5;
n12 = r64(n11 * x6);
m12 = m11 * x6;
n13 = r64(n10 * x8 + n12);
m13 = m10 * x8 + m12;
n14 = r64(n9 * x7 + n13);
m14 = m9 * x7 + m13;
n15 = r64(x0 * x5);
m15 = x0 * x5;
n16 = r64(x2 * x4);
m16 = x2 * x4;
n17 = r64(x1 * x3);
m17 = x1 * x3;
n18 = r64(n17 * x8);
m18 = m17 * x8;
n19 = r64(n16 * x6 + n18);
m19 = m16 * x6 + m18;
n20 = r64(n15 * x7 + n19);
m20 = m15 * x7 + m19;
n21 = r64(n14 - n20);
m21 = m14 - m20;
{ x0 in [-10, 10] /\ x1 in [-10, 10] /\ x2 in [-10, 10] /\ x3 in [-10, 10] /\ x4 in [-10, 10] /\ x5 in [-10, 10] /\ x6 in [-10, 10] /\ x7 in [-10, 10] /\ x8 in [-10, 10] ->
  |n21 - m21| <= 0.00000000000222667 }
$ x8 in 2, x7 in 2, x6 in 2, x5 in 2, x4 in 2, x3 in 2, x2 in 2, x1 in 2, x0 in 2;
