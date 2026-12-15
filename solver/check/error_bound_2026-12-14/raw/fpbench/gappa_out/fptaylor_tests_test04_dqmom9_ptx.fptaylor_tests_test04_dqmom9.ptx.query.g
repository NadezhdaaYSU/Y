# @error_bound on `fptaylor_tests_test04_dqmom9` (line 2), the PTX backend.
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_m0);  # parameter `m0`, an F64
x1 = r64(in_m1);  # parameter `m1`, an F64
x2 = r64(in_m2);  # parameter `m2`, an F64
x3 = r64(in_w0);  # parameter `w0`, an F64
x4 = r64(in_w1);  # parameter `w1`, an F64
x5 = r64(in_w2);  # parameter `w2`, an F64
x6 = r64(in_a0);  # parameter `a0`, an F64
x7 = r64(in_a1);  # parameter `a1`, an F64
x8 = r64(in_a2);  # parameter `a2`, an F64
n9 = 0;
n10 = r64(n9 - x2);
m10 = n9 - x2;
n11 = r64(x5 * n10);
m11 = x5 * m10;
n12 = r64(x8 / x5);
m12 = x8 / x5;
n13 = 1b0;
n14 = r64(n13 * n12);
m14 = n13 * m12;
n16 = r64(n14 * n12);
m16 = m14 * m12;
n17 = -3b0;
n18 = r64(n17 * n16);
m18 = n17 * m16;
n19 = r64(n11 * n18);
m19 = m11 * m18;
n21 = r64(n9 - x1);
m21 = n9 - x1;
n22 = r64(x4 * n21);
m22 = x4 * m21;
n23 = r64(x7 / x4);
m23 = x7 / x4;
n25 = r64(n13 * n23);
m25 = n13 * m23;
n27 = r64(n25 * n23);
m27 = m25 * m23;
n29 = r64(n17 * n27);
m29 = n17 * m27;
n30 = r64(n22 * n29);
m30 = m22 * m29;
n32 = r64(n9 - x0);
m32 = n9 - x0;
n33 = r64(x3 * n32);
m33 = x3 * m32;
n34 = r64(x6 / x3);
m34 = x6 / x3;
n36 = r64(n13 * n34);
m36 = n13 * m34;
n38 = r64(n36 * n34);
m38 = m36 * m34;
n40 = r64(n17 * n38);
m40 = n17 * m38;
n41 = r64(n33 * n40);
m41 = m33 * m40;
n44 = r64(n19 * n13 + n9);
m44 = m19 * n13 + n9;
n46 = r64(n30 * n13 + n44);
m46 = m30 * n13 + m44;
n48 = r64(n41 * n13 + n46);
m48 = m41 * n13 + m46;
n50 = r64(n9 + n48);
m50 = n9 + m48;
{ x0 in [-1, 1] /\ x1 in [-1, 1] /\ x2 in [-1, 1] /\ x3 in [0.00001, 1] /\ x4 in [0.00001, 1] /\ x5 in [0.00001, 1] /\ x6 in [0.00001, 1] /\ x7 in [0.00001, 1] /\ x8 in [0.00001, 1] ->
  n50 - m50 in ? }
$ x8 in 2, x7 in 2, x6 in 2, x5 in 2, x4 in 2, x3 in 2, x2 in 2, x1 in 2, x0 in 2;
