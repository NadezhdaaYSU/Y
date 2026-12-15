# @error_bound on `fptaylor_extra_delta` (line 2), the PTX backend.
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
n6 = -x3;
n7 = r64(n6 * x4);
m7 = n6 * x4;
n8 = -x0;
n9 = r64(n8 * x1);
m9 = n8 * x1;
n11 = r64(n8 * x2);
m11 = n8 * x2;
n12 = -x1;
n13 = r64(n12 * x2);
m13 = n12 * x2;
n14 = r64(x2 * x5);
m14 = x2 * x5;
n15 = r64(x0 + x1);
m15 = x0 + x1;
n16 = r64(n15 - x2);
m16 = m15 - x2;
n17 = r64(n16 + x3);
m17 = m16 + x3;
n18 = r64(n17 + x4);
m18 = m17 + x4;
n19 = r64(n18 - x5);
m19 = m18 - x5;
n20 = r64(x0 * x3);
m20 = x0 * x3;
n22 = r64(n8 + x1);
m22 = n8 + x1;
n23 = r64(n22 + x2);
m23 = m22 + x2;
n24 = r64(n23 - x3);
m24 = m23 - x3;
n25 = r64(n24 + x4);
m25 = m24 + x4;
n26 = r64(n25 + x5);
m26 = m25 + x5;
n27 = r64(x1 * x4);
m27 = x1 * x4;
n28 = r64(x0 - x1);
m28 = x0 - x1;
n29 = r64(n28 + x2);
m29 = m28 + x2;
n30 = r64(n29 + x3);
m30 = m29 + x3;
n31 = r64(n30 - x4);
m31 = m30 - x4;
n32 = r64(n31 + x5);
m32 = m31 + x5;
n33 = r64(n27 * n32);
m33 = m27 * m32;
n34 = r64(n20 * n26 + n33);
m34 = m20 * m26 + m33;
n35 = r64(n14 * n19 + n34);
m35 = m14 * m19 + m34;
n36 = r64(n13 * x3 + n35);
m36 = m13 * x3 + m35;
n37 = r64(n11 * x4 + n36);
m37 = m11 * x4 + m36;
n38 = r64(n9 * x5 + n37);
m38 = m9 * x5 + m37;
n39 = r64(n7 * x5 + n38);
m39 = m7 * x5 + m38;
{ x0 in [4, 6.3504] /\ x1 in [4, 6.3504] /\ x2 in [4, 6.3504] /\ x3 in [4, 6.3504] /\ x4 in [4, 6.3504] /\ x5 in [4, 6.3504] ->
  n39 - m39 in ? }
$ x5 in 4, x4 in 4, x3 in 4, x2 in 4, x1 in 4, x0 in 4;
