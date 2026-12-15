# @error_bound on `rosa_jetengine` (line 2), the PTX backend.
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_x1);  # parameter `x1`, an F64
x1 = r64(in_x2);  # parameter `x2`, an F64
n2 = 3b0;
n3 = r64(n2 * x0);
m3 = n2 * x0;
n4 = 1b1;
n5 = r64(n4 * x1);
m5 = n4 * x1;
n6 = r64(n3 * x0 + n5);
m6 = m3 * x0 + m5;
n7 = r64(n6 - x0);
m7 = m6 - x0;
n12 = -n5;
m12 = -m5;
n13 = r64(n3 * x0 + n12);
m13 = m3 * x0 + m12;
n14 = r64(n13 - x0);
m14 = m13 - x0;
n15 = 1b0;
n16 = r64(x0 * x0 + n15);
m16 = x0 * x0 + n15;
n17 = r64(n7 / n16);
m17 = m7 / m16;
n18 = r64(n14 / n16);
m18 = m14 / m16;
n19 = r64(x0 * x0);
m19 = x0 * x0;
n21 = r64(n4 * x0);
m21 = n4 * x0;
n22 = r64(n21 * n17);
m22 = m21 * m17;
n24 = r64(n17 - n2);
m24 = m17 - n2;
n26 = 1b2;
n27 = 3b1;
n28 = -3b1;
n29 = r64(n26 * n17 + n28);
m29 = n26 * m17 + n28;
n30 = r64(n19 * n29);
m30 = m19 * m29;
n31 = r64(n22 * n24 + n30);
m31 = m22 * m24 + m30;
n34 = r64(n3 * x0);
m34 = m3 * x0;
n35 = r64(n34 * n17);
m35 = m34 * m17;
n36 = r64(n31 * n16 + n35);
m36 = m31 * m16 + m35;
n37 = r64(n19 * x0 + n36);
m37 = m19 * x0 + m36;
n38 = r64(n37 + x0);
m38 = m37 + x0;
n40 = r64(n2 * n18 + n38);
m40 = n2 * m18 + m38;
n41 = r64(x0 + n40);
m41 = x0 + m40;
{ x0 in [-5, 5] /\ x1 in [-20, 5] ->
  |n41 - m41| <= 0.0000000000126347 }
$ x1 in 32, x0 in 32;
