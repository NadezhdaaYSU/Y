# @error_bound on `rosa_jetengine` (line 2), the LLVM backend (native, --emit-llvm, --jit).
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
n4 = r64(n3 * x0);
m4 = m3 * x0;
n5 = 1b1;
n6 = r64(n5 * x1);
m6 = n5 * x1;
n7 = r64(n4 + n6);
m7 = m4 + m6;
n8 = r64(n7 - x0);
m8 = m7 - x0;
n14 = r64(n4 - n6);
m14 = m4 - m6;
n15 = r64(n14 - x0);
m15 = m14 - x0;
n16 = r64(x0 * x0);
m16 = x0 * x0;
n17 = 1b0;
n18 = r64(n16 + n17);
m18 = m16 + n17;
n19 = r64(n8 / n18);
m19 = m8 / m18;
n20 = r64(n15 / n18);
m20 = m15 / m18;
n22 = r64(n5 * x0);
m22 = n5 * x0;
n23 = r64(n22 * n19);
m23 = m22 * m19;
n25 = r64(n19 - n2);
m25 = m19 - n2;
n26 = r64(n23 * n25);
m26 = m23 * m25;
n28 = 1b2;
n29 = r64(n28 * n19);
m29 = n28 * m19;
n30 = 3b1;
n31 = r64(n29 - n30);
m31 = m29 - n30;
n32 = r64(n16 * n31);
m32 = m16 * m31;
n33 = r64(n26 + n32);
m33 = m26 + m32;
n34 = r64(n33 * n18);
m34 = m33 * m18;
n38 = r64(n4 * n19);
m38 = m4 * m19;
n39 = r64(n34 + n38);
m39 = m34 + m38;
n41 = r64(n16 * x0);
m41 = m16 * x0;
n42 = r64(n39 + n41);
m42 = m39 + m41;
n43 = r64(n42 + x0);
m43 = m42 + x0;
n45 = r64(n2 * n20);
m45 = n2 * m20;
n46 = r64(n43 + n45);
m46 = m43 + m45;
n47 = r64(x0 + n46);
m47 = x0 + m46;
{ x0 in [-5, 5] /\ x1 in [-20, 5] ->
  n47 - m47 in ? }
$ x1 in 32, x0 in 32;
