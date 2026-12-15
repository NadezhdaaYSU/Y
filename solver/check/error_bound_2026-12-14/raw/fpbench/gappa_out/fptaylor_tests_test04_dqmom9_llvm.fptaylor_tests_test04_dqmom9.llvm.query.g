# @error_bound on `fptaylor_tests_test04_dqmom9` (line 2), the LLVM backend (native, --emit-llvm, --jit).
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
n12 = 3b0;
n13 = -3b0;
n14 = 1b0;
n15 = r64(x8 / x5);
m15 = x8 / x5;
n16 = r64(n14 * n15);
m16 = n14 * m15;
n18 = r64(n16 * n15);
m18 = m16 * m15;
n19 = r64(n13 * n18);
m19 = n13 * m18;
n20 = r64(n11 * n19);
m20 = m11 * m19;
n22 = r64(n9 - x1);
m22 = n9 - x1;
n23 = r64(x4 * n22);
m23 = x4 * m22;
n27 = r64(x7 / x4);
m27 = x7 / x4;
n28 = r64(n14 * n27);
m28 = n14 * m27;
n30 = r64(n28 * n27);
m30 = m28 * m27;
n31 = r64(n13 * n30);
m31 = n13 * m30;
n32 = r64(n23 * n31);
m32 = m23 * m31;
n34 = r64(n9 - x0);
m34 = n9 - x0;
n35 = r64(x3 * n34);
m35 = x3 * m34;
n39 = r64(x6 / x3);
m39 = x6 / x3;
n40 = r64(n14 * n39);
m40 = n14 * m39;
n42 = r64(n40 * n39);
m42 = m40 * m39;
n43 = r64(n13 * n42);
m43 = n13 * m42;
n44 = r64(n35 * n43);
m44 = m35 * m43;
n47 = r64(n44 * n14);
m47 = m44 * n14;
n49 = r64(n32 * n14);
m49 = m32 * n14;
n51 = r64(n20 * n14);
m51 = m20 * n14;
n53 = r64(n51 + n9);
m53 = m51 + n9;
n54 = r64(n49 + n53);
m54 = m49 + m53;
n55 = r64(n47 + n54);
m55 = m47 + m54;
n56 = r64(n9 + n55);
m56 = n9 + m55;
{ x0 in [-1, 1] /\ x1 in [-1, 1] /\ x2 in [-1, 1] /\ x3 in [0.00001, 1] /\ x4 in [0.00001, 1] /\ x5 in [0.00001, 1] /\ x6 in [0.00001, 1] /\ x7 in [0.00001, 1] /\ x8 in [0.00001, 1] ->
  n56 - m56 in ? }
$ x8 in 2, x7 in 2, x6 in 2, x5 in 2, x4 in 2, x3 in 2, x2 in 2, x1 in 2, x0 in 2;
