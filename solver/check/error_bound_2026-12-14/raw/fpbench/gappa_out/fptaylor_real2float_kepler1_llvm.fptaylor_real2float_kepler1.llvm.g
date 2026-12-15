# @error_bound on `fptaylor_real2float_kepler1` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_x1);  # parameter `x1`, an F64
x1 = r64(in_x2);  # parameter `x2`, an F64
x2 = r64(in_x3);  # parameter `x3`, an F64
x3 = r64(in_x4);  # parameter `x4`, an F64
n4 = r64(x0 * x3);
m4 = x0 * x3;
n5 = -x0;
n6 = r64(n5 + x1);
m6 = n5 + x1;
n7 = r64(n6 + x2);
m7 = m6 + x2;
n8 = r64(n7 - x3);
m8 = m7 - x3;
n9 = r64(n4 * n8);
m9 = m4 * m8;
n10 = r64(x0 - x1);
m10 = x0 - x1;
n11 = r64(n10 + x2);
m11 = m10 + x2;
n12 = r64(n11 + x3);
m12 = m11 + x3;
n13 = r64(x1 * n12);
m13 = x1 * m12;
n14 = r64(n9 + n13);
m14 = m9 + m13;
n15 = r64(x0 + x1);
m15 = x0 + x1;
n16 = r64(n15 - x2);
m16 = m15 - x2;
n17 = r64(n16 + x3);
m17 = m16 + x3;
n18 = r64(x2 * n17);
m18 = x2 * m17;
n19 = r64(n14 + n18);
m19 = m14 + m18;
n20 = r64(x1 * x2);
m20 = x1 * x2;
n21 = r64(n20 * x3);
m21 = m20 * x3;
n22 = r64(n19 - n21);
m22 = m19 - m21;
n23 = r64(x0 * x2);
m23 = x0 * x2;
n24 = r64(n22 - n23);
m24 = m22 - m23;
n25 = r64(x0 * x1);
m25 = x0 * x1;
n26 = r64(n24 - n25);
m26 = m24 - m25;
n27 = r64(n26 - x3);
m27 = m26 - x3;
{ x0 in [4, 6.36] /\ x1 in [4, 6.36] /\ x2 in [4, 6.36] /\ x3 in [4, 6.36] ->
  |n27 - m27| <= 0.000000000000268959 }
$ x3 in 8, x2 in 8, x1 in 8, x0 in 8;
