# @error_bound on `daisy_matrixdeterminant` (line 2), the LLVM backend (native, --emit-llvm, --jit).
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
n9 = r64(x0 * x4);
m9 = x0 * x4;
n10 = r64(n9 * x8);
m10 = m9 * x8;
n11 = r64(x1 * x5);
m11 = x1 * x5;
n12 = r64(n11 * x6);
m12 = m11 * x6;
n13 = r64(n10 + n12);
m13 = m10 + m12;
n14 = r64(x2 * x3);
m14 = x2 * x3;
n15 = r64(n14 * x7);
m15 = m14 * x7;
n16 = r64(n13 + n15);
m16 = m13 + m15;
n17 = r64(x2 * x4);
m17 = x2 * x4;
n18 = r64(n17 * x6);
m18 = m17 * x6;
n19 = r64(x1 * x3);
m19 = x1 * x3;
n20 = r64(n19 * x8);
m20 = m19 * x8;
n21 = r64(n18 + n20);
m21 = m18 + m20;
n22 = r64(x0 * x5);
m22 = x0 * x5;
n23 = r64(n22 * x7);
m23 = m22 * x7;
n24 = r64(n21 + n23);
m24 = m21 + m23;
n25 = r64(n16 - n24);
m25 = m16 - m24;
{ x0 in [-10, 10] /\ x1 in [-10, 10] /\ x2 in [-10, 10] /\ x3 in [-10, 10] /\ x4 in [-10, 10] /\ x5 in [-10, 10] /\ x6 in [-10, 10] /\ x7 in [-10, 10] /\ x8 in [-10, 10] ->
  |n25 - m25| <= 0.00000000000266551 }
$ x8 in 2, x7 in 2, x6 in 2, x5 in 2, x4 in 2, x3 in 2, x2 in 2, x1 in 2, x0 in 2;
