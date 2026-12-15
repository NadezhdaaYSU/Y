# @error_bound on `fptaylor_extra_delta4` (line 2), the LLVM backend (native, --emit-llvm, --jit).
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
n6 = -x1;
n7 = r64(n6 * x2);
m7 = n6 * x2;
n8 = r64(x0 * x3);
m8 = x0 * x3;
n9 = r64(n7 - n8);
m9 = m7 - m8;
n10 = r64(x1 * x4);
m10 = x1 * x4;
n11 = r64(n9 + n10);
m11 = m9 + m10;
n12 = r64(x2 * x5);
m12 = x2 * x5;
n13 = r64(n11 + n12);
m13 = m11 + m12;
n14 = r64(x4 * x5);
m14 = x4 * x5;
n15 = r64(n13 - n14);
m15 = m13 - m14;
n16 = -x0;
n17 = r64(n16 + x1);
m17 = n16 + x1;
n18 = r64(n17 + x2);
m18 = m17 + x2;
n19 = r64(n18 - x3);
m19 = m18 - x3;
n20 = r64(n19 + x4);
m20 = m19 + x4;
n21 = r64(n20 + x5);
m21 = m20 + x5;
n22 = r64(x0 * n21);
m22 = x0 * m21;
n23 = r64(n15 + n22);
m23 = m15 + m22;
{ x0 in [4, 6.3504] /\ x1 in [4, 6.3504] /\ x2 in [4, 6.3504] /\ x3 in [4, 6.3504] /\ x4 in [4, 6.3504] /\ x5 in [4, 6.3504] ->
  |n23 - m23| <= 0.0000000000000770405 }
$ x5 in 4, x4 in 4, x3 in 4, x2 in 4, x1 in 4, x0 in 4;
