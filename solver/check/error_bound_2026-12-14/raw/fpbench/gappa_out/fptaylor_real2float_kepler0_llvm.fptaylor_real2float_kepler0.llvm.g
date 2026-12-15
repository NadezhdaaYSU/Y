# @error_bound on `fptaylor_real2float_kepler0` (line 2), the LLVM backend (native, --emit-llvm, --jit).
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
n6 = r64(x1 * x4);
m6 = x1 * x4;
n7 = r64(x2 * x5);
m7 = x2 * x5;
n8 = r64(n6 + n7);
m8 = m6 + m7;
n9 = r64(x1 * x2);
m9 = x1 * x2;
n10 = r64(n8 - n9);
m10 = m8 - m9;
n11 = r64(x4 * x5);
m11 = x4 * x5;
n12 = r64(n10 - n11);
m12 = m10 - m11;
n13 = -x0;
n14 = r64(n13 + x1);
m14 = n13 + x1;
n15 = r64(n14 + x2);
m15 = m14 + x2;
n16 = r64(n15 - x3);
m16 = m15 - x3;
n17 = r64(n16 + x4);
m17 = m16 + x4;
n18 = r64(n17 + x5);
m18 = m17 + x5;
n19 = r64(x0 * n18);
m19 = x0 * m18;
n20 = r64(n12 + n19);
m20 = m12 + m19;
{ x0 in [4, 6.36] /\ x1 in [4, 6.36] /\ x2 in [4, 6.36] /\ x3 in [4, 6.36] /\ x4 in [4, 6.36] /\ x5 in [4, 6.36] ->
  |n20 - m20| <= 0.0000000000000763507 }
$ x5 in 4, x4 in 4, x3 in 4, x2 in 4, x1 in 4, x0 in 4;
