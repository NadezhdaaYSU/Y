# @error_bound on `rosa_carbongas` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_v);  # parameter `v`, an F64
n1 = 546875b6;
n2 = 1805943450575569b-52;
m2 = 0.401;
n3 = 6301407775579183b-67;
m3 = 0.0000427;
n4 = 75b2;
n5 = 125b3;
n6 = 2349054759870519b-127;
m6 = 0.000000000000000000000013806503;
n7 = r64(n5 / x0);
m7 = n5 / x0;
n8 = r64(n2 * n7);
m8 = m2 * m7;
n10 = r64(n8 * n7);
m10 = m8 * m7;
n11 = r64(n1 + n10);
m11 = n1 + m10;
n12 = r64(n5 * n3);
m12 = n5 * m3;
n13 = r64(x0 - n12);
m13 = x0 - m12;
n14 = r64(n11 * n13);
m14 = m11 * m13;
n15 = r64(n6 * n5);
m15 = m6 * n5;
n16 = r64(n15 * n4);
m16 = m15 * n4;
n17 = r64(n14 - n16);
m17 = m14 - m16;
{ x0 in [0.1, 0.5] ->
  |n17 - m17| <= 0.00000000805843 }
$ x0 in 256;
