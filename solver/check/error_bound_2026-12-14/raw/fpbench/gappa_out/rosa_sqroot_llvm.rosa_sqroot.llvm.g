# @error_bound on `rosa_sqroot` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_x);  # parameter `x`, an F64
n1 = 1b0;
n2 = 1b-1;
n3 = r64(n2 * x0);
m3 = n2 * x0;
n4 = r64(n1 + n3);
m4 = n1 + m3;
n5 = 1b-3;
n6 = r64(n5 * x0);
m6 = n5 * x0;
n7 = r64(n6 * x0);
m7 = m6 * x0;
n8 = r64(n4 - n7);
m8 = m4 - m7;
n9 = 1b-4;
n10 = r64(n9 * x0);
m10 = n9 * x0;
n11 = r64(n10 * x0);
m11 = m10 * x0;
n12 = r64(n11 * x0);
m12 = m11 * x0;
n13 = r64(n8 + n12);
m13 = m8 + m12;
n14 = 5b-7;
n15 = r64(n14 * x0);
m15 = n14 * x0;
n16 = r64(n15 * x0);
m16 = m15 * x0;
n17 = r64(n16 * x0);
m17 = m16 * x0;
n18 = r64(n17 * x0);
m18 = m17 * x0;
n19 = r64(n13 - n18);
m19 = m13 - m18;
{ x0 in [0, 1] ->
  |n19 - m19| <= 0.00000000000000075667 }
$ x0 in 256;
