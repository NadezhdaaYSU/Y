# @error_bound on `rosa_sqroot` (line 2), the PTX backend.
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_x);  # parameter `x`, an F64
n1 = 5b-7;
n2 = r64(n1 * x0);
m2 = n1 * x0;
n3 = r64(n2 * x0);
m3 = m2 * x0;
n4 = r64(n3 * x0);
m4 = m3 * x0;
n5 = 1b-4;
n6 = r64(n5 * x0);
m6 = n5 * x0;
n7 = r64(n6 * x0);
m7 = m6 * x0;
n8 = 1b-3;
n9 = r64(n8 * x0);
m9 = n8 * x0;
n10 = 1b-1;
n11 = 1b0;
n12 = r64(n10 * x0 + n11);
m12 = n10 * x0 + n11;
n13 = -n9;
m13 = -m9;
n14 = r64(n13 * x0 + n12);
m14 = m13 * x0 + m12;
n15 = r64(n7 * x0 + n14);
m15 = m7 * x0 + m14;
n16 = -n4;
m16 = -m4;
n17 = r64(n16 * x0 + n15);
m17 = m16 * x0 + m15;
{ x0 in [0, 1] ->
  |n17 - m17| <= 0.000000000000000679253 }
$ x0 in 256;
