# @error_bound on `rosa_rigidbody2` (line 2), the PTX backend.
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_x1);  # parameter `x1`, an F64
x1 = r64(in_x2);  # parameter `x2`, an F64
x2 = r64(in_x3);  # parameter `x3`, an F64
n3 = 3b0;
n4 = r64(n3 * x2);
m4 = n3 * x2;
n5 = r64(x1 * x0);
m5 = x1 * x0;
n6 = r64(n5 * x1);
m6 = m5 * x1;
n7 = 1b1;
n8 = r64(n7 * x0);
m8 = n7 * x0;
n9 = r64(n8 * x1);
m9 = m8 * x1;
n12 = r64(n4 * x2);
m12 = m4 * x2;
n13 = r64(n9 * x2 + n12);
m13 = m9 * x2 + m12;
n14 = -n6;
m14 = -m6;
n15 = r64(n14 * x2 + n13);
m15 = m14 * x2 + m13;
n16 = r64(n4 * x2 + n15);
m16 = m4 * x2 + m15;
n17 = r64(n16 - x1);
m17 = m16 - x1;
{ x0 in [-15, 15] /\ x1 in [-15, 15] /\ x2 in [-15, 15] ->
  |n17 - m17| <= 0.0000000000333762 }
$ x2 in 16, x1 in 16, x0 in 16;
