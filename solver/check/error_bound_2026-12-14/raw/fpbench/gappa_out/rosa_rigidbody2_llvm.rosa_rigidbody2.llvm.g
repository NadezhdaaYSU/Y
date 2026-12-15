# @error_bound on `rosa_rigidbody2` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_x1);  # parameter `x1`, an F64
x1 = r64(in_x2);  # parameter `x2`, an F64
x2 = r64(in_x3);  # parameter `x3`, an F64
n3 = 1b1;
n4 = r64(n3 * x0);
m4 = n3 * x0;
n5 = r64(n4 * x1);
m5 = m4 * x1;
n6 = r64(n5 * x2);
m6 = m5 * x2;
n7 = 3b0;
n8 = r64(n7 * x2);
m8 = n7 * x2;
n9 = r64(n8 * x2);
m9 = m8 * x2;
n10 = r64(n6 + n9);
m10 = m6 + m9;
n11 = r64(x1 * x0);
m11 = x1 * x0;
n12 = r64(n11 * x1);
m12 = m11 * x1;
n13 = r64(n12 * x2);
m13 = m12 * x2;
n14 = r64(n10 - n13);
m14 = m10 - m13;
n18 = r64(n14 + n9);
m18 = m14 + m9;
n19 = r64(n18 - x1);
m19 = m18 - x1;
{ x0 in [-15, 15] /\ x1 in [-15, 15] /\ x2 in [-15, 15] ->
  |n19 - m19| <= 0.0000000000399542 }
$ x2 in 16, x1 in 16, x0 in 16;
