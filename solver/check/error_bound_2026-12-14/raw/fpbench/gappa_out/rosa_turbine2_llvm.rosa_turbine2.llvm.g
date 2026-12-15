# @error_bound on `rosa_turbine2` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_v);  # parameter `v`, an F64
x1 = r64(in_w);  # parameter `w`, an F64
x2 = r64(in_r);  # parameter `r`, an F64
n3 = 3b1;
n4 = r64(n3 * x0);
m4 = n3 * x0;
n5 = 1b-1;
n6 = r64(n5 * x0);
m6 = n5 * x0;
n7 = r64(x1 * x1);
m7 = x1 * x1;
n8 = r64(n7 * x2);
m8 = m7 * x2;
n9 = r64(n8 * x2);
m9 = m8 * x2;
n10 = r64(n6 * n9);
m10 = m6 * m9;
n11 = 1b0;
n12 = r64(n11 - x0);
m12 = n11 - x0;
n13 = r64(n10 / n12);
m13 = m10 / m12;
n14 = r64(n4 - n13);
m14 = m4 - m13;
n15 = 5b-1;
n16 = r64(n14 - n15);
m16 = m14 - n15;
{ x0 in [-4.5, -0.3] /\ x1 in [0.4, 0.9] /\ x2 in [3.8, 7.8] ->
  |n16 - m16| <= 0.0000000000000205352 }
$ x2 in 16, x1 in 16, x0 in 16;
