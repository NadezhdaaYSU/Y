# @error_bound on `rosa_rigidbody1` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_x1);  # parameter `x1`, an F64
x1 = r64(in_x2);  # parameter `x2`, an F64
x2 = r64(in_x3);  # parameter `x3`, an F64
n3 = r64(x0 * x1);
m3 = x0 * x1;
n4 = -n3;
m4 = -m3;
n5 = 1b1;
n6 = r64(n5 * x1);
m6 = n5 * x1;
n7 = r64(n6 * x2);
m7 = m6 * x2;
n8 = r64(n4 - n7);
m8 = m4 - m7;
n9 = r64(n8 - x0);
m9 = m8 - x0;
n10 = r64(n9 - x2);
m10 = m9 - x2;
{ x0 in [-15, 15] /\ x1 in [-15, 15] /\ x2 in [-15, 15] ->
  |n10 - m10| <= 0.000000000000355452 }
$ x2 in 16, x1 in 16, x0 in 16;
