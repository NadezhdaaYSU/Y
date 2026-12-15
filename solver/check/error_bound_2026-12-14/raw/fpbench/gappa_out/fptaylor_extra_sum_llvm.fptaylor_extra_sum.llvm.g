# @error_bound on `fptaylor_extra_sum` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_x0);  # parameter `x0`, an F64
x1 = r64(in_x1);  # parameter `x1`, an F64
x2 = r64(in_x2);  # parameter `x2`, an F64
n3 = r64(x0 + x1);
m3 = x0 + x1;
n4 = r64(n3 - x2);
m4 = m3 - x2;
n5 = r64(x1 + x2);
m5 = x1 + x2;
n6 = r64(n5 - x0);
m6 = m5 - x0;
n7 = r64(x2 + x0);
m7 = x2 + x0;
n8 = r64(n7 - x1);
m8 = m7 - x1;
n9 = r64(n4 + n6);
m9 = m4 + m6;
n10 = r64(n9 + n8);
m10 = m9 + m8;
{ x0 in [1, 2] /\ x1 in [1, 2] /\ x2 in [1, 2] ->
  |n10 - m10| <= 0.00000000000000313396 }
$ x2 in 16, x1 in 16, x0 in 16;
