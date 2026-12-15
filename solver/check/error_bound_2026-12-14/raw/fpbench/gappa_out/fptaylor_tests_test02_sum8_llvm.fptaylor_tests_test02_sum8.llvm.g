# @error_bound on `fptaylor_tests_test02_sum8` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_x0);  # parameter `x0`, an F64
x1 = r64(in_x1);  # parameter `x1`, an F64
x2 = r64(in_x2);  # parameter `x2`, an F64
x3 = r64(in_x3);  # parameter `x3`, an F64
x4 = r64(in_x4);  # parameter `x4`, an F64
x5 = r64(in_x5);  # parameter `x5`, an F64
x6 = r64(in_x6);  # parameter `x6`, an F64
x7 = r64(in_x7);  # parameter `x7`, an F64
n8 = r64(x0 + x1);
m8 = x0 + x1;
n9 = r64(n8 + x2);
m9 = m8 + x2;
n10 = r64(n9 + x3);
m10 = m9 + x3;
n11 = r64(n10 + x4);
m11 = m10 + x4;
n12 = r64(n11 + x5);
m12 = m11 + x5;
n13 = r64(n12 + x6);
m13 = m12 + x6;
n14 = r64(n13 + x7);
m14 = m13 + x7;
{ x0 in [1, 2] /\ x1 in [1, 2] /\ x2 in [1, 2] /\ x3 in [1, 2] /\ x4 in [1, 2] /\ x5 in [1, 2] /\ x6 in [1, 2] /\ x7 in [1, 2] ->
  |n14 - m14| <= 0.00000000000000777366 }
$ x7 in 2, x6 in 2, x5 in 2, x4 in 2, x3 in 2, x2 in 2, x1 in 2, x0 in 2;
