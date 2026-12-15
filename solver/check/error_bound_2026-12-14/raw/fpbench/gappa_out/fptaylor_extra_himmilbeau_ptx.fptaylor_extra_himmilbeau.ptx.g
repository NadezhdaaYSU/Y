# @error_bound on `fptaylor_extra_himmilbeau` (line 2), the PTX backend.
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_x1);  # parameter `x1`, an F64
x1 = r64(in_x2);  # parameter `x2`, an F64
n2 = r64(x0 * x0 + x1);
m2 = x0 * x0 + x1;
n3 = 11b0;
n4 = r64(n2 - n3);
m4 = m2 - n3;
n5 = r64(x1 * x1 + x0);
m5 = x1 * x1 + x0;
n6 = 7b0;
n7 = r64(n5 - n6);
m7 = m5 - n6;
n8 = r64(n7 * n7);
m8 = m7 * m7;
n9 = r64(n4 * n4 + n8);
m9 = m4 * m4 + m8;
{ x0 in [-5, 5] /\ x1 in [-5, 5] ->
  |n9 - m9| <= 0.000000000000637805 }
$ x1 in 32, x0 in 32;
