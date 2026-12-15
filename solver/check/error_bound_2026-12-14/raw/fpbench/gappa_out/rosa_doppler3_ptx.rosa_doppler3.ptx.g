# @error_bound on `rosa_doppler3` (line 2), the PTX backend.
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_u);  # parameter `u`, an F64
x1 = r64(in_v);  # parameter `v`, an F64
x2 = r64(in_T);  # parameter `T`, an F64
n3 = 5404319552844595b-53;
m3 = 0.6;
n4 = 2915025227559731b-43;
m4 = 331.4;
n5 = r64(n3 * x2 + n4);
m5 = m3 * x2 + m4;
n6 = -n5;
m6 = -m5;
n7 = r64(n6 * x1);
m7 = m6 * x1;
n8 = r64(n5 + x0);
m8 = m5 + x0;
n10 = r64(n8 * n8);
m10 = m8 * m8;
n11 = r64(n7 / n10);
m11 = m7 / m10;
{ x0 in [-30, 120] /\ x1 in [320, 20300] /\ x2 in [-50, 30] ->
  |n11 - m11| <= 0.0000000000000973378 }
$ x2 in 16, x1 in 16, x0 in 16;
